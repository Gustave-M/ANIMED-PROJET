"""
Dataset loaders: one entry point (`build_dataloader`) for several 3D datasets.

Pipeline:
    VolumeSource.files()               -> list of {"image": path, "label": path}
    VolumeSource.volume_transforms()   -> 3D volumes, loaded once in a CacheDataset
    SliceDataset                       -> 2D slices + VolumeSource.slice_transforms()
    SegDataLoader                      -> batches {"image": (B, C, H, W), "label": (B, 1, H, W)}
                                          + get_modalities() / get_out_channels() to size the model

Configs: build_dataloader_from_config(cfg) reads a dataset yaml (configs/datasets/).

See datasets/README.md for usage and how to add a dataset.
"""
import os

import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset

import monai.transforms
from monai.transforms import (Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped,
                              Resized, ScaleIntensityRangePercentilesd, Orientationd, Spacingd)
from monai.data import CacheDataset, DataLoader, MetaTensor


# ============================================================================
# Constants
# ============================================================================

KEYS = ["image", "label"]
DATASETS_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INTENSITY = {"lower": 0.5, "upper": 99.5, "b_min": 0.0, "b_max": 1.0, "clip": True}

# ============================================================================
# Registry
#
# A dataset must be registered to be used (with @register_dataset("NAME")).
# ============================================================================

DATASETS = {}

def register_dataset(name):
    """Decorator: adds a VolumeSource class to the DATASETS registry under `name`."""
    def wrapper(cls):
        DATASETS[name.upper()] = cls
        return cls
    return wrapper


# ============================================================================
# Volume sources
#
# A common class to unify datasets (kind of interface).
# One subclass per dataset format: file layout, reader, 3D/2D transforms.
# ============================================================================

class VolumeSource:
    """Describes a dataset: where the files are, how to load/normalize a volume.
    To add a dataset: subclass, implement `files`, override `volume_transforms` if needed."""

    num_classes = 2         # background included (= model out_channels)
    modalities = ["image"]  # input channels names (model in_channels = len(modalities))
    class_names = None      # list[str] of length num_classes; None = generic "class_i" names
    slice_axis = 2          # slicing axis in the volume (channel excluded)
    reader = None           # MONAI reader (None = auto from the file extension)
    splits = {}             # {split: patient ids}, can be overridden by the config

    def __init__(self, root=None, splits=None):
        self.root = root
        if splits is not None:
            self.splits = splits

    # --- to implement in subclasses ---

    def files(self, split="train") -> list[dict]:
        """List of {"image": path, "label": path} for the requested split."""
        raise NotImplementedError

    # --- optional overrides (sensible defaults) ---

    def volume_transforms(self, pixdim=None, orientation="RAS", intensity=None) -> Compose:
        """Loading + preprocessing of a full 3D volume (cached)."""
        intensity = {**DEFAULT_INTENSITY, **(intensity or {})}
        t = [
            LoadImaged(keys=KEYS, reader=self.reader, image_only=True),
            EnsureChannelFirstd(keys=KEYS),
            Orientationd(keys=KEYS, axcodes=orientation),
        ]
        if pixdim is not None:  # e.g. (1.5, 1.5, -1): -1 keeps the original spacing
            t.append(Spacingd(keys=KEYS, pixdim=pixdim, mode=("bilinear", "nearest")))
        t += [
            ScaleIntensityRangePercentilesd(keys="image", **intensity),
            EnsureTyped(keys=KEYS, dtype=torch.float32),
        ]
        return Compose(t)

    def slice_transforms(self, spatial_size=(256, 256), augmentations=None) -> Compose:
        """Transforms applied to each 2D slice (resize, augmentations)."""
        t = [Resized(keys=KEYS, spatial_size=spatial_size, mode=("bilinear", "nearest"))]
        t += build_augmentations(augmentations)
        return Compose(t)


def build_augmentations(augmentations=None) -> list:
    """MONAI dictionary transforms from a list of {"name": "RandFlipd", **kwargs} (see configs/datasets/).
    `keys` defaults to image + label, entries with `enabled: false` are skipped."""
    t = []
    for aug in augmentations or []:
        aug = dict(aug)
        name = aug.pop("name")
        if not aug.pop("enabled", True):
            continue
        aug.setdefault("keys", KEYS)
        t.append(getattr(monai.transforms, name)(**aug))
    return t


@register_dataset("INAMED")
class InamedSource(VolumeSource):
    num_classes = 5  # background, two kidneys, liver, and ...
    class_names = ["background", "kidney_r", "kidney_l", "liver", "organ_4"]
    modalities = ["T2SPIR"]
    reader = "NibabelReader"
    splits = {
        "train": [1, 2, 3, 5, 8, 10, 13, 19],
        "test": [21, 22, 32, 39],
    }   

    def __init__(self, root=None, splits=None):
        super().__init__(root or os.path.join(DATASETS_ROOT, "inamed"), splits)

    def files(self, split="train"):  # specific to the INAMED dataset structure
        assert split == "train", "in the INAMED dataset, the test split does not contain masks"
        return [
            {"image": os.path.join(self.root, "%02d-T2SPIR-src.nii.gz" % p),
             "label": os.path.join(self.root, "%02d-T2SPIR-mask.nii.gz" % p)}
            for p in self.splits[split]
        ]

# ---------------------------------------------------------------------------
# Add your dataset here (subclass VolumeSource + @register_dataset)
# ---------------------------------------------------------------------------

def get_source(name, **kwargs) -> VolumeSource:
    try:
        return DATASETS[name.upper()](**kwargs)
    except KeyError:
        raise ValueError(f"Unknown dataset '{name}', available: {list(DATASETS)}")


# ============================================================================
# 2D slice dataset
#
# Generic, format-independent: works on any cached 3D volumes.
# ============================================================================

def _plain(x: torch.Tensor) -> torch.Tensor:
    """Tensor without metadata (the 3D affine makes no sense for a 2D slice)."""
    return x.as_tensor() if isinstance(x, MetaTensor) else torch.as_tensor(x)


class SliceDataset(Dataset):
    """Splits 3D volumes (C, H, W, D) into 2D slices (C, H, W).

    If `clean_transform` is provided, each sample also contains `image_clean` and `label_clean`:
    the same slice after resize only (no augmentations), useful to compare clean vs. augmented views.
    """

    def __init__(self, volumes, slice_transform=None, clean_transform=None, slice_axis=2, skip_empty=True):
        self.volumes = volumes
        self.t = slice_transform
        self.clean_t = clean_transform
        self.dim = slice_axis + 1  # +1: channel comes first

        self.index = []
        for v in range(len(volumes)):
            lab = volumes[v]["label"]
            for s in range(lab.shape[self.dim]):
                if skip_empty and not lab.select(self.dim, s).any(): # skip slices without any labels
                    continue
                self.index.append((v, s))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        v, s = self.index[i]
        vol = self.volumes[v]

        # 2D copy of the slice
        d = {k: _plain(vol[k]).select(self.dim, s).clone() for k in KEYS}  # copy: do not modify the cache

        if self.clean_t is not None:
            clean = self.clean_t({k: val.clone() for k, val in d.items()})

        if self.t is not None:
            d = self.t(d)

        result = {"image": torch.as_tensor(d["image"]).float(),
                  "label": torch.as_tensor(d["label"]).round().long()}
        if self.clean_t is not None:
            result["image_clean"] = torch.as_tensor(clean["image"]).float()
            result["label_clean"] = torch.as_tensor(clean["label"]).round().long()
        return result


# ============================================================================
# Single DataLoader
#
# Glues a VolumeSource, a CacheDataset and a SliceDataset together.
# ============================================================================

class SegDataLoader(DataLoader):
    """MONAI DataLoader that keeps its VolumeSource, to expose the dataset properties."""

    def __init__(self, dataset, source: VolumeSource, **kwargs):
        super().__init__(dataset, **kwargs)
        self.source = source

    def get_modalities(self) -> list[str]:
        """Input channels names, model in_channels = len(get_modalities())."""
        return list(self.source.modalities)

    def get_out_channels(self) -> int:
        """Number of classes, background included = model out_channels."""
        return self.source.num_classes

    def get_class_names(self) -> list[str]:
        """Class names for each output channel; falls back to generic 'class_i' names."""
        names = getattr(self.source, "class_names", None)
        if names:
            return list(names)
        return [f"class_{i}" for i in range(self.source.num_classes)]


def build_dataloader(
    name="INAMED",
    split="train",
    batch_size=4,
    shuffle=True,
    num_workers=1,
    pixdim=None,
    orientation="RAS",
    intensity=None,
    spatial_size=(256, 256),
    augmentations=None,
    skip_empty=True,
    cache_rate=1.0,
    source_kwargs=None,
    return_clean=False,
) -> SegDataLoader:
    """Entry point: builds the 2D DataLoader for dataset `name`.

    `return_clean`: each sample also contains `image_clean`/`label_clean` (resize-only, no augmentations).
    Useful alongside augmentations to compare the clean and augmented views of the same slice.
    """
    source = get_source(name, **(source_kwargs or {}))

    volumes = CacheDataset( # Load the 3D dataset and normalize it
        source.files(split),
        transform=source.volume_transforms(pixdim=pixdim, orientation=orientation, intensity=intensity),
        cache_rate=cache_rate,
        num_workers=num_workers,
    )
    clean_transform = source.slice_transforms(spatial_size=spatial_size) if return_clean else None
    ds = SliceDataset(
        volumes,
        slice_transform=source.slice_transforms(spatial_size=spatial_size, augmentations=augmentations),
        clean_transform=clean_transform,
        slice_axis=source.slice_axis,
        skip_empty=skip_empty,
    )
    return SegDataLoader(
        ds,
        source,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def build_dataloader_from_config(cfg, split="train", augment=False, batch_size=4, shuffle=True, num_workers=1,
                                  return_clean=False) -> SegDataLoader:
    """build_dataloader from a dataset config (dict or path to a yaml of configs/datasets/).
    `augment`: apply cfg["augmentations"] (True for the train loader only).
    `return_clean`: also return `image_clean`/`label_clean` (resize-only) alongside the main sample."""
    if isinstance(cfg, str):
        from configs import load_config
        cfg = load_config(cfg)
    pre, sl = cfg["preprocessing"], cfg["slicing"]
    return build_dataloader(
        name=cfg["name"],
        split=split,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pixdim=pre["pixdim"],
        orientation=pre["orientation"],
        intensity=pre["intensity"],
        spatial_size=tuple(sl["spatial_size"]),
        augmentations=cfg["augmentations"] if augment else None,
        skip_empty=sl["skip_empty"],
        cache_rate=pre["cache_rate"],
        source_kwargs={"root": cfg["root"], "splits": cfg["splits"]},
        return_clean=return_clean,
    )


# ============================================================================
# Quick visual check: python datasets/loaders.py
# ============================================================================

if __name__ == "__main__":
    name = "INAMED"
    loader = build_dataloader(name, split="train", shuffle=False)

    batch = next(iter(loader))
    num_classes = loader.get_out_channels()
    print("modalities:", loader.get_modalities(), "| out_channels:", num_classes)

    img, lab = batch["image"], batch["label"]
    print("image:", img.shape, img.dtype)
    print("label:", lab.shape, lab.unique().tolist())

    lab_idx = lab.argmax(1) if lab.shape[1] > 1 else lab[:, 0]
    B = img.shape[0]
    fig, axes = plt.subplots(2, B, figsize=(2 * B, 4), squeeze=False)
    for k in range(B):
        axes[0, k].imshow(img[k, 0], cmap="gray")
        axes[1, k].imshow(lab_idx[k], vmin=0, vmax=num_classes - 1, cmap="tab10", interpolation="nearest")
        axes[0, k].axis("off")
        axes[1, k].axis("off")
    plt.tight_layout()
    plt.show()
