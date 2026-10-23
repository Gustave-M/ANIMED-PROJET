
import nibabel

import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize # from scipy.misc import imresize
import torch
from torch.utils.data import Dataset

import os
import time

# Use MONAI
from monai.transforms import (LoadImage, Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped,
                              Resized, ScaleIntensityRangePercentilesd, ConcatItemsd, DeleteItemsd,
                              RandFlipd, RandRotate90d, Orientationd, Spacingd)
from monai.data import CacheDataset, DataLoader
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
print("MONAI ready")


DATASETS = {}

### ANIMED ###
def build_animed_dataset():
    DATASET_PATH = "datasets/inamed",
    TRAIN_PATNO = [1, 2, 3, 5, 8, 10, 13, 19],
    TEST_PATNO = [21, 22, 32, 39],
    INAMED_TRAIN_PATHS = [('%s/%02d-T2SPIR-src.nii.gz'%(DATASET_PATH, p), '%s/%02d-T2SPIR-mask.nii.gz'%(DATASET_PATH, p)) for p in INAMED_TRAIN_PATNO]
    INAMED_TEST_PATHS = []

    def volume_transforms(pixdim) -> Compose: ## ???
        t = [
            LoadImaged(keys=KEYS, reader="NibabelReader", image_only=True), # cool, load with nibabel!
            EnsureChannelFirstd(keys=KEYS),
            Orientationd(keys=KEYS, axcodes="RAS") # ??
        ]
        if pixdim is not None:  # ex. (1.5, 1.5, -1) : -1 garde l'espacement d'origine
            t.append(Spacingd(keys=KEYS, pixdim=pixdim, mode=("bilinear", "nearest"))) # ??

        t += [
            ScaleIntensityRangePercentilesd(
                keys="image", lower=0.5, upper=0.99, b_min=0.0, b_max=1.0, clip=True # ??
            ),
            EnsureTyped(keys=KEYS, dtype=torch.float32)
        ]
        return Compose(t)

    return 0





### Generoic ###

DATASETS = {
    "ANIMED": build_animed_dataset
}

KEYS = ["image", "label"]


from monai.data import MetaTensor
def _plain(x: torch.Tensor) -> torch.Tensor:
    """Tenseur sans métadonnées (l'affine 3D n'a pas de sens pour une coupe 2D)."""
    return x.as_tensor() if isinstance(x, MetaTensor) else torch.as_tensor(x)


class SliceDataset(Dataset):
    def __init__(self, volumes, slice_transform=None):
        self.volumes = volumes
        self.t = slice_transform # resize, augmentations/transformation
        self.dim = 2 + 1 # slicing axis + 1 due to nb of channels? idk

        self.num_classes = 5 # background, two kidneys, ...
        # shuffle mode?


        self.index = []
        # print("len(volumes):",len(volumes))
        # print("lab0.shape:", volumes[0]["label"].shape)
        for v in range(len(volumes)):
            lab = volumes[v]["label"]
            for s in range(lab.shape[self.dim]):
                skip_empty = True
                if skip_empty and not lab.select(self.dim, s).any():
                    continue
                self.index.append((v, s))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        v, s = self.index[i]
        vol = self.volumes[v]

        # d = {} # TODO
        d = {k: _plain(vol[k]).select(self.dim, s).clone() for k in KEYS} # c'est quoi? clone du cacheDataset
        if self.t is not None: # Apply the augmentation on the clone/copy
            d = self.t(d)
        
        img = torch.as_tensor(d["image"]).float()
        label = torch.as_tensor(d["label"]).round().long()

        # return {"image": img, "label":label, "volume_idx":v, "slice_idx":s}
        return {"image":img, "label":label}

# Rôle du dataset: appliquer les augmentations
# Rôle du dataloader: choisir l'ordre d'apparitions


def build_inamed_dataloader() -> DataLoader:
    files = [] # TODO, move to ANIMED dataset
    for (src, mask) in INAMED_TRAIN_PATHS:
        files.append({"image":src, "label":mask})
    print(files)

    volumes = CacheDataset(
        files, # list of (str, str)
        transform=volume_transforms(pixdim=None), # load and check few things
        cache_rate=1.0,
        num_workers=1,
    ) # TODO, clean this stuff

    slice_t = Compose([
        Resized(keys=KEYS, spatial_size=(256, 256), mode=("bilinear", "nearest")),
        # tes augmentations ici
    ]) # resize to 256*256

    ds = SliceDataset(volumes ,slice_t)

    return DataLoader(
        ds,
        batch_size=32,
        shuffle=False,
        num_workers=1,
        # pin_memory = torch.cuda.is_available(),
    )



def main():
    loader = build_inamed_dataloader()#INAMED_TRAIN_PATHS, augs)
    batch = next(iter(loader))
    img, lab = batch["image"], batch["label"]

    print("image :", batch["image"].shape, batch["image"].dtype)
    print("label :", batch["label"].shape, batch["label"].unique().tolist())

    B = img.shape[0]

    # masque en indices (H, W) quel que soit le label_mode
    lab_idx = lab.argmax(1) if lab.shape[1] > 1 else lab[:, 0]

    fig, axes = plt.subplots(2, B, figsize=(2 * B, 4), squeeze=False)
    for k in range(B):
        axes[0, k].imshow(img[k, 0], cmap="gray")
        # axes[0, k].set_title(f"s{batch['slice_idx'][k].item()}", fontsize=8)
        axes[1, k].imshow(lab_idx[k], vmin=0, vmax=4, cmap="tab10", interpolation="nearest")
        axes[0, k].axis("off")
        axes[1, k].axis("off")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()



