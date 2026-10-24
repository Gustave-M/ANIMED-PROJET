# Datasets

`loaders.py` provides a single function, `build_dataloader`, that turns any registered 3D medical dataset into a PyTorch `DataLoader` of 2D slices.

## Quick start

From the project root:

```python
from datasets.loaders import build_dataloader

loader = build_dataloader("INAMED", split="train", batch_size=4)
batch = next(iter(loader))
batch["image"]  # (B, 1, 256, 256) float32, intensities in [0, 1]
batch["label"]  # (B, 1, 256, 256) int64, class indices
```

To display a batch of images and masks, run:

```bash
python datasets/loaders.py
```

## Structure

```
files()  ->  volume_transforms()  ->  CacheDataset  ->  SliceDataset + slice_transforms()  ->  DataLoader
 paths       3D load + normalize      cached once      2D slices, resize / augment         batches
```

| Section | Element | Role |
|---|---|---|
| Constants | `KEYS`, `DATASETS_ROOT` | Dictionary keys (`"image"`, `"label"`) and the folder that holds `loaders.py` |
| Registry | `DATASETS`, `@register_dataset(name)` | Maps a dataset name (case-insensitive) to its `VolumeSource` class |
| Volume sources | `VolumeSource` | Base class: everything that depends on the dataset format |
| | `InamedSource` | The `INAMED` dataset (`datasets/inamed/XX-T2SPIR-{src,mask}.nii.gz`) |
| | `get_source(name, **kwargs)` | Returns an instance of the registered source |
| 2D slice dataset | `SliceDataset` | Generic: splits cached 3D volumes into 2D slices and applies the slice transforms |
| Single DataLoader | `build_dataloader(...)` | Entry point: connects a source, a `CacheDataset` and a `SliceDataset` |
| | `SegDataLoader` | Returned by `build_dataloader`: a MONAI `DataLoader` + `get_modalities()` / `get_out_channels()` (from its `source`) |

### `VolumeSource`

| Member | Kind | Default |
|---|---|---|
| `num_classes` | attribute | `2` (background included, = model `out_channels`) |
| `modalities` | attribute | `["image"]` (input channel names, model `in_channels = len(modalities)`) |
| `slice_axis` | attribute | `2` (slicing axis, channel excluded) |
| `reader` | attribute | `None` (MONAI picks one from the file extension) |
| `files(split)` | **must implement** | returns `[{"image": path, "label": path}, ...]` |
| `volume_transforms(pixdim)` | optional override | load, channel first, RAS orientation, optional resampling, 0.5–99.5 percentile intensity scaling |
| `slice_transforms(spatial_size, augment)` | optional override | resize to `spatial_size` (augmentations are still a TODO) |

## `build_dataloader` parameters

| Parameter | Default | Description |
|---|---|---|
| `name` | `"INAMED"` | Registered dataset name |
| `split` | `"train"` | Split passed to `files()` |
| `batch_size` | `4` | |
| `shuffle` | `True` | |
| `num_workers` | `1` | Used by both the `CacheDataset` and the `DataLoader` |
| `pixdim` | `None` | Target voxel spacing, e.g. `(1.5, 1.5, -1)`. `-1` keeps the original spacing; `None` skips resampling |
| `spatial_size` | `(256, 256)` | Size of each slice after resizing |
| `augment` | `None` | Passed to `slice_transforms` |
| `skip_empty` | `True` | Drops slices whose mask has no labelled pixel |
| `cache_rate` | `1.0` | Fraction of the volumes kept in memory |
| `source_kwargs` | `None` | Passed to the source constructor, e.g. `{"root": "path/to/data"}` |

## Adding a dataset

Add the new class to `loaders.py`, under the `Add your dataset here` marker:

```python
@register_dataset("MYDATA")
class MyDataSource(VolumeSource):
    num_classes = 3
    modalities = ["T1", "T2"]  # one entry per input channel
    reader = None  # or "NibabelReader", "ITKReader", ...

    def __init__(self, root=os.path.join(DATASETS_ROOT, "mydata")):
        super().__init__(root)

    def files(self, split="train"):
        return [{"image": ..., "label": ...} for ...]

    # Override only if the format needs it:
    # def volume_transforms(self, pixdim=None): ...
    # def slice_transforms(self, spatial_size=(256, 256), augment=False): ...
```

It can then be loaded with `build_dataloader("MYDATA")`.

## Notes

- **INAMED only supports `split="train"`:** the test volumes have no masks, so `files("test")` raises an `AssertionError`.
- **MONAI percentiles go from 0 to 100,** not from 0 to 1. Writing `upper=0.99` scales nearly every pixel to the same value and triggers MONAI's "Divide by zero (a_min == a_max)" warning.
- **Slices are copies:** each `__getitem__` clones the slice before transforming it, so augmentations never modify the cached volumes.
