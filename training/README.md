# Training

| File | Role |
|---|---|
| `train.py` | Script: trains a model from a training config and saves the checkpoints |
| `train_example.ipynb` | Step by step version of the training, with hardcoded hyperparameters |
| `train_example_with_config.ipynb` | Same training, driven by the yaml configs (+ inference at the end) |

## Quick start

From the project root:

```bash
python training/train.py --config configs/training/miniUNet-v1.yaml
```

`--config` defaults to `configs/training/miniUNet-v1.yaml`.

## Training config

`configs/training/miniUNet-v1.yaml`, each section is turned into an object by a builder of `train.py`:

| Section | Keys | Builder / use |
|---|---|---|
| `experiment` | `name`, `seed` (`null` = not deterministic), `device` (`auto`, `cuda`, `cpu`) | run folder name, `monai.utils.set_determinism` |
| `data` | `dataset_config` (path to a `configs/datasets/` yaml), `train_split`, `batch_size`, `num_workers`, `shuffle` | `build_loaders` |
| `model` | `architecture` (key of `ARCHITECTURES` in `architectures/__init__.py`), `kwargs` (`base`, `dropout`) | `build_model` |
| `loss` | `name` (class of `monai.losses`), `kwargs` | `build_loss` |
| `optimizer` | `name` (class of `torch.optim`), `kwargs` (`lr`, `weight_decay`, ...) | `build_optimizer` |
| `scheduler` | `name` (class of `torch.optim.lr_scheduler`, `null` = none), `kwargs` | `build_scheduler`, stepped once per epoch |
| `training` | `epochs` | |
| `validation` | `enabled`, `split`, `every_n_epochs` | `evaluate`: mean Dice over the foreground classes (`val_dice`) |
| `checkpoint` | `output_dir`, `save_every_n_epochs` (`null` = never), `save_last`, `save_best`, `monitor` (`val_dice` / `train_loss`), `mode` (`max` / `min`) | |

`in_channels` / `out_channels` are never in the config: they come from the loader (`len(get_modalities())` and `get_out_channels()`, **background included**: 5 for INAMED).

PyYAML reads `1e-3` as a string: write floats with a dot (`1.0e-3`).

## Pipeline

1. The dataset config is loaded, and two loaders are built (see [datasets/README.md](../datasets/README.md)):
   - train: `train_split`, with the augmentations of the dataset config
   - validation: `validation.split`, no augmentation. **There is no validation split yet**, so it is the train split.
2. Model, loss, optimizer, scheduler from the config.
3. At each epoch: mean train loss, validation Dice (every `every_n_epochs`), checkpoints.
4. At the end, the curves are saved in `history.png`.

## Run folder

`models/<experiment.name>_<YYYYmmdd_HHMMSS>/` (`models/` is gitignored):

| File | Content |
|---|---|
| `config.yaml` | `{training: ..., dataset: ...}`: the two configs used, to reproduce the run |
| `epoch_XXX.pt` | every `save_every_n_epochs` epochs |
| `last.pt` | last epoch |
| `best.pt` | best `monitor` value |
| `history.png` | train loss and validation Dice |

Checkpoint keys:

| Key | Content |
|---|---|
| `architecture` | Name in `ARCHITECTURES`, e.g. `"MiniUNet2D"` |
| `arch_kwargs` | Constructor arguments, e.g. `{"in_channels": 1, "out_channels": 5, "base": 16, "dropout": 0.0}` |
| `dataset` | Dataset name |
| `modalities` | Input channel names |
| `epoch`, `train_loss`, `val_dice` | Metrics of the epoch (`val_dice` only if evaluated) |
| `config` | `{training: ..., dataset: ...}` |
| `state_dict` | Model weights |

To reload one (this is what `inference/infer.py` does):

```python
from inference.infer import load_model

model, ckpt = load_model("models/<run_name>/best.pt")
```

## Inference

```bash
python inference/infer.py --config configs/inference/miniUNet-v1.yaml --checkpoint models/<run_name>/best.pt
```

Loads the checkpoint, rebuilds the loader from the dataset config saved in it (or `dataset_config` if set), and saves `num_samples` evenly spaced slices as `image | ground truth | prediction` PNGs in `outputs/<run_name>/<checkpoint_name>/`, together with an `info.yaml` summarising the model, dataset, preprocessing and training augmentations.

## Notes

- **The notebooks run from `training/`:** they add `..` to `sys.path`, while `train.py` adds the project root itself, so both can be launched from anywhere. Paths in the configs are relative to the project root.
- **`dropout`:** `MiniUNet2D` applies `Dropout2d(dropout)` at the end of each conv block (0 by default). Checkpoints saved before it was added still load.
