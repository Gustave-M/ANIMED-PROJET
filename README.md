# ANIMED

2D segmentation of abdominal organs in MRI scans, built with MONAI.

## Project structure

```
ANIMED-PROJET/
├── configs/         # yaml configs: datasets/, training/, inference/ (+ load_config in __init__.py)
├── datasets/        # loaders.py: 3D volumes -> 2D slice DataLoaders (+ dataset folders, gitignored)
├── architectures/   # models, e.g. miniUNet/miniUNet.py (MiniUNet2D), registry in __init__.py
├── training/        # train.py + example notebooks
├── inference/       # infer.py: checkpoint -> prediction PNGs + info summary
├── models/          # checkpoints written by training (gitignored)
└── outputs/         # inference outputs (gitignored)
```

## Setup

uv is a great tool to use; however, `uv.lock` and `pyproject.toml` are gitignored for now.
Dependencies: `monai`, `nibabel`, `matplotlib`, `tqdm`, `pyyaml` (`uv add pyyaml`).

## INAMED dataset

1. Download the INAMED dataset: `https://moodle.imt-atlantique.fr/...`
2. Put the `.nii.gz` files directly in `datasets/inamed/` (git ignores this folder):

```
datasets/inamed/
├── 01-T2SPIR-src.nii.gz
├── 01-T2SPIR-mask.nii.gz
├── ...
└── 39-T2SPIR-src.nii.gz
```

3. Run `python datasets/loaders.py` to check the data: it displays one batch of slices with their masks.

[datasets/README.md](datasets/README.md) explains how to use the loaders and how to add a dataset.

## Training

From the project root:

```bash
python training/train.py --config configs/training/miniUNet-v1.yaml
```

Every parameter comes from yaml files (`configs/`):

| Config | Content |
|---|---|
| `configs/datasets/animed-v1.yaml` | dataset, splits, 3D preprocessing, slice size, MONAI augmentations |
| `configs/datasets/animed-augmentation-free.yaml` | same without augmentations (for inference / eval) |
| `configs/training/miniUNet-v1.yaml` | model, loss, optimizer, scheduler, epochs, checkpoints |

`training/train_example.ipynb` runs the same pipeline step by step (hardcoded params).
`training/train_example_with_config.ipynb` uses the yaml configs end-to-end, including inference.

[training/README.md](training/README.md) details the pipeline, the checkpoint format and how to reload a model.

## Inference

```bash
python inference/infer.py --config configs/inference/miniUNet-v1.yaml
python inference/infer.py --config configs/inference/miniUNet-v1-aug-free.yaml
```

Loads the checkpoint, rebuilds the loader (from the config or from the dataset config saved in the checkpoint), and saves `num_samples` evenly spaced slices as PNGs in `outputs/<run_name>/<checkpoint_name>/`, together with an `info.yaml` summarising the model, dataset, preprocessing and training augmentations.
