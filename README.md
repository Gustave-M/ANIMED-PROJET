# ANIMED

2D segmentation of abdominal organs in MRI scans, built with MONAI.

## Project structure

```
ANIMED-PROJET/
├── datasets/        # loaders.py: 3D volumes -> 2D slice DataLoaders (+ dataset folders, gitignored)
├── architectures/   # models, e.g. miniUNet/miniUNet.py (MiniUNet2D)
├── training/        # train.py + train_example.ipynb
└── models/          # checkpoints written by the training (gitignored)
```

## Setup

uv is a great tool to use; however, `uv.lock` and `pyproject.toml` are gitignored for now.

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
python training/train.py
```

It trains `MiniUNet2D` on INAMED and saves a checkpoint per epoch in `models/<Architecture>_<date>/epoch_XXX.pt`.
`training/train_example.ipynb` runs the same pipeline step by step.

[training/README.md](training/README.md) details the pipeline, the checkpoint format and how to reload a model.
