# ANIMED

2D segmentation of abdominal organs in MRI scans, built with MONAI.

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
