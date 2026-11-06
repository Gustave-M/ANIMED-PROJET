"""
YAML config helpers (PyYAML).

    configs/datasets/   -> how to load / preprocess / augment a dataset   (datasets.loaders.build_dataloader_from_config)
    configs/training/   -> model, loss, optimizer, loop, checkpoints     (training/train.py)
    configs/inference/  -> checkpoint to load, where to save the outputs (inference/infer.py)

Relative paths (in the code and inside the configs) are resolved from the project root.
"""
import os

import yaml


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_path(path):
    """Absolute path, relative paths being resolved from the project root."""
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def load_config(path) -> dict:
    with open(project_path(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(cfg, path):
    with open(project_path(path), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
