"""
Inference: load a checkpoint, run on a dataset split, save PNGs + a summary.

    python inference/infer.py --config configs/inference/miniUNet-v1.yaml [--checkpoint models/<run>/best.pt]

Output:
    outputs/<run_name>/<ckpt_name>/slice_XXXX.png   aug-free | augmented | ground truth | prediction
    outputs/<run_name>/<ckpt_name>/info.yaml         model, dataset, augmentations summary
"""
import argparse
import os
import sys
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import load_config, project_path
from datasets.loaders import build_dataloader_from_config
from architectures import get_architecture

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_CONFIG = "configs/inference/miniUNet-v1.yaml"


def get_device(name="auto"):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def load_model(checkpoint_path, device="cpu"):
    """Rebuilds the model from a checkpoint saved by training/train.py. Returns (model, checkpoint)."""
    ckpt = torch.load(project_path(checkpoint_path), map_location=device)
    model = get_architecture(ckpt["architecture"])(**ckpt["arch_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def save_slice(image, label, pred, num_classes, path, image_clean=None):
    """4-panel plot when `image_clean` is provided (aug-free | augmented | GT | pred), 3-panel otherwise."""
    if image_clean is not None:
        fig, axes = plt.subplots(1, 4, figsize=(12, 3))
        panels = [(image_clean, "aug-free",    "gray",  {}),
                  (image,       "augmented",   "gray",  {}),
                  (label,       "ground truth","tab10", {"vmin": 0, "vmax": num_classes - 1, "interpolation": "nearest"}),
                  (pred,        "prediction",  "tab10", {"vmin": 0, "vmax": num_classes - 1, "interpolation": "nearest"})]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        panels = [(image, "image",        "gray",  {}),
                  (label, "ground truth", "tab10", {"vmin": 0, "vmax": num_classes - 1, "interpolation": "nearest"}),
                  (pred,  "prediction",   "tab10", {"vmin": 0, "vmax": num_classes - 1, "interpolation": "nearest"})]
    for ax, (data, title, cmap, kwargs) in zip(axes, panels):
        ax.imshow(data, cmap=cmap, **kwargs)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_info(out_dir, checkpoint, cfg, ckpt, dataset_cfg, n_slices):
    train_dataset_cfg = ckpt.get("config", {}).get("dataset", {})
    train_augs = [
        a["name"] for a in (train_dataset_cfg.get("augmentations") or [])
        if a.get("enabled", True)
    ]
    info = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": {
            "path": checkpoint,
            "architecture": ckpt["architecture"],
            "arch_kwargs": ckpt["arch_kwargs"],
            "modalities": ckpt.get("modalities"),
            "epoch": ckpt.get("epoch"),
            "val_dice":   round(float(ckpt["val_dice"]),   4) if ckpt.get("val_dice")   is not None else None,
            "train_loss": round(float(ckpt["train_loss"]), 4) if ckpt.get("train_loss") is not None else None,
        },
        "inference": {
            "split": cfg["split"],
            "slices_saved": n_slices,
            "augmentations": "none",
            "device": cfg["device"],
        },
        "dataset": {
            "name": dataset_cfg["name"],
            "patients": dataset_cfg["splits"].get(cfg["split"]),
            "preprocessing": dataset_cfg["preprocessing"],
            "slicing": dataset_cfg["slicing"],
        },
        "training_augmentations": train_augs if train_augs else "none recorded",
    }
    with open(os.path.join(out_dir, "info.yaml"), "w") as f:
        yaml.dump(info, f, sort_keys=False, default_flow_style=False)


@torch.no_grad()
def infer(cfg, checkpoint=None):
    """Runs inference from a config dict. `checkpoint` overrides cfg["checkpoint"]. Returns the output folder."""
    device = get_device(cfg["device"])
    checkpoint = checkpoint or cfg["checkpoint"]
    model, ckpt = load_model(checkpoint, device)

    dataset_cfg = load_config(cfg["dataset_config"]) if cfg["dataset_config"] else ckpt["config"]["dataset"]
    loader = build_dataloader_from_config(dataset_cfg, cfg["split"], augment=True, return_clean=True,
                                          shuffle=False, batch_size=1, num_workers=cfg["num_workers"])
    ds, num_classes = loader.dataset, loader.get_out_channels()

    run_name = os.path.basename(os.path.dirname(project_path(checkpoint)))
    ckpt_name = os.path.splitext(os.path.basename(checkpoint))[0]
    out_dir = os.path.join(project_path(cfg["output_dir"]), run_name, ckpt_name)
    os.makedirs(out_dir, exist_ok=True)

    n = len(ds) if cfg["num_samples"] is None else min(cfg["num_samples"], len(ds))
    for i in np.linspace(0, len(ds) - 1, n).round().astype(int):
        sample = ds[i]
        # predict on the clean (aug-free) slice — augmented view is for visualization only
        img_input = sample.get("image_clean", sample["image"])
        pred = model(img_input[None].to(device)).argmax(1)[0].cpu()
        image_clean = sample["image_clean"][0] if "image_clean" in sample else None
        save_slice(sample["image"][0], sample["label"][0], pred, num_classes,
                   os.path.join(out_dir, f"slice_{i:04d}.png"),
                   image_clean=image_clean)

    save_info(out_dir, checkpoint, cfg, ckpt, dataset_cfg, n)
    print(f"- {n} slices saved in {out_dir}")
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    infer(load_config(args.config), checkpoint=args.checkpoint)
