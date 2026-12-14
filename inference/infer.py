"""
Inference: load a checkpoint, run on a dataset split, save PNGs + metrics + a summary.

    python inference/infer.py --config configs/inference/miniUNet-v1.yaml [--checkpoint models/<run>/best.pt]

Output:
    outputs/<run_name>/<ckpt_name>/slice_XXXX.png   aug-free | augmented | ground truth | prediction
    outputs/<run_name>/<ckpt_name>/metrics.png       bar chart (global per-class Dice) + heatmap (patient × class)
    outputs/<run_name>/<ckpt_name>/metrics.yaml      Dice scores (global, per patient, per class)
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
from inference.metrics import MetricsAccumulator, Dice3DAccumulator

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_CONFIG = "configs/inference/miniUNet-v1.yaml"
MODELS_DIR = "models"


def find_latest_checkpoint(models_dir="models", filename="best.pt") -> str:
    """Returns <models_dir>/<latest_run>/<filename>. Runs are sorted by name (timestamp suffix)."""
    root = project_path(models_dir)
    runs = sorted(
        (d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))),
        reverse=True,
    )
    if not runs:
        raise FileNotFoundError(f"No run folders found in {root}")
    path = os.path.join(models_dir, runs[0], filename)
    if not os.path.exists(project_path(path)):
        raise FileNotFoundError(f"Latest run '{runs[0]}' has no '{filename}'")
    return path


def _is_placeholder(checkpoint: str | None) -> bool:
    """True when the checkpoint value is unset or still the config template."""
    return not checkpoint or "<" in checkpoint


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


def save_metrics(out_dir: str, metrics: dict):
    with open(os.path.join(out_dir, "metrics.yaml"), "w") as f:
        yaml.dump(metrics, f, sort_keys=False, default_flow_style=False)


def save_metrics_plots(out_dir: str, metrics: dict):
    """Two-panel figure: global per-class Dice (bar) + per-patient × per-class Dice (heatmap)."""
    global_pc = metrics["global"]["per_class"]
    class_names = list(global_pc.keys())
    global_scores = [global_pc[c] for c in class_names]

    patients = sorted(metrics["per_patient"].keys(), key=lambda x: int(x) if x.isdigit() else x)
    matrix = np.array([
        [metrics["per_patient"][p]["per_class"][c] for c in class_names]
        for p in patients
    ])  # (n_patients, n_classes)

    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, len(patients) * 0.6 + 2)))

    # --- left: global per-class Dice bar chart ---
    ax = axes[0]
    colors = [plt.cm.tab10(i) for i in range(len(class_names))]
    bars = ax.bar(class_names, global_scores, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Dice score")
    ax.set_title("Global Dice per class")
    mean_fg = metrics["global"]["mean_dice_fg"]
    ax.axhline(mean_fg, color="dimgray", linestyle="--", linewidth=1, label=f"mean fg = {mean_fg:.3f}")
    ax.legend(fontsize=8)
    for bar, score in zip(bars, global_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                f"{score:.3f}", ha="center", va="bottom", fontsize=8)

    # --- right: per-patient heatmap ---
    ax = axes[1]
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=25, ha="right", fontsize=9)
    ax.set_yticks(range(len(patients)))
    ax.set_yticklabels([
        f"patient {p}  ({metrics['per_patient'][p]['mean_dice_fg']:.2f})"
        for p in patients
    ], fontsize=8)
    ax.set_title("Dice per patient × class")
    for i in range(len(patients)):
        for j in range(len(class_names)):
            v = matrix[i, j]
            text_color = "black" if 0.25 < v < 0.80 else "white"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color=text_color)
    plt.colorbar(im, ax=ax, label="Dice", fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "metrics.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_info(out_dir, checkpoint, cfg, ckpt, dataset_cfg, n_slices, metrics=None):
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
            "mean_dice_fg": metrics["global"]["mean_dice_fg"] if metrics else None,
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
    checkpoint = checkpoint or cfg.get("checkpoint")
    if _is_placeholder(checkpoint):
        checkpoint = find_latest_checkpoint(MODELS_DIR)
        print(f"- no checkpoint specified, using latest: {checkpoint}")
    model, ckpt = load_model(checkpoint, device)

    dataset_cfg = load_config(cfg["dataset_config"]) if cfg["dataset_config"] else ckpt["config"]["dataset"]
    loader = build_dataloader_from_config(dataset_cfg, cfg["split"], augment=True, return_clean=True,
                                          shuffle=False, batch_size=1, num_workers=cfg["num_workers"])
    ds, num_classes = loader.dataset, loader.get_out_channels()
    class_names = loader.get_class_names()

    run_name = os.path.basename(os.path.dirname(project_path(checkpoint)))
    ckpt_name = os.path.splitext(os.path.basename(checkpoint))[0]
    out_dir = os.path.join(project_path(cfg["output_dir"]), run_name, ckpt_name)
    os.makedirs(out_dir, exist_ok=True)

    # Evenly-spaced indices for visualization (all slices are used for metrics)
    n_total = len(ds)
    n_vis = n_total if cfg.get("num_samples") is None else min(cfg["num_samples"], n_total)
    vis_set = set(np.linspace(0, n_total - 1, n_vis).round().astype(int))

    # Map volume index → patient ID (order matches source.files(split))
    patient_list = list(loader.source.splits.get(cfg["split"], range(n_total)))
    accumulator = MetricsAccumulator(num_classes, class_names)
    acc3d = Dice3DAccumulator(num_classes, class_names)
    n_saved = 0

    for i in range(n_total):
        sample = ds[i]
        img_input = sample.get("image_clean", sample["image"])
        pred = model(img_input[None].to(device)).argmax(1)[0].cpu()

        # Dice on the clean (aug-free) label — consistent with clean-image prediction
        v, _ = ds.index[i]
        label_gt = sample.get("label_clean", sample["label"])[0]
        accumulator.update(patient_list[v], pred, label_gt)
        acc3d.update(patient_list[v], pred, label_gt)

        if i in vis_set:
            image_clean = sample["image_clean"][0] if "image_clean" in sample else None
            save_slice(sample["image"][0], sample["label"][0], pred, num_classes,
                       os.path.join(out_dir, f"slice_{i:04d}.png"),
                       image_clean=image_clean)
            n_saved += 1

    metrics = accumulator.compute()
    metrics["dice_3d"] = acc3d.compute()
    save_metrics(out_dir, metrics)
    save_metrics_plots(out_dir, metrics)
    save_info(out_dir, checkpoint, cfg, ckpt, dataset_cfg, n_saved, metrics)

    g = metrics["global"]
    g3d = metrics["dice_3d"]["global"]
    print(f"- {n_saved} slices saved in {out_dir}")
    print(f"- mean Dice 2D (fg): {g['mean_dice_fg']:.4f}  ({g['n_patients']} patients, {n_total} slices)")
    print("  per class 2D: " + ", ".join(f"{k}={v:.4f}" for k, v in g["per_class"].items()))
    print(f"- mean Dice 3D (fg): {g3d['mean_dice_fg']:.4f}")
    print("  per class 3D: " + ", ".join(f"{k}={v:.4f}" for k, v in g3d["per_class"].items()))
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    infer(load_config(args.config), checkpoint=args.checkpoint)
