"""
Training from a yaml config (configs/training/):

    python training/train.py --config configs/training/miniUNet-v1.yaml

Saves in models/<experiment.name>_<date>/: config.yaml, epoch_XXX.pt, last.pt, best.pt, history.png
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

from configs import load_config, save_config, project_path
from datasets.loaders import build_dataloader_from_config
from architectures import get_architecture

import torch
import matplotlib.pyplot as plt
from datetime import datetime

import monai.losses
from monai.metrics import DiceMetric
from monai.networks.utils import one_hot
from monai.utils import set_determinism

from tqdm import tqdm


DEFAULT_CONFIG = "configs/training/miniUNet-v1.yaml"


# ============================================================================
# Builders: config section -> object
# ============================================================================

def get_device(name="auto"):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def build_loaders(cfg, dataset_cfg):
    """Train loader (augmented) + validation loader (no augmentation, None if disabled)."""
    data, val = cfg["data"], cfg["validation"]
    loader_kwargs = {"batch_size": data["batch_size"], "num_workers": data["num_workers"]}
    train_loader = build_dataloader_from_config(dataset_cfg, data["train_split"], augment=True,
                                                shuffle=data["shuffle"], **loader_kwargs)
    val_loader = None
    if val["enabled"]:
        val_loader = build_dataloader_from_config(dataset_cfg, val["split"], augment=False,
                                                  shuffle=False, **loader_kwargs)
    return train_loader, val_loader


def build_model(cfg, loader):
    """in_channels / out_channels come from the loader, the rest from cfg["model"]["kwargs"].
    Returns the model and its arch_kwargs (saved in the checkpoints to rebuild it)."""
    arch_kwargs = {
        "in_channels": len(loader.get_modalities()),
        "out_channels": loader.get_out_channels(),  # background included
        **cfg["model"]["kwargs"],
    }
    return get_architecture(cfg["model"]["architecture"])(**arch_kwargs), arch_kwargs


def build_loss(cfg):
    return getattr(monai.losses, cfg["loss"]["name"])(**cfg["loss"]["kwargs"])


def build_optimizer(cfg, model):
    return getattr(torch.optim, cfg["optimizer"]["name"])(model.parameters(), **cfg["optimizer"]["kwargs"])


def build_scheduler(cfg, optimizer):
    if cfg["scheduler"]["name"] is None:
        return None
    return getattr(torch.optim.lr_scheduler, cfg["scheduler"]["name"])(optimizer, **cfg["scheduler"]["kwargs"])


# ============================================================================
# Evaluation
# ============================================================================

@torch.no_grad()
def evaluate(model, loader, device):
    """Mean Dice over the foreground classes (background excluded)."""
    model.eval()
    n = loader.get_out_channels()
    metric = DiceMetric(include_background=False, reduction="mean")
    for batch in loader:
        x, y = batch["image"].to(device), batch["label"].to(device)
        pred = model(x).argmax(1, keepdim=True)
        metric(one_hot(pred, n), one_hot(y, n))
    return metric.aggregate().item()


# ============================================================================
# Training
# ============================================================================

def make_run_dir(cfg, dataset_cfg):
    """models/<name>_<date>/ + config.yaml (training + dataset configs, to reproduce the run)."""
    run_name = f"{cfg['experiment']['name']}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = os.path.join(project_path(cfg["checkpoint"]["output_dir"]), run_name)
    os.makedirs(run_dir, exist_ok=True)
    save_config({"training": cfg, "dataset": dataset_cfg}, os.path.join(run_dir, "config.yaml"))
    return run_dir


def is_better(value, best, mode):
    return best is None or (value > best if mode == "max" else value < best)


def train(cfg):
    """Full training from a training config (dict). Returns the run folder and the history."""
    exp, ckpt_cfg = cfg["experiment"], cfg["checkpoint"]
    if exp["seed"] is not None:
        set_determinism(seed=exp["seed"])
    device = get_device(exp["device"])
    dataset_cfg = load_config(cfg["data"]["dataset_config"])
    train_loader, val_loader = build_loaders(cfg, dataset_cfg)
    print(f"- Loaders ok ({len(train_loader.dataset)} train slices)")

    model, arch_kwargs = build_model(cfg, train_loader)
    model = model.to(device)
    loss_fn = build_loss(cfg)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)
    print(f"- Model, Loss, Optimizer ok (device: {device})")

    run_dir = make_run_dir(cfg, dataset_cfg)
    print(f"- Checkpoints in {run_dir}")

    epochs = cfg["training"]["epochs"]
    history = []  # one dict of metrics per epoch
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False):
            x, y = batch["image"].to(device), batch["label"].to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if scheduler is not None:
            scheduler.step()

        metrics = {"epoch": epoch, "train_loss": epoch_loss / len(train_loader)}
        if val_loader is not None and epoch % cfg["validation"]["every_n_epochs"] == 0:
            metrics["val_dice"] = evaluate(model, val_loader, device)
        history.append(metrics)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items()))

        ckpt = {
            "architecture": cfg["model"]["architecture"],
            "arch_kwargs": arch_kwargs,
            "dataset": dataset_cfg["name"],
            "modalities": train_loader.get_modalities(),
            **metrics,
            "config": {"training": cfg, "dataset": dataset_cfg},
            "state_dict": model.state_dict(),
        }
        every = ckpt_cfg["save_every_n_epochs"]
        if every and epoch % every == 0:
            torch.save(ckpt, os.path.join(run_dir, f"epoch_{epoch:03d}.pt"))
        if ckpt_cfg["save_last"]:
            torch.save(ckpt, os.path.join(run_dir, "last.pt"))
        monitor = ckpt_cfg["monitor"]
        if ckpt_cfg["save_best"] and monitor in metrics and is_better(metrics[monitor], best, ckpt_cfg["mode"]):
            best = metrics[monitor]
            torch.save(ckpt, os.path.join(run_dir, "best.pt"))

    return run_dir, history


def plot_history(history, path=None):
    fig, ax = plt.subplots()
    ax.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], marker="o", label="train loss")
    val = [h for h in history if "val_dice" in h]
    if val:
        ax.plot([h["epoch"] for h in val], [h["val_dice"] for h in val], marker="o", label="val Dice")
    ax.set_xlabel("epoch")
    ax.legend()
    if path is not None:
        fig.savefig(path)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="training yaml (path from the project root)")
    args = parser.parse_args()

    run_dir, history = train(load_config(args.config))
    plot_history(history, os.path.join(run_dir, "history.png"))
    print(f"- Done, loss curve in {os.path.join(run_dir, 'history.png')}")
