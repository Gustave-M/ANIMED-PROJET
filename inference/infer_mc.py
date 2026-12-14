"""
Monte Carlo inference: TTA / TTD / TTA+TTD uncertainty estimation for MiniUNet2D.

    python inference/infer_mc.py --config configs/inference/miniUNet-v1-mc.yaml [--checkpoint models/<run>/best.pt]

Output folder: outputs/<run_name>/<ckpt_name>_mc_N<n_samples>/
    slice_XXXX.png   per-slice figure (modes × 4 columns)
    summary.png      Dice comparison chart + 3 representative slice panels
    metrics.yaml     all modes + all patients
    info.yaml        run metadata
"""

import argparse
import csv
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib import gridspec
from matplotlib.lines import Line2D

from architectures import get_architecture
from configs import load_config, project_path
from datasets.loaders import build_dataloader_from_config
from inference.mc_inference import TTAAugmenter, mc_predict
from inference.metrics import (
    DiagnosticAccumulator,
    Dice3DAccumulator,
    MetricsAccumulator,
    dice_per_class,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = "configs/inference/miniUNet-v1-mc.yaml"

MODES = ["baseline", "ttd", "tta", "tta+ttd"]

MODE_LABELS = {
    "baseline": "Baseline",
    "ttd": "TTD - Epistemic",
    "tta": "TTA - Aleatoric",
    "tta+ttd": "TTA+TTD - Hybrid",
}

MODE_COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]


# ---------------------------------------------------------------------------
# Utility helpers (mirrors infer.py patterns)
# ---------------------------------------------------------------------------


def find_latest_checkpoint(
    models_dir: str = "models", filename: str = "best.pt"
) -> str:
    """Return <models_dir>/<latest_run>/<filename>. Runs sorted by name (timestamp suffix)."""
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


def get_device(name: str = "auto") -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def load_model(checkpoint_path: str, device: str = "cpu"):
    """Rebuild model from checkpoint. Returns (model, checkpoint_dict)."""
    ckpt = torch.load(project_path(checkpoint_path), map_location=device)
    model = get_architecture(ckpt["architecture"])(**ckpt["arch_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------


def save_slice_fig(
    out_path: str,
    image: np.ndarray,
    label: np.ndarray,
    results: dict,
    num_classes: int,
    modes_to_run: list,
    slice_dice: dict,
    class_names: list | None = None,
    slice_idx: int = 0,
) -> None:
    """Save a per-slice figure.

    Layout: 2 rows × (2 + n_modes) columns
      Row 0  "Prediction" : Input | GT | mode_0 pred | mode_1 pred | ...
      Row 1  "Uncertainty": (-)   | (-)| mode_0 unc  | mode_1 unc  | ...

    Columns are titled with the mode name.  Baseline has no uncertainty map.
    Per-class Dice scores are annotated inside each prediction cell.
    All uncertainty heatmaps share the same colorbar.
    """
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]
    fg_names = [c for c in class_names if c != "background"]

    n_modes = len(modes_to_run)
    n_cols = 2 + n_modes
    fig_w = max(14, 3.0 * n_cols)

    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=(fig_w, 7.0),
        gridspec_kw={"wspace": 0.06, "hspace": 0.28},
    )

    fig.suptitle(f"Slice {slice_idx:04d}", fontsize=12, fontweight="bold", y=1.02)

    # Row labels (left side of col 0)
    for row, lbl in enumerate(["Prediction", "Uncertainty\n(entropy)"]):
        axes[row, 0].set_ylabel(
            lbl,
            fontsize=9,
            fontweight="bold",
            labelpad=6,
            rotation=90,
            va="center",
        )

    # --- Col 0: Input (prediction row only) ---
    axes[0, 0].set_title("Input", fontsize=10, pad=5)
    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].axis("off")
    axes[1, 0].axis("off")

    # --- Col 1: Ground Truth (prediction row only) ---
    axes[0, 1].set_title("Ground Truth", fontsize=10, pad=5)
    axes[0, 1].imshow(
        label, cmap="tab10", vmin=0, vmax=num_classes - 1, interpolation="nearest"
    )
    axes[0, 1].axis("off")
    axes[1, 1].axis("off")

    # --- Cols 2+: one column per mode ---
    last_unc_im = None
    unc_axes = []

    for col_offset, mode in enumerate(modes_to_run):
        col = 2 + col_offset
        pred_np, uncertainty_np = results[mode]
        color = MODE_COLORS[col_offset % len(MODE_COLORS)]

        # Column title (colored by mode)
        axes[0, col].set_title(
            MODE_LABELS.get(mode, mode),
            fontsize=9,
            pad=5,
            color=color,
            fontweight="bold",
        )

        # Row 0 — prediction
        axes[0, col].imshow(
            pred_np, cmap="tab10", vmin=0, vmax=num_classes - 1, interpolation="nearest"
        )
        dc = slice_dice[mode]
        fg_scores = [dc.get(c, 0.0) for c in fg_names]
        dice_fg = float(np.mean(fg_scores)) if fg_scores else 0.0
        label_lines = [f"fg: {dice_fg:.3f}"] + [
            f"{c[:7]}={dc.get(c, 0.0):.2f}" for c in fg_names
        ]
        axes[0, col].text(
            0.5,
            0.01,
            "\n".join(label_lines),
            transform=axes[0, col].transAxes,
            ha="center",
            va="bottom",
            fontsize=6,
            color="white",
            bbox={"boxstyle": "round,pad=0.2", "fc": "black", "alpha": 0.55},
        )
        axes[0, col].axis("off")

        # Row 1 — uncertainty heatmap (or placeholder for baseline)
        if mode == "baseline":
            axes[1, col].set_facecolor("#f0f0f0")
            axes[1, col].text(
                0.5,
                0.5,
                "no uncertainty\n(single pass)",
                transform=axes[1, col].transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color="#999999",
            )
            axes[1, col].axis("off")
        else:
            im = axes[1, col].imshow(uncertainty_np, cmap="hot", vmin=0, vmax=1)
            axes[1, col].axis("off")
            last_unc_im = im
            unc_axes.append(axes[1, col])

    # Shared colorbar anchored to all uncertainty axes
    if last_unc_im is not None and unc_axes:
        plt.colorbar(
            last_unc_im,
            ax=unc_axes,
            label="Normalized entropy",
            fraction=0.04,
            pad=0.02,
            shrink=0.85,
        )

    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def save_summary(
    out_dir: str,
    all_metrics: dict,
    modes_to_run: list,
    class_names: list,
    sample_results: list,
    ckpt_info: dict,
) -> None:
    """Save summary.png: grouped Dice bar chart + 2D table + 3D table.

    Args:
        out_dir        : output directory.
        all_metrics    : {mode: compute() output} — each mode must have a "dice_3d" key.
        modes_to_run   : ordered list of modes.
        class_names    : list of class name strings.
        sample_results : list of (img_np, label_np, results_dict, slice_dice_dict, slice_idx).
        ckpt_info      : dict with keys checkpoint, architecture, arch_kwargs, epoch, val_dice.
    """
    fig = plt.figure(figsize=(14, 11))
    gs = gridspec.GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[0.56, 0.22, 0.22],
        hspace=0.55,
    )

    # ---- Top section: grouped bar chart ----------------------------------------
    ax_bar = fig.add_subplot(gs[0])

    n_classes = len(class_names)
    n_modes = len(modes_to_run)
    bar_width = 0.7 / n_modes
    x = np.arange(n_classes)

    for i, mode in enumerate(modes_to_run):
        color = MODE_COLORS[i % len(MODE_COLORS)]
        global_pc = all_metrics[mode]["global"]["per_class"]
        scores_2d = [global_pc.get(c, 0.0) for c in class_names]
        offsets = x + (i - n_modes / 2.0 + 0.5) * bar_width

        # 2D bars with score annotation
        bars = ax_bar.bar(
            offsets,
            scores_2d,
            bar_width,
            label=MODE_LABELS.get(mode, mode),
            color=color,
        )
        for bar, score in zip(bars, scores_2d):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{score:.3f}",
                ha="center",
                va="bottom",
                fontsize=6,
            )

        # 2D mean fg: dashed horizontal line
        mean_fg_2d = all_metrics[mode]["global"]["mean_dice_fg"]
        ax_bar.axhline(
            mean_fg_2d, color=color, linestyle="--", linewidth=0.9, alpha=0.7
        )

        # 3D diamond markers + dotted mean fg line
        d3d_global = all_metrics[mode].get("dice_3d", {}).get("global", {})
        if d3d_global:
            scores_3d = [d3d_global["per_class"].get(c, 0.0) for c in class_names]
            ax_bar.plot(
                offsets,
                scores_3d,
                marker="D",
                color=color,
                linestyle="None",
                markersize=5,
                zorder=5,
                markeredgewidth=0.6,
                markeredgecolor="white",
                label="_nolegend_",
            )
            mean_fg_3d = d3d_global.get("mean_dice_fg", 0.0)
            ax_bar.axhline(
                mean_fg_3d, color=color, linestyle=":", linewidth=1.0, alpha=0.7
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(class_names, fontsize=9)
    ax_bar.set_ylim(0, 1.15)
    ax_bar.set_ylabel("Dice score", fontsize=9)
    ax_bar.set_title(
        "Dice per class — MC mode comparison  (bars = 2D slice-avg  ·  ◆ = 3D volumetric)",
        fontsize=11,
    )

    # Legend: mode bars + 3D/line markers explanation
    handles, _labels = ax_bar.get_legend_handles_labels()
    extra = [
        Line2D(
            [0],
            [0],
            marker="D",
            color="gray",
            linestyle="None",
            markersize=5,
            label="3D volumetric (◆)",
        ),
        Line2D(
            [0],
            [0],
            color="gray",
            linestyle="--",
            linewidth=0.9,
            alpha=0.7,
            label="mean fg 2D (--)",
        ),
        Line2D(
            [0],
            [0],
            color="gray",
            linestyle=":",
            linewidth=1.0,
            alpha=0.7,
            label="mean fg 3D (···)",
        ),
    ]
    ax_bar.legend(handles=handles + extra, fontsize=8, loc="upper right")

    # Checkpoint subtitle
    ckpt_basename = os.path.basename(str(ckpt_info.get("checkpoint", "")))
    arch = ckpt_info.get("architecture", "?")
    epoch = ckpt_info.get("epoch", "?")
    val_dice_val = ckpt_info.get("val_dice")
    val_dice_str = f"{val_dice_val:.4f}" if val_dice_val is not None else "n/a"
    ax_bar.set_xlabel(
        f"checkpoint: {ckpt_basename}  |  arch: {arch}  |  epoch: {epoch}  |  val_dice: {val_dice_str}",
        fontsize=8,
        labelpad=8,
    )

    # ---- Middle section: 2D table ----------------------------------------------
    ax_2d = fig.add_subplot(gs[1])
    ax_2d.axis("off")
    ax_2d.set_title("2D Dice — slice-averaged", fontsize=8, fontweight="bold", pad=4)

    col_labels_2d = ["Mode", "fg mean"] + class_names
    table_data_2d = []
    for mode in modes_to_run:
        g = all_metrics[mode]["global"]
        row = [MODE_LABELS.get(mode, mode), f"{g['mean_dice_fg']:.4f}"]
        for c in class_names:
            row.append(f"{g['per_class'].get(c, 0.0):.4f}")
        table_data_2d.append(row)

    tbl_2d = ax_2d.table(
        cellText=table_data_2d,
        colLabels=col_labels_2d,
        loc="center",
        cellLoc="center",
    )
    tbl_2d.auto_set_font_size(False)
    tbl_2d.set_fontsize(8)
    tbl_2d.scale(1.0, 1.4)

    # ---- Bottom section: 3D table ----------------------------------------------
    ax_3d = fig.add_subplot(gs[2])
    ax_3d.axis("off")
    ax_3d.set_title("3D Dice — volumetric", fontsize=8, fontweight="bold", pad=4)

    col_labels_3d = ["Mode", "fg mean"] + class_names
    table_data_3d = []
    for mode in modes_to_run:
        d3d = all_metrics[mode].get("dice_3d", {}).get("global", {})
        row = [MODE_LABELS.get(mode, mode), f"{d3d.get('mean_dice_fg', 0.0):.4f}"]
        for c in class_names:
            row.append(f"{d3d.get('per_class', {}).get(c, 0.0):.4f}")
        table_data_3d.append(row)

    tbl_3d = ax_3d.table(
        cellText=table_data_3d,
        colLabels=col_labels_3d,
        loc="center",
        cellLoc="center",
    )
    tbl_3d.auto_set_font_size(False)
    tbl_3d.set_fontsize(8)
    tbl_3d.scale(1.0, 1.4)

    fig.savefig(os.path.join(out_dir, "summary.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_diagnostics_fig(
    out_dir: str,
    all_metrics: dict,
    modes_to_run: list,
    class_names: list,
    ckpt_info: dict,
) -> None:
    """Save diagnostics.png: 4-row figure with precision/recall, hallucination/miss,
    Dice distribution, and over-seg/specificity table per class and mode.

    Args:
        out_dir       : output directory.
        all_metrics   : {mode: compute() output} — each mode must have a "diagnostics" key.
        modes_to_run  : ordered list of modes.
        class_names   : list of class name strings (including background).
        ckpt_info     : dict with keys checkpoint, architecture, epoch, val_dice.
    """
    from matplotlib.patches import Patch

    n_modes = len(modes_to_run)
    n_classes = len(class_names)

    fig = plt.figure(figsize=(14, 16))
    gs = gridspec.GridSpec(
        4,
        1,
        figure=fig,
        height_ratios=[1, 1, 1, 0.9],
        hspace=0.5,
    )

    # ---- Shared x positions for class groupings --------------------------------
    x = np.arange(n_classes)
    group_width = 0.8  # fraction of a class slot used by all bars in a group

    # =========================================================================
    # Row 0 — Precision vs Recall grouped bars
    # =========================================================================
    ax_pr = fig.add_subplot(gs[0])
    ax_pr.set_title(
        "Precision / Recall per class — MC mode comparison",
        fontsize=11,
    )

    # Each mode has 2 sub-bars (precision + recall).  Total bars per class group = n_modes * 2.
    n_subbars = n_modes * 2
    bar_w = group_width / n_subbars

    for i, mode in enumerate(modes_to_run):
        color = MODE_COLORS[i % len(MODE_COLORS)]
        diag_global = all_metrics[mode]["diagnostics"]["global"]["per_class"]

        prec_vals = [diag_global.get(c, {}).get("precision", 0.0) for c in class_names]
        rec_vals = [diag_global.get(c, {}).get("recall", 0.0) for c in class_names]

        # Offset within the group: precision bar first, then recall bar
        offset_prec = x + (-n_subbars / 2.0 + 2 * i + 0.5) * bar_w
        offset_rec = x + (-n_subbars / 2.0 + 2 * i + 1.5) * bar_w

        bars_p = ax_pr.bar(offset_prec, prec_vals, bar_w, color=color, label=MODE_LABELS.get(mode, mode))
        bars_r = ax_pr.bar(offset_rec, rec_vals, bar_w, color=color, hatch="///", alpha=0.75, label="_nolegend_")

        for bar, v in zip(bars_p, prec_vals):
            ax_pr.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{v:.2f}",
                ha="center", va="bottom", fontsize=6,
            )
        for bar, v in zip(bars_r, rec_vals):
            ax_pr.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{v:.2f}",
                ha="center", va="bottom", fontsize=6,
            )

    ax_pr.set_xticks(x)
    ax_pr.set_xticklabels(class_names, fontsize=9)
    ax_pr.set_ylim(0, 1.25)
    ax_pr.set_ylabel("Score", fontsize=9)

    # Legend: mode colours + solid/hatched style explanations
    mode_handles, mode_labels = ax_pr.get_legend_handles_labels()
    style_extras = [
        Patch(facecolor="gray", label="Precision (solid)"),
        Patch(facecolor="gray", hatch="///", alpha=0.75, label="Recall (///)"),
    ]
    ax_pr.legend(
        handles=mode_handles + style_extras,
        fontsize=7,
        loc="upper right",
        ncol=2,
    )

    # =========================================================================
    # Row 1 — Hallucination vs Miss counts
    # =========================================================================
    ax_hm = fig.add_subplot(gs[1])
    ax_hm.set_title(
        "Hallucination (gt−pred+) vs Miss (gt+pred−) slices per class",
        fontsize=11,
    )

    n_subbars_hm = n_modes * 2
    bar_w_hm = group_width / n_subbars_hm

    for i, mode in enumerate(modes_to_run):
        color = MODE_COLORS[i % len(MODE_COLORS)]
        diag_global = all_metrics[mode]["diagnostics"]["global"]["per_class"]

        hall_vals = [diag_global.get(c, {}).get("hallucination_count", 0) for c in class_names]
        miss_vals = [diag_global.get(c, {}).get("miss_count", 0) for c in class_names]

        offset_hall = x + (-n_subbars_hm / 2.0 + 2 * i + 0.5) * bar_w_hm
        offset_miss = x + (-n_subbars_hm / 2.0 + 2 * i + 1.5) * bar_w_hm

        bars_h = ax_hm.bar(offset_hall, hall_vals, bar_w_hm, color=color, label=MODE_LABELS.get(mode, mode))
        bars_m = ax_hm.bar(offset_miss, miss_vals, bar_w_hm, color=color, hatch="xxx", alpha=0.75, label="_nolegend_")

        for bar, v in zip(bars_h, hall_vals):
            ax_hm.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(int(v)),
                ha="center", va="bottom", fontsize=6,
            )
        for bar, v in zip(bars_m, miss_vals):
            ax_hm.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(int(v)),
                ha="center", va="bottom", fontsize=6,
            )

    ax_hm.set_xticks(x)
    ax_hm.set_xticklabels(class_names, fontsize=9)
    ax_hm.set_ylabel("Slice count", fontsize=9)
    ax_hm.yaxis.get_major_locator().set_params(integer=True)

    hm_mode_handles, _ = ax_hm.get_legend_handles_labels()
    hm_style_extras = [
        Patch(facecolor="gray", label="Hallucination (solid)"),
        Patch(facecolor="gray", hatch="xxx", alpha=0.75, label="Miss (xxx)"),
    ]
    ax_hm.legend(
        handles=hm_mode_handles + hm_style_extras,
        fontsize=7,
        loc="upper right",
        ncol=2,
    )

    # =========================================================================
    # Row 2 — Dice distribution (manual box-ish view)
    # =========================================================================
    ax_dice = fig.add_subplot(gs[2])
    ax_dice.set_title(
        "Dice distribution per class across slices (median ● , p25–p75 band, min/max whiskers)",
        fontsize=11,
    )

    # Group width per class, offset each mode within the group
    group_w_dice = 0.75
    slot_w = group_w_dice / n_modes

    for i, mode in enumerate(modes_to_run):
        color = MODE_COLORS[i % len(MODE_COLORS)]
        diag_global = all_metrics[mode]["diagnostics"]["global"]["per_class"]

        for j, cname in enumerate(class_names):
            dd = diag_global.get(cname, {}).get("dice_distribution", {})
            if not dd:
                continue
            x_pos = j + (-n_modes / 2.0 + i + 0.5) * slot_w

            d_min = dd.get("min", 0.0)
            d_max = dd.get("max", 0.0)
            d_p25 = dd.get("p25", 0.0)
            d_p75 = dd.get("p75", 0.0)
            d_med = dd.get("median", 0.0)

            # Whisker: min to max
            ax_dice.plot([x_pos, x_pos], [d_min, d_max], color=color, linewidth=1.0, zorder=2)
            # IQR bar: p25 to p75 (thicker)
            ax_dice.plot([x_pos, x_pos], [d_p25, d_p75], color=color, linewidth=4.5, zorder=3, solid_capstyle="butt")
            # Median dot
            ax_dice.plot(x_pos, d_med, "o", color=color, markersize=5, zorder=4,
                         markeredgecolor="white", markeredgewidth=0.5,
                         label=MODE_LABELS.get(mode, mode) if j == 0 else "_nolegend_")

    ax_dice.set_xticks(np.arange(n_classes))
    ax_dice.set_xticklabels(class_names, fontsize=9)
    ax_dice.set_ylim(-0.05, 1.05)
    ax_dice.set_ylabel("Dice", fontsize=9)
    ax_dice.legend(fontsize=7, loc="lower right")

    # =========================================================================
    # Row 3 — Over-seg ratio | Specificity table
    # =========================================================================
    ax_tbl = fig.add_subplot(gs[3])
    ax_tbl.axis("off")
    ax_tbl.set_title(
        "Over-seg ratio (pred/gt) | Specificity — per class",
        fontsize=10,
        fontweight="bold",
        pad=4,
    )

    col_labels = ["Mode"] + class_names
    table_data = []
    cell_colors = []

    for mode in modes_to_run:
        diag_global = all_metrics[mode]["diagnostics"]["global"]["per_class"]
        row = [MODE_LABELS.get(mode, mode)]
        row_colors = ["#f0f0f0"]  # header cell color for mode name
        for cname in class_names:
            pc = diag_global.get(cname, {})
            over_seg = pc.get("over_seg_ratio")
            spec = pc.get("specificity", 0.0)
            if over_seg is None:
                cell_text = f"— | {spec:.3f}"
                bg = "white"
            else:
                cell_text = f"{over_seg:.2f} | {spec:.3f}"
                if over_seg > 1.2:
                    bg = "#fde0dc"
                elif over_seg < 0.8:
                    bg = "#dce7fd"
                else:
                    bg = "white"
            row.append(cell_text)
            row_colors.append(bg)
        table_data.append(row)
        cell_colors.append(row_colors)

    tbl = ax_tbl.table(
        cellText=table_data,
        colLabels=col_labels,
        cellColours=cell_colors,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    tbl.scale(1.0, 1.4)

    # ---- Footer ----------------------------------------------------------------
    ckpt_basename = os.path.basename(str(ckpt_info.get("checkpoint", "")))
    arch = ckpt_info.get("architecture", "?")
    epoch = ckpt_info.get("epoch", "?")
    val_dice_val = ckpt_info.get("val_dice")
    val_dice_str = f"{val_dice_val:.4f}" if val_dice_val is not None else "n/a"
    fig.text(
        0.5,
        0.01,
        f"checkpoint: {ckpt_basename}  |  arch: {arch}  |  epoch: {epoch}  |  val_dice: {val_dice_str}",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#555555",
    )

    fig.savefig(os.path.join(out_dir, "diagnostics.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_metrics(
    out_dir: str,
    all_metrics: dict,
    modes_to_run: list,
    n_mc_samples: int,
) -> None:
    """Write metrics.yaml with per-mode global + per-patient results."""
    doc = {
        "n_mc_samples": n_mc_samples,
        "modes": modes_to_run,
    }
    for mode in modes_to_run:
        doc[mode] = all_metrics[mode]
    with open(os.path.join(out_dir, "metrics.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(doc, f, sort_keys=False, default_flow_style=False)


def save_per_slice_csv(out_dir: str, diag: dict, modes_to_run: list) -> None:
    """Write per_slice_metrics.csv with one row per (mode, patient, slice, class).

    Columns: mode, patient_id, slice_idx, class_idx, class_name,
             gt_area, pred_area, tp, fp, fn, dice.
    """
    path = os.path.join(out_dir, "per_slice_metrics.csv")
    fieldnames = [
        "mode",
        "patient_id",
        "slice_idx",
        "class_idx",
        "class_name",
        "gt_area",
        "pred_area",
        "tp",
        "fp",
        "fn",
        "dice",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for mode in modes_to_run:
            for row in diag[mode].iter_csv_rows():
                writer.writerow({"mode": mode, **row})


def save_info(
    out_dir: str,
    cfg: dict,
    ckpt: dict,
    dataset_cfg: dict,
    n_total_slices: int,
    modes_to_run: list,
    all_metrics: dict,
) -> None:
    """Write info.yaml with run metadata and per-mode result summary."""
    results_summary = {}
    for mode in modes_to_run:
        g = all_metrics[mode]["global"]
        results_summary[mode] = {
            "mean_dice_fg": g["mean_dice_fg"],
            "per_class": g["per_class"],
        }

    info = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": {
            "path": str(cfg.get("checkpoint", "")),
            "architecture": ckpt["architecture"],
            "arch_kwargs": ckpt["arch_kwargs"],
            "epoch": ckpt.get("epoch"),
            "val_dice": (
                round(float(ckpt["val_dice"]), 4)
                if ckpt.get("val_dice") is not None
                else None
            ),
            "train_loss": (
                round(float(ckpt["train_loss"]), 4)
                if ckpt.get("train_loss") is not None
                else None
            ),
        },
        "mc_settings": {
            "n_mc_samples": cfg.get("n_mc_samples", 20),
            "ttd_dropout_p": cfg.get("ttd_dropout_p", 0.5),
            "modes": modes_to_run,
        },
        "dataset": {
            "name": dataset_cfg.get("name"),
            "split": cfg.get("split", "train"),
            "splits": dataset_cfg.get("splits"),
            "n_total_slices": n_total_slices,
            "preprocessing": dataset_cfg.get("preprocessing"),
        },
        "results_summary": results_summary,
    }
    with open(os.path.join(out_dir, "info.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(info, f, sort_keys=False, default_flow_style=False)


# ---------------------------------------------------------------------------
# Main inference function
# ---------------------------------------------------------------------------


def infer_mc(cfg: dict, checkpoint: str | None = None) -> str:
    """Run MC inference from a config dict.

    Args:
        cfg        : loaded config dictionary.
        checkpoint : path override (takes precedence over cfg["checkpoint"]).

    Returns:
        Path to the output directory.
    """
    device = get_device(cfg.get("device", "auto"))
    checkpoint = checkpoint or cfg.get("checkpoint", "")
    if not checkpoint or "<" in checkpoint:
        checkpoint = find_latest_checkpoint()

    model, ckpt = load_model(checkpoint, device)
    trained_dropout = ckpt["arch_kwargs"].get("dropout", 0.0)
    n_samples = cfg.get("n_mc_samples", 20)
    dropout_p = cfg.get("ttd_dropout_p", 0.5)
    modes_to_run = cfg.get("modes", MODES)

    if any("ttd" in m for m in modes_to_run) and trained_dropout == 0.0:
        print(
            f"WARNING: model trained with dropout=0.0. "
            f"TTD overrides to p={dropout_p} at test time."
        )
        print("         Retrain with dropout>0 for calibrated epistemic uncertainty.")

    # Build aug-free dataloader.
    if cfg.get("dataset_config"):
        dataset_cfg = load_config(cfg["dataset_config"])
    else:
        dataset_cfg = ckpt["config"]["dataset"]

    loader = build_dataloader_from_config(
        dataset_cfg,
        cfg.get("split", "train"),
        augment=False,
        return_clean=False,
        shuffle=False,
        batch_size=1,
        num_workers=cfg.get("num_workers", 1),
    )
    ds = loader.dataset
    num_classes = loader.get_out_channels()
    class_names = loader.get_class_names()

    # TTA augmenter.
    tta_cfg = cfg.get("tta_augmentations", {})
    gamma_range = tta_cfg.get("gamma_range", [0.8, 1.2])
    augmenter = TTAAugmenter(
        flip_prob=tta_cfg.get("flip_prob", 0.5),
        rot90_prob=tta_cfg.get("rot90_prob", 0.5),
        rotation_prob=tta_cfg.get("rotation_prob", 0.3),
        rotation_range=tta_cfg.get("rotation_range", 0.26),
        zoom_prob=tta_cfg.get("zoom_prob", 0.3),
        zoom_min=tta_cfg.get("zoom_min", 0.9),
        zoom_max=tta_cfg.get("zoom_max", 1.1),
        noise_prob=tta_cfg.get("noise_prob", 0.2),
        noise_std=tta_cfg.get("noise_std", 0.02),
        contrast_prob=tta_cfg.get("contrast_prob", 0.2),
        gamma_min=gamma_range[0],
        gamma_max=gamma_range[1],
    )

    # Output directory.
    run_name = os.path.basename(os.path.dirname(project_path(checkpoint)))
    ckpt_name = os.path.splitext(os.path.basename(checkpoint))[0]
    out_dir = os.path.join(
        project_path(cfg.get("output_dir", "outputs")),
        run_name,
        f"{ckpt_name}_mc_N{n_samples}",
    )
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output: {out_dir}")

    # Slice selection.
    n_total = len(ds)
    slices_cfg = cfg.get("slices", None)
    if slices_cfg is None:
        n_vis = cfg.get("num_vis_slices", n_total)
        if n_vis is None:
            n_vis = n_total
        vis_set = set(
            np.linspace(0, n_total - 1, min(n_vis, n_total)).round().astype(int)
        )
    else:
        vis_set = set(slices_cfg)

    patient_list = list(loader.source.splits.get(cfg.get("split", "train"), []))
    accumulators = {
        mode: MetricsAccumulator(num_classes, class_names) for mode in modes_to_run
    }
    acc3d = {mode: Dice3DAccumulator(num_classes, class_names) for mode in modes_to_run}
    diag = {
        mode: DiagnosticAccumulator(num_classes, class_names) for mode in modes_to_run
    }

    n_saved = 0
    sample_results_for_summary = []
    SUMMARY_SAMPLE_COUNT = 3

    print(
        f"Running {len(modes_to_run)} modes × N={n_samples} MC on {n_total} slices..."
    )

    for i in range(n_total):
        sample = ds[i]
        image_cpu = sample["image"]  # (C, H, W) float
        label_cpu = sample["label"][0]  # (H, W) int

        v, slice_idx = ds.index[i]
        patient_id = patient_list[v] if v < len(patient_list) else v

        image_dev = image_cpu.to(device)

        slice_results = {}  # mode -> (pred_np, uncertainty_np)
        slice_dice = {}  # mode -> {class_name: score}

        for mode in modes_to_run:
            pred, _probs_mean, uncertainty = mc_predict(
                model,
                image_dev,
                n_samples=n_samples,
                mode=mode,
                augmenter=augmenter,
                dropout_p=dropout_p,
            )
            pred_cpu = pred.cpu()
            unc_cpu = uncertainty.cpu()
            dice_scores = dice_per_class(pred_cpu, label_cpu, num_classes)
            slice_dice[mode] = {
                class_names[c]: round(dice_scores[c], 4) for c in range(num_classes)
            }
            accumulators[mode].update(patient_id, pred_cpu, label_cpu)
            acc3d[mode].update(patient_id, pred_cpu, label_cpu)
            diag[mode].update(patient_id, slice_idx, pred_cpu, label_cpu)
            slice_results[mode] = (pred_cpu.numpy(), unc_cpu.numpy())

        if i in vis_set:
            img_np = image_cpu[0].numpy()
            label_np = label_cpu.numpy()
            save_slice_fig(
                os.path.join(out_dir, f"slice_{i:04d}.png"),
                img_np,
                label_np,
                slice_results,
                num_classes,
                modes_to_run,
                slice_dice,
                class_names=class_names,
                slice_idx=i,
            )
            n_saved += 1
            if len(sample_results_for_summary) < SUMMARY_SAMPLE_COUNT:
                sample_results_for_summary.append(
                    (img_np, label_np, slice_results, slice_dice, i)
                )

    # Aggregate metrics.
    all_metrics = {mode: acc.compute() for mode, acc in accumulators.items()}
    for mode in modes_to_run:
        all_metrics[mode]["dice_3d"] = acc3d[mode].compute()
    for mode in modes_to_run:
        all_metrics[mode]["diagnostics"] = diag[mode].compute()

    # Persist outputs.
    save_metrics(out_dir, all_metrics, modes_to_run, n_samples)
    save_per_slice_csv(out_dir, diag, modes_to_run)

    ckpt_info = {
        "checkpoint": str(checkpoint),
        "architecture": ckpt["architecture"],
        "arch_kwargs": ckpt["arch_kwargs"],
        "epoch": ckpt.get("epoch"),
        "val_dice": (
            float(ckpt["val_dice"]) if ckpt.get("val_dice") is not None else None
        ),
    }
    save_summary(
        out_dir,
        all_metrics,
        modes_to_run,
        class_names,
        sample_results_for_summary,
        ckpt_info,
    )
    save_diagnostics_fig(
        out_dir, all_metrics, modes_to_run, class_names, ckpt_info,
    )
    save_info(out_dir, cfg, ckpt, dataset_cfg, n_total, modes_to_run, all_metrics)

    # Print summary.
    print(f"\n{n_saved} slice figures saved -> {out_dir}")
    print("\nDice summary (mean fg):")
    for mode in modes_to_run:
        g = all_metrics[mode]["global"]
        g3d = all_metrics[mode]["dice_3d"]["global"]
        pc = "  ".join(f"{k}={v:.3f}" for k, v in g["per_class"].items())
        pc3d = "  ".join(f"{k}={v:.3f}" for k, v in g3d["per_class"].items())
        print(
            f"  {MODE_LABELS.get(mode, mode):25s}  "
            f"2D fg={g['mean_dice_fg']:.4f}  [{pc}]\n"
            f"  {'':25s}  3D fg={g3d['mean_dice_fg']:.4f}  [{pc3d}]"
        )

    return out_dir


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Monte Carlo inference: TTA / TTD / TTA+TTD"
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="Path to inference config YAML.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Override checkpoint path.",
    )
    args = parser.parse_args()
    infer_mc(load_config(args.config), checkpoint=args.checkpoint)
