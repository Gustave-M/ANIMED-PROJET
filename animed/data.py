"""Données CHAOS : des volumes NIfTI aux batches PyTorch — chapitre 2 du cours (voir cours/02_data/)."""

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "chaos-data"
TRAIN_IDS = [1, 2, 3, 5, 8, 10, 13, 19]  # avec masque
TEST_IDS = [21, 22, 32, 39]  # sans masque


# ---------------------------------------------------------------------------
# Leçon 2.1 — cours/02_data/2.1_load_normalize.md
# ---------------------------------------------------------------------------
def load_exam(exam_id: int, data_dir: Path = DATA_DIR) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Renvoie (image float32 (Z, H, W), masque int64 (Z, H, W) ou None)."""
    raise NotImplementedError("Leçon 2.1")


def normalize(vol: torch.Tensor) -> torch.Tensor:
    """Moyenne 0, écart-type 1 sur tout le volume."""
    raise NotImplementedError("Leçon 2.1")


# ---------------------------------------------------------------------------
# Leçon 2.2 — cours/02_data/2.2_resize.md
# ---------------------------------------------------------------------------
def resize_slice(
    img: torch.Tensor, mask: torch.Tensor | None = None, size: int = 256
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(H, W) -> (size, size). Bilinéaire pour l'image, plus proche voisin pour le masque."""
    raise NotImplementedError("Leçon 2.2")


# ---------------------------------------------------------------------------
# Leçon 2.3 — cours/02_data/2.3_dataset.md
# ---------------------------------------------------------------------------
class ChaosSlices(Dataset):
    """Une coupe 2D par item : (image (1, size, size) float32, masque (size, size) int64)."""

    def __init__(self, exam_ids: list[int], data_dir: Path = DATA_DIR, size: int = 256, transform=None):
        raise NotImplementedError("Leçon 2.3")

    def __len__(self) -> int:
        raise NotImplementedError("Leçon 2.3")

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("Leçon 2.3")


# ---------------------------------------------------------------------------
# Leçon 2.4 — cours/02_data/2.4_split.md
# ---------------------------------------------------------------------------
def split_by_patient(exam_ids: list[int], n_val: int, seed: int = 0) -> tuple[list[int], list[int]]:
    """Renvoie (train_ids, val_ids), triés."""
    raise NotImplementedError("Leçon 2.4")


# ---------------------------------------------------------------------------
# Leçon 2.5 — cours/02_data/2.5_dataloader.md
# ---------------------------------------------------------------------------
def make_loaders(
    train_ids: list[int],
    val_ids: list[int],
    batch_size: int = 5,
    size: int = 256,
    train_transform=None,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    raise NotImplementedError("Leçon 2.5")
