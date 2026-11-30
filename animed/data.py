"""Données CHAOS : des volumes NIfTI aux batches PyTorch."""

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "chaos-data"
TRAIN_IDS = [1, 2, 3, 5, 8, 10, 13, 19]
TEST_IDS = [21, 22, 32, 39]


def load_exam(exam_id: int, data_dir: Path = DATA_DIR) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Renvoie (image float32 (Z, H, W), masque int64 (Z, H, W) ou None)."""
    file_path = data_dir / f"{exam_id:02d}-T2SPIR-src.nii.gz"
    mask_path = data_dir / f"{exam_id:02d}-T2SPIR-mask.nii.gz"
    data = np.asarray(nib.load(file_path).dataobj, dtype=np.float32)
    tensor = torch.from_numpy(data)
    tensor = tensor.permute(2, 0, 1)
    
    if mask_path.exists():
        data_mask = np.asarray(nib.load(mask_path).dataobj, dtype=np.float32)
        mask_tensor = torch.from_numpy(data_mask)
        mask_tensor = mask_tensor.permute(2, 0, 1)
        mask_tensor = mask_tensor.long()
    else:
        mask_tensor = None

    return (tensor, mask_tensor)

def normalize(vol: torch.Tensor) -> torch.Tensor:
    """Moyenne 0, écart-type 1 sur tout le volume."""
    return (vol - vol.mean())/vol.std()  

def resize_slice(
    img: torch.Tensor, mask: torch.Tensor | None = None, size: int = 256
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(H, W) -> (size, size). Bilinéaire pour l'image, plus proche voisin pour le masque."""
    img_extended = img[None, None]
    if mask is not None:
        mask_extended = mask[None, None]
        mask_extended = mask_extended.float()
        mask_interp = F.interpolate(mask_extended, size=(size, size), mode='nearest').long()
        mask_res = mask_interp[0, 0]

    img_interp = F.interpolate(img_extended, size=(size,size), mode='bilinear', align_corners=False)

    img_res = img_interp[0, 0]
    
    if mask is None:
        return (img_res, None)
    else:
        return (img_res, mask_res)

class ChaosSlices(Dataset):
    """Une coupe 2D par item : (image (1, size, size) float32, masque (size, size) int64)."""

    def __init__(self, exam_ids: list[int], data_dir: Path = DATA_DIR, size: int = 256, transform=None):
        self.size = size
        self.transform = transform
        self.data = []
        self.index = []
        for k, exam in enumerate(exam_ids):
            tensor, mask_tensor = load_exam(exam, data_dir)
            if mask_tensor is None:
                raise ValueError('pas de masque pour cet examen')
            else:
                self.data.append((normalize(tensor), mask_tensor))
            for z in range(tensor.shape[0]):
                self.index.append((k, z))


    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        k, z = self.index[i]
        volume, masque = self.data[k]
        img, mask = resize_slice(volume[z], masque[z], self.size)
        img = img.unsqueeze(0)
        if self.transform is not None:
            img, mask = self.transform(img, mask)
        return (img, mask)



def split_by_patient(exam_ids: list[int], n_val: int, seed: int = 0) -> tuple[list[int], list[int]]:
    """Renvoie (train_ids, val_ids), triés."""

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(exam_ids), generator=g).tolist()
    n_val_ids = [exam_ids[p] for p in perm[:n_val]]
    train_ids = [exam_ids[p] for p in perm[n_val:]]

    return (sorted(train_ids), sorted(n_val_ids))


def make_loaders(
    train_ids: list[int],
    val_ids: list[int],
    batch_size: int = 5,
    size: int = 256,
    train_transform=None,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    training_slice = ChaosSlices(exam_ids=train_ids, size=size, transform=train_transform)
    validation_slices = ChaosSlices(val_ids, size=size, transform=None)
    dl_train = DataLoader(training_slice, batch_size=batch_size, shuffle=True)
    dl_val = DataLoader(validation_slices, batch_size=batch_size, shuffle=False)

    return (dl_train, dl_val)




