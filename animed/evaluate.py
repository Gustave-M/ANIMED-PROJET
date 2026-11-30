"""Évaluation : Dice, ASSD, Dice vs N, incertitude vs erreur, VVC vs 1 - Dice ."""

import nibabel as nib
import torch
import torch.nn.functional as F

from animed.data import DATA_DIR
from animed.infer import label_frequencies, majority_vote
from animed.train import confusion_counts, dice_from_counts


def voxel_spacing(exam_id: int, size: int = 256, data_dir=DATA_DIR) -> tuple[float, float, float]:
    """Taille d'un voxel en mm, APRÈS le resize en size × size : (dz, dy, dx)."""
    img = nib.load(data_dir / f"{exam_id:02d}-T2SPIR-src.nii.gz")
    sx, sy, sz = img.header.get_zooms()[:3]
    h, w = img.shape[0], img.shape[1]
    dz = float(sz)
    dy = float(((sx*h)/size))
    dx = float(((sy*w)/size))
    return (dz, dy, dx)


def surface(mask: torch.Tensor) -> torch.Tensor:
    """mask bool (Z, H, W) -> bool (Z, H, W) : les voxels du masque dont au moins un des 6 voisins est dehors."""
    m = F.pad(mask, (1, 1, 1, 1, 1, 1))
    inner = (m[:-2, 1:-1, 1:-1] & m[2:, 1:-1, 1:-1]
                & m[1:-1, :-2, 1:-1] & m[1:-1, 2:, 1:-1]
                & m[1:-1, 1:-1, :-2] & m[1:-1, 1:-1, 2:])
    surface = mask & ~inner
    return surface


def surface_points(mask: torch.Tensor, spacing: tuple[float, float, float]) -> torch.Tensor:
    """mask bool (Z, H, W) -> (K, 3) float32 : les coordonnées en mm (z, y, x) des K voxels de surface."""
    surfac = surface(mask).nonzero()
    surfac = surfac.float()
    return surfac * torch.tensor(spacing)


def min_distances(a: torch.Tensor, b: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """a (K, 3), b (L, 3) -> (K,) : pour chaque point de a, la distance au point de b le plus proche."""
    res = []
    for i in range(0, len(a), chunk):
        res.append((torch.cdist(a[i:i + chunk], b, compute_mode="donot_use_mm_for_euclid_dist").min(dim=1).values))
    return torch.cat(res)



def assd(pred: torch.Tensor, target: torch.Tensor, spacing: tuple[float, float, float]) -> float:
    """ASSD (éq. 16) en mm entre deux masques bool (Z, H, W). NaN si l'un des deux est vide."""
    s = surface_points(pred, spacing)
    g = surface_points(target, spacing)
    if len(s) == 0 or len(g) == 0:
        return float("nan")
    dist = (min_distances(s, g).sum() + min_distances(g, s).sum())/ (len(s)+len(g))
    return dist.item()


def evaluate_volume(
    pred: torch.Tensor, target: torch.Tensor, spacing: tuple[float, float, float], n_classes: int = 5
) -> tuple[torch.Tensor, torch.Tensor]:
    """pred, target int64 (Z, H, W) -> (dice (n_classes - 1,), assd (n_classes - 1,)) des organes 1..n_classes-1."""
    res = []
    dice = dice_from_counts(*confusion_counts(pred, target, n_classes))[1:]
    for c in range(1, n_classes):
        res.append(assd(pred==c, target==c, spacing))
    return (dice, torch.tensor(res))



def dice_vs_n(
    samples: torch.Tensor, target: torch.Tensor, ns: list[int], n_perm: int = 5, seed: int = 0, n_classes: int = 5
) -> torch.Tensor:
    """samples (N, Z, H, W) -> (len(ns), n_classes - 1) : Dice du vote sur n prédictions, moyenné sur n_perm tirages."""
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros(n_perm, len(ns), n_classes-1)
    for p in range(n_perm):
        perm = torch.randperm(samples.shape[0], generator=g)
        for (i, n) in enumerate(ns):
            vote = majority_vote(label_frequencies(samples[perm[:n]], n_classes))
            out[p, i] = dice_from_counts(*confusion_counts(vote, target, n_classes))[1:]
    return out.mean(dim=0)



def roi_mask(pred: torch.Tensor, target: torch.Tensor, margin: int = 5) -> torch.Tensor:
    """(Z, H, W) -> bool (Z, H, W) : les pixels à moins de margin pixels d'un organe (prédit ou vrai), coupe par coupe."""
    fg = ((pred>0)|(target>0)).float()[:, None]
    fg = F.max_pool2d(fg, 2*margin+1, stride=1, padding=margin)
    return fg[:, 0]>0


def error_rate_by_uncertainty(
    entropy: torch.Tensor, error: torch.Tensor, roi: torch.Tensor, edges: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dans la ROI, par bac d'entropie [edges[b], edges[b+1]) : (nombre de pixels (B,), taux d'erreur (B,))."""
    h = entropy[roi]
    e = error[roi].float()
    b = (torch.bucketize(h, edges, right=True)-1).clamp(0, len(edges)-2)
    counts = torch.bincount(b, minlength=len(edges)-1)
    errors = torch.bincount(b, weights=e, minlength=len(edges)-1)
    return (counts, errors/counts)


def confident_error_fraction(entropy: torch.Tensor, error: torch.Tensor, roi: torch.Tensor) -> float:
    """Parmi les pixels mal classés de la ROI, la part dont l'entropie vaut exactement 0."""
    err = error & roi
    return ((entropy==0)&err).sum().item()/err.sum().item()



def pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    """Coefficient de corrélation de Pearson entre deux vecteurs (K,)."""
    u = x - x.mean()
    v = y - y.mean()
    r = (u*v).sum()/(u.norm()*v.norm())
    return r.item()
