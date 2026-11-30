"""Inférence et incertitude : baseline, TTD, TTA, TTA + TTD """

import math
from pathlib import Path

import torch
import torch.nn as nn

from animed.augment import affine_matrix, sample_params, warp
from animed.data import ChaosSlices
from animed.unet import UNet, enable_mc_dropout


def load_volume(exam_id: int, size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Toutes les coupes d'un patient : (imgs (Z, 1, size, size) float32, masks (Z, size, size) int64)."""
    ds = ChaosSlices([exam_id], size=size)
    imgs = torch.stack([ds[i][0] for i in range(len(ds))])
    masks = torch.stack([ds[i][1] for i in range(len(ds))])

    return (imgs, masks)


def load_model(ckpt_path: str | Path, device: str = "cpu", **unet_kwargs) -> UNet:
    """Un UNet(**unet_kwargs) neuf, avec les poids de ckpt_path, sur device, en mode eval."""
    model = UNet(**unet_kwargs)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    
    return model.to(device).eval()


@torch.no_grad()
def predict_labels(model: nn.Module, imgs: torch.Tensor, batch_size: int = 8, device: str = "cpu") -> torch.Tensor:
    """(Z, 1, H, W) -> (Z, H, W) int64 sur le CPU, par paquets de batch_size. Ne change PAS le mode du modèle."""
    liste = []
    for i in range(0, len(imgs), batch_size):
        img = imgs[i:i+batch_size].to(device)
        logits = model(img)
        liste.append(logits.argmax(dim=1).cpu())

    return torch.cat(liste)


def predict_baseline(model: nn.Module, imgs: torch.Tensor, batch_size: int = 8, device: str = "cpu") -> torch.Tensor:
    """Une seule prédiction, en mode eval (dropout éteint) : (Z, H, W) int64."""
    model.eval()

    return predict_labels(model, imgs, batch_size, device)


def predict_ttd(model: nn.Module, imgs: torch.Tensor, n: int, batch_size: int = 8, device: str = "cpu") -> torch.Tensor:
    """n prédictions avec le dropout allumé (MC dropout) : (n, Z, H, W) int64. Remet le modèle en eval à la fin."""
    liste = []
    enable_mc_dropout(model)
    for i in range(n):
        preds = predict_labels(model, imgs, batch_size, device)
        liste.append(preds)
    model.eval()

    return torch.stack(liste)


def predict_tta(
    model: nn.Module,
    imgs: torch.Tensor,
    n: int,
    g: torch.Generator,
    ttd: bool = False,
    p_flip: float = 0.0,
    angle_range: tuple[float, float] = (-math.pi / 12, math.pi / 12),
    scale_range: tuple[float, float] = (0.8, 1.2),
    noise_std: float = 0.05,
    batch_size: int = 8,
    device: str = "cpu",
) -> torch.Tensor:
    """n prédictions y_n = T_βn( f( T_βn⁻¹(X + e_n) ) ) (éq. 7) : (n, Z, H, W) int64. ttd=True : TTA + TTD."""
    liste = [] 
    if ttd:
        enable_mc_dropout(model)
    else:
        model.eval()
    for i in range(n):
        beta = sample_params(g, p_flip, angle_range, scale_range)
        noise = noise_std * torch.randn(imgs.shape, generator=g)
        x0 = warp(imgs + noise, affine_matrix(beta, inverse=True),
                  mode="bilinear", padding_mode="border")
        lab0 = predict_labels(model, x0, batch_size, device)
        y = warp(lab0[:,None].float(), affine_matrix(beta),
                mode="nearest")[:, 0].long()
        liste.append(y)
    model.eval()

    return torch.stack(liste)


def label_frequencies(samples: torch.Tensor, n_classes: int = 5) -> torch.Tensor:
    """(N, Z, H, W) int64 -> (n_classes, Z, H, W) float : la fréquence p̂ de chaque classe en chaque pixel."""
    liste = []
    for c in range(n_classes):
        mode = (samples == c).sum(dim=0) 
        liste.append(mode)
    return torch.stack(liste).float()/samples.shape[0]


def majority_vote(freq: torch.Tensor) -> torch.Tensor:
    """(C, Z, H, W) -> (Z, H, W) int64 : la classe la plus fréquente (éq. 9). Égalité -> la plus petite classe."""
    return freq.argmax(dim=0)


def entropy_map(freq: torch.Tensor) -> torch.Tensor:
    """(C, Z, H, W) -> (Z, H, W) : entropie -Σ p̂ ln p̂ en chaque pixel (éq. 12), avec 0 ln 0 = 0."""
    return -torch.xlogy(freq,freq).sum(dim=0)


def vvc(samples: torch.Tensor, cls: int) -> float:
    """Coefficient de variation du volume de la classe cls sur les N prédictions : σ_V / μ_V (éq. 14)."""
    v = (samples == cls).flatten(1).sum(dim=1).float()
    return (v.std()/v.mean()).item()
