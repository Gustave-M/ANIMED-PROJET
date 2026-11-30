"""Modèle d'acquisition X = T_β(X0) + e ."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AugParams:
    """Les paramètres β d'une transformation. Les valeurs par défaut = l'identité."""

    flip_h: bool = False
    flip_v: bool = False
    angle: float = 0.0
    scale: float = 1.0


def sample_params(
    g: torch.Generator,
    p_flip: float = 0.0,
    angle_range: tuple[float, float] = (-math.pi / 12, math.pi / 12),
    scale_range: tuple[float, float] = (0.8, 1.2),
) -> AugParams:
    """Tire β ~ p(β) : flips ~ Bernoulli(p_flip), angle ~ U(angle_range), scale ~ U(scale_range)."""
    flip_h = torch.rand(1, generator=g).item() < p_flip
    flip_v = torch.rand(1, generator=g).item() < p_flip
    angle = angle_range[0] + (angle_range[1] - angle_range[0]) * torch.rand(1, generator=g).item()
    scale = scale_range[0] + (scale_range[1] - scale_range[0]) * torch.rand(1, generator=g).item()
   
    return AugParams(flip_h, flip_v, angle, scale)



def affine_matrix(params: AugParams, inverse: bool = False) -> torch.Tensor:
    """Matrice theta (2, 3) float32 pour F.affine_grid : celle de T_β, ou de T_β⁻¹ si inverse=True."""
    if params.flip_h is True:
        fx = -1.0
    else:
        fx = 1.0
    if params.flip_v is True:
        fy = -1.0
    else:
        fy = 1.0
    Flip = torch.tensor([[fx, 0.0], [0.0, fy]])

    s = params.scale
    Zoom = torch.tensor([[s, 0], [0, s]])

    a = params.angle
    Rot = torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    M = Rot @ Zoom @ Flip

    if inverse is False:
        M = torch.linalg.inv(M)

    M = torch.cat([M, torch.zeros(2, 1)], dim=1)
    return M.float()



def warp(x: torch.Tensor, theta: torch.Tensor, mode: str = "bilinear", padding_mode: str = "zeros") -> torch.Tensor:
    """(N, C, H, W) -> (N, C, H, W). Applique theta (2, 3) à chaque image du batch."""
    theta = theta.to(x.dtype)
    theta = theta.expand(x.shape[0], 2, 3)
    
    grid = F.affine_grid(theta, size=x.shape, align_corners=False)
    read = F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode, align_corners=False)
    return read


class RandomAcquisition:
    """Transform d'entraînement : (img (1, S, S), mask (S, S)) -> (T_β(img) + e, T_β(mask))."""

    def __init__(
        self,
        p_flip: float = 0.0,
        angle_range: tuple[float, float] = (-math.pi / 12, math.pi / 12),
        scale_range: tuple[float, float] = (0.8, 1.2),
        noise_std: float = 0.05,
        seed: int | None = None,
    ):
        self.p_flip = p_flip
        self.angle_range = angle_range
        self.scale_range = scale_range
        self.noise_std = noise_std

        if seed is not None:
            self.g = torch.Generator().manual_seed(seed)
        else:
            self.g = torch.Generator()
            self.g.seed()


    def __call__(self, img: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        beta = sample_params(self.g, self.p_flip, self.angle_range, self.scale_range)
        theta = affine_matrix(beta)
        img = img[None]
        trans_im = warp(img, theta, mode="bilinear", padding_mode="border")
        trans_im = trans_im[0]

        mask = mask[None][None]
        mask = mask.float()
        mask_trans = warp(mask, theta, mode="nearest")
        mask_trans = mask_trans[0][0]
        mask_final = mask_trans.long()

        noise = self.noise_std * torch.randn(trans_im.shape, generator=self.g)
        final_img = trans_im + noise
        return (final_img, mask_final)
