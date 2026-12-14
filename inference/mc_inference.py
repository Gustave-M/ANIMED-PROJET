"""
Monte Carlo inference utilities for TTA (aleatoric), TTD (epistemic), and TTA+TTD (hybrid).

Based on: Wang et al. (2019) "Aleatoric uncertainty estimation with test-time augmentation
for medical image segmentation with convolutional neural networks."
Neurocomputing 338:34-45.

Key math
--------
- TTA  : sample N augmentation params β_n; predict y_n = T_β_n^{-1}(f(T_β_n(X)));
         aggregate via mode vote; uncertainty = pixel-wise normalised entropy of mean probs.
- TTD  : enable Dropout at test time, predict N stochastic forward passes; same aggregation.
- TTA+TTD: both combined.
- Entropy: H(Y^i|X) ≈ -Σ p̂_m * ln(p̂_m), normalised by ln(K).
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class AugParams:
    """Random augmentation parameters sampled by TTAAugmenter."""
    flip_h: bool
    flip_w: bool
    rot90_k: int          # 0-3 quarter-turns CCW
    angle: float          # continuous rotation in radians CCW
    scale: float          # zoom factor (>1 = zoom in)
    noise_sigma: Optional[float]
    gamma: Optional[float]


# ---------------------------------------------------------------------------
# Affine helpers (angle + zoom)
# ---------------------------------------------------------------------------

def _affine_theta(angle: float, scale: float, inverse: bool = False) -> torch.Tensor:
    """Return (1, 2, 3) float32 theta for F.affine_grid.

    PyTorch affine_grid convention: theta maps OUTPUT normalised coords → INPUT normalised
    coords (i.e. it is the *sampling* transform, not the warping transform).

    Forward (apply rotation CCW by `angle` and zoom by `scale`):
        theta_fwd = [[cos/scale,  sin/scale, 0],
                     [-sin/scale, cos/scale, 0]]

    Inverse (undo the transform on predictions):
        theta_inv = [[cos*scale, -sin*scale, 0],
                     [sin*scale,  cos*scale, 0]]

    These two compose to identity (verified algebraically).
    """
    c, s = math.cos(angle), math.sin(angle)
    if not inverse:
        theta = torch.tensor(
            [[c / scale,  s / scale, 0.0],
             [-s / scale, c / scale, 0.0]],
            dtype=torch.float32,
        )
    else:
        theta = torch.tensor(
            [[c * scale, -s * scale, 0.0],
             [s * scale,  c * scale, 0.0]],
            dtype=torch.float32,
        )
    return theta.unsqueeze(0)   # (1, 2, 3)


def _apply_affine(
    x: torch.Tensor,
    angle: float,
    scale: float,
    interp: str = "bilinear",
    inverse: bool = False,
) -> torch.Tensor:
    """Apply affine (rotation + zoom) to a (C, H, W) tensor.

    Args:
        x      : (C, H, W) float tensor.
        angle  : rotation angle in radians CCW.
        scale  : zoom factor.
        interp : 'bilinear' for images/probabilities, 'nearest' for labels.
        inverse: if True apply the inverse transform (undo forward).

    Returns:
        Transformed (C, H, W) tensor.
    """
    # Skip transform if effectively identity.
    if abs(angle) < 1e-6 and abs(scale - 1.0) < 1e-6:
        return x

    C, H, W = x.shape
    theta = _affine_theta(angle, scale, inverse=inverse).to(x.device)  # (1, 2, 3)
    # affine_grid expects (N, 2, 3) and size (N, C, H, W)
    grid = F.affine_grid(theta, size=(1, C, H, W), align_corners=False)   # (1, H, W, 2)
    # grid_sample expects (N, C, H, W)
    out = F.grid_sample(
        x.unsqueeze(0),
        grid,
        mode=interp,
        padding_mode="zeros",
        align_corners=False,
    )
    return out.squeeze(0)   # (C, H, W)


# ---------------------------------------------------------------------------
# TTA augmenter
# ---------------------------------------------------------------------------

class TTAAugmenter:
    """Samples random spatial + intensity augmentation parameters and applies them.

    Default parameter values mirror the INAMED training augmentations (animed-v1.yaml).

    Args:
        flip_prob      : probability of flipping along height axis.
        rot90_prob     : probability of applying a random 90° rotation.
        rotation_prob  : probability of a continuous rotation.
        rotation_range : half-range of the uniform distribution (radians).
        zoom_prob      : probability of zooming.
        zoom_min       : minimum zoom factor.
        zoom_max       : maximum zoom factor.
        noise_prob     : probability of adding Gaussian noise.
        noise_std      : std dev of Gaussian noise.
        contrast_prob  : probability of gamma contrast adjustment.
        gamma_min      : minimum gamma value.
        gamma_max      : maximum gamma value.
    """

    def __init__(
        self,
        flip_prob: float = 0.5,
        rot90_prob: float = 0.5,
        rotation_prob: float = 0.3,
        rotation_range: float = 0.26,
        zoom_prob: float = 0.3,
        zoom_min: float = 0.9,
        zoom_max: float = 1.1,
        noise_prob: float = 0.2,
        noise_std: float = 0.02,
        contrast_prob: float = 0.2,
        gamma_min: float = 0.8,
        gamma_max: float = 1.2,
    ):
        self.flip_prob = flip_prob
        self.rot90_prob = rot90_prob
        self.rotation_prob = rotation_prob
        self.rotation_range = rotation_range
        self.zoom_prob = zoom_prob
        self.zoom_min = zoom_min
        self.zoom_max = zoom_max
        self.noise_prob = noise_prob
        self.noise_std = noise_std
        self.contrast_prob = contrast_prob
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max

    def sample(self) -> AugParams:
        """Sample a random AugParams."""
        import random

        flip_h = random.random() < self.flip_prob
        flip_w = random.random() < self.flip_prob
        rot90_k = random.randint(0, 3) if random.random() < self.rot90_prob else 0
        angle = (
            random.uniform(-self.rotation_range, self.rotation_range)
            if random.random() < self.rotation_prob
            else 0.0
        )
        scale = (
            random.uniform(self.zoom_min, self.zoom_max)
            if random.random() < self.zoom_prob
            else 1.0
        )
        noise_sigma = (
            self.noise_std if random.random() < self.noise_prob else None
        )
        gamma = (
            random.uniform(self.gamma_min, self.gamma_max)
            if random.random() < self.contrast_prob
            else None
        )
        return AugParams(
            flip_h=flip_h,
            flip_w=flip_w,
            rot90_k=rot90_k,
            angle=angle,
            scale=scale,
            noise_sigma=noise_sigma,
            gamma=gamma,
        )

    def forward(self, image: torch.Tensor, params: AugParams) -> torch.Tensor:
        """Apply augmentation to a (C, H, W) image tensor.

        Order: flip_h → flip_w → rot90 → affine → noise → gamma.
        """
        x = image
        # --- spatial ---
        if params.flip_h:
            x = torch.flip(x, [1])
        if params.flip_w:
            x = torch.flip(x, [2])
        if params.rot90_k != 0:
            x = torch.rot90(x, params.rot90_k, dims=[1, 2])
        x = _apply_affine(x, params.angle, params.scale, interp="bilinear", inverse=False)
        # --- intensity ---
        if params.noise_sigma is not None:
            x = x + torch.randn_like(x) * params.noise_sigma
        if params.gamma is not None:
            # Gamma contrast: out = clamp(x, 0, 1)^gamma, applied channel-wise.
            x = x.clamp(0.0, 1.0).pow(params.gamma)
        return x

    def inverse_spatial(
        self, x: torch.Tensor, params: AugParams, is_label: bool = False
    ) -> torch.Tensor:
        """Apply the inverse of the spatial transforms to x (C, H, W).

        Reverse order: inverse_affine → rot90((4-k)%4) → flip_w → flip_h.
        Intensity transforms (noise, gamma) are NOT invertible and are skipped.

        Args:
            x        : (C, H, W) tensor (probability map or logits).
            params   : AugParams used in the forward pass.
            is_label : if True use 'nearest' interpolation (for hard labels).
        """
        interp = "nearest" if is_label else "bilinear"
        # Undo affine
        x = _apply_affine(x, params.angle, params.scale, interp=interp, inverse=True)
        # Undo rot90
        if params.rot90_k != 0:
            k_inv = (4 - params.rot90_k) % 4
            x = torch.rot90(x, k_inv, dims=[1, 2])
        # Undo flips (self-inverse)
        if params.flip_w:
            x = torch.flip(x, [2])
        if params.flip_h:
            x = torch.flip(x, [1])
        return x


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _mode_vote(preds: torch.Tensor) -> torch.Tensor:
    """Majority-vote aggregation over N hard predictions.

    Args:
        preds: (N, H, W) integer tensor.

    Returns:
        (H, W) integer tensor — most frequent class per pixel.
    """
    N, H, W = preds.shape
    # Count votes for each class at each pixel.
    # Determine number of classes from unique values (use max+1 as upper bound).
    num_classes = int(preds.max().item()) + 1
    # votes: (K, H, W) — count per class
    votes = torch.zeros(num_classes, H, W, dtype=torch.long)
    for n in range(N):
        for c in range(num_classes):
            votes[c] += (preds[n] == c).long()
    return votes.argmax(0)   # (H, W)


def _entropy(probs: torch.Tensor) -> torch.Tensor:
    """Normalised pixel-wise entropy of a probability map.

    Args:
        probs: (K, H, W) float tensor in [0, 1].  Values should sum to 1 along dim 0.

    Returns:
        (H, W) float tensor in [0, 1] — higher = more uncertain.
    """
    K = probs.shape[0]
    if K <= 1:
        return torch.zeros(probs.shape[1:], dtype=probs.dtype, device=probs.device)
    # Clamp to avoid log(0).
    p = probs.clamp(min=1e-10)
    # H = -sum(p * log(p)) / log(K)
    entropy = -(p * p.log()).sum(0) / math.log(K)
    return entropy


# ---------------------------------------------------------------------------
# Dropout activation
# ---------------------------------------------------------------------------

def enable_dropout(model: torch.nn.Module, p: float) -> None:
    """Override Dropout probability and set dropout layers to train mode.

    This is called after model.eval() so that BatchNorm layers remain in eval
    mode (using running statistics) while Dropout layers are re-enabled.

    Args:
        model: segmentation model.
        p    : dropout probability to inject.
    """
    for m in model.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d)):
            m.p = p
            m.train()


# ---------------------------------------------------------------------------
# Main MC predict function
# ---------------------------------------------------------------------------

def mc_predict(
    model: torch.nn.Module,
    image: torch.Tensor,
    n_samples: int = 20,
    mode: str = "baseline",
    augmenter: Optional[TTAAugmenter] = None,
    dropout_p: float = 0.5,
) -> tuple:
    """Run Monte Carlo inference on a single image.

    Args:
        model     : segmentation model (already on device).
        image     : (C, H, W) float tensor on device.
        n_samples : number of MC samples N (1 for baseline).
        mode      : one of 'baseline', 'tta', 'ttd', 'tta+ttd'.
        augmenter : TTAAugmenter instance (required for 'tta' and 'tta+ttd').
        dropout_p : dropout probability injected at test time for TTD runs.

    Returns:
        (pred, probs_mean, uncertainty) where:
            pred        : (H, W) int64 — final hard prediction.
            probs_mean  : (K, H, W) float — mean softmax probabilities over MC samples.
            uncertainty : (H, W) float ∈ [0, 1] — normalised entropy.
    """
    use_tta = "tta" in mode.lower()
    use_ttd = "ttd" in mode.lower()
    n_iter = n_samples if (use_tta or use_ttd) else 1

    model.eval()
    if use_ttd:
        enable_dropout(model, dropout_p)

    all_preds = []
    all_probs = []

    with torch.no_grad():
        for _ in range(n_iter):
            img = image.clone()
            params = None

            if use_tta and augmenter is not None:
                params = augmenter.sample()
                img = augmenter.forward(img, params)

            # Forward pass: (1, K, H, W) → squeeze batch → (K, H, W)
            logits = model(img.unsqueeze(0))[0]   # (K, H, W)
            probs = torch.softmax(logits, dim=0)  # (K, H, W)

            if use_tta and params is not None:
                probs = augmenter.inverse_spatial(probs, params, is_label=False)

            all_preds.append(probs.argmax(0).cpu())   # (H, W)
            all_probs.append(probs.cpu())              # (K, H, W)

    # Restore model to pure eval mode (undo TTD's train() calls on dropout layers).
    model.eval()

    probs_stack = torch.stack(all_probs)   # (N, K, H, W)
    probs_mean = probs_stack.mean(0)       # (K, H, W)

    if n_iter > 1:
        pred = _mode_vote(torch.stack(all_preds))   # (H, W)
    else:
        pred = all_preds[0]                          # (H, W)

    uncertainty = _entropy(probs_mean)               # (H, W)

    return pred, probs_mean, uncertainty
