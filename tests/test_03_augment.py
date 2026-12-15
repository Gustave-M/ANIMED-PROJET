"""Tests du chapitre 3. Lancer une leçon : uv run pytest tests/test_03_augment.py -k l1 -v"""

import math

import pytest
import torch

from animed.augment import AugParams, RandomAcquisition, affine_matrix, sample_params, warp


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def blob(h: int = 64) -> torch.Tensor:
    """Image lisse (1, 1, h, h) : une gaussienne un peu décentrée."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, h), indexing="ij")
    return torch.exp(-((xx - 0.1) ** 2 + (yy + 0.15) ** 2) / 0.1)[None, None]


# ---------------------------------------------------------------- 3.1
def test_l1_returns_aug_params():
    p = sample_params(gen())
    assert isinstance(p, AugParams)
    assert isinstance(p.flip_h, bool) and isinstance(p.flip_v, bool), "flip_h / flip_v : des bool Python"
    assert isinstance(p.angle, float) and isinstance(p.scale, float), "angle / scale : des float Python (.item())"


def test_l1_reproducible_with_generator():
    a = [sample_params(gen(7), p_flip=0.5) for _ in range(3)]
    b = [sample_params(gen(7), p_flip=0.5) for _ in range(3)]
    assert a == b, "même seed → mêmes paramètres"
    g = gen(7)
    draws = [sample_params(g, p_flip=0.5) for _ in range(5)]
    assert len({(d.angle, d.scale) for d in draws}) == 5, "tirages successifs avec le même générateur → différents"


def test_l1_ranges_are_respected():
    g = gen(1)
    draws = [sample_params(g, angle_range=(-0.2, 0.4), scale_range=(0.9, 1.3)) for _ in range(500)]
    angles = torch.tensor([d.angle for d in draws])
    scales = torch.tensor([d.scale for d in draws])
    assert angles.min() >= -0.2 and angles.max() <= 0.4
    assert scales.min() >= 0.9 and scales.max() <= 1.3
    assert angles.min() < -0.15 and angles.max() > 0.35, "uniforme sur TOUT l'intervalle"
    assert scales.min() < 0.95 and scales.max() > 1.25


def test_l1_flip_probability():
    g = gen(2)
    assert not any(sample_params(g, p_flip=0.0).flip_h for _ in range(200))
    assert all(sample_params(g, p_flip=1.0).flip_v for _ in range(200))
    draws = [sample_params(g, p_flip=0.5) for _ in range(1000)]
    fh = sum(d.flip_h for d in draws) / 1000
    fv = sum(d.flip_v for d in draws) / 1000
    both = sum(d.flip_h and d.flip_v for d in draws) / 1000
    assert 0.4 < fh < 0.6 and 0.4 < fv < 0.6, "chaque flip ~ Bernoulli(p_flip)"
    assert 0.15 < both < 0.35, "les deux flips sont tirés indépendamment"


# ---------------------------------------------------------------- 3.2
def test_l2_identity():
    theta = affine_matrix(AugParams())
    assert theta.shape == (2, 3) and theta.dtype == torch.float32
    assert torch.allclose(theta, torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))


def test_l2_simple_cases():
    assert torch.allclose(affine_matrix(AugParams(flip_h=True))[:, :2], torch.tensor([[-1.0, 0.0], [0.0, 1.0]]))
    assert torch.allclose(affine_matrix(AugParams(flip_v=True))[:, :2], torch.tensor([[1.0, 0.0], [0.0, -1.0]]))
    assert torch.allclose(affine_matrix(AugParams(scale=2.0))[:, :2], 0.5 * torch.eye(2)), (
        "zoom x2 → on LIT l'entrée en p / 2 : theta = M⁻¹"
    )
    c, s = math.cos(0.3), math.sin(0.3)
    assert torch.allclose(affine_matrix(AugParams(angle=0.3))[:, :2], torch.tensor([[c, s], [-s, c]]), atol=1e-6)


def test_l2_inverse_and_no_translation():
    p = AugParams(flip_h=True, flip_v=False, angle=0.7, scale=1.15)
    fwd, inv = affine_matrix(p), affine_matrix(p, inverse=True)
    assert torch.allclose(fwd[:, 2], torch.zeros(2)) and torch.allclose(inv[:, 2], torch.zeros(2))
    assert torch.allclose(fwd[:, :2] @ inv[:, :2], torch.eye(2), atol=1e-6), "theta(T) @ theta(T⁻¹) = I"


def test_l2_composition_order():
    # M = R @ S @ F : on flippe d'abord, puis on zoome, puis on tourne.
    p = AugParams(flip_h=True, angle=0.5, scale=1.2)
    c, s = math.cos(0.5), math.sin(0.5)
    M = torch.tensor([[c, -s], [s, c]]) @ (1.2 * torch.eye(2)) @ torch.tensor([[-1.0, 0.0], [0.0, 1.0]])
    assert torch.allclose(affine_matrix(p, inverse=True)[:, :2], M, atol=1e-6)


# ---------------------------------------------------------------- 3.3
def test_l3_identity_keeps_image():
    x = torch.rand(3, 2, 16, 16)
    out = warp(x, affine_matrix(AugParams()))
    assert out.shape == x.shape and out.dtype == torch.float32
    assert torch.allclose(out, x, atol=1e-5), "align_corners=False dans affine_grid ET grid_sample"


def test_l3_flip_and_quarter_turn_are_exact():
    x = torch.arange(16.0).reshape(1, 1, 4, 4)
    assert torch.allclose(warp(x, affine_matrix(AugParams(flip_h=True))), x.flip(-1), atol=1e-5)
    assert torch.allclose(warp(x, affine_matrix(AugParams(flip_v=True))), x.flip(-2), atol=1e-5)
    quarter = warp(x, affine_matrix(AugParams(angle=math.pi / 2)))
    assert torch.allclose(quarter, torch.rot90(x, k=-1, dims=(-2, -1)), atol=1e-5), "angle > 0 = sens horaire à l'écran"


def test_l3_nearest_keeps_labels():
    g = gen(3)
    mask = torch.randint(0, 5, (1, 1, 32, 32), generator=g).float()
    out = warp(mask, affine_matrix(AugParams(angle=0.3, scale=1.1)), mode="nearest")
    assert set(out.unique().tolist()) <= {0.0, 1.0, 2.0, 3.0, 4.0}


def test_l3_padding_mode_is_used():
    zoom_out = affine_matrix(AugParams(scale=0.7))
    ones = torch.ones(1, 1, 16, 16)
    assert warp(ones, zoom_out, padding_mode="zeros")[0, 0, 0, 0] == 0, "zeros : le dehors vaut 0"
    assert torch.allclose(warp(3 * ones, zoom_out, padding_mode="border"), 3 * ones), "border : le dehors copie le bord"


def test_l3_round_trip():
    img = blob(64)
    p = AugParams(angle=0.3, scale=1.1)
    back = warp(warp(img, affine_matrix(p)), affine_matrix(p, inverse=True))
    c = slice(16, 48)
    assert torch.allclose(back[..., c, c], img[..., c, c], atol=0.02), "T⁻¹(T(x)) ≈ x (au centre)"
    assert not torch.allclose(warp(img, affine_matrix(p)), img, atol=0.02), "T doit vraiment transformer l'image"


def test_l3_batch_uses_same_theta():
    x = blob(32).repeat(4, 1, 1, 1)
    out = warp(x, affine_matrix(AugParams(angle=0.4)))
    assert torch.allclose(out[0], out[3]), "le même theta pour toutes les images du batch"


# ---------------------------------------------------------------- 3.4
def test_l4_shapes_and_dtypes():
    aug = RandomAcquisition(seed=0)
    img, mask = aug(torch.randn(1, 64, 64), torch.randint(0, 5, (64, 64)))
    assert img.shape == (1, 64, 64) and img.dtype == torch.float32
    assert mask.shape == (64, 64) and mask.dtype == torch.int64
    assert set(mask.unique().tolist()) <= {0, 1, 2, 3, 4}


def test_l4_mask_has_no_invented_labels():
    aug = RandomAcquisition(angle_range=(-0.5, 0.5), seed=0)
    mask = torch.zeros(32, 32, dtype=torch.long)
    mask[:, ::2] = 4  # rayures 0 / 4
    for _ in range(5):
        _, out = aug(torch.randn(1, 32, 32), mask)
        assert set(out.unique().tolist()) <= {0, 4}, "masque : mode 'nearest' (1, 2, 3 inventés ?)"


def test_l4_noise_only_on_image():
    aug = RandomAcquisition(p_flip=0.0, angle_range=(0.0, 0.0), scale_range=(1.0, 1.0), noise_std=0.05, seed=0)
    img0 = blob(64)[0]
    mask0 = torch.randint(0, 5, (64, 64), generator=gen(4))
    img, mask = aug(img0, mask0)
    assert torch.equal(mask, mask0), "pas de bruit sur le masque"
    e = img - img0
    assert abs(e.mean().item()) < 0.01 and 0.04 < e.std().item() < 0.06, "e ~ N(0, noise_std)"


def test_l4_same_geometry_for_image_and_mask():
    aug = RandomAcquisition(p_flip=0.5, angle_range=(-0.5, 0.5), scale_range=(0.8, 1.2), noise_std=0.0, seed=1)
    mask0 = torch.zeros(64, 64, dtype=torch.long)
    mask0[10:30, 12:40] = 1
    mask0[35:55, 20:34] = 4
    for _ in range(5):
        img, mask = aug(mask0[None].float(), mask0)
        agree = (img[0].round().long() == mask).float().mean()
        assert agree > 0.95, "l'image et le masque doivent subir la MÊME transformation"


def test_l4_reproducible_and_random():
    x, m = torch.randn(1, 32, 32), torch.randint(0, 5, (32, 32))
    a, b = RandomAcquisition(seed=5), RandomAcquisition(seed=5)
    ia, ma = a(x, m)
    ib, mb = b(x, m)
    assert torch.equal(ia, ib) and torch.equal(ma, mb), "même seed → même augmentation"
    ia2, _ = a(x, m)
    assert not torch.equal(ia, ia2), "deux appels successifs → deux augmentations différentes"


def test_l4_image_padding_is_background():
    aug = RandomAcquisition(angle_range=(0.0, 0.0), scale_range=(0.7, 0.7), noise_std=0.0, seed=0)
    img = torch.full((1, 32, 32), -0.6)
    img[:, 8:24, 8:24] = 2.0
    out, mask = aug(img, torch.ones(32, 32, dtype=torch.long))
    assert torch.allclose(out[0, 0, 0], torch.tensor(-0.6)), "image : padding 'border' (le fond, pas 0)"
    assert mask[0, 0] == 0, "masque : padding 'zeros' (classe fond)"


@pytest.mark.parametrize("seed", [0])
def test_l4_plugs_into_make_loaders(seed):
    from animed.data import make_loaders

    train_dl, val_dl = make_loaders([1], [2], batch_size=4, size=64, train_transform=RandomAcquisition(seed=seed))
    imgs, masks = next(iter(train_dl))
    assert imgs.shape == (4, 1, 64, 64) and masks.shape == (4, 64, 64)
    assert val_dl.dataset.transform is None
