"""Tests du chapitre 5. Lancer une leçon : uv run pytest tests/test_05_infer.py -k l1 -v"""

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from animed.infer import (
    entropy_map,
    label_frequencies,
    load_model,
    load_volume,
    majority_vote,
    predict_baseline,
    predict_labels,
    predict_tta,
    predict_ttd,
    vvc,
)
from animed.unet import UNet

IDENTITY = dict(angle_range=(0.0, 0.0), scale_range=(1.0, 1.0), noise_std=0.0)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def centred_masks(n: int = 2, size: int = 32) -> torch.Tensor:
    """4 carrés de classes 1..4 au centre de l'image (loin des bords)."""
    masks = torch.zeros(n, size, size, dtype=torch.long)
    q = size // 4
    masks[:, q : 2 * q, q : 2 * q] = 1
    masks[:, q : 2 * q, 2 * q : 3 * q] = 2
    masks[:, 2 * q : 3 * q, q : 2 * q] = 3
    masks[:, 2 * q : 3 * q, 2 * q : 3 * q] = 4
    return masks


class Oracle(nn.Module):
    """Faux modèle : l'image EST le masque (en float), il renvoie des logits « parfaits »."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1))
        self.batch_sizes = []

    def forward(self, x):
        self.batch_sizes.append(x.shape[0])
        self.grad_enabled = torch.is_grad_enabled()
        lab = x[:, 0].round().long().clamp(0, 4)
        return 20.0 * F.one_hot(lab, 5).permute(0, 3, 1, 2).float() * self.w


class DropNet(nn.Module):
    """Petit réseau avec BatchNorm et Dropout2d : de quoi vérifier les modes train / eval."""

    def __init__(self, p: float = 0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.bn = nn.BatchNorm2d(16)
        self.drop = nn.Dropout2d(p)
        self.conv2 = nn.Conv2d(16, 5, 3, padding=1)

    def forward(self, x):
        return self.conv2(self.drop(torch.relu(self.bn(self.conv1(x)))))


# ---------------------------------------------------------------- 5.1
def test_l1_load_volume():
    imgs, masks = load_volume(1)
    assert imgs.shape == (36, 1, 256, 256), "le patient 1 a 36 coupes ; une coupe = (1, 256, 256)"
    assert masks.shape == (36, 256, 256)
    assert imgs.dtype == torch.float32 and masks.dtype == torch.int64
    assert abs(imgs.mean().item()) < 0.2, "les images sont normalisées (2.1)"
    assert set(masks.unique().tolist()) == {0, 1, 2, 3, 4}


def test_l1_load_model(tmp_path):
    src = UNet(base=4)
    torch.save(src.state_dict(), tmp_path / "m.pt")
    model = load_model(tmp_path / "m.pt", base=4)
    assert isinstance(model, UNet)
    assert not model.training, "load_model renvoie le modèle en mode eval"
    for a, b in zip(src.state_dict().values(), model.state_dict().values()):
        assert torch.equal(a, b), "les poids rechargés doivent être exactement ceux du fichier"


def test_l1_predict_labels_by_chunks():
    masks = centred_masks(n=10, size=16)
    model = Oracle()
    pred = predict_labels(model, masks[:, None].float(), batch_size=4)
    assert model.batch_sizes == [4, 4, 2], "par paquets de batch_size : 10 coupes → 4 + 4 + 2"
    assert pred.shape == (10, 16, 16) and pred.dtype == torch.int64, "argmax sur l'axe des classes"
    assert torch.equal(pred, masks)
    assert not model.grad_enabled, "pas de gradient à l'inférence"


def test_l1_predict_labels_keeps_mode():
    model = DropNet().train()
    predict_labels(model, torch.randn(2, 1, 8, 8))
    assert model.training, "predict_labels ne touche PAS au mode : c'est l'appelant qui choisit"


def test_l1_baseline_is_eval_and_deterministic():
    model = DropNet().train()
    x = torch.randn(3, 1, 16, 16)
    a = predict_baseline(model, x)
    b = predict_baseline(model, x)
    assert not model.training, "baseline = model.eval() : dropout éteint"
    assert torch.equal(a, b), "deux baselines doivent être identiques"


# ---------------------------------------------------------------- 5.2
def test_l2_ttd_shape_and_variability():
    model = DropNet(p=0.5)
    samples = predict_ttd(model, torch.randn(3, 1, 16, 16), n=6)
    assert samples.shape == (6, 3, 16, 16) and samples.dtype == torch.int64, "(n, Z, H, W)"
    assert not all(torch.equal(samples[0], s) for s in samples[1:]), "dropout allumé : les n prédictions diffèrent"


def test_l2_ttd_keeps_batchnorm_frozen():
    model = DropNet().eval()
    before = model.bn.running_mean.clone()
    predict_ttd(model, 5 + torch.randn(3, 1, 16, 16), n=4)
    assert torch.equal(model.bn.running_mean, before), "enable_mc_dropout : la BatchNorm reste en eval"


def test_l2_ttd_restores_eval():
    model = DropNet()
    predict_ttd(model, torch.randn(2, 1, 8, 8), n=2)
    assert not any(m.training for m in model.modules()), "remets le modèle en eval à la fin"


# ---------------------------------------------------------------- 5.3
def test_l3_identity_priors_give_the_baseline():
    model = DropNet()
    x = torch.randn(3, 1, 16, 16)
    base = predict_baseline(model, x)
    samples = predict_tta(model, x, n=3, g=torch.Generator().manual_seed(0), **IDENTITY)
    assert samples.shape == (3, 3, 16, 16) and samples.dtype == torch.int64
    for s in samples:
        assert torch.equal(s, base), "β = identité et pas de bruit : chaque y_n = la baseline"


@pytest.mark.parametrize("angle, scale", [(0.3, 1.0), (0.0, 1.2), (-0.25, 0.85)])
def test_l3_prediction_is_put_back_in_place(angle, scale):
    masks = centred_masks(n=2, size=64)
    samples = predict_tta(
        Oracle(), masks[:, None].float(), n=2, g=torch.Generator().manual_seed(0),
        angle_range=(angle, angle), scale_range=(scale, scale), noise_std=0.0,
    )
    for s in samples:
        organ = (masks > 0) | (s > 0)  # organe dans la vérité OU dans la prédiction
        agree = (s[organ] == masks[organ]).float().mean().item()
        assert agree > 0.9, (
            f"la prédiction n'est pas remise à l'endroit ({agree:.0%} des pixels d'organe corrects) : "
            "image avec affine_matrix(β, inverse=True), prédiction avec affine_matrix(β)"
        )


def test_l3_same_generator_same_samples():
    model = DropNet()
    x = torch.randn(2, 1, 16, 16)
    a = predict_tta(model, x, n=3, g=torch.Generator().manual_seed(1))
    b = predict_tta(model, x, n=3, g=torch.Generator().manual_seed(1))
    assert torch.equal(a, b), "β et e viennent du générateur g : même graine → mêmes prédictions"
    assert not all(torch.equal(a[0], s) for s in a[1:]), "β et e changent à chaque n"


def test_l3_ttd_flag():
    model = DropNet(p=0.5)
    x = torch.randn(2, 1, 16, 16)
    off = predict_tta(model, x, n=4, g=torch.Generator().manual_seed(0), ttd=False, **IDENTITY)
    on = predict_tta(model, x, n=4, g=torch.Generator().manual_seed(0), ttd=True, **IDENTITY)
    assert all(torch.equal(off[0], s) for s in off), "ttd=False : dropout éteint"
    assert not all(torch.equal(on[0], s) for s in on), "ttd=True : dropout allumé (TTA + TTD)"
    assert not any(m.training for m in model.modules()), "remets le modèle en eval à la fin"


# ---------------------------------------------------------------- 5.4
def test_l4_frequencies_small_example():
    samples = torch.tensor([[[[0, 1]]], [[[0, 2]]], [[[1, 2]]], [[[0, 2]]]])  # (N=4, Z=1, H=1, W=2)
    f = label_frequencies(samples, n_classes=3)
    assert f.shape == (3, 1, 1, 2), "(C, Z, H, W) : la classe sur l'axe 0"
    assert f.dtype == torch.float32
    assert torch.allclose(f[:, 0, 0, 0], torch.tensor([0.75, 0.25, 0.0]))
    assert torch.allclose(f[:, 0, 0, 1], torch.tensor([0.0, 0.25, 0.75]))
    assert torch.allclose(f.sum(dim=0), torch.ones(1, 1, 2)), "les fréquences d'un pixel somment à 1"


def test_l4_majority_vote():
    samples = torch.tensor([[[[0, 1]]], [[[0, 2]]], [[[1, 2]]], [[[0, 2]]]])
    v = majority_vote(label_frequencies(samples, n_classes=3))
    assert v.shape == (1, 1, 2) and v.dtype == torch.int64
    assert v.tolist() == [[[0, 2]]]


def test_l4_tie_goes_to_smallest_class():
    samples = torch.cat([torch.zeros(10, 1, 1, 1), 2 * torch.ones(10, 1, 1, 1)]).long()
    assert majority_vote(label_frequencies(samples, n_classes=5)).item() == 0, "égalité 10/10 : argmax prend le 1er"


# ---------------------------------------------------------------- 5.5
def test_l5_entropy_values():
    freq = torch.zeros(5, 1, 1, 3)
    freq[0, 0, 0, 0] = 1.0  # tous d'accord
    freq[:2, 0, 0, 1] = torch.tensor([0.75, 0.25])  # 15 votes contre 5
    freq[:, 0, 0, 2] = 0.2  # 5 classes à égalité
    h = entropy_map(freq)
    assert h.shape == (1, 1, 3)
    assert not torch.isnan(h).any(), "0 ln 0 = 0 : utilise torch.xlogy, pas p * torch.log(p)"
    assert torch.allclose(h[0, 0], torch.tensor([0.0, 0.5623, math.log(5)]), atol=1e-4)


def test_l5_vvc_value():
    samples = torch.zeros(3, 1, 4, 4, dtype=torch.long)
    samples[0].view(-1)[:10] = 3  # volumes de la classe 3 : 10, 12, 14
    samples[1].view(-1)[:12] = 3
    samples[2].view(-1)[:14] = 3
    v = vvc(samples, cls=3)
    assert isinstance(v, float), "renvoie un float Python (.item())"
    assert abs(v - 2 / 12) < 1e-5, "μ = 12, σ = 2 (division par n − 1) → VVC = 1/6"


def test_l5_vvc_constant_volume_is_zero():
    samples = centred_masks(n=1, size=16).expand(5, 1, 16, 16).clone()
    assert vvc(samples, cls=1) == 0.0
