"""Tests du chapitre 1. Lancer une leçon : uv run pytest tests/test_01_unet.py -k l1 -v"""

import pytest
import torch
import torch.nn as nn

from animed.unet import DoubleConv, Down, Up, UNet, enable_mc_dropout


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


# ---------------------------------------------------------------- 1.1
def test_l1_keeps_spatial_size():
    out = DoubleConv(1, 64)(torch.randn(2, 1, 32, 32))
    assert out.shape == (2, 64, 32, 32)


def test_l1_structure():
    m = DoubleConv(3, 16)
    assert isinstance(m.block, nn.Sequential), "self.block doit être un nn.Sequential"
    kinds = [type(layer) for layer in m.block]
    assert kinds == [nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.Conv2d, nn.BatchNorm2d, nn.ReLU]
    for conv in (m.block[0], m.block[3]):
        assert conv.kernel_size == (3, 3)
        assert conv.padding == (1, 1)
        assert conv.bias is None, "Pas de biais dans une conv suivie d'une BatchNorm (cf. leçon)"


def test_l1_mid_channels():
    m = DoubleConv(128, 64, mid_ch=32)
    assert m.block[0].out_channels == 32
    assert m.block[3].in_channels == 32
    assert DoubleConv(8, 4).block[0].out_channels == 4, "mid_ch vaut out_ch par défaut"


def test_l1_param_count():
    i, mid, o = 5, 7, 11
    expected = 9 * i * mid + 2 * mid + 9 * mid * o + 2 * o
    assert n_params(DoubleConv(i, o, mid_ch=mid)) == expected


# ---------------------------------------------------------------- 1.2
def test_l2_halves_spatial_size():
    out = Down(64, 128)(torch.randn(2, 64, 32, 32))
    assert out.shape == (2, 128, 16, 16)


def test_l2_odd_size_floors():
    out = Down(4, 8)(torch.randn(1, 4, 33, 31))
    assert out.shape == (1, 8, 16, 15)


def test_l2_structure():
    m = Down(4, 8)
    assert isinstance(m.pool, nn.MaxPool2d)
    assert isinstance(m.conv, DoubleConv)


# ---------------------------------------------------------------- 1.3
def test_l3_structure():
    m = Up(128, 64)
    assert isinstance(m.up, nn.ConvTranspose2d)
    assert (m.up.in_channels, m.up.out_channels) == (128, 64)
    assert m.up.kernel_size == (2, 2) and m.up.stride == (2, 2)
    assert isinstance(m.conv, DoubleConv)
    assert m.conv.block[0].in_channels == 128, "après concat : in_ch//2 (up) + in_ch//2 (skip)"


def test_l3_shape_even():
    out = Up(128, 64)(torch.randn(2, 128, 8, 8), torch.randn(2, 64, 16, 16))
    assert out.shape == (2, 64, 16, 16)


def test_l3_shape_odd_skip():
    out = Up(16, 8)(torch.randn(1, 16, 8, 7), torch.randn(1, 8, 17, 15))
    assert out.shape == (1, 8, 17, 15)


# ---------------------------------------------------------------- 1.4
def test_l4_output_shape():
    model = UNet(in_channels=1, n_classes=5, base=8)
    assert model(torch.randn(2, 1, 64, 64)).shape == (2, 5, 64, 64)


@pytest.mark.parametrize("size", [(250, 250), (97, 130)])
def test_l4_any_input_size(size):
    model = UNet(base=4).eval()
    assert model(torch.randn(1, 1, *size)).shape == (1, 5, *size)


def test_l4_structure():
    m = UNet(in_channels=1, n_classes=5, base=8, p_drop=0.3)
    chans = [m.inc.block[3].out_channels] + [getattr(m, f"down{k}").conv.block[3].out_channels for k in range(1, 5)]
    assert chans == [8, 16, 32, 64, 128]
    assert isinstance(m.outc, nn.Conv2d) and m.outc.kernel_size == (1, 1) and m.outc.out_channels == 5
    assert isinstance(m.dropout, nn.Dropout2d) and m.dropout.p == 0.3


def test_l4_full_size_param_count():
    n = n_params(UNet(in_channels=1, n_classes=5, base=64))
    assert 30_000_000 < n < 32_000_000, f"{n:,} paramètres : le U-Net classique en a ~31M"


def test_l4_returns_logits_not_probas():
    out = UNet(base=4).eval()(torch.randn(1, 1, 32, 32))
    assert not torch.allclose(out.softmax(1).sum(1), out.sum(1)), "Pas de softmax dans forward()"


def test_l4_dropout_is_stochastic_in_train_only():
    model = UNet(base=4, p_drop=0.5)
    x = torch.randn(1, 1, 32, 32)
    model.train()
    assert not torch.allclose(model(x), model(x))
    model.eval()
    assert torch.allclose(model(x), model(x))


def test_l4_gradient_reaches_every_parameter():
    model = UNet(base=4)
    model(torch.randn(2, 1, 32, 32)).sum().backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert not missing, f"Paramètres jamais utilisés dans forward(): {missing}"


# ---------------------------------------------------------------- 1.5
def test_l5_modes():
    model = enable_mc_dropout(UNet(base=4))
    assert isinstance(model, UNet), "la fonction doit retourner le modèle"
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            assert not mod.training, "BatchNorm doit rester en eval"
        if isinstance(mod, (nn.Dropout, nn.Dropout2d)):
            assert mod.training, "Dropout doit être actif"


def test_l5_stochastic_but_bn_frozen():
    model = UNet(base=4)
    model.train()
    model(torch.randn(4, 1, 32, 32))  # pour avoir des running stats non triviales
    enable_mc_dropout(model)
    before = model.inc.block[1].running_mean.clone()
    x = torch.randn(1, 1, 32, 32)
    with torch.no_grad():
        assert not torch.allclose(model(x), model(x))
    assert torch.equal(before, model.inc.block[1].running_mean), "les running stats de BN ont bougé"
