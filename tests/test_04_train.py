"""Tests du chapitre 4. Lancer une leçon : uv run pytest tests/test_04_train.py -k l1 -v"""

import json
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from animed.train import (
    confusion_counts,
    cross_entropy,
    dice_from_counts,
    dice_mean_std,
    evaluate,
    evaluate_per_patient,
    fit,
    make_optimizer,
    one_hot,
    seg_loss,
    soft_dice_loss,
    train_step,
)
from animed.unet import UNet


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def toy_batch(n: int = 2, size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Des masques simples (un carré par classe) et une image qui les « montre »."""
    masks = torch.zeros(n, size, size, dtype=torch.long)
    q = size // 4
    masks[:, q : 2 * q, q : 2 * q] = 1
    masks[:, q : 2 * q, 2 * q : 3 * q] = 2
    masks[:, 2 * q : 3 * q, q : 2 * q] = 3
    masks[:, 2 * q : 3 * q, 2 * q : 3 * q] = 4
    imgs = masks[:, None].float() / 4 + 0.1 * torch.randn(n, 1, size, size)
    return imgs, masks


def perfect_logits(target: torch.Tensor, n_classes: int = 5) -> torch.Tensor:
    return 20.0 * F.one_hot(target, n_classes).permute(0, 3, 1, 2).float()


# ---------------------------------------------------------------- 4.1
def test_l1_counts_small_example():
    target = torch.tensor([[[0, 1, 1], [0, 1, 2]]])  # (1, 2, 3)
    pred = torch.tensor([[[0, 1, 0], [1, 1, 2]]])
    tp, fp, fn = confusion_counts(pred, target, n_classes=3)
    assert tp.tolist() == [1, 2, 1]
    assert fp.tolist() == [1, 1, 0]
    assert fn.tolist() == [1, 1, 0]
    assert tp.dtype == torch.int64 and tp.shape == (3,)


def test_l1_counts_add_up():
    target = torch.randint(0, 5, (3, 16, 16))
    pred = torch.randint(0, 5, (3, 16, 16))
    tp, fp, fn = confusion_counts(pred, target, n_classes=5)
    assert (tp + fn).sum() == target.numel(), "chaque pixel du masque est soit TP soit FN de sa classe"
    assert (tp + fp).sum() == pred.numel(), "chaque pixel prédit est soit TP soit FP de sa classe"


def test_l1_dice_values():
    tp, fp, fn = torch.tensor([1, 2, 1]), torch.tensor([1, 1, 0]), torch.tensor([1, 1, 0])
    d = dice_from_counts(tp, fp, fn)
    assert d.shape == (3,)
    assert torch.allclose(d.float(), torch.tensor([0.5, 2 / 3, 1.0]), atol=1e-6)


def test_l1_dice_absent_class_is_nan():
    d = dice_from_counts(torch.tensor([3, 0, 0]), torch.tensor([0, 2, 0]), torch.tensor([0, 0, 0]))
    assert d[0] == 1.0
    assert d[1] == 0.0, "classe prédite mais absente du masque : Dice = 0"
    assert math.isnan(d[2].item()), "classe absente partout : Dice indéfini → NaN"


# ---------------------------------------------------------------- 4.2
def test_l2_one_hot():
    target = torch.tensor([[[0, 2], [1, 2]]])  # (1, 2, 2)
    oh = one_hot(target, n_classes=3)
    assert oh.shape == (1, 3, 2, 2), "(N, H, W) → (N, C, H, W) : la classe sur l'axe 1"
    assert oh.dtype == torch.float32
    assert oh[0, :, 0, 1].tolist() == [0.0, 0.0, 1.0]
    assert torch.equal(oh.sum(dim=1), torch.ones(1, 2, 2))


def test_l2_cross_entropy_matches_pytorch():
    logits = torch.randn(2, 5, 8, 8)
    target = torch.randint(0, 5, (2, 8, 8))
    ce = cross_entropy(logits, target)
    assert ce.shape == (), "un seul nombre : la moyenne sur tous les pixels"
    assert torch.allclose(ce, F.cross_entropy(logits, target), atol=1e-5)


def test_l2_cross_entropy_extremes():
    target = torch.randint(0, 5, (1, 4, 4))
    assert cross_entropy(perfect_logits(target), target) < 1e-6
    uniform = torch.zeros(1, 5, 4, 4)
    assert torch.allclose(cross_entropy(uniform, target), torch.tensor(math.log(5)), atol=1e-5), "logits nuls → CE = log(C)"


def test_l2_cross_entropy_is_stable():
    target = torch.zeros(1, 2, 2, dtype=torch.long)
    logits = torch.zeros(1, 5, 2, 2)
    logits[:, 1] = 1000.0  # très confiant… et faux
    ce = cross_entropy(logits, target)
    assert torch.isfinite(ce), "utilise F.log_softmax, pas torch.log(F.softmax(...))"


# ---------------------------------------------------------------- 4.3
def test_l3_dice_loss_extremes():
    _, target = toy_batch()
    assert soft_dice_loss(perfect_logits(target), target) < 1e-4
    wrong = perfect_logits(torch.zeros_like(target))  # tout prédit « fond »
    assert soft_dice_loss(wrong, target) > 0.99


def test_l3_dice_loss_value():
    logits = torch.zeros(1, 3, 1, 2)
    logits[0, 1, 0, 0] = math.log(2.0)  # probas du pixel 0 : (1/4, 2/4, 1/4)
    target = torch.tensor([[[1, 2]]])
    # classe 1 : 2·0.5 / (0.5+1/3 + 1)   classe 2 : 2·(1/3) / (0.25+1/3 + 1)
    d1 = (2 * 0.5 + 1e-5) / (0.5 + 1 / 3 + 1 + 1e-5)
    d2 = (2 / 3 + 1e-5) / (0.25 + 1 / 3 + 1 + 1e-5)
    expected = 1 - (d1 + d2) / 2  # le fond (classe 0) n'est PAS dans la moyenne
    assert torch.allclose(soft_dice_loss(logits, target), torch.tensor(expected), atol=1e-5), (
        "Dice par classe sur tout le batch, moyenne des classes 1..C-1 (sans le fond)"
    )


def test_l3_dice_loss_has_gradient():
    logits = torch.randn(2, 5, 8, 8, requires_grad=True)
    soft_dice_loss(logits, torch.randint(0, 5, (2, 8, 8))).backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0, "pas d'argmax dans la loss !"


def test_l3_seg_loss_is_the_sum():
    logits = torch.randn(2, 5, 8, 8)
    target = torch.randint(0, 5, (2, 8, 8))
    assert torch.allclose(seg_loss(logits, target), cross_entropy(logits, target) + soft_dice_loss(logits, target))


# ---------------------------------------------------------------- 4.4
def test_l4_optimizer_settings():
    model = UNet(base=4)
    opt = make_optimizer(model)
    assert isinstance(opt, torch.optim.Adam)
    assert opt.param_groups[0]["lr"] == 1e-3 and opt.param_groups[0]["weight_decay"] == 1e-7
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n_opt == sum(p.numel() for p in model.parameters()), "tous les poids du modèle"


def test_l4_train_step_returns_float_and_sets_train_mode():
    model = UNet(base=4, p_drop=0.0).eval()
    imgs, masks = toy_batch()
    loss = train_step(model, imgs, masks, make_optimizer(model))
    assert isinstance(loss, float), "renvoie loss.item()"
    assert model.training, "train_step doit mettre le modèle en mode train"


def test_l4_train_step_updates_weights():
    model = UNet(base=4, p_drop=0.0)
    before = [p.detach().clone() for p in model.parameters()]
    train_step(model, *toy_batch(), make_optimizer(model))
    changed = sum(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
    assert changed > 0.9 * len(before), "optimizer.step() oublié ?"


def test_l4_train_step_zeroes_gradients():
    model = UNet(base=4, p_drop=0.0)
    imgs, masks = toy_batch()
    opt = torch.optim.SGD(model.parameters(), lr=0.0)  # lr = 0 : les poids ne bougent pas
    train_step(model, imgs, masks, opt)
    g1 = model.outc.weight.grad.clone()
    train_step(model, imgs, masks, opt)
    assert torch.allclose(model.outc.weight.grad, g1, atol=1e-6), "optimizer.zero_grad() oublié : les gradients s'additionnent"


def test_l4_overfit_one_batch():
    model = UNet(base=8, p_drop=0.0)
    imgs, masks = toy_batch(n=2, size=32)
    opt = make_optimizer(model, lr=1e-2)  # lr ×10 : juste pour que le test soit rapide
    losses = [train_step(model, imgs, masks, opt) for _ in range(100)]
    assert losses[-1] < 0.1 * losses[0], f"la loss doit chuter sur un batch fixe ({losses[0]:.3f} → {losses[-1]:.3f})"


# ---------------------------------------------------------------- 4.5
class Oracle(nn.Module):
    """Faux modèle : l'image EST le masque (en float), il renvoie des logits parfaits."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1))
        self.modes = []

    def forward(self, x):
        self.modes.append(self.training)
        self.grad_enabled = torch.is_grad_enabled()
        return perfect_logits(x[:, 0].round().long()) * self.w


def mask_loader(n: int = 6, batch_size: int = 4) -> DataLoader:
    _, masks = toy_batch(n=n, size=16)
    return DataLoader(TensorDataset(masks[:, None].float(), masks), batch_size=batch_size)


def test_l5_perfect_model_scores_one():
    d = evaluate(Oracle(), mask_loader(), n_classes=5)
    assert d.shape == (5,)
    assert torch.allclose(d.float(), torch.ones(5))


def test_l5_eval_mode_and_no_grad():
    model = Oracle().train()
    evaluate(model, mask_loader(), n_classes=5)
    assert model.modes and not any(model.modes), "model.eval() avant la boucle"
    assert not model.grad_enabled, "torch.no_grad() : pas de gradient en validation"


def test_l5_counts_are_accumulated_over_the_loader():
    # batch 1 : prédiction parfaite ; batch 2 : la classe 1 est ratée sur 1 seul pixel.
    _, m = toy_batch(n=2, size=16)
    imgs = m[:, None].float().clone()
    imgs[1, 0, 4, 4] = 0.0  # un pixel de classe 1 prédit « fond »
    dl = DataLoader(TensorDataset(imgs, m), batch_size=1)
    d = evaluate(Oracle(), dl, n_classes=5)
    tp = 2 * 16 - 1
    expected = 2 * tp / (2 * tp + 0 + 1)  # 1 FN sur l'ensemble des 2 coupes
    assert abs(d[1].item() - expected) < 1e-6, "accumule TP/FP/FN sur tout le loader, puis UN Dice"


# ---------------------------------------------------------------- 4.6
def test_l6_per_patient_shape_and_values():
    good = mask_loader()
    _, m = toy_batch(n=2, size=16)
    imgs = m[:, None].float().clone()
    imgs[:, 0][m == 1] = 0.0  # classe 1 jamais trouvée chez ce patient
    bad = DataLoader(TensorDataset(imgs, m), batch_size=2)
    d = evaluate_per_patient(Oracle(), {1: good, 8: bad}, n_classes=5)
    assert d.shape == (2, 5), "(P, C) : une ligne par patient"
    assert torch.allclose(d[0], torch.ones(5))
    assert d[1, 1] == 0.0 and d[1, 2] == 1.0


def test_l6_one_row_per_patient_in_dict_order(monkeypatch):
    import animed.train as T

    fake = {"a": torch.full((5,), 0.1), "b": torch.full((5,), 0.2), "c": torch.full((5,), 0.3)}
    monkeypatch.setattr(T, "evaluate", lambda model, dl, *a, **k: fake[dl])
    d = T.evaluate_per_patient(None, {19: "c", 1: "a", 8: "b"})
    assert d[:, 0].tolist() == pytest.approx([0.3, 0.1, 0.2]), "appelle evaluate sur chaque loader, dans l'ordre du dict"


def test_l6_mean_std_shapes_and_values():
    dice = torch.tensor([[0.99, 0.90, 0.80, 0.85, 0.70],
                         [0.98, 0.80, 0.70, 0.75, 0.60],
                         [0.97, 0.85, 0.90, 0.95, 0.80]])
    mean, std = dice_mean_std(dice)
    assert mean.shape == (5,) and std.shape == (5,), "moyenne et std sur l'axe des patients (dim=0)"
    assert torch.allclose(mean, torch.tensor([0.98, 0.85, 0.80, 0.85, 0.70]), atol=1e-5)
    assert torch.allclose(std, torch.tensor([0.01, 0.05, 0.10, 0.10, 0.10]), atol=1e-5)


def test_l6_std_uses_n_minus_1():
    _, std = dice_mean_std(torch.tensor([[0.90], [0.80], [0.85]]))
    assert abs(std.item() - 0.05) < 1e-5, f"division par n - 1 (0.0500), pas par n (0.0408) : obtenu {std.item():.4f}"


# ---------------------------------------------------------------- 4.7
def tiny_loaders():
    imgs, masks = toy_batch(n=6, size=32)
    train = DataLoader(TensorDataset(imgs[:4], masks[:4]), batch_size=2, shuffle=True)
    val = DataLoader(TensorDataset(imgs[4:], masks[4:]), batch_size=2)
    return train, val


def tiny_val_dls() -> dict[int, DataLoader]:
    """Deux « patients » de validation d'une coupe chacun."""
    imgs, masks = toy_batch(n=2, size=32)
    return {p: DataLoader(TensorDataset(imgs[i : i + 1], masks[i : i + 1]), batch_size=2) for i, p in enumerate([1, 8])}


def test_l7_history_one_entry_per_epoch(tmp_path):
    train_dl, _ = tiny_loaders()  # 2 batches par époque
    hist = fit(UNet(base=4, p_drop=0.0), train_dl, tiny_val_dls(), n_epochs=3, ckpt_path=tmp_path / "best.pt")
    assert set(hist) >= {"epoch", "train_loss", "val_dice"}
    assert hist["epoch"] == [1, 2, 3], "epoch compte à partir de 1 : range(1, n_epochs + 1)"
    assert len(hist["train_loss"]) == 3, "UN point par époque (la moyenne de ses batches), pas un par itération"
    assert all(isinstance(x, float) for x in hist["train_loss"])
    assert torch.tensor(hist["val_dice"]).shape == (3, 2, 5), "val_dice : une matrice (P, C) par époque"
    json.dumps(hist)  # doit passer : .tolist(), pas de tenseur dans l'historique


def test_l7_train_loss_is_the_epoch_mean(tmp_path, monkeypatch):
    import animed.train as T

    fake_losses = iter([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    monkeypatch.setattr(T, "train_step", lambda *a, **k: next(fake_losses))
    train_dl, _ = tiny_loaders()  # 2 batches par époque → (1+2)/2, (3+4)/2, (5+6)/2
    hist = T.fit(UNet(base=4, p_drop=0.0), train_dl, tiny_val_dls(), n_epochs=3, ckpt_path=tmp_path / "b.pt")
    assert hist["train_loss"] == pytest.approx([1.5, 3.5, 5.5])


def test_l7_saves_a_loadable_checkpoint(tmp_path):
    train_dl, _ = tiny_loaders()
    ckpt = tmp_path / "best.pt"
    fit(UNet(base=4, p_drop=0.0), train_dl, tiny_val_dls(), n_epochs=2, ckpt_path=ckpt)
    assert ckpt.exists(), "torch.save(model.state_dict(), ckpt_path) au meilleur score de validation"
    UNet(base=4, p_drop=0.0).load_state_dict(torch.load(ckpt))


def test_l7_keeps_the_best_not_the_last(tmp_path, monkeypatch):
    import animed.train as T

    # Dice (P=2, C=5) « truqués » des 3 validations. Le fond (0.99) ne doit PAS compter dans le score.
    def fake(organs):
        return torch.tensor([[0.99, *organs], [0.99, *organs]])

    vals = iter([fake([0.2] * 4), fake([0.9, 0.5, 0.5, 0.5]), fake([0.4] * 4)])  # scores 0.2, 0.6, 0.4
    monkeypatch.setattr(T, "evaluate_per_patient", lambda *a, **k: next(vals))
    saved = []
    real_save = torch.save
    monkeypatch.setattr(torch, "save", lambda obj, path: (saved.append(path), real_save(obj, path)))
    train_dl, _ = tiny_loaders()
    hist = T.fit(UNet(base=4, p_drop=0.0), train_dl, tiny_val_dls(), n_epochs=3, ckpt_path=tmp_path / "b.pt")
    assert len(saved) == 2, "score = dice[:, 1:].mean() : sauvegarde à 0.2 puis à 0.6, mais pas à 0.4"
    assert torch.tensor(hist["val_dice"])[1, 0, 1].item() == pytest.approx(0.9), "val_dice garde le Dice brut (P, C)"
