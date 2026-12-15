"""Tests du chapitre 6. Lancer une leçon : uv run pytest tests/test_06_eval.py -k l1 -v"""

import math

import pytest
import torch

from animed.evaluate import (
    assd,
    confident_error_fraction,
    dice_vs_n,
    error_rate_by_uncertainty,
    evaluate_volume,
    min_distances,
    pearson,
    roi_mask,
    surface,
    surface_points,
    voxel_spacing,
)


def cube(shape=(7, 7, 7), lo=1, hi=6) -> torch.Tensor:
    """Un masque bool avec un cube plein [lo, hi)³ au milieu."""
    m = torch.zeros(shape, dtype=torch.bool)
    m[lo:hi, lo:hi, lo:hi] = True
    return m


# ---------------------------------------------------------------------------
# Leçon 6.1 — voxel_spacing, surface
# ---------------------------------------------------------------------------
def test_l1_spacing_patient_1():
    dz, dy, dx = voxel_spacing(1)
    assert dz == pytest.approx(7.70, abs=1e-2), "dz = l'épaisseur de coupe, 3e valeur de get_zooms()"
    assert dy == pytest.approx(1.54296875, abs=1e-5)
    assert dx == pytest.approx(1.54296875, abs=1e-5)


def test_l1_spacing_accounts_for_resize():
    # patient 19 : 320 × 320 pixels de 1.359 mm, ramenés à 256 × 256
    dz, dy, dx = voxel_spacing(19)
    assert dz == pytest.approx(9.0, abs=1e-2)
    assert dy == pytest.approx(1.359375 * 320 / 256, abs=1e-5), "as-tu multiplié par H / size ?"
    assert dx == pytest.approx(1.359375 * 320 / 256, abs=1e-5)
    assert voxel_spacing(19, size=128)[1] == pytest.approx(2 * dy, abs=1e-5)


def test_l1_surface_shape_and_dtype():
    s = surface(cube())
    assert s.shape == (7, 7, 7)
    assert s.dtype == torch.bool


def test_l1_surface_of_cube():
    # cube 5³ = 125 voxels, dont un intérieur 3³ = 27 : 98 voxels de surface
    s = surface(cube())
    assert s.sum().item() == 98
    assert not s[3, 3, 3], "le centre du cube n'est pas sur la surface"
    assert s[1, 3, 3] and s[3, 1, 3] and s[3, 3, 5]
    assert not s[0].any(), "un voxel hors du masque n'est jamais sur la surface"


def test_l1_surface_uses_6_neighbours():
    # une croix 3D : le centre a ses 6 voisins (faces) dans le masque, mais pas les diagonales
    m = torch.zeros(3, 3, 3, dtype=torch.bool)
    m[1, 1, :] = m[1, :, 1] = m[:, 1, 1] = True
    s = surface(m)
    assert not s[1, 1, 1], "avec 6 voisins, le centre de la croix est intérieur"
    assert s.sum().item() == 6


def test_l1_volume_border_counts_as_outside():
    # tout le volume est plein : seuls les voxels qui ont 6 voisins DANS le volume sont intérieurs
    m = torch.ones(3, 4, 4, dtype=torch.bool)
    s = surface(m)
    assert s.sum().item() == 3 * 4 * 4 - 1 * 2 * 2, "le bord du volume doit compter comme « dehors »"
    assert s[0].all() and s[2].all(), "la première et la dernière coupe sont entièrement de la surface"


# ---------------------------------------------------------------------------
# Leçon 6.2 — surface_points, min_distances, assd
# ---------------------------------------------------------------------------
def test_l2_surface_points_in_mm():
    m = torch.zeros(4, 5, 6, dtype=torch.bool)
    m[2, 3, 4] = True
    pts = surface_points(m, (5.0, 1.5, 2.0))
    assert pts.shape == (1, 3)
    assert pts.dtype == torch.float32
    assert torch.allclose(pts, torch.tensor([[10.0, 4.5, 8.0]])), "(z, y, x) × (dz, dy, dx)"


def test_l2_min_distances_small():
    a = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    b = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
    d = min_distances(a, b)
    assert d.shape == (2,)
    assert torch.allclose(d, torch.tensor([1.0, math.sqrt(49 + 16)]))


def test_l2_min_distances_exact_on_identical_points():
    # des coordonnées en mm (plusieurs centaines) : le mode « mm » de cdist se tromperait d'environ 0.2 mm
    g = torch.Generator().manual_seed(0)
    a = torch.rand(300, 3, generator=g) * 300 + 100
    d = min_distances(a, a)
    assert d.abs().max().item() < 1e-4, "un point est à distance 0 de lui-même : as-tu passé compute_mode ?"


def test_l2_min_distances_chunks_do_not_change_result():
    g = torch.Generator().manual_seed(1)
    a, b = torch.rand(50, 3, generator=g) * 20, torch.rand(30, 3, generator=g) * 20
    assert torch.allclose(min_distances(a, b, chunk=7), min_distances(a, b, chunk=1000))


def test_l2_assd_identical_is_zero():
    assert assd(cube(), cube(), (8.0, 1.5, 1.5)) == pytest.approx(0.0, abs=1e-6)


def test_l2_assd_hand_example():
    # S = {x=0}, G = {x=0, x=1} : d = 0, 0 et 1  ->  (0 + 0 + 1) / 3
    pred = torch.zeros(1, 1, 3, dtype=torch.bool)
    target = torch.zeros(1, 1, 3, dtype=torch.bool)
    pred[0, 0, 0] = True
    target[0, 0, :2] = True
    assert assd(pred, target, (1.0, 1.0, 1.0)) == pytest.approx(1 / 3, abs=1e-6)


def test_l2_assd_uses_spacing_per_axis():
    a = torch.zeros(3, 3, 3, dtype=torch.bool)
    b_x, b_z = a.clone(), a.clone()
    a[1, 1, 0] = True
    b_x[1, 1, 2] = True   # 2 pixels plus loin en x
    b_z[2, 1, 0] = True   # 1 coupe plus loin en z
    sp = (5.0, 1.0, 1.5)
    assert assd(a, b_x, sp) == pytest.approx(3.0, abs=1e-5), "2 pixels × dx = 1.5 mm"
    assert assd(a, b_z, sp) == pytest.approx(5.0, abs=1e-5), "1 coupe × dz = 5 mm"


def test_l2_assd_symmetric():
    a, b = cube(), cube(lo=2, hi=6)
    sp = (2.0, 1.0, 1.0)
    assert assd(a, b, sp) == pytest.approx(assd(b, a, sp), abs=1e-6)
    assert assd(a, b, sp) > 0


def test_l2_assd_empty_is_nan():
    empty = torch.zeros(7, 7, 7, dtype=torch.bool)
    assert math.isnan(assd(empty, cube(), (1.0, 1.0, 1.0)))
    assert math.isnan(assd(cube(), empty, (1.0, 1.0, 1.0)))


# ---------------------------------------------------------------------------
# Leçon 6.3 — evaluate_volume
# ---------------------------------------------------------------------------
def two_organs() -> torch.Tensor:
    t = torch.zeros(4, 10, 10, dtype=torch.long)
    t[1:3, 1:4, 1:4] = 1
    t[1:3, 5:9, 5:9] = 2
    return t


def test_l3_perfect_prediction():
    t = two_organs()
    dice, a = evaluate_volume(t, t, (5.0, 1.0, 1.0), n_classes=3)
    assert dice.shape == (2,) and a.shape == (2,), "une valeur par organe, sans le fond"
    assert torch.allclose(dice, torch.ones(2))
    assert torch.allclose(a, torch.zeros(2), atol=1e-6)


def test_l3_matches_per_class_assd():
    t = two_organs()
    p = t.clone()
    p[1:3, 1:4, 4] = 1     # organe 1 débordé d'une colonne
    p[2, 5:9, 5:9] = 0     # organe 2 raté sur une coupe
    sp = (5.0, 1.5, 1.5)
    dice, a = evaluate_volume(p, t, sp, n_classes=3)
    assert dice[0].item() == pytest.approx(2 * 18 / (24 + 18))
    assert dice[1].item() == pytest.approx(2 * 16 / (16 + 32))
    assert a[0].item() == pytest.approx(assd(p == 1, t == 1, sp), abs=1e-6)
    assert a[1].item() == pytest.approx(assd(p == 2, t == 2, sp), abs=1e-6)


def test_l3_absent_class_is_nan():
    t = two_organs()
    dice, a = evaluate_volume(t, t, (1.0, 1.0, 1.0), n_classes=4)
    assert dice.shape == (3,)
    assert math.isnan(dice[2].item()) and math.isnan(a[2].item()), "classe 3 absente partout : NaN"


# ---------------------------------------------------------------------------
# Leçon 6.4 — dice_vs_n
# ---------------------------------------------------------------------------
def test_l4_identical_samples():
    t = two_organs()
    samples = t.expand(6, -1, -1, -1).clone()
    out = dice_vs_n(samples, t, [1, 3, 6], n_classes=3)
    assert out.shape == (3, 2), "(len(ns), n_classes - 1)"
    assert torch.allclose(out, torch.ones(3, 2))


def test_l4_full_n_does_not_depend_on_permutation():
    g = torch.Generator().manual_seed(0)
    t = two_organs()
    samples = torch.randint(0, 3, (5, 4, 10, 10), generator=g)
    a = dice_vs_n(samples, t, [5], seed=0, n_classes=3)
    b = dice_vs_n(samples, t, [5], seed=123, n_classes=3)
    assert torch.allclose(a, b), "avec n = N, toutes les permutations votent sur les mêmes prédictions"


def test_l4_average_over_permutations():
    # 4 prédictions aux Dice (organe 1, organe 2) connus : (1, 1), (0, 1), (1, 0), (0, 0).
    # Avec n = 1, chaque permutation vote sur sa PREMIÈRE prédiction seulement : le résultat est
    # la moyenne des Dice des premières prédictions des n_perm permutations.
    t = two_organs()
    no1, no2 = t.clone(), t.clone()
    no1[t == 1] = 0
    no2[t == 2] = 0
    samples = torch.stack([t, no1, no2, torch.zeros_like(t)])
    dice_of = torch.tensor([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    g = torch.Generator().manual_seed(7)
    firsts = [torch.randperm(4, generator=g)[0].item() for _ in range(6)]
    expected = dice_of[firsts].mean(dim=0, keepdim=True)
    out = dice_vs_n(samples, t, [1], n_perm=6, seed=7, n_classes=3)
    assert torch.allclose(out, expected), (
        "un seul générateur torch.Generator().manual_seed(seed), puis n_perm appels à torch.randperm(N, generator=g)"
    )


# ---------------------------------------------------------------------------
# Leçon 6.5 — roi_mask, error_rate_by_uncertainty, confident_error_fraction
# ---------------------------------------------------------------------------
def test_l5_roi_is_a_square_per_slice():
    pred = torch.zeros(3, 11, 11, dtype=torch.long)
    target = torch.zeros(3, 11, 11, dtype=torch.long)
    target[1, 5, 5] = 2
    roi = roi_mask(pred, target, margin=2)
    assert roi.shape == (3, 11, 11) and roi.dtype == torch.bool
    assert roi[1].sum().item() == 25, "un carré 5 × 5 autour du pixel"
    assert roi[1, 3:8, 3:8].all()
    assert not roi[0].any() and not roi[2].any(), "la ROI se calcule coupe par coupe"


def test_l5_roi_uses_prediction_too():
    pred = torch.zeros(1, 11, 11, dtype=torch.long)
    target = torch.zeros(1, 11, 11, dtype=torch.long)
    pred[0, 0, 0] = 1
    target[0, 10, 10] = 3
    roi = roi_mask(pred, target, margin=1)
    assert roi.sum().item() == 4 + 4
    assert roi[0, 1, 1] and roi[0, 9, 9]


def test_l5_error_rate_small_example():
    entropy = torch.tensor([0.0, 0.0, 0.2, 0.2, 0.5, 0.9])
    error = torch.tensor([False, True, True, False, True, True])
    roi = torch.tensor([True, True, True, True, True, False])
    edges = torch.tensor([0.0, 1e-6, 0.3, 1.0])
    counts, rate = error_rate_by_uncertainty(entropy, error, roi, edges)
    assert counts.tolist() == [2, 2, 1], "le dernier pixel est hors ROI"
    assert torch.allclose(rate, torch.tensor([0.5, 0.5, 1.0]))


def test_l5_error_rate_last_edge_and_empty_bin():
    entropy = torch.tensor([0.0, math.log(5)])
    error = torch.tensor([False, True])
    roi = torch.ones(2, dtype=torch.bool)
    edges = torch.tensor([0.0, 1e-6, 0.5, math.log(5)])
    counts, rate = error_rate_by_uncertainty(entropy, error, roi, edges)
    assert counts.tolist() == [1, 0, 1], "H = ln 5 (la dernière borne) va dans le dernier bac"
    assert rate[0].item() == 0.0 and rate[2].item() == 1.0
    assert math.isnan(rate[1].item()), "bac vide : 0 / 0 = NaN"


def test_l5_confident_error_fraction():
    entropy = torch.tensor([0.0, 0.0, 0.3, 0.0, 0.0])
    error = torch.tensor([True, True, True, False, True])
    roi = torch.tensor([True, True, True, True, False])
    assert confident_error_fraction(entropy, error, roi) == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# Leçon 6.6 — pearson
# ---------------------------------------------------------------------------
def test_l6_pearson_linear():
    x = torch.tensor([0.1, 0.2, 0.4, 0.8])
    assert pearson(x, 3 * x + 1) == pytest.approx(1.0, abs=1e-6)
    assert pearson(x, -2 * x) == pytest.approx(-1.0, abs=1e-6)


def test_l6_pearson_matches_numpy():
    g = torch.Generator().manual_seed(0)
    x, y = torch.rand(12, generator=g), torch.rand(12, generator=g)
    expected = torch.corrcoef(torch.stack([x, y]))[0, 1].item()
    assert isinstance(pearson(x, y), float)
    assert pearson(x, y) == pytest.approx(expected, abs=1e-5)
