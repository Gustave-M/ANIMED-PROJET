"""Tests du Dice 3D d'évaluation finale : uv run pytest tests/test_dice3d.py -v"""

import pytest
import torch

from animed.dice3d import dice_3d


def test_identical_volumes():
    t = torch.randint(0, 5, (4, 6, 6))
    t[0, 0, :4] = torch.arange(1, 5)  # chaque organe présent
    assert torch.allclose(dice_3d(t, t), torch.ones(4))


def test_known_value():
    target = torch.zeros(2, 4, 4, dtype=torch.long)
    pred = torch.zeros_like(target)
    target[0, :2, :2] = 1          # 4 voxels de foie
    pred[0, :2, :1] = 1            # 2 voxels, tous corrects
    pred[1, 0, 0] = 1              # 1 faux positif
    # TP = 2, FP = 1, FN = 2 -> 4 / 7 ; organes 2..4 absents des deux -> 1
    d = dice_3d(pred, target)
    assert d[0].item() == pytest.approx(4 / 7)
    assert torch.allclose(d[1:], torch.ones(3))


def test_whole_volume_not_slice_mean():
    """Le Dice 3D compte tous les voxels ensemble : ce n'est PAS la moyenne des Dice par coupe."""
    target = torch.zeros(2, 10, 10, dtype=torch.long)
    pred = torch.zeros_like(target)
    target[0] = 1                  # coupe 0 : 100 voxels, parfaite
    pred[0] = 1
    target[1, 0, 0] = 1            # coupe 1 : 1 voxel, raté
    d = dice_3d(pred, target)[0].item()
    assert d == pytest.approx(200 / 201)   # moyenne par coupe donnerait 0.5


def test_shape_mismatch():
    with pytest.raises(ValueError):
        dice_3d(torch.zeros(2, 3, 3, dtype=torch.long), torch.zeros(2, 3, 4, dtype=torch.long))
