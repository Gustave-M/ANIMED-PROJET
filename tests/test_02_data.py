"""Tests du chapitre 2. Lancer une leçon : uv run pytest tests/test_02_data.py -k l1 -v"""

import nibabel as nib
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler

from animed.data import (
    DATA_DIR,
    TRAIN_IDS,
    ChaosSlices,
    load_exam,
    make_loaders,
    normalize,
    resize_slice,
    split_by_patient,
)


# ---------------------------------------------------------------- 2.1
def test_l1_load_exam_shapes_and_dtypes():
    img, mask = load_exam(1)
    assert img.shape == (36, 256, 256), "attendu (Z, H, W) : les coupes en premier"
    assert img.dtype == torch.float32
    assert mask.shape == img.shape
    assert mask.dtype == torch.int64
    assert set(mask.unique().tolist()) == {0, 1, 2, 3, 4}


def test_l1_slice_orientation_matches_nibabel():
    img, mask = load_exam(2)
    ref = nib.load(DATA_DIR / "02-T2SPIR-src.nii.gz").get_fdata()
    assert np.allclose(img[10].numpy(), ref[:, :, 10]), "img[z] doit être la coupe ref[:, :, z]"


def test_l1_test_exam_has_no_mask():
    img, mask = load_exam(21)
    assert img.shape == (31, 256, 256)
    assert mask is None


def test_l1_normalize():
    vol = torch.rand(4, 16, 16) * 1000 + 50
    before = vol.clone()
    out = normalize(vol)
    assert out.dtype == torch.float32
    assert abs(out.mean().item()) < 1e-4
    assert abs(out.std().item() - 1) < 1e-4
    assert torch.equal(vol, before), "normalize ne doit pas modifier son entrée"


# ---------------------------------------------------------------- 2.2
def test_l2_shapes_and_dtypes():
    img, mask = resize_slice(torch.rand(320, 320), torch.randint(0, 5, (320, 320)), size=256)
    assert img.shape == (256, 256) and img.dtype == torch.float32
    assert mask.shape == (256, 256) and mask.dtype == torch.int64


def test_l2_mask_has_no_invented_labels():
    mask = torch.zeros(8, 8, dtype=torch.long)
    mask[:, ::2] = 4  # rayures 0 / 4
    _, out = resize_slice(torch.rand(8, 8), mask, size=13)
    assert set(out.unique().tolist()) <= {0, 4}, "interpolation bilinéaire sur le masque ? (1, 2, 3 inventés)"


def test_l2_image_is_smooth_not_nearest():
    img = torch.zeros(4, 4)
    img[:, 2:] = 1.0
    out, _ = resize_slice(img, None, size=8)
    assert ((out > 0.01) & (out < 0.99)).any(), "l'image doit être interpolée en bilinéaire"


def test_l2_mask_is_optional_and_same_size_is_identity():
    img = torch.rand(256, 256)
    out, mask = resize_slice(img, None, size=256)
    assert mask is None
    assert torch.allclose(out, img, atol=1e-6)


# ---------------------------------------------------------------- 2.3
@pytest.fixture(scope="module")
def ds12():
    return ChaosSlices([1, 2], size=128)


def test_l3_is_a_dataset_with_one_item_per_slice(ds12):
    assert isinstance(ds12, Dataset)
    assert len(ds12) == 36 + 26


def test_l3_item_shapes_and_dtypes(ds12):
    img, mask = ds12[0]
    assert img.shape == (1, 128, 128) and img.dtype == torch.float32, "image : (C=1, H, W)"
    assert mask.shape == (128, 128) and mask.dtype == torch.int64, "masque : (H, W) sans canal"


def test_l3_index_order_and_normalization(ds12):
    raw, raw_mask = load_exam(2)
    exp_img, exp_mask = resize_slice(normalize(raw)[5], raw_mask[5], size=128)
    img, mask = ds12[36 + 5]
    assert torch.allclose(img[0], exp_img, atol=1e-5), "item 41 = examen 2, coupe 5, normalisé par volume"
    assert torch.equal(mask, exp_mask)


def test_l3_transform_is_applied():
    calls = []

    def flip(img, mask):
        calls.append(1)
        return img.flip(-1), mask.flip(-1)

    plain = ChaosSlices([1], size=64)
    flipped = ChaosSlices([1], size=64, transform=flip)
    img, mask = flipped[20]
    assert calls, "transform doit être appelée dans __getitem__"
    assert torch.equal(img, plain[20][0].flip(-1))
    assert torch.equal(mask, plain[20][1].flip(-1))


def test_l3_unlabeled_exam_is_rejected():
    with pytest.raises(ValueError):
        ChaosSlices([21])


# ---------------------------------------------------------------- 2.4
def test_l4_split_is_a_partition():
    train, val = split_by_patient(TRAIN_IDS, n_val=2, seed=0)
    assert len(val) == 2 and len(train) == 6
    assert not set(train) & set(val), "un patient ne doit jamais être des deux côtés"
    assert sorted(train + val) == sorted(TRAIN_IDS)


def test_l4_split_is_reproducible_and_depends_on_seed():
    assert split_by_patient(TRAIN_IDS, 2, seed=3) == split_by_patient(TRAIN_IDS, 2, seed=3)
    vals = {tuple(split_by_patient(TRAIN_IDS, 2, seed=s)[1]) for s in range(10)}
    assert len(vals) > 1, "le split doit changer avec la seed"


def test_l4_input_list_untouched():
    ids = list(TRAIN_IDS)
    split_by_patient(ids, 2, seed=1)
    assert ids == TRAIN_IDS


# ---------------------------------------------------------------- 2.5
@pytest.fixture(scope="module")
def loaders():
    return make_loaders([1, 2], [5], batch_size=4, size=64, train_transform=lambda i, m: (i.flip(-1), m.flip(-1)))


def test_l5_batches(loaders):
    train_dl, val_dl = loaders
    assert isinstance(train_dl, DataLoader) and isinstance(val_dl, DataLoader)
    imgs, masks = next(iter(train_dl))
    assert imgs.shape == (4, 1, 64, 64) and imgs.dtype == torch.float32
    assert masks.shape == (4, 64, 64) and masks.dtype == torch.int64


def test_l5_shuffle_train_not_val(loaders):
    train_dl, val_dl = loaders
    assert isinstance(train_dl.sampler, RandomSampler), "shuffle=True pour l'entraînement"
    assert isinstance(val_dl.sampler, SequentialSampler), "shuffle=False pour la validation"


def test_l5_augmentation_only_on_train(loaders):
    train_dl, val_dl = loaders
    assert train_dl.dataset.transform is not None
    assert val_dl.dataset.transform is None, "jamais d'augmentation sur la validation"
    assert len(val_dl.dataset) == 30
