"""Dice 3D pour l'évaluation finale (comparaison entre équipes).

Ne remplace rien : les Dice de train.py / evaluate.py restent ceux du cours (calculés sur les
volumes redimensionnés en 256 × 256). Ici on compare directement deux fichiers NIfTI, à la
résolution d'origine, comme le fera l'évaluation commune :

    prédiction (H, W, Z)  vs  masque fourni (H, W, Z), labels 0 = fond, 1..4 = organes.

Pour chaque organe c, sur TOUS les voxels du volume :
    Dice_c = 2 |P_c ∩ G_c| / (|P_c| + |G_c|)
    (= 2TP / (2TP + FP + FN), mêmes comptes que confusion_counts)
Convention : organe absent de la prédiction ET du masque -> Dice = 1 (rien à trouver, rien trouvé).
Score d'un patient = moyenne des 4 Dice d'organes ; score d'équipe = moyenne sur les patients.

Usage :
    uv run python -m animed.dice3d PRED.nii.gz MASK.nii.gz
    uv run python -m animed.dice3d --run animed/models/unet_20261118_175942 [--masks DOSSIER]
      -> pour chaque méthode (baseline, TTD, TTA, TTA_TTD), Dice 3D des patients de test
         dont le masque {pid:02d}-T2SPIR-mask.nii.gz existe dans DOSSIER (par défaut DATA_DIR).
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from animed.data import DATA_DIR, TEST_IDS
from animed.train import confusion_counts

ORGANS = ["foie", "rein D", "rein G", "rate"]
METHODS = ["baseline", "TTD", "TTA", "TTA_TTD"]


def load_labels(path: str | Path) -> torch.Tensor:
    """NIfTI de labels -> tenseur int64 (H, W, Z), tel quel (pas de resize, pas de permutation)."""
    return torch.from_numpy(np.asarray(nib.load(path).dataobj).astype(np.int64))


def dice_3d(pred: torch.Tensor, target: torch.Tensor, n_classes: int = 5) -> torch.Tensor:
    """pred, target int64 de même forme (volume entier) -> (n_classes - 1,) : Dice 3D des organes 1..n_classes-1."""
    if pred.shape != target.shape:
        raise ValueError(f"formes différentes : prédiction {tuple(pred.shape)} vs masque {tuple(target.shape)}")
    tp, fp, fn = (t.double() for t in confusion_counts(pred, target, n_classes))
    denom = 2 * tp + fp + fn
    dice = torch.where(denom > 0, 2 * tp / denom.clamp(min=1), torch.ones_like(denom))
    return dice[1:].float()


def dice_3d_files(pred_path: str | Path, mask_path: str | Path, n_classes: int = 5) -> torch.Tensor:
    """Dice 3D (n_classes - 1,) entre deux fichiers NIfTI de labels."""
    return dice_3d(load_labels(pred_path), load_labels(mask_path), n_classes)


def evaluate_run(run_dir: Path, masks_dir: Path = DATA_DIR) -> dict:
    """{méthode: {pid: [Dice des 4 organes]}} pour les patients de test dont le masque est disponible."""
    pred_dir = run_dir / "test_predictions"
    res = {}
    for method in METHODS:
        res[method] = {}
        for pid in TEST_IDS:
            mask = masks_dir / f"{pid:02d}-T2SPIR-mask.nii.gz"
            pred = pred_dir / f"{pid:02d}-T2SPIR-pred-{method}.nii.gz"
            if mask.exists() and pred.exists():
                res[method][pid] = dice_3d_files(pred, mask).tolist()
    return res


def print_table(res: dict) -> None:
    header = f"{'':10}{'patient':>8}" + "".join(f"{o:>9}" for o in ORGANS) + f"{'moyenne':>10}"
    for method, per_pid in res.items():
        if not per_pid:
            continue
        print(f"\n{method}\n{header}")
        for pid, d in per_pid.items():
            print(f"{'':10}{pid:>8}" + "".join(f"{v:9.4f}" for v in d) + f"{np.mean(d):10.4f}")
        all_d = np.array(list(per_pid.values()))
        print(f"{'':10}{'moyenne':>8}" + "".join(f"{v:9.4f}" for v in all_d.mean(0)) + f"{all_d.mean():10.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Dice 3D (évaluation finale, comparaison entre équipes)")
    p.add_argument("pred", nargs="?", help="prédiction NIfTI")
    p.add_argument("mask", nargs="?", help="masque de référence NIfTI")
    p.add_argument("--run", type=Path, help="dossier d'un run (contient test_predictions/)")
    p.add_argument("--masks", type=Path, default=DATA_DIR, help="dossier des masques de test")
    a = p.parse_args()

    if a.run is not None:
        res = evaluate_run(a.run, a.masks)
        if not any(res.values()):
            print(f"aucun masque de test trouvé dans {a.masks} (attendu : {{pid:02d}}-T2SPIR-mask.nii.gz)")
            return
        print_table(res)
        out = a.run / "test_dice3d.json"
        out.write_text(json.dumps(res, indent=1))
        print(f"\nrésultats enregistrés dans {out}")
    elif a.pred and a.mask:
        d = dice_3d_files(a.pred, a.mask)
        for o, v in zip(ORGANS, d.tolist()):
            print(f"{o:8} {v:.4f}")
        print(f"{'moyenne':8} {d.mean().item():.4f}")
    else:
        p.error("donner PRED MASK, ou --run DOSSIER")


if __name__ == "__main__":
    main()
