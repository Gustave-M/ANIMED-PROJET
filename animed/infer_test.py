"""Segmentation des patients de test (21, 22, 32, 39), sans vérité terrain.

Pour chaque patient :
  - prédiction baseline + TTD, TTA, TTA+TTD (vote majoritaire sur N tirages) ;
  - masque prédit enregistré en NIfTI à la résolution d'origine (même affine que l'image source),
    pour pouvoir le comparer plus tard au masque fourni ;
  - carte d'entropie + figure de la coupe où le foie est le plus grand ;
  - VVC par organe (incertitude sur le volume).
Pas de vérité terrain ici : aucun Dice n'est calculé.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap

from animed.data import DATA_DIR, TEST_IDS, load_exam, normalize, resize_slice
from animed.infer import (
    entropy_map, label_frequencies, load_model, majority_vote,
    predict_baseline, predict_tta, predict_ttd, vvc,
)

RUN = Path(__file__).resolve().parent / "models" / "unet_20261118_175942"
OUT = RUN / "test_predictions"
SIZE = 256
N = 20
ORGANS = ["foie", "rein D", "rein G", "rate"]
LABEL_CMAP = ListedColormap(["black", "#2a78d6", "#eb6834", "#1baf7a", "#eda100"])


def load_test_volume(pid: int, size: int = SIZE) -> tuple[torch.Tensor, tuple[int, int]]:
    """Même prétraitement que ChaosSlices, mais sans masque.
    Renvoie (imgs (Z, 1, size, size), taille d'origine (H, W) des coupes)."""
    vol, _ = load_exam(pid)
    vol_n = normalize(vol)
    imgs = torch.stack([resize_slice(vol_n[z], None, size)[0] for z in range(vol.shape[0])])[:, None]
    return imgs, tuple(vol.shape[1:])


def to_original_size(labels: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """(Z, size, size) int64 -> (Z, H, W) int64, au plus proche voisin."""
    return F.interpolate(labels[:, None].float(), size=hw, mode="nearest")[:, 0].long()


def save_nifti(labels: torch.Tensor, pid: int, path: Path) -> None:
    """(Z, H, W) -> NIfTI (H, W, Z) avec l'affine de l'image source."""
    src = nib.load(DATA_DIR / f"{pid:02d}-T2SPIR-src.nii.gz")
    data = labels.permute(1, 2, 0).numpy().astype(np.uint8)
    nib.save(nib.Nifti1Image(data, src.affine), path)


torch.manual_seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = load_model(RUN / "best.pt", device)
OUT.mkdir(exist_ok=True)

results = {}
for pid in TEST_IDS:
    imgs, hw = load_test_volume(pid)
    g = torch.Generator().manual_seed(pid)

    preds, entropies = {"baseline": predict_baseline(model, imgs, device=device)}, {}
    samples = {
        "TTD": predict_ttd(model, imgs, N, device=device),
        "TTA": predict_tta(model, imgs, N, g, device=device),
        "TTA+TTD": predict_tta(model, imgs, N, g, ttd=True, device=device),
    }
    for name, s in samples.items():
        freq = label_frequencies(s)
        preds[name] = majority_vote(freq)
        entropies[name] = entropy_map(freq)

    preds_full = {name: to_original_size(p, hw) for name, p in preds.items()}
    for name, p in preds_full.items():
        save_nifti(p, pid, OUT / f"{pid:02d}-T2SPIR-pred-{name.replace('+', '_')}.nii.gz")

    print(f"\npatient {pid}  ({len(imgs)} coupes, {hw[0]}x{hw[1]})")
    print(f"{'':10}" + "".join(f"{o:>9}" for o in ORGANS) + "   | VVC " + " ".join(f"{o:>7}" for o in ORGANS))
    results[pid] = {}
    for name, p in preds_full.items():
        vols = [(p == c).sum().item() for c in range(1, 5)]
        line = f"{name:10}" + "".join(f"{v:9d}" for v in vols)
        entry = {"volume_px": vols}
        if name in samples:
            vv = [vvc(samples[name], c) for c in range(1, 5)]
            line += "   |     " + " ".join(f"{v:7.3f}" for v in vv)
            entry["vvc"] = vv
        print(line)
        results[pid][name] = entry


    ref = preds["TTA+TTD"]
    n_cls = torch.stack([(ref == c).flatten(1).any(dim=1) for c in range(1, 5)]).sum(dim=0)
    area = (ref > 0).flatten(1).sum(dim=1)
    z = (n_cls * 1_000_000 + area).argmax().item()
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes[0, 0].imshow(imgs[z, 0], cmap="gray")
    axes[0, 0].set_title(f"patient {pid}, coupe {z}")
    axes[1, 0].imshow(preds["baseline"][z], cmap=LABEL_CMAP, vmin=0, vmax=4, interpolation="nearest")
    axes[1, 0].set_title("baseline")
    for j, name in enumerate(samples, start=1):
        axes[0, j].imshow(preds[name][z], cmap=LABEL_CMAP, vmin=0, vmax=4, interpolation="nearest")
        axes[0, j].set_title(f"{name} : vote majoritaire (N={N})")
        im = axes[1, j].imshow(entropies[name][z], cmap="magma", vmin=0, vmax=1.0)
        axes[1, j].set_title(f"{name} : entropie (éq. 12)")
    fig.colorbar(im, ax=axes[1, 1:].tolist(), shrink=0.8, label="entropie (nats)")
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(OUT / f"test_patient{pid}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

(OUT / "test_results.json").write_text(json.dumps(results, indent=1))
print(f"\nmasques NIfTI, figures et résultats enregistrés dans {OUT}/")
