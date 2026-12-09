"""Segmentation des patients de test (21, 22, 32, 39).

Pour chaque patient :
  - prédiction baseline + TTD, TTA, TTA+TTD (vote majoritaire sur N tirages) ;
  - masque prédit enregistré en NIfTI à la résolution d'origine (même affine que l'image source),
    pour pouvoir le comparer plus tard au masque fourni ;
  - carte d'entropie + figure de la coupe où le foie est le plus grand ;
  - VVC par organe (incertitude sur le volume).

Si le masque {pid:02d}-T2SPIR-mask.nii.gz est présent dans DATA_DIR, en plus :
  - Dice et ASSD (Table 1, sur les volumes 256 × 256, comme run_eval.py) ;
  - Dice 3D d'évaluation finale (animed/dice3d.py : NIfTI prédit vs masque, résolution d'origine) ;
  - vérité terrain et carte d'erreurs ajoutées à la figure du patient ;
  - Fig. 2 (Dice vs N), Fig. 4 (incertitude vs erreur), Fig. 5 (VVC vs 1 - Dice) sur les patients
    de test ayant un masque, enregistrées dans test_predictions/ avec le suffixe _test.
Sans masque, rien de tout ça n'est calculé.
"""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap

from animed.data import DATA_DIR, TEST_IDS, load_exam, normalize, resize_slice
from animed.dice3d import dice_3d_files
from animed.evaluate import (
    confident_error_fraction, dice_vs_n, error_rate_by_uncertainty, evaluate_volume, pearson,
    roi_mask, voxel_spacing,
)
from animed.infer import (
    entropy_map, label_frequencies, load_model, majority_vote,
    predict_baseline, predict_tta, predict_ttd, vvc,
)
from animed.train import dice_mean_std

RUN = Path(__file__).resolve().parent / "models" / "unet_20261118_175942"
OUT = RUN / "test_predictions"
SIZE = 256
N = 20
NS = [1, 2, 3, 5, 10, 15, 20]
ORGANS = ["foie", "rein D", "rein G", "rate"]
METHODS = ["baseline", "TTD", "TTA", "TTA+TTD"]
EDGES = torch.tensor([0.0, 1e-6, 0.25, 0.45, 0.6, 0.7, 1.0, math.log(5)])
COLORS = {"baseline": "#7f7f7f", "TTD": "#2a78d6", "TTA": "#eb6834", "TTA+TTD": "#1baf7a"}
LABEL_CMAP = ListedColormap(["black", "#2a78d6", "#eb6834", "#1baf7a", "#eda100"])


def load_test_volume(pid: int, size: int = SIZE) -> tuple[torch.Tensor, torch.Tensor | None, tuple[int, int]]:
    """Même prétraitement que ChaosSlices ; le masque est optionnel.
    Renvoie (imgs (Z, 1, size, size), masks (Z, size, size) ou None, taille d'origine (H, W) des coupes)."""
    vol, mask = load_exam(pid)
    vol_n = normalize(vol)
    imgs = torch.stack([resize_slice(vol_n[z], None, size)[0] for z in range(vol.shape[0])])[:, None]
    masks = None
    if mask is not None:
        masks = torch.stack([resize_slice(vol_n[z], mask[z], size)[1] for z in range(vol.shape[0])])
    return imgs, masks, tuple(vol.shape[1:])


def to_original_size(labels: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """(Z, size, size) int64 -> (Z, H, W) int64, au plus proche voisin."""
    return F.interpolate(labels[:, None].float(), size=hw, mode="nearest")[:, 0].long()


def save_nifti(labels: torch.Tensor, pid: int, path: Path) -> None:
    """(Z, H, W) -> NIfTI (H, W, Z) avec l'affine de l'image source."""
    src = nib.load(DATA_DIR / f"{pid:02d}-T2SPIR-src.nii.gz")
    data = labels.permute(1, 2, 0).numpy().astype(np.uint8)
    nib.save(nib.Nifti1Image(data, src.affine), path)


def pred_path(pid: int, name: str) -> Path:
    return OUT / f"{pid:02d}-T2SPIR-pred-{name.replace('+', '_')}.nii.gz"


torch.manual_seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = load_model(RUN / "best.pt", device)
OUT.mkdir(exist_ok=True)

results = {}
# métriques des patients qui ont un masque
eval_ids = []
dice = {m: [] for m in METHODS}
assd = {m: [] for m in METHODS}
dice3d = {m: [] for m in METHODS}
dvn = {m: [] for m in METHODS[1:]}
vv = {m: [] for m in METHODS[1:]}
H = {m: [] for m in METHODS[1:]}
ERR = {m: [] for m in METHODS[1:]}

for pid in TEST_IDS:
    imgs, masks, hw = load_test_volume(pid)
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
        save_nifti(p, pid, pred_path(pid, name))

    print(f"\npatient {pid}  ({len(imgs)} coupes, {hw[0]}x{hw[1]})")
    print(f"{'':10}" + "".join(f"{o:>9}" for o in ORGANS) + "   | VVC " + " ".join(f"{o:>7}" for o in ORGANS))
    results[pid] = {}
    for name, p in preds_full.items():
        vols = [(p == c).sum().item() for c in range(1, 5)]
        line = f"{name:10}" + "".join(f"{v:9d}" for v in vols)
        entry = {"volume_px": vols}
        if name in samples:
            vv_p = [vvc(samples[name], c) for c in range(1, 5)]
            line += "   |     " + " ".join(f"{v:7.3f}" for v in vv_p)
            entry["vvc"] = vv_p
        print(line)
        results[pid][name] = entry

    if masks is not None:
        eval_ids.append(pid)
        spacing = voxel_spacing(pid)
        for name, s in samples.items():
            roi = roi_mask(preds[name], masks)
            H[name].append(entropies[name][roi])
            ERR[name].append((preds[name] != masks)[roi])
            dvn[name].append(dice_vs_n(s, masks, NS))
            vv[name].append(torch.tensor(results[pid][name]["vvc"]))
        print(f"Dice 3D   " + "".join(f"{o:>9}" for o in ORGANS) + f"{'moyenne':>10}")
        for name, p in preds.items():
            d, a = evaluate_volume(p, masks, spacing)
            d3 = dice_3d_files(pred_path(pid, name), DATA_DIR / f"{pid:02d}-T2SPIR-mask.nii.gz")
            dice[name].append(d)
            assd[name].append(a)
            dice3d[name].append(d3)
            results[pid][name].update(dice=d.tolist(), assd=a.tolist(), dice3d=d3.tolist())
            print(f"{name:10}" + "".join(f"{v:9.4f}" for v in d3.tolist()) + f"{d3.mean().item():10.4f}")

    ref = preds["TTA+TTD"]
    n_cls = torch.stack([(ref == c).flatten(1).any(dim=1) for c in range(1, 5)]).sum(dim=0)
    area = (ref > 0).flatten(1).sum(dim=1)
    z = (n_cls * 1_000_000 + area).argmax().item()
    ncols = 5 if masks is not None else 4
    fig, axes = plt.subplots(2, ncols, figsize=(4 * ncols, 8))
    axes[0, 0].imshow(imgs[z, 0], cmap="gray")
    axes[0, 0].set_title(f"patient {pid}, coupe {z}")
    axes[1, 0].imshow(preds["baseline"][z], cmap=LABEL_CMAP, vmin=0, vmax=4, interpolation="nearest")
    axes[1, 0].set_title("baseline")
    for j, name in enumerate(samples, start=1):
        axes[0, j].imshow(preds[name][z], cmap=LABEL_CMAP, vmin=0, vmax=4, interpolation="nearest")
        axes[0, j].set_title(f"{name} : vote majoritaire (N={N})")
        im = axes[1, j].imshow(entropies[name][z], cmap="magma", vmin=0, vmax=1.0)
        axes[1, j].set_title(f"{name} : entropie (éq. 12)")
    if masks is not None:
        axes[0, 4].imshow(masks[z], cmap=LABEL_CMAP, vmin=0, vmax=4, interpolation="nearest")
        axes[0, 4].set_title("vérité terrain")
        axes[1, 4].imshow(preds["TTA+TTD"][z] != masks[z], cmap="gray", interpolation="nearest")
        axes[1, 4].set_title("TTA+TTD : pixels mal classés")
    fig.colorbar(im, ax=axes[1, 1:4].tolist(), shrink=0.8, label="entropie (nats)")
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(OUT / f"test_patient{pid}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

(OUT / "test_results.json").write_text(json.dumps(results, indent=1))

if eval_ids:
    P = len(eval_ids)
    print(f"\n=== évaluation sur les patients de test avec masque : {eval_ids} ===")
    print(f"{'':10}" + "".join(f"{o:>16}" for o in ORGANS))
    for title, table, scale in [("Dice (%)", dice, 100), ("ASSD (mm)", assd, 1), ("Dice 3D (%)", dice3d, 100)]:
        print(title)
        for m in METHODS:
            t = torch.stack(table[m]) * scale
            mu, sd = dice_mean_std(t)
            print(f"{m:10}" + "".join(f"{a:9.2f} ± {b:4.2f}" for a, b in zip(mu.tolist(), sd.tolist())))
    print("\nDice 3D moyen (4 organes, tous les patients) — score de comparaison entre équipes :")
    for m in METHODS:
        print(f"  {m:10} {torch.stack(dice3d[m]).mean().item():.4f}")

    print("\nerreurs « sûres d'elles » (H = 0) parmi les pixels mal classés de la ROI :")
    labels = ["0"] + [f"{a:.2f}–{b:.2f}" for a, b in zip(EDGES[1:-1].tolist(), EDGES[2:].tolist())]
    labels[1] = f"0–{EDGES[2]:.2f}"
    fig4, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, m in zip(axes, METHODS[1:]):
        h, e = torch.cat(H[m]), torch.cat(ERR[m])
        everywhere = torch.ones_like(e)
        counts, rate = error_rate_by_uncertainty(h, e, everywhere, EDGES)
        frac = confident_error_fraction(h, e, everywhere)
        print(f"  {m:8} {100 * frac:5.1f} %   ({e.sum().item()} pixels mal classés sur {len(e)})   "
              "taux d'erreur par bac : " + " ".join(f"{r:.2f}" for r in rate.tolist()))
        x = range(len(counts))
        ax.bar(x, counts / counts.sum(), color=COLORS[m], alpha=0.4)
        ax.set_yscale("log")
        ax.set_xticks(x, labels, fontsize=8, rotation=30)
        ax.set_xlabel("entropie H (nats)")
        ax.set_title(f"{m} : H = 0 pour {100 * frac:.1f} % des erreurs")
        ax2 = ax.twinx()
        ax2.plot(x, rate, "o-", color="#c0392b")
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("taux d'erreur du bac", color="#c0392b")
    axes[0].set_ylabel("part des pixels de la ROI (log)")
    fig4.suptitle(f"patients de test {eval_ids}")
    fig4.savefig(OUT / "fig4_uncertainty_vs_error_test.png", dpi=110, bbox_inches="tight")

    fig2, axes = plt.subplots(1, 4, figsize=(18, 4), sharex=True)
    for j, (ax, organ) in enumerate(zip(axes, ORGANS)):
        base = torch.stack(dice["baseline"])[:, j].mean().item()
        ax.axhline(base, color=COLORS["baseline"], ls="--", label="baseline")
        for m in METHODS[1:]:
            curve = torch.stack(dvn[m])[:, :, j].mean(dim=0)
            ax.plot(NS, curve, "o-", color=COLORS[m], label=m)
        ax.set_title(organ)
        ax.set_xlabel("N (nombre de prédictions)")
    axes[0].set_ylabel("Dice moyen sur les patients")
    axes[0].legend()
    fig2.suptitle(f"patients de test {eval_ids}")
    fig2.savefig(OUT / "fig2_dice_vs_n_test.png", dpi=110, bbox_inches="tight")
    print(f"\nDice moyen (4 organes, {P} patients) en fonction de N :")
    print(f"{'N':10}" + "".join(f"{n:>7}" for n in NS))
    for m in METHODS[1:]:
        print(f"{m:10}" + "".join(f"{x:7.3f}" for x in torch.stack(dvn[m]).mean(dim=(0, 2)).tolist()))

    print(f"\ncorrélation de Pearson entre VVC et 1 - Dice ({4 * P} points = {P} patients × 4 organes) :")
    fig5, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True, sharey=True)
    for ax, m in zip(axes, METHODS[1:]):
        x = 1 - torch.stack(dice[m]).flatten()
        y = torch.stack(vv[m]).flatten()
        r = pearson(x, y)
        print(f"  {m:8} r = {r:+.2f}")
        for j, organ in enumerate(ORGANS):
            ax.scatter(x[j::4], y[j::4], s=40, label=organ)
        ax.set_title(f"{m} : r = {r:+.2f}")
        ax.set_xlabel("1 − Dice")
    axes[0].set_ylabel("VVC")
    axes[0].legend()
    fig5.suptitle(f"patients de test {eval_ids}")
    fig5.savefig(OUT / "fig5_vvc_vs_dice_test.png", dpi=110, bbox_inches="tight")
    plt.close("all")
else:
    print("\naucun masque de test dans DATA_DIR : pas de Dice / ASSD / figures d'erreur.")

print(f"\nmasques NIfTI, figures et résultats enregistrés dans {OUT}/")
