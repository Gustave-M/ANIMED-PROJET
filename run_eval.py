"""Évaluation complète (Table 1, Fig. 2, Fig. 4, Fig. 5 de l'article) sur les patients de validation.

Lancer depuis la racine du projet :  uv run python run_eval.py
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from animed.data import TRAIN_IDS, split_by_patient
from animed.evaluate import (
    confident_error_fraction, dice_vs_n, error_rate_by_uncertainty, evaluate_volume, pearson,
    roi_mask, voxel_spacing,
)
from animed.infer import (
    entropy_map, label_frequencies, load_model, load_volume, majority_vote,
    predict_baseline, predict_tta, predict_ttd, vvc,
)
from animed.train import dice_mean_std

RUN = Path("animed/models/unet_20261118_175942")      
N = 20
NS = [1, 2, 3, 5, 10, 15, 20]
ORGANS = ["foie", "rein D", "rein G", "rate"]
METHODS = ["baseline", "TTD", "TTA", "TTA+TTD"]
EDGES = torch.tensor([0.0, 1e-6, 0.25, 0.45, 0.6, 0.7, 1.0, math.log(5)])
COLORS = {"baseline": "#7f7f7f", "TTD": "#2a78d6", "TTA": "#eb6834", "TTA+TTD": "#1baf7a"}

torch.manual_seed(0)                                 
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = load_model(RUN / "best.pt", device)
_, val_ids = split_by_patient(TRAIN_IDS, n_val=3)

dice = {m: [] for m in METHODS}
assd = {m: [] for m in METHODS}
dvn = {m: [] for m in METHODS[1:]}
vv = {m: [] for m in METHODS[1:]}
H = {m: [] for m in METHODS[1:]}
ERR = {m: [] for m in METHODS[1:]}

for pid in val_ids:
    imgs, masks = load_volume(pid)
    spacing = voxel_spacing(pid)
    g = torch.Generator().manual_seed(pid)
    print(f"patient {pid} : {len(imgs)} coupes, espacement (dz, dy, dx) = "
          f"({spacing[0]:.2f}, {spacing[1]:.3f}, {spacing[2]:.3f}) mm")

    preds = {"baseline": predict_baseline(model, imgs, device=device)}
    samples = {
        "TTD": predict_ttd(model, imgs, N, device=device),
        "TTA": predict_tta(model, imgs, N, g, device=device),
        "TTA+TTD": predict_tta(model, imgs, N, g, ttd=True, device=device),
    }
    for name, s in samples.items():
        freq = label_frequencies(s)
        preds[name] = majority_vote(freq)
        ent = entropy_map(freq)
        roi = roi_mask(preds[name], masks)
        H[name].append(ent[roi])
        ERR[name].append((preds[name] != masks)[roi])
        dvn[name].append(dice_vs_n(s, masks, NS))
        vv[name].append(torch.tensor([vvc(s, c) for c in range(1, 5)]))
    for name, pred in preds.items():
        d, a = evaluate_volume(pred, masks, spacing)
        dice[name].append(d)
        assd[name].append(a)

print(f"\n{'':10}" + "".join(f"{o:>16}" for o in ORGANS))
for title, table, scale in [("Dice (%)", dice, 100), ("ASSD (mm)", assd, 1)]:
    print(title)
    for m in METHODS:
        t = torch.stack(table[m]) * scale
        mu, sd = dice_mean_std(t)
        print(f"{m:10}" + "".join(f"{a:9.2f} ± {b:4.2f}" for a, b in zip(mu.tolist(), sd.tolist())))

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
fig4.savefig(RUN / "fig4_uncertainty_vs_error.png", dpi=110, bbox_inches="tight")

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
fig2.savefig(RUN / "fig2_dice_vs_n.png", dpi=110, bbox_inches="tight")
print("\nDice moyen (4 organes, 3 patients) en fonction de N :")
print(f"{'N':10}" + "".join(f"{n:>7}" for n in NS))
for m in METHODS[1:]:
    print(f"{m:10}" + "".join(f"{x:7.3f}" for x in torch.stack(dvn[m]).mean(dim=(0, 2)).tolist()))

print("\ncorrélation de Pearson entre VVC et 1 - Dice (12 points = 3 patients × 4 organes) :")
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
fig5.savefig(RUN / "fig5_vvc_vs_dice.png", dpi=110, bbox_inches="tight")
print(f"\nfigures enregistrées dans {RUN}/")
