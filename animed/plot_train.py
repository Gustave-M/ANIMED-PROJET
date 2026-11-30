"""Courbes d'entraînement : uv run python plot_train.py models/<dossier>/history.json"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from train import dice_mean_std

ORGANS = ["foie", "rein droit", "rein gauche", "rate"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

if len(sys.argv) > 1:
    path = Path(sys.argv[1])
else:
    path = sorted((Path(__file__).parent / "models").glob("unet_*/history.json"))[-1]
print("historique :", path)

hist = json.load(open(path))
if "val_iter" in hist:
    sys.exit("Ancien format (par itération) : relance un entraînement avec le nouveau fit.")
epochs = hist["epoch"]
dice = torch.tensor(hist["val_dice"])
n_patients = dice.shape[1]

means = torch.stack([dice_mean_std(d)[0] for d in dice])
stds = torch.stack([dice_mean_std(d)[1] for d in dice])

scores = dice[:, :, 1:].mean(dim=(1, 2))
best_epoch = epochs[scores.argmax().item()]

fig, axes = plt.subplot_mosaic(
    [["loss", ORGANS[0], ORGANS[1]],
     ["loss", ORGANS[2], ORGANS[3]]],
    figsize=(16, 7), sharex=True,
)

ax = axes["loss"]
ax.plot(epochs, hist["train_loss"], color="#2a78d6", linewidth=2)
ax.set_title("Loss d'entraînement\ncross-entropy + soft Dice (classes 1 à 4)\nmoyenne des batches de chaque époque",
             fontsize=10)
ax.set_xlabel("époque")
ax.set_ylabel("loss")

for c, (name, color) in enumerate(zip(ORGANS, COLORS), start=1):
    ax = axes[name]
    m, s = means[:, c], stds[:, c]
    ax.fill_between(epochs, m - s, m + s, color=color, alpha=0.2, linewidth=0, label="± 1 std")
    ax.plot(epochs, m, color=color, linewidth=2, label="moyenne")
    ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label=f"best.pt (époque {best_epoch})")
    m_best, s_best = means[best_epoch - 1, c].item(), stds[best_epoch - 1, c].item()
    ax.set_title(f"{name} — {m_best:.3f} ± {s_best:.3f} à l'époque {best_epoch}", fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Dice")
    ax.legend(loc="lower right", fontsize=8)
for name in ORGANS[2:]:
    axes[name].set_xlabel("époque")

fig.suptitle(f"Dice de validation 2TP / (2TP + FP + FN), un Dice par volume — "
             f"moyenne ± std sur {n_patients} patients {hist.get('val_ids', '')}", fontsize=11)

for ax in axes.values():
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig(path.with_name("curves.png"), dpi=120)
plt.show()
