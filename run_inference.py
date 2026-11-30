import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.colors import ListedColormap

from animed.data import TRAIN_IDS, split_by_patient
from animed.infer import (
    entropy_map, label_frequencies, load_model, load_volume, majority_vote,
    predict_baseline, predict_tta, predict_ttd, vvc,
)
from animed.train import confusion_counts, dice_from_counts

RUN = Path("animed/models/unet_20261118_175942")
N = 20
ORGANS = ["foie", "rein D", "rein G", "rate"]
LABEL_CMAP = ListedColormap(["black", "#2a78d6", "#eb6834", "#1baf7a", "#eda100"])

torch.manual_seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = load_model(RUN / "best.pt", device)
_, val_ids = split_by_patient(TRAIN_IDS, n_val=3)

results = {}
for pid in val_ids:
    imgs, masks = load_volume(pid)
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

    print(f"\npatient {pid}  ({len(imgs)} coupes)")
    print(f"{'':10}" + "".join(f"{o:>9}" for o in ORGANS) + "   | VVC " + " ".join(f"{o:>7}" for o in ORGANS))
    results[pid] = {}
    for name, pred in preds.items():
        dice = dice_from_counts(*confusion_counts(pred, masks))[1:]
        line = f"{name:10}" + "".join(f"{d:9.3f}" for d in dice.tolist())
        if name in samples:
            vv = [vvc(samples[name], c) for c in range(1, 5)]
            line += "   |     " + " ".join(f"{v:7.3f}" for v in vv)
        print(line)
        results[pid][name] = dice.tolist()

    n_cls = torch.stack([(masks == c).flatten(1).any(dim=1) for c in range(1, 5)]).sum(dim=0)
    area = (masks > 0).flatten(1).sum(dim=1)
    z = (n_cls * 1_000_000 + area).argmax().item()
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes[0, 0].imshow(imgs[z, 0], cmap="gray")
    axes[0, 0].set_title(f"patient {pid}, coupe {z}")
    axes[1, 0].imshow(masks[z], cmap=LABEL_CMAP, vmin=0, vmax=4, interpolation="nearest")
    axes[1, 0].set_title("vérité terrain")
    for j, name in enumerate(samples, start=1):
        axes[0, j].imshow(preds[name][z], cmap=LABEL_CMAP, vmin=0, vmax=4, interpolation="nearest")
        axes[0, j].set_title(f"{name} : vote majoritaire (N={N})")
        im = axes[1, j].imshow(entropies[name][z], cmap="magma", vmin=0, vmax=1.0)
        axes[1, j].set_title(f"{name} : entropie (éq. 12)")
    fig.colorbar(im, ax=axes[1, 1:].tolist(), shrink=0.8, label="entropie (nats)")
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(RUN / f"uncertainty_patient{pid}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

(RUN / "inference_dice.json").write_text(json.dumps(results, indent=1))
print(f"\nfigures et Dice enregistrés dans {RUN}/")
