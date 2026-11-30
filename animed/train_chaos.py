import json
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from augment import RandomAcquisition
from data import TRAIN_IDS, ChaosSlices, make_loaders, split_by_patient
from train import fit
from unet import UNet

torch.manual_seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"

train_ids, val_ids = split_by_patient(TRAIN_IDS, n_val=3)
train_dl, _ = make_loaders(train_ids, val_ids, train_transform=RandomAcquisition(seed=0))
val_dls = {pid: DataLoader(ChaosSlices([pid]), batch_size=5) for pid in val_ids}

out = Path("models") / f"unet_{datetime.now():%Y%m%d_%H%M%S}"
out.mkdir(parents=True)

hist = fit(UNet(), train_dl, val_dls, n_epochs=100, ckpt_path=out / "best.pt", device=device)

hist["val_ids"] = val_ids
(out / "history.json").write_text(json.dumps(hist))
print("dossier :", out)
