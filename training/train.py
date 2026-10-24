import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

from datasets.loaders import build_dataloader
from architectures.miniUNet.miniUNet import MiniUNet2D

import torch
import matplotlib.pyplot as plt
from datetime import datetime

from monai.losses import DiceCELoss

from tqdm import tqdm





if __name__ == "__main__":

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    lr = 1e-3
    epochs = 12

    modalities = ["T2SPIR"] # TODO loader.get_modalities(), here its hardcoded for INAMED
    out_channels = 5 # TODO, loader.get_outchannels(), here its hardcoded for INAMED
    # NOTE: 5 channel, the background count as a channel as well!
    
    train_loader = build_dataloader("INAMED", split="train", shuffle=False)
    print("- Loader ok")
    
    arch_kwargs = {"in_channels": len(modalities), "out_channels": out_channels}  # <-- in_channels follows the modalities
    model = MiniUNet2D(**arch_kwargs).to(DEVICE)
    loss_fn = DiceCELoss(softmax=True, to_onehot_y=True) # to_onehot_y do the conversion between a 5 channels output and the 1 channel mask
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print("- Model, Loss, Optimizer ok")

    # models/<run_name>/epoch_XX.pt : trained weights + what is needed to rebuild the architecture
    run_name = f"{model.__class__.__name__}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"- Checkpoints in {run_dir}")

    train_history = []
    for epoch in tqdm(range(epochs)):
            model.train()
            for batch in train_loader:
                x, y = batch["image"].to(DEVICE), batch["label"].to(DEVICE)
                optimizer.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                optimizer.step()
            print(loss.item())
            train_history.append(loss.item())
            torch.save({
                "architecture": model.__class__.__name__,
                "arch_kwargs": arch_kwargs,
                "dataset": "INAMED",
                "modalities": modalities,
                "epoch": epoch + 1,
                "loss": loss.item(),
                "state_dict": model.state_dict(),
            }, os.path.join(run_dir, f"epoch_{epoch + 1:02d}.pt"))
            model.eval(); score = 0.0
            # with torch.no_grad():
            #     for batch in val_loader:
            #         pred = (torch.sigmoid(model(batch["image"].to(DEVICE))) > 0.5).float()
            #         score += dice(pred, batch["label"].to(DEVICE))
            # history.append(score / len(val_loader))
            # print(f"[seg {'+'.join(modalities)}] epoch {epoch + 1:02d}/{epochs} | val Dice {history[-1]:.3f}")
    
    # TODO add config (yaml?) instead of hardcoded hyperparameters

    print(train_history)
    plt.plot(train_history)
    plt.show()






