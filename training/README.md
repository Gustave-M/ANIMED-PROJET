# Training

| File | Role |
|---|---|
| `train.py` | Script: trains `MiniUNet2D` on INAMED and saves a checkpoint at each epoch |
| `train_example.ipynb` | Notebook version of `train.py`, split into commented steps |

## Quick start

From the project root:

```bash
python training/train.py
```

Hyperparameters (`lr`, `epochs`) are hardcoded at the top of the `__main__` block for now (a config file is a TODO).

## Pipeline

1. `build_dataloader("INAMED", split="train")` (see [datasets/README.md](../datasets/README.md))
2. The model is sized from the loader:
   - `in_channels = len(loader.get_modalities())`
   - `out_channels = loader.get_out_channels()` (number of classes, **background included**: 5 for INAMED)
3. Loss: `DiceCELoss(softmax=True, to_onehot_y=True)`: softmax over the `out_channels` predictions, and the 1-channel mask (class indices) is converted to one-hot to match them.
4. Optimizer: Adam.
5. At the end, the train loss curve is plotted.

## Checkpoints

Each epoch is saved in `models/<Architecture>_<YYYYmmdd_HHMMSS>/epoch_XXX.pt` (`models/` is gitignored).

| Key | Content |
|---|---|
| `architecture` | Class name, e.g. `"MiniUNet2D"` |
| `arch_kwargs` | Constructor arguments, e.g. `{"in_channels": 1, "out_channels": 5}` |
| `dataset` | Dataset name |
| `modalities` | Input channel names |
| `epoch` | Epoch number (from 1) |
| `loss` | Loss of the last batch of the epoch |
| `state_dict` | Model weights |

To reload one:

```python
import torch
from architectures.miniUNet.miniUNet import MiniUNet2D

ckpt = torch.load("models/<run_name>/epoch_006.pt", map_location="cpu")
model = MiniUNet2D(**ckpt["arch_kwargs"])
model.load_state_dict(ckpt["state_dict"])
model.eval()
```

## Notes

- **The notebook runs from `training/`:** it adds `..` to `sys.path`, while `train.py` adds the project root itself, so both can be launched from anywhere.
- **No validation yet:** INAMED test volumes have no masks, so a validation split must be carved out of the train volumes first (the evaluation loop is commented out in `train.py`).
- **The notebook's inference section is commented out:** it relies on `metrics/model_repport.py`, not committed yet.
