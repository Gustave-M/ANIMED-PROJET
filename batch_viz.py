import matplotlib.pyplot as plt
from animed.data import make_loaders, split_by_patient, TRAIN_IDS

train_ids, val_ids = split_by_patient(TRAIN_IDS, n_val=2)
train_dl, _ = make_loaders(train_ids, val_ids)
imgs, masks = next(iter(train_dl))

fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, im, m in zip(axes, imgs, masks):
    ax.imshow(im[0], cmap="gray")
    ax.imshow(m, alpha=0.3, cmap="jet", vmin=0, vmax=4)
    ax.axis('off')

plt.show()

