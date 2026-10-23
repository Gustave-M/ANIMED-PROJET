"""
MONAI Dataset for loading data
"""

### Inputs ###
# dataset name
# traint/val split (ratio)
# seed?
# expected size
# augmentation [] (list of augmentation) (valid augmentation: [] (empty for now))

### Outputs ###
# dataloaders (just train, train+val, train+val+test, ...) TODO defined well
# Print some details about the datasets, etc...

## MONAI VS torch.DataLoader, l'intérêt est minime, MONAI hérite de torch.DataLoader, mais avec des paramètres par défaults adaptés au médical

import nibabel

import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize # from scipy.misc import imresize

import os
import time

# Use MONAI
from monai.transforms import (LoadImage, Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped,
                              Resized, ScaleIntensityRangePercentilesd, ConcatItemsd, DeleteItemsd,
                              RandFlipd, RandRotate90d)
from monai.data import CacheDataset, DataLoader
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
print("MONAI ready")

# 1:
DATASET_PATH = "datasets/inamed"
# SPLI_TRAIN_VAL = 0.8
# SEED = 0

# Only for INAMED dataset
INAMED_TRAIN_PATNO = [1, 2, 3, 5, 8, 10, 13, 19]
INAMED_TEST_PATNO = [21, 22, 32, 39]

INAMED_TRAIN_PATHS = [('%s/%02d-T2SPIR-src.nii.gz'%(DATASET_PATH, p), '%s/%02d-T2SPIR-mask.nii.gz'%(DATASET_PATH, p)) for p in INAMED_TRAIN_PATNO]
INAMED_TEST_PATHS = []

def make_transforms(size=(128, 128)):
    keys = ["image", "label"]
    t = [
        EnsureChannelFirstd(keys=keys, channel_dim="no_channel"),  # (H,W) -> (1,H,W)
        Resized(keys="image", spatial_size=size, mode="bilinear"),
        Resized(keys="label", spatial_size=size, mode="nearest"),
        EnsureTyped(keys=keys),
    ]

    # Augmentations
    # t += [RandFlipd(keys=keys, prob=0.5, spatial_axis=1),] etc...

    t += [EnsureTyped(keys=keys)]
    
    return Compose(t)

samples = []
for (src_path, mask_path) in INAMED_TRAIN_PATHS:
    img = nibabel.load(src_path)
    # print(img.header, img.affine, img.dataobj, img.shape)
    mask = nibabel.load(mask_path)
    print(mask.header, mask.affine, mask.dataobj)


    # Pas fou, perte de nibabel...
    img_data  = img.get_fdata().astype(np.float32)
    mask_data = np.asarray(mask.dataobj).astype(np.int64)
    for z in range(img_data.shape[2]):
        
        # We can remove the sample witohut segmentations
        # if only_labeled and not msk[:, :, z].any(): continue
        sample = {"image": img_data[:, :, z],
                  "label": mask_data[:, :, z]} # TODO, "mask" or "labels" ?
        samples.append(sample)

from monai.data import Dataset, DataLoader
train_ds = Dataset(samples, transform=make_transforms())

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)



# En vrai, c'est quoi l'inté^ret d'utiliser MONAI?
# jsp... mon propre DataLoader ça marcherais aussi nan?
# Monai permet de tester en 3D, torch marche mieux pour le 2D...
# Data Transform exist!
# Pre-buikld models!!
# Loss function: already existing...



import matplotlib.pyplot as plt

batch = next(iter(train_loader))
imgs, lbls = batch["image"], batch["label"]
n = 4
fig, ax = plt.subplots(2, n, figsize=(3*n, 6))
for i in range(n):
    ax[0, i].imshow(imgs[i, 0], cmap="gray")
    ax[0, i].set_title(f"image {i}")
    ax[1, i].imshow(imgs[i, 0], cmap="gray")
    ax[1, i].imshow(lbls[i, 0], cmap="jet", alpha=0.4, vmin=0, vmax=4)  # masque superposé
    ax[1, i].set_title(f"masks {lbls[i].unique().tolist()}")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout()
plt.show()



if __name__ == "__main__":
    
    path = "datasets/inamed"
    train_ids = [1,2,3,5,8,10,13,19]
    test_ids = [21,22,32,39]

    def read_train_exam(exam_nb):
        image = nibabel.load('%s/%02d-T2SPIR-src.nii.gz'%(path, exam_nb))
        mask = nibabel.load('%s/%02d-T2SPIR-mask.nii.gz'%(path, exam_nb))
        return image, mask

    def read_test_exam(exam_nb):
        image = nibabel.load('%s/%02d-T2SPIR-src.nii.gz'%(path, exam_nb))
        return image

    img_slices, mask_slices = [], []
    for train_id in train_ids:
        image, mask = read_train_exam(train_id)
        a = np.unique(np.where(mask.get_fdata()>0.)[2])
        z = a[int(1*len(a)/2)]
        img_slices.append(resize(image.get_fdata()[:,:,z],(256,256),mode='reflect',anti_aliasing=True))
        mask_slices.append(resize(mask.get_fdata()[:,:,z],(256,256),mode='reflect',anti_aliasing=True))

    plt.figure(figsize=(20, 15))
    for i in range(len(train_ids)):
        plt.subplot(1, len(train_ids), i+1)
        plt.imshow(img_slices[i], cmap='gray', interpolation='nearest')
        plt.imshow(mask_slices[i], cmap='jet', alpha=0.3)
    plt.show()



