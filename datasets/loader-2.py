
import nibabel

import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize # from scipy.misc import imresize
import torch
from torch.utils.data import Dataset

import os
import time

# Use MONAI
from monai.transforms import (LoadImage, Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped,
                              Resized, ScaleIntensityRangePercentilesd, ConcatItemsd, DeleteItemsd,
                              RandFlipd, RandRotate90d, Orientationd, Spacingd)
from monai.data import CacheDataset, DataLoader
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
print("MONAI ready")

DATASET_PATH = "datasets/inamed"

# Only for INAMED dataset
INAMED_TRAIN_PATNO = [1, 2, 3, 5, 8, 10, 13, 19]
INAMED_TEST_PATNO = [21, 22, 32, 39]

INAMED_TRAIN_PATHS = [('%s/%02d-T2SPIR-src.nii.gz'%(DATASET_PATH, p), '%s/%02d-T2SPIR-mask.nii.gz'%(DATASET_PATH, p)) for p in INAMED_TRAIN_PATNO]
INAMED_TEST_PATHS = []

KEYS = ["image", "label"]

# 1 : load the 3D image + cach
# 2 : extract a slice
# 3 : random augmentation for each __getitem__()

# For each epoch: the model see each slice of the 3D volume, , each one with a random augmentation

def volume_transforms(pixdim) -> Compose: ## ???
    t = [
        LoadImaged(keys=KEYS, reader="NibabelReader", image_only=True), # cool, load with nibabel!
        EnsureChannelFirstd(keys=KEYS),
        Orientationd(keys=KEYS, axcodes="RAS") # ??
    ]
    if pixdim is not None:  # ex. (1.5, 1.5, -1) : -1 garde l'espacement d'origine
        t.append(Spacingd(keys=KEYS, pixdim=pixdim, mode=("bilinear", "nearest"))) # ??

    t += [
        ScaleIntensityRangePercentilesd(
            keys="image", lower=0.5, upper=0.99, b_min=0.0, b_max=1.0, clip=True # ??
        ),
        EnsureTyped(keys=KEYS, dtype=torch.float32)
    ]
    return Compose(t)



class SliceDataset(Dataset):
    def __init__(self, volumes):
        self.volumes = volumes
        self.t = None # augmentations/transformation
        self.axis = 2 + 1 # slicing axis + 1 due to nb of channels? idk

        self.num_classes = 5 # background, two kidneys, ...
        # shuffle mode?


        self.index = []
        # print("len(volumes):",len(volumes))
        # print("lab0.shape:", volumes[0]["label"].shape)
        for v in range(len(volumes)):
            lab = volumes[v]["label"]
            for s in range(lab.shape[self.axis]): # ??
                self.index.append((v, s)) # keep the empty mask

    def __len__(self):
        return len(self.index)

    def __getitem__(slef, i):
        v, s = self.index[i]
        vol = self.volumes[v]

        d = {} # TODO

        img = torch.as_tensor(d["image"]).float()
        label = torch.as_tensor(d["label"]).round().long() # why not jsut .float()?
        d = {k: torch.as_tensor(vol[k].select(self.dim, s)).clone() for k in KEYS} # copy the volume
        if self.t is not None:
            d = self.t(d)

        # TODO augmentation

        # return {"image": img, "label":label, "volume_idx":v, "slice_idx":s}
        return {"image":img, "label":label}

# Rôle du dataset: appliquer les augmentations
# Rôle du dataloader: choisir l'ordre d'apparitions


def build_inamed_dataloader() -> DataLoader:
    files = []
    for (src, mask) in INAMED_TRAIN_PATHS:
        files.append({"image":src, "label":mask})
    print(files)

    volumes = CacheDataset(
        files, # list of (str, str)
        transform=volume_transforms(pixdim=None), # load and check few things
        cache_rate=1.0,
        num_workers=1,
    ) # TODO, clean this stuff

    slice_t = Compose([]) # augmentation

    ds = SliceDataset(volumes)

    return DataLoader(
        ds,
        batch_size=4,
        shuffle=False,
        num_workers=1,
        # pin_memory = torch.cuda.is_available(),
    )


dataloader = build_inamed_dataloader()
print("ok1")
batch = next(iter(dataloader))
img, lab = batch["image"], batch["label"]
print("image :", img.shape, img.dtype, img.min().item(), img.max().item())
print("label :", lab.shape, lab.dtype, lab.unique().tolist())
print("origine :", batch["filename"][0], "coupe", batch["slice_idx"][0].item())

# fig, ax = plt.subplots(1, 2)
# ax[0].imshow(img[0, 0], cmap="gray")
# ax[1].imshow(lab[0].argmax(0) if lab.shape[1] > 1 else lab[0, 0], vmin=0, vmax=4)
# plt.show()


