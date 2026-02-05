# utils.py

import os
from pathlib import Path
from typing import Union, Sequence

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from torchvision import datasets, transforms

# -----------------------------
# Normalization constants
# -----------------------------

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# -----------------------------
# Datasets
# -----------------------------

class PlainImageDir(Dataset):
    """
    Dataset for a single directory containing only images (no class subfolders).

    Returns:
        img:   normalized tensor
        label: env_label (int) identifying which MVTec class / environment this belongs to.
    """
    def __init__(self, root, transform=None, env_label: int = 0):
        self.root = Path(root)
        self.transform = transform
        self.env_label = env_label

        exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
        paths = []
        for ext in exts:
            paths.extend(self.root.glob(ext))
        self.paths = sorted(paths)

        if not self.paths:
            raise FileNotFoundError(f"No images found in {self.root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = self.env_label
        return img, label


def build_loaders(
    mvtec_class_root: Union[str, Path, Sequence[Union[str, Path]]],
    batch_train: int = 16,
    batch_stats: int = 16,
    batch_test: int = 1,
    img_size: int = 256,
    num_workers: int = 4,
):
    """
    Build DataLoaders for one or multiple MVTec AD classes.

    mvtec_class_root:
        - single class: path to e.g. ".../mvtec/metal_nut"
        - multi-class: list/tuple of such paths, e.g.:
              [".../mvtec/metal_nut", ".../mvtec/bottle"]

    Returns:
        train_loader: images from train/good, env_label = 0..N-1
        stats_loader: same as train (for teacher stats), env_label = 0..N-1
        test_loader:  ImageFolder or ConcatDataset of ImageFolders
    """

    # Normalize to list of Path objects
    if isinstance(mvtec_class_root, (str, Path)):
        roots = [Path(mvtec_class_root)]
    else:
        roots = [Path(p) for p in mvtec_class_root]

    common_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_ds_list = []
    stats_ds_list = []
    test_ds_list  = []

    for env_id, cls_root in enumerate(roots):
        train_dir = cls_root / "train" / "good"   # normals only
        test_dir  = cls_root / "test"             # good + defects

        if not train_dir.is_dir():
            raise FileNotFoundError(f"train_dir not found: {train_dir}")
        if not test_dir.is_dir():
            raise FileNotFoundError(f"test_dir not found: {test_dir}")

        # Training set: normal images only, env_label = env_id
        train_ds = PlainImageDir(root=train_dir, transform=common_tf, env_label=env_id)
        train_ds_list.append(train_ds)

        # Stats set: same as train, usually
        stats_ds = PlainImageDir(root=train_dir, transform=common_tf, env_label=env_id)
        stats_ds_list.append(stats_ds)

        # Test set: good + all anomaly subtypes for this class
        # ImageFolder labels are defect-type labels; env is implicit in path.
        test_ds = datasets.ImageFolder(root=str(test_dir), transform=common_tf)
        test_ds_list.append(test_ds)

    # If only one class, keep simple datasets (no ConcatDataset)
    if len(train_ds_list) == 1:
        train_ds = train_ds_list[0]
        stats_ds = stats_ds_list[0]
        test_ds  = test_ds_list[0]
    else:
        train_ds = ConcatDataset(train_ds_list)
        stats_ds = ConcatDataset(stats_ds_list)
        test_ds  = ConcatDataset(test_ds_list)
        # NOTE: for multi-class test_ds, your existing mask code that assumes
        # ImageFolder with .samples will need to be adjusted.

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    stats_loader = DataLoader(
        stats_ds,
        batch_size=batch_stats,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_test,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, stats_loader, test_loader


"""
train_loader, stats_loader, test_loader = build_loaders(
    [
        "/home/data/mvtec/metal_nut",
        "/home/data/mvtec/bottle",
        "/home/data/mvtec/cable",
    ],
    batch_train=16,
    batch_stats=16,
    batch_test=1,
    img_size=256,
)
"""
