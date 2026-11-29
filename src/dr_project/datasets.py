"""Eye-level dataset over the course npz files (images preloaded into RAM; ~120 KB each)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from .utils import IMAGE_KEY, load_npz

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(cfg: dict, train: bool):
    size = cfg.get("img_size", 224)
    ops = [T.ToImage(), T.Resize((size, size), antialias=True)]
    if train:
        aug = cfg.get("augment", {})
        # Horizontal flip turns a left eye into a right-eye-like image; acceptable for DR lesions.
        ops += [T.RandomHorizontalFlip(aug.get("hflip", 0.5)),
                T.RandomRotation(aug.get("rotation_deg", 15)),
                T.ColorJitter(brightness=aug.get("brightness", 0.1), contrast=aug.get("contrast", 0.1))]
    ops += [T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


class FundusDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_root, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        root = Path(data_root)
        imgs = []
        for rel in self.df.relpath:
            img = load_npz(root / rel)[IMAGE_KEY]
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, axis=2)
            imgs.append(img[..., :3].astype(np.uint8))
        self.images = np.stack(imgs)  # N,H,W,3 uint8 RGB
        self.labels = self.df.dr_class.to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        x = self.transform(self.images[i])  # ToImage handles HWC uint8 numpy
        return x, torch.tensor(self.labels[i]), i
