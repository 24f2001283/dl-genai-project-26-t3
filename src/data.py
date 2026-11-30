"""Annotations, the stratified holdout split and the PyTorch Dataset."""
import random

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from config import CLASSES, DATA, SEED, VAL_FRACTION
from rle import rle_decode


def load_rle_table(csv_path=DATA / "train.csv") -> pd.DataFrame:
    """One row per image, one column per class, '' where the class is absent."""
    ann = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    ann["mask_rle"] = ann["mask_rle"].str.strip()
    return ann.pivot(index="image_id", columns="defect_type", values="mask_rle").reindex(columns=CLASSES).sort_index()


def combination_strings(rle_table: pd.DataFrame) -> pd.Series:
    """e.g. 'clean', 'defect_c', 'defect_a+defect_c' for every image."""
    presence = rle_table.ne("")
    return presence.apply(lambda r: "+".join(c for c in CLASSES if r[c]) or "clean", axis=1)


def holdout_split(rle_table: pd.DataFrame):
    """80/20 split by image, stratified on the defect combination (keeps rare defect_b in both parts)."""
    combo = combination_strings(rle_table)
    train_ids, val_ids = train_test_split(combo.index.to_numpy(), test_size=VAL_FRACTION,
                                          random_state=SEED, stratify=combo.to_numpy())
    return train_ids, val_ids


def sqrt_sampler_weights(image_ids, rle_table: pd.DataFrame, cap: float = 5.0) -> np.ndarray:
    """Per-image sampling weight min(sqrt(n_clean / n_group), cap), group = defect combination (as in EXP-012).

    Rare combinations (e.g. images with defect_b) are drawn more often, clean images less often.
    """
    combo = combination_strings(rle_table).loc[list(image_ids)]
    groups = combo.value_counts()
    weight = np.minimum(np.sqrt(groups["clean"] / groups), cap)
    return combo.map(weight).to_numpy(dtype=np.float64)


def normalise(x: np.ndarray) -> np.ndarray:
    """Per-image z-score; the std floor stops near-blank strips from being blown up."""
    return (x - x.mean()) / max(float(x.std()), 0.05)


class SurfaceDataset(Dataset):
    """Returns image [1, H, W], masks [4, H, W] and image-level presence labels [4]."""

    def __init__(self, image_ids, rle_table, image_dir=DATA / "train", augment=False):
        self.image_ids, self.rle_table, self.image_dir, self.augment = list(image_ids), rle_table, image_dir, augment

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, i):
        image_id = self.image_ids[i]
        image = cv2.imread(str(self.image_dir / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        masks = np.stack([rle_decode(self.rle_table.loc[image_id, c]) for c in CLASSES]).astype(np.float32)
        if self.augment:
            if random.random() < 0.5:                             # horizontal flip
                image, masks = image[:, ::-1], masks[:, :, ::-1]
            if random.random() < 0.5:                             # vertical flip
                image, masks = image[::-1, :], masks[:, ::-1, :]
            if random.random() < 0.5:                             # brightness / contrast jitter
                image = image * random.uniform(0.85, 1.15) + random.uniform(-0.05, 0.05)
        image = normalise(image)
        labels = masks.reshape(len(CLASSES), -1).max(1)
        return (torch.from_numpy(image[None].copy()), torch.from_numpy(masks.copy()), torch.from_numpy(labels.copy()))


class TestDataset(Dataset):
    """Test images only: returns image [1, H, W] and its index."""

    def __init__(self, image_ids, image_dir=DATA / "test"):
        self.image_ids, self.image_dir = list(image_ids), image_dir

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, i):
        x = cv2.imread(str(self.image_dir / f"{self.image_ids[i]}.jpg"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        return torch.from_numpy(normalise(x)[None].copy()), i
