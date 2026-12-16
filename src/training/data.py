"""Load the preprocessed leaf images into tensors, and augment them during training.

Everything here is written by hand with plain tensors (no torch DataLoader or
torchvision transforms), so each step of the input pipeline can be explained:

1. `load_images`: read dataset/processed/<variant>_128/<image_id>.png for the given
   split rows -> uint8 tensor (N, C, 128, 128) and integer labels (N,).
   The dataset is small (352 images, 17 MB as uint8), so it is kept in memory.
2. `Normaliser`: per-channel mean and std, fitted on the TRAINING images only, then
   applied to every split. Fitting on validation or test images would leak their
   statistics into training.
3. `augment`: random changes that do not change the shape class, applied to each
   training batch (never to validation or test):
   - one of the 8 symmetries of the square (4 rotations by 90 degrees, each optionally
     mirrored). Leaves lie in every orientation in the photos, and an ovate leaf
     stays ovate when rotated or mirrored. 90-degree steps need no interpolation and
     leave no empty corners, so they add no artificial cue.
   - brightness and contrast jitter (colour and gray only): species were photographed
     in different sessions with different lighting; jitter discourages the network
     from using overall brightness as a cue.
4. `batches`: shuffled mini-batch indices from a seeded generator.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.splits import CLASSES, FOLDS_CSV

PROCESSED = Path("dataset/processed")
VARIANTS = {"color": 3, "gray": 1, "silhouette": 1}  # variant -> channels


def load_rows(folds_csv: Path = FOLDS_CSV) -> list[dict]:
    with Path(folds_csv).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def label_of(row: dict) -> int:
    return CLASSES.index(row["final_shape"])


def load_images(rows: list[dict], variant: str = "color", size: int = 128,
                root: Path = PROCESSED) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (uint8 images (N, C, size, size), int64 labels (N,)) in the order of `rows`."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {list(VARIANTS)}")
    folder = Path(root) / f"{variant}_{size}"
    mode = "RGB" if VARIANTS[variant] == 3 else "L"
    images = []
    for r in rows:
        a = np.asarray(Image.open(folder / f"{r['image_id']}.png").convert(mode))
        images.append(a.reshape(size, size, -1).transpose(2, 0, 1))  # (H, W, C) -> (C, H, W)
    x = torch.from_numpy(np.stack(images))
    y = torch.tensor([label_of(r) for r in rows], dtype=torch.int64)
    return x, y


class Normaliser:
    """x -> (x / 255 - mean_c) / std_c, with mean and std per channel from the training set."""

    def __init__(self, x_train_uint8: torch.Tensor):
        x = x_train_uint8.float() / 255.0
        self.mean = x.mean(dim=(0, 2, 3), keepdim=True)[0]           # (C, 1, 1)
        self.std = x.std(dim=(0, 2, 3), keepdim=True)[0].clamp_min(1e-6)

    def __call__(self, x01: torch.Tensor) -> torch.Tensor:
        """x01: float images already scaled to [0, 1]."""
        return (x01 - self.mean) / self.std

    def state(self) -> dict:
        return {"mean": self.mean.flatten().tolist(), "std": self.std.flatten().tolist()}


def dihedral(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    """Rotate a (C, H, W) image by k * 90 degrees, then mirror left-right if `flip`."""
    x = torch.rot90(x, k, dims=(1, 2))
    return torch.flip(x, dims=(2,)) if flip else x


def augment(x01: torch.Tensor, gen: torch.Generator, jitter: bool = True,
            brightness: float = 0.2, contrast: float = 0.2) -> torch.Tensor:
    """Augment a batch of [0, 1] images (N, C, H, W); each image gets its own random draw."""
    out = torch.empty_like(x01)
    for i in range(len(x01)):
        k = int(torch.randint(0, 4, (1,), generator=gen))
        flip = bool(torch.randint(0, 2, (1,), generator=gen))
        img = dihedral(x01[i], k, flip)
        if jitter:
            b = 1 + (torch.rand(1, generator=gen).item() * 2 - 1) * brightness   # 0.8 .. 1.2
            c = 1 + (torch.rand(1, generator=gen).item() * 2 - 1) * contrast
            m = img.mean()
            img = ((img - m) * c + m) * b          # contrast around the image mean, then brightness
            img = img.clamp(0.0, 1.0)
        out[i] = img
    return out


def batches(n: int, batch_size: int, shuffle: bool, gen: torch.Generator | None = None):
    """Yield index tensors covering 0..n-1 exactly once, in mini-batches."""
    order = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]
