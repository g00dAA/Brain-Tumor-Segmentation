"""Fixed data pipeline: joint image + mask augmentation, applied on the fly every epoch.

Geometry (flip, small rotation, scale, shift) is applied to the image and the mask with the same
random parameters; the mask uses nearest interpolation so it stays binary. Intensity changes
(brightness, contrast, gamma) are applied to the image only. Images are then normalized with
per-channel mean/std computed on the train split.
"""
from __future__ import annotations

import random

import numpy as np
import torch
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode, v2
from torchvision.transforms.v2 import functional as TF


def channel_stats(images_u8: np.ndarray) -> dict:
    """Per-channel mean/std of (N,H,W,3) uint8 images, on the [0,1] scale."""
    s = np.zeros(3)
    s2 = np.zeros(3)
    n = 0
    for i in range(0, len(images_u8), 256):  # chunked: the full float array would not fit in RAM
        x = images_u8[i:i + 256].reshape(-1, 3).astype(np.float64) / 255
        s += x.sum(0)
        s2 += (x * x).sum(0)
        n += len(x)
    mean = s / n
    std = np.sqrt(s2 / n - mean ** 2)
    return {"mean": mean.tolist(), "std": std.tolist()}


class TrainTransform:
    def __init__(self, norm: dict, rotation=15.0, translate=0.05, scale=(0.9, 1.1), brightness=0.2,
                 contrast=0.2, gamma=(0.8, 1.25), p_gamma=0.5):
        self.geometry = v2.Compose([
            v2.RandomHorizontalFlip(),
            v2.RandomAffine(degrees=rotation, translate=(translate, translate), scale=scale,
                            interpolation=InterpolationMode.BILINEAR, fill=0),
        ])
        self.color = v2.ColorJitter(brightness=brightness, contrast=contrast)
        self.gamma, self.p_gamma = gamma, p_gamma
        self.normalize = v2.Normalize(norm["mean"], norm["std"])

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        # img: (3,H,W) float in [0,1]; mask: (1,H,W) float in {0,1}
        img, mask = self.geometry(tv_tensors.Image(img), tv_tensors.Mask(mask))  # same params; mask -> nearest
        img = self.color(img)
        if random.random() < self.p_gamma:
            img = TF.adjust_gamma(img, random.uniform(*self.gamma))
        img = self.normalize(img.clamp(0, 1))
        return img.as_subclass(torch.Tensor), mask.as_subclass(torch.Tensor)
