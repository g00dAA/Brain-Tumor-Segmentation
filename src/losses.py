"""Losses for binary segmentation with heavy class imbalance (~1% tumor pixels)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """1 - soft Dice, pooled over the whole batch ("batch Dice"), so tumor-free slices do not
    each contribute an unstable 0/0 term."""
    p = torch.sigmoid(logits.float()).flatten()
    t = target.float().flatten()
    inter = (p * t).sum()
    return 1 - (2 * inter + smooth) / (p.sum() + t.sum() + smooth)


def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0, alpha: float = 0.25) -> torch.Tensor:
    logits, target = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * target + (1 - p) * (1 - target)
    alpha_t = alpha * target + (1 - alpha) * (1 - target)
    return (alpha_t * (1 - p_t) ** gamma * bce).mean()


class SegLoss(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        if name not in ("bce", "bce_dice", "focal_dice"):
            raise ValueError(name)
        self.name = name

    def forward(self, logits, target):
        if self.name == "bce":
            return F.binary_cross_entropy_with_logits(logits.float(), target.float())
        if self.name == "bce_dice":
            return F.binary_cross_entropy_with_logits(logits.float(), target.float()) + soft_dice_loss(logits, target)
        return focal_loss(logits, target) + soft_dice_loss(logits, target)
