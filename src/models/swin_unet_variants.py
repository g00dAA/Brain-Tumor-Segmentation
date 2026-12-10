"""Ablation variants of the original Swin-Unet, built on top of the unchanged `swin_unet.py`.

- standard_mlp: Linear -> GELU -> Linear (drops the non-standard LayerNorm inside the original MLP);
- drop_path: stochastic depth on both residual branches of every Swin block, rate rising linearly
  from 0 to `drop_path` over the blocks (as in the Swin Transformer).
"""
import torch
import torch.nn as nn

from src.models import swin_unet as base


class DropPath(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class SwinTransformerBlockDP(base.SwinTransformerBlock):
    """Same block, with drop-path on the attention and MLP residual branches."""

    def forward(self, x):
        B, H, W, C = x.shape
        x = x + self.drop_path(self._attn(self.norm1(x)))
        x = x.reshape(B, -1, C)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x.reshape(B, H, W, C)


def build_swin_variant(C: int = 32, standard_mlp: bool = False, drop_path: float = 0.0) -> nn.Module:
    model = base.SwinUNet(224, 224, 3, C, 1, 3, 4)
    blocks = [m for m in model.modules() if isinstance(m, base.SwinTransformerBlock)]
    for i, blk in enumerate(blocks):
        if standard_mlp:
            lin1, act, _, lin2 = blk.mlp
            blk.mlp = nn.Sequential(lin1, act, lin2)
        if drop_path > 0:
            blk.drop_path = DropPath(drop_path * i / (len(blocks) - 1))
            blk.__class__ = SwinTransformerBlockDP
    return model
