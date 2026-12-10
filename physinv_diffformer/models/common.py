"""Shared tensor utilities, lightweight convolution blocks, and paired stochastic depth."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

STAGE_DIMS: Tuple[int, int, int, int] = (64, 128, 320, 512)


def resize_bilinear(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """Bilinear interpolation performed in float32 for numerical stability under BF16."""
    return F.interpolate(x.float(), size=size, mode="bilinear", align_corners=False)


def conv_gn_gelu(
    in_ch: int,
    out_ch: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: Optional[int] = None,
) -> nn.Sequential:
    """Conv2d + GroupNorm + GELU block."""
    if padding is None:
        padding = kernel_size // 2
    num_groups = 8 if out_ch % 8 == 0 else (4 if out_ch % 4 == 0 else 1)
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
        nn.GroupNorm(num_groups, out_ch),
        nn.GELU(),
    )


def proj_gn_gelu(in_ch: int, out_ch: int) -> nn.Sequential:
    """1x1 channel projection + GroupNorm + GELU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
        nn.GroupNorm(8, out_ch),
        nn.GELU(),
    )


def local_3x3_patches(x: torch.Tensor, dilation: int = 1) -> torch.Tensor:
    """Unfold [B, C, H, W] into 3x3 local neighborhood patches [B, C, 9, H, W]."""
    b, c, h, w = x.shape
    patches = F.unfold(x, kernel_size=3, padding=dilation, dilation=dilation)
    return patches.view(b, c, 9, h, w)


def local_3x3_valid(x: torch.Tensor, dilation: int = 1) -> torch.Tensor:
    """Return [B, 9, H, W] boolean mask indicating in-bounds 3x3 neighbors."""
    return local_3x3_patches(torch.ones_like(x[:, :1]), dilation)[:, 0] > 0.5


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)
        self.scale_by_keep = bool(scale_by_keep)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and self.scale_by_keep:
            mask.div_(keep_prob)
        return x * mask


class PairedDropPath(nn.Module):
    """Stochastic depth sharing identical drop masks across co-located Siamese pairs (2i, 2i+1)."""

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)
        self.scale_by_keep = bool(scale_by_keep)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        if len(x) % 2 != 0:
            shape = (len(x),) + (1,) * (x.ndim - 1)
            mask = x.new_empty(shape).bernoulli_(keep_prob)
            if keep_prob > 0.0 and self.scale_by_keep:
                mask.div_(keep_prob)
            return x * mask
        shape = (len(x) // 2,) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and self.scale_by_keep:
            mask.div_(keep_prob)
        return x * mask.repeat_interleave(2, dim=0)


def install_paired_drop_path(module: nn.Module) -> int:
    """Replace all DropPath modules in-place with PairedDropPath for Siamese training."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, DropPath):
            setattr(module, name, PairedDropPath(child.drop_prob, child.scale_by_keep))
            count += 1
        else:
            count += install_paired_drop_path(child)
    return count
