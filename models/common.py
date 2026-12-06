"""Shared tensor utilities, normalization blocks, and paired stochastic depth."""
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

STAGE_DIMS: Tuple[int, int, int, int] = (64, 128, 320, 512)


def _resize(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """统一双线性插值（始终在 float32 下进行，避免 BF16 下插值精度退化）。"""
    return F.interpolate(x.float(), size=size, mode="bilinear", align_corners=False)


def _conv_gn_gelu(
    in_ch: int,
    out_ch: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: Optional[int] = None,
) -> nn.Sequential:
    """标准 Conv2d + GroupNorm + GELU 轻量卷积单元（对小 batch 友好，避免 BN 统计漂移）。"""
    if padding is None:
        padding = kernel_size // 2
    num_groups = 8 if out_ch % 8 == 0 else (4 if out_ch % 4 == 0 else 1)
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
        nn.GroupNorm(num_groups, out_ch),
        nn.GELU(),
    )


def _proj_gn_gelu(in_ch: int, out_ch: int) -> nn.Sequential:
    """1x1 通道投影 + 8 组 GroupNorm + GELU（用于 FRM/FFM 紧凑特征映射）。"""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
        nn.GroupNorm(8, out_ch),
        nn.GELU(),
    )


def local_3x3_patches(x: torch.Tensor, dilation: int = 1) -> torch.Tensor:
    """将特征图 [B, C, H, W] 展开为每像素的 3x3 局部邻域 [B, C, 9, H, W]。

    说明: 9 个邻域按行优先排列，索引 4 为中心像素；越界位置由 unfold 补 0，
    后续配合 local_3x3_valid 将越界邻居屏蔽，避免边界伪影。
    """
    b, c, h, w = x.shape
    patches = F.unfold(x, kernel_size=3, padding=dilation, dilation=dilation)
    return patches.view(b, c, 9, h, w)


def local_3x3_valid(x: torch.Tensor, dilation: int = 1) -> torch.Tensor:
    """返回 [B, 9, H, W] 布尔掩膜，True 表示对应 3x3 邻居严格位于图像内部。"""
    return local_3x3_patches(torch.ones_like(x[:, :1]), dilation)[:, 0] > 0.5


class DropPath(nn.Module):
    """标准随机深度（Stochastic Depth）。评估模式下为恒等映射。"""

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
    """成对共享随机深度（训练期工程基础设施）。

    原理: 训练时一个 batch 由 P 对同址孪生观测 [(v1_0, v2_0), (v1_1, v2_1), ...] 构成，
    总 batch 大小 B = 2P。如果两个同址视图采用不同的 DropPath 噪声，会干扰成对差分监督
    (h2 - h1) 与特征一致性损失。本类让每对样本 (2i, 2i+1) 共享同一份随机深度掩膜。
    评估模式 (eval) 下直接恒等输出，支持任意 batch 大小 (包括 B=1)。
    """

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)
        self.scale_by_keep = bool(scale_by_keep)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        # 调试容错: 正常成对训练 B 必为偶数；若用户单独调试 B=1 训练前向，自动退化为普通 DropPath
        if len(x) % 2 != 0:
            keep = 1.0 - self.drop_prob
            shape = (len(x),) + (1,) * (x.ndim - 1)
            noise = x.new_empty(shape).bernoulli_(keep)
            if keep > 0.0 and self.scale_by_keep:
                noise.div_(keep)
            return x * noise
        keep = 1.0 - self.drop_prob
        shape = (len(x) // 2,) + (1,) * (x.ndim - 1)
        noise = x.new_empty(shape).bernoulli_(keep)
        if keep > 0.0 and self.scale_by_keep:
            noise.div_(keep)
        return x * noise.repeat_interleave(2, dim=0)


def install_paired_drop_path(module: nn.Module) -> int:
    """递归将骨干中所有 DropPath 原地替换为 PairedDropPath，不改变任何权重键名。"""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, DropPath):
            setattr(module, name, PairedDropPath(child.drop_prob, child.scale_by_keep))
            count += 1
        else:
            count += install_paired_drop_path(child)
    return count
