"""Dual-stream MiT-B2 backbone with integrated Zero-Harm co-fusion stages."""
from __future__ import annotations

import math
from functools import partial
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.init import trunc_normal_
from torch.nn.modules.utils import _pair as to_2tuple

from .common import DropPath
from .zeroharm_fusion import IntervalFusion, SharedPrivateFRM


class DWConv(nn.Module):
    """Mix-FFN 内的 3x3 深度卷积: 将 [B, N, C] 还原为 2D 网格注入局部位置感知，无需显式位置编码。"""

    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, groups=dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, _, C = x.shape
        x = x.permute(0, 2, 1).reshape(B, C, H, W).contiguous()
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


class MixFFN(nn.Module):
    """MiT-B2 的 Mix-FFN 前馈网络: Linear -> 3x3 DWConv -> GELU -> Linear。"""

    def __init__(self, in_features: int, hidden_features: Optional[int] = None, drop: float = 0.0) -> None:
        super().__init__()
        hidden = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden)
        self.dwconv = DWConv(hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SpatialReductionAttention(nn.Module):
    """MiT-B2 高效空间降采样多头自注意力 (SRA)。

    sr_ratio 在四阶段依次为 [8, 4, 2, 1]:
      - Q 保持全分辨率 token (如 256 输入时 Stage 1 有 64x64=4096 个 token);
      - K/V 经 sr 卷积压缩为 64 个全局上下文 token，大幅降低显存与 FLOPs。
    调试技巧: 默认 use_sdpa=True 走 PyTorch 高速融合算子；若想断点查看注意力矩阵 attn，
    可在初始化时设 use_sdpa=False。
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        sr_ratio: int = 1,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.sr_ratio = sr_ratio
        self.use_sdpa = use_sdpa

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        head_dim = C // self.num_heads
        q = self.q(x).reshape(B, N, self.num_heads, head_dim).permute(0, 2, 1, 3)

        z = x
        if self.sr_ratio > 1:
            z = self.sr(x.transpose(1, 2).reshape(B, C, H, W)).reshape(B, C, -1).transpose(1, 2)
            z = self.norm(z)
        kv = self.kv(z).reshape(B, -1, 2, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        if self.use_sdpa:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
        else:
            attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
            attn = self.attn_drop(attn)
            y = attn @ v

        y = y.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(y))


class TransformerBlock(nn.Module):
    """单个 MiT-B2 Pre-LN Transformer 编码块: SRA + Mix-FFN + DropPath 残差。"""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer=nn.LayerNorm,
        sr_ratio: int = 1,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = SpatialReductionAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias,
            attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio, use_sdpa=use_sdpa,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = MixFFN(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        return x


class OverlapPatchEmbed(nn.Module):
    """重叠卷积 Patch 嵌入（Stage 1 为 7x7/stride 4，Stage 2-4 为 3x3/stride 2）。"""

    def __init__(self, patch_size: int = 7, stride: int = 4, in_chans: int = 3, embed_dim: int = 64) -> None:
        super().__init__()
        ps = to_2tuple(patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=ps, stride=stride, padding=(ps[0] // 2, ps[1] // 2))
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        _, _, H, W = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x, H, W


class DualMiTB2Backbone(nn.Module):
    """对称双流 MiT-B2 编码器（封装 RGB 流、DSM 流、四级 FRM 与四级 IntervalFusion）。

    说明: 严格保留与原始预训练 mit_b2.pth 及训练 checkpoint 100% 一致的子模块命名:
      - RGB 流: patch_embed1..4, block1..4, norm1..4
      - DSM 流: extra_patch_embed1..4, extra_block1..4, extra_norm1..4
      - 协同融合: FRMs[0..3] (SharedPrivateFRM), FFMs[0..3] (IntervalFusion)
    """

    def __init__(self, use_sdpa: bool = True) -> None:
        super().__init__()
        embed_dims = [64, 128, 320, 512]
        num_heads = [1, 2, 5, 8]
        depths = [3, 4, 6, 3]
        sr_ratios = [8, 4, 2, 1]
        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        # RGB 与 DSM 两路各自独立的 Patch Embedding
        self.patch_embed1 = OverlapPatchEmbed(7, 4, 3, embed_dims[0])
        self.patch_embed2 = OverlapPatchEmbed(3, 2, embed_dims[0], embed_dims[1])
        self.patch_embed3 = OverlapPatchEmbed(3, 2, embed_dims[1], embed_dims[2])
        self.patch_embed4 = OverlapPatchEmbed(3, 2, embed_dims[2], embed_dims[3])

        self.extra_patch_embed1 = OverlapPatchEmbed(7, 4, 3, embed_dims[0])
        self.extra_patch_embed2 = OverlapPatchEmbed(3, 2, embed_dims[0], embed_dims[1])
        self.extra_patch_embed3 = OverlapPatchEmbed(3, 2, embed_dims[1], embed_dims[2])
        self.extra_patch_embed4 = OverlapPatchEmbed(3, 2, embed_dims[2], embed_dims[3])

        # 线性递增随机深度率 (0 -> 0.10)
        dpr = [x.item() for x in torch.linspace(0.0, 0.1, sum(depths))]
        cur = 0

        # Stage 1 (3 blocks)
        self.block1 = nn.ModuleList([
            TransformerBlock(embed_dims[0], num_heads[0], drop_path=dpr[cur + i],
                             norm_layer=norm_layer, sr_ratio=sr_ratios[0], use_sdpa=use_sdpa)
            for i in range(depths[0])
        ])
        self.norm1 = norm_layer(embed_dims[0])
        self.extra_block1 = nn.ModuleList([
            TransformerBlock(embed_dims[0], num_heads[0], drop_path=dpr[cur + i],
                             norm_layer=norm_layer, sr_ratio=sr_ratios[0], use_sdpa=use_sdpa)
            for i in range(depths[0])
        ])
        self.extra_norm1 = norm_layer(embed_dims[0])
        cur += depths[0]

        # Stage 2 (4 blocks)
        self.block2 = nn.ModuleList([
            TransformerBlock(embed_dims[1], num_heads[1], drop_path=dpr[cur],
                             norm_layer=norm_layer, sr_ratio=sr_ratios[1], use_sdpa=use_sdpa)
            for _ in range(depths[1])
        ])
        self.norm2 = norm_layer(embed_dims[1])
        self.extra_block2 = nn.ModuleList([
            TransformerBlock(embed_dims[1], num_heads[1], drop_path=dpr[cur + 1],
                             norm_layer=norm_layer, sr_ratio=sr_ratios[1], use_sdpa=use_sdpa)
            for _ in range(depths[1])
        ])
        self.extra_norm2 = norm_layer(embed_dims[1])
        cur += depths[1]

        # Stage 3 (6 blocks)
        self.block3 = nn.ModuleList([
            TransformerBlock(embed_dims[2], num_heads[2], drop_path=dpr[cur + i],
                             norm_layer=norm_layer, sr_ratio=sr_ratios[2], use_sdpa=use_sdpa)
            for i in range(depths[2])
        ])
        self.norm3 = norm_layer(embed_dims[2])
        self.extra_block3 = nn.ModuleList([
            TransformerBlock(embed_dims[2], num_heads[2], drop_path=dpr[cur + i],
                             norm_layer=norm_layer, sr_ratio=sr_ratios[2], use_sdpa=use_sdpa)
            for i in range(depths[2])
        ])
        self.extra_norm3 = norm_layer(embed_dims[2])
        cur += depths[2]

        # Stage 4 (3 blocks)
        self.block4 = nn.ModuleList([
            TransformerBlock(embed_dims[3], num_heads[3], drop_path=dpr[cur + i],
                             norm_layer=norm_layer, sr_ratio=sr_ratios[3], use_sdpa=use_sdpa)
            for i in range(depths[3])
        ])
        self.norm4 = norm_layer(embed_dims[3])
        self.extra_block4 = nn.ModuleList([
            TransformerBlock(embed_dims[3], num_heads[3], drop_path=dpr[cur + i],
                             norm_layer=norm_layer, sr_ratio=sr_ratios[3], use_sdpa=use_sdpa)
            for i in range(depths[3])
        ])
        self.extra_norm4 = norm_layer(embed_dims[3])

        # 四阶段双向校正与高度包络区间融合模块
        self.FRMs = nn.ModuleList([SharedPrivateFRM(c) for c in embed_dims])
        self.FFMs = nn.ModuleList([IntervalFusion(c) for c in embed_dims])

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0.0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = (m.kernel_size[0] * m.kernel_size[1] * m.out_channels) // m.groups
            m.weight.data.normal_(0.0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()
