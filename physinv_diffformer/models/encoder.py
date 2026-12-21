"""Dual-stream Mix Transformer-B2 (MiT-B2) encoder (Section III-A)."""
from __future__ import annotations

import math
from functools import partial
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.init import trunc_normal_
from torch.nn.modules.utils import _pair as to_2tuple

from .common import DropPath, STAGE_DIMS


class DWConv(nn.Module):
    """3x3 depthwise convolution inside Mix-FFN."""

    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, groups=dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, c = x.shape
        x = x.permute(0, 2, 1).reshape(b, c, h, w).contiguous()
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


class MixFFN(nn.Module):
    """MiT Mix-FFN block: Linear -> 3x3 DWConv -> GELU -> Linear."""

    def __init__(self, in_features: int, hidden_features: Optional[int] = None, drop: float = 0.0) -> None:
        super().__init__()
        hidden = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden)
        self.dwconv = DWConv(hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = self.drop(self.act(self.dwconv(self.fc1(x), h, w)))
        return self.drop(self.fc2(x))


class SpatialReductionAttention(nn.Module):
    """Efficient spatial-reduction multi-head self-attention (SRA)."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        sr_ratio: int = 1,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.sr_ratio = sr_ratio
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop_p = float(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        head_dim = c // self.num_heads
        q = self.q(x).reshape(b, n, self.num_heads, head_dim).permute(0, 2, 1, 3)

        kv_in = x
        if self.sr_ratio > 1:
            kv_in = self.sr(x.transpose(1, 2).reshape(b, c, h, w)).reshape(b, c, -1).transpose(1, 2)
            kv_in = self.norm(kv_in)
        kv = self.kv(kv_in).reshape(b, -1, 2, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop_p if self.training else 0.0)
        y = y.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(y))


class TransformerBlock(nn.Module):
    """Pre-LN Mix Transformer encoder block."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        sr_ratio: int = 1,
    ) -> None:
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.attn = SpatialReductionAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = MixFFN(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), h, w))
        x = x + self.drop_path(self.mlp(self.norm2(x), h, w))
        return x


class OverlapPatchEmbed(nn.Module):
    """Overlapping patch embedding (7x7 stride-4 at Stage 1, 3x3 stride-2 at Stages 2-4)."""

    def __init__(self, patch_size: int = 7, stride: int = 4, in_chans: int = 3, embed_dim: int = 64) -> None:
        super().__init__()
        ps = to_2tuple(patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=ps, stride=stride, padding=(ps[0] // 2, ps[1] // 2))
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        _, _, h, w = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x, h, w


class MiTB2Encoder(nn.Module):
    """Single-stream four-stage Mix Transformer-B2 encoder matching ImageNet checkpoint keys."""

    def __init__(self, drop_path_rate: float = 0.1) -> None:
        super().__init__()
        dims = STAGE_DIMS
        num_heads = (1, 2, 5, 8)
        depths = (3, 4, 6, 3)
        sr_ratios = (8, 4, 2, 1)
        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.patch_embed1 = OverlapPatchEmbed(7, 4, 3, dims[0])
        self.patch_embed2 = OverlapPatchEmbed(3, 2, dims[0], dims[1])
        self.patch_embed3 = OverlapPatchEmbed(3, 2, dims[1], dims[2])
        self.patch_embed4 = OverlapPatchEmbed(3, 2, dims[2], dims[3])

        dpr = [x.item() for x in torch.linspace(0.0, drop_path_rate, sum(depths))]
        cur = 0
        for s_idx, (dim, heads, depth, sr) in enumerate(zip(dims, num_heads, depths, sr_ratios), start=1):
            blocks = nn.ModuleList([
                TransformerBlock(dim, heads, drop_path=dpr[cur + i], sr_ratio=sr)
                for i in range(depth)
            ])
            setattr(self, f"block{s_idx}", blocks)
            setattr(self, f"norm{s_idx}", norm_layer(dim))
            cur += depth

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)
        elif isinstance(m, nn.Conv2d):
            fan_out = (m.kernel_size[0] * m.kernel_size[1] * m.out_channels) // m.groups
            m.weight.data.normal_(0.0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward_stage(self, x: torch.Tensor, stage: int) -> torch.Tensor:
        """Run stage `stage` in {1, 2, 3, 4} and return 2D feature map [B, C_s, H_s, W_s]."""
        tokens, h, w = getattr(self, f"patch_embed{stage}")(x)
        for blk in getattr(self, f"block{stage}"):
            tokens = blk(tokens, h, w)
        tokens = getattr(self, f"norm{stage}")(tokens)
        return tokens.transpose(1, 2).reshape(len(x), -1, h, w).contiguous()


class DualMiTB2Encoder(nn.Module):
    """Weight-independent dual-stream MiT-B2 encoders for optical RGB and elevation DSM streams."""

    def __init__(self, drop_path_rate: float = 0.1) -> None:
        super().__init__()
        self.rgb = MiTB2Encoder(drop_path_rate=drop_path_rate)
        self.geo = MiTB2Encoder(drop_path_rate=drop_path_rate)

    def load_imagenet_mit_b2(self, mit_b2_path: str | Path) -> None:
        """Initialize both RGB and elevation streams symmetrically from ImageNet mit_b2.pth."""
        raw = torch.load(mit_b2_path, map_location="cpu", weights_only=True)
        raw = raw.get("state_dict", raw.get("model", raw))
        target_keys = set(self.rgb.state_dict().keys())
        mapped = {
            k.removeprefix("module."): v
            for k, v in raw.items()
            if k.removeprefix("module.") in target_keys
        }
        self.rgb.load_state_dict(mapped, strict=False)
        self.geo.load_state_dict(mapped, strict=False)
