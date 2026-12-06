"""Differentiable bare-surface inversion head (Real-DBSI, Section III-C)."""
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .common import _conv_gn_gelu, _resize


class RealDBSIHead(nn.Module):
    """Real-Domain Differential Bare-Surface Inversion Head (Real-DBSI)。

    为何放在 Stage 1 (H/4) 后立即执行:
      因为树冠细碎纹理、叶缘接触阴影与高频 DSM 隆起在编码器最浅高分辨率阶段尚未被下采样抹平。
      先将 Stage 1 双流特征 [r1, d1] (128ch @ H/4) 融合压缩至 48ch 并上采样至全分辨率 HxW，
      再拼接全分辨率光学 RGB (3ch) 与 13 通道观测地貌 G_13(Z_obs)，经两层 3x3 精修后输出:
        - h_canopy [B, 1, H, W] in [0, h_cap] : 非负物理冠层厚度 (米; 长城上限 4.0m)
        - u_canopy [B, 1, H, W] in [0, 1]     : 冠层占据概率
      外部紧接着执行垂向高程守恒剥离: Z_bare = (Z_obs - h_canopy) * V。
    """

    def __init__(self, s1_dim: int = 64, geo_ch: int = 13, h_cap: float = 4.0) -> None:
        super().__init__()
        self.h_cap = float(h_cap)
        self.s4_fuse = nn.Sequential(
            _conv_gn_gelu(s1_dim * 2, 64, 3, 1),
            _conv_gn_gelu(64, 48, 3, 1),
        )
        self.s1_refine = nn.Sequential(
            _conv_gn_gelu(48 + 3 + geo_ch, 32, 3, 1),
            _conv_gn_gelu(32, 24, 3, 1),
        )
        self.head_h = nn.Conv2d(24, 1, 1)
        self.head_u = nn.Conv2d(24, 1, 1)
        # 温和初始先验: softplus(-1.6) ≈ 0.18 m, sigmoid(-0.6) ≈ 0.35，防止训练初期过度削蚀裸墙
        nn.init.normal_(self.head_h.weight, std=0.01)
        nn.init.constant_(self.head_h.bias, -1.6)
        nn.init.normal_(self.head_u.weight, std=0.01)
        nn.init.constant_(self.head_u.bias, -0.6)

    def forward(
        self,
        rgb: torch.Tensor,
        geo_in: torch.Tensor,
        r1: torch.Tensor,
        d1: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        p4 = self.s4_fuse(torch.cat([r1, d1], dim=1))
        p4_up = F.interpolate(p4, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.s1_refine(torch.cat([p4_up, rgb, geo_in], dim=1))
        h = F.softplus(self.head_h(p1).float()).clamp(max=self.h_cap) * valid.float()
        u = torch.sigmoid(self.head_u(p1).float()) * valid.float()
        return h.to(rgb.dtype), u.to(rgb.dtype)
