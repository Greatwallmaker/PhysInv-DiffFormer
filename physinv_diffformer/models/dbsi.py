"""Differentiable Bare-Surface Inversion (DBSI) module (Section III-C, Eq. (6))."""
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .common import conv_gn_gelu


class DBSIModule(nn.Module):
    """Differentiable Bare-Surface Inversion (DBSI) module applied immediately after Stage 1.

    Fuses Stage-1 dual-stream features (F_1^rgb, F_1^geo) with full-resolution RGB and
    geomorphic descriptors G_13(Z_obs) to predict:
      - h_canopy in [0, h_cap] : validity-masked non-negative canopy thickness (meters)
      - u_canopy in [0, 1]     : validity-masked canopy occupancy probability
    """

    def __init__(self, stage1_dim: int = 64, geo_channels: int = 13, h_cap: float = 4.0) -> None:
        super().__init__()
        self.h_cap = float(h_cap)
        self.context_compress = nn.Sequential(
            conv_gn_gelu(stage1_dim * 2, 64, 3, 1),
            conv_gn_gelu(64, 48, 3, 1),
        )
        self.refine_head = nn.Sequential(
            conv_gn_gelu(48 + 3 + geo_channels, 32, 3, 1),
            conv_gn_gelu(32, 24, 3, 1),
        )
        self.thickness_head = nn.Conv2d(24, 1, 1)
        self.occupancy_head = nn.Conv2d(24, 1, 1)

        # Conservative initial priors avoiding over-subtraction on bare masonry at step 0
        nn.init.normal_(self.thickness_head.weight, std=0.01)
        nn.init.constant_(self.thickness_head.bias, -1.6)
        nn.init.normal_(self.occupancy_head.weight, std=0.01)
        nn.init.constant_(self.occupancy_head.bias, -0.6)

    def forward(
        self,
        rgb: torch.Tensor,
        g13_obs: torch.Tensor,
        f1_rgb: torch.Tensor,
        f1_geo: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx = self.context_compress(torch.cat([f1_rgb, f1_geo], dim=1))
        ctx_up = F.interpolate(ctx, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        refined = self.refine_head(torch.cat([ctx_up, rgb, g13_obs], dim=1))

        valid_f = valid.float()
        h_canopy = F.softplus(self.thickness_head(refined).float()).clamp(max=self.h_cap) * valid_f
        u_canopy = torch.sigmoid(self.occupancy_head(refined).float()) * valid_f
        return h_canopy.to(rgb.dtype), u_canopy.to(rgb.dtype)

    @staticmethod
    def reconstruct_bare_surface(
        z_obs: torch.Tensor,
        h_canopy: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Apply vertical surface conservation Z_bare = (Z_obs - h_c) * V (Eq. (6))."""
        return (z_obs.float() - h_canopy.float()) * valid.float()
