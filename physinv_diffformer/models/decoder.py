"""Geometry-preserving decoder: All-MLP FPN, Strip Bridging, and Rim Reassembly (Section III-E)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .common import STAGE_DIMS, conv_gn_gelu, resize_bilinear


class TokenLinearProj(nn.Module):
    """Per-pixel linear projection [B, C, H, W] -> [B, HW, embed_dim]."""

    def __init__(self, in_dim: int, embed_dim: int = 512) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(2).transpose(1, 2))


class AllMLPFPN(nn.Module):
    """Multi-scale All-MLP Feature Pyramid Network (Section III-E1)."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int, int] = STAGE_DIMS,
        embed_dim: int = 512,
        num_classes: int = 2,
        dropout_ratio: float = 0.1,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = in_channels
        self.embed_dim = int(embed_dim)
        self.linear_c4 = TokenLinearProj(c4, embed_dim)
        self.linear_c3 = TokenLinearProj(c3, embed_dim)
        self.linear_c2 = TokenLinearProj(c2, embed_dim)
        self.linear_c1 = TokenLinearProj(c1, embed_dim)
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, kernel_size=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else nn.Identity()
        self.classifier = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def aggregate(self, stage_features: List[torch.Tensor]) -> torch.Tensor:
        """Project and aggregate {F_1, F_2, F_3, F_4} to stride-4 shared feature F_fpn."""
        s1_hw = stage_features[0].shape[-2:]
        projected = []
        for s_num in (4, 3, 2, 1):
            f = stage_features[s_num - 1]
            v = getattr(self, f"linear_c{s_num}")(f).transpose(1, 2).reshape(len(f), self.embed_dim, *f.shape[-2:])
            if s_num != 1:
                v = F.interpolate(v, size=s1_hw, mode="bilinear", align_corners=False)
            projected.append(v)
        return self.linear_fuse(torch.cat(projected, dim=1))

    def predict(self, feat: torch.Tensor, apply_dropout: bool = False) -> torch.Tensor:
        return self.classifier(self.dropout(feat) if apply_dropout else feat)

    def refine_logits(
        self,
        coarse_logits: torch.Tensor,
        feat_out: torch.Tensor,
        feat_ref: torch.Tensor,
        out_size: Tuple[int, int],
    ) -> torch.Tensor:
        """Residual logit refinement combining coarse prediction and rim-reassembled delta."""
        delta = self.classifier(feat_out) - self.classifier(feat_ref)
        return resize_bilinear(coarse_logits, out_size) + resize_bilinear(delta, out_size)


class AnisotropicStripBridge(nn.Module):
    """Physics-gated anisotropic strip bridging (Section III-E2, Eq. (9)).

    Applies parallel 1x7 horizontal, 7x1 vertical, and dilated 3x3 depthwise filters
    modulated by a spatial physics gate G_phys conditioned on [F_fpn, u_c, U_m, BWP^bare].
    """

    def __init__(self, dim: int = 512, mid_dim: int = 128) -> None:
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(dim, mid_dim, 1, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
        )
        self.dw_h = nn.Conv2d(mid_dim, mid_dim, (1, 7), padding=(0, 3), groups=mid_dim, bias=False)
        self.dw_v = nn.Conv2d(mid_dim, mid_dim, (7, 1), padding=(3, 0), groups=mid_dim, bias=False)
        self.dw_d = nn.Conv2d(mid_dim, mid_dim, 3, padding=2, dilation=2, groups=mid_dim, bias=False)
        self.mix = nn.Sequential(
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, dim, 1),
        )
        nn.init.normal_(self.mix[-1].weight, std=0.005)
        nn.init.zeros_(self.mix[-1].bias)

        self.gate = nn.Sequential(
            nn.Conv2d(mid_dim + 3, 32, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -1.8)  # Default-closed gate on clear surfaces

    def forward(
        self,
        f_fpn: torch.Tensor,
        u_canopy: torch.Tensor,
        coarse_margin: torch.Tensor,
        bare_bwp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sz = f_fpn.shape[-2:]
        h = self.reduce(f_fpn)
        delta = self.mix(self.dw_h(h) + self.dw_v(h) + self.dw_d(h))

        p_coarse = torch.sigmoid(coarse_margin.detach().float())
        uncert = (1.0 - (2.0 * p_coarse - 1.0).abs()).to(h.dtype)
        u_ds = F.adaptive_avg_pool2d(u_canopy.detach().float(), sz).to(h.dtype)
        bwp_ds = F.adaptive_avg_pool2d(bare_bwp.detach().float(), sz).to(h.dtype)

        g_phys = torch.sigmoid(self.gate(torch.cat([h, u_ds, uncert, bwp_ds], dim=1)))
        return (f_fpn + g_phys * delta).to(f_fpn.dtype), g_phys


class BoundedRimReassembly(nn.Module):
    """Bounded sub-pixel rim reassembly at half resolution (Section III-E3, Eq. (10)).

    Guided by optical RGB, observed elevation, validity mask, reconstructed bare surface,
    canopy occupancy, and bare-surface BWP, predicts bounded displacement |Delta|_inf <= 0.5
    coarse cells and spatial confidence g_r in [0, 1].
    """

    def __init__(self, fpn_dim: int = 512, guide_channels: int = 8) -> None:
        super().__init__()
        self.low = conv_gn_gelu(fpn_dim, 32, 1)
        self.high = nn.Sequential(conv_gn_gelu(guide_channels, 32, 3), conv_gn_gelu(32, 32, 3))
        self.join = conv_gn_gelu(64, 32, 3)
        self.support_head = nn.Conv2d(32, 1, 1)
        self.offset_head = nn.Conv2d(32, 2, 1)
        self.confidence_head = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)

    def forward(
        self,
        f_br: torch.Tensor,
        x_rgb: torch.Tensor,
        z_norm: torch.Tensor,
        valid: torch.Tensor,
        z_bare_norm: torch.Tensor,
        u_canopy: torch.Tensor,
        bare_bwp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        half_hw = (x_rgb.shape[-2] // 2, x_rgb.shape[-1] // 2)
        guide_in = F.avg_pool2d(
            torch.cat([x_rgb, z_norm, valid, z_bare_norm, u_canopy, bare_bwp], dim=1),
            kernel_size=2,
        )
        guide = self.high(guide_in)
        ctx = self.join(torch.cat((resize_bilinear(self.low(f_br), half_hw).to(guide.dtype), guide), dim=1))

        support_logits = self.support_head(ctx).float()
        offset = 0.5 * self.offset_head(ctx).float().tanh()  # Bounded in [-0.5, +0.5] coarse cells
        confidence = self.confidence_head(ctx).float().sigmoid()

        yy = (torch.arange(half_hw[0], device=f_br.device, dtype=torch.float32) + 0.5) * 2.0 / half_hw[0] - 1.0
        xx = (torch.arange(half_hw[1], device=f_br.device, dtype=torch.float32) + 0.5) * 2.0 / half_hw[1] - 1.0
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(len(f_br), -1, -1, -1)
        scale = offset.new_tensor([2.0 / f_br.shape[-1], 2.0 / f_br.shape[-2]]).view(1, 2, 1, 1)
        moved = grid + (offset * scale).permute(0, 2, 3, 1)

        sampled = F.grid_sample(f_br.float(), moved, padding_mode="border", align_corners=False)
        reference = resize_bilinear(f_br, half_hw)
        f_out = reference + confidence * (sampled - reference)
        trace = {"offset": offset, "confidence": confidence, "reference": reference.to(f_br.dtype)}
        return f_out.to(f_br.dtype), support_logits, trace


class AuxiliaryTSDFHead(nn.Module):
    """Training-only auxiliary truncated signed distance function (TSDF) head (discarded at inference)."""

    def __init__(self, in_channels: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            conv_gn_gelu(in_channels, 64, 3, 1),
            conv_gn_gelu(64, 32, 3, 1),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, feat: torch.Tensor, out_size: Tuple[int, int]) -> torch.Tensor:
        return resize_bilinear(torch.tanh(self.net(feat).float()), out_size)
