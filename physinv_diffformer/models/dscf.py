"""Stage-wise Dual-Surface Co-Fusion (DSCF-1..DSCF-4, Section III-D, Eqs. (7)-(8))."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .common import local_3x3_patches, local_3x3_valid, proj_gn_gelu


class DeadZoneNuisanceSuppression(nn.Module):
    """Two-step stage-wise and dead-zone foliage nuisance suppression (Section IV-D1, Eq. (9)).

    Learns a low-rank orthonormal interference basis U_s^(m) in R^{C_s x r} per stream.
    At deeper stages (s >= 3, `protect_material=True`), U_s^(m) is kept orthogonal to a
    learned material-discriminative direction to preserve intact-wall vs. rubble separability.
    Applies stage-wise base projection followed by dead-zone excess DBSI suppression:
        F_hat   = F - alpha_s * (P_s F),
        u_extra = max(0, u_c^{down s} - alpha_s),
        F_tilde = F_hat - u_extra * (P_s F_hat),  where P_s = U_s U_s^T.
    """

    def __init__(self, channels: int, rank: int = 4, protect_material: bool = False) -> None:
        super().__init__()
        self.channels = int(channels)
        self.rank = int(rank)
        self.protect_material = bool(protect_material)

        self.descriptor = nn.Sequential(
            nn.Conv2d(2 * channels, 64, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.obs_head = nn.Conv2d(64, 2, 1)  # ch0: dead-zone alpha logit, ch1: implicit height
        self.condition = nn.Linear(64, 2 * channels * rank)
        self.basis = nn.Parameter(torch.randn(2, channels, rank) * (channels ** -0.5))
        nn.init.zeros_(self.condition.weight)
        nn.init.zeros_(self.condition.bias)
        with torch.no_grad():
            self.obs_head.bias[0] = -2.0

        self.material_probe: Optional[nn.ModuleList] = nn.ModuleList([nn.Conv2d(channels, 1, 1) for _ in range(2)])
        self.register_buffer("_frozen_material_dirs", None, persistent=False)

    def prune_for_deployment(self) -> None:
        """Freeze normalized material-protection directions before removing training-only probe heads."""
        if self.material_probe is not None:
            if self.protect_material:
                dirs = torch.stack(
                    [F.normalize(h.weight.float().flatten(), dim=0) for h in self.material_probe]
                ).detach()
                self._frozen_material_dirs = dirs
            self.material_probe = None

    def forward(
        self,
        f_rgb: torch.Tensor,
        f_geo: torch.Tensor,
        u_canopy: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        desc = self.descriptor(torch.cat((f_rgb, f_geo), dim=1).detach())
        obs = self.obs_head(desc).float()
        alpha_logit = obs[:, :1]
        alpha_thresh = alpha_logit.sigmoid()
        implicit_h = F.softplus(obs[:, 1:2])

        # Condition low-rank basis on local occlusion descriptors and QR-orthogonalize
        support = alpha_thresh.detach() + 0.05
        pooled = (desc.float() * support).sum((2, 3)) / support.sum((2, 3)).clamp_min(1e-6)
        cond = self.condition(pooled).reshape(-1, 2, self.channels, self.rank)
        u_basis = torch.linalg.qr(self.basis[None].float() + 0.1 * cond, mode="reduced").Q

        material_logits = None
        dirs = None
        if self.material_probe is not None:
            material_logits = [head(x.detach()).float() for head, x in zip(self.material_probe, (f_rgb, f_geo))]
            if self.protect_material:
                dirs = torch.stack([F.normalize(h.weight.float().flatten(), dim=0) for h in self.material_probe]).detach()
        elif self.protect_material and self._frozen_material_dirs is not None:
            dirs = self._frozen_material_dirs.to(device=u_basis.device, dtype=torch.float32)

        if dirs is not None:
            normal = dirs[None, :, :, None]
            u_basis = u_basis - normal * (normal * u_basis).sum(dim=2, keepdim=True)
            u_basis = torch.linalg.qr(u_basis, mode="reduced").Q

        # Step 1: Stage-wise base projection using alpha_s = sigmoid(alpha_logit)
        # Step 2: Dead-zone excess suppression u_extra = max(0, u_c^{down s} - alpha_s) (Eq. (9))
        a_s = alpha_thresh.detach()
        u_ds = F.adaptive_avg_pool2d(u_canopy.float(), f_rgb.shape[-2:]).detach()
        u_extra = F.relu(u_ds - a_s)

        purified = []
        for idx, feat in enumerate((f_rgb, f_geo)):
            v_b = u_basis[:, idx].detach()
            flat = feat.float().flatten(2)
            with torch.autocast(device_type=feat.device.type, enabled=False):
                proj_base = torch.bmm(v_b, torch.bmm(v_b.transpose(1, 2), flat)).reshape_as(feat)
            f_base = (feat.float() - a_s * proj_base).to(feat.dtype)
            flat_base = f_base.float().flatten(2)
            with torch.autocast(device_type=feat.device.type, enabled=False):
                proj_extra = torch.bmm(v_b, torch.bmm(v_b.transpose(1, 2), flat_base)).reshape_as(f_base)
            purified.append((f_base.float() - u_extra * proj_extra).to(feat.dtype))

        info: Dict[str, object] = {
            "alpha_logit": alpha_logit,
            "height": implicit_h,
            "basis": u_basis,
            "u_extra": u_extra,
            "observed_features": (f_rgb, f_geo),
            "content_features": (purified[0], purified[1]),
            "material_logits": material_logits,
        }
        return purified[0], purified[1], info


class CrossModalRectification(nn.Module):
    """Bidirectional cross-modal feature rectification module (CM-FRM, Section III-D2)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        mid = min(channels, 64)
        self.proj_rgb = proj_gn_gelu(channels, mid)
        self.proj_geo = proj_gn_gelu(channels, mid)
        self.shared = proj_gn_gelu(2 * mid, mid)
        self.priv_rgb = proj_gn_gelu(2 * mid, mid)
        self.priv_geo = proj_gn_gelu(2 * mid, mid)
        self.gate_rgb = nn.Conv2d(2 * mid, mid, 1)
        self.gate_geo = nn.Conv2d(2 * mid, mid, 1)
        self.expand_rgb = nn.Conv2d(mid, channels, 1)
        self.expand_geo = nn.Conv2d(mid, channels, 1)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, f_rgb: torch.Tensor, f_geo: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a = self.proj_rgb(f_rgb)
        b = self.proj_geo(f_geo)
        common = self.shared(torch.cat((a, b), dim=1))
        ar = self.priv_rgb(torch.cat((a, a - b), dim=1))
        bd = self.priv_geo(torch.cat((b, b - a), dim=1))

        gr = self.gate_rgb(torch.cat((common, ar), dim=1)).sigmoid()
        gd = self.gate_geo(torch.cat((common, bd), dim=1)).sigmoid()
        rr = common * gr + ar * (1.0 - gr)
        dd = common * gd + bd * (1.0 - gd)

        scale = self.scale.tanh()
        return f_rgb + scale * self.expand_rgb(rr), f_geo + scale * self.expand_geo(dd)


class IntervalAttentionFusion(nn.Module):
    """Height-envelope interval attention fusion (Section III-D3, Eq. (8)).

    Models each pixel's plausible bare elevation as [z_obs - h_env, z_obs] and penalizes
    only disjoint neighbor elevation intervals via an uncertainty-attenuated logarithmic bias.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.embed = proj_gn_gelu(2 * channels, 64)
        self.q = nn.Conv2d(64, 64, 1)
        self.k = nn.Conv2d(64, 64, 1)
        self.value = nn.Conv2d(2 * channels, channels, 1)
        self.skip = nn.Conv2d(2 * channels, channels, 1)
        self.diff_lambda = nn.Parameter(torch.tensor(-1.4))
        self.geometry_scale = nn.Parameter(torch.tensor(-2.3))
        self.norm = nn.GroupNorm(8, channels)
        self.out = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )

    def forward(
        self,
        f_rgb: torch.Tensor,
        f_geo: torch.Tensor,
        z_obs_nan: torch.Tensor,
        h_env: torch.Tensor,
    ) -> torch.Tensor:
        pair = torch.cat((f_rgb, f_geo), dim=1)
        emb = self.embed(pair)
        q1, q2 = self.q(emb).float().chunk(2, dim=1)
        k1, k2 = self.k(emb).float().chunk(2, dim=1)
        valid = local_3x3_valid(emb)

        s1 = (q1[:, :, None] * local_3x3_patches(k1)).sum(dim=1) / math.sqrt(32.0)
        s2 = (q2[:, :, None] * local_3x3_patches(k2)).sum(dim=1) / math.sqrt(32.0)

        # Feasible bare-elevation interval [lower, upper] and 3x3 gap delta_s(p, q) (Eq. (8))
        finite = torch.isfinite(z_obs_nan).float()
        shape = f_rgb.shape[-2:]
        den = F.adaptive_avg_pool2d(finite, shape)
        upper = F.adaptive_avg_pool2d(torch.nan_to_num(z_obs_nan) * finite, shape) / den.clamp_min(1e-6)
        h = F.interpolate(h_env.detach().float(), shape, mode="bilinear", align_corners=False).clamp(0.0, 20.0)
        lower = upper - h

        gap = torch.maximum(
            lower[:, :, None] - local_3x3_patches(upper),
            local_3x3_patches(lower) - upper[:, :, None],
        ).clamp_min(0.0)[:, 0]

        observed = (den[:, 0] > 0.9)[:, None] & (local_3x3_patches(den)[:, 0] > 0.9) & valid
        reliability = (1.0 / (1.0 + h[:, 0, None] + local_3x3_patches(h)[:, 0])).detach()
        penalty = F.softplus(self.geometry_scale) * torch.log1p(gap) * reliability * observed

        a1 = (s1 - penalty).masked_fill(~valid, -1e4).softmax(dim=1)
        a2 = (s2 - penalty).masked_fill(~valid, -1e4).softmax(dim=1)
        attn = (a1 - self.diff_lambda.sigmoid() * a2).to(f_rgb.dtype)

        context = (local_3x3_patches(self.value(pair)) * attn[:, None]).sum(dim=2)
        y = self.norm(self.skip(pair) + context)
        return y + 0.1 * self.out(y)


class DSCFBlock(nn.Module):
    """Single-stage Dual-Surface Co-Fusion block (DSCF-s, Fig. 3(c), Section III-D)."""

    def __init__(self, channels: int, rank: int = 4, protect_material: bool = False) -> None:
        super().__init__()
        self.nuisance_suppression = DeadZoneNuisanceSuppression(
            channels=channels, rank=rank, protect_material=protect_material
        )
        self.rectification = CrossModalRectification(channels=channels)
        self.interval_fusion = IntervalAttentionFusion(channels=channels)

    def forward(
        self,
        f_rgb: torch.Tensor,
        f_geo: torch.Tensor,
        z_obs_nan: torch.Tensor,
        h_canopy: torch.Tensor,
        u_canopy: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, object]]:
        # 1) Dead-zone foliage nuisance suppression (Eq. (7))
        r_pure, d_pure, obs = self.nuisance_suppression(f_rgb, f_geo, u_canopy)

        # 2) Bidirectional cross-modal feature rectification (CM-FRM)
        r_rect, d_rect = self.rectification(r_pure, d_pure)

        # 3) Height-envelope interval attention fusion (Eq. (8))
        h_ds = F.adaptive_avg_pool2d(h_canopy.float(), r_rect.shape[-2:])
        h_env = torch.maximum(obs["height"].float(), h_ds)
        fused = self.interval_fusion(r_rect, d_rect, z_obs_nan, h_env)
        return fused, r_rect, d_rect, obs
