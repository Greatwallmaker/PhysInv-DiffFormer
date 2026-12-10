"""Multi-class cross-resolution extension of PhysInv-DiffFormer for ISPRS Potsdam and IGN FLAIR-1 (Section V-A2)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .common import STAGE_DIMS, conv_gn_gelu, resize_bilinear
from .decoder import AllMLPFPN
from .dscf import IntervalAttentionFusion
from .encoder import DualMiTB2Encoder
from .geomorphic import GeomorphicOperator, GeomorphicResidualStem

STAGE_HEADS: Tuple[int, int, int, int] = (1, 2, 5, 8)


class GlobalCrossModalFRM(nn.Module):
    """Global channel and spatial feature rectification module for multi-class urban/regional fusion."""

    def __init__(self, dim: int, lambda_c: float = 0.5, lambda_s: float = 0.5) -> None:
        super().__init__()
        self.dim = dim
        self.lambda_c = lambda_c
        self.lambda_s = lambda_s
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim * 4, dim * 4),
            nn.ReLU(inplace=True),
            nn.Linear(dim * 4, dim * 2),
            nn.Sigmoid(),
        )
        self.spatial_mlp = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, 2, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x1.shape
        cat = torch.cat((x1, x2), dim=1)
        avg = self.avg_pool(cat).view(b, c * 2)
        mx = self.max_pool(cat).view(b, c * 2)
        cw = self.channel_mlp(torch.cat((avg, mx), dim=1)).view(b, 2, c, 1, 1).permute(1, 0, 2, 3, 4)
        sw = self.spatial_mlp(cat).view(b, 2, 1, h, w).permute(1, 0, 2, 3, 4)
        return x1 + self.lambda_c * cw[1] * x2 + self.lambda_s * sw[1] * x2, x2 + self.lambda_c * cw[0] * x1 + self.lambda_s * sw[0] * x1


class GlobalCrossModalFFM(nn.Module):
    """Linear-complexity global cross-modal attention fusion module."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.p1 = nn.Linear(dim, dim * 2)
        self.p2 = nn.Linear(dim, dim * 2)
        self.kv1 = nn.Linear(dim, dim * 2, bias=False)
        self.kv2 = nn.Linear(dim, dim * 2, bias=False)
        self.e1 = nn.Linear(dim * 2, dim)
        self.e2 = nn.Linear(dim * 2, dim)
        self.n1 = nn.LayerNorm(dim)
        self.n2 = nn.LayerNorm(dim)
        self.residual = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False)
        self.embed = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.BatchNorm2d(dim),
        )
        self.norm = nn.BatchNorm2d(dim)

    def _cross_attend(self, u1: torch.Tensor, u2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, c = u1.shape
        hd = c // self.num_heads
        q1 = u1.reshape(b, n, self.num_heads, hd).permute(0, 2, 1, 3)
        q2 = u2.reshape(b, n, self.num_heads, hd).permute(0, 2, 1, 3)
        k1, v1 = self.kv1(u1).reshape(b, n, 2, self.num_heads, hd).permute(2, 0, 3, 1, 4)
        k2, v2 = self.kv2(u2).reshape(b, n, 2, self.num_heads, hd).permute(2, 0, 3, 1, 4)
        ctx1 = ((k1.transpose(-2, -1) @ v1) * self.scale).softmax(dim=-2)
        ctx2 = ((k2.transpose(-2, -1) @ v2) * self.scale).softmax(dim=-2)
        o1 = (q1 @ ctx2).permute(0, 2, 1, 3).reshape(b, n, c)
        o2 = (q2 @ ctx1).permute(0, 2, 1, 3).reshape(b, n, c)
        return o1, o2

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x1.shape
        t1 = x1.flatten(2).transpose(1, 2)
        t2 = x2.flatten(2).transpose(1, 2)
        y1, u1 = F.relu(self.p1(t1)).chunk(2, dim=-1)
        y2, u2 = F.relu(self.p2(t2)).chunk(2, dim=-1)
        v1, v2 = self._cross_attend(u1, u2)
        o1 = self.n1(t1 + self.e1(torch.cat((y1, v1), dim=-1)))
        o2 = self.n2(t2 + self.e2(torch.cat((y2, v2), dim=-1)))
        cat = torch.cat((o1, o2), dim=-1).permute(0, 2, 1).reshape(b, 2 * c, h, w).contiguous()
        return self.norm(self.residual(cat) + self.embed(cat))


class DualSurfaceStageAdapter(nn.Module):
    """Lightweight stage-wise dual-surface residual adapter injecting observed & bare geomorphic priors."""

    def __init__(self, in_ch: int, out_ch: int, spatial_dropout: float = 0.0) -> None:
        super().__init__()
        mid = max(32, min(96, out_ch // 4))
        self.proj = nn.Sequential(
            conv_gn_gelu(in_ch, mid, 3, 1),
            nn.Dropout2d(spatial_dropout) if spatial_dropout > 0.0 else nn.Identity(),
            nn.Conv2d(mid, out_ch, 1, bias=False),
            nn.GroupNorm(8, out_ch),
        )
        nn.init.zeros_(self.proj[2].weight)
        self.scale = nn.Parameter(torch.tensor(0.15))

    def forward(self, d_feat: torch.Tensor, dual_geo: torch.Tensor) -> torch.Tensor:
        g_ds = F.adaptive_avg_pool2d(dual_geo.float(), d_feat.shape[-2:]).to(d_feat.dtype)
        return d_feat + self.scale.to(d_feat.dtype) * self.proj(g_ds)


class MultiClassDBSIModule(nn.Module):
    """Canopy thickness & occupancy inversion head scaled for tall urban and regional trees."""

    def __init__(self, stage1_dim: int = 64, geo_channels: int = 13, h_cap: float = 25.0) -> None:
        super().__init__()
        self.h_cap = float(h_cap)
        self.stem_hi = nn.Sequential(conv_gn_gelu(3 + geo_channels, 32, 3, 2), conv_gn_gelu(32, 48, 3, 2))
        self.fuse = nn.Sequential(conv_gn_gelu(48 + 2 * stage1_dim, 96, 3, 1), conv_gn_gelu(96, 64, 3, 1))
        self.thickness_head = nn.Conv2d(64, 1, 1)
        self.occupancy_head = nn.Conv2d(64, 1, 1)
        nn.init.normal_(self.thickness_head.weight, std=0.01)
        nn.init.constant_(self.thickness_head.bias, -3.0)
        nn.init.normal_(self.occupancy_head.weight, std=0.01)
        nn.init.constant_(self.occupancy_head.bias, -2.0)

    def forward(
        self,
        rgb: torch.Tensor,
        g13_obs: torch.Tensor,
        f1_rgb: torch.Tensor,
        f1_geo: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hi = self.stem_hi(torch.cat([rgb, g13_obs], dim=1))
        feat = self.fuse(torch.cat([hi, f1_rgb, f1_geo], dim=1))
        sz = rgb.shape[-2:]
        v = valid.float()
        h_canopy = F.softplus(resize_bilinear(self.thickness_head(feat), sz)).clamp(max=self.h_cap) * v
        u_logit = resize_bilinear(self.occupancy_head(feat), sz)
        u_canopy = torch.sigmoid(u_logit) * v
        return h_canopy.to(rgb.dtype), u_canopy.to(rgb.dtype), u_logit


class DualSurfaceStripBridge(nn.Module):
    """Anisotropic strip bridge conditioned on both observed and bare-surface BWP."""

    def __init__(self, dim: int = 512, mid_dim: int = 128) -> None:
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(dim, mid_dim, 1, bias=False), nn.GroupNorm(8, mid_dim), nn.GELU())
        self.dw_h = nn.Conv2d(mid_dim, mid_dim, (1, 7), padding=(0, 3), groups=mid_dim, bias=False)
        self.dw_v = nn.Conv2d(mid_dim, mid_dim, (7, 1), padding=(3, 0), groups=mid_dim, bias=False)
        self.dw_d = nn.Conv2d(mid_dim, mid_dim, 3, padding=2, dilation=2, groups=mid_dim, bias=False)
        self.mix = nn.Sequential(nn.GroupNorm(8, mid_dim), nn.GELU(), nn.Conv2d(mid_dim, dim, 1))
        nn.init.normal_(self.mix[-1].weight, std=0.004)
        nn.init.zeros_(self.mix[-1].bias)

        self.gate = nn.Sequential(
            nn.Conv2d(mid_dim + 4, 32, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -2.0)

    def forward(
        self,
        f_fpn: torch.Tensor,
        u_canopy: torch.Tensor,
        coarse_margin: torch.Tensor,
        obs_bwp: torch.Tensor,
        bare_bwp: torch.Tensor,
    ) -> torch.Tensor:
        sz = f_fpn.shape[-2:]
        h = self.reduce(f_fpn)
        delta = self.mix(self.dw_h(h) + self.dw_v(h) + self.dw_d(h))
        prob = torch.sigmoid(coarse_margin.detach().float())
        uncert = (1.0 - (2.0 * prob - 1.0).abs()).to(h.dtype)
        u_ds = F.adaptive_avg_pool2d(u_canopy.detach().float(), sz).to(h.dtype)
        ob_ds = F.adaptive_avg_pool2d(obs_bwp.detach().float(), sz).to(h.dtype)
        bb_ds = F.adaptive_avg_pool2d(bare_bwp.detach().float(), sz).to(h.dtype)
        g = torch.sigmoid(self.gate(torch.cat([h, u_ds, uncert, ob_ds, bb_ds], dim=1)))
        return (f_fpn + g * delta).to(f_fpn.dtype)


class MultiClassRimReassembly(nn.Module):
    """Half-resolution bounded sub-pixel feature reassembly guided by dual-surface cues."""

    def __init__(self, fpn_dim: int = 512, guide_channels: int = 10) -> None:
        super().__init__()
        self.low = conv_gn_gelu(fpn_dim, 64, 1)
        self.high = nn.Sequential(conv_gn_gelu(guide_channels, 32, 3), conv_gn_gelu(32, 32, 3))
        self.join = conv_gn_gelu(96, 64, 3)
        self.offset_head = nn.Conv2d(64, 2, 1)
        self.gate_head = nn.Conv2d(64, 1, 1)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -1.0)

    def forward(
        self,
        f_br: torch.Tensor,
        x_rgb: torch.Tensor,
        z_norm: torch.Tensor,
        valid: torch.Tensor,
        extra_guide: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        half_hw = (x_rgb.shape[-2] // 2, x_rgb.shape[-1] // 2)
        guide = self.high(F.avg_pool2d(torch.cat([x_rgb, z_norm, valid, extra_guide], dim=1), 2))
        ctx = self.join(torch.cat((resize_bilinear(self.low(f_br), half_hw).to(guide.dtype), guide), dim=1))
        offset = 0.5 * self.offset_head(ctx).float().tanh()

        yy = (torch.arange(half_hw[0], device=f_br.device, dtype=torch.float32) + 0.5) * 2.0 / half_hw[0] - 1.0
        xx = (torch.arange(half_hw[1], device=f_br.device, dtype=torch.float32) + 0.5) * 2.0 / half_hw[1] - 1.0
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(len(f_br), -1, -1, -1)
        scale = offset.new_tensor([2.0 / f_br.shape[-1], 2.0 / f_br.shape[-2]]).view(1, 2, 1, 1)
        moved = grid + (offset * scale).permute(0, 2, 3, 1)

        sampled = F.grid_sample(f_br.float(), moved, padding_mode="border", align_corners=False)
        reference = resize_bilinear(f_br, half_hw)
        conf = self.gate_head(ctx).float().sigmoid()
        return (reference + conf * (sampled - reference)).to(f_br.dtype), reference.to(f_br.dtype)


class FullResEdgeRefiner(nn.Module):
    """Lightweight full-resolution geomorphic edge refiner for multi-class aerial benchmarks."""

    def __init__(self, num_classes: int, aux_channels: int = 10, mid_dim: int = 40) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(num_classes + aux_channels, mid_dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, 3, padding=1, groups=mid_dim, bias=False),
            nn.Conv2d(mid_dim, mid_dim, 1, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, 3, padding=2, dilation=2, groups=mid_dim, bias=False),
            nn.Conv2d(mid_dim, mid_dim, 1, bias=False),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, num_classes, 1),
        )
        nn.init.normal_(self.net[-1].weight, std=0.002)
        nn.init.zeros_(self.net[-1].bias)
        self.res_scale = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        logits_base: torch.Tensor,
        x_rgb: torch.Tensor,
        z_norm: torch.Tensor,
        g13_obs: torch.Tensor,
        g13_bare: torch.Tensor,
        h_canopy: torch.Tensor,
        u_canopy: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        vf = valid.float()
        probs = logits_base.float().softmax(dim=1)
        inp = torch.cat(
            [
                probs,
                x_rgb.float(),
                z_norm.float(),
                g13_obs[:, 3:4].float(),
                g13_obs[:, 10:11].float(),
                g13_bare[:, 10:11].float(),
                h_canopy.float() / 10.0,
                u_canopy.float(),
                vf,
            ],
            dim=1,
        ).to(x_rgb.dtype)
        return logits_base.float() + self.net(inp).float() * self.res_scale.float() * vf


class PhysInvDiffFormerMultiClass(nn.Module):
    """Multi-class PhysInv-DiffFormer calibrated for ISPRS Potsdam (0.10 m) and IGN FLAIR-1 (0.20 m)."""

    def __init__(
        self,
        num_classes: int = 6,
        pixel_size_m: float = 0.10,
        h_cap: float = 25.0,
        built_class: int = 1,
        canopy_classes: Tuple[int, ...] = (3,),
        adapter_dropout: float = 0.0,
        mit_b2_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.built_class = int(built_class)
        self.canopy_classes = tuple(int(c) for c in canopy_classes)

        self.encoder = DualMiTB2Encoder(drop_path_rate=0.1)
        if mit_b2_path is not None:
            self.encoder.load_imagenet_mit_b2(mit_b2_path)

        self.geomorphic_op = GeomorphicOperator(pixel_size_m=pixel_size_m)
        self.geo_stem = GeomorphicResidualStem(in_channels=GeomorphicOperator.OUT_CHANNELS)
        self.dbsi = MultiClassDBSIModule(stage1_dim=STAGE_DIMS[0], geo_channels=GeomorphicOperator.OUT_CHANNELS, h_cap=h_cap)

        self.dual_adapters = nn.ModuleList([
            DualSurfaceStageAdapter(28, c, spatial_dropout=adapter_dropout) for c in STAGE_DIMS[1:]
        ])
        self.frms = nn.ModuleList([GlobalCrossModalFRM(c) for c in STAGE_DIMS])
        self.global_ffms = nn.ModuleList([GlobalCrossModalFFM(c, h) for c, h in zip(STAGE_DIMS, STAGE_HEADS)])
        self.interval_ffms = nn.ModuleList([IntervalAttentionFusion(c) for c in STAGE_DIMS])
        self.interval_gamma = nn.Parameter(torch.full((4,), 0.12))

        self.fpn_decoder = AllMLPFPN(in_channels=STAGE_DIMS, embed_dim=512, num_classes=num_classes)
        self.strip_bridge = DualSurfaceStripBridge(dim=512, mid_dim=128)
        self.rim_reassembly = MultiClassRimReassembly(fpn_dim=512, guide_channels=10)
        self.edge_refiner = FullResEdgeRefiner(num_classes=num_classes, aux_channels=10, mid_dim=40)

        # Training-only auxiliary heads
        self.aux_heads: Optional[nn.ModuleList] = nn.ModuleList([nn.Conv2d(c, num_classes, 1) for c in STAGE_DIMS])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def prune_for_deployment(self) -> Dict[str, int]:
        before = sum(p.numel() for p in self.parameters())
        self.aux_heads = None
        after = sum(p.numel() for p in self.parameters())
        return {"params_before": before, "params_after": after, "params_pruned": before - after}

    def _built_canopy_margin(self, logits: torch.Tensor) -> torch.Tensor:
        bld = logits[:, self.built_class : self.built_class + 1].float()
        if len(self.canopy_classes) == 1:
            can = logits[:, self.canopy_classes[0] : self.canopy_classes[0] + 1].float()
        else:
            can = torch.logsumexp(logits[:, list(self.canopy_classes)].float(), dim=1, keepdim=True)
        return (bld - can).to(logits.dtype)

    def forward(
        self,
        rgb: torch.Tensor,
        z_obs: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        if valid is None:
            valid = torch.ones_like(z_obs)
        vf = valid.float()
        x_rgb = ((rgb - self.mean) / self.std) * valid
        z_clean = torch.nan_to_num(z_obs.float(), nan=0.0) * vf
        z_norm = (z_clean / 10.0).to(z_obs.dtype)
        z_obs_nan = torch.where(valid > 0.5, z_clean, torch.full_like(z_clean, float("nan")))

        # Stage 1 + Geomorphic encoding + DBSI
        g13_obs = self.geomorphic_op(z_obs, valid)
        r = self.encoder.rgb.forward_stage(x_rgb, stage=1)
        d = self.encoder.geo.forward_stage(z_norm.repeat(1, 3, 1, 1), stage=1)
        d, _ = self.geo_stem.inject_stage1(d, g13_obs)

        h_canopy, u_canopy, u_logit = self.dbsi(rgb, g13_obs, r, d, valid)
        z_bare = (z_clean - h_canopy.float()).clamp_min(0.0) * vf
        g13_bare = self.geomorphic_op(z_bare.to(z_obs.dtype), valid)
        dual_geo = torch.cat([g13_obs.float(), g13_bare.float(), h_canopy.float() / 10.0, u_canopy.float()], dim=1)

        # Stages 1..4 with dual-surface adapters & hybrid global-interval fusion
        fused_stages: List[torch.Tensor] = []
        for s in range(4):
            if s > 0:
                r = self.encoder.rgb.forward_stage(r, stage=s + 1)
                d = self.encoder.geo.forward_stage(d, stage=s + 1)
                d = self.dual_adapters[s - 1](d, dual_geo)
            r, d = self.frms[s](r, d)
            f_glob = self.global_ffms[s](r, d)
            f_int = self.interval_ffms[s](r, d, z_obs_nan, h_canopy)
            fused_stages.append(f_glob + self.interval_gamma[s].to(f_glob.dtype) * f_int)

        # Geometry-preserving decoding + full-resolution geomorphic edge refinement
        f_fpn = self.fpn_decoder.dropout(self.fpn_decoder.aggregate(fused_stages))
        coarse_margin = self._built_canopy_margin(self.fpn_decoder.predict(f_fpn))
        obs_bwp, bare_bwp = g13_obs[:, 10:11], g13_bare[:, 10:11]
        f_br = self.strip_bridge(f_fpn, u_canopy, coarse_margin, obs_bwp, bare_bwp)
        coarse_logits = self.fpn_decoder.predict(f_br)

        extra_hi = torch.cat(
            [(z_bare / 10.0).to(z_obs.dtype), (h_canopy / 10.0).to(z_obs.dtype), u_canopy, obs_bwp, bare_bwp],
            dim=1,
        )
        f_out, f_ref = self.rim_reassembly(f_br, x_rgb, z_norm, valid.to(z_obs.dtype), extra_hi)
        out_size = rgb.shape[-2:]
        logits_base = self.fpn_decoder.refine_logits(coarse_logits, f_out, f_ref, out_size=out_size)
        logits = self.edge_refiner(logits_base, x_rgb, z_norm, g13_obs, g13_bare, h_canopy, u_canopy, valid)

        outputs: Dict[str, object] = {
            "logits": logits,
            "h_canopy": h_canopy,
            "u_canopy": u_canopy,
            "u_logit": u_logit,
            "z_bare": z_bare,
        }
        if self.aux_heads is not None and self.training:
            outputs["aux_logits"] = [resize_bilinear(head(f), out_size) for head, f in zip(self.aux_heads, fused_stages)]
        return outputs
