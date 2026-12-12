"""PhysInv-DiffFormer: Differentiable Bare-Surface Physical Inversion (Section III)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch import nn

from .common import STAGE_DIMS, install_paired_drop_path, resize_bilinear
from .dbsi import DBSIModule
from .decoder import AllMLPFPN, AnisotropicStripBridge, AuxiliaryTSDFHead, BoundedRimReassembly
from .dscf import DSCFBlock
from .encoder import DualMiTB2Encoder
from .geomorphic import GeomorphicOperator, GeomorphicResidualStem


class PhysInvDiffFormer(nn.Module):
    """Full PhysInv-DiffFormer architecture for differentiable bare-surface physical inversion.

    Forward dataflow:
      1. Resolution-Calibrated Geomorphic Encoding (GeomorphicOperator + GeomorphicResidualStem)
      2. Differentiable Bare-Surface Inversion (DBSIModule) after Stage 1 -> Z_bare, G_13^bare
      3. Four-Stage Dual-Surface Co-Fusion (DSCF-1..DSCF-4)
      4. Geometry-Preserving Decoding (AllMLPFPN + AnisotropicStripBridge + BoundedRimReassembly)

    All training-only auxiliary heads can be discarded before deployment via `prune_for_deployment()`.
    """

    def __init__(
        self,
        num_classes: int = 2,
        pixel_size_m: float = 0.10,
        h_cap: float = 4.0,
        nuisance_rank: int = 4,
        mit_b2_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.pixel_size_m = float(pixel_size_m)

        # Dual-stream MiT-B2 encoders with paired stochastic depth for Siamese training
        self.encoder = DualMiTB2Encoder(drop_path_rate=0.1)
        if mit_b2_path is not None:
            self.encoder.load_imagenet_mit_b2(mit_b2_path)
        install_paired_drop_path(self.encoder)

        # Section III-B: Parameter-free geomorphic operator & early-stage residual stems
        self.geomorphic_op = GeomorphicOperator(pixel_size_m=pixel_size_m)
        self.geo_stem = GeomorphicResidualStem(in_channels=GeomorphicOperator.OUT_CHANNELS)

        # Section III-C: Differentiable Bare-Surface Inversion (DBSI)
        self.dbsi = DBSIModule(stage1_dim=STAGE_DIMS[0], geo_channels=GeomorphicOperator.OUT_CHANNELS, h_cap=h_cap)

        # Section III-D: Four-stage Dual-Surface Co-Fusion (DSCF-1..DSCF-4)
        self.dscf = nn.ModuleList([
            DSCFBlock(channels=c, rank=nuisance_rank, protect_material=(stage_idx >= 2))
            for stage_idx, c in enumerate(STAGE_DIMS)
        ])

        # Section III-E: Geometry-preserving decoder
        self.fpn_decoder = AllMLPFPN(in_channels=STAGE_DIMS, embed_dim=512, num_classes=num_classes)
        self.strip_bridge = AnisotropicStripBridge(dim=512, mid_dim=128)
        self.rim_reassembly = BoundedRimReassembly(fpn_dim=512, guide_channels=8)

        # Training-only auxiliary heads (discarded during inference via prune_for_deployment)
        self.tsdf_head: Optional[AuxiliaryTSDFHead] = AuxiliaryTSDFHead(in_channels=512)
        self.aux_heads: Optional[nn.ModuleList] = nn.ModuleList([nn.Conv2d(c, num_classes, 1) for c in STAGE_DIMS])
        self.core_head: Optional[nn.Conv2d] = nn.Conv2d(512, 1, 1)

        # ImageNet RGB normalization buffers (input rgb expected in [0, 1])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def prune_for_deployment(self) -> Dict[str, int]:
        """Discard all training-only auxiliary branches so inference incurs zero extra overhead."""
        before = sum(p.numel() for p in self.parameters())
        self.tsdf_head = None
        self.aux_heads = None
        self.core_head = None
        for block in self.dscf:
            block.nuisance_suppression.prune_for_deployment()
        after = sum(p.numel() for p in self.parameters())
        return {"params_before": before, "params_after": after, "params_pruned": before - after}

    def load_checkpoint(self, ckpt_path: str | Path, strict: bool = True) -> Dict[str, List[str]]:
        """Load trained checkpoint weights."""
        ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))
        result = self.load_state_dict(state, strict=strict)
        return {"missing_keys": list(result.missing_keys), "unexpected_keys": list(result.unexpected_keys)}

    @staticmethod
    def _foreground_margin(logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[1] == 2:
            return logits[:, 1:2] - logits[:, 0:1]
        top2 = logits.topk(2, dim=1).values
        return top2[:, 0:1] - top2[:, 1:2]

    def forward(
        self,
        rgb: torch.Tensor,
        z_obs: torch.Tensor,
        valid: torch.Tensor,
    ) -> Dict[str, object]:
        """Forward pass from co-registered RGB [0, 1], observed DSM (meters), and validity mask {0, 1}."""
        valid_f = valid.float()
        x_rgb = ((rgb - self.mean) / self.std) * valid
        z_clean = torch.nan_to_num(z_obs.float(), nan=0.0) * valid_f
        z_norm = (z_clean / 10.0).to(z_obs.dtype)
        z_obs_nan = torch.where(valid > 0.5, z_clean, torch.full_like(z_clean, float("nan")))

        # 1) Resolution-Calibrated Geomorphic Encoding + Stage-1 Encoding (Section III-B)
        g13_obs = self.geomorphic_op(z_obs, valid)
        r = self.encoder.rgb.forward_stage(x_rgb, stage=1)
        d = self.encoder.geo.forward_stage(z_norm.repeat(1, 3, 1, 1), stage=1)
        d, g_s1 = self.geo_stem.inject_stage1(d, g13_obs)

        # 2) Differentiable Bare-Surface Inversion — DBSI (Section III-C, Eq. (6))
        h_canopy, u_canopy = self.dbsi(rgb, g13_obs, r, d, valid)
        z_bare = self.dbsi.reconstruct_bare_surface(z_clean, h_canopy, valid)
        g13_bare = self.geomorphic_op(z_bare.to(z_obs.dtype), valid)
        bare_bwp_mid = g13_bare[:, 10:11]  # 2.4 m bilateral wall prominence on reconstructed bare surface

        # 3) Four-Stage Dual-Surface Co-Fusion — DSCF-1..DSCF-4 (Section III-D, Eqs. (7)-(8))
        fused_stages: List[torch.Tensor] = []
        stage_obs: List[Dict[str, object]] = []
        for s in range(4):
            if s > 0:
                r = self.encoder.rgb.forward_stage(r, stage=s + 1)
                d = self.encoder.geo.forward_stage(d, stage=s + 1)
                if s == 1:
                    d = self.geo_stem.inject_stage2(d, g_s1)
            f_s, r, d, obs_s = self.dscf[s](r, d, z_obs_nan, h_canopy, u_canopy)
            fused_stages.append(f_s)
            stage_obs.append(obs_s)

        # 4) Geometry-Preserving Decoding (Section III-E, Eqs. (9)-(10))
        f_fpn = self.fpn_decoder.aggregate(fused_stages)
        coarse_pre_margin = self._foreground_margin(self.fpn_decoder.predict(f_fpn))
        f_br, bridge_gate = self.strip_bridge(f_fpn, u_canopy, coarse_pre_margin, bare_bwp_mid)

        f_drop = self.fpn_decoder.dropout(f_br)
        coarse_logits = self.fpn_decoder.predict(f_drop)
        coarse_margin = self._foreground_margin(coarse_logits)

        f_out, support_logits, rim_trace = self.rim_reassembly(
            f_drop,
            x_rgb,
            z_norm,
            valid.to(z_obs.dtype),
            (z_bare / 10.0).to(z_obs.dtype),
            u_canopy,
            bare_bwp_mid,
        )

        out_size = rgb.shape[-2:]
        logits = self.fpn_decoder.refine_logits(coarse_logits, f_out, rim_trace["reference"], out_size=out_size)

        outputs: Dict[str, object] = {
            "logits": logits,
            "margin": self._foreground_margin(logits),
            "h_canopy": h_canopy,
            "u_canopy": u_canopy,
            "z_bare": z_bare,
            "bridge_gate": bridge_gate,
            "rim_offset": rim_trace["offset"],
            "rim_confidence": rim_trace["confidence"],
        }

        # Populate training-only auxiliary predictions when active
        if self.training or self.tsdf_head is not None:
            outputs["coarse_margin"] = coarse_margin
            outputs["support_logits"] = resize_bilinear(support_logits, out_size)
            outputs["stage_observations"] = stage_obs
            if self.tsdf_head is not None:
                outputs["sdf"] = self.tsdf_head(f_out, out_size=out_size)
            if self.aux_heads is not None:
                outputs["aux_logits"] = [resize_bilinear(head(f), out_size) for head, f in zip(self.aux_heads, fused_stages)]
            if self.core_head is not None:
                outputs["core_logits"] = resize_bilinear(self.core_head(f_br), out_size)

        return outputs
