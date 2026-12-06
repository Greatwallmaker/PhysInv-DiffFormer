"""Geometry-preserving decoder: All-MLP FPN, Anisotropic StripWall Bridge, and Rim Reassembly (Section III-E)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .common import STAGE_DIMS, _conv_gn_gelu, _proj_gn_gelu, _resize


class TokenLinearProj(nn.Module):
    """SegFormer 风格逐位置线性投影: [B, C, H, W] -> [B, HW, embed_dim]。"""

    def __init__(self, input_dim: int, embed_dim: int = 512) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(2).transpose(1, 2))


class AllMLPDecoderHead(nn.Module):
    """All-MLP 多尺度特征金字塔解码头（对应 Fig. 2 `All-MLP FPN`）。

    将四个融合阶段特征 F4(512), F3(320), F2(128), F1(64) 分别线性映射至 512 维，
    统一双线性上采样至 stride-4 (64x64) 后按 [c4, c3, c2, c1] 顺序拼接成 2048 维，
    再由 1x1 卷积融合为共享解码特征 fused [B, 512, 64, 64]。
    """

    def __init__(
        self,
        in_channels: Tuple[int, int, int, int] = STAGE_DIMS,
        num_classes: int = 2,
        embed_dim: int = 512,
        dropout_ratio: float = 0.1,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = in_channels
        self.embed_dim = embed_dim
        self.linear_c4 = TokenLinearProj(c4, embed_dim)
        self.linear_c3 = TokenLinearProj(c3, embed_dim)
        self.linear_c2 = TokenLinearProj(c2, embed_dim)
        self.linear_c1 = TokenLinearProj(c1, embed_dim)
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, kernel_size=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else None
        self.linear_pred = nn.Conv2d(embed_dim, num_classes, kernel_size=1)


class SharpStripWallBridge(nn.Module):
    """物理门控各向异性条带桥接模块（对应 Fig. 2 `StripWall Bridge`、Fig. 3(d) 左与式 (9)）。

    工作原理:
      在 stride-4 (0.40 m/px) 的 512 维 FPN 特征上:
        1) 1x1 降维 512 -> 128;
        2) 三路并行深度可分离各向异性条带滤波:
             - dw_h: 1x7 (水平 2.8 m 沿墙跨度)
             - dw_v: 7x1 (竖直 2.8 m 跨向跨度)
             - dw_d: 3x3 空洞 dilation=2 (对角与弯曲转角连通性)
        3) 1x1 升维回 512 形成桥接残差 delta;
        4) 物理门控 gate([h_128, u_canopy↓, U_m, BWP_bare_2.4m↓]) -> G_phys ∈ [0, 1]
           其中 U_m = 1 - |2 * p_coarse - 1| 表示粗分割决策边界不确定度，
           且 gate 末层偏置严格初始化为 -1.8 (sigmoid(-1.8) ≈ 0.14)。
           结果: 裸露清晰墙缘保持静默不模糊，仅在“树冠覆盖 + 语义拿不准 + 剥冠后仍存在正墙脊”处精准桥接断口!
    """

    def __init__(self, dim: int = 512, mid: int = 128) -> None:
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(dim, mid, 1, bias=False),
            nn.GroupNorm(8, mid),
            nn.GELU(),
        )
        self.dw_h = nn.Conv2d(mid, mid, (1, 7), padding=(0, 3), groups=mid, bias=False)
        self.dw_v = nn.Conv2d(mid, mid, (7, 1), padding=(3, 0), groups=mid, bias=False)
        self.dw_d = nn.Conv2d(mid, mid, 3, padding=2, dilation=2, groups=mid, bias=False)
        self.mix = nn.Sequential(
            nn.GroupNorm(8, mid),
            nn.GELU(),
            nn.Conv2d(mid, dim, 1),
        )
        nn.init.normal_(self.mix[-1].weight, std=0.005)
        nn.init.zeros_(self.mix[-1].bias)

        self.gate = nn.Sequential(
            nn.Conv2d(mid + 3, 32, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -1.8)

    def forward(
        self,
        fused: torch.Tensor,
        u_canopy: Optional[torch.Tensor],
        coarse_margin: torch.Tensor,
        bare_bwp: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sz = fused.shape[-2:]
        h = self.reduce(fused)
        delta = self.mix(self.dw_h(h) + self.dw_v(h) + self.dw_d(h))

        # 粗分割边界不确定度 U_m ∈ [0, 1]（p=0.5 处最大为 1，p=0 或 1 处为 0）
        prob_c = torch.sigmoid(coarse_margin.detach().float())
        uncert = (1.0 - (2.0 * prob_c - 1.0).abs()).to(h.dtype)

        u_ds = F.adaptive_avg_pool2d(u_canopy.detach().float(), sz).to(h.dtype) if u_canopy is not None else torch.zeros_like(uncert)
        bwp_ds = F.adaptive_avg_pool2d(bare_bwp.detach().float(), sz).to(h.dtype) if bare_bwp is not None else torch.zeros_like(uncert)

        g_phys = torch.sigmoid(self.gate(torch.cat([h, u_ds, uncert, bwp_ds], dim=1)))
        return (fused + g_phys * delta).to(fused.dtype), g_phys


class MaterialReassembly(nn.Module):
    """基础亚像素特征重装配模块（半分辨率 H/2 x W/2 有界 ±0.5 粗网格 grid_sample 输运）。"""

    def __init__(self, fpn_dim: int = 512) -> None:
        super().__init__()
        self.low = _conv_gn_gelu(fpn_dim, 32, 1)
        self.high = nn.Sequential(_conv_gn_gelu(5, 32, 3), _conv_gn_gelu(32, 32, 3))
        self.join = _conv_gn_gelu(64, 32, 3)
        self.material = nn.Conv2d(32, 1, 1)
        self.offset = nn.Conv2d(32, 2, 1)
        self.gate = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.agreement_enabled = False
        self.endpoint_check = False

    def forward(
        self,
        x: torch.Tensor,
        rgb: torch.Tensor,
        z_norm: torch.Tensor,
        valid: torch.Tensor,
        coarse_margin: torch.Tensor,
        enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        size = (rgb.shape[-2] // 2, rgb.shape[-1] // 2)
        guide = self.high(F.avg_pool2d(torch.cat((rgb, z_norm, valid), dim=1), 2))
        context = self.join(torch.cat((_resize(self.low(x), size).to(guide.dtype), guide), dim=1))
        material = self.material(context).float()
        offset = 0.5 * self.offset(context).float().tanh()

        yy = (torch.arange(size[0], device=x.device, dtype=torch.float32) + 0.5) * 2.0 / size[0] - 1.0
        xx = (torch.arange(size[1], device=x.device, dtype=torch.float32) + 0.5) * 2.0 / size[1] - 1.0
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(len(x), -1, -1, -1)
        scale = offset.new_tensor([2.0 / x.shape[-1], 2.0 / x.shape[-2]]).view(1, 2, 1, 1)
        moved = grid + (offset * scale).permute(0, 2, 3, 1)

        sampled = F.grid_sample(x.float(), moved, padding_mode="border", align_corners=False)
        reference = _resize(x, size)
        confidence = self.gate(context).float().sigmoid()
        output = reference + confidence * (sampled - reference) if enabled else reference
        return output.to(x.dtype), material, {"offset": offset, "acceptance": confidence, "reference": reference.to(x.dtype)}


class BareGuidedMaterialReassembly(MaterialReassembly):
    """裸地表引导有界亚像素边缘重装配（对应 Fig. 2 `Rim Snap (Up2x)`、Fig. 3(d) 右与式 (10)）。

    在半分辨率 (128x128) 上将基础 5 通道引导 [x_rgb(3), z_norm(1), valid(1)]
    扩展为 8 通道裸地表物理引导（追加 [z_bare/10, u_canopy, BWP_bare_2.4m]），
    预测严格受限于 [-0.5, +0.5] stride-4 粗网格单元内的二维亚像素位移 Δ = 0.5 * tanh(·)
    和空间置信门控 g_r = sigmoid(·)，通过可微双线性重采样把粗糙边缘精准吸附到剥冠裸墙棱线上:
        F_out(p) = F_up(p) + g_r(p) * (S(F_up, p + Δ(p)) - F_up(p))
    约束 |Δ|_∞ <= 0.5 粗单元（0.10m 下即 ±0.20m）从根本上防止了拓扑折叠。
    """

    def __init__(self, fpn_dim: int = 512, extra_ch: int = 3) -> None:
        super().__init__(fpn_dim=fpn_dim)
        self.extra_ch = extra_ch
        if extra_ch > 0:
            old_conv = self.high[0][0]
            new_conv = nn.Conv2d(5 + extra_ch, 32, kernel_size=3, padding=1, bias=False)
            with torch.no_grad():
                new_conv.weight[:, :5].copy_(old_conv.weight)
                nn.init.normal_(new_conv.weight[:, 5:], std=0.005)
            self.high[0][0] = new_conv

    def forward_bare(
        self,
        x: torch.Tensor,
        rgb: torch.Tensor,
        z_norm: torch.Tensor,
        valid: torch.Tensor,
        extra_guide: Optional[torch.Tensor],
        coarse_margin: torch.Tensor,
        enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        size = (rgb.shape[-2] // 2, rgb.shape[-1] // 2)
        parts = [rgb, z_norm, valid]
        if extra_guide is not None and self.extra_ch > 0:
            parts.append(extra_guide)
        guide_in = F.avg_pool2d(torch.cat(parts, dim=1), 2)          # [B, 8, H/2, W/2]
        guide = self.high(guide_in)
        context = self.join(torch.cat((_resize(self.low(x), size).to(guide.dtype), guide), dim=1))
        material = self.material(context).float()
        offset = 0.5 * self.offset(context).float().tanh()           # [B, 2, H/2, W/2] ∈ [-0.5, +0.5]

        yy = (torch.arange(size[0], device=x.device, dtype=torch.float32) + 0.5) * 2.0 / size[0] - 1.0
        xx = (torch.arange(size[1], device=x.device, dtype=torch.float32) + 0.5) * 2.0 / size[1] - 1.0
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(len(x), -1, -1, -1)
        scale = offset.new_tensor([2.0 / x.shape[-1], 2.0 / x.shape[-2]]).view(1, 2, 1, 1)
        moved = grid + (offset * scale).permute(0, 2, 3, 1)

        sampled = F.grid_sample(x.float(), moved, padding_mode="border", align_corners=False)
        reference = _resize(x, size)
        confidence = self.gate(context).float().sigmoid()            # g_r ∈ [0, 1]
        output = reference + confidence * (sampled - reference) if enabled else reference
        trace = {"offset": offset, "acceptance": confidence, "reference": reference.to(x.dtype)}
        return output.to(x.dtype), material, context, trace
