"""Resolution-calibrated geomorphic encoding (Section III-B, Eqs. (2)-(5))."""
from __future__ import annotations

import math
from typing import List, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .common import conv_gn_gelu


def masked_box_mean(x: torch.Tensor, valid: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Separable mask-normalized box average over valid pixels (Eq. (3))."""
    pad = kernel_size // 2
    xv = x * valid
    num = F.avg_pool2d(xv, kernel_size=(1, kernel_size), stride=1, padding=(0, pad), count_include_pad=False)
    num = F.avg_pool2d(num, kernel_size=(kernel_size, 1), stride=1, padding=(pad, 0), count_include_pad=False)
    den = F.avg_pool2d(valid, kernel_size=(1, kernel_size), stride=1, padding=(0, pad), count_include_pad=False)
    den = F.avg_pool2d(den, kernel_size=(kernel_size, 1), stride=1, padding=(pad, 0), count_include_pad=False)
    return num / den.clamp_min(1e-4)


def plane_detrend(z: torch.Tensor, valid: torch.Tensor, damping: float = 1e-3) -> torch.Tensor:
    """Closed-form ridge-regularized plane detrending over valid pixels (Eq. (2))."""
    b, _, h, w = z.shape
    device = z.device
    zf = z.float()
    vf = valid.float()

    yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32).view(1, 1, h, 1).expand(b, 1, h, w)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32).view(1, 1, 1, w).expand(b, 1, h, w)

    s_xx = (vf * xx * xx).sum(dim=(2, 3))
    s_yy = (vf * yy * yy).sum(dim=(2, 3))
    s_xy = (vf * xx * yy).sum(dim=(2, 3))
    s_x = (vf * xx).sum(dim=(2, 3))
    s_y = (vf * yy).sum(dim=(2, 3))
    s_1 = vf.sum(dim=(2, 3)).clamp_min(1.0)

    r_x = (vf * xx * zf).sum(dim=(2, 3))
    r_y = (vf * yy * zf).sum(dim=(2, 3))
    r_1 = (vf * zf).sum(dim=(2, 3))

    eye = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0) * float(damping)
    row0 = torch.stack([s_xx[:, 0], s_xy[:, 0], s_x[:, 0]], dim=-1)
    row1 = torch.stack([s_xy[:, 0], s_yy[:, 0], s_y[:, 0]], dim=-1)
    row2 = torch.stack([s_x[:, 0], s_y[:, 0], s_1[:, 0]], dim=-1)
    gram = torch.stack([row0, row1, row2], dim=1) + eye
    rhs = torch.stack([r_x[:, 0], r_y[:, 0], r_1[:, 0]], dim=-1).unsqueeze(-1)

    coef = torch.linalg.solve(gram, rhs).squeeze(-1)
    plane = coef[:, 0].view(b, 1, 1, 1) * xx + coef[:, 1].view(b, 1, 1, 1) * yy + coef[:, 2].view(b, 1, 1, 1)
    return (zf - plane) * vf


def bilateral_wall_prominence(
    z_det: torch.Tensor,
    valid: torch.Tensor,
    offsets_m: Tuple[float, ...] = (1.2, 2.4, 4.0),
    pixel_size_m: float = 0.10,
    tau: float = 0.35,
) -> torch.Tensor:
    """Four-axis bilateral wall prominence (BWP) at metric offsets (Eqs. (4)-(5)).

    Probes opposing elevation drops along {0, 45, 90, 135} degrees and aggregates
    via smooth maximum with temperature `tau`. Yields <= 0 on planar slopes and > 0
    along intact standing wall crests regardless of strike azimuth.
    """
    zf = z_det.float()
    vf = valid.float()
    fill = masked_box_mean(zf, vf, 5)
    z_clean = torch.where(vf > 0.5, zf, fill)

    radii = tuple(max(2, int(round(d / pixel_size_m))) for d in offsets_m)
    outs: List[torch.Tensor] = []
    for r in radii:
        ks = max(3, (r // 4) | 1)
        zs = masked_box_mean(z_clean, vf, ks) if ks > 3 else z_clean
        zp = F.pad(zs, (r, r, r, r), mode="replicate")
        _, _, h, w = zs.shape
        d_diag = max(1, int(round(r * math.sqrt(0.5))))

        # 0 deg (horizontal), 90 deg (vertical), 45 deg, and 135 deg axes
        ax0 = torch.minimum(zs - zp[:, :, r : r + h, 2 * r : 2 * r + w], zs - zp[:, :, r : r + h, 0:w])
        ax90 = torch.minimum(zs - zp[:, :, 2 * r : 2 * r + h, r : r + w], zs - zp[:, :, 0:h, r : r + w])
        o1, o2 = r + d_diag, r - d_diag
        ax45 = torch.minimum(zs - zp[:, :, o1 : o1 + h, o1 : o1 + w], zs - zp[:, :, o2 : o2 + h, o2 : o2 + w])
        ax135 = torch.minimum(zs - zp[:, :, o1 : o1 + h, o2 : o2 + w], zs - zp[:, :, o2 : o2 + h, o1 : o1 + w])

        stacked = torch.stack([ax0, ax90, ax45, ax135], dim=1)
        bwp = tau * torch.logsumexp(stacked / tau, dim=1) - tau * math.log(4.0)
        outs.append((bwp / 2.0).clamp(-3.0, 3.0) * vf)

    return torch.cat(outs, dim=1)


class GeomorphicOperator(nn.Module):
    """Parameter-free, differentiable, resolution-calibrated geomorphic operator G_{Delta s}(Z, V).

    Produces a 13-channel metric terrain descriptor G_13(Z):
      [0]     : Z_det (plane-detrended elevation)
      [1..3]  : Multi-scale TPI (K = {19, 51, 111} px)
      [4..6]  : Resolution-calibrated unit surface normal (n_x, n_y, n_z)
      [7]     : Local elevation roughness (9x9)
      [8]     : Local mean-difference curvature (5x5)
      [9..11] : Three-scale four-axis BWP (D = {1.2, 2.4, 4.0} m; ch[10] = 2.4 m BWP)
      [12]    : Validity mask V
    """

    OUT_CHANNELS: int = 13

    def __init__(
        self,
        pixel_size_m: float = 0.10,
        tpi_kernels: Tuple[int, int, int] = (19, 51, 111),
        bwp_offsets_m: Tuple[float, float, float] = (1.2, 2.4, 4.0),
        bwp_temperature: float = 0.35,
        ridge_damping: float = 1e-3,
    ) -> None:
        super().__init__()
        self.pixel_size_m = float(pixel_size_m)
        self.tpi_kernels = tuple(int(k) for k in tpi_kernels)
        self.bwp_offsets_m = tuple(float(d) for d in bwp_offsets_m)
        self.bwp_temperature = float(bwp_temperature)
        self.ridge_damping = float(ridge_damping)

        kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]]) / (32.0 * self.pixel_size_m)
        ky = kx.t().contiguous()
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def forward(self, z: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        orig_dtype = z.dtype
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            vf = valid.float()
            zf = torch.nan_to_num(z.float(), nan=0.0, posinf=0.0, neginf=0.0) * vf

            # 1) Ridge-regularized plane detrending (Eq. (2))
            z_det = plane_detrend(zf, vf, damping=self.ridge_damping)

            # 2) Multi-scale mask-normalized TPI (Eq. (3))
            k1, k2, k3 = self.tpi_kernels
            tpi1 = ((z_det - masked_box_mean(z_det, vf, k1)) / 1.5).clamp(-4.0, 4.0) * vf
            tpi2 = ((z_det - masked_box_mean(z_det, vf, k2)) / 2.5).clamp(-4.0, 4.0) * vf
            tpi3 = ((z_det - masked_box_mean(z_det, vf, k3)) / 4.0).clamp(-4.0, 4.0) * vf

            # 3) GSD-calibrated Scharr slopes and unit surface normals
            z_fill = torch.where(vf > 0.5, zf, masked_box_mean(zf, vf, 5))
            zp = F.pad(z_fill, (1, 1, 1, 1), mode="replicate")
            gx = F.conv2d(zp, self.kx)
            gy = F.conv2d(zp, self.ky)
            inv_norm = torch.rsqrt(gx * gx + gy * gy + 1.0)
            nx, ny, nz = (-gx * inv_norm) * vf, (-gy * inv_norm) * vf, inv_norm * vf

            # 4) Local roughness (9x9) and mean-difference curvature (5x5)
            m9 = masked_box_mean(z_det, vf, 9)
            m9_sq = masked_box_mean(z_det * z_det, vf, 9)
            rough = (torch.sqrt((m9_sq - m9 * m9).clamp_min(1e-6)) / 0.5).clamp(0.0, 4.0) * vf
            curv = ((z_det - masked_box_mean(z_det, vf, 5)) / 0.5).clamp(-4.0, 4.0) * vf

            # 5) Four-axis bilateral wall prominence (Eqs. (4)-(5))
            bwp = bilateral_wall_prominence(
                z_det, vf, offsets_m=self.bwp_offsets_m, pixel_size_m=self.pixel_size_m, tau=self.bwp_temperature
            )

            z_det_norm = (z_det / 3.0).clamp(-4.0, 4.0) * vf
            out = torch.cat([z_det_norm, tpi1, tpi2, tpi3, nx, ny, nz, rough, curv, bwp, vf], dim=1)
        return out.to(orig_dtype)


class GeomorphicResidualStem(nn.Module):
    """Lightweight geomorphic residual stems injecting G_13(Z_obs) into Stages 1 and 2."""

    def __init__(self, in_channels: int = 13) -> None:
        super().__init__()
        self.stage1_net = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=4, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            conv_gn_gelu(64, 64, 3, 1),
            nn.Conv2d(64, 64, 1),
        )
        nn.init.normal_(self.stage1_net[-1].weight, std=0.005)
        nn.init.zeros_(self.stage1_net[-1].bias)
        self.stage1_scale = nn.Parameter(torch.tensor(0.08))

        self.stage2_net = nn.Sequential(
            conv_gn_gelu(64, 128, 3, stride=2, padding=1),
            conv_gn_gelu(128, 128, 3, 1),
            nn.Conv2d(128, 128, 1),
        )
        nn.init.normal_(self.stage2_net[-1].weight, std=0.005)
        nn.init.zeros_(self.stage2_net[-1].bias)
        self.stage2_scale = nn.Parameter(torch.tensor(0.05))

    def inject_stage1(self, f1_geo: torch.Tensor, g13_obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Inject geomorphic cues into Stage-1 elevation features and return intermediate tensor."""
        g_s1 = self.stage1_net(g13_obs)
        return f1_geo + self.stage1_scale.tanh() * g_s1, g_s1

    def inject_stage2(self, f2_geo: torch.Tensor, g_s1: torch.Tensor) -> torch.Tensor:
        """Inject downsampled geomorphic cues into Stage-2 elevation features."""
        return f2_geo + self.stage2_scale.tanh() * self.stage2_net(g_s1)
