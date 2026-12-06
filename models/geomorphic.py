"""Resolution-calibrated differentiable geomorphic operator and side stem (Section III-B)."""
from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .common import _conv_gn_gelu


def _masked_box_mean(x: torch.Tensor, valid: torch.Tensor, k: int) -> torch.Tensor:
    """O(1) 均摊复杂度的可分离有效域盒式均值滤波（对应式 (3) 中的局部均值项）。

    将二维 k×k 盒式核拆分为 (1×k) + (k×1) 两次池化，在 k=51、111 等大尺度下
    比直接二维卷积快约 10 倍，且分子分母同时按有效掩膜 valid 归一化，杜绝空洞边界污染。
    """
    pad = k // 2
    xv = x * valid
    num = F.avg_pool2d(xv, kernel_size=(1, k), stride=1, padding=(0, pad), count_include_pad=False)
    num = F.avg_pool2d(num, kernel_size=(k, 1), stride=1, padding=(pad, 0), count_include_pad=False)
    den = F.avg_pool2d(valid, kernel_size=(1, k), stride=1, padding=(0, pad), count_include_pad=False)
    den = F.avg_pool2d(den, kernel_size=(k, 1), stride=1, padding=(pad, 0), count_include_pad=False)
    return num / den.clamp_min(1e-4)


def plane_detrend(z: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """闭式岭回归最小二乘平面去趋势（对应论文式 (2)）。

    物理意义:
      山地明长城常修筑在 30°-45° 陡坡上，单块 25.6m 瓦片内山坡落差可达 15-25 m，
      远大于 1.5-2.5 m 的城墙自身相对高度。
      本函数在有效像素 Ω_V 上闭式求解 3×3 正规方程:
          w* = (X_V^T X_V + 1e-3 * I_3)^(-1) X_V^T z_V
          Z_det(p) = (Z(p) - (a*x + b*y + c)) * V(p)
      同时消除了绝对海拔偏移（如 1100 m）与宏观线性山坡，且全程可微、严格在 float32 求解。
    """
    b, _, h, w = z.shape
    device = z.device
    zf = z.float()
    vf = valid.float()

    yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32).view(1, 1, h, 1).expand(b, 1, h, w)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32).view(1, 1, 1, w).expand(b, 1, h, w)

    # 构造 3x3 对称正规矩阵 A = X^T W X 与右端项 rhs = X^T W z
    s_xx = (vf * xx * xx).sum(dim=(2, 3))
    s_yy = (vf * yy * yy).sum(dim=(2, 3))
    s_xy = (vf * xx * yy).sum(dim=(2, 3))
    s_x = (vf * xx).sum(dim=(2, 3))
    s_y = (vf * yy).sum(dim=(2, 3))
    s_1 = vf.sum(dim=(2, 3)).clamp_min(1.0)

    r_x = (vf * xx * zf).sum(dim=(2, 3))
    r_y = (vf * yy * zf).sum(dim=(2, 3))
    r_1 = (vf * zf).sum(dim=(2, 3))

    eye = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0) * 1e-3
    row0 = torch.stack([s_xx[:, 0], s_xy[:, 0], s_x[:, 0]], dim=-1)
    row1 = torch.stack([s_xy[:, 0], s_yy[:, 0], s_y[:, 0]], dim=-1)
    row2 = torch.stack([s_x[:, 0], s_y[:, 0], s_1[:, 0]], dim=-1)
    A = torch.stack([row0, row1, row2], dim=1) + eye                      # [B, 3, 3]
    rhs = torch.stack([r_x[:, 0], r_y[:, 0], r_1[:, 0]], dim=-1).unsqueeze(-1)  # [B, 3, 1]

    coef = torch.linalg.solve(A, rhs).squeeze(-1)                         # [B, 3]
    plane = coef[:, 0].view(b, 1, 1, 1) * xx + coef[:, 1].view(b, 1, 1, 1) * yy + coef[:, 2].view(b, 1, 1, 1)
    return (zf - plane) * vf


def bilateral_prominence(
    z_det: torch.Tensor,
    valid: torch.Tensor,
    radii: Tuple[int, ...] = (12, 24, 40),
    tau: float = 0.35,
) -> torch.Tensor:
    """四轴方向不变双侧墙体凸显度 BWP（对应论文 Fig. 3(a) 与式 (4)-(5)）。

    核心物理直觉（调试时最值得可视化的特征之一）:
      - 完整城墙墙脊: 垂直墙身方向的两侧同时向下跌落 -> min(Z(p)-Z(p+d), Z(p)-Z(p-d)) > 0!
      - 任意角度线性山坡: 一侧比 p 低、另一侧必比 p 高 -> 四个方位轴上的 min 恒 <= 0!
      - 倒塌碎石滩: 无显著双侧立面跌落 -> BWP 接近 0 或为负!
    跨四个方位轴 {0°, 45°, 90°, 135°} 做温度 τ=0.35m 的光滑最大值 (LogSumExp)，
    保证无论长城走向如何弯曲旋转，总有一条轴接近墙体法向并给出高正响应。
    """
    zf = z_det.float()
    vf = valid.float()
    fill = _masked_box_mean(zf, vf, 5)
    z_clean = torch.where(vf > 0.5, zf, fill)

    outs: List[torch.Tensor] = []
    for r in radii:
        # 轻微抗噪平滑，避免孤立树叶尖刺伪造双侧高差
        ks = max(3, (r // 4) | 1)
        zs = _masked_box_mean(z_clean, vf, ks) if ks > 3 else z_clean
        zp = F.pad(zs, (r, r, r, r), mode="replicate")
        _, _, h, w = zs.shape
        d_diag = max(1, int(round(r * 0.7071)))

        axes = []
        # 1) 0° 水平轴: (0, +r) 与 (0, -r)
        dp = zs - zp[:, :, r : r + h, 2 * r : 2 * r + w]
        dm = zs - zp[:, :, r : r + h, 0:w]
        axes.append(torch.minimum(dp, dm))
        # 2) 90° 竖直轴: (+r, 0) 与 (-r, 0)
        dp = zs - zp[:, :, 2 * r : 2 * r + h, r : r + w]
        dm = zs - zp[:, :, 0:h, r : r + w]
        axes.append(torch.minimum(dp, dm))
        # 3) 45° 对角轴: (+d, +d) 与 (-d, -d)
        o1, o2 = r + d_diag, r - d_diag
        dp = zs - zp[:, :, o1 : o1 + h, o1 : o1 + w]
        dm = zs - zp[:, :, o2 : o2 + h, o2 : o2 + w]
        axes.append(torch.minimum(dp, dm))
        # 4) 135° 反对角轴: (+d, -d) 与 (-d, +d)
        dp = zs - zp[:, :, o1 : o1 + h, o2 : o2 + w]
        dm = zs - zp[:, :, o2 : o2 + h, o1 : o1 + w]
        axes.append(torch.minimum(dp, dm))

        stacked = torch.stack(axes, dim=1)  # [B, 4, 1, H, W]
        bwp = tau * torch.logsumexp(stacked / tau, dim=1) - tau * math.log(4.0)
        outs.append((bwp / 2.0).clamp(-3.0, 3.0) * vf)

    return torch.cat(outs, dim=1)  # [B, len(radii), H, W]


class GeomorphicOperator(nn.Module):
    """零参数、全可微分、随物理分辨率 Δs 校准的 13 通道地貌算子 G_{Δs}(Z, V)。

    对应论文 Fig. 2 左下蓝框 & Fig. 3(a)，在前向过程中会被复用两次:
      - 第 1 次作用于观测 DSM Z_obs -> 得到 G_13(Z_obs)，送入 GeoSideStem 与 Real-DBSI;
      - 第 2 次作用于剥冠后的虚拟裸地表 Z_bare -> 得到 G_13^bare，送入 StripWall Bridge 与 Rim Snap!

    13 个输出通道定义（调试时可直接按切片检查各通道物理图）:
      ch [0]    : Z_det / 3.0            平面去趋势残差高程
      ch [1..3] : TPI (19, 51, 111 px)   多尺度地形位置指数（0.10m 下对应 0.9 / 2.5 / 5.5 m 半径）
      ch [4..6] : (nx, ny, nz)           经 Δs 物理标定 Scharr 梯度计算的 3D 单位表面法向量
      ch [7]    : Roughness (9x9)        局部微粗糙度（树冠高、裸石与屋顶低）
      ch [8]    : Curvature (5x5)        局部均值差曲率
      ch [9..11]: BWP (12, 24, 40 px)    三尺度四轴双侧墙体凸显度（ch[10] 即 2.4m BWP_bare！）
      ch [12]   : valid mask V           有效掩膜 {0, 1}
    """

    OUT_CHANNELS = 13

    def __init__(self, pixel_size_m: float = 0.10) -> None:
        super().__init__()
        self.pixel_size_m = float(pixel_size_m)
        # Scharr 水平梯度核按物理像元间距 Δs 缩放，确保 0.10m(长城/Potsdam) 与 0.20m(FLAIR-1) 法向物理量纲一致
        kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]]) / (32.0 * self.pixel_size_m)
        ky = kx.t().contiguous()
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def forward(self, z: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        orig_dtype = z.dtype
        # 强制在 float32 中计算微分与线性方程组，防止 BF16 混合精度下法向/去趋势溢出
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            vf = valid.float()
            zf = torch.nan_to_num(z.float(), nan=0.0, posinf=0.0, neginf=0.0) * vf

            # (1) 闭式平面去趋势
            z_det = plane_detrend(zf, vf)

            # (2) 三尺度有效掩膜 TPI
            tpi1 = ((z_det - _masked_box_mean(z_det, vf, 19)) / 1.5).clamp(-4.0, 4.0) * vf
            tpi2 = ((z_det - _masked_box_mean(z_det, vf, 51)) / 2.5).clamp(-4.0, 4.0) * vf
            tpi3 = ((z_det - _masked_box_mean(z_det, vf, 111)) / 4.0).clamp(-4.0, 4.0) * vf

            # (3) Δs 物理标定单位表面法向量 (nx, ny, nz)
            fill5 = _masked_box_mean(zf, vf, 5)
            z_fill = torch.where(vf > 0.5, zf, fill5)
            zp = F.pad(z_fill, (1, 1, 1, 1), mode="replicate")
            gx = F.conv2d(zp, self.kx)
            gy = F.conv2d(zp, self.ky)
            inv_norm = torch.rsqrt(gx * gx + gy * gy + 1.0)
            nx, ny, nz = (-gx * inv_norm) * vf, (-gy * inv_norm) * vf, inv_norm * vf

            # (4) 9x9 局部高程微粗糙度与 5x5 局部曲率
            m9 = _masked_box_mean(z_det, vf, 9)
            m9_sq = _masked_box_mean(z_det * z_det, vf, 9)
            rough = (torch.sqrt((m9_sq - m9 * m9).clamp_min(1e-6)) / 0.5).clamp(0.0, 4.0) * vf
            curv = ((z_det - _masked_box_mean(z_det, vf, 5)) / 0.5).clamp(-4.0, 4.0) * vf

            # (5) 三尺度四轴方向不变双侧墙体凸显度 BWP
            bwp = bilateral_prominence(z_det, vf, radii=(12, 24, 40))

            z_det_norm = (z_det / 3.0).clamp(-4.0, 4.0) * vf
            out = torch.cat([z_det_norm, tpi1, tpi2, tpi3, nx, ny, nz, rough, curv, bwp, vf], dim=1)
        return out.to(orig_dtype)


class GeoSideStem(nn.Module):
    """零损伤地貌侧支 GeoSideStem（对应论文 Fig. 2 下方 `tanh(γ_{1,2})·GeoStem -> S1, S2`）。

    设计动机:
      直接修改预训练 MiT-B2 第一层 3 通道卷积去接收 13 通道地貌会破坏 ImageNet 预训练统计。
      本模块以独立轻量侧支提取 G_13(Z_obs) 的 Stage 1 (H/4, 64ch) 和 Stage 2 (H/8, 128ch) 特征，
      并通过近零初值有界缩放 tanh(s1_scale) (初始 0.08)、tanh(s2_scale) (初始 0.05) 残差注入
      地貌主干，实现训练第 0 步零破坏、训练后期自适应增强。
    """

    def __init__(self, geo_ch: int = 13, multi_stage: bool = True) -> None:
        super().__init__()
        self.multi_stage = bool(multi_stage)
        self.s1_net = nn.Sequential(
            nn.Conv2d(geo_ch, 64, kernel_size=7, stride=4, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            _conv_gn_gelu(64, 64, 3, 1),
            nn.Conv2d(64, 64, 1),
        )
        nn.init.normal_(self.s1_net[-1].weight, std=0.005)
        nn.init.zeros_(self.s1_net[-1].bias)
        self.s1_scale = nn.Parameter(torch.tensor(0.08))

        if self.multi_stage:
            self.s2_net = nn.Sequential(
                _conv_gn_gelu(64, 128, 3, stride=2, padding=1),
                _conv_gn_gelu(128, 128, 3, 1),
                nn.Conv2d(128, 128, 1),
            )
            nn.init.normal_(self.s2_net[-1].weight, std=0.005)
            nn.init.zeros_(self.s2_net[-1].bias)
            self.s2_scale = nn.Parameter(torch.tensor(0.05))
        else:
            self.s2_net = None

    def forward_s1(self, d1: torch.Tensor, g13: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """向 DSM 分支 Stage 1 (64ch, H/4) 注入地貌特征，并返回中间特征 g_s1 供 Stage 2 复用。"""
        g_s1 = self.s1_net(g13)
        return d1 + self.s1_scale.tanh() * g_s1, g_s1

    def forward_s2(self, d2: torch.Tensor, g_s1: torch.Tensor) -> torch.Tensor:
        """向 DSM 分支 Stage 2 (128ch, H/8) 注入深层地貌上下文。"""
        if self.s2_net is None:
            return d2
        return d2 + self.s2_scale.tanh() * self.s2_net(g_s1)
