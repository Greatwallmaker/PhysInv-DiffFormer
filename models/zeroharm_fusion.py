"""Stage-wise Zero-Harm dual-surface co-fusion modules (ZH-1..ZH-4, Section III-D)."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .common import _conv_gn_gelu, _proj_gn_gelu, _resize, local_3x3_patches, local_3x3_valid


class NuisanceTangent(nn.Module):
    """低秩正交冠层干扰子空间基学习器（MaterialPreserve 的基类）。

    核心思想:
      对每个金字塔阶段 s 的两路特征 (RGB, DSM)，学习一个低秩 (r=4 << C_s) 标准正交基
      U_s^{(m)} ∈ R^{C_s × 4}（经 float32 QR 分解严格保证 U^T U = I_4），
      以及基础遮挡基线 alpha_logit 与阶段隐式冠高 height。
      注意: 本模块观测输入带有 .detach()，确保主分割损失梯度不能把它变成“标签捷径门控”，
      干扰基 U 仅由成对响应拟合损失 tangent_fit_loss 监督学习！
    """

    def __init__(self, channels: int, rank: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.rank = rank
        self.describe = nn.Sequential(
            nn.Conv2d(2 * channels, 64, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.observation = nn.Conv2d(64, 2, 1)  # ch0 -> alpha_logit, ch1 -> height (softplus)
        self.condition = nn.Linear(64, 2 * channels * rank)
        self.basis = nn.Parameter(torch.randn(2, channels, rank) * (channels ** -0.5))
        nn.init.zeros_(self.condition.weight)
        nn.init.zeros_(self.condition.bias)
        with torch.no_grad():
            self.observation.bias[0] = -2.0  # 初始遮挡先验 sigmoid(-2) ≈ 0.12

    def forward(
        self,
        rgb_feature: torch.Tensor,
        dsm_feature: torch.Tensor,
        enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        desc = self.describe(torch.cat((rgb_feature, dsm_feature), dim=1).detach())
        observation = self.observation(desc).float()
        alpha = observation[:, :1].sigmoid()
        height = F.softplus(observation[:, 1:2])

        # 用观测支持度对局部描述符做加权池化，条件调制正交基，再经 QR 分解严格正交化
        support = alpha.detach() + 0.05
        pooled = (desc.float() * support).sum((2, 3)) / support.sum((2, 3)).clamp_min(1e-6)
        conditional = self.condition(pooled).reshape(-1, 2, self.channels, self.rank)
        raw = self.basis[None].float() + 0.1 * conditional
        basis = torch.linalg.qr(raw, mode="reduced").Q  # [B, 2, C, r]

        gate = alpha.detach()
        outputs = []
        for i, feature in enumerate((rgb_feature, dsm_feature)):
            u = basis[:, i].detach()
            flat = feature.float().flatten(2)
            projected = torch.bmm(u, torch.bmm(u.transpose(1, 2), flat)).reshape_as(feature)
            outputs.append((feature.float() - gate * projected).to(feature.dtype) if enabled else feature)

        extra: Dict[str, object] = {
            "alpha_logit": observation[:, :1],
            "height": height,
            "basis": basis,
            "observed_features": (rgb_feature, dsm_feature),
            "content_features": tuple(outputs),
        }
        return outputs[0], outputs[1], extra


class MaterialPreserve(NuisanceTangent):
    """子模块 [M]: 材质保真低秩正交子空间抑制（对应 Fig. 3(c) 左侧 P_s = U U^T）。

    相比基类 NuisanceTangent 的核心升级:
      在深层阶段 (s >= 3，即 protect=True) 引入线性材质判别探头 self.material，
      将冠层干扰基 U 对材质判别法向量 normal 做格拉姆-施密特去投影并重新 QR 正交化:
          U <- QR(U - normal * (normal^T U))
      从而保证减去冠层干扰投影 P_s F_s 时，绝对不会削弱“完整砖石墙 vs. 倒塌碎石”的判别方向！
      随后在主模型 PhysInvDiffFormer.forward 中，进一步叠加 Real-DBSI 的死区超额占据
          u_extra = ReLU(u_canopy↓ - alpha_m)
      形成式 (7) 的零损害双表面净化。
    """

    def __init__(self, channels: int, rank: int = 4) -> None:
        super().__init__(channels, rank=rank)
        self.material = nn.ModuleList([nn.Conv2d(channels, 1, 1) for _ in range(2)])
        self.disable_protect = False  # 消融开关: L2b 设为 True 关闭深层材质法向保护

    def forward(
        self,
        r: torch.Tensor,
        d: torch.Tensor,
        enabled: bool = True,
        protect: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        _, _, e = super().forward(r, d, enabled=False)
        u = e["basis"]  # [B, 2, C, r]
        raw = u

        logits = [head(x.detach()).float() for head, x in zip(self.material, (r, d))]
        directions = torch.stack([F.normalize(h.weight.float().flatten(), dim=0) for h in self.material]).detach()

        if protect and not self.disable_protect:
            normal = directions[None, :, :, None]  # [1, 2, C, 1]
            u = u - normal * (normal * u).sum(dim=2, keepdim=True)
            u = torch.linalg.qr(u, mode="reduced").Q

        outputs = []
        alpha_m = e["alpha_logit"].sigmoid().detach()
        for i, x in enumerate((r, d)):
            v = u[:, i].detach()
            flat = x.float().flatten(2)
            # 必须关闭 autocast 在 float32 下做 bmm，确保正交投影严格满足线性材质保真不变性
            with torch.autocast(device_type=x.device.type, enabled=False):
                rem = torch.bmm(v, torch.bmm(v.transpose(1, 2), flat)).reshape_as(x)
            outputs.append((x.float() - alpha_m * rem).to(x.dtype) if enabled else x)

        e.update(
            basis=u,
            raw_basis=raw,
            material_logits=logits,
            material_directions=directions,
            content_features=tuple(outputs),
        )
        return outputs[0], outputs[1], e


class SharedPrivateFRM(nn.Module):
    """子模块 [CM-FRM]: 双向跨模态特征校正模块（对应 Fig. 3(c) 中间 CM-FRM 框）。

    数据流:
      1) 将 RGB 与 DSM 压缩至 64 维紧凑表征 (a, b);
      2) 构造共享候选 common = f([a, b]) 与双向有符号差异候选 ar = f([a, a-b]), bd = f([b, b-a]);
      3) 通过逐位置逐通道门控 (gr, gd) 合成校正增量，再经单个可学习标量 tanh(scale) 残差更新两模态。
    重要特性: 本模块输出校正后的 (rgb_out, dsm_out) 会**接力送入下一阶段 MiT-B2 编码器 (Stage s+1)**！
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        w = min(channels, 64)
        self.r = _proj_gn_gelu(channels, w)
        self.d = _proj_gn_gelu(channels, w)
        self.shared = _proj_gn_gelu(2 * w, w)
        self.pr = _proj_gn_gelu(2 * w, w)
        self.pd = _proj_gn_gelu(2 * w, w)
        self.gr = nn.Conv2d(2 * w, w, 1)
        self.gd = nn.Conv2d(2 * w, w, 1)
        self.er = nn.Conv2d(w, channels, 1)
        self.ed = nn.Conv2d(w, channels, 1)
        # 仅训练期可选分支头（部署时可安全置 None 裁剪）
        self.cr: Optional[nn.Conv2d] = nn.Conv2d(w, 2, 1)
        self.cd: Optional[nn.Conv2d] = nn.Conv2d(w, 2, 1)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, r: torch.Tensor, d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a = self.r(r)
        b = self.d(d)
        common = self.shared(torch.cat((a, b), dim=1))
        ar = self.pr(torch.cat((a, a - b), dim=1))
        bd = self.pd(torch.cat((b, b - a), dim=1))

        gr = self.gr(torch.cat((common, ar), dim=1)).sigmoid()
        gd = self.gd(torch.cat((common, bd), dim=1)).sigmoid()
        rr = common * gr + ar * (1.0 - gr)
        dd = common * gd + bd * (1.0 - gd)

        scale = self.scale.tanh()
        rgb_out = r + scale * self.er(rr)
        dsm_out = d + scale * self.ed(dd)
        return rgb_out, dsm_out


class DifferentialFFM(nn.Module):
    """3x3 局部差分多模态注意力融合基类（IntervalFusion 的基类）。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.embed = _proj_gn_gelu(2 * channels, 64)
        self.q = nn.Conv2d(64, 64, 1)
        self.k = nn.Conv2d(64, 64, 1)
        self.value = nn.Conv2d(2 * channels, channels, 1)
        self.skip = nn.Conv2d(2 * channels, channels, 1)
        self.lam = nn.Parameter(torch.tensor(-1.4))  # sigmoid(-1.4) ≈ 0.20 差分抑制系数
        self.norm = nn.GroupNorm(8, channels)
        self.out = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.cls: Optional[nn.Conv2d] = nn.Conv2d(64, 2, 1)  # 仅训练期辅助头，部署可裁剪
        self.disable_difference = False


class IntervalFusion(DifferentialFFM):
    """子模块 [I]: 高度包络区间融合（对应 Fig. 3(c) 右侧 Height-Envelope Interval Fusion 与式 (8)）。

    物理机制（极其精妙，建议单步跟踪 gap 与 bias 张量！）:
      - 每个空间位置 p 的观测高程上界为 z_upper(p) = Z_obs↓(p)，
        有效冠层包络为 h_eff(p) = max(h_s(p), h_canopy↓(p))，
        于是底层真实裸地高程必然落在可行区间 I(p) = [z_upper(p) - h_eff(p), z_upper(p)] 内!
      - 计算中心 p 与 3x3 邻居 q 的可行区间分离间隙 (式 8):
            gap(p, q) = max(0, lower(p) - upper(q), lower(q) - upper(p))
        * 若 p 是裸露墙体、q 是相邻被 2m 灌木遮盖的同一段城墙 -> 二者可行区间有重叠 -> gap = 0!
          注意力不被切断，上下文顺畅跨越林冠边界!
        * 若 p 是城墙顶、q 是下方 4m 陡坡地面 -> 二者区间完全分离 -> gap > 0!
          施加对数可靠性惩罚 bias = softplus(β_s) * log(1 + gap) / (1 + h(p) + h(q))，防止跨崖壁串扰!
    """

    def __init__(self, channels: int) -> None:
        super().__init__(channels)
        self.geometry_scale = nn.Parameter(torch.tensor(-2.3))  # softplus(-2.3) ≈ 0.095 温和启动

    def forward(
        self,
        r: torch.Tensor,
        d: torch.Tensor,
        z_m_nan: torch.Tensor,
        height: torch.Tensor,
        enabled: bool = True,
    ) -> torch.Tensor:
        pair = torch.cat((r, d), dim=1)                          # [B, 2C, h, w]
        e = self.embed(pair)                                     # [B, 64, h, w]
        q1, q2 = self.q(e).float().chunk(2, dim=1)               # 各 [B, 32, h, w]
        k1, k2 = self.k(e).float().chunk(2, dim=1)
        valid = local_3x3_valid(e)                               # [B, 9, h, w]

        # 计算两组 3x3 局部注意力原始得分
        s1 = (q1[:, :, None] * local_3x3_patches(k1)).sum(dim=1) / math.sqrt(32.0)
        s2 = (q2[:, :, None] * local_3x3_patches(k2)).sum(dim=1) / math.sqrt(32.0)

        # 计算每像素可行裸地高程区间 [lower, upper] 及与 3x3 邻居的分离间隙 gap (米)
        finite = torch.isfinite(z_m_nan).float()
        shape = r.shape[-2:]
        den = F.adaptive_avg_pool2d(finite, shape)
        upper = F.adaptive_avg_pool2d(torch.nan_to_num(z_m_nan) * finite, shape) / den.clamp_min(1e-6)
        h = F.interpolate(height.detach().float(), shape, mode="bilinear", align_corners=False).clamp(0.0, 20.0)
        lower = upper - h

        gap = torch.maximum(
            lower[:, :, None] - local_3x3_patches(upper),
            local_3x3_patches(lower) - upper[:, :, None],
        ).clamp_min(0.0)[:, 0]  # [B, 9, h, w]

        observed = (den[:, 0] > 0.9)[:, None] & (local_3x3_patches(den)[:, 0] > 0.9) & valid
        reliability = (1.0 / (1.0 + h[:, 0, None] + local_3x3_patches(h)[:, 0])).detach()
        bias = F.softplus(self.geometry_scale) * torch.log1p(gap) * reliability * observed

        if enabled:
            s1 = s1 - bias
            s2 = s2 - bias

        a1 = s1.masked_fill(~valid, -1e4).softmax(dim=1)
        a2 = s2.masked_fill(~valid, -1e4).softmax(dim=1)
        attn = (a1 if self.disable_difference else a1 - self.lam.sigmoid() * a2).to(r.dtype)

        context = (local_3x3_patches(self.value(pair)) * attn[:, None]).sum(dim=2)
        y = self.norm(self.skip(pair) + context)
        return y + 0.1 * self.out(y)
