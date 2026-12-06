"""PhysInv-DiffFormer: Differentiable Bare-Surface Inversion Network (Sections III-A to III-E)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F

from .backbones import DualMiTB2Backbone
from .common import STAGE_DIMS, _conv_gn_gelu, _resize, install_paired_drop_path
from .geomorphic import GeomorphicOperator, GeoSideStem
from .geometry_decoder import (
    AllMLPDecoderHead,
    BareGuidedMaterialReassembly,
    MaterialReassembly,
    SharpStripWallBridge,
)
from .real_dbsi import RealDBSIHead
from .zeroharm_fusion import MaterialPreserve


class PhysInvDiffFormer(nn.Module):
    """PhysInv-DiffFormer 完整生产级架构（100% 等价于论文审计版 PhysInv-DiffFormer）。

    消融开关对照表（直接改参数即可复现论文表 IV / 表 V 全部消融变体）:
      - 完整模型 (B5): 全部 True
      - 无地貌侧支 (L1): use_geoside=False
      - 无 Real-DBSI (L2): use_real_dbsi=False
      - 无裸地引导重装配 (L3): use_bare_r=False
      - 无辅助 TSDF (L4): use_sdf=False
      - 无条带桥接 (L5): use_bridge=False
      - 仅单阶段地貌注入 (L1a): multi_stage_geo=False
      - 多类公开数据集适配:
          * ISPRS Potsdam (0.10m): num_classes=5,  pixel_size_m=0.10, h_cap=25.0
          * IGN FLAIR-1  (0.20m): num_classes=12, pixel_size_m=0.20, h_cap=40.0
    """

    def __init__(
        self,
        num_classes: int = 2,
        pixel_size_m: float = 0.10,
        h_cap: float = 4.0,
        mit_b2_path: Optional[str | Path] = None,
        use_geoside: bool = True,
        multi_stage_geo: bool = True,
        use_real_dbsi: bool = True,
        use_bare_r: bool = True,
        use_sdf: bool = True,
        use_bridge: bool = True,
        use_sdpa: bool = True,
        seed_init: int = 20261017,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.use_geoside = bool(use_geoside)
        self.multi_stage_geo = bool(multi_stage_geo)
        self.use_real_dbsi = bool(use_real_dbsi)
        self.use_bare_r = bool(use_bare_r)
        self.use_sdf = bool(use_sdf)
        self.use_bridge = bool(use_bridge)

        # 1) 双流 MiT-B2 骨干 + All-MLP 解码头 + 材质保真子空间 + 边缘重装配
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed_init)
            self.backbone = DualMiTB2Backbone(use_sdpa=use_sdpa)
            self.decode = AllMLPDecoderHead(in_channels=STAGE_DIMS, num_classes=num_classes, embed_dim=512)
            if mit_b2_path is not None:
                self.load_mit_b2(mit_b2_path)
            install_paired_drop_path(self.backbone)

            self.tangent = nn.ModuleList([MaterialPreserve(c, rank=4) for c in STAGE_DIMS])
            # 仅训练期辅助分类头（部署前调用 prune_for_deployment() 一键移除）
            self.aux: Optional[nn.ModuleList] = nn.ModuleList([nn.Conv2d(c, num_classes, 1) for c in STAGE_DIMS])
            self.core: Optional[nn.Conv2d] = nn.Conv2d(512, 1, 1)

            extra_r_ch = (2 if use_real_dbsi else 0) + (1 if use_geoside else 0)
            if use_bare_r and extra_r_ch > 0:
                self.reassembly: MaterialReassembly = BareGuidedMaterialReassembly(fpn_dim=512, extra_ch=extra_r_ch)
            else:
                self.reassembly = MaterialReassembly(fpn_dim=512)

        # 2) 地貌算子 + GeoSideStem + Real-DBSI + 辅助 TSDF 头
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed_init + 777)
            self.geo_op = GeomorphicOperator(pixel_size_m=pixel_size_m)
            self.geo_side = GeoSideStem(geo_ch=13, multi_stage=multi_stage_geo) if use_geoside else None
            if use_real_dbsi:
                dbsi_geo_ch = 13 if use_geoside else 2
                self.dbsi = RealDBSIHead(s1_dim=64, geo_ch=dbsi_geo_ch, h_cap=h_cap)
            else:
                self.dbsi = None
            if use_sdf:
                self.sdf_head: Optional[nn.Module] = nn.Sequential(
                    _conv_gn_gelu(512, 64, 3, 1),
                    _conv_gn_gelu(64, 32, 3, 1),
                    nn.Conv2d(32, 1, 1),
                )
            else:
                self.sdf_head = None

        # 3) 物理门控各向异性条带桥接 (StripWall Bridge)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed_init + 9091)
            self.wall_bridge = SharpStripWallBridge(512, 128) if use_bridge else None

        # ImageNet 标准 RGB 均值与方差（内置在模型内，输入直接传 [0, 1] 即可）
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def load_mit_b2(self, mit_b2_path: str | Path) -> None:
        """从 ImageNet 预训练 mit_b2.pth 同时对称初始化 RGB 流与 DSM 流。"""
        raw = torch.load(mit_b2_path, map_location="cpu", weights_only=True)
        raw = raw.get("state_dict", raw.get("model", raw))
        cur = self.backbone.state_dict()
        mapped = {}
        for k, v in raw.items():
            k = k.removeprefix("module.")
            if k.startswith(("patch_embed", "block", "norm")):
                for key in (k, "extra_" + k):
                    if key in cur and cur[key].shape == v.shape:
                        mapped[key] = v
        self.backbone.load_state_dict(mapped, strict=False)


    def prune_for_deployment(self) -> Dict[str, int]:
        """部署裁剪（对应论文 Fig. 2 右上框 `Pruned at Test`）。

        彻底移除所有仅在训练期使用的辅助头（aux_tsdf_head、4 级 aux 头、core 头、
        FRM 内部 cr/cd 辅助头、FFM 内部 cls 辅助头），使部署态零额外推理开销。
        """
        before = sum(p.numel() for p in self.parameters())
        self.sdf_head = None
        self.aux = None
        self.core = None
        for frm in self.backbone.FRMs:
            frm.cr = None
            frm.cd = None
        for ffm in self.backbone.FFMs:
            ffm.cls = None
        after = sum(p.numel() for p in self.parameters())
        return {"params_before": before, "params_after": after, "params_pruned": before - after}

    def _run_encoder_stage(self, x: torch.Tensor, stage_idx: int, is_dsm: bool = False) -> torch.Tensor:
        """执行 MiT-B2 的第 stage_idx (1..4) 阶段编码。"""
        prefix = "extra_" if is_dsm else ""
        t, h, w = getattr(self.backbone, prefix + f"patch_embed{stage_idx}")(x)
        for blk in getattr(self.backbone, prefix + f"block{stage_idx}"):
            t = blk(t, h, w)
        t = getattr(self.backbone, prefix + f"norm{stage_idx}")(t)
        return t.transpose(1, 2).reshape(len(x), -1, h, w).contiguous()

    def _extract_margin(self, logits: torch.Tensor) -> torch.Tensor:
        """提取前景决策裕度: 二分类为 (wall - bg)；多分类为 (top1 - top2)。"""
        if logits.shape[1] == 2:
            return logits[:, 1:2] - logits[:, 0:1]
        top2 = logits.topk(2, dim=1).values
        return top2[:, 0:1] - top2[:, 1:2]

    def forward(
        self,
        rgb: torch.Tensor,
        z_obs: torch.Tensor,
        valid: torch.Tensor,
        debug_trace: bool = False,
    ) -> Dict[str, object]:
        """完整前向推理（可设 debug_trace=True 打印与论文 Fig. 2 一一对应的每一步张量形状）。"""
        def _log(msg: str) -> None:
            if debug_trace:
                print(msg)

        # ------------------------------------------------------------------
        # Step 0: 输入归一化与有效域清洗
        # ------------------------------------------------------------------
        v_f = valid.float()
        x_rgb = ((rgb - self.mean) / self.std) * valid
        z_clean = torch.nan_to_num(z_obs.float(), nan=0.0) * v_f
        z_norm = (z_clean / 10.0).to(z_obs.dtype)
        # 在无效像元处保留 NaN，供 IntervalFusion 用 torch.isfinite(z) 精确识别观测缺失区
        z_m_nan = torch.where(valid > 0.5, z_clean, torch.full_like(z_clean, float("nan")))

        r = x_rgb
        d = z_norm.repeat(1, 3, 1, 1)  # 复制为 3 通道对齐 ImageNet 预训练 MiT-B2 首层
        _log(f"[Input]   rgb={tuple(rgb.shape)}, z_obs={tuple(z_obs.shape)}, valid={tuple(valid.shape)}")

        # ------------------------------------------------------------------
        # Step 1: 双流 Stage 1 编码 + 13 通道地貌算子与 GeoSideStem (Fig. 2 左)
        # ------------------------------------------------------------------
        r = self._run_encoder_stage(r, 1, is_dsm=False)
        d = self._run_encoder_stage(d, 1, is_dsm=True)

        if self.use_geoside and self.geo_side is not None:
            g13_obs = self.geo_op(z_obs, valid)
            d, g_s1 = self.geo_side.forward_s1(d, g13_obs)
        else:
            g13_obs, g_s1 = None, None
        _log(f"[Step 1]  Stage-1 + GeoSideStem -> r1={tuple(r.shape)}, d1={tuple(d.shape)}, G13_obs={None if g13_obs is None else tuple(g13_obs.shape)}")

        # ------------------------------------------------------------------
        # Step 2: Real-DBSI 显式冠层剥离 & 裸地地貌实时重算 (Fig. 2 绿框 / Fig. 3b)
        # ------------------------------------------------------------------
        if self.use_real_dbsi and self.dbsi is not None:
            geo_in = g13_obs if self.use_geoside else torch.cat([z_norm, valid.to(z_obs.dtype)], dim=1)
            h_canopy, u_canopy = self.dbsi(rgb, geo_in, r, d, valid)
            z_bare = (z_clean - h_canopy.float()) * v_f  # 式 (6): 垂向表面守恒剥离
            g13_bare = self.geo_op(z_bare.to(z_obs.dtype), valid) if self.use_geoside else None
            _log(f"[Step 2]  Real-DBSI -> h_canopy={tuple(h_canopy.shape)} (mean={h_canopy.mean().item():.3f}m), u_canopy mean={u_canopy.mean().item():.3f}, Z_bare={tuple(z_bare.shape)}")
        else:
            h_canopy, u_canopy = None, None
            z_bare, g13_bare = z_clean, g13_obs

        # ------------------------------------------------------------------
        # Step 3: 四阶段编码 + 零损害双表面协同融合 ZH-1..ZH-4 (Fig. 2 中 / Fig. 3c)
        # ------------------------------------------------------------------
        feats: List[torch.Tensor] = []
        obs: List[Dict[str, object]] = []
        for i in range(4):
            if i > 0:
                r = self._run_encoder_stage(r, i + 1, is_dsm=False)
                d = self._run_encoder_stage(d, i + 1, is_dsm=True)
                if i == 1 and self.use_geoside and self.multi_stage_geo and self.geo_side is not None and g_s1 is not None:
                    d = self.geo_side.forward_s2(d, g_s1)

            # (3a) [M] MaterialPreserve + Real-DBSI 死区超额投影 (式 7)
            r_in, d_in = r, d
            r, d, e = self.tangent[i](r_in, d_in, enabled=True, protect=(i >= 2))
            if self.use_real_dbsi and u_canopy is not None:
                # 仅对 Real-DBSI 检出的超额遮挡部分 u_extra = ReLU(u_c↓ - alpha_m) 施加额外正交剔除
                u_ds = F.adaptive_avg_pool2d(u_canopy.float(), r_in.shape[-2:]).detach()
                a_m = e["alpha_logit"].detach().float().sigmoid()
                u_extra = F.relu(u_ds - a_m)
                u_basis = e["basis"]
                outs_m = []
                for bi, feat_m in enumerate((r, d)):
                    v_b = u_basis[:, bi].detach()
                    flat_m = feat_m.float().flatten(2)
                    with torch.autocast(device_type=feat_m.device.type, enabled=False):
                        rem = torch.bmm(v_b, torch.bmm(v_b.transpose(1, 2), flat_m)).reshape_as(feat_m)
                    outs_m.append((feat_m.float() - u_extra * rem).to(feat_m.dtype))
                r, d = outs_m[0], outs_m[1]
                e["content_features"] = (r, d)
                e["u_extra"] = u_extra
            obs.append(e)

            # (3b) [CM-FRM] 双向跨模态特征互校正（更新后的 r, d 将接力送入 Stage i+2!）
            r, d = self.backbone.FRMs[i](r, d)

            # (3c) [I] 高度包络区间融合 (式 8): 取隐式高度与 Real-DBSI 物理高度的上包络
            if self.use_real_dbsi and h_canopy is not None:
                h_ds = F.adaptive_avg_pool2d(h_canopy.float(), r.shape[-2:])
                h_eff = torch.maximum(e["height"].float(), h_ds)
            else:
                h_eff = e["height"]
            f_s = self.backbone.FFMs[i](r, d, z_m_nan, h_eff, enabled=True)
            feats.append(f_s)
            _log(f"[Step 3.{i+1}] ZH-{i+1} (M -> CM-FRM -> IntervalFusion) -> F_{i+1}={tuple(f_s.shape)}")

        # ------------------------------------------------------------------
        # Step 4: All-MLP FPN 多尺度聚合 (Fig. 2 右紫框)
        # ------------------------------------------------------------------
        s4_shape = feats[0].shape[-2:]
        projected = []
        for stage_num in (4, 3, 2, 1):
            f = feats[stage_num - 1]
            v = getattr(self.decode, f"linear_c{stage_num}")(f).transpose(1, 2).reshape(len(f), 512, *f.shape[-2:])
            projected.append(F.interpolate(v, size=s4_shape, mode="bilinear", align_corners=False) if stage_num != 1 else v)
        fused = self.decode.linear_fuse(torch.cat(projected, dim=1))  # [B, 512, H/4, W/4]
        _log(f"[Step 4]  All-MLP FPN -> F_fpn={tuple(fused.shape)}")

        # ------------------------------------------------------------------
        # Step 5: 物理门控各向异性条带桥接 StripWall Bridge (Fig. 2 / Fig. 3d 左 / 式 9)
        # ------------------------------------------------------------------
        coarse_pre = self.decode.linear_pred(fused)
        coarse_pre_m = self._extract_margin(coarse_pre)
        bridge_gate = None
        if self.use_bridge and self.wall_bridge is not None:
            bare_bwp = g13_bare[:, 10:11] if g13_bare is not None else None  # ch[10] = 2.4m BWP_bare
            fused, bridge_gate = self.wall_bridge(fused, u_canopy, coarse_pre_m, bare_bwp)
            _log(f"[Step 5]  StripWall Bridge -> F_br={tuple(fused.shape)}, gate mean={bridge_gate.mean().item():.3f}")

        dropped = self.decode.dropout(fused) if self.decode.dropout is not None else fused
        coarse2 = self.decode.linear_pred(dropped)
        coarse_margin = self._extract_margin(coarse2)

        # ------------------------------------------------------------------
        # Step 6: 裸地表引导有界亚像素边缘重装配 Rim Snap (Fig. 2 / Fig. 3d 右 / 式 10)
        # ------------------------------------------------------------------
        if isinstance(self.reassembly, BareGuidedMaterialReassembly):
            eparts = []
            if self.use_real_dbsi and u_canopy is not None:
                eparts.extend([(z_bare / 10.0).to(z_obs.dtype), u_canopy])
            if self.use_geoside and g13_bare is not None:
                eparts.append(g13_bare[:, 10:11])  # 2.4 m 裸地表 BWP
            extra_g = torch.cat(eparts, dim=1) if eparts else None
            feat_hi, guide_mat, _tctx, trace = self.reassembly.forward_bare(
                dropped, x_rgb, z_norm, valid.to(z_obs.dtype), extra_g, coarse_margin, enabled=True
            )
        else:
            feat_hi, guide_mat, trace = self.reassembly(
                dropped, x_rgb, z_norm, valid.to(z_obs.dtype), coarse_margin, enabled=True
            )
        _log(
            f"[Step 6]  Rim Snap (Up2x) -> F_out={tuple(feat_hi.shape)}, "
            f"|delta|_max={trace['offset'].abs().max().item():.3f} cell (<=0.5), g_r mean={trace['acceptance'].mean().item():.3f}"
        )

        # ------------------------------------------------------------------
        # Step 7: 残差精修最终语义输出 + 可选训练期辅助头
        # ------------------------------------------------------------------
        delta2 = self.decode.linear_pred(feat_hi) - self.decode.linear_pred(trace["reference"])
        s1_sz = rgb.shape[-2:]
        logits2 = _resize(coarse2, s1_sz) + _resize(delta2, s1_sz)
        margin_1ch = self._extract_margin(logits2)
        _log(f"[Output]  Wall Mask Logits={tuple(logits2.shape)}, Bare Twin Z_bare={tuple(z_bare.shape)}")

        sdf_pred = None
        if self.use_sdf and self.sdf_head is not None:
            sdf_pred = _resize(torch.tanh(self.sdf_head(feat_hi).float()), s1_sz)

        aux2 = [_resize(h(f), s1_sz) for h, f in zip(self.aux, feats)] if self.aux is not None else None
        core_logits = _resize(self.core(fused), s1_sz) if self.core is not None else None
        support_logits = _resize(guide_mat, s1_sz)

        return {
            "logits2": logits2,            # [B, C, H, W] 最终多类/二类语义分割 logits
            "logits": margin_1ch,          # [B, 1, H, W] 前景裕度图（二分类为 wall - bg）
            "h_canopy": h_canopy,          # [B, 1, H, W] 反演物理冠层厚度 (米)
            "u_canopy": u_canopy,          # [B, 1, H, W] 冠层占据概率 [0, 1]
            "z_bare": z_bare if self.use_real_dbsi else None,  # [B, 1, H, W] 虚拟裸地表高程 (米)
            "bridge_gate": bridge_gate,    # [B, 1, H/4, W/4] 物理条带桥接门控图（便于可视化调试）
            "rim_offset": trace["offset"], # [B, 2, H/2, W/2] 亚像素位移矢量场 Δ
            "rim_gate": trace["acceptance"],
            # 以下键主要供训练期损失函数使用:
            "aux2": aux2,
            "core_logits": core_logits,
            "coarse": coarse_margin,
            "support": support_logits,
            "observations": obs,
            "sdf": sdf_pred,
            "fused_s8": feats[1],
        }
