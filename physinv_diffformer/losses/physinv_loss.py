"""Paired differential canopy supervision and end-to-end training losses (Section III-F, Eqs. (11)-(12))."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def nuisance_subspace_loss(obs: Dict[str, object], pair_flags: torch.Tensor, occ_mask: torch.Tensor) -> torch.Tensor:
    """Fit orthonormal interference bases U_s^(m) from co-located paired view feature differences."""
    basis = obs["basis"]
    losses = []
    for m_idx, features in enumerate(obs["observed_features"]):
        pairs = features.float().reshape(-1, 2, *features.shape[1:])
        diff = (pairs[:, 0] - pairs[:, 1]).detach().flatten(2)
        support = (
            F.adaptive_avg_pool2d(occ_mask.float(), features.shape[-2:])
            .reshape(-1, 2, 1, *features.shape[-2:])
            .amax(dim=1)
            .flatten(2)
            .detach()
        )
        u = basis[:, m_idx].reshape(-1, 2, features.shape[1], basis.shape[-1])
        for view in (0, 1):
            proj = torch.bmm(u[:, view], torch.bmm(u[:, view].transpose(1, 2), diff))
            num = ((diff - proj).square() * support).sum(dim=(1, 2))
            den = (diff.square() * support).sum(dim=(1, 2)).clamp_min(1e-4)
            elig = pair_flags & (support.sum(dim=(1, 2)) > 0)
            losses.append((num / den * elig).sum() / elig.sum().clamp_min(1.0))
    return torch.stack(losses).mean()


def paired_differential_canopy_loss(
    h_pred: torch.Tensor,
    u_pred: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    pair_flags: torch.Tensor,
    tau_occ: float = 0.35,
    tau_sym: float = 0.05,
    bare_exg_thresh: float = 0.015,
    bare_rough_thresh: float = 0.14,
) -> torch.Tensor:
    """Paired differential canopy loss L_DBSI cancelling ambient foliage bias b_0 (Eq. (11)).

    Combines:
      - L_{diff-h} : Smooth L1 on paired thickness difference (h_2 - h_1) vs. (dh_2 - dh_1)
      - L_{u,mono} : Stop-gradient monotonic occupancy alignment where alpha_j > tau_occ
      - L_{u,sym}  : Symmetric occupancy consistency where alpha_1, alpha_2 < tau_sym
      - L_{bare-0} : Mild zero anchor on verified bare pixels (low ExG and low roughness)
    """
    h, u = h_pred.float(), u_pred.float()
    valid = batch["valid"].float()
    dh = batch["height_delta"].float()
    alpha = batch["alpha"].float()
    rgb = batch["rgb"].float()
    z = batch["z"].float()

    num_pairs = h.shape[0] // 2
    h1, h2 = h[0::2], h[1::2]
    u1, u2 = u[0::2], u[1::2]
    dh1, dh2 = dh[0::2], dh[1::2]
    a1, a2 = alpha[0::2], alpha[1::2]
    v_pair = (valid[0::2] * valid[1::2]) * pair_flags.float().view(num_pairs, 1, 1, 1)

    # 1) Paired differential height supervision (cancels unknown pre-existing foliage b_0)
    diff_gt = dh2 - dh1
    w_diff = (1.0 + 2.0 * (diff_gt.abs() > 0.05).float()) * v_pair
    l_diff_h = _masked_mean(F.smooth_l1_loss(h2 - h1, diff_gt, beta=0.15, reduction="none"), w_diff)

    # 2) Monotonic occupancy alignment with stop-gradient preserving pre-existing foliage
    u_tgt2 = torch.maximum(u1.detach(), a2.clamp(0.0, 1.0))
    u_tgt1 = torch.maximum(u2.detach(), a1.clamp(0.0, 1.0))
    m2 = (a2 > tau_occ).float() * v_pair
    m1 = (a1 > tau_occ).float() * v_pair
    l_u_mono = (
        (F.smooth_l1_loss(u2, u_tgt2, beta=0.1, reduction="none") * m2).sum()
        + (F.smooth_l1_loss(u1, u_tgt1, beta=0.1, reduction="none") * m1).sum()
    ) / (m1.sum() + m2.sum()).clamp_min(1.0)

    # 3) Symmetric view consistency on jointly unperturbed pixels
    m_sym = ((a1 < tau_sym) & (a2 < tau_sym)).float() * v_pair
    l_u_sym = _masked_mean(F.smooth_l1_loss(u2, u1, beta=0.1, reduction="none"), m_sym)

    # 4) Bare-pixel zero anchor (ExG = 2G - R - B < 0.015 and 9x9 roughness < 0.14 m)
    exg = 2.0 * rgb[:, 1:2] - rgb[:, 0:1] - rgb[:, 2:3]
    den9 = F.avg_pool2d(valid, 9, 1, 4).clamp_min(1e-4)
    m9 = F.avg_pool2d(z * valid, 9, 1, 4) / den9
    m9_sq = F.avg_pool2d(z * z * valid, 9, 1, 4) / den9
    rough = torch.sqrt((m9_sq - m9 * m9).clamp_min(1e-6))
    bare_mask = ((alpha < tau_sym) & (dh < 0.03) & (exg < bare_exg_thresh) & (rough < bare_rough_thresh)).float() * valid
    l_bare = 0.20 * _masked_mean(h, bare_mask) + 0.15 * _masked_mean(u, bare_mask)

    return l_diff_h + 0.45 * l_u_mono + 0.25 * l_u_sym + l_bare


def contour_ring_loss(
    ce_map: torch.Tensor,
    prob_wall: torch.Tensor,
    wall: torch.Tensor,
    known: torch.Tensor,
    sample_weight: torch.Tensor,
    radius_px: int = 3,
) -> torch.Tensor:
    """Binary cross-entropy and Dice loss over a +/- radius_px morphological contour band (L_Ring)."""
    k = 2 * radius_px + 1
    wall_4d = wall[:, None]
    dil = F.max_pool2d(wall_4d, kernel_size=k, stride=1, padding=radius_px)
    ero = 1.0 - F.max_pool2d(1.0 - wall_4d, kernel_size=k, stride=1, padding=radius_px)
    ring = ((dil - ero)[:, 0] > 0.5).float() * known

    ring_ce = _masked_mean(ce_map, ring * sample_weight)
    rtp = (prob_wall * wall * ring * sample_weight).sum()
    rfp = (prob_wall * (1.0 - wall) * ring * sample_weight).sum()
    rfn = ((1.0 - prob_wall) * wall * ring * sample_weight).sum()
    ring_dice = 1.0 - (2.0 * rtp + 1.0) / (2.0 * rtp + rfp + rfn + 1.0)
    return 0.5 * ring_ce + 0.5 * ring_dice


class PhysInvLoss(nn.Module):
    """End-to-end training objective for PhysInv-DiffFormer (Section III-F, Eq. (12)).

    L_total = L_seg + lambda_ring * L_Ring + lambda_can * L_DBSI + lambda_sdf * L_TSDF (+ auxiliary regularizers).
    """

    def __init__(
        self,
        lambda_ring: float = 0.35,
        lambda_can: float = 0.16,
        lambda_sdf: float = 0.10,
        tversky_alpha: float = 0.40,
        tversky_beta: float = 0.60,
        ring_radius_px: int = 3,
        orig_sample_weight: float = 2.0,
    ) -> None:
        super().__init__()
        self.lambda_ring = float(lambda_ring)
        self.lambda_can = float(lambda_can)
        self.lambda_sdf = float(lambda_sdf)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.ring_radius_px = int(ring_radius_px)
        self.orig_sample_weight = float(orig_sample_weight)

    def forward(
        self,
        outputs: Dict[str, object],
        batch: Dict[str, torch.Tensor],
        pair_flags: torch.Tensor,
        syn_flags: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        y = batch["y"].long()
        known = (y != 255).float()
        wall = (y == 1).float()
        core = batch["core"].bool()
        valid = batch["valid"].float()
        syn_mask = batch["is_syn"][:, None, None, None].float()
        alpha = batch["alpha"].float()
        dh = batch["height_delta"].float()

        # Re-balance original vs. synthetic tiles (6:1 ratio -> normalized sample weights)
        sw_raw = torch.where(
            batch["is_syn"],
            torch.ones_like(batch["is_syn"], dtype=torch.float32),
            torch.full_like(batch["is_syn"], self.orig_sample_weight, dtype=torch.float32),
        )
        sw = (sw_raw / sw_raw.mean().clamp_min(1e-6)).view(-1, 1, 1)

        # 1) Main segmentation loss L_seg: Cross-entropy + recall-weighted Tversky (0.4, 0.6)
        logits = outputs["logits"].float()
        ce_map = F.cross_entropy(logits, y, ignore_index=255, reduction="none")
        l_ce = _masked_mean(ce_map, known * sw)

        prob_wall = logits.softmax(dim=1)[:, 1] * known
        tp = (prob_wall * wall * sw).sum()
        fp = (prob_wall * (1.0 - wall) * known * sw).sum()
        fn = ((1.0 - prob_wall) * wall * sw).sum()
        l_tversky = 1.0 - (tp + 1.0) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1.0)
        l_seg = l_ce + l_tversky

        # 2) Contour-ring loss L_Ring
        l_ring = contour_ring_loss(ce_map, prob_wall, wall, known, sw, radius_px=self.ring_radius_px)

        # 3) Deep supervision, collapsed-ruin protection, and DSCF subspace/material regularization
        l_aux = torch.stack([
            _masked_mean(F.cross_entropy(v.float(), y, ignore_index=255, reduction="none"), known * sw)
            for v in outputs["aux_logits"]
        ]).mean()
        l_core = _masked_mean(
            F.binary_cross_entropy_with_logits(outputs["core_logits"][:, 0].float(), core.float(), reduction="none"),
            (core | (y == 1)).float() * sw,
        )
        coarse_m = outputs["coarse_margin"][:, 0].float()
        v4 = F.avg_pool2d(known[:, None], 4)[:, 0]
        occ4 = F.avg_pool2d(wall[:, None], 4)[:, 0] / v4.clamp_min(1e-6)
        l_coarse = _masked_mean(F.binary_cross_entropy_with_logits(coarse_m, occ4, reduction="none"), (v4 > 0.9).float() * sw)
        l_support = _masked_mean(
            F.binary_cross_entropy_with_logits(outputs["support_logits"][:, 0].float(), wall, reduction="none"),
            known * sw,
        )

        obs_ls, sub_ls, cons_ls, mat_ls = [], [], [], []
        for obs in outputs["stage_observations"]:
            shape = obs["alpha_logit"].shape[-2:]
            v_s = F.adaptive_avg_pool2d(valid, shape)
            ta = F.adaptive_avg_pool2d(alpha * valid, shape) / v_s.clamp_min(1e-6)
            th = F.adaptive_avg_pool2d(dh * valid, shape) / v_s.clamp_min(1e-6)
            elig = (v_s > 0.9).float() * syn_mask
            obs_ls.append(
                _masked_mean(F.binary_cross_entropy_with_logits(obs["alpha_logit"], ta, reduction="none"), elig)
                + _masked_mean(F.smooth_l1_loss(torch.log1p(obs["height"]), torch.log1p(th), reduction="none"), elig)
            )
            sub_ls.append(nuisance_subspace_loss(obs, syn_flags, alpha * valid))
            for feat in obs["content_features"]:
                x_n = F.normalize(feat.float(), dim=1).reshape(-1, 2, *feat.shape[1:])
                dist = (x_n[:, 0] - x_n[:, 1]).square().sum(dim=1)
                pv = (v_s.reshape(-1, 2, 1, *shape).amin(dim=1)[:, 0] > 0.9).float()
                cons_ls.append(_masked_mean(dist, pv * syn_flags[:, None, None].float()))
            for mat_logit in obs["material_logits"]:
                ms = mat_logit.shape[-2:]
                wm = (F.adaptive_avg_pool2d(wall[:, None], ms) > 0.9).float()
                cm = (F.adaptive_avg_pool2d(core[:, None].float(), ms) > 0.5).float()
                mat_ls.append(0.5 * (_masked_mean(F.softplus(-mat_logit), wm) + _masked_mean(F.softplus(mat_logit), cm)))

        # 4) Paired differential canopy loss L_DBSI (Eq. (11))
        l_dbsi = paired_differential_canopy_loss(outputs["h_canopy"], outputs["u_canopy"], batch, pair_flags)

        # 5) Auxiliary TSDF boundary geometry loss L_TSDF
        sdf_gt = batch["sdf"].float()
        sdf_pr = outputs["sdf"].float()
        band = ((known[:, None] > 0.5) & (sdf_gt.abs() < 0.75)).float() * sw[:, None]
        l_sdf = _masked_mean(F.smooth_l1_loss(sdf_pr, sdf_gt, beta=0.05, reduction="none"), band) + 0.20 * _masked_mean(
            F.smooth_l1_loss(sdf_pr, sdf_gt, beta=0.10, reduction="none"), known[:, None] * sw[:, None]
        )

        total = (
            l_seg
            + self.lambda_ring * l_ring
            + self.lambda_can * l_dbsi
            + self.lambda_sdf * l_sdf
            + 0.05 * (l_aux + l_core + l_coarse + l_support + torch.stack(obs_ls).mean() + torch.stack(mat_ls).mean())
            + 0.02 * (torch.stack(sub_ls).mean() + torch.stack(cons_ls).mean())
        )
        logs = {
            "total": float(total.detach().item()),
            "seg": float(l_seg.detach().item()),
            "ring": float(l_ring.detach().item()),
            "dbsi": float(l_dbsi.detach().item()),
            "sdf": float(l_sdf.detach().item()),
        }
        return total, logs


class MultiClassCanopyLoss(nn.Module):
    """Multi-class cross-entropy + weak ground-referenced canopy supervision (ISPRS Potsdam & IGN FLAIR-1)."""

    def __init__(
        self,
        canopy_classes: Tuple[int, ...] = (3,),
        bare_classes: Tuple[int, ...] = (0, 1, 4),
        lambda_can: float = 0.14,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.canopy_classes = tuple(int(c) for c in canopy_classes)
        self.bare_classes = tuple(int(c) for c in bare_classes)
        self.lambda_can = float(lambda_can)
        self.ignore_index = int(ignore_index)

    def forward(
        self,
        outputs: Dict[str, object],
        target: torch.Tensor,
        z_obs: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = outputs["logits"].float()
        l_seg = F.cross_entropy(logits, target.long(), ignore_index=self.ignore_index)
        l_aux = (
            torch.stack([F.cross_entropy(a.float(), target.long(), ignore_index=self.ignore_index) for a in outputs["aux_logits"]]).mean()
            if "aux_logits" in outputs
            else logits.new_tensor(0.0)
        )

        # Weak ground-referenced canopy supervision: h_gt = max(0, Z_obs - Z_floor) on canopy, 0 on bare classes
        vf = valid.float() * (target[:, None] != self.ignore_index).float()
        can_mask = torch.zeros_like(vf)
        for cid in self.canopy_classes:
            can_mask = torch.maximum(can_mask, (target[:, None] == cid).float())
        bare_mask = torch.zeros_like(vf)
        for cid in self.bare_classes:
            bare_mask = torch.maximum(bare_mask, (target[:, None] == cid).float())

        z_floor = F.avg_pool2d(z_obs.float() * bare_mask * vf, 31, 1, 15) / F.avg_pool2d(bare_mask * vf, 31, 1, 15).clamp_min(1e-4)
        h_gt = (z_obs.float() - z_floor).clamp_min(0.0)
        h_pred = outputs["h_canopy"].float()
        l_can = _masked_mean(F.smooth_l1_loss(h_pred, h_gt, beta=0.5, reduction="none"), can_mask * vf) + 0.5 * _masked_mean(
            h_pred, bare_mask * vf
        )

        total = l_seg + 0.1 * l_aux + self.lambda_can * l_can
        return total, {"total": float(total.detach().item()), "seg": float(l_seg.detach().item()), "can": float(l_can.detach().item())}
