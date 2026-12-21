"""Evaluation metrics for LaiyuanGW-Syn and zero-shot LaiyuanGW-Real mosaics (Section V-A3)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt


def _extract_boundary(mask: np.ndarray, known: np.ndarray | None = None) -> np.ndarray:
    """Extract 4-neighbor inner boundary pixels strictly across known neighboring pixels."""
    m = mask.astype(bool)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    k = np.ones_like(m, dtype=bool) if known is None else known.astype(bool)
    edge = np.zeros_like(m, dtype=bool)
    dif_h = (m[:, 1:] != m[:, :-1]) & k[:, 1:] & k[:, :-1]
    edge[:, 1:] |= m[:, 1:] & dif_h
    edge[:, :-1] |= m[:, :-1] & dif_h
    dif_v = (m[1:, :] != m[:-1, :]) & k[1:, :] & k[:-1, :]
    edge[1:, :] |= m[1:, :] & dif_v
    edge[:-1, :] |= m[:-1, :] & dif_v
    return edge


def _euclidean_disk(tol_px: int) -> np.ndarray:
    yy, xx = np.ogrid[-tol_px : tol_px + 1, -tol_px : tol_px + 1]
    return (xx * xx + yy * yy) <= tol_px * tol_px


def compute_boundary_f1_counts(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    tol_px: int = 2,
) -> Tuple[int, int, int, int]:
    """Return (pred_hit, pred_total, gt_hit, gt_total) at 2-pixel Euclidean tolerance."""
    v = valid.astype(bool)
    pe = _extract_boundary(pred & v, v)
    ge = _extract_boundary(gt & v, v)

    disk = _euclidean_disk(tol_px)
    pe_dil = binary_dilation(pe, structure=disk) if pe.any() else pe
    ge_dil = binary_dilation(ge, structure=disk) if ge.any() else ge

    return int((pe & ge_dil).sum()), int(pe.sum()), int((ge & pe_dil).sum()), int(ge.sum())


def compute_capped_assd(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    pixel_size_m: float = 0.10,
    cap_m: float = 10.0,
) -> float:
    """Compute capped all-edge Average Symmetric Surface Distance (ASSD) in centimeters."""
    v = valid.astype(bool)
    pe = _extract_boundary(pred & v, v)
    ge = _extract_boundary(gt & v, v)
    has_p, has_g = bool(pe.any()), bool(ge.any())
    if not has_p and not has_g:
        return 0.0
    if not has_p or not has_g:
        return cap_m * 100.0

    d_to_g = np.minimum(distance_transform_edt(~ge) * pixel_size_m, cap_m)
    d_to_p = np.minimum(distance_transform_edt(~pe) * pixel_size_m, cap_m)
    return float(np.concatenate([d_to_g[pe], d_to_p[ge]]).mean() * 100.0)


class BinaryHeritageMeter:
    """Pooled pixel, 4-neighbor boundary, collapsed-ruin FPR, and canopy height MAE accumulator."""

    def __init__(self, tol_px: int = 2) -> None:
        self.tol_px = int(tol_px)
        self._disk = _euclidean_disk(self.tol_px)
        self.tp = self.fp = self.fn = 0
        self.core_fp = self.core_total = 0
        self.p_hit = self.p_tot = self.g_hit = self.g_tot = 0
        self.op_hit = self.op_tot = self.og_hit = self.og_tot = 0
        self.h_abs_sum = 0.0
        self.h_count = 0

    def update(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        valid: np.ndarray,
        core: np.ndarray | None = None,
        h_pred: np.ndarray | None = None,
        h_gt: np.ndarray | None = None,
        alpha: np.ndarray | None = None,
    ) -> None:
        valid_b = valid.astype(bool)
        known = valid_b & (gt != 255)
        p = pred.astype(bool) & known
        g = (gt == 1) & known
        self.tp += int((p & g).sum())
        self.fp += int((p & ~g).sum())
        self.fn += int((~p & g).sum())

        if core is not None:
            c = core.astype(bool) & known
            self.core_fp += int((p & c).sum())
            self.core_total += int(c.sum())

        pe = _extract_boundary(p, known)
        ge = _extract_boundary(g, known)
        pe_dil = binary_dilation(pe, structure=self._disk) if pe.any() else pe
        ge_dil = binary_dilation(ge, structure=self._disk) if ge.any() else ge
        self.p_hit += int((pe & ge_dil).sum())
        self.p_tot += int(pe.sum())
        self.g_hit += int((ge & pe_dil).sum())
        self.g_tot += int(ge.sum())

        if alpha is not None:
            occ_bf = alpha >= 0.5
            ope = pe & occ_bf
            oge = ge & occ_bf
            ope_dil = binary_dilation(ope, structure=self._disk) if ope.any() else ope
            oge_dil = binary_dilation(oge, structure=self._disk) if oge.any() else oge
            self.op_hit += int((ope & oge_dil).sum())
            self.op_tot += int(ope.sum())
            self.og_hit += int((oge & ope_dil).sum())
            self.og_tot += int(oge.sum())

        if h_pred is not None and h_gt is not None and alpha is not None:
            occ_h = valid_b & (alpha >= 0.25)
            if occ_h.any():
                self.h_abs_sum += float(np.abs(h_pred[occ_h] - h_gt[occ_h]).sum())
                self.h_count += int(occ_h.sum())

    def compute(self) -> Dict[str, float]:
        eps = 1e-9
        prec = self.tp / (self.tp + self.fp + eps)
        rec = self.tp / (self.tp + self.fn + eps)
        f1 = 2.0 * prec * rec / (prec + rec + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        bp = self.p_hit / (self.p_tot + eps)
        br = self.g_hit / (self.g_tot + eps)
        bf1 = 2.0 * bp * br / (bp + br + eps)
        obp = self.op_hit / (self.op_tot + eps)
        obr = self.og_hit / (self.og_tot + eps)
        occ_bf1 = 2.0 * obp * obr / (obp + obr + eps) if (self.op_tot + self.og_tot) > 0 else 0.0
        core_fpr = self.core_fp / (self.core_total + eps) if self.core_total > 0 else 0.0
        mae_h = self.h_abs_sum / self.h_count if self.h_count > 0 else float("nan")
        return {
            "IoU": round(iou * 100.0, 2),
            "F1": round(f1 * 100.0, 2),
            "Precision": round(prec * 100.0, 2),
            "Recall": round(rec * 100.0, 2),
            "BF1": round(bf1 * 100.0, 2),
            "occ_BF1": round(occ_bf1 * 100.0, 2),
            "FPR_core": round(core_fpr * 100.0, 2),
            "MAE_h_m": round(mae_h, 4) if math.isfinite(mae_h) else float("nan"),
        }


def _disk_offsets(radius: int) -> list[tuple[int, int]]:
    return [
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dx * dx + dy * dy <= radius * radius
    ]


def _expand_offsets(arr: np.ndarray, offsets: list[tuple[int, int]]) -> np.ndarray:
    out = arr.copy()
    ny, nx = arr.shape
    for dy, dx in offsets:
        if dy == 0 and dx == 0:
            continue
        out[max(dy, 0) : min(ny + dy, ny), max(dx, 0) : min(nx + dx, nx)] |= arr[
            max(-dy, 0) : min(ny - dy, ny), max(-dx, 0) : min(nx - dx, nx)
        ]
    return out


def _pad_block_field(
    field: Dict[Tuple[int, int], np.ndarray],
    key: Tuple[int, int],
    outside: object,
    size: int = 256,
    halo: int = 4,
) -> np.ndarray:
    kx, ky = key
    arr = np.full((size + 2 * halo, size + 2 * halo), outside, dtype=field[key].dtype)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            adj = field.get((kx + dx, ky - dy))
            if adj is None:
                continue
            left = halo + dx * size
            top = halo + dy * size
            l, u = max(0, left), max(0, top)
            r, v = min(arr.shape[1], left + size), min(arr.shape[0], top + size)
            arr[u:v, l:r] = adj[u - top : v - top, l - left : r - left]
    return arr


def evaluate_real_forest_mosaic(
    pred_masks: Dict[str, np.ndarray],
    valid_masks: Dict[str, np.ndarray],
    data_root: Path,
    pixel_size_m: float = 0.10,
    cap_m: float = 10.0,
) -> Dict[str, float]:
    """Evaluate zero-shot LaiyuanGW-Real predictions under the exact paper north-up mosaic protocol.

    Protocol (matching Tables I, IV, V, and VIII):
    1. Deduplicate all 259 wall-aligned tiles onto a shared 0.10 m north-up local-metric block grid
       (256 x 256 blocks), assigning each overlapping pixel to its most central valid crop
       (largest minimum margin to tile edges).
    2. Rasterize `test_real/annotations/LaiyuanGW_Real_GT.shp` at pixel centers (`all_touched=False`)
       restricted to valid mosaic pixels.
    3. Pad every active block with a 4-pixel halo from adjacent blocks, extract 4-connected valid
       boundaries (`r=1` disk against valid background), compute pooled pixel IoU/F1/Precision/Recall
       and 2-pixel (`r=2` disk) BF1, and compute global all-edge bidirectional ASSD capped at `cap_m`
       via exact Euclidean nearest neighbors (`scipy.spatial.cKDTree`).
    """
    from collections import defaultdict

    import fiona
    import shapely
    from affine import Affine
    from rasterio.features import rasterize
    from scipy.spatial import cKDTree
    from shapely.geometry import box, shape

    tile_size = 256
    halo = 4
    mid = (slice(halo, -halo), slice(halo, -halo))
    d1 = _disk_offsets(1)
    d2 = _disk_offsets(2)

    local_tf_path = data_root / "metadata" / "real259_local_transforms.json"
    meta = json.loads(local_tf_path.read_text(encoding="utf-8"))
    gt_shp = data_root / "test_real" / "annotations" / "LaiyuanGW_Real_GT.shp"
    with fiona.open(gt_shp) as src:
        raw_geoms = [shape(feat["geometry"]) for feat in src if feat["geometry"] is not None]
    gt_geoms = [shapely.make_valid(g) if not g.is_valid else g for g in raw_geoms if not g.is_empty]
    gt_tree = shapely.STRtree(gt_geoms)

    # 1. Assign each north-up mosaic pixel to the most central valid tile crop
    block_entries: Dict[Tuple[int, int], list] = defaultdict(list)
    ordered_valid: list[np.ndarray] = []
    ordered_pred: list[np.ndarray] = []
    block_span = tile_size * pixel_size_m

    for item in meta:
        tid = item["tile_id"]
        if tid not in pred_masks or tid not in valid_masks:
            continue
        idx = len(ordered_pred)
        tf = Affine(*item["affine"])
        ordered_valid.append(valid_masks[tid].astype(bool))
        ordered_pred.append(pred_masks[tid].astype(bool))
        corners = np.array([tf * pt for pt in ((0, 0), (tile_size, 0), (tile_size, tile_size), (0, tile_size))])
        lo = np.floor(corners.min(axis=0) / block_span).astype(int)
        hi = np.floor(corners.max(axis=0) / block_span).astype(int)
        inv_tf = ~tf
        for bx in range(lo[0], hi[0] + 1):
            for by in range(lo[1], hi[1] + 1):
                block_entries[(bx, by)].append((idx, inv_tf))

    if not ordered_pred:
        raise ValueError("No matching LaiyuanGW-Real predictions found for mosaic evaluation.")

    flat_pred = np.concatenate([m.reshape(-1) for m in ordered_pred])
    rr, cc = np.indices((tile_size, tile_size))
    offset_x = (cc + 0.5) * pixel_size_m
    offset_y = -(rr + 0.5) * pixel_size_m

    sources: Dict[Tuple[int, int], np.ndarray] = {}
    truth: Dict[Tuple[int, int], np.ndarray] = {}

    for (bx, by), entries in sorted(block_entries.items()):
        x_left = bx * block_span
        y_top = (by + 1) * block_span
        gx = x_left + offset_x
        gy = y_top + offset_y
        best = np.full((tile_size, tile_size), -1.0, dtype=np.float32)
        source = np.full((tile_size, tile_size), -1, dtype=np.int32)
        for idx, inv_tf in entries:
            col, row = inv_tf * (gx, gy)
            inside = (col >= 0.0) & (col < tile_size) & (row >= 0.0) & (row < tile_size)
            c = np.clip(np.floor(col).astype(int), 0, tile_size - 1)
            r = np.clip(np.floor(row).astype(int), 0, tile_size - 1)
            inside &= ordered_valid[idx][r, c]
            margin = np.minimum.reduce([col, tile_size - col, row, tile_size - row])
            take = inside & (margin > best)
            best[take] = margin[take]
            source[take] = idx * (tile_size * tile_size) + r[take] * tile_size + c[take]

        if not (source >= 0).any():
            continue

        blk_tf = Affine(pixel_size_m, 0.0, x_left, 0.0, -pixel_size_m, y_top)
        key = (round(blk_tf.c / block_span), round(blk_tf.f / block_span))
        sources[key] = source

        b_poly = box(x_left, y_top - block_span, x_left + block_span, y_top)
        inds = gt_tree.query(b_poly, predicate="intersects")
        if len(inds):
            burned = rasterize(
                [(gt_geoms[int(i)], 1) for i in inds],
                out_shape=(tile_size, tile_size),
                transform=blk_tf,
                all_touched=False,
                dtype="uint8",
            ).astype(bool)
        else:
            burned = np.zeros((tile_size, tile_size), dtype=bool)
        truth[key] = burned & (source >= 0)

    # 2. Compute halo-padded pooled pixel, BF1@2px, and global capped ASSD
    gt_px = pr_px = tp_px = 0
    ge_tot = pe_tot = ge_hit = pe_hit = 0
    gt_coords: list[np.ndarray] = []
    pr_coords: list[np.ndarray] = []

    for kx, ky in sorted(sources):
        src_pad = _pad_block_field(sources, (kx, ky), -1, size=tile_size, halo=halo)
        valid_pad = src_pad >= 0
        gt_pad = _pad_block_field(truth, (kx, ky), False, size=tile_size, halo=halo)
        pr_pad = valid_pad & flat_pred[np.maximum(src_pad, 0)]

        gt_edge = gt_pad & _expand_offsets(valid_pad & (~gt_pad), d1)
        pr_edge = pr_pad & _expand_offsets(valid_pad & (~pr_pad), d1)
        g0, p0 = gt_edge[mid], pr_edge[mid]

        gt_mid, pr_mid = gt_pad[mid], pr_pad[mid]
        gt_px += int(gt_mid.sum())
        pr_px += int(pr_mid.sum())
        tp_px += int((gt_mid & pr_mid).sum())
        ge_tot += int(g0.sum())
        pe_tot += int(p0.sum())
        ge_hit += int((gt_edge & _expand_offsets(pr_edge, d2))[mid].sum())
        pe_hit += int((pr_edge & _expand_offsets(gt_edge, d2))[mid].sum())

        if g0.any():
            r_idx, c_idx = np.nonzero(g0)
            gt_coords.append(np.column_stack((r_idx - ky * tile_size, c_idx + kx * tile_size)))
        if p0.any():
            r_idx, c_idx = np.nonzero(p0)
            pr_coords.append(np.column_stack((r_idx - ky * tile_size, c_idx + kx * tile_size)))

    eps = 1e-9
    prec = tp_px / (pr_px + eps)
    rec = tp_px / (gt_px + eps)
    f1 = 2.0 * tp_px / (gt_px + pr_px + eps)
    iou = tp_px / (gt_px + pr_px - tp_px + eps)
    bp = pe_hit / (pe_tot + eps)
    br = ge_hit / (ge_tot + eps)
    bf1 = 2.0 * bp * br / (bp + br + eps)

    if gt_coords and pr_coords:
        gg = np.concatenate(gt_coords, axis=0)
        pp = np.concatenate(pr_coords, axis=0)
        d_pg = cKDTree(gg).query(pp)[0] * pixel_size_m
        d_gp = cKDTree(pp).query(gg)[0] * pixel_size_m
        assd_cm = float(np.minimum(np.concatenate([d_pg, d_gp]), cap_m).mean() * 100.0)
    elif not gt_coords and not pr_coords:
        assd_cm = 0.0
    else:
        assd_cm = cap_m * 100.0

    return {
        "IoU": round(iou * 100.0, 2),
        "F1": round(f1 * 100.0, 2),
        "Precision": round(prec * 100.0, 2),
        "Recall": round(rec * 100.0, 2),
        "BF1": round(bf1 * 100.0, 2),
        "ASSD_cm": round(assd_cm, 2),
    }
