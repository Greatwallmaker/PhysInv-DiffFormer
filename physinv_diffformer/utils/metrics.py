"""Evaluation metrics for LaiyuanGW-Syn and zero-shot LaiyuanGW-Real mosaics (Section V-A3)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt


def _extract_boundary(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    return m ^ binary_erosion(m, structure=np.ones((3, 3), dtype=bool), border_value=0)


def compute_boundary_f1_counts(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    tol_px: int = 2,
) -> Tuple[int, int, int, int]:
    """Return (pred_hit, pred_total, gt_hit, gt_total) at 2-pixel tolerance."""
    v = valid.astype(bool)
    pe = _extract_boundary(pred & v) & v
    ge = _extract_boundary(gt & v) & v

    yy, xx = np.ogrid[-tol_px : tol_px + 1, -tol_px : tol_px + 1]
    disk = (xx * xx + yy * yy) <= tol_px * tol_px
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
    pe = _extract_boundary(pred & v) & v
    ge = _extract_boundary(gt & v) & v
    has_p, has_g = bool(pe.any()), bool(ge.any())
    if not has_p and not has_g:
        return 0.0
    if not has_p or not has_g:
        return cap_m * 100.0

    d_to_g = np.minimum(distance_transform_edt(~ge) * pixel_size_m, cap_m)
    d_to_p = np.minimum(distance_transform_edt(~pe) * pixel_size_m, cap_m)
    return float(np.concatenate([d_to_g[pe], d_to_p[ge]]).mean() * 100.0)


class BinaryHeritageMeter:
    """Pooled pixel, boundary, collapsed-ruin FPR, and canopy height MAE accumulator."""

    def __init__(self, tol_px: int = 2) -> None:
        self.tol_px = int(tol_px)
        self.tp = self.fp = self.fn = 0
        self.core_fp = self.core_total = 0
        self.p_hit = self.p_tot = self.g_hit = self.g_tot = 0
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
        v = valid.astype(bool) & (gt != 255)
        p = pred.astype(bool) & v
        g = (gt == 1) & v
        self.tp += int((p & g).sum())
        self.fp += int((p & ~g).sum())
        self.fn += int((~p & g).sum())

        if core is not None:
            c = core.astype(bool) & v
            self.core_fp += int((p & c).sum())
            self.core_total += int(c.sum())

        ph, pt, gh, gt_n = compute_boundary_f1_counts(p, g, v, tol_px=self.tol_px)
        self.p_hit += ph
        self.p_tot += pt
        self.g_hit += gh
        self.g_tot += gt_n

        if h_pred is not None and h_gt is not None and alpha is not None:
            occ = v & (alpha > 0.1)
            if occ.any():
                self.h_abs_sum += float(np.abs(h_pred[occ] - h_gt[occ]).sum())
                self.h_count += int(occ.sum())

    def compute(self) -> Dict[str, float]:
        eps = 1e-9
        prec = self.tp / (self.tp + self.fp + eps)
        rec = self.tp / (self.tp + self.fn + eps)
        f1 = 2.0 * prec * rec / (prec + rec + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        bp = self.p_hit / (self.p_tot + eps)
        br = self.g_hit / (self.g_tot + eps)
        bf1 = 2.0 * bp * br / (bp + br + eps)
        core_fpr = self.core_fp / (self.core_total + eps) if self.core_total > 0 else 0.0
        mae_h = self.h_abs_sum / self.h_count if self.h_count > 0 else float("nan")
        return {
            "IoU": round(iou * 100.0, 2),
            "F1": round(f1 * 100.0, 2),
            "Precision": round(prec * 100.0, 2),
            "Recall": round(rec * 100.0, 2),
            "BF1": round(bf1 * 100.0, 2),
            "FPR_core": round(core_fpr * 100.0, 2),
            "MAE_h_m": round(mae_h, 4) if math.isfinite(mae_h) else float("nan"),
        }


def evaluate_real_forest_mosaic(
    pred_masks: Dict[str, np.ndarray],
    valid_masks: Dict[str, np.ndarray],
    data_root: Path,
    pixel_size_m: float = 0.10,
    cap_m: float = 10.0,
) -> Dict[str, float]:
    """Evaluate zero-shot LaiyuanGW-Real predictions on deduplicated north-up 0.10 m mosaics.

    Projects predicted wall-aligned tiles onto scene-level north-up EPSG:4547 grids and scores
    directly against the LiDAR-verified vector polygons (`test_real/annotations/LaiyuanGW_Real_GT.shp`).
    """
    import fiona
    from affine import Affine
    from rasterio.features import rasterize
    from rasterio.warp import Resampling, reproject
    from shapely.geometry import shape

    meta = json.loads((data_root / "metadata" / "real259_geo_transforms.json").read_text(encoding="utf-8"))
    gt_shp = data_root / "test_real" / "annotations" / "LaiyuanGW_Real_GT.shp"
    with fiona.open(gt_shp) as src:
        gt_geoms = [shape(feat["geometry"]) for feat in src if feat["geometry"] is not None]

    scenes: Dict[str, list] = {}
    for item in meta:
        scenes.setdefault(item["scene_id"], []).append(item)

    meter = BinaryHeritageMeter(tol_px=2)
    assd_vals = []
    for scene_id, items in sorted(scenes.items()):
        xs, ys = [], []
        for it in items:
            tf = Affine(*it["affine"])
            for cx, cy in ((0, 0), (256, 0), (0, 256), (256, 256)):
                gx, gy = tf * (cx, cy)
                xs.append(gx)
                ys.append(gy)
        min_x = math.floor(min(xs) / pixel_size_m) * pixel_size_m
        max_x = math.ceil(max(xs) / pixel_size_m) * pixel_size_m
        min_y = math.floor(min(ys) / pixel_size_m) * pixel_size_m
        max_y = math.ceil(max(ys) / pixel_size_m) * pixel_size_m
        w = int(round((max_x - min_x) / pixel_size_m))
        h = int(round((max_y - min_y) / pixel_size_m))
        dst_tf = Affine(pixel_size_m, 0.0, min_x, 0.0, -pixel_size_m, max_y)

        pred_sum = np.zeros((h, w), dtype=np.float32)
        valid_cnt = np.zeros((h, w), dtype=np.float32)
        for it in items:
            tid = it["tile_id"]
            if tid not in pred_masks:
                continue
            src_tf = Affine(*it["affine"])
            txs, tys = zip(*(src_tf * pt for pt in ((0, 0), (256, 0), (0, 256), (256, 256))))
            c0 = max(0, int(math.floor((min(txs) - min_x) / pixel_size_m)) - 1)
            c1 = min(w, int(math.ceil((max(txs) - min_x) / pixel_size_m)) + 1)
            r0 = max(0, int(math.floor((max_y - max(tys)) / pixel_size_m)) - 1)
            r1 = min(h, int(math.ceil((max_y - min(tys)) / pixel_size_m)) + 1)
            win_h, win_w = r1 - r0, c1 - c0
            if win_h <= 0 or win_w <= 0:
                continue
            win_tf = dst_tf * Affine.translation(c0, r0)
            tmp_p = np.zeros((win_h, win_w), dtype=np.float32)
            tmp_v = np.zeros((win_h, win_w), dtype=np.float32)
            reproject(
                pred_masks[tid].astype(np.float32), tmp_p,
                src_transform=src_tf, src_crs="EPSG:4547",
                dst_transform=win_tf, dst_crs="EPSG:4547",
                resampling=Resampling.nearest,
            )
            reproject(
                valid_masks[tid].astype(np.float32), tmp_v,
                src_transform=src_tf, src_crs="EPSG:4547",
                dst_transform=win_tf, dst_crs="EPSG:4547",
                resampling=Resampling.nearest,
            )
            pred_sum[r0:r1, c0:c1] += tmp_p * tmp_v
            valid_cnt[r0:r1, c0:c1] += tmp_v

        mosaic_valid = valid_cnt > 0.5
        mosaic_pred = (pred_sum / np.maximum(valid_cnt, 1.0)) >= 0.5
        mosaic_gt = rasterize(
            [(g, 1) for g in gt_geoms],
            out_shape=(h, w),
            transform=dst_tf,
            all_touched=False,
            dtype="uint8",
        )
        meter.update(mosaic_pred, mosaic_gt, mosaic_valid)
        if (mosaic_gt == 1).any() or (mosaic_pred & mosaic_valid).any():
            assd_vals.append(compute_capped_assd(mosaic_pred, mosaic_gt == 1, mosaic_valid, pixel_size_m, cap_m))

    res = meter.compute()
    res.pop("FPR_core", None)
    res.pop("MAE_h_m", None)
    res["ASSD_cm"] = round(float(np.mean(assd_vals)), 2) if assd_vals else float("nan")
    return res
