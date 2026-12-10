"""Root/canopy-coupled RGB and DSM vegetation synthesis, version 20261017.2.

Only NumPy and Pillow are required. Input DSM values are absolute metres;
non-finite values remain unchanged. Label generation is deliberately outside
this module: target_region is an insertion ROI, never an output wall mask.
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
from PIL import Image, ImageFilter

VERSION = "root_canopy_joint_20261017.2"
SEVERITIES = {"light": (0.25, 0.35), "medium": (0.45, 0.60), "heavy": (0.70, 0.82)}


def _smooth(a, radius):
    """Float-preserving Gaussian blur via affine uint16-free Pillow scaling."""
    a = np.asarray(a, np.float32)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-8:
        return a.copy()
    im = Image.fromarray(np.rint((a - lo) * (255.0 / (hi - lo))).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(float(radius))), np.float32) * ((hi - lo) / 255.0) + lo


def _field(rng, shape, cell):
    h, w = shape
    a = rng.random((max(2, math.ceil(h / cell)), max(2, math.ceil(w / cell)))).astype(np.float32)
    return np.asarray(Image.fromarray(a).resize((w, h), Image.Resampling.BICUBIC), np.float32).clip(0, 1)


def _green(rgb):
    r, g, b = np.asarray(rgb, np.float32).transpose(2, 0, 1)
    return (g > r * 1.025) & (g > b * 1.10) & (2 * g - r - b > 12) & (g > 25)


def _texture(rgb, donor_rgb, rng, shape):
    """Use a real vegetation patch when available, with an explicit fallback."""
    donor = np.asarray(rgb if donor_rgb is None else donor_rgb, np.uint8)
    if donor.ndim != 3 or donor.shape[2] != 3:
        raise ValueError("donor_rgb must be an HWC RGB array")
    green = _green(donor)
    dh, dw = green.shape
    side = max(8, min(64, dh, dw))
    candidates = []
    step = max(4, side // 3)
    for y in range(0, max(1, dh - side + 1), step):
        for x in range(0, max(1, dw - side + 1), step):
            candidates.append((float(green[y:y + side, x:x + side].mean()), y, x))
    candidates.sort(reverse=True)
    pool = candidates[:min(8, len(candidates))]
    score, y, x = pool[int(rng.integers(len(pool)))]
    patch = donor[y:y + side, x:x + side].copy()
    if score >= 0.35:
        mode = "external_vegetation_patch" if donor_rgb is not None else "same_crop_vegetation_patch"
        # Fill small non-vegetation holes with sampled real leaf colours so that
        # stone/soil from the donor cannot become an inserted canopy object.
        m = _green(patch)
        colours = patch[m]
        if len(colours):
            patch[~m] = colours[rng.integers(len(colours), size=(~m).sum())]
    else:
        mode = "procedural_fallback_no_clean_green_patch"
        colours = donor[green]
        base = np.median(colours, axis=0) if len(colours) >= 32 else np.array([78., 95., 49.])
        coarse = _field(rng, (side, side), 7)
        fine = _field(rng, (side, side), 2)
        shade = (0.58 + 0.65 * coarse + 0.28 * fine)[..., None]
        patch = np.clip(base[None, None] * shade, 0, 255).astype(np.uint8)
    patch = np.rot90(patch, int(rng.integers(4)))
    if rng.random() < 0.5:
        patch = patch[:, ::-1]
    # Preserve foliage texture at a useful scale. Mirrored periodic extension
    # matches both ends of each period, avoiding rectangular copy-paste seams.
    scale = float(rng.uniform(0.75, 1.6))
    tw, th = max(8, round(patch.shape[1] * scale)), max(8, round(patch.shape[0] * scale))
    patch = np.asarray(Image.fromarray(patch).resize((tw, th), Image.Resampling.BICUBIC))
    mirrored = np.concatenate([patch, patch[:, ::-1]], axis=1)
    mirrored = np.concatenate([mirrored, mirrored[::-1]], axis=0).astype(np.float32)
    tiled = _periodic_texture(mirrored, shape, rng)
    second = _periodic_texture(np.rot90(mirrored, 2), shape, rng)
    blend = _field(rng, shape, 40)[..., None]
    return tiled * blend + second * (1 - blend), {"texture_source": mode, "donor_green_fraction": score,
                                                 "texture_sampling": "mirror_periodic_smooth_warp_v2"}


def _periodic_texture(tile, shape, rng):
    """Smooth coordinate warp and bilinear periodic sampling, without roll seams."""
    h, w = shape
    th, tw = tile.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    xx += float(rng.uniform(0, tw)) + (_field(rng, shape, 35) - 0.5) * tw * 0.15
    yy += float(rng.uniform(0, th)) + (_field(rng, shape, 35) - 0.5) * th * 0.15
    xfloor, yfloor = np.floor(xx), np.floor(yy)
    fx, fy = (xx - xfloor)[..., None], (yy - yfloor)[..., None]
    x0, y0 = xfloor.astype(np.int32) % tw, yfloor.astype(np.int32) % th
    x1, y1 = (x0 + 1) % tw, (y0 + 1) % th
    return ((1 - fy) * ((1 - fx) * tile[y0, x0] + fx * tile[y0, x1])
            + fy * ((1 - fx) * tile[y1, x0] + fx * tile[y1, x1]))


def _put_crown(density, envelope, center, radius_a, radius_b, angle, peak, amplitude):
    """Compact anisotropic crown splat; max-envelope does not stack plant heights."""
    cy, cx = center
    reach = int(math.ceil(max(radius_a, radius_b) * 1.8))
    h, w = density.shape
    x0, x1 = max(0, int(cx) - reach), min(w, int(cx) + reach + 1)
    y0, y1 = max(0, int(cy) - reach), min(h, int(cy) + reach + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    c, s = math.cos(angle), math.sin(angle)
    u, v = c * dx + s * dy, -s * dx + c * dy
    q = (u / radius_a) ** 2 + (v / radius_b) ** 2
    crown = np.exp(-1.7 * q) * np.maximum(0, 1 - q / 3.24)
    density[y0:y1, x0:x1] += crown * amplitude
    np.maximum(envelope[y0:y1, x0:x1], peak * np.sqrt(crown), out=envelope[y0:y1, x0:x1])


def synthesize(rgb, dsm, target_region, angle_rad, rng, donor_rgb=None,
               severity="medium", phenotype="grass", pixel_size_m=0.1):
    """Return RGB, DSM, alpha, height_delta, shadow and provenance metadata.

    angle_rad is the wall tangent in image coordinates (x right, y down).
    The same severity/phenotype schedule must be used for intact and collapsed
    ROIs. A shared RNG seed permits exact replay on two geometries with the same
    insertion ROI; do not choose parameters using the semantic class.
    """
    rgb = np.asarray(rgb)
    dsm = np.asarray(dsm, np.float32)
    region = np.asarray(target_region, bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or dsm.shape != rgb.shape[:2] or region.shape != dsm.shape:
        raise ValueError("Shapes must be RGB HWC and DSM/ROI HW")
    if rgb.dtype != np.uint8:
        raise ValueError("RGB must be uint8")
    if severity not in SEVERITIES or phenotype not in ("grass", "shrub"):
        raise ValueError("Unsupported severity or phenotype")
    if not np.isfinite(pixel_size_m) or pixel_size_m <= 0:
        raise ValueError("pixel_size_m must be positive")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a NumPy Generator")
    valid = np.isfinite(dsm)
    region = region & valid
    state_hash = hashlib.sha256(json.dumps(rng.bit_generator.state, sort_keys=True, default=str).encode()).hexdigest()
    metadata = {"version": VERSION, "severity": severity, "phenotype": phenotype,
                "pixel_size_m": float(pixel_size_m), "angle_rad": float(angle_rad),
                "rng_state_sha256": state_hash, "label_changed": False,
                "geometry_policy": "original_observed_DSM_plus_nonnegative_canopy_only"}
    shape = dsm.shape
    zero = np.zeros(shape, np.float32)
    if not region.any():
        metadata.update({"status": "empty_target", "target_coverage": 0.0, "actual_target_coverage": 0.0})
        return {"rgb": rgb.copy(), "dsm": dsm.copy(), "alpha": zero.copy(), "height_delta": zero.copy(), "shadow": zero.copy(), "metadata": metadata}

    desired = float(rng.uniform(*SEVERITIES[severity]))
    # Growth forms overlap in their parameter ranges. Category is never read.
    growth_mode = str(rng.choice(["attached", "edge_crossing", "scattered_seams"], p=[0.30, 0.50, 0.20]))
    plant_scale = float(rng.uniform(0.75, 1.30))
    is_grass = phenotype == "grass"
    base_radius_m = (0.65 if is_grass else 1.20) * plant_scale
    radius = float(np.clip(base_radius_m / pixel_size_m, 3.5, 35))
    eroded = np.asarray(Image.fromarray(region.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(3))) > 0
    edge = region & ~eroded
    expanded = _smooth(region.astype(np.float32), max(1.5, radius * 0.55)) > 0.06
    outer = expanded & ~region & valid
    pools = [np.argwhere(region), np.argwhere(edge), np.argwhere(outer)]
    pools = [p if len(p) else pools[0] for p in pools]
    probabilities = {"attached": [0.55, 0.35, 0.10], "edge_crossing": [0.25, 0.50, 0.25],
                     "scattered_seams": [0.75, 0.20, 0.05]}[growth_mode]
    n_roots = int(np.clip(region.sum() / (math.pi * radius * radius) * (2.2 + desired), 8, 1800))
    density, envelope = zero.copy(), zero.copy()
    root_counts = [0, 0, 0]
    max_peak = 0.0
    for _ in range(n_roots):
        k = int(rng.choice(3, p=probabilities))
        root_counts[k] += 1
        cy, cx = pools[k][int(rng.integers(len(pools[k])))]
        direction = float(angle_rad + rng.normal(0, 0.40 if is_grass else 0.75))
        a = radius * float(rng.uniform(0.75, 1.65))
        b = radius * float(rng.uniform(0.42, 0.85) if is_grass else rng.uniform(0.65, 1.15))
        peak = float(rng.uniform(0.18, 0.70) if is_grass else rng.uniform(0.65, 2.15))
        max_peak = max(max_peak, peak)
        amplitude = float(rng.uniform(0.70, 1.30))
        _put_crown(density, envelope, (cy, cx), a, b, direction, peak, amplitude)
        # Side lobes share one root and height budget; their irregular contours
        # prevent an obvious circular copy-paste boundary.
        for j in (-1, 1):
            off = a * float(rng.uniform(0.35, 0.85)) * j
            cross = b * float(rng.uniform(-0.6, 0.6))
            ly = cy + math.sin(direction) * off + math.cos(direction) * cross
            lx = cx + math.cos(direction) * off - math.sin(direction) * cross
            _put_crown(density, envelope, (ly, lx), a * 0.65, b * 0.70,
                       direction + float(rng.normal(0, 0.4)), peak * 0.72, amplitude * 0.7)

    coarse, fine = _field(rng, shape, 13), _field(rng, shape, 2.5)
    leaf_density = density * (0.55 + 0.70 * coarse + 0.55 * fine)
    support = (leaf_density > 1e-4) & valid
    values = leaf_density[region]
    threshold = max(float(np.quantile(values, 1 - desired)), 0.002)
    # Optical depth gives a smooth semi-transparent edge and opaque interior.
    # Quantile calibration controls coverage but never crops alpha to the ROI.
    optical_depth = leaf_density * (math.log(2) / threshold)
    alpha = (1 - np.exp(-np.minimum(optical_depth, 20))).astype(np.float32)
    alpha[~support | (alpha < 0.025)] = 0
    alpha = np.clip(alpha, 0, 0.995)

    texture, texture_info = _texture(rgb, donor_rgb, rng, shape)
    texture_luma = texture.mean(axis=2)
    norm_luma = texture_luma / max(float(np.median(texture_luma)), 1.0)
    # Local leaf texture modulates RGB and canopy micro-relief together.
    leaf_relief = np.clip(0.90 + 0.10 * norm_luma, 0.85, 1.12)
    height_delta = envelope * np.minimum(alpha / 0.70, 1) * leaf_relief
    height_delta = np.minimum(height_delta, max_peak).astype(np.float32)
    height_delta[(alpha == 0) | ~valid] = 0
    # Diffuse canopy contact shading is tied to the same field, not a free
    # unrelated colour augmentation. No unobserved solar azimuth is invented.
    shadow = np.minimum(_smooth(alpha, 2.0) * (1 - alpha) * 0.10, 0.10).astype(np.float32)
    shadow[~valid] = 0
    texture *= (0.86 + 0.23 * fine + 0.10 * coarse)[..., None]
    base_rgb = rgb.astype(np.float32) * (1 - shadow[..., None])
    out_rgb = np.clip(base_rgb * (1 - alpha[..., None]) + texture * alpha[..., None], 0, 255).round().astype(np.uint8)
    out_dsm = dsm.copy()
    out_dsm[valid] = dsm[valid] + height_delta[valid]
    # Return the actually represented floating-point increment for audit.
    height_delta[valid] = out_dsm[valid] - dsm[valid]
    boundary_coverage = float((alpha[edge] >= 0.5).mean()) if edge.any() else 0.0
    metadata.update(texture_info)
    metadata.update({"status": "ok", "growth_mode": growth_mode, "target_coverage": desired,
                     "actual_target_coverage": float((alpha[region] >= 0.5).mean()),
                     "target_mean_alpha": float(alpha[region].mean()), "boundary_coverage": boundary_coverage,
                     "outside_target_canopy_pixels": int(((alpha >= 0.5) & ~region).sum()),
                     "root_count": n_roots, "roots_inside_edge_outside": root_counts,
                     "max_height_delta_m": float(height_delta.max()), "root_radius_m": radius * pixel_size_m,
                     "coverage_calibration_error": abs(float((alpha[region] >= 0.5).mean()) - desired),
                     "simulator": "2.5D_constrained_compositor_not_photogrammetric_reconstruction",
                     "class_conditioning": "none; input ROI only", "donor_split_must_match_destination": True})
    return {"rgb": out_rgb, "dsm": out_dsm, "alpha": alpha.astype(np.float32),
            "height_delta": height_delta, "shadow": shadow, "metadata": metadata}


def self_test():
    """Meaningful invariants for synthetic geometry, replay and no label edits."""
    h = w = 256
    rgb = np.full((h, w, 3), [125, 118, 90], np.uint8)
    rgb[:80, :80] = np.random.default_rng(7).integers([35, 60, 20], [90, 130, 70], (80, 80, 3), dtype=np.uint8)
    roi = np.zeros((h, w), bool)
    roi[25:230, 100:150] = True
    dsm = np.full((h, w), 700., np.float32)
    dsm[roi] += 4
    dsm[100:140, 100:150] -= 3  # Real collapsed gap must not be repaired.
    dsm[:5] = np.nan
    start = time.perf_counter()
    records = []
    for phenotype in ("grass", "shrub"):
        for severity in SEVERITIES:
            a = synthesize(rgb, dsm, roi, math.pi / 2, np.random.default_rng(20261017), severity=severity, phenotype=phenotype)
            b = synthesize(rgb, dsm, roi, math.pi / 2, np.random.default_rng(20261017), severity=severity, phenotype=phenotype)
            valid = np.isfinite(dsm)
            assert a["rgb"].dtype == np.uint8 and a["rgb"].shape == rgb.shape
            assert np.array_equal(a["rgb"], b["rgb"])
            assert np.array_equal(a["dsm"], b["dsm"], equal_nan=True)
            assert np.all(a["height_delta"] >= 0)
            assert np.all(a["dsm"][valid] >= dsm[valid])
            assert np.array_equal(np.isnan(a["dsm"]), np.isnan(dsm))
            assert np.allclose(a["dsm"][valid] - dsm[valid], a["height_delta"][valid])
            assert np.all(a["height_delta"][a["alpha"] == 0] == 0)
            assert np.array_equal(a["dsm"][valid] - a["height_delta"][valid], dsm[valid])
            assert abs(a["metadata"]["actual_target_coverage"] - a["metadata"]["target_coverage"]) < 0.025
            assert a["metadata"]["outside_target_canopy_pixels"] > 0
            records.append(a["metadata"])
    empty = synthesize(rgb, dsm, np.zeros_like(roi), 0, np.random.default_rng(0))
    assert np.array_equal(empty["rgb"], rgb)
    assert np.array_equal(empty["dsm"], dsm, equal_nan=True)
    return {"passed": True, "cases": 7, "replayed_cases": 6,
            "elapsed_seconds": time.perf_counter() - start, "records": records}


if __name__ == "__main__":
    print(json.dumps(self_test(), ensure_ascii=False, indent=2))
