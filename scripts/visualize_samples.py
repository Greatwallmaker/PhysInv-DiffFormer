#!/usr/bin/env python3
"""Visualize representative LaiyuanGW-VegOcc & LaiyuanGW-Real sample tiles and parameter-free 4-Axis BWP.

Note: This review-stage script performs pure data & geomorphic visualization only (no model training or inference).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tifffile
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.geomorphic import GeomorphicOperator


def render_sample(sample_dir: Path, out_png: Path) -> None:
    rgb = np.asarray(Image.open(sample_dir / "rgb.png").convert("RGB"), dtype=np.uint8)
    dsm = tifffile.imread(str(sample_dir / "dsm.tif")).astype(np.float32)
    valid = np.asarray(Image.open(sample_dir / "valid.png").convert("L")) > 127
    z_clean = np.where(valid, dsm - np.nanmedian(dsm[valid]), 0.0).astype(np.float32)

    geo_op = GeomorphicOperator(pixel_size_m=0.10)
    with torch.no_grad():
        g13 = geo_op(
            torch.from_numpy(z_clean)[None, None],
            torch.from_numpy(valid.astype(np.float32))[None, None],
        )[0].numpy()
    bwp = g13[10]  # 4-Axis Bilateral Wall Prominence (d = 2.4 m)

    has_gt = (sample_dir / "mask.png").exists()
    ncols = 5 if has_gt else 3
    fig, axes = plt.subplots(1, ncols, figsize=(3.2 * ncols, 3.2), dpi=160)
    axes[0].imshow(rgb)
    axes[0].set_title(f"DOM ({sample_dir.name})")
    axes[1].imshow(z_clean, cmap="terrain")
    axes[1].set_title("Centered DSM (m)")
    axes[2].imshow(bwp, cmap="RdBu_r", vmin=-1.5, vmax=1.5)
    axes[2].set_title("4-Axis BWP (2.4 m)")

    if has_gt:
        mask = np.asarray(Image.open(sample_dir / "mask.png").convert("L"))
        dh = tifffile.imread(str(sample_dir / "canopy_dh.tif")).astype(np.float32)
        axes[3].imshow(mask == 1, cmap="gray")
        axes[3].set_title("Intact Wall Mask")
        axes[4].imshow(dh, cmap="YlGn", vmin=0.0, vmax=max(1.0, float(np.nanmax(dh))))
        axes[4].set_title("Coupled Lift Δh (m)")

    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Rendered {sample_dir.name} -> {out_png}")


def main() -> None:
    sample_root = REPO_ROOT / "sample_data"
    out_root = REPO_ROOT / "outputs" / "sample_previews"
    for sub in sorted(p for p in sample_root.iterdir() if p.is_dir()):
        render_sample(sub, out_root / f"{sub.name}_preview.png")


if __name__ == "__main__":
    main()
