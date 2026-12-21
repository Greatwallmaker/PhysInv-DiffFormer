#!/usr/bin/env python3
"""Quick-look visualizer for bundled sample_data/ or full LaiyuanGW-VegOcc tiles with Four-Axis BWP."""
from __future__ import annotations

import argparse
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

from physinv_diffformer.models import GeomorphicOperator


def _render_panel(
    rgb: np.ndarray,
    dsm: np.ndarray,
    valid: np.ndarray,
    title: str,
    out_png: Path,
    mask: np.ndarray | None = None,
    dh: np.ndarray | None = None,
) -> None:
    z_rel = np.where(valid, dsm - np.nanmedian(dsm[valid]), 0.0).astype(np.float32)
    geo_op = GeomorphicOperator(pixel_size_m=0.10)
    with torch.no_grad():
        g13 = geo_op(torch.from_numpy(z_rel)[None, None], torch.from_numpy(valid.astype(np.float32))[None, None])[0].numpy()
    bwp = g13[10]  # 2.4 m four-axis bilateral wall prominence

    ncols = 5 if (mask is not None and dh is not None) else 3
    fig, axes = plt.subplots(1, ncols, figsize=(3.2 * ncols, 3.2), dpi=160)
    axes[0].imshow(rgb)
    axes[0].set_title(f"DOM ({title})")
    axes[1].imshow(z_rel, cmap="terrain")
    axes[1].set_title("Centered DSM (m)")
    axes[2].imshow(bwp, cmap="RdBu_r", vmin=-1.5, vmax=1.5)
    axes[2].set_title("Four-Axis BWP (2.4 m)")

    if mask is not None and dh is not None:
        axes[3].imshow(mask == 1, cmap="gray")
        axes[3].set_title("Intact Wall Mask")
        axes[4].imshow(dh, cmap="YlGn", vmin=0.0, vmax=max(1.0, float(np.nanmax(dh))))
        axes[4].set_title("Coupled Canopy Lift (m)")

    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] Saved -> {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize sample tiles or LaiyuanGW-VegOcc tiles")
    parser.add_argument("--sample-dir", type=Path, default=None, help="Visualize all folders in sample_data/")
    parser.add_argument("--data-root", type=Path, default=None, help="Full LaiyuanGW-VegOcc dataset root")
    parser.add_argument("--split", type=str, default="test_syn")
    parser.add_argument("--tile-id", type=str, default="B00024_shrub_heavy")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "previews")
    args = parser.parse_args()

    if args.data_root is not None:
        sdir = args.data_root / args.split
        rgb = np.asarray(Image.open(sdir / "rgb" / f"{args.tile_id}.png").convert("RGB"), dtype=np.uint8)
        dsm = tifffile.imread(str(sdir / "dsm" / f"{args.tile_id}.tif")).astype(np.float32)
        valid = np.asarray(Image.open(sdir / "valid" / f"{args.tile_id}.png").convert("L")) > 127
        mask_p = sdir / "mask" / f"{args.tile_id}.png"
        dh_p = sdir / "canopy_dh" / f"{args.tile_id}.tif"
        mask = np.asarray(Image.open(mask_p).convert("L")) if mask_p.exists() else None
        dh = tifffile.imread(str(dh_p)).astype(np.float32) if dh_p.exists() else None
        _render_panel(rgb, dsm, valid, args.tile_id, args.out_dir / f"{args.tile_id}.png", mask=mask, dh=dh)
    else:
        sroot = args.sample_dir or (REPO_ROOT / "sample_data")
        for tile_dir in sorted(p for p in sroot.iterdir() if p.is_dir()):
            rgb = np.asarray(Image.open(tile_dir / "rgb.png").convert("RGB"), dtype=np.uint8)
            dsm = tifffile.imread(str(tile_dir / "dsm.tif")).astype(np.float32)
            valid = np.asarray(Image.open(tile_dir / "valid.png").convert("L")) > 127
            mask = np.asarray(Image.open(tile_dir / "mask.png").convert("L")) if (tile_dir / "mask.png").exists() else None
            dh = tifffile.imread(str(tile_dir / "canopy_dh.tif")).astype(np.float32) if (tile_dir / "canopy_dh.tif").exists() else None
            _render_panel(rgb, dsm, valid, tile_dir.name, args.out_dir / f"{tile_dir.name}.png", mask=mask, dh=dh)


if __name__ == "__main__":
    main()
