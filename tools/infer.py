#!/usr/bin/env python3
"""Deployment inference: local-metric wall Shapefiles, bio-erosion risk zonation, and 2.5D bare-wall Float32 TIFFs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from affine import Affine
import numpy as np
from PIL import Image
import tifffile
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physinv_diffformer.datasets import LaiyuanGWDataset
from physinv_diffformer.models import PhysInvDiffFormer
from physinv_diffformer.utils import (
    classify_bioerosion_risk,
    export_bare_wall_geotiff,
    export_wall_polygons_shapefile,
)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Run pruned PhysInv-DiffFormer inference and GIS export")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "laiyuangw_binary.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--split", type=str, default="test_real", choices=["test_real", "test_syn", "val"])
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "gis_delivery")
    parser.add_argument("--export-shp", action="store_true", help="Export de-georeferenced local-metric wall Shapefile")
    parser.add_argument("--export-bare-dsm", action="store_true", help="Export 2.5D bare-wall relative Float32 TIFFs")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_root = args.data_root or (REPO_ROOT / cfg["dataset"]["root"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "masks").mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    gate_thresh = float(cfg["evaluation"]["canopy_gate_thresh"])
    pixel_size_m = float(cfg["model"]["pixel_size_m"])

    model = PhysInvDiffFormer(
        num_classes=int(cfg["model"]["num_classes"]),
        pixel_size_m=pixel_size_m,
        h_cap=float(cfg["model"]["h_cap_m"]),
        nuisance_rank=int(cfg["model"]["dscf"]["nuisance_rank"]),
    )
    model.load_checkpoint(args.checkpoint, strict=False)
    model.prune_for_deployment()
    model.to(device).eval()

    ds = LaiyuanGWDataset(data_root, split=args.split, compute_sdf=False)
    tf_map: dict[str, list[float]] = {}
    local_tf_file = data_root / "metadata" / "real259_local_transforms.json"
    if args.split == "test_real" and local_tf_file.exists():
        for entry in json.loads(local_tf_file.read_text(encoding="utf-8")):
            tf_map[entry["tile_id"]] = entry["affine"]

    risk_rows = []
    poly_inputs = []
    tile_size = int(cfg["dataset"].get("tile_size", 256))
    for i in range(len(ds)):
        sample = ds[i]
        tid = sample["tile_id"]
        rgb = sample["rgb"][None].to(device)
        z = sample["z"][None].to(device)
        valid = sample["valid"][None].to(device)

        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            out = model(rgb, z, valid)
        wall = (out["logits"][0].float().argmax(dim=0) == 1).cpu().numpy()
        h_c = out["h_canopy"][0, 0].float().cpu().numpy()
        u_c = out["u_canopy"][0, 0].float().cpu().numpy()
        h_eff = h_c * (u_c >= gate_thresh)
        v_np = sample["valid"][0].numpy() > 0.5

        Image.fromarray(wall.astype(np.uint8) * 255, mode="L").save(args.out_dir / "masks" / f"{tid}.png")
        risk = classify_bioerosion_risk(wall, h_eff, pixel_size_m=pixel_size_m)
        risk_rows.append({"tile_id": tid, "scene_id": sample["scene_id"], **risk})

        if tid in tf_map:
            tf = Affine(*tf_map[tid])
        else:
            # Independent de-georeferenced local metric slot per tile (0.10 m/px)
            tf = Affine(pixel_size_m, 0.0, i * (tile_size * pixel_size_m + 10.0), 0.0, -pixel_size_m, tile_size * pixel_size_m)
        poly_inputs.append((wall, tf))
        if args.export_bare_dsm:
            dsm_rel = tifffile.imread(str(data_root / ds.records[i]["dsm_path"])).astype(np.float32)
            z_bare_rel = np.where(v_np, dsm_rel - h_eff, np.nan)
            export_bare_wall_geotiff(args.out_dir / "bare_dsm" / f"{tid}.tif", z_bare_rel, v_np)

    with (args.out_dir / "bioerosion_risk_zonation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(risk_rows[0].keys()))
        writer.writeheader()
        writer.writerows(risk_rows)

    if args.export_shp and poly_inputs:
        n_polys = export_wall_polygons_shapefile(args.out_dir / f"wall_polygons_{args.split}.shp", poly_inputs, crs_epsg=None)
        print(f"[EXPORT] Exported {n_polys} local-metric wall polygons -> {args.out_dir / f'wall_polygons_{args.split}.shp'}")
    print(f"[DONE] Processed {len(ds)} tiles -> {args.out_dir}")


if __name__ == "__main__":
    main()
