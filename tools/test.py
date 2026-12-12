#!/usr/bin/env python3
"""Evaluate trained PhysInv-DiffFormer on LaiyuanGW-Syn (test_syn) and zero-shot LaiyuanGW-Real (test_real)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physinv_diffformer.datasets import LaiyuanGWDataset
from physinv_diffformer.models import PhysInvDiffFormer
from physinv_diffformer.utils import BinaryHeritageMeter, evaluate_real_forest_mosaic


@torch.inference_mode()
def evaluate_synthetic(model: PhysInvDiffFormer, data_root: Path, device: torch.device, batch_size: int = 8) -> dict:
    """Evaluate on the 816-tile LaiyuanGW-Syn benchmark (IoU, F1, Precision, Recall, BF1, IoU_shr, FPR_core, MAE_h)."""
    ds = LaiyuanGWDataset(data_root, split="test_syn", compute_sdf=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    meter = BinaryHeritageMeter(tol_px=2)
    shrub_meter = BinaryHeritageMeter(tol_px=2)
    use_bf16 = device.type == "cuda"

    for batch in loader:
        rgb = batch["rgb"].to(device)
        z = batch["z"].to(device)
        valid = batch["valid"].to(device)
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            out = model(rgb, z, valid)
        pred = (out["logits"].float().argmax(dim=1) == 1).cpu().numpy()
        h_pred = out["h_canopy"][:, 0].float().cpu().numpy()

        y = batch["y"].numpy()
        v = batch["valid"][:, 0].numpy() > 0.5
        core = batch["core"].numpy()
        dh = batch["height_delta"][:, 0].numpy()
        alpha = batch["alpha"][:, 0].numpy()
        tids = batch["tile_id"]
        for i in range(pred.shape[0]):
            meter.update(pred[i], y[i], v[i], core=core[i], h_pred=h_pred[i], h_gt=dh[i], alpha=alpha[i])
            if "_shrub_" in tids[i]:
                shrub_meter.update(pred[i], y[i], v[i], core=core[i], h_pred=h_pred[i], h_gt=dh[i], alpha=alpha[i])

    res = meter.compute()
    res["IoU_shr"] = shrub_meter.compute()["IoU"]
    return res


@torch.inference_mode()
def evaluate_real_forest(
    model: PhysInvDiffFormer,
    data_root: Path,
    device: torch.device,
    batch_size: int = 8,
    pixel_size_m: float = 0.10,
    assd_cap_m: float = 10.0,
) -> dict:
    """Evaluate zero-shot generalization on 259 LaiyuanGW-Real tiles across 21 scenes (north-up mosaic)."""
    ds = LaiyuanGWDataset(data_root, split="test_real", compute_sdf=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    pred_masks, valid_masks = {}, {}
    use_bf16 = device.type == "cuda"

    for batch in loader:
        rgb = batch["rgb"].to(device)
        z = batch["z"].to(device)
        valid = batch["valid"].to(device)
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            out = model(rgb, z, valid)
        pred = (out["logits"].float().argmax(dim=1) == 1).cpu().numpy()
        v = batch["valid"][:, 0].numpy() > 0.5
        for i, tid in enumerate(batch["tile_id"]):
            pred_masks[tid] = pred[i]
            valid_masks[tid] = v[i]

    return evaluate_real_forest_mosaic(
        pred_masks, valid_masks, data_root=data_root, pixel_size_m=pixel_size_m, cap_m=assd_cap_m
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PhysInv-DiffFormer on LaiyuanGW-Syn and LaiyuanGW-Real")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "laiyuangw_binary.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained checkpoint (.pt)")
    parser.add_argument("--data-root", type=Path, default=None, help="Path to LaiyuanGW-VegOcc root directory")
    parser.add_argument("--split", type=str, default="all", choices=["test_syn", "test_real", "all"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--allow-partial-load", action="store_true", help="Allow strict=False checkpoint loading")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_root = args.data_root or (REPO_ROOT / cfg["dataset"]["root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mcfg = cfg["model"]
    model = PhysInvDiffFormer(
        num_classes=int(mcfg["num_classes"]),
        pixel_size_m=float(mcfg["pixel_size_m"]),
        h_cap=float(mcfg["h_cap_m"]),
        nuisance_rank=int(mcfg["dscf"]["nuisance_rank"]),
    )
    load_info = model.load_checkpoint(args.checkpoint, strict=not args.allow_partial_load)
    if load_info["missing_keys"] or load_info["unexpected_keys"]:
        print(f"[Warning] Partial checkpoint load: {load_info}")
    model.prune_for_deployment()
    model.to(device).eval()

    results = {}
    if args.split in ("test_syn", "all"):
        results["LaiyuanGW-Syn"] = evaluate_synthetic(model, data_root, device, batch_size=args.batch_size)
    if args.split in ("test_real", "all"):
        results["LaiyuanGW-Real"] = evaluate_real_forest(
            model,
            data_root,
            device,
            batch_size=args.batch_size,
            pixel_size_m=float(mcfg["pixel_size_m"]),
            assd_cap_m=float(cfg["evaluation"]["assd_cap_m"]),
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
