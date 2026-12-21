#!/usr/bin/env python3
"""Profile deployed PhysInv-DiffFormer parameters, BF16 latency, FPS, and peak VRAM (Section V-E)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physinv_diffformer.models import PhysInvDiffFormer, PhysInvDiffFormerMultiClass


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PhysInv-DiffFormer complexity and latency")
    parser.add_argument("--mode", type=str, default="binary", choices=["binary", "potsdam", "flair1"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "binary":
        model = PhysInvDiffFormer(num_classes=2, pixel_size_m=0.10)
    elif args.mode == "potsdam":
        model = PhysInvDiffFormerMultiClass(num_classes=6, pixel_size_m=0.10, h_cap=25.0)
    else:
        model = PhysInvDiffFormerMultiClass(num_classes=12, pixel_size_m=0.20, h_cap=40.0, built_class=0, canopy_classes=(5, 6), adapter_dropout=0.15)

    n_train = sum(p.numel() for p in model.parameters()) / 1e6
    model.prune_for_deployment()
    n_deploy = sum(p.numel() for p in model.parameters()) / 1e6
    model.to(device).eval()

    rgb = torch.rand(args.batch_size, 3, 256, 256, device=device)
    z = torch.randn(args.batch_size, 1, 256, 256, device=device)
    valid = torch.ones(args.batch_size, 1, 256, 256, device=device)
    use_bf16 = device.type == "cuda"

    for _ in range(args.warmup):
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            _ = model(rgb, z, valid)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(args.iters):
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                _ = model(rgb, z, valid)
        end_ev.record()
        torch.cuda.synchronize()
        total_ms = start_ev.elapsed_time(end_ev)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        t0 = time.perf_counter()
        for _ in range(args.iters):
            _ = model(rgb, z, valid)
        total_ms = (time.perf_counter() - t0) * 1000.0
        peak_mb = 0.0

    ms_per_tile = (total_ms / args.iters) / args.batch_size
    fps = 1000.0 / ms_per_tile
    print(
        f"PhysInv-DiffFormer ({args.mode}) | train={n_train:.2f}M | deploy={n_deploy:.2f}M | "
        f"B={args.batch_size} | {ms_per_tile:.2f} ms/tile | {fps:.1f} FPS | peak_VRAM={peak_mb:.1f} MB"
    )


if __name__ == "__main__":
    main()
