#!/usr/bin/env python3
"""End-to-end training script for PhysInv-DiffFormer on LaiyuanGW-VegOcc."""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physinv_diffformer.datasets import (
    CoLocatedPairSampler,
    LaiyuanGWDataset,
    apply_paired_d4,
    apply_paired_multiscale_zoom,
    apply_paired_photometric_jitter,
)
from physinv_diffformer.losses import PhysInvLoss
from physinv_diffformer.models import PhysInvDiffFormer
from physinv_diffformer.utils import BinaryHeritageMeter


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_split(model: PhysInvDiffFormer, loader: DataLoader, device: torch.device, use_bf16: bool) -> dict:
    model.eval()
    meter_all = BinaryHeritageMeter(tol_px=2)
    meter_orig = BinaryHeritageMeter(tol_px=2)
    meter_syn = BinaryHeritageMeter(tol_px=2)
    n_orig = n_syn = 0
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        z = batch["z"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_bf16 and device.type == "cuda", dtype=torch.bfloat16):
            out = model(rgb, z, valid)

        pred = (out["logits"].float().argmax(dim=1) == 1).cpu().numpy()
        h_pred = out["h_canopy"][:, 0].float().cpu().numpy()
        y = batch["y"].numpy()
        v = batch["valid"][:, 0].numpy() > 0.5
        core = batch["core"].numpy()
        dh = batch["height_delta"][:, 0].numpy()
        alpha = batch["alpha"][:, 0].numpy()
        is_syn = batch["is_syn"].numpy()
        for i in range(pred.shape[0]):
            meter_all.update(pred[i], y[i], v[i], core=core[i], h_pred=h_pred[i], h_gt=dh[i], alpha=alpha[i])
            if bool(is_syn[i]):
                meter_syn.update(pred[i], y[i], v[i], core=core[i], h_pred=h_pred[i], h_gt=dh[i], alpha=alpha[i])
                n_syn += 1
            else:
                meter_orig.update(pred[i], y[i], v[i], core=core[i], h_pred=h_pred[i], h_gt=dh[i], alpha=alpha[i])
                n_orig += 1

    res = meter_all.compute()
    if n_syn > 0 and n_orig > 0:
        m_syn = meter_syn.compute()
        m_orig = meter_orig.compute()
        res["val_syn_IoU"] = m_syn["IoU"]
        res["val_orig_IoU"] = m_orig["IoU"]
        res["val_syn_occ_BF1"] = m_syn["occ_BF1"]
        res["val_orig_BF1"] = m_orig["BF1"]
        # Exact paper weighted validation selection score
        res["sel_score"] = round(
            0.45 * m_syn["IoU"] + 0.30 * m_orig["IoU"] + 0.15 * m_syn["occ_BF1"] + 0.10 * m_orig["BF1"], 4
        )
    else:
        res["sel_score"] = res["IoU"]
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PhysInv-DiffFormer on LaiyuanGW-VegOcc")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "laiyuangw_binary.yaml")
    parser.add_argument("--data-root", type=Path, default=None, help="Path to LaiyuanGW-VegOcc root directory")
    parser.add_argument("--mit-b2-weights", type=Path, default=None, help="Path to ImageNet-pretrained mit_b2.pth")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "laiyuangw_binary")
    parser.add_argument("--micro-batch", type=int, default=8, help="Even per-step batch size (pairs = micro_batch / 2)")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    if args.micro_batch % 2 != 0:
        raise ValueError("--micro-batch must be an even integer for co-located Siamese pairs.")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)

    data_root = args.data_root or (REPO_ROOT / cfg["dataset"]["root"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = cfg["experiment"].get("precision", "bf16") == "bf16" and device.type == "cuda"

    train_ds = LaiyuanGWDataset(data_root, split="train", compute_sdf=True)
    val_ds = LaiyuanGWDataset(data_root, split="val", compute_sdf=False)
    pair_sampler = CoLocatedPairSampler(train_ds, seed=seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.micro_batch, sampler=pair_sampler, num_workers=args.num_workers, pin_memory=True, drop_last=False
    )
    val_loader = DataLoader(val_ds, batch_size=args.micro_batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    mcfg = cfg["model"]
    model = PhysInvDiffFormer(
        num_classes=int(mcfg["num_classes"]),
        pixel_size_m=float(mcfg["pixel_size_m"]),
        h_cap=float(mcfg["h_cap_m"]),
        nuisance_rank=int(mcfg["dscf"]["nuisance_rank"]),
        mit_b2_path=args.mit_b2_weights,
    ).to(device)

    lcfg = cfg["training"]["loss"]
    criterion = PhysInvLoss(
        lambda_ring=float(lcfg["lambda_ring"]),
        lambda_can=float(lcfg["lambda_can"]),
        lambda_sdf=float(lcfg["lambda_sdf"]),
        tversky_alpha=float(lcfg["tversky_alpha"]),
        tversky_beta=float(lcfg["tversky_beta"]),
        ring_radius_px=int(lcfg["contour_ring_radius_px"]),
    )

    tcfg = cfg["training"]
    epochs = int(tcfg["epochs"])
    phase1_end = int(tcfg["phase1_epochs"])
    warmup_epochs = int(tcfg.get("warmup_epochs", 5))
    base_lr = float(tcfg["lr"])
    min_lr = float(tcfg.get("min_lr", 3.0e-6))
    min_best_epoch = int(tcfg.get("min_best_epoch", 20)) if epochs >= 20 else 1
    accum_steps = max(1, int(tcfg["effective_batch_size"]) // args.micro_batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=float(tcfg["weight_decay"]))
    best_score = -1.0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        pair_sampler.set_epoch(epoch)
        if epoch <= warmup_epochs:
            lr = base_lr * (epoch / float(max(1, warmup_epochs)))
        else:
            prog = (epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        num_steps = 0

        for step, batch in enumerate(train_loader, start=1):
            batch_gpu = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            batch_gpu = apply_paired_d4(batch_gpu)
            if epoch <= phase1_end:
                batch_gpu = apply_paired_multiscale_zoom(batch_gpu, p_scale=0.50)
                batch_gpu = apply_paired_photometric_jitter(batch_gpu, p=0.45)

            with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                out = model(batch_gpu["rgb"], batch_gpu["z"], batch_gpu["valid"])
                n_pairs = batch_gpu["rgb"].shape[0] // 2
                mids = batch["mother_id"]
                pair_flags = torch.tensor(
                    [mids[2 * pi] == mids[2 * pi + 1] for pi in range(n_pairs)], dtype=torch.bool, device=device
                )
                syn_flags = batch_gpu["is_syn"].view(n_pairs, 2).any(dim=1)
                loss, _ = criterion(out, batch_gpu, pair_flags, syn_flags)
                (loss / accum_steps).backward()

            if step % accum_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item())
            num_steps += 1

        val_metrics = evaluate_split(model, val_loader, device, use_bf16)
        sel = float(val_metrics["sel_score"])
        print(
            f"Epoch {epoch:02d}/{epochs} | lr={lr:.2e} | loss={running_loss / max(num_steps, 1):.4f} | "
            f"val_IoU={val_metrics['IoU']:.2f}% | val_BF1={val_metrics['BF1']:.2f}% | "
            f"sel={sel:.2f}% | val_MAE_h={val_metrics['MAE_h_m']:.3f}m | {time.time() - t0:.1f}s"
        )

        ckpt_payload = {"epoch": epoch, "sel_score": sel, "model": model.state_dict(), "val_metrics": val_metrics, "config": cfg}
        torch.save(ckpt_payload, args.out_dir / "last.pt")
        is_best = (epoch >= min_best_epoch and sel > best_score) or (best_epoch == 0)
        if is_best:
            best_score = sel if epoch >= min_best_epoch else -1.0
            best_epoch = epoch
            torch.save(ckpt_payload, args.out_dir / "best.pt")


if __name__ == "__main__":
    main()
