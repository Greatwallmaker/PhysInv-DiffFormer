"""Dataset loader, co-located Siamese pair sampler, and paired augmentations for LaiyuanGW-VegOcc."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import tifffile
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler


def compute_tsdf(mask: np.ndarray, trunc_px: float = 20.0) -> np.ndarray:
    """Compute normalized Euclidean TSDF in [-1, 1] (trunc_px=20 equals 2.0 m at 0.10 m GSD)."""
    pos = mask == 1
    neg = mask == 0
    sdf = np.zeros(mask.shape, dtype=np.float32)
    if pos.any() and neg.any():
        d_to_bg = distance_transform_edt(~neg).astype(np.float32)
        d_to_wall = distance_transform_edt(~pos).astype(np.float32)
        sdf[pos] = np.clip((d_to_bg[pos] - 0.5) / trunc_px, 0.0, 1.0)
        sdf[neg] = -np.clip((d_to_wall[neg] - 0.5) / trunc_px, 0.0, 1.0)
    elif neg.any():
        sdf[neg] = -1.0
    elif pos.any():
        sdf[pos] = 1.0
    return sdf


def _read_float32_tiff(path: Path) -> np.ndarray:
    arr = tifffile.imread(str(path)).astype(np.float32)
    return arr[0] if arr.ndim == 3 else arr


class LaiyuanGWDataset(Dataset):
    """Standard PNG + de-georeferenced Float32 TIFF dataset for LaiyuanGW-VegOcc and zero-shot LaiyuanGW-Real.

    Expected layout under `data_root`:
      - metadata/splits.csv
      - <split>/{rgb/*.png, dsm/*.tif, valid/*.png}
      - For train/val/test_syn: mask/*.png, collapse_core/*.png, canopy_dh/*.tif, canopy_alpha/*.png
      - For test_real: review_roi/*.png, annotations/LaiyuanGW_Real_GT.shp
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        compute_sdf: bool = True,
        trunc_px: float = 20.0,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.has_labels = split in ("train", "val", "test_syn")
        self.compute_sdf = compute_sdf and self.has_labels
        self.trunc_px = float(trunc_px)

        manifest = self.data_root / "metadata" / "splits.csv"
        if not manifest.exists():
            raise FileNotFoundError(f"Dataset manifest not found: {manifest}")

        self.records: List[Dict[str, str]] = []
        with manifest.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self.records.append(row)
        if not self.records:
            raise ValueError(f"No records found for split='{split}' in {manifest}")

        self.is_syn = np.array([r["rgb_source"] == "synthetic" for r in self.records], dtype=bool)
        self.mother_to_indices: Dict[str, List[int]] = defaultdict(list)
        for idx, row in enumerate(self.records):
            self.mother_to_indices[row["mother_id"]].append(idx)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        r = self.records[idx]
        rgb = np.asarray(Image.open(self.data_root / r["rgb_path"]).convert("RGB"), dtype=np.float32) / 255.0
        dsm = _read_float32_tiff(self.data_root / r["dsm_path"])
        valid_u8 = np.asarray(Image.open(self.data_root / r["valid_path"]).convert("L"), dtype=np.uint8)
        valid = (valid_u8 > 127) & np.isfinite(dsm)

        if valid.any():
            med = float(np.median(dsm[valid]))
            z_rel = np.where(valid, dsm - med, 0.0).astype(np.float32)
        else:
            z_rel = np.zeros_like(dsm, dtype=np.float32)

        item: Dict[str, object] = {
            "tile_id": r["tile_id"],
            "mother_id": r["mother_id"],
            "scene_id": r.get("scene_id", ""),
            "rgb": torch.from_numpy(rgb.transpose(2, 0, 1)).float(),
            "z": torch.from_numpy(z_rel[None, ...]).float(),
            "valid": torch.from_numpy(valid[None, ...].astype(np.float32)),
            "is_syn": torch.tensor(r["rgb_source"] == "synthetic", dtype=torch.bool),
        }

        if self.has_labels:
            y = np.asarray(Image.open(self.data_root / r["mask_path"]).convert("L"), dtype=np.uint8).copy()
            y[~valid] = 255
            core_u8 = np.asarray(Image.open(self.data_root / r["collapse_core_path"]).convert("L"), dtype=np.uint8)
            core = (core_u8 > 127) & valid & (y == 0)
            dh = np.where(valid, np.nan_to_num(_read_float32_tiff(self.data_root / r["canopy_dh_path"]), nan=0.0), 0.0).astype(np.float32)
            alpha = np.asarray(Image.open(self.data_root / r["canopy_alpha_path"]).convert("L"), dtype=np.float32) / 255.0

            item["y"] = torch.from_numpy(y.astype(np.int64))
            item["core"] = torch.from_numpy(core)
            item["height_delta"] = torch.from_numpy(dh[None, ...]).float()
            item["alpha"] = torch.from_numpy(alpha[None, ...]).float()
            if self.compute_sdf:
                item["sdf"] = torch.from_numpy(compute_tsdf(y, trunc_px=self.trunc_px)[None, ...]).float()
        return item


class CoLocatedPairSampler(Sampler[int]):
    """Exact without-replacement Siamese pair sampler matching the paper's 4,438-tile epoch.

    Within each base corridor mother (1 original + 6 synthetic variants), pairs
    (orig, syn_0), (syn_1, syn_2), and (syn_3, syn_4) are formed as co-located
    differential pairs, while leftover singletons are paired across mothers so
    every training tile is visited exactly once per epoch without duplication.
    """

    def __init__(self, dataset: LaiyuanGWDataset, pairs_per_epoch: Optional[int] = None, seed: int = 20261017) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0
        self.pairs_per_epoch = pairs_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_pairs(self) -> List[tuple[int, int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        pairs: List[tuple[int, int]] = []
        leftovers: List[int] = []

        for m in sorted(self.dataset.mother_to_indices.keys()):
            idxs = self.dataset.mother_to_indices[m]
            orig = [i for i in idxs if not self.dataset.is_syn[i]]
            syn = [int(x) for x in rng.permutation([i for i in idxs if self.dataset.is_syn[i]])]
            if orig and syn:
                pairs.append((int(orig[0]), syn[0]))
                rem_orig = orig[1:]
                rem_syn = syn[1:]
            else:
                rem_orig = list(orig)
                rem_syn = syn

            for j in range(0, len(rem_syn) - 1, 2):
                pairs.append((rem_syn[j], rem_syn[j + 1]))
            if len(rem_syn) % 2 == 1:
                leftovers.append(rem_syn[-1])
            leftovers.extend(int(i) for i in rem_orig)

        leftovers_perm = [int(x) for x in rng.permutation(leftovers)]
        for j in range(0, len(leftovers_perm) - 1, 2):
            pairs.append((leftovers_perm[j], leftovers_perm[j + 1]))

        order = rng.permutation(len(pairs))
        ordered_pairs = [pairs[int(k)] for k in order]
        if self.pairs_per_epoch is not None and self.pairs_per_epoch < len(ordered_pairs):
            ordered_pairs = ordered_pairs[: self.pairs_per_epoch]
        return ordered_pairs

    def __iter__(self):
        order: List[int] = []
        for i1, i2 in self._build_pairs():
            order.extend([i1, i2])
        return iter(order)

    def __len__(self) -> int:
        total_pairs = len(self.dataset) // 2
        if self.pairs_per_epoch is not None:
            total_pairs = min(total_pairs, self.pairs_per_epoch)
        return total_pairs * 2


@torch.no_grad()
def apply_paired_d4(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Apply identical random 90-degree rotation and flip to each co-located pair (2i, 2i+1)."""
    b = batch["rgb"].shape[0]
    assert b % 2 == 0
    out = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    spatial_keys = [k for k in ("rgb", "z", "valid", "y", "core", "alpha", "height_delta", "sdf") if k in out]
    for pi in range(b // 2):
        sl = slice(2 * pi, 2 * pi + 2)
        k_rot = int(torch.randint(0, 4, (1,)).item())
        hflip = bool(torch.rand(1).item() < 0.5)
        for key in spatial_keys:
            t = out[key][sl]
            if k_rot:
                t = torch.rot90(t, k_rot, dims=(-2, -1))
            if hflip:
                t = torch.flip(t, dims=(-1,))
            out[key][sl] = t
    return out


@torch.no_grad()
def apply_paired_multiscale_zoom(
    batch: Dict[str, torch.Tensor],
    p_scale: float = 0.50,
    scale_min: float = 0.82,
    scale_max: float = 1.22,
) -> Dict[str, torch.Tensor]:
    """Apply identical paired random scaling while preserving elevation meters and rescaling TSDF."""
    if p_scale <= 0.0:
        return batch
    b, _, h, w = batch["rgb"].shape
    device = batch["rgb"].device
    out = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    for pi in range(b // 2):
        if torch.rand(1, device=device).item() > p_scale:
            continue
        s = scale_min + (scale_max - scale_min) * torch.rand(1, device=device).item()
        nh, nw = int(round(h * s)), int(round(w * s))
        if nh == h and nw == w:
            continue
        sl = slice(2 * pi, 2 * pi + 2)

        def _bilin(t: torch.Tensor) -> torch.Tensor:
            return F.interpolate(t.float(), size=(nh, nw), mode="bilinear", align_corners=False).to(t.dtype)

        def _near(t: torch.Tensor) -> torch.Tensor:
            if t.ndim == 3:
                return F.interpolate(t[:, None].float(), size=(nh, nw), mode="nearest")[:, 0].to(t.dtype)
            return F.interpolate(t.float(), size=(nh, nw), mode="nearest").to(t.dtype)

        rgb_s, z_s = _bilin(batch["rgb"][sl]), _bilin(batch["z"][sl])
        v_s = (_near(batch["valid"][sl]) > 0.5).to(batch["valid"].dtype)
        y_s, c_s = _near(batch["y"][sl]), _near(batch["core"][sl])
        a_s, hd_s = _bilin(batch["alpha"][sl]), _bilin(batch["height_delta"][sl])
        sdf_s = (_bilin(batch["sdf"][sl]).float() * s).clamp(-1.0, 1.0).to(batch["sdf"].dtype)

        if nh >= h:
            top = int(torch.randint(0, nh - h + 1, (1,), device=device).item())
            left = int(torch.randint(0, nw - w + 1, (1,), device=device).item())
            for name, src in [
                ("rgb", rgb_s), ("z", z_s), ("valid", v_s), ("alpha", a_s), ("height_delta", hd_s), ("sdf", sdf_s)
            ]:
                out[name][sl] = src[:, :, top : top + h, left : left + w]
            out["y"][sl] = y_s[:, top : top + h, left : left + w]
            out["core"][sl] = c_s[:, top : top + h, left : left + w]
        else:
            top = int(torch.randint(0, h - nh + 1, (1,), device=device).item())
            left = int(torch.randint(0, w - nw + 1, (1,), device=device).item())
            for name in ("rgb", "z", "valid", "core", "alpha", "height_delta", "sdf"):
                out[name][sl].zero_()
            out["y"][sl].fill_(255)
            for name, src in [
                ("rgb", rgb_s), ("z", z_s), ("valid", v_s), ("alpha", a_s), ("height_delta", hd_s), ("sdf", sdf_s)
            ]:
                out[name][sl, :, top : top + nh, left : left + nw] = src
            out["y"][sl, top : top + nh, left : left + nw] = y_s
            out["core"][sl, top : top + nh, left : left + nw] = c_s

        inv = out["valid"][sl] < 0.5
        out["rgb"][sl] *= (~inv)
        out["z"][sl] *= (~inv)
        out["y"][sl] = torch.where(inv[:, 0], torch.full_like(out["y"][sl], 255), out["y"][sl])
        out["core"][sl] = out["core"][sl] & (~inv[:, 0])
    return out


@torch.no_grad()
def apply_paired_photometric_jitter(batch: Dict[str, torch.Tensor], p: float = 0.45) -> Dict[str, torch.Tensor]:
    """Apply identical mild photometric gain/bias jitter to paired RGB views."""
    b = batch["rgb"].shape[0]
    device = batch["rgb"].device
    out = dict(batch)
    rgb = batch["rgb"].clone()
    for pi in range(b // 2):
        if torch.rand(1, device=device).item() > p:
            continue
        sl = slice(2 * pi, 2 * pi + 2)
        gain = 0.88 + 0.24 * torch.rand(1, 3, 1, 1, device=device)
        bias = -0.04 + 0.08 * torch.rand(1, 3, 1, 1, device=device)
        rgb[sl] = (rgb[sl] * gain + bias).clamp(0.0, 1.0) * batch["valid"][sl]
    out["rgb"] = rgb
    return out
