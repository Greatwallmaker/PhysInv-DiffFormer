# PhysInv-DiffFormer: Differentiable De-Canopy Physical Inversion for Great Wall Linear Cultural Heritage

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Under%20Review%20(IEEE%20TGRS)-orange.svg)]()
[![Release](https://img.shields.io/badge/Release-Architecture%20%26%20Sample%20Data%20Preview-teal.svg)]()

Official repository accompanying our *IEEE Transactions on Geoscience and Remote Sensing* (IEEE TGRS) manuscript:
**"PhysInv-DiffFormer: Differentiable De-Canopy Physical Inversion for Great Wall Linear Cultural Heritage."**

> **Release Notice (Under Review)**
> This repository currently provides the **modular PyTorch model architecture (`models/`)**, **experiment configurations (`configs/`)**, **dataset documentation (`docs/DATASET_CARD.md`)**, and **three representative standard PNG + GeoTIFF sample tiles (`sample_data/`)** with a pure data/geomorphic visualization script.
>
> **The complete training, evaluation, and inference codebase, pretrained model weights, GIS vectorization pipelines, and the full 6,458-tile `LaiyuanGW-VegOcc` & `LaiyuanGW-Real` dataset will be publicly released in this repository upon paper acceptance.**

![PhysInv-DiffFormer Overview](assets/fig2_overall.png)

---

## Core Paradigm

Overhanging vegetation along the mountainous Ming Dynasty Great Wall induces coupled 2.5D degradation by concealing masonry in RGB orthophotos and adding non-structural elevation bias to the DSM:

$$Z_{\mathrm{obs}}(p) = Z_{\mathrm{true}}(p) + h_{\mathrm{canopy}}(p), \qquad h_{\mathrm{canopy}}(p) \ge 0$$

Instead of passive multimodal fusion on canopy-corrupted DSMs, **PhysInv-DiffFormer** embeds differentiable bare-surface inversion inside a dual-stream Transformer:

1. **Resolution-Calibrated Geomorphic Encoding (`models/geomorphic.py`, `models/backbones.py`)**: A parameter-free, GSD-calibrated geomorphic operator $\mathcal{G}_{\Delta s}$ extracts ridge-detrended elevation, multi-scale TPI, Scharr normals, roughness, curvature, and slope-invariant **4-Axis Bilateral Wall Prominence (BWP)**, injected via a lightweight side stem (`GeoSideStem`).
2. **Differentiable Bare-Surface Inversion (`models/real_dbsi.py`)**: Predicts full-resolution canopy thickness $\hat{h}_c$ and occupancy $u_c$ after Stage 1, reconstructing the virtual bare surface $Z_{\mathrm{bare}} = (Z_{\mathrm{obs}} - \hat{h}_c)\cdot V$ and recomputing bare-surface geomorphic priors $G_{13}^{\mathrm{bare}}$ inside the forward pass.
3. **Stage-Wise Zero-Harm Dual-Surface Co-Fusion (`models/zeroharm_fusion.py`)**: Applies dead-zone low-rank interference projection (strict identity on bare stonework), bidirectional CM-FRM, and height-envelope interval attention across all four pyramid stages (`ZH-1` to `ZH-4`).
4. **Geometry-Preserving Decoding (`models/geometry_decoder.py`)**: Combines an All-MLP FPN neck, physics-gated anisotropic strip bridging ($1\times 7$, $7\times 1$, and dilated $3\times 3$), and bounded $\pm 0.5$-cell sub-pixel rim reassembly. All auxiliary training heads prune cleanly before deployment (`53.82 M` parameters, `35.92 GFLOPs`, `13.6 FPS` single-tile / `98.7 FPS` at `B=8` on NVIDIA A30).

![Motivation](assets/fig1_motivation.png)

---

## Summary of Main Results

| Benchmark | Key Metrics | Best Single-RGB | Best Public Multimodal | **PhysInv-DiffFormer (Ours)** |
| :--- | :--- | :---: | :---: | :---: |
| **LaiyuanGW-VegOcc** (`test_syn`, 816 tiles) | IoU / F1 / BF1 / $\mathrm{IoU}_{\mathrm{shr}}$ (%) | 89.90 / 94.68 / 73.02 / 88.18 | 90.42 / 94.97 / 76.86 / 89.34 | **91.42 / 95.52 / 77.04 / 90.15** |
| **LaiyuanGW-Real** (259 tiles, 21 scenes, zero-shot) | IoU / F1 / BF1 (%) / ASSD (cm) | 85.37 / 92.11 / 65.85 / 45.01 | 87.21 / 93.17 / 70.00 / 38.54 | **91.19 / 95.39 / 84.64 / 27.27** |
| **ISPRS Potsdam** (`0.10 m/px`, 14 test scenes) | mIoU / mF1 / mBF1 / TB-Bld (%) | 82.25 / 90.14 / 56.98 / 67.36 | 83.87 / 91.10 / 59.68 / 72.97 | **84.00 / 91.15 / 61.65 / 73.48** |
| **IGN FLAIR-1** (`0.20 m/px`, 10 unseen depts.) | mIoU / mF1 / mBF1 / CB-Bld (%) | 51.55 / 65.99 / 23.53 / 47.73 | 53.42 / 67.89 / 24.28 / 50.80 | **53.88 / 68.24 / 29.75 / 53.97** |

---

## Release Roadmap

- [x] Core modular PyTorch model architecture (`models/`)
- [x] Experiment hyperparameter configurations (`configs/`)
- [x] `LaiyuanGW-VegOcc` & `LaiyuanGW-Real` Dataset Card (`docs/DATASET_CARD.md`)
- [x] Representative standard PNG + GeoTIFF sample tiles & geomorphic visualization (`sample_data/`, `scripts/visualize_samples.py`)
- [ ] Full training, paired differential supervision, and evaluation scripts *(to be released upon acceptance)*
- [ ] Deployment inference, GIS Shapefile export, risk zonation, and 2.5D bare-wall digital twin scripts *(to be released upon acceptance)*
- [ ] Pretrained model weights for LaiyuanGW, ISPRS Potsdam, and IGN FLAIR-1 *(to be released upon acceptance)*
- [ ] Complete 6,458-tile `LaiyuanGW-VegOcc` & `LaiyuanGW-Real` (`EPSG:4547` PNG + Float32 GeoTIFF + LiDAR-verified Shapefile) dataset *(to be released upon acceptance)*

---

## Repository Contents (Review-Stage Preview)

```text
PhysInv-DiffFormer/
├── README.md
├── LICENSE
├── requirements.txt
├── assets/
│   ├── fig1_motivation.png                 # Coupled 2.5D occlusion & paradigm comparison
│   └── fig2_overall.png                    # Full PhysInv-DiffFormer architecture diagram
├── configs/
│   ├── laiyuangw_binary.yaml               # LaiyuanGW-VegOcc binary heritage configuration
│   ├── potsdam_multiclass.yaml             # ISPRS Potsdam (0.10 m/px) configuration
│   └── flair1_multiclass.yaml              # IGN FLAIR-1 (0.20 m/px) configuration
├── docs/
│   └── DATASET_CARD.md                     # Complete 6,458-tile benchmark specification & file schema
├── models/                                 # Pure PyTorch architecture definitions (no train/infer scripts)
│   ├── common.py                           # Shared blocks & paired stochastic depth
│   ├── geomorphic.py                       # Parameter-free GeomorphicOperator (TPI, normals, 4-Axis BWP) & GeoSideStem
│   ├── real_dbsi.py                        # Differentiable bare-surface inversion head (Real-DBSI)
│   ├── zeroharm_fusion.py                  # Dead-zone MaterialPreserve, CM-FRM & IntervalFusion
│   ├── backbones.py                        # Dual-stream MiT-B2 backbone
│   ├── geometry_decoder.py                 # All-MLP FPN, StripWall Bridge & sub-pixel Rim Reassembly
│   └── physinv_diffformer.py               # Unified PhysInvDiffFormer network & deployment pruning
├── sample_data/                            # 3 representative tiles in standard PNG + Float32 GeoTIFF format
│   ├── B00024_grass_heavy/                 # Coupled heavy herbaceous grass sample
│   ├── B00036_shrub_heavy/                 # Coupled curved heavy woody shrub sample
│   └── R00151_real_forest/                 # Unseen natural mountain forest sample (scene_025)
└── scripts/
    └── visualize_samples.py                # Preview sample DOM, DSM, 4-Axis BWP, mask & canopy lift
```

---

## Quick Verification (Architecture & Sample Data)

```bash
pip install -r requirements.txt

# Visualize the 3 standard PNG + GeoTIFF sample tiles & parameter-free 4-Axis BWP
python scripts/visualize_samples.py
```

---

## Citation

If you find this work helpful in your research, please consider citing our manuscript:

```bibtex
@article{physinvdiffformer2026tgrs,
  title={PhysInv-DiffFormer: Differentiable De-Canopy Physical Inversion for Great Wall Linear Cultural Heritage},
  author={Author One and Author Two and Author Three},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2026},
  note={Under Review}
}
```
