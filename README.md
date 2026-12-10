<div align="center">

# PhysInv-DiffFormer: Differentiable Bare-Surface Physical Inversion for Multimodal Mapping of Vegetation-Occluded Great Wall Linear Cultural Heritage

[![IEEE TGRS](https://img.shields.io/badge/Journal-IEEE%20TGRS-00629B.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.1-EE4C2C.svg)](https://pytorch.org/)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Dataset Access](https://img.shields.io/badge/Dataset-Academic%20Access%20Request-orange.svg)](#laiyuangw-vegocc--laiyuangw-real-dataset)

Official PyTorch implementation, training and evaluation suite, GIS conservation pipeline, and dataset documentation for our *IEEE Transactions on Geoscience and Remote Sensing* (IEEE TGRS) paper.

</div>

![PhysInv-DiffFormer Architecture](assets/fig2_overall.png)

---

## News

- **[2026-12]** Released the complete, clean, ablation-free PyTorch codebase of **PhysInv-DiffFormer** (training, synthetic & zero-shot real-forest evaluation, GIS Shapefile export, risk zonation, 2.5D bare-wall digital twin export, and cross-resolution multi-class extension).
- **[Upcoming]** **LaiyuanGW-VegOcc & LaiyuanGW-Real** (`6,458` tiles, `0.10 m`, `EPSG:4547`) dataset release link will be updated below upon hosting upload (academic access application).
- **[Upcoming]** Pretrained model weights for LaiyuanGW, ISPRS Potsdam, and IGN FLAIR-1 will be released upon acceptance.

---

## Motivation & Core Paradigm

Overhanging vegetation along the mountainous Ming Dynasty Great Wall induces **coupled 2.5D physical degradation**: dense foliage simultaneously conceals narrow (`1.5–4.5 m`) masonry in aerial RGB orthophotos and adds non-structural elevation bias to the digital surface model (DSM):

$$Z_{\mathrm{obs}}(p) = Z_{\mathrm{true}}(p) + h_{\mathrm{canopy}}(p), \qquad h_{\mathrm{canopy}}(p) \ge 0$$

![Coupled 2.5D Occlusion Motivation](assets/fig1_motivation.png)

Rather than passively fusing optical imagery with canopy-corrupted elevation, **PhysInv-DiffFormer** embeds differentiable bare-surface physical inversion directly inside a dual-stream Transformer:

1. **Resolution-Calibrated Geomorphic Encoding (`GeomorphicOperator`, `GeomorphicResidualStem`)**: Parameter-free closed-form plane detrending, multi-scale mask-normalized TPI, GSD-calibrated surface normals, roughness, curvature, and slope-invariant **Four-Axis Bilateral Wall Prominence (BWP)** separating standing wall crests from steep hillsides and collapsed rubble.
2. **Differentiable Bare-Surface Inversion (`DBSIModule`)**: Applied immediately after Stage 1 to estimate canopy thickness $\hat{h}_c$ and occupancy $u_c$, reconstructing the virtual bare surface $Z_{\mathrm{bare}} = (Z_{\mathrm{obs}} - \hat{h}_c)\cdot V$ and recomputing bare-surface geomorphic priors $G_{13}^{\mathrm{bare}}$ inside the forward pass.
3. **Stage-Wise Dual-Surface Co-Fusion (`DSCF-1` to `DSCF-4`)**: Combines dead-zone low-rank foliage nuisance suppression (strict identity mapping on bare stonework), bidirectional cross-modal feature rectification (`CM-FRM`), and height-envelope interval attention fusion across all four pyramid stages.
4. **Geometry-Preserving Decoding (`AllMLPFPN`, `AnisotropicStripBridge`, `BoundedRimReassembly`)**: Integrates physics-gated anisotropic strip bridging ($1\times 7$, $7\times 1$, and dilated $3\times 3$) with bounded $\pm 0.5$-cell sub-pixel rim reassembly. All training-only auxiliary branches are discarded during inference (`53.82 M` parameters, `35.92 GFLOPs`, `13.6 FPS` on NVIDIA A30).

---

## Main Benchmark Results

| Benchmark | Key Metrics | Best Single-RGB | Best Public Multimodal | **PhysInv-DiffFormer (Ours)** |
| :--- | :--- | :---: | :---: | :---: |
| **LaiyuanGW-Syn** (816 tiles, `0.10 m`) | IoU / F1 / BF1 / $\mathrm{IoU}_{\mathrm{shr}}$ (%) | 89.90 / 94.68 / 73.02 / 88.18 | 90.42 / 94.97 / 76.86 / 89.34 | **91.42 / 95.52 / 77.04 / 90.15** |
| **LaiyuanGW-Real** (259 tiles, 21 scenes, zero-shot) | IoU / F1 / BF1 (%) / ASSD (cm)$\downarrow$ | 85.37 / 92.11 / 65.85 / 45.01 | 87.21 / 93.17 / 70.00 / 38.54 | **91.19 / 95.39 / 84.64 / 27.27** |
| **ISPRS Potsdam** (`0.10 m`, 14 test scenes) | mIoU / mF1 / mBF1 / TB-Bld (%) | 82.25 / 90.14 / 56.98 / 67.36 | 83.87 / 91.10 / 59.68 / 72.97 | **84.00 / 91.15 / 61.65 / 73.48** |
| **IGN FLAIR-1** (`0.20 m`, 10 unseen depts.) | mIoU / mF1 / mBF1 / CB-Bld (%) | 51.55 / 65.99 / 23.53 / 47.73 | 53.42 / 67.89 / 24.28 / 50.80 | **53.88 / 68.24 / 29.75 / 53.97** |

- **Preventive Conservation Outputs (LaiyuanGW-Syn):** Four-tier woody bio-erosion risk zonation reaches $\kappa_w = 0.878$ (`95.3%` F1 on high-priority woody-clearance Tiers III and IV, `100.0%` Tier IV recall); 2.5D virtual bare-wall digital twins reduce overall elevation MAE by `59.6%` (`0.45` to `0.18 m`) and heavy-shrub elevation bias by `78.6%` (`1.12` to `0.24 m`).

---

## Repository Structure

```text
PhysInv-DiffFormer/
├── README.md
├── LICENSE
├── requirements.txt
├── assets/                                    # Paper overview, motivation, core modules, and dataset figures
├── configs/
│   ├── laiyuangw_binary.yaml                  # LaiyuanGW-VegOcc binary heritage configuration (0.10 m)
│   ├── potsdam_multiclass.yaml                # ISPRS Potsdam multi-class configuration (0.10 m)
│   └── flair1_multiclass.yaml                 # IGN FLAIR-1 cross-resolution configuration (0.20 m)
├── docs/
│   └── DATASET_CARD.md                        # Detailed LaiyuanGW-VegOcc & LaiyuanGW-Real dataset specification
├── physinv_diffformer/
│   ├── models/
│   │   ├── common.py                          # Shared blocks, local 3x3 ops, and paired stochastic depth
│   │   ├── encoder.py                         # DualMiTB2Encoder (weight-independent RGB & DSM MiT-B2 streams)
│   │   ├── geomorphic.py                      # Sec. III-B: GeomorphicOperator (plane detrend, TPI, BWP) & GeomorphicResidualStem
│   │   ├── dbsi.py                            # Sec. III-C: DBSIModule (Differentiable Bare-Surface Inversion)
│   │   ├── dscf.py                            # Sec. III-D: DeadZoneNuisanceSuppression, CM-FRM, IntervalAttentionFusion, DSCFBlock
│   │   ├── decoder.py                         # Sec. III-E: AllMLPFPN, AnisotropicStripBridge, BoundedRimReassembly, AuxiliaryTSDFHead
│   │   ├── physinv_diffformer.py              # Sec. III-A: Unified PhysInvDiffFormer & deployment pruning
│   │   └── multiclass.py                      # Sec. V-A2: PhysInvDiffFormerMultiClass (ISPRS Potsdam & IGN FLAIR-1)
│   ├── losses/
│   │   └── physinv_loss.py                    # Sec. III-F: Paired differential canopy loss (L_DBSI), L_Ring, L_TSDF, PhysInvLoss
│   ├── datasets/
│   │   └── laiyuangw.py                       # Standard PNG + Float32 GeoTIFF loader, CoLocatedPairSampler, paired augmentations
│   └── utils/
│       ├── metrics.py                         # IoU, F1, BF1, FPR_core, MAE_h, capped ASSD, north-up mosaic Real evaluator
│       └── gis_export.py                      # EPSG:4547 Shapefile vectorization, four-tier risk zonation, bare-wall GeoTIFF export
├── tools/
│   ├── train.py                               # End-to-end training with paired differential supervision
│   ├── test.py                                # Quantitative evaluation on LaiyuanGW-Syn and zero-shot LaiyuanGW-Real
│   ├── infer.py                               # Pruned deployment inference + GIS Shapefile + risk tiers + 2.5D bare-wall export
│   ├── benchmark_efficiency.py                # Parameter count, latency, FPS, and peak VRAM profiler
│   ├── synthesize_25d_vegetation.py           # Physically coupled 2.5D vegetation synthesis engine (Sec. IV-B)
│   └── visualize_sample.py                    # Quick-look tile & Four-Axis BWP renderer
└── sample_data/                               # 3 bundled PNG + GeoTIFF sample tiles for instant verification
```

---

## Getting Started

### 1. Installation

```bash
git clone https://github.com/Greatwallmaker/PhysInv-DiffFormer.git
cd PhysInv-DiffFormer

conda create -n physinv python=3.10 -y
conda activate physinv
pip install -r requirements.txt
```

### 2. Quick Verification on Bundled Sample Tiles

No full dataset download is required to verify the installation and inspect the parameter-free Four-Axis BWP descriptor on the three bundled tiles (`sample_data/`):

```bash
python tools/visualize_sample.py
```

Preview figures are saved to `outputs/previews/`.

### 3. Pretrained Backbone Weights & Data Preparation

1. Download the ImageNet-pretrained `mit_b2.pth` checkpoint (from the official [SegFormer](https://github.com/NVlabs/SegFormer) release) and place it at `weights/mit_b2.pth`.
2. After your dataset access request is approved, extract all `LaiyuanGW-VegOcc` archives into `data/LaiyuanGW-VegOcc/` and verify file integrity:

```bash
python data/LaiyuanGW-VegOcc/verify_dataset.py
```

### 4. Training

Train `PhysInv-DiffFormer` end-to-end on `LaiyuanGW-VegOcc` with paired differential supervision (42 epochs, AdamW, cosine decay, BF16):

```bash
python tools/train.py \
  --config configs/laiyuangw_binary.yaml \
  --data-root data/LaiyuanGW-VegOcc \
  --mit-b2-weights weights/mit_b2.pth \
  --out-dir outputs/laiyuangw_binary
```

### 5. Evaluation (`LaiyuanGW-Syn` & Zero-Shot `LaiyuanGW-Real`)

Evaluate a trained checkpoint (automatically pruning all training-only branches before inference) on both the 816-tile synthetic benchmark and the 21-scene LiDAR-verified real-forest mosaic:

```bash
# Evaluate both LaiyuanGW-Syn (test_syn) and zero-shot LaiyuanGW-Real (test_real)
python tools/test.py \
  --config configs/laiyuangw_binary.yaml \
  --checkpoint outputs/laiyuangw_binary/best.pt \
  --data-root data/LaiyuanGW-VegOcc \
  --split all
```

Use `--split test_syn` or `--split test_real` to evaluate a single split.

### 6. Deployment Inference & GIS Conservation Delivery

Run pruned inference to export binary wall masks, `EPSG:4547` GIS Shapefile wall polygons, four-tier bio-erosion risk zonation (`bioerosion_risk_zonation.csv`), and 2.5D virtual bare-wall GeoTIFFs:

```bash
python tools/infer.py \
  --config configs/laiyuangw_binary.yaml \
  --checkpoint outputs/laiyuangw_binary/best.pt \
  --data-root data/LaiyuanGW-VegOcc \
  --split test_real \
  --out-dir outputs/gis_delivery \
  --export-shp \
  --export-bare-dsm
```

### 7. Complexity & Inference Efficiency Profiling

```bash
python tools/benchmark_efficiency.py --mode binary --batch-size 1
python tools/benchmark_efficiency.py --mode potsdam --batch-size 1
python tools/benchmark_efficiency.py --mode flair1 --batch-size 1
```

---

## LaiyuanGW-VegOcc & LaiyuanGW-Real Dataset

![LaiyuanGW-VegOcc Benchmark Overview](assets/fig4_dataset.png)

**LaiyuanGW-VegOcc** covers the mountainous Ming Dynasty Great Wall corridor in Laiyuan County, Hebei Province, China (`114.62°–114.95°E`, `39.24°–39.50°N`, `~28 × 29 km`, elevation `754–1,457 m`), acquired during the leaf-on season with a DJI Matrice 400 UAV and Zenmuse L3 LiDAR--RGB payload (`EPSG:4547`, unified `0.10 m` grid, `256 × 256` wall-aligned tiles).

| Split | Benchmark Name | Tiles | Description & Supervision |
| :--- | :--- | :---: | :--- |
| `train/` | LaiyuanGW-VegOcc (Train) | **4,438** | 634 original UAV + 3,804 physically coupled 2.5D synthetic tiles |
| `val/` | LaiyuanGW-VegOcc (Val) | **945** | 135 original UAV + 810 physically coupled 2.5D synthetic tiles |
| `test_syn/` | **LaiyuanGW-Syn** | **816** | 136 disjoint base crops × 6 occlusion strata (`53.48 ha` cumulative) |
| `test_real/` | **LaiyuanGW-Real** | **259** | 21 natural mountain forest scenes (`13.52 ha`, 155 LiDAR-verified vector polygons in `LaiyuanGW_Real_GT.shp`) |
| **Total** | -- | **6,458** | Standard 8-bit PNG + DEFLATE Float32 GeoTIFF (`EPSG:4547`) + ESRI Shapefile |

### Dataset Access & Download

> **Dataset Access Request Portal:** `[LINK_TO_BE_ADDED]` *(The download/application link will be updated here once platform upload is complete.)*

To ensure responsible cultural heritage preservation, the full **LaiyuanGW-VegOcc & LaiyuanGW-Real** dataset (`~2.2 GB`, split into modular archives for `docs_and_metadata`, `train`, `val`, `test_syn`, and `test_real`) is distributed under **controlled non-commercial academic access (`CC BY-NC-SA 4.0` + Data Use Agreement)**. Researchers may submit an access request through the hosting platform link above by providing their name, institutional affiliation, institutional email, and a brief description of the intended research purpose.

For the complete file schema, sensor metadata, and label semantics, see [docs/DATASET_CARD.md](docs/DATASET_CARD.md).

```text
data/LaiyuanGW-VegOcc/
├── metadata/           # splits.csv, train/val/test_syn/test_real.txt, EPSG:4547 affine JSONs, sha256_manifest.txt
├── train/              # 4,438 tiles: rgb, dsm, valid, mask, collapse_core, canopy_dh, canopy_alpha
├── val/                # 945 tiles:   rgb, dsm, valid, mask, collapse_core, canopy_dh, canopy_alpha
├── test_syn/           # 816 tiles:   rgb, dsm, valid, mask, collapse_core, canopy_dh, canopy_alpha
└── test_real/          # 259 tiles:   rgb, dsm, valid, review_roi, annotations/LaiyuanGW_Real_GT.shp
```

---

## Citation

If you find this repository or the `LaiyuanGW-VegOcc` benchmark helpful in your research, please cite:

```bibtex
@article{physinvdiffformer2026tgrs,
  title={PhysInv-DiffFormer: Differentiable Bare-Surface Physical Inversion for Multimodal Mapping of Vegetation-Occluded Great Wall Linear Cultural Heritage},
  author={Author One and Author Two and Author Three},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2026}
}
```

---

## License & Acknowledgements

- **Source Code:** Released under the [MIT License](LICENSE).
- **Dataset:** Released for non-commercial academic and cultural heritage conservation research under `CC BY-NC-SA 4.0` and the dataset's `DATA_USE_AGREEMENT.md`.
- **Acknowledgements:** Our implementation builds upon the hierarchical Mix Transformer encoder from [SegFormer](https://github.com/NVlabs/SegFormer) and cross-modal rectification design from [CMX](https://github.com/huaaaliu/RGBX_Semantic_Segmentation). We also thank the providers of the [ISPRS Potsdam](https://www.isprs.org/education/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx) and [IGN FLAIR-1](https://ignf.github.io/FLAIR/) benchmarks.
