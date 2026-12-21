<div align="center">

# PhysInv-DiffFormer: Structural-Surface Inversion for Vegetation-Occluded Great Wall Mapping

[![Paper](https://img.shields.io/badge/IEEE%20TGRS-Under%20Review-informational.svg)](#citation)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.1-EE4C2C.svg)](https://pytorch.org/)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![ScienceDB DOI](https://img.shields.io/badge/ScienceDB%20DOI-10.57760%2Fsciencedb.01efy-blue.svg)](https://doi.org/10.57760/sciencedb.01efy)
[![Dataset Access](https://img.shields.io/badge/Dataset-Controlled%20Academic%20Access-orange.svg)](#laiyuangw-vegocc--laiyuangw-real-dataset)

Official PyTorch implementation, training and evaluation suite, GIS conservation pipeline, and dataset documentation for **PhysInv-DiffFormer** and the **LaiyuanGW-VegOcc** benchmark (*submitted to IEEE Transactions on Geoscience and Remote Sensing*).

</div>

![PhysInv-DiffFormer Architecture](assets/fig2_overall.png)

---

## News

- **[2026-12]** Manuscript *"PhysInv-DiffFormer: Structural-Surface Inversion for Vegetation-Occluded Great Wall Mapping"* submitted to *IEEE Transactions on Geoscience and Remote Sensing (TGRS)* (currently under review).
- **[2026-12]** Released the complete, clean, ablation-free PyTorch codebase of **PhysInv-DiffFormer** (training, synthetic & zero-shot natural-forest evaluation, GIS Shapefile export, risk zonation, estimated 2.5D structural-surface export, and cross-resolution multi-class extension).
- **[2026-12]** Archived **LaiyuanGW-VegOcc & LaiyuanGW-Real (v1.0)** (`6,458` tiles, `0.10 m` de-georeferenced local metric grid) on **Science Data Bank (ScienceDB)** at [`https://doi.org/10.57760/sciencedb.01efy`](https://doi.org/10.57760/sciencedb.01efy) (optional international mirror on [Hugging Face Gated Access](https://huggingface.co/datasets/TanWeiJie123/LaiyuanGW-VegOcc)). **All geographic coordinates, CRS/projection tags, map footprints, and absolute elevation datums have been stripped for cultural heritage site security.** **Access approvals will open after the associated paper is formally published; requests submitted prior to publication will not be approved** (3 bundled de-georeferenced tiles in `sample_data/` remain immediately available for code verification).
- **[Upcoming]** Pretrained model weights for LaiyuanGW, ISPRS Potsdam, and IGN FLAIR-1 will be released here.

---

## Motivation & Core Paradigm

Overhanging vegetation along the mountainous Ming Dynasty Great Wall induces **coupled 2.5D physical degradation**: dense foliage simultaneously conceals narrow (`1.5–4.5 m`) masonry in aerial RGB orthophotos and adds non-structural elevation bias to the digital surface model (DSM):

$$Z_{\mathrm{obs}}(p) = Z_{\mathrm{struct}}(p) + h_{\mathrm{canopy}}(p), \qquad h_{\mathrm{canopy}}(p) \ge 0$$

![Coupled 2.5D Occlusion Motivation](assets/fig1_motivation.png)

Rather than passively fusing optical imagery with canopy-corrupted elevation, **PhysInv-DiffFormer** embeds differentiable structural-surface inversion directly inside a dual-stream Transformer:

1. **Resolution-Calibrated Geomorphic Encoding (`GeomorphicOperator`, `GeomorphicResidualStem`)**: Parameter-free closed-form plane detrending, multi-scale mask-normalized TPI, GSD-calibrated surface normals, roughness, curvature, and slope-invariant **Four-Axis Bilateral Wall Prominence (BWP)** separating standing wall crests from steep hillsides and collapsed rubble.
2. **Differentiable Bare-Surface Inversion (`DBSIModule`)**: Applied immediately after Stage 1 to estimate canopy thickness $\hat{h}_c$ and occupancy $u_c$, reconstructing the estimated structural surface $Z_{\mathrm{bare}} = (Z_{\mathrm{obs}} - \hat{h}_c)\cdot V$ and recomputing structural-surface geomorphic priors $G_{13}^{\mathrm{bare}}$ inside the forward pass.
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

- **Preventive Conservation Outputs (LaiyuanGW-Syn):** Four-tier woody bio-erosion risk zonation reaches $\kappa_w = 0.878$ (`95.3%` F1 on high-priority woody-clearance Tiers III and IV, `100.0%` Tier IV recall); estimated 2.5D structural surfaces reduce overall synthetic-reference elevation MAE by `59.6%` (`0.449` to `0.181 m`) and heavy-shrub elevation MAE by `78.6%` (`1.121` to `0.240 m`), with `4.5 cm` MAE on exposed masonry.

---

## Repository Structure

```text
PhysInv-DiffFormer/
├── README.md
├── LICENSE
├── requirements.txt
├── assets/                                    # Architecture, motivation, core modules, and dataset figures
├── configs/
│   ├── laiyuangw_binary.yaml                  # LaiyuanGW-VegOcc binary heritage configuration (0.10 m)
│   ├── potsdam_multiclass.yaml                # ISPRS Potsdam multi-class configuration (0.10 m)
│   └── flair1_multiclass.yaml                 # IGN FLAIR-1 cross-resolution configuration (0.20 m)
├── docs/
│   ├── DATASET_CARD.md                        # Detailed LaiyuanGW-VegOcc & LaiyuanGW-Real dataset specification
│   └── DATA_USE_AGREEMENT.md                  # Chinese-English bilingual academic Data Use Agreement
├── physinv_diffformer/
│   ├── models/
│   │   ├── common.py                          # Shared blocks, local 3x3 ops, and paired stochastic depth
│   │   ├── encoder.py                         # DualMiTB2Encoder (weight-independent RGB & DSM MiT-B2 streams)
│   │   ├── geomorphic.py                      # GeomorphicOperator (plane detrend, TPI, BWP) & GeomorphicResidualStem
│   │   ├── dbsi.py                            # DBSIModule (Differentiable Bare-Surface Inversion)
│   │   ├── dscf.py                            # DeadZoneNuisanceSuppression, CM-FRM, IntervalAttentionFusion, DSCFBlock
│   │   ├── decoder.py                         # AllMLPFPN, AnisotropicStripBridge, BoundedRimReassembly, AuxiliaryTSDFHead
│   │   ├── physinv_diffformer.py              # Unified PhysInvDiffFormer & deployment pruning
│   │   └── multiclass.py                      # PhysInvDiffFormerMultiClass (ISPRS Potsdam & IGN FLAIR-1)
│   ├── losses/
│   │   └── physinv_loss.py                    # Paired differential canopy loss (L_DBSI), L_Ring, L_TSDF, PhysInvLoss
│   ├── datasets/
│   │   └── laiyuangw.py                       # Standard PNG + de-georeferenced Float32 TIFF loader, CoLocatedPairSampler, paired augmentations
│   └── utils/
│       ├── metrics.py                         # IoU, F1, BF1, FPR_core, MAE_h, capped ASSD, local-metric north-up mosaic Real evaluator
│       └── gis_export.py                      # Local-metric Shapefile vectorization, four-tier risk zonation, bare-wall Float32 TIFF export
├── tools/
│   ├── train.py                               # End-to-end training with paired differential supervision
│   ├── test.py                                # Quantitative evaluation on LaiyuanGW-Syn and zero-shot LaiyuanGW-Real
│   ├── infer.py                               # Pruned deployment inference + local-metric Shapefile + risk tiers + 2.5D bare-wall export
│   ├── benchmark_efficiency.py                # Parameter count, latency, FPS, and peak VRAM profiler
│   ├── synthesize_25d_vegetation.py           # Physically coupled 2.5D vegetation synthesis engine
│   └── visualize_sample.py                    # Quick-look tile & Four-Axis BWP renderer
└── sample_data/                               # 3 bundled de-georeferenced PNG + Float32 TIFF sample tiles for instant verification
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

Evaluate a trained checkpoint (automatically pruning all training-only branches before inference) on both the 816-tile synthetic benchmark and the 21-scene LiDAR-referenced natural-forest mosaic:

```bash
# Evaluate both LaiyuanGW-Syn (test_syn) and zero-shot LaiyuanGW-Real (test_real)
python tools/test.py \
  --config configs/laiyuangw_binary.yaml \
  --checkpoint outputs/laiyuangw_binary/best.pt \
  --data-root data/LaiyuanGW-VegOcc \
  --split all
```

Use `--split test_syn` or `--split test_real` to evaluate a single split.

### 6. Deployment Inference & Conservation Outputs

Run pruned inference to export binary wall masks, local-metric wall polygon Shapefiles (without geographic CRS), four-tier bio-erosion risk zonation (`bioerosion_risk_zonation.csv`), and estimated 2.5D relative structural-surface Float32 TIFFs:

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

**LaiyuanGW-VegOcc** covers mountainous Ming Dynasty Great Wall corridors acquired during the leaf-on season with a DJI Matrice 400 UAV and Zenmuse L3 LiDAR--RGB payload (unified `0.10 m` local metric grid, `256 × 256` wall-aligned tiles). **For cultural heritage site security, all geographic coordinates, CRS/EPSG tags, `.prj` files, map basemaps, and absolute sea-level elevation datums have been completely removed**: all TIFFs store tag-free relative elevations in meters, and `LaiyuanGW-Real` evaluation polygons use independent anonymized per-scene local metric coordinates (`0.10 m` scale) preserving exact evaluation parity.

| Split | Benchmark Name | Tiles | Description & Supervision |
| :--- | :--- | :---: | :--- |
| `train/` | LaiyuanGW-VegOcc (Train) | **4,438** | 634 original UAV + 3,804 physically coupled 2.5D synthetic tiles |
| `val/` | LaiyuanGW-VegOcc (Val) | **945** | 135 original UAV + 810 physically coupled 2.5D synthetic tiles |
| `test_syn/` | **LaiyuanGW-Syn** | **816** | 136 disjoint base crops × 6 occlusion strata (`53.48 ha` cumulative) |
| `test_real/` | **LaiyuanGW-Real** | **259** | 21 natural mountain forest scenes (`13.52 ha`, 155 LiDAR-referenced local-metric vector polygons in `LaiyuanGW_Real_GT.shp`) |
| **Total** | -- | **6,458** | Standard 8-bit PNG + tag-free DEFLATE Float32 TIFF + CRS-less ESRI Shapefile |

### Dataset Access & Download

> **Primary Dataset Portal (Science Data Bank / ScienceDB):** [https://doi.org/10.57760/sciencedb.01efy](https://doi.org/10.57760/sciencedb.01efy) (`DOI: 10.57760/sciencedb.01efy`)  
> **Optional International Mirror (Hugging Face Gated Access):** [TanWeiJie123/LaiyuanGW-VegOcc](https://huggingface.co/datasets/TanWeiJie123/LaiyuanGW-VegOcc) (`DOI: 10.57967/hf/12485`)  
> **Access Approval Schedule / 审批开放说明:** The full dataset is currently under pre-publication embargo while the associated manuscript is under review at *IEEE TGRS*. **Access requests will be reviewed and approved only after the paper is formally published; applications submitted prior to publication will not be approved.** (本数据集将在关联论文正式发表后开放审批获取，论文发表前提交的访问申请将不予审批通过。) In the meantime, three bundled sample tiles (`sample_data/`) are provided directly in this repository for immediate installation and code verification.

To ensure responsible cultural heritage preservation, the full **LaiyuanGW-VegOcc & LaiyuanGW-Real (v1.0)** dataset (`~2.16 GB`, split into modular archives for `docs_and_metadata`, `train`, `val`, `test_syn`, and `test_real`) is distributed primarily via **Science Data Bank (ScienceDB)** under **controlled non-commercial academic access (`CC BY-NC-SA 4.0` + Bilingual Data Use Agreement)**. An optional manual-approval mirror is also available on Hugging Face for international researchers. Please review the following documents before submitting an access request with an official institutional email:

- **Dataset Specification:** [docs/DATASET_CARD.md](docs/DATASET_CARD.md)
- **Bilingual Data Use Agreement (中英双语使用协议及申请模板):** [docs/DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md)

After your request is approved, download the archives from ScienceDB (or via the optional Hugging Face mirror CLI below) and verify `SHA256SUMS.txt`:

```bash
# Optional: download from the Hugging Face gated mirror after approval
pip install -U huggingface_hub
hf auth login
hf download TanWeiJie123/LaiyuanGW-VegOcc --repo-type dataset --local-dir ./LaiyuanGW_archives
cd LaiyuanGW_archives && sha256sum -c SHA256SUMS.txt
```

```text
data/LaiyuanGW-VegOcc/
├── metadata/           # splits.csv, train/val/test_syn/test_real.txt, local-metric real259_local_transforms.json, sha256_manifest.txt
├── train/              # 4,438 tiles: rgb, dsm, valid, mask, collapse_core, canopy_dh, canopy_alpha
├── val/                # 945 tiles:   rgb, dsm, valid, mask, collapse_core, canopy_dh, canopy_alpha
├── test_syn/           # 816 tiles:   rgb, dsm, valid, mask, collapse_core, canopy_dh, canopy_alpha
└── test_real/          # 259 tiles:   rgb, dsm, valid, review_roi, annotations/LaiyuanGW_Real_GT.shp
```

---

## Citation

Our manuscript *"PhysInv-DiffFormer: Structural-Surface Inversion for Vegetation-Occluded Great Wall Mapping"* is currently under review at *IEEE Transactions on Geoscience and Remote Sensing (TGRS)*; formal paper BibTeX will be added upon publication. In the meantime, if you use this codebase or the **LaiyuanGW-VegOcc & LaiyuanGW-Real** benchmark in your research, please acknowledge this repository (`https://github.com/Greatwallmaker/PhysInv-DiffFormer`) and cite the dataset DOI:

```bibtex
@dataset{laiyuangw_vegocc_2026,
  author    = {Liu, Tiancheng and Fan, Wenlei and Hu, Qingwu and Zheng, Daoyuan and Ou, Wenwu},
  title     = {LaiyuanGW-VegOcc \& LaiyuanGW-Real (v1.0): A 0.10 m Multimodal UAV RGB-DSM Benchmark for Vegetation-Occluded Ming Dynasty Great Wall Mapping},
  year      = {2026},
  publisher = {Science Data Bank},
  doi       = {10.57760/sciencedb.01efy},
  url       = {https://doi.org/10.57760/sciencedb.01efy}
}
```

---

## License & Acknowledgements

- **Source Code:** Released under the [MIT License](LICENSE).
- **Dataset:** Released for non-commercial academic and cultural heritage conservation research under `CC BY-NC-SA 4.0` and the bilingual [Data Use Agreement](docs/DATA_USE_AGREEMENT.md).
- **Acknowledgements:** Our implementation builds upon the hierarchical Mix Transformer encoder from [SegFormer](https://github.com/NVlabs/SegFormer) and cross-modal rectification design from [CMX](https://github.com/huaaaliu/RGBX_Semantic_Segmentation). We also thank the providers of the [ISPRS Potsdam](https://www.isprs.org/education/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx) and [IGN FLAIR-1](https://ignf.github.io/FLAIR/) benchmarks.
