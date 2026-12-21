# LaiyuanGW-VegOcc & LaiyuanGW-Real Dataset Card

**LaiyuanGW-VegOcc** (including **LaiyuanGW-Syn** and **LaiyuanGW-Real**) is a `0.10 m` multimodal UAV RGB--DSM benchmark for mapping vegetation-occluded Ming Dynasty Great Wall linear cultural heritage, evaluating physically coupled 2.5D canopy-elevation degradation, and testing zero-shot transfer in natural mountain forests.

> **Geolocation Anonymization / 地理坐标脱敏声明:** For cultural heritage site security, **all geographic coordinates, coordinate reference systems (CRS/EPSG tags), `.prj` files, corridor maps, and absolute sea-level elevation datums have been completely removed** from the released dataset. All Float32 TIFF rasters are plain tag-free relative elevation grids (`0.10 m/px`), and the `LaiyuanGW-Real` vector polygons and tile transforms use independent, shuffled per-scene local metric coordinates (`0.10 m` scale) with zero geographic location information while preserving exact metric evaluation parity.

---

## 1. Study Context & Sensor Specifications

| Property | Specification |
| :--- | :--- |
| **Heritage Context** | Mountainous Ming Dynasty Great Wall linear heritage corridors (Hebei Province, China; fully de-georeferenced prior to release) |
| **Acquisition Season & Platform** | Leaf-on season (late May to early June 2026); DJI Matrice 400 UAV with Zenmuse L3 payload (dual 100 MP RGB cameras + multi-return LiDAR operated primarily at `350 kHz`, median altitude `206 m` AGL, predominantly `180–235 m`) |
| **Coordinate & Elevation Anonymization** | Native DOMs (`2.0–3.1 cm` GSD) and DSMs (`4.0–6.1 cm` GSD) were resampled onto a unified `0.10 m` metric grid and **completely stripped of all CRS/EPSG headers, geographic coordinates, and absolute sea-level elevation datums** (DSM values are stored as relative local elevation in meters around `0.0 m`) |
| **Spatial Resolution & Tiling** | Unified `0.10 m` local metric grid (bilinear resampling from 23 selected corridor scenes out of 29 flights); wall-aligned `256 × 256` tiles (`25.6 × 25.6 m` footprint, `12.8 m` along-wall stride) |
| **Raster Modalities** | 8-bit 3-channel RGB DOM (`*.png`) + tag-free DEFLATE-compressed 32-bit float relative DSM (`*.tif`, meters, `NaN` nodata) + binary joint validity mask (`*.png`) |

---

## 2. Dataset Splits (6,458 Total Tiles)

To prevent spatial leakage, candidate base crops intersecting the 259 held-out natural-forest tiles were removed first, and the remaining 905 base crops were partitioned by spatially disjoint clusters.

| Split Directory | Benchmark Name | Base Crops | Original UAV | Coupled Grass | Coupled Shrub | Total Tiles | Ground-Truth Format |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `train/` | LaiyuanGW-VegOcc (Train) | 634 | 634 | 1,902 | 1,902 | **4,438** | Pixel masks + `collapse_core` + `canopy_dh` + `canopy_alpha` |
| `val/` | LaiyuanGW-VegOcc (Val) | 135 | 135 | 405 | 405 | **945** | Pixel masks + `collapse_core` + `canopy_dh` + `canopy_alpha` |
| `test_syn/` | **LaiyuanGW-Syn** | 136 | -- | 408 | 408 | **816** | Pixel masks + `collapse_core` + `canopy_dh` + `canopy_alpha` (`4.81 ha` unique / `53.48 ha` cumulative; `83,195.6 m²` masonry obs.) |
| `test_real/` | **LaiyuanGW-Real** | 259 tiles (21 scenes) | 259 | -- | -- | **259** | LiDAR-referenced local-metric vector polygons (`LaiyuanGW_Real_GT.shp`, 155 intact wall polygons, `18,650.59 m²`, `13.52 ha` deduplicated mosaic) |
| **Total** | -- | **905 base + 259 real** | **1,028** | **2,715** | **2,715** | **6,458** | Standard PNG + tag-free Float32 TIFF + CRS-less ESRI Shapefile |

---

## 3. Standard Directory Layout (PyTorch Ready, Fully De-Georeferenced)

```text
LaiyuanGW-VegOcc/
├── README.md
├── DATASET_CARD.md
├── DATA_USE_AGREEMENT.md
├── LICENSE
├── verify_dataset.py
├── previews/
├── metadata/
│   ├── splits.csv                       # Master manifest for all 6,458 tiles (no CRS / no coordinates)
│   ├── train.txt                        # 4,438 training tile IDs
│   ├── val.txt                          # 945 validation tile IDs
│   ├── test_syn.txt                     # 816 LaiyuanGW-Syn tile IDs
│   ├── test_real.txt                    # 259 LaiyuanGW-Real zero-shot tile IDs
│   ├── dsm_train_stats.json             # Training-split relative DSM statistics
│   ├── real259_local_transforms.json    # Anonymized per-scene local-metric affines (0.10 m, zero CRS)
│   └── sha256_manifest.txt              # SHA-256 checksums for metadata, docs & Shapefile
├── train/                               # 4,438 tiles
│   ├── rgb/*.png                        # 8-bit RGB orthophoto (256 x 256)
│   ├── dsm/*.tif                        # Tag-free Float32 relative DSM (meters, mother-median centered)
│   ├── valid/*.png                      # 8-bit binary validity mask (0 or 255)
│   ├── mask/*.png                       # 8-bit label (0: bg/rubble, 1: intact wall, 255: ignore)
│   ├── collapse_core/*.png              # 8-bit conservative collapsed-ruin negative core (0 or 255)
│   ├── canopy_dh/*.tif                  # Tag-free Float32 coupled canopy lift Δh (meters)
│   └── canopy_alpha/*.png               # 8-bit optical canopy opacity (0..255 -> [0, 1])
├── val/                                 # 945 tiles (same 7 subfolders)
├── test_syn/                            # 816 LaiyuanGW-Syn tiles (same 7 subfolders; Z_orig_rel = Z_obs_rel - canopy_dh)
└── test_real/                           # 259 zero-shot natural mountain forest tiles (21 scenes)
    ├── rgb/*.png                        # 8-bit RGB orthophoto (256 x 256)
    ├── dsm/*.tif                        # Tag-free Float32 relative DSM (meters, tile-median centered)
    ├── valid/*.png                      # 8-bit binary validity mask (0 or 255)
    ├── review_roi/*.png                 # 8-bit priority occlusion region mask (0 or 255)
    └── annotations/
        └── LaiyuanGW_Real_GT.{shp,shx,dbf,cpg}  # 155 local-metric wall polygons (no .prj, zero geographic coords)
```

---

## 4. Label Semantics & Physically Coupled 2.5D Synthesis

- **Semantic Labels (`mask/*.png`)**:
  - `1`: Intact wall footprint $\mathcal{P}\setminus\mathcal{U}$ delineated under multi-stage quality review with 3D LiDAR verification.
  - `0`: Background terrain and collapsed earthen rubble (`collapse_core/*.png` marks the conservative `-1.0 m` eroded rubble negative core $\mathcal{C}_{\mathrm{core}}$ used for $\mathrm{FPR}_{\mathrm{core}}$ evaluation).
  - `255`: Ignore pixels covering the `±1.0 m` transition band $\mathcal{U}$ and invalid-pixel boundaries.
- **Coupled 2.5D Vegetation Strata**: Each base tile generates six stratified variants crossing `{Herbaceous Grass, Woody Shrub} × {Light, Medium, Heavy}` using three spatial placement patterns (`30%` centered along the wall interior, `50%` straddling the parapet edge, `20%` scattered along flanking seams), with realized wall occlusions of `30.0%`, `52.5%`, and `76.0%`, peak crown lifts of `0.18–0.70 m` (grass) and `0.65–2.15 m` (woody shrubs), shared optical/elevation support, same-tile green texture in `99.37%` of variants, and invariant structural labels ($Y_{\mathrm{syn}} \equiv Y_{\mathrm{orig}}$).
- **Natural-Forest Ground Truth (`LaiyuanGW-Real`)**: All 259 held-out natural-forest tiles across 21 scenes (`19` scenes with intact walls and `2` scenes with collapsed ruins only, deduplicated mosaic area `13.52 ha`) were delineated by overlaying co-registered DOMs, observed DSMs, and available 3D LiDAR point clouds, yielding `155` intact wall polygons (`18,650.59 m²`, of which `11,038.14 m²` lie within priority occlusion regions). Prior to release, each of the 21 scenes was independently shifted onto an isolated local metric coordinate slot (`0.10 m/px`, `>1,000 m` inter-scene separation, shuffled order, no `.prj`), guaranteeing bit-exact mosaic evaluation (`IoU`, `BF1`, `ASSD`) with zero geographic coordinate leakage.

---

## 5. Access Policy & License

- **Primary Dataset Portal (Science Data Bank / ScienceDB):** <https://doi.org/10.57760/sciencedb.01efy> (`DOI: 10.57760/sciencedb.01efy`)
- **Optional International Mirror (Hugging Face Gated Access):** <https://huggingface.co/datasets/TanWeiJie123/LaiyuanGW-VegOcc> (`DOI: 10.57967/hf/12485`)
- **Approval Schedule / 审批开放说明:** Access requests will be approved **only after the associated IEEE TGRS manuscript is formally published**; applications submitted before publication will not be approved. （本数据集将在关联论文正式发表后开放审批获取，论文发表前暂不予审批通过。）
- **License:** `CC BY-NC-SA 4.0` with academic non-commercial Data Use Agreement (no commercial use, no unauthorized redistribution, mandatory citation).
