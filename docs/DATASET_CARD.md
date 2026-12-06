# LaiyuanGW-VegOcc & LaiyuanGW-Real Dataset Card

**LaiyuanGW-VegOcc** is a sub-decimeter (`0.10 m/px`) multimodal RGB--DSM UAV benchmark for vegetation-occluded Ming Dynasty Great Wall linear heritage mapping, physical canopy height inversion, and zero-shot natural forest generalization.

---

## 1. Study Area & Sensor Specifications

| Property | Specification |
| :--- | :--- |
| **Geographic Region** | Laiyuan Ming Dynasty Great Wall corridor, Hebei, China (`114.62°E–114.95°E`, `39.24°N–39.50°N`, `~28 × 29 km`) |
| **UAV Platforms & Payload** | DJI Matrice 350 RTK & Matrice 400 with DJI Zenmuse L2 integrated LiDAR--RGB payload (`~150 m` AGL) |
| **Reconstruction & CRS** | DJI Terra DOM + absolute-elevation DSM + offline 3D point clouds; unified to `EPSG:4547` (CGCS2000 / 3-degree Gauss--Krüger CM 114E) |
| **Spatial Resolution & Tile Size** | `0.10 m/px`, wall-aligned `256 × 256` tiles (`25.6 m × 25.6 m` footprint, `12.8 m` along-wall stride) |
| **Minimum Joint Validity** | `>= 99.70%` across all retained tiles |
| **Modalities (Raster Inputs)** | 8-bit 3-channel RGB DOM (`*.png`) + 32-bit float georeferenced DSM (`*.tif`, meters) + binary validity mask (`*.png`) |

---

## 2. Dataset Splits (6,458 Total Tiles)

| Split | Mother Crops | Original UAV | Coupled Grass Syn | Coupled Shrub Syn | Total Tiles | Ground-Truth Format |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `train` | 634 | 634 | 1,902 | 1,902 | **4,438** | Pixel masks + `collapse_core` + `canopy_dh` + `canopy_alpha` |
| `val` | 135 | 135 | 405 | 405 | **945** | Pixel masks + `collapse_core` + `canopy_dh` + `canopy_alpha` |
| `test_syn` | 136 | -- | 408 | 408 | **816** | Pixel masks + `collapse_core` + `canopy_dh` + `canopy_alpha` (`53.48 ha` cumulative; `83,195.6 m²` masonry obs.) |
| `test_real` (`LaiyuanGW-Real`) | 259 real tiles (21 scenes) | 259 | -- | -- | **259** | Independent LiDAR-verified vector polygons (`LaiyuanGW_Real_GT.shp`, 155 polygons, `18,650.59 m²`, `13.52 ha`) |
| **Total** | **905 mothers + 259 real** | **1,028** | **2,715** | **2,715** | **6,458** | Standard PNG + Georeferenced Float32 GeoTIFF (`EPSG:4547`) + Shapefile |

---

## 3. Standard Directory Layout (QGIS / ArcGIS Pro Ready)

All elevation rasters (`dsm/*.tif`, `canopy_dh/*.tif`) are georeferenced 32-bit floating-point GeoTIFFs in `EPSG:4547` (DEFLATE-compressed, `NaN` nodata), directly loadable in QGIS and ArcGIS Pro alongside `test_real/annotations/LaiyuanGW_Real_GT.shp`.

```text
LaiyuanGW-VegOcc/
├── metadata/
│   ├── splits.csv                     # Master manifest for all 6,458 tiles
│   ├── train.txt                      # 4,438 tile IDs
│   ├── val.txt                        # 945 tile IDs
│   ├── test_syn.txt                   # 816 tile IDs
│   ├── test_real.txt                  # 259 zero-shot real-forest tile IDs
│   ├── dsm_train_stats.json           # Training-split centered DSM statistics
│   ├── real259_geo_transforms.json    # EPSG:4547 affine transforms & scene IDs
│   ├── tile_geo_transforms.json       # EPSG:4547 affine transforms for all 6,458 tiles
│   └── sha256_manifest.txt            # SHA-256 checksums for metadata & vector files
├── train/                             # 4,438 tiles
│   ├── rgb/*.png                      # 8-bit RGB orthophoto (256x256)
│   ├── dsm/*.tif                      # Float32 georeferenced DSM (EPSG:4547, meters)
│   ├── valid/*.png                    # 8-bit binary validity mask (0 or 255)
│   ├── mask/*.png                     # 8-bit label (0: bg/collapse, 1: intact wall, 255: ignore)
│   ├── collapse_core/*.png            # 8-bit conservative collapse negative core (0 or 255)
│   ├── canopy_dh/*.tif                # Float32 georeferenced coupled canopy lift Δh (meters)
│   └── canopy_alpha/*.png             # 8-bit optical canopy opacity (0..255 -> [0, 1])
├── val/                               # 945 tiles (same 7 subfolders)
├── test_syn/                          # 816 tiles (same 7 subfolders; Z_true = Z_obs - canopy_dh)
└── test_real/                         # 259 zero-shot natural forest tiles (21 scenes)
    ├── rgb/*.png                      # 8-bit RGB orthophoto (256x256)
    ├── dsm/*.tif                      # Float32 georeferenced DSM (EPSG:4547, meters)
    ├── valid/*.png                    # 8-bit binary validity mask (0 or 255)
    ├── review_roi/*.png               # 8-bit priority occlusion review ROI (0 or 255)
    └── annotations/
        └── LaiyuanGW_Real_GT.{shp,shx,dbf,prj,cpg}  # 155 LiDAR-verified intact masonry polygons (EPSG:4547)
```

---

## 4. Label Semantics & Coupled 2.5D Synthesis Protocol

- **Semantic Labels (`mask/*.png`)**:
  - `1`: Intact standing masonry (`walls`, `watchtowers`, `beacon towers`) excluding the `±1.0 m` collapse transition ignore band.
  - `0`: Background terrain and collapsed earthen rubble (`collapse_core` marks the conservative `-1.0 m` inner collapse core used to evaluate `FPR_core`).
  - `255`: Ignore pixels (`±1.0 m` collapse transition band or invalid DSM boundaries).
- **Coupled 2.5D Vegetation Strata**: Each mother tile yields six stratified variants crossing `{Herbaceous Grass, Woody Shrub} × {Light, Medium, Heavy}` with realized wall occlusions of `30.0%`, `52.5%`, and `76.0%`, peak crown lifts of `0.18–0.70 m` (grass) and `0.65–2.15 m` (shrub), shared optical/elevation support, and invariant structural labels (`Y_syn == Y_orig`).
- **Real-Forest Ground Truth (`LaiyuanGW-Real`)**: All 259 real-forest tiles (21 scenes, `13.52 ha`) were digitized in ArcGIS Pro by jointly overlaying the `0.10 m` DOM, absolute DSM, and synchronized Zenmuse L2 3D LiDAR point clouds, yielding 155 intact masonry polygons (`18,650.59 m²`, including `11,038.14 m²` inside priority occlusion ROIs).

---

## 5. License & Availability

The complete 6,458-tile `LaiyuanGW-VegOcc` benchmark and `LaiyuanGW-Real` vector ground truth will be publicly released for academic research under the MIT / CC-BY-4.0 license upon manuscript acceptance.
