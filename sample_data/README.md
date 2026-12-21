# Bundled Sample Tiles (`LaiyuanGW-VegOcc` & `LaiyuanGW-Real`)

This directory provides three representative `256 x 256` (`0.10 m` local metric grid, `25.6 x 25.6 m`) UAV tiles demonstrating the standard **8-bit PNG + de-georeferenced Float32 TIFF (relative elevation, zero geographic coordinates / CRS metadata)** data schema used across the full benchmark:

| Sample Folder | Category | Files Included |
| :--- | :--- | :--- |
| `B00024_grass_heavy/` | Coupled heavy herbaceous grass (`LaiyuanGW-Syn`) | `rgb.png`, `dsm.tif`, `valid.png`, `mask.png`, `collapse_core.png`, `canopy_dh.tif`, `canopy_alpha.png` |
| `B00036_shrub_heavy/` | Coupled curved heavy woody shrub (`LaiyuanGW-Syn`) | `rgb.png`, `dsm.tif`, `valid.png`, `mask.png`, `collapse_core.png`, `canopy_dh.tif`, `canopy_alpha.png` |
| `R00151_real_forest/` | Zero-shot natural mountain forest (`LaiyuanGW-Real`) | `rgb.png`, `dsm.tif`, `valid.png`, `review_roi.png` |

Run `python tools/visualize_sample.py` from the repository root to render RGB, centered DSM, parameter-free Four-Axis BWP, wall mask, and coupled canopy lift quick-look previews.

For access to the complete **6,458-tile** `LaiyuanGW-VegOcc` & `LaiyuanGW-Real` benchmark, see [docs/DATASET_CARD.md](../docs/DATASET_CARD.md).
