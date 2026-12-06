# Sample Tiles (`LaiyuanGW-VegOcc` & `LaiyuanGW-Real`)

This folder provides three representative `256 × 256` (`0.10 m/px`, `25.6 m × 25.6 m`) UAV tiles demonstrating the standard **PNG + Float32 GeoTIFF (`EPSG:4547`)** data format used in our benchmark:

| Sample Folder | Category | Files Included | Paper Reference |
| :--- | :--- | :--- | :--- |
| `B00024_grass_heavy/` | Coupled heavy herbaceous grass (`test_syn`) | `rgb.png`, `dsm.tif`, `valid.png`, `mask.png`, `collapse_core.png`, `canopy_dh.tif`, `canopy_alpha.png` | Figs. 1, 3, 5 |
| `B00036_shrub_heavy/` | Coupled curved heavy woody shrub (`test_syn`) | `rgb.png`, `dsm.tif`, `valid.png`, `mask.png`, `collapse_core.png`, `canopy_dh.tif`, `canopy_alpha.png` | Figs. 6(b), 10(b) |
| `R00151_real_forest/` | Zero-shot natural mountain forest (`LaiyuanGW-Real`, `scene_025`) | `rgb.png`, `dsm.tif`, `valid.png`, `review_roi.png` | Figs. 4(b), 7(b), 10(c) |

All elevation rasters (`dsm.tif`, `canopy_dh.tif`) are georeferenced 32-bit floating-point GeoTIFFs (`EPSG:4547`, DEFLATE-compressed) and can be loaded directly in QGIS, ArcGIS Pro, `rasterio`, or `tifffile`.

The complete **6,458-tile** `LaiyuanGW-VegOcc` benchmark and the LiDAR-verified `LaiyuanGW-Real` vector ground truth (`LaiyuanGW_Real_GT.shp`, 155 polygons across 21 scenes) will be released upon paper acceptance. See [docs/DATASET_CARD.md](../docs/DATASET_CARD.md) for the complete dataset specification.
