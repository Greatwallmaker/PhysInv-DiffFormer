"""Local-metric vector export, four-tier bio-erosion risk zonation, and 2.5D bare-wall surface export (Section V-F)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np


def classify_bioerosion_risk(
    wall_mask: np.ndarray,
    h_eff: np.ndarray,
    pixel_size_m: float = 0.10,
    woody_h95_thresh_m: float = 0.90,
    woody_vol_thresh_m3: float = 70.0,
) -> Dict[str, float | int | str]:
    """Classify a Great Wall tile into Tier I-IV woody bio-erosion risk (Section V-F).

    - Tier I   (Routine Patrol): Minimal cover on intact masonry (h_95 < 0.25 m)
    - Tier II  (Retain Grass): Shallow herbaceous grass (< 0.90 m) stabilizing slopes
    - Tier III (Targeted Clearance): Woody encroachment (h_95 >= 0.90 m, volume < 70 m^3)
    - Tier IV  (Severe Encroachment): Heavy woody burial (h_95 >= 0.90 m, volume >= 70 m^3)
    """
    wall = wall_mask.astype(bool)
    if not wall.any():
        return {"tier": 1, "label": "Tier I (Routine Patrol)", "h95_m": 0.0, "volume_m3": 0.0, "wall_area_m2": 0.0}

    h_on_wall = np.clip(h_eff[wall].astype(np.float32), 0.0, None)
    h95 = float(np.percentile(h_on_wall, 95))
    area_m2 = float(wall.sum() * (pixel_size_m ** 2))
    vol_m3 = float(h_on_wall.sum() * (pixel_size_m ** 2))

    if h95 >= woody_h95_thresh_m and vol_m3 >= woody_vol_thresh_m3:
        tier, label = 4, "Tier IV (Severe Encroachment)"
    elif h95 >= woody_h95_thresh_m:
        tier, label = 3, "Tier III (Targeted Clearance)"
    elif h95 >= 0.25:
        tier, label = 2, "Tier II (Retain Grass)"
    else:
        tier, label = 1, "Tier I (Routine Patrol)"

    return {
        "tier": tier,
        "label": label,
        "h95_m": round(h95, 3),
        "volume_m3": round(vol_m3, 2),
        "wall_area_m2": round(area_m2, 2),
    }


def export_bare_wall_geotiff(
    out_path: Path,
    z_bare: np.ndarray,
    valid: np.ndarray,
    transform=None,
    crs_epsg: int | None = None,
) -> None:
    """Export estimated bare-wall elevation surface as DEFLATE-compressed Float32 TIFF.

    Defaults to tag-free, de-georeferenced Float32 TIFF (`crs_epsg=None`) so no geographic
    coordinates or CRS metadata are embedded unless explicitly requested by the caller.
    """
    arr = np.where(valid.astype(bool), z_bare.astype(np.float32), np.nan).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if crs_epsg is None or transform is None:
        import tifffile

        tifffile.imwrite(str(out_path), arr, compression="deflate", metadata=None)
        return

    import rasterio
    from rasterio.crs import CRS

    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="float32",
        crs=CRS.from_epsg(crs_epsg),
        transform=transform,
        compress="deflate",
        predictor=1,
        nodata=np.nan,
    ) as dst:
        dst.write(arr, 1)


def export_wall_polygons_shapefile(
    out_shp: Path,
    masks_and_transforms: List[tuple],
    min_area_m2: float = 4.0,
    crs_epsg: int | None = None,
) -> int:
    """Vectorize predicted wall masks to ESRI Shapefile polygons (de-georeferenced local metric by default)."""
    import fiona
    from rasterio.features import shapes
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union

    geoms = []
    for mask, tf in masks_and_transforms:
        m = mask.astype(np.uint8)
        for geom_dict, val in shapes(m, mask=(m == 1), transform=tf):
            if val == 1:
                g = shape(geom_dict)
                if not g.is_valid:
                    g = g.buffer(0)
                if g.area >= min_area_m2:
                    geoms.append(g)

    merged = unary_union(geoms) if geoms else None
    polys = []
    if merged is not None and not merged.is_empty:
        if merged.geom_type == "Polygon":
            polys = [merged]
        elif merged.geom_type == "MultiPolygon":
            polys = [p for p in merged.geoms if p.area >= min_area_m2]

    out_shp.parent.mkdir(parents=True, exist_ok=True)
    schema = {"geometry": "Polygon", "properties": {"poly_id": "int", "area_m2": "float"}}
    crs_arg = None
    if crs_epsg is not None:
        from fiona.crs import from_epsg

        crs_arg = from_epsg(crs_epsg)
    with fiona.open(out_shp, "w", driver="ESRI Shapefile", crs=crs_arg, schema=schema) as dst:
        for idx, poly in enumerate(polys, start=1):
            dst.write({"geometry": mapping(poly), "properties": {"poly_id": idx, "area_m2": round(poly.area, 2)}})
    return len(polys)
