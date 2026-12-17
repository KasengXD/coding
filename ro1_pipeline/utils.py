"""utils.py - small helpers shared by the scripts."""
import numpy as np
import geopandas as gpd
import rasterio
from shapely import force_2d
from shapely.geometry import LineString

import config as C

OVERPASS_URL = "https://overpass-api.de/api/interpreter"


# ----------------------------------------------------------------------------- CRS
def utm_epsg(lon, lat):
    """EPSG code of the WGS84 / UTM zone containing (lon, lat). Report: 'common UTM CRS'."""
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def segments_crs():
    """CRS used for all analysis (written by script 01)."""
    return gpd.read_file(C.P["segments"], layer="segments", rows=1).crs


# ----------------------------------------------------------------------------- raster IO
def write_geotiff(path, arr, transform, crs, nodata=None, descriptions=None, dtype=None):
    """Write (H,W) or (bands,H,W) array as a compressed GeoTIFF that keeps CRS + affine."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
        count=arr.shape[0], dtype=dtype or arr.dtype, crs=crs, transform=transform,
        nodata=nodata, compress="deflate",
    ) as dst:
        dst.write(arr.astype(dtype or arr.dtype))
        if descriptions:
            for i, name in enumerate(descriptions, start=1):
                dst.set_band_description(i, name)


def pixel_to_geo(transform, col, row):
    """Affine pixel -> map coordinates, exactly the equation in Section 2.3.1 of the report:

        [X]   [a b] [col]   [c]
        [Y] = [d e] [row] + [f]
    """
    return (transform.a * col + transform.b * row + transform.c,
            transform.d * col + transform.e * row + transform.f)


def starts(n, size, stride):
    """Window start offsets that cover n pixels (last window may overhang the edge)."""
    s = list(range(0, max(n - size, 0) + 1, stride))
    if s[-1] + size < n:
        s.append(s[-1] + stride)
    return s


def to_network_input(rgb_reflectance):
    """(3,H,W) reflectance -> ImageNet-normalised float32 array for the Swin encoder."""
    x = np.clip(rgb_reflectance / C.REFLECTANCE_SCALE, 0, 1).astype("float32")
    mean = np.array(C.IMAGENET_MEAN, dtype="float32")[:, None, None]
    std = np.array(C.IMAGENET_STD, dtype="float32")[:, None, None]
    return (x - mean) / std


# ----------------------------------------------------------------------------- vector IO
def load_lines(path):
    """Read any line file (gpkg, shp, geojson, kml) -> GeoDataFrame of 2-D LineStrings."""
    gdf = gpd.read_file(path)
    gdf = gdf[gdf.geometry.notna()].explode(index_parts=False)
    gdf = gdf[gdf.geom_type == "LineString"].copy()
    gdf["geometry"] = [force_2d(g) for g in gdf.geometry]
    if gdf.crs is None:
        raise ValueError(f"{path} has no CRS. Define it in QGIS (usually EPSG:4326) and re-export.")
    return gdf[["geometry"]].reset_index(drop=True)


def parse_overpass(js):
    rows = []
    for el in js.get("elements", []):
        geom = el.get("geometry")
        if el.get("type") == "way" and geom and len(geom) >= 2:
            tags = el.get("tags", {})
            rows.append({
                "osm_id": el["id"], "name": tags.get("name"),
                "substance": tags.get("substance"), "location": tags.get("location"),
                "waterway": tags.get("waterway"),
                "geometry": LineString([(p["lon"], p["lat"]) for p in geom]),
            })
    if not rows:
        return gpd.GeoDataFrame({"osm_id": [], "geometry": []}, geometry="geometry", crs=4326)
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=4326)


def overpass_lines(bbox, selector):
    """Download OSM ways. bbox = (west, south, east, north) lon/lat."""
    import requests
    w, s, e, n = bbox
    query = f"[out:json][timeout:180];(way{selector}({s},{w},{n},{e}););out geom;"
    r = requests.post(OVERPASS_URL, data={"data": query}, timeout=240)
    r.raise_for_status()
    return parse_overpass(r.json())


def minmax(series):
    """Min-max scaling to 0..1 (Section 2.3.3 / 2.5.2 of the report). Constant column -> 0."""
    lo, hi = series.min(), series.max()
    if not np.isfinite(lo) or hi == lo:
        return series * 0.0
    return (series - lo) / (hi - lo)


def require_demo_folder(script):
    """Scripts 00 and 08 create FAKE data. Refuse to run in a folder that could hold real data."""
    if "demo" not in C.WORK.name.lower():
        raise SystemExit(
            f"{script} only creates FAKE (synthetic) data and would overwrite real files in '{C.WORK}'.\n"
            "Set RO1_WORK_DIR to a folder whose name contains 'demo' first, e.g.\n"
            "   PowerShell:  $env:RO1_WORK_DIR=\"work_demo\"      bash:  export RO1_WORK_DIR=work_demo\n"
            "On real data skip this script (see README).")
