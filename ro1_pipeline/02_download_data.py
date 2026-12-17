"""
STEP 2 - Download the FREE image + GIS sources (no account needed) from the
Microsoft Planetary Computer STAC catalogue and OpenStreetMap.

    python 02_download_data.py                 # corridor: Sentinel-2 T1 + T2, WorldCover, DEM, water
    python 02_download_data.py --what train    # bigger area used only to TRAIN Swin (config.TRAIN_BBOX)
    python 02_download_data.py --what all
    add --force to overwrite files that already exist

What you get (work/raster/ and work/vector/):
    s2_T1.tif / s2_T2.tif        annual cloud-masked MEDIAN composites, bands R,G,B,NIR,
                                 uint16 = reflectance x 10000, 0 = no valid observation
    worldcover_T1.tif            ESA WorldCover 2021 (10 m land cover) = training labels
    dem.tif                      Copernicus DEM GLO-30 (metres) on the UTM grid
    gsw_occurrence.tif           JRC Global Surface Water occurrence (% of time under water)
    waterways.gpkg               rivers / streams / canals / drains from OpenStreetMap
"""
import argparse
import shutil

import geopandas as gpd
import numpy as np
import rasterio
import xarray as xr

import config as C
from utils import overpass_lines, utm_epsg, write_geotiff

BANDS = ["B04", "B03", "B02", "B08"]          # R, G, B, NIR -> first three are RGB for Swin
SCL_BAD = [0, 1, 3, 8, 9, 10, 11]             # no-data, saturated, cloud shadow, clouds, cirrus, snow


# ----------------------------------------------------------------------------- helpers
def catalog():
    import pystac_client
    return pystac_client.Client.open(C.STAC_URL)


def sign():
    import planetary_computer
    return planetary_computer.sign


def geobox_to_rio(gb):
    """odc GeoBox -> (rasterio Affine, rasterio CRS)."""
    transform = getattr(gb, "affine", None) or gb.transform
    crs = rasterio.crs.CRS.from_wkt(gb.crs.to_wkt())
    return transform, crs


def radiometry(item):
    """(scale, offset) turning this scene's digital numbers into reflectance.
    odc-stac returns RAW digital numbers, and since processing baseline 04.00 (Jan 2022)
    Sentinel-2 L2A carries a +1000 offset, so we must apply it ourselves."""
    rb = (item.assets["B04"].extra_fields.get("raster:bands") or [{}])[0]
    if "scale" in rb:
        return float(rb["scale"]), float(rb.get("offset", 0.0))
    try:
        new = float(item.properties.get("s2:processing_baseline", "")) >= 4.0
    except ValueError:
        new = True
    return 1e-4, (-0.1 if new else 0.0)


def pick_scenes(items):
    """Per MGRS tile keep the S2_MAX_SCENES least-cloudy scenes (even coverage)."""
    by_tile = {}
    for it in items:
        by_tile.setdefault(it.properties.get("s2:mgrs_tile", "all"), []).append(it)
    chosen = []
    for its in by_tile.values():
        its.sort(key=lambda i: i.properties.get("eo:cloud_cover", 100))
        chosen += its[:C.S2_MAX_SCENES]
    return chosen


# ----------------------------------------------------------------------------- Sentinel-2
def s2_composite(bbox, date_range, epsg, out_path):
    from odc.stac import stac_load
    items = list(catalog().search(
        collections=["sentinel-2-l2a"], bbox=bbox, datetime=date_range,
        query={"eo:cloud_cover": {"lt": C.S2_MAX_CLOUD}}).items())
    if not items:
        raise SystemExit(f"No Sentinel-2 scenes for {date_range}. Relax S2_MAX_CLOUD or the dates.")
    items = pick_scenes(items)
    print(f"  Sentinel-2 {date_range}: using {len(items)} scenes")

    groups = {}
    for it in items:
        groups.setdefault(radiometry(it), []).append(it)

    parts, geobox = [], None
    for (scale, offset), its in groups.items():
        kw = dict(bands=BANDS + ["SCL"], chunks={"x": 512, "y": 512}, groupby="solar_day",
                  dtype="uint16", nodata=0, patch_url=sign())
        if geobox is None:
            kw.update(bbox=bbox, crs=f"EPSG:{epsg}", resolution=C.S2_RES_M)
        else:
            kw.update(geobox=geobox)
        ds = stac_load(its, **kw)
        if geobox is None:
            geobox = ds.odc.geobox
        dn = ds[BANDS].to_dataarray("band").astype("float32")          # (band, time, y, x)
        bad = ds["SCL"].isin(SCL_BAD)                               # (time, y, x)
        parts.append((dn * scale + offset).where((dn > 0) & ~bad))

    refl = xr.concat(parts, dim="time").chunk({"time": -1})
    print("  computing median composite (this downloads the pixels; can take several minutes) ...")
    med = refl.median("time", skipna=True).compute().values        # (4, H, W), NaN = no data

    valid = np.isfinite(med).all(axis=0)
    out = np.where(valid[None], np.clip(np.rint(med * 10000), 1, 10000), 0).astype("uint16")
    transform, crs = geobox_to_rio(geobox)
    write_geotiff(out_path, out, transform, crs, nodata=0, descriptions=["red", "green", "blue", "nir"])
    print(f"  wrote {out_path}  ({out.shape[2]}x{out.shape[1]} px, {100 * valid.mean():.1f}% valid)")
    return geobox


def worldcover(geobox, bbox, out_path):
    from odc.stac import stac_load
    items = [i for i in catalog().search(collections=["esa-worldcover"], bbox=bbox).items()
             if i.properties.get("esa_worldcover:product_version") == C.WORLDCOVER_VERSION]
    if not items:
        print("  ! no WorldCover items found - check WORLDCOVER_VERSION"); return
    ds = stac_load(items, bands=["map"], geobox=geobox, resampling="nearest", dtype="uint8",
                   nodata=0, patch_url=sign(), chunks={})
    arr = ds["map"].max("time").compute().values
    transform, crs = geobox_to_rio(geobox)
    write_geotiff(out_path, arr, transform, crs, nodata=0)
    print(f"  wrote {out_path}")


def dem_and_water(bbox, epsg):
    from odc.stac import stac_load
    kw = dict(bbox=bbox, crs=f"EPSG:{epsg}", resolution=C.DEM_RES_M, patch_url=sign(), chunks={})
    # --- DEM
    items = list(catalog().search(collections=["cop-dem-glo-30"], bbox=bbox).items())
    ds = stac_load(items, bands=["data"], resampling="bilinear", dtype="float32", nodata=-9999, **kw)
    dem = ds["data"].max("time").compute()
    transform, crs = geobox_to_rio(ds.odc.geobox)
    write_geotiff(C.P["dem"], dem.values, transform, crs, nodata=-9999)
    print(f"  wrote {C.P['dem']}")
    # --- JRC Global Surface Water occurrence (flood / permanent-water proxy)
    items = list(catalog().search(collections=["jrc-gsw"], bbox=bbox).items())
    if not items or "occurrence" not in items[0].assets:
        avail = list(items[0].assets) if items else "no items"
        print(f"  ! JRC-GSW 'occurrence' asset not found (available: {avail}); skipping")
        return
    ds = stac_load(items, bands=["occurrence"], resampling="nearest", dtype="uint8", nodata=255, **kw)
    occ = ds["occurrence"].max("time").compute()
    transform, crs = geobox_to_rio(ds.odc.geobox)
    write_geotiff(C.P["gsw"], occ.values, transform, crs, nodata=255)
    print(f"  wrote {C.P['gsw']}")


def waterways(bbox, epsg):
    if C.WATERWAYS_PATH:
        gpd.read_file(C.WATERWAYS_PATH).to_crs(epsg).to_file(C.P["waterways"], driver="GPKG")
        print("  waterways copied from WATERWAYS_PATH"); return
    w = overpass_lines(bbox, '["waterway"~"^(river|stream|canal|drain)$"]')
    w.to_crs(epsg).to_file(C.P["waterways"], driver="GPKG")
    print(f"  wrote {C.P['waterways']} ({len(w)} OSM waterways)")


# ----------------------------------------------------------------------------- main
def todo(path, force):
    if path.exists() and not force:
        print(f"  skip (exists): {path.name}  (use --force to redo)")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["study", "train", "all"], default="study")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.what in ("study", "all"):
        corridor = gpd.read_file(C.P["corridor"])
        epsg = corridor.crs.to_epsg()
        bbox = tuple(corridor.to_crs(4326).total_bounds)
        print(f"STUDY corridor  bbox={tuple(round(v, 4) for v in bbox)}  EPSG:{epsg}")
        geobox = None
        for key, rng in (("s2_T1", C.T1_RANGE), ("s2_T2", C.T2_RANGE)):
            if todo(C.P[key], args.force):
                gb = s2_composite(bbox, rng, epsg, C.P[key])
                if geobox is None:
                    geobox = gb
        if todo(C.P["wc_T1"], args.force):
            if geobox is None:   # composite existed already -> reuse its grid
                with rasterio.open(C.P["s2_T1"]) as src:
                    from odc.geo.geobox import GeoBox
                    geobox = GeoBox((src.height, src.width), src.transform, src.crs)
            worldcover(geobox, bbox, C.P["wc_T1"])
        if todo(C.P["dem"], args.force):
            dem_and_water(bbox, epsg)
        if todo(C.P["waterways"], args.force):
            waterways(bbox, epsg)

    if args.what in ("train", "all"):
        if C.TRAIN_BBOX is None:
            raise SystemExit("Set TRAIN_BBOX in config.py first (a larger area for training).")
        w, s, e, n = C.TRAIN_BBOX
        epsg = utm_epsg((w + e) / 2, (s + n) / 2)
        print(f"TRAIN area  bbox={C.TRAIN_BBOX}  EPSG:{epsg}")
        if todo(C.P["train_s2"], args.force):
            gb = s2_composite(C.TRAIN_BBOX, C.T1_RANGE, epsg, C.P["train_s2"])
            worldcover(gb, C.TRAIN_BBOX, C.P["train_wc"])
    print("Done.")


if __name__ == "__main__":
    main()
