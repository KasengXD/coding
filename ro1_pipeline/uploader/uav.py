"""
uploader/uav.py - check uploaded UAV images and cut them into the tiles that script 09 expects:

    <tile_id>_img.tif   3-band uint8 GeoTIFF, UAV_TILE_PX x UAV_TILE_PX, in the project CRS, georeferenced
    + one row in uav_tile_index.csv  (tile_id, segment_id, tile_k, x_center, y_center, gsd_m, tile_px, has_mask, ...)

No ground-truth mask is needed (has_mask = False): such tiles are only PREDICTED by script 09, never used for
training or scored against a reference. A missing pipe mask means the whole tile counts as inspected surface.
"""
import re
import time
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, calculate_default_transform
from rasterio.windows import Window
from shapely.geometry import Point
from shapely.strtree import STRtree

import config as C
from uploader import specs
from uploader.satellite import issue
from utils import pixel_to_geo, write_geotiff

AUTO = "(auto by location)"


def _tree(ctx):
    geoms = list(ctx.seg.geometry)
    return STRtree(geoms), geoms, list(ctx.seg.segment_id)


def nearest_segment(ctx, x, y, _cache={}):
    key = id(ctx)
    if key not in _cache:
        _cache.clear()
        _cache[key] = _tree(ctx)
    tree, geoms, ids = _cache[key]
    p = Point(x, y)
    i = int(tree.nearest(p))
    return ids[i], float(geoms[i].distance(p))


def _effective(ds, ctx):
    """-> (reader, transform, width, height, warped). Warps lazily when the CRS differs from the project CRS."""
    if ds.crs == ctx.crs:
        return ds, ds.transform, ds.width, ds.height, False
    vrt = WarpedVRT(ds, crs=ctx.crs, resampling=Resampling.bilinear)
    return vrt, vrt.transform, vrt.width, vrt.height, True


def inspect_uav(path, ctx, tile_px=None):
    """-> dict(info, issues, ok, georef, gsd_m, auto_segment, auto_dist_m, n_tiles)"""
    tile_px = tile_px or C.UAV_TILE_PX
    p = Path(path)
    ext = p.suffix.lower()
    out = {"info": {"file": p.name}, "issues": [], "ok": True, "georef": False, "gsd_m": None,
           "auto_segment": None, "auto_dist_m": None, "n_tiles": 0}
    iss = out["issues"]
    W = H = 0
    sample_mean = None
    try:
        if ext in specs.UAV_GEO_EXTS:
            with rasterio.open(p) as ds:
                out["info"].update(bands=ds.count, dtype=ds.dtypes[0], crs=str(ds.crs) if ds.crs else "none")
                if ds.count < 3:
                    iss.append(issue("error", f"{ds.count} channel(s): RGB (3 channels) is required."))
                if ds.dtypes[0] != "uint8":
                    iss.append(issue("error", f"{ds.dtypes[0]} pixel type: 8-bit RGB is required (export a rendered 8-bit image, e.g. from QGIS or your photogrammetry software)."))
                if ds.count >= 3 and ds.dtypes[0] == "uint8":
                    f = max(1, int(max(ds.width, ds.height) / 600))
                    sample_mean = float(ds.read([1, 2, 3], out_shape=(3, max(1, ds.height // f), max(1, ds.width // f))).mean())
                if ds.crs is not None and not ds.transform.is_identity:
                    out["georef"] = True
                    rd, tr, W, H, warped = _effective(ds, ctx)
                    out["gsd_m"] = abs(tr.a)
                    cx, cy = pixel_to_geo(tr, W / 2, H / 2)
                    out["auto_segment"], out["auto_dist_m"] = nearest_segment(ctx, cx, cy)
                    if warped:
                        iss.append(issue("info", "Different CRS: the image is reprojected to the project CRS when tiles are cut."))
                    if hasattr(rd, "close") and warped:
                        rd.close()
                else:
                    W, H = ds.width, ds.height
                    iss.append(issue("info", "No georeferencing in this file: enter the ground resolution (cm/pixel) and choose the segment."))
        elif ext in specs.UAV_PLAIN_EXTS:
            from PIL import Image
            with Image.open(p) as im:
                W, H = im.size
                out["info"].update(bands=len(im.getbands()), dtype=f"8-bit {im.mode}", crs="none")
                if im.mode not in ("RGB", "RGBA", "L", "P"):
                    iss.append(issue("error", f"Image mode {im.mode} is not supported: use an 8-bit RGB JPEG/PNG."))
                small = im.convert("RGB").resize((min(W, 400), min(H, 400)))
                sample_mean = float(np.asarray(small).mean())
            iss.append(issue("info", "Plain image: enter the ground resolution (cm/pixel) and choose the pipeline segment."))
        else:
            iss.append(issue("error", f"File type '{ext}' is not supported. Use GeoTIFF (.tif/.tiff) or JPEG/PNG."))
    except Exception as ex:                                                     # noqa: BLE001
        iss.append(issue("error", f"Cannot be read as an image ({type(ex).__name__})."))
    out["info"].update(width=W, height=H)
    if W and H:
        out["n_tiles"] = (W // tile_px) * (H // tile_px)
        if min(W, H) < tile_px:
            iss.append(issue("error", f"Too small: {W} x {H} pixels (minimum {tile_px} x {tile_px})."))
    if out["gsd_m"]:
        ratio = out["gsd_m"] / C.UAV_GSD_M
        if ratio > 1.25 or ratio < 0.8:
            iss.append(issue("warning", f"Ground resolution {out['gsd_m'] * 100:.2f} cm/px differs from the {C.UAV_GSD_M * 100:.1f} cm/px the "
                                        "model was trained at; accuracy of the defect measurements is not guaranteed."))
    if sample_mean is not None and (sample_mean < 25 or sample_mean > 230):
        iss.append(issue("warning", f"The image is very {'dark' if sample_mean < 25 else 'bright'} (mean {sample_mean:.0f} of 255)."))
    if out["auto_dist_m"] is not None and out["auto_dist_m"] > specs.ASSIGN_MAX_DIST_M:
        iss.append(issue("warning", f"The image centre is {out['auto_dist_m']:.0f} m from the nearest segment (limit {specs.ASSIGN_MAX_DIST_M:.0f} m): "
                                    "check the location or choose the segment manually."))
    out["ok"] = not any(i["level"] == "error" for i in iss)
    return out


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", s).strip("-")[:40] or "img"


def prepare_tiles(items, ctx, out_dir, tile_px=None, batch=None):
    """items: [{path, segment: AUTO or segment_id, gsd_m: float or None}] -> (rows, summary).  Writes tiles to out_dir."""
    tile_px = tile_px or C.UAV_TILE_PX
    batch = batch or time.strftime("%y%m%d%H%M")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_ids = set(ctx.seg.segment_id)
    rows, n_empty, n_unassigned, n_bad = [], 0, 0, 0
    k_in_seg = {}
    for it in items:
        path = Path(it["path"])
        ext = path.suffix.lower()
        seg_choice = it.get("segment") or AUTO
        if seg_choice != AUTO and seg_choice not in valid_ids:
            raise ValueError(f"'{seg_choice}' is not a segment_id of this project")
        stem = _safe(path.stem)
        reader = ds = None
        try:
            if ext in specs.UAV_GEO_EXTS:
                ds = rasterio.open(path)
                georef = ds.crs is not None and not ds.transform.is_identity
                if georef:
                    reader, tr, W, H, _ = _effective(ds, ctx)
                    gsd = abs(tr.a)
                else:
                    reader, W, H, gsd = ds, ds.width, ds.height, it.get("gsd_m")
                get = lambda r0, c0: reader.read([1, 2, 3], window=Window(c0, r0, tile_px, tile_px))
            else:
                from PIL import Image
                with Image.open(path) as im:
                    arr = np.asarray(im.convert("RGB")).transpose(2, 0, 1)
                H, W = arr.shape[1:]
                georef, gsd = False, it.get("gsd_m")
                get = lambda r0, c0: arr[:, r0:r0 + tile_px, c0:c0 + tile_px]
            if not gsd or gsd <= 0:
                raise ValueError(f"{path.name}: ground resolution (GSD) is required")
            if not georef:                                  # synthesize a placement around the chosen segment (approximate)
                if seg_choice == AUTO:
                    raise ValueError(f"{path.name}: choose a segment for an image without georeferencing")
                mid = ctx.seg.set_index("segment_id").loc[seg_choice].geometry.interpolate(0.5, normalized=True)
                tr = Affine(gsd, 0, mid.x - W * gsd / 2, 0, -gsd, mid.y + H * gsd / 2)
            for r0 in range(0, H - tile_px + 1, tile_px):
                for c0 in range(0, W - tile_px + 1, tile_px):
                    a = get(r0, c0)
                    if (a == 0).all(0).mean() > 0.5:
                        n_empty += 1
                        continue
                    t_tile = tr * Affine.translation(c0, r0)
                    cx, cy = pixel_to_geo(t_tile, tile_px / 2, tile_px / 2)
                    if seg_choice == AUTO:
                        sid, dist = nearest_segment(ctx, cx, cy)
                        if dist > specs.ASSIGN_MAX_DIST_M:
                            n_unassigned += 1
                            continue
                    else:
                        sid = seg_choice
                    tid = f"UP{batch}_{stem}_r{r0 // tile_px}c{c0 // tile_px}"
                    write_geotiff(out_dir / f"{tid}_img.tif", a.astype("uint8"), t_tile, ctx.crs, nodata=None)
                    k = k_in_seg.get(sid, 0)
                    k_in_seg[sid] = k + 1
                    rows.append({"tile_id": tid, "segment_id": sid, "tile_k": k, "x_center": cx, "y_center": cy,
                                 "gsd_m": float(gsd), "tile_px": tile_px, "has_mask": False, "source": "upload",
                                 "original_file": path.name})
        except Exception:
            n_bad += 1
            raise
        finally:
            if reader is not None and reader is not ds and hasattr(reader, "close"):
                reader.close()
            if ds is not None:
                ds.close()
    summary = {"n_tiles": len(rows), "n_segments": len({r["segment_id"] for r in rows}), "skipped_empty": n_empty,
               "skipped_unassigned": n_unassigned, "batch": batch}
    return rows, summary
