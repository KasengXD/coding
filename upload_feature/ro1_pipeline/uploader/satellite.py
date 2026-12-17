"""
uploader/satellite.py - check an uploaded satellite GeoTIFF and convert it to what scripts 05/06 expect:

    4-band GeoTIFF  [Red, Green, Blue, NIR]  uint16 = reflectance x 10,000,  0 = no data,
    on the project's 10 m grid (same CRS as the segments, clipped to the pipeline corridor).

Both dates are put on the SAME grid, which script 05 requires for the change detection.
Nothing here touches the pipeline files; results go to a staging folder (see install.py).
"""
import io
import os
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from shapely.geometry import box

from uploader import specs
from utils import write_geotiff


def issue(level, text):
    return {"level": level, "text": text}


def _decimated(ds, max_px=800):
    f = max(1, int(max(ds.width, ds.height) / max_px))
    return ds.read(out_shape=(ds.count, max(1, ds.height // f), max(1, ds.width // f)))


def inspect_satellite(path, ctx):
    """Cheap checks on the raw file. -> dict(info=..., issues=[...], ok=bool)"""
    info, issues = {}, []
    try:
        ds = rasterio.open(path)
    except Exception as ex:                                                     # noqa: BLE001
        return {"info": {}, "issues": [issue("error", f"Cannot be read as a raster/GeoTIFF ({type(ex).__name__}). "
                                                      "Export the image as GeoTIFF.")], "ok": False}
    with ds:
        ext_ok = str(path).lower().endswith(specs.SAT_EXTS)
        if not ext_ok:
            issues.append(issue("warning", "The extension is not .tif/.tiff; it was still readable as a raster."))
        info.update(bands=ds.count, dtype=ds.dtypes[0], width=ds.width, height=ds.height, nodata=ds.nodata,
                    crs=str(ds.crs) if ds.crs else "none", size_mb=round(os.path.getsize(path) / 2**20, 1))
        if ds.count < 4:
            issues.append(issue("error", f"Only {ds.count} band(s). Four bands are required (Red, Green, Blue and NIR): "
                                         "the NIR band is needed for NDVI."))
        if ds.dtypes[0] == "uint8":
            issues.append(issue("error", "8-bit image: this looks like a visual (RGB) product, not reflectance. "
                                         "Use 16-bit reflectance (x10,000) or floating-point reflectance."))
        if ds.crs is None or ds.transform.is_identity:
            issues.append(issue("error", "No coordinate system (CRS)/georeferencing is stored in the file. Export a georeferenced GeoTIFF."))
            info["ok_geo"] = False
            return {"info": info, "issues": issues, "ok": False}
        t, w, h = calculate_default_transform(ds.crs, ctx.crs, ds.width, ds.height, *ds.bounds)
        info["native_res_m"] = round(abs(t.a), 2)
        if abs(t.a) > 1.5 * ctx.res:
            issues.append(issue("warning", f"Coarse pixels ({abs(t.a):.1f} m); they will be resampled to {ctx.res:.0f} m but cannot add detail."))
        elif abs(t.a) < 0.7 * ctx.res:
            issues.append(issue("warning", f"Finer than the design resolution ({abs(t.a):.1f} m): it will be averaged to {ctx.res:.0f} m. "
                                           "The Swin model was trained at 10 m."))
        b = transform_bounds(ds.crs, ctx.crs, *ds.bounds)
        inter = box(*b).intersection(ctx.corridor).area / ctx.corridor.area
        info["corridor_bbox_overlap"] = round(inter, 3)
        if inter <= 0:
            issues.append(issue("error", "The image does not overlap the pipeline corridor at all (check the CRS or the area)."))
        elif inter < specs.MIN_COVERAGE_WARN:
            issues.append(issue("warning", f"The image extent covers only {inter:.0%} of the corridor."))
    ok = not any(i["level"] == "error" for i in issues)
    return {"info": info, "issues": issues, "ok": ok}


def conform_satellite(path, ctx, perm, scale_kind, out_path):
    """Reproject/resample onto the project grid, reorder bands to R,G,B,NIR, convert to uint16 reflectance x 10,000.
    -> dict(stats..., issues=[...]).  Writes out_path."""
    g = ctx.grid
    H, W = g["height"], g["width"]
    issues = []
    with rasterio.open(path) as ds:
        floatsrc = np.issubdtype(np.dtype(ds.dtypes[0]), np.floating)
        sentinel = np.nan if floatsrc else (ds.nodata if ds.nodata is not None else 0)
        t, _, _ = calculate_default_transform(ds.crs, ctx.crs, ds.width, ds.height, *ds.bounds)
        method = Resampling.average if abs(t.a) < 0.7 * ctx.res else Resampling.bilinear
        dst = np.full((4, H, W), np.nan, dtype="float32")
        for k, src_band in enumerate(perm):
            if src_band >= ds.count:
                raise ValueError(f"band {src_band + 1} requested but the file has only {ds.count} bands")
            reproject(source=rasterio.band(ds, src_band + 1), destination=dst[k], src_transform=ds.transform,
                      src_crs=ds.crs, dst_transform=g["transform"], dst_crs=ctx.crs, resampling=method,
                      src_nodata=sentinel, dst_nodata=np.nan)
    if scale_kind == "s2_dn_offset1000":
        refl = (dst - 1000.0) / 10000.0
        valid = np.isfinite(dst).all(0) & (dst > 0).all(0)
    elif scale_kind == "float_reflectance":
        refl = dst
        valid = np.isfinite(dst).all(0) & (dst > 0).all(0)
    else:
        refl = dst / 10000.0
        valid = np.isfinite(dst).all(0) & (dst > 0).all(0)
    out = np.where(valid[None], np.clip(np.rint(refl * 10000.0), 1, 10000), 0).astype("uint16")
    write_geotiff(out_path, out, g["transform"], ctx.crs, nodata=0, descriptions=["red", "green", "blue", "nir"])

    cmask = rasterize([(ctx.corridor, 1)], out_shape=(H, W), transform=g["transform"], fill=0, dtype="uint8").astype(bool)
    cov = float((valid & cmask).sum() / max(cmask.sum(), 1))
    r = refl[:, valid & cmask] if (valid & cmask).any() else refl[:, :0]
    stats = {"valid_frac_corridor": round(cov, 3), "valid_frac_grid": round(float(valid.mean()), 3)}
    if r.shape[1]:
        red, green, blue, nir = r
        stats.update(red_median=round(float(np.median(red)), 3), nir_median=round(float(np.median(nir)), 3),
                     ndvi_median=round(float(np.median((nir - red) / np.maximum(nir + red, 1e-6))), 3),
                     bright_frac=round(float(((red > 0.25) & (green > 0.25) & (blue > 0.25)).mean()), 3),
                     saturated_frac=round(float((r >= 1.0).mean()), 4))
        if stats["red_median"] > 0.5 or stats["red_median"] < 0.003:
            issues.append(issue("warning", f"Median red reflectance is {stats['red_median']:.3f}, which is implausible for land. "
                                           "Check the 'pixel values' option (scale / +1000 offset)."))
        if stats["bright_frac"] > specs.BRIGHT_WARN_FRAC:
            issues.append(issue("warning", f"{stats['bright_frac']:.0%} of the corridor pixels are very bright and white: possible "
                                           "clouds (a heuristic). Clouds would be read as land change."))
        if stats["saturated_frac"] > 0.02:
            issues.append(issue("warning", f"{stats['saturated_frac']:.1%} of the values reach or exceed reflectance 1.0 (clipped): "
                                           "the value scale may be wrong."))
    if cov < specs.MIN_COVERAGE_ERROR:
        issues.append(issue("error", f"Only {cov:.0%} of the corridor has valid pixels after conversion: wrong area, wrong CRS, or mostly no-data."))
    elif cov < specs.MIN_COVERAGE_WARN:
        issues.append(issue("warning", f"Only {cov:.0%} of the corridor has valid pixels; the rest will be flagged 'low coverage' (unknown, not safe)."))
    stats["issues"] = issues
    stats["valid_mask_corridor"] = (valid & cmask)
    return stats


def check_pair(valid1, valid2):
    """Both dates must overlap on the corridor, otherwise no change can be measured."""
    both = float((valid1 & valid2).sum() / max(valid1.sum(), 1))
    iss = []
    if (valid1 & valid2).sum() / max((valid1 | valid2).sum(), 1) < 0.5:
        iss.append(issue("error", "The two dates share less than half of their valid corridor pixels: change detection would be unreliable."))
    return {"both_valid_share": round(both, 3), "issues": iss}


def thumbnail_png(path, max_px=520):
    """RGB preview (2-98 % stretch) of a conformed uint16 file, as PNG bytes."""
    from PIL import Image
    with rasterio.open(path) as ds:
        f = max(1, int(max(ds.width, ds.height) / max_px))
        a = ds.read([1, 2, 3], out_shape=(3, max(1, ds.height // f), max(1, ds.width // f))).astype("float32")
    valid = (a > 0).all(0)
    img = np.zeros(a.shape[1:] + (3,), dtype="uint8")
    if valid.any():
        for k in range(3):
            lo, hi = np.percentile(a[k][valid], (2, 98))
            img[..., k] = np.where(valid, np.clip((a[k] - lo) / max(hi - lo, 1e-6), 0, 1) * 255, 0).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()
