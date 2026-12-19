"""
00 - Revised SYNTHETIC study area for RO1 (60 satellite tiles, 31 pipeline segments).

ALL DATA ARE SYNTHETIC (SIMULATED). Nothing here is real; never report these as real-world results.

Revisions vs baseline (logged for reproducibility):
  * Grid expanded from 2048x1280 (12 tiles) to 5120x3072 at 10 m (exact 10x6 = 60 tiles of 512x512).
  * Pipeline length kept at ~15.6 km centered in the raster -> preserves 31 segments at 500 m.
  * Realistic water network (main river, 3 tributaries, 30 ponds/reservoirs) and urban/peri-urban
    settlements distributed across all spatial blocks so water and built-up appear in train/val/test.
  * T1->T2 change polygons generated strictly from vegetated T1 pixels (tree_cover / shrub_grass)
    transitioning to built_up or bare_cleared, aligning land-cover transitions with NDVI loss.
"""
import argparse
import json
import sys

import geopandas as gpd
import numpy as np
from affine import Affine
from rasterio.features import rasterize
from scipy import ndimage
from shapely.geometry import LineString, Point, box

import config as C
from utils import require_demo_folder, write_geotiff

W, H, RES = 5120, 3072, 10                       # 51.2 km x 30.72 km -> exact 10x6 = 60 tiles (512x512)
X0, Y0, EPSG = 400000.0, 215000.0, 32648         # arbitrary UTM 48N location (synthetic)

# class ids: 0 tree, 1 shrub_grass, 2 cropland, 3 built_up, 4 bare_cleared, 5 water
# Realistic Sentinel-2 reflectance (R, G, B, NIR):
#   tree NDVI~0.84, shrub NDVI~0.64, crop NDVI~0.56, built NDVI~0.08, bare NDVI~0.06, water NDVI~-0.12
SPECTRA = np.array([
    [0.030, 0.052, 0.028, 0.340],   # 0 tree_cover
    [0.065, 0.095, 0.048, 0.295],   # 1 shrub_grass
    [0.095, 0.130, 0.068, 0.335],   # 2 cropland
    [0.185, 0.185, 0.195, 0.215],   # 3 built_up (neutral concrete/roofs)
    [0.245, 0.175, 0.120, 0.275],   # 4 bare_cleared (warm tropical soil)
    [0.028, 0.045, 0.055, 0.022],   # 5 water
], dtype="float32")
TO_WC = np.array([10, 30, 40, 50, 60, 80], dtype="uint8")


def smooth(rng, sigma):
    f = ndimage.gaussian_filter(rng.standard_normal((H, W)).astype("float32"), sigma)
    s = float(f.std())
    return f / (s if s > 0 else 1.0)


def make_image(rng, cls, base_tex, urban_tex):
    refl = SPECTRA[cls].astype("float32") + base_tex
    # subtle urban roof/road texture on built-up pixels
    built = cls == 3
    if built.any():
        refl[built] += urban_tex[built]
    # realistic per-date sensor/atmospheric noise
    refl += rng.normal(0.0, 0.010, (H, W, 4)).astype("float32")
    img = np.clip(np.rint(refl * 10000.0), 1, 10000).astype("uint16")
    return np.moveaxis(img, 2, 0)                # (4, H, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()
    cmd = " ".join(sys.argv)
    print(f"[SIMULATED - synthetic data] CMD: python {cmd} | seed={args.seed}")
    require_demo_folder("00_make_synthetic_demo.py")
    rng = np.random.default_rng(args.seed)

    tr = Affine(RES, 0, X0, 0, -RES, Y0)

    # ---- 1. Natural land-cover backdrop (tree, shrub_grass, cropland, bare_cleared) ----
    z = 0.75 * smooth(rng, 85) + 0.25 * smooth(rng, 24)
    cls = np.select([z < -0.25, z < 0.45, z < 1.15], [0, 1, 2], default=4).astype("uint8")

    # ---- 2. Built-up cores, edges, and mixed peri-urban land across all 6x10 tile zones ----
    urban_field = 0.7 * smooth(rng, 32) + 0.3 * smooth(rng, 10)
    cls[urban_field > 1.30] = 3
    # Add rectilinear settlements, road-side strips, and peri-urban edges in every 512x512 cell
    for tr_i in range(H // 512):
        for tc_i in range(W // 512):
            r0, c0 = tr_i * 512, tc_i * 512
            # 2-4 built-up / peri-urban patches per tile cell
            for _ in range(int(rng.integers(2, 5))):
                ph = int(rng.integers(28, 95))
                pw = int(rng.integers(28, 95))
                rr = int(rng.integers(r0 + 16, r0 + 512 - ph - 16))
                cc = int(rng.integers(c0 + 16, c0 + 512 - pw - 16))
                # peri-urban mix: outer ring shrub/bare, inner fragmented blocks built-up
                ring_r0, ring_c0 = max(r0, rr - 14), max(c0, cc - 14)
                ring_r1, ring_c1 = min(r0 + 512, rr + ph + 14), min(c0 + 512, cc + pw + 14)
                sub_p = cls[ring_r0:ring_r1, ring_c0:ring_c1]
                peri_mask = rng.random(sub_p.shape) < 0.35
                sub_p[peri_mask] = rng.choice([1, 2, 4], size=int(peri_mask.sum()))
                cls[rr:rr + ph, cc:cc + pw] = 3
                # realistic internal courtyard/green gaps inside peri-urban blocks
                if rng.random() < 0.65:
                    gh, gw = max(6, ph // 3), max(6, pw // 3)
                    gr = rr + int(rng.integers(0, max(1, ph - gh)))
                    gc = cc + int(rng.integers(0, max(1, pw - gw)))
                    cls[gr:gr + gh, gc:gc + gw] = int(rng.choice([1, 4]))

    # ---- 3. Pipeline (~15.6 km centered -> exact 31 segments at 500 m) ----
    cx0 = X0 + (W * RES - 15480.0) / 2.0         # centered horizontally
    xs = np.linspace(cx0, cx0 + 15480.0, 60)
    ys = Y0 - H * RES / 2.0 + 500.0 * np.sin((xs - (cx0 - 2500.0)) / 2500.0)
    pipe = LineString(zip(xs, ys))

    # ---- 4. Water network: main river + tributaries + ponds across all blocks ----
    ry = np.linspace(Y0, Y0 - H * RES, 120)
    rivers = []
    # Main river crossing the pipeline
    main_x = X0 + W * RES * 0.52 + 1200.0 * np.sin((Y0 - ry) / 2800.0)
    rivers.append(LineString(zip(main_x, ry)))
    # 3 additional north-south / meandering rivers across west, mid-west, and east columns
    for frac, amp, phase in ((0.14, 1400.0, 0.5), (0.33, 1100.0, 1.7), (0.76, 1500.0, 2.4), (0.91, 900.0, 0.9)):
        rx = X0 + W * RES * frac + amp * np.sin((Y0 - ry) / 2600.0 + phase)
        rivers.append(LineString(zip(rx, ry)))

    water_geoms = [r.buffer(float(rng.uniform(45, 70))) for r in rivers]
    # Add ponds / reservoirs across every 2x1 spatial block so water is present in every split
    for br in range(H // 1024):
        for bc in range(W // 512):
            for _ in range(2):
                px_m = X0 + (bc * 512 + float(rng.uniform(60, 452))) * RES
                py_m = Y0 - (br * 1024 + float(rng.uniform(80, 944))) * RES
                rad = float(rng.uniform(110, 260))
                water_geoms.append(Point(px_m, py_m).buffer(rad))

    water_mask = rasterize([(g, 1) for g in water_geoms], out_shape=(H, W),
                           transform=tr, fill=0, dtype="uint8")
    cls[water_mask == 1] = 5

    cls1 = cls.copy()
    cls2 = cls.copy()

    # ---- 5. Consistent T1->T2 change polygons (strictly vegetated -> built_up / bare_cleared) ----
    # Guarantees that every label transition is also an NDVI vegetation-loss event.
    change_records = []
    veg_t1 = np.isin(cls1, [0, 1])               # tree_cover or shrub_grass (NDVI ~ 0.64-0.84)

    def apply_change_poly(cx_m, cy_m, w_m, h_m, target_cls, loc_tag):
        poly = box(cx_m - w_m / 2, cy_m - h_m / 2, cx_m + w_m / 2, cy_m + h_m / 2)
        pmask = rasterize([(poly, 1)], out_shape=(H, W), transform=tr, fill=0, dtype="uint8").astype(bool)
        eff = pmask & veg_t1 & (water_mask == 0)
        n_px = int(eff.sum())
        if n_px >= 25:
            cls2[eff] = target_cls
            change_records.append({
                "change_type": "built_new" if target_cls == 3 else "clearing",
                "location": loc_tag,
                "changed_px": n_px,
                "geometry": poly,
            })

    # 36 change polygons along and near the pipeline corridor (inside CORRIDOR_HALF_WIDTH_M)
    for k in range(36):
        f = float(rng.uniform(0.03, 0.97))
        pt = pipe.interpolate(f, normalized=True)
        dx = float(rng.uniform(-220, 220))
        dy = float(rng.uniform(-220, 220))
        w_m = float(rng.uniform(140, 320))
        h_m = float(rng.uniform(120, 280))
        target = 3 if (k % 2 == 0) else 4
        apply_change_poly(pt.x + dx, pt.y + dy, w_m, h_m, target, "corridor")

    # 30 additional background change polygons across the wider study area
    for k in range(30):
        cx_m = X0 + float(rng.uniform(1000, W * RES - 1000))
        cy_m = Y0 - float(rng.uniform(1000, H * RES - 1000))
        w_m = float(rng.uniform(160, 360))
        h_m = float(rng.uniform(140, 320))
        target = 3 if (k % 2 == 0) else 4
        apply_change_poly(cx_m, cy_m, w_m, h_m, target, "off_corridor")

    cls2[water_mask == 1] = 5

    # ---- 6. Shared surface texture + per-date noise -> Sentinel-2 T1 & T2 composites ----
    base_tex = np.stack([0.007 * smooth(rng, 20) + 0.005 * smooth(rng, 3) for _ in range(4)], axis=-1)
    urban_tex = rng.normal(0.0, 0.014, (H, W, 4)).astype("float32")

    write_geotiff(C.P["s2_T1"], make_image(rng, cls1, base_tex, urban_tex), tr, f"EPSG:{EPSG}",
                  nodata=0, descriptions=["red", "green", "blue", "nir"])
    write_geotiff(C.P["s2_T2"], make_image(rng, cls2, base_tex, urban_tex), tr, f"EPSG:{EPSG}",
                  nodata=0, descriptions=["red", "green", "blue", "nir"])
    write_geotiff(C.P["wc_T1"], TO_WC[cls1], tr, f"EPSG:{EPSG}", nodata=0)

    # ---- 7. DEM + JRC-GSW water occurrence on a 30 m grid ----
    hd, wd = H // 3, W // 3
    t30 = Affine(30, 0, X0, 0, -30, Y0)
    dem = (40.0 + 25.0 * ndimage.gaussian_filter(rng.standard_normal((hd, wd)), 22) * 8.0
           + np.linspace(0, 35, wd)[None])
    write_geotiff(C.P["dem"], dem.astype("float32"), t30, f"EPSG:{EPSG}", nodata=-9999)
    riv_r = rasterize([(r, 1) for r in rivers], out_shape=(hd, wd), transform=t30, fill=0, dtype="uint8")
    dist = ndimage.distance_transform_edt(riv_r == 0) * 30.0
    write_geotiff(C.P["gsw"], np.clip(100.0 - dist / 4.0, 0, 100).astype("uint8"),
                  t30, f"EPSG:{EPSG}", nodata=255)

    # ---- 8. Vectors ----
    gpd.GeoDataFrame(geometry=[pipe], crs=EPSG).to_file(C.P["raw_pipeline"], driver="GPKG")
    gpd.GeoDataFrame({"waterway": ["river"] * len(rivers)}, geometry=rivers, crs=EPSG).to_file(
        C.P["waterways"], driver="GPKG")
    fac_geoms, fac_ids = [], []
    for k, f in enumerate((0.25, 0.50, 0.75), 1):
        px, py = pipe.interpolate(f, normalized=True).coords[0]
        fac_geoms.append(box(px - 80, py + 120, px + 80, py + 260))
        fac_ids.append(f"DEMO_SITE_{k}")
    gpd.GeoDataFrame({"site_id": fac_ids}, geometry=fac_geoms, crs=EPSG).to_file(
        C.VECTOR / "facilities.gpkg", driver="GPKG")
    gpd.GeoDataFrame({"zone": ["flood"] * len(rivers)}, geometry=[r.buffer(250) for r in rivers],
                     crs=EPSG).to_file(C.VECTOR / "flood_zones.gpkg", driver="GPKG")
    if change_records:
        gpd.GeoDataFrame(change_records, crs=EPSG).to_file(
            C.VECTOR / "synthetic_true_changes.gpkg", driver="GPKG")

    # ---- Log summary ----
    counts = np.bincount(cls1.ravel(), minlength=len(C.CLASS_NAMES))
    fracs = {name: round(float(c / counts.sum()), 4) for name, c in zip(C.CLASS_NAMES, counts)}
    meta = {"simulated": True, "command": f"python {cmd}", "seed": args.seed,
            "raster_shape": [H, W], "n_tiles_expected": (H // 512) * (W // 512),
            "pipeline_length_m": round(float(pipe.length), 1),
            "t1_class_fractions": fracs, "n_true_change_polygons": len(change_records)}
    (C.WORK / "ro1_synthetic_log.json").write_text(json.dumps(meta, indent=2))
    print("T1 class fractions:", fracs)
    print(f"Pipeline length: {pipe.length:.1f} m | True change polygons applied: {len(change_records)}")
    print("Synthetic demo written to", C.WORK)


if __name__ == "__main__":
    main()
