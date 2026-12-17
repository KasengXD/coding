"""
OPTIONAL - build a small FAKE study area so you can test the whole pipeline in minutes, offline,
BEFORE downloading real satellite data. Nothing here is real data; never use it in the thesis.

    Linux/macOS:   export RO1_WORK_DIR=work_demo
    PowerShell:    $env:RO1_WORK_DIR="work_demo"
    python 00_make_synthetic_demo.py
    python 01_pipeline_and_row.py --input work_demo/vector/raw_pipeline.gpkg
    (skip 02: the demo already contains the rasters)
    python 03_make_tiles.py
    python 04_train_swin.py --init scratch-tiny --epochs 3
    python 05_infer_and_change.py
    python 06_gis_indicators.py
    python 07_summary_outputs.py

The fake landscape: 20 x 13 km at 10 m, an east-west pipeline, a river crossing it, built-up patches,
and between "T1" and "T2" some new clearings / new buildings - several of them close to the pipeline.
"""
import numpy as np
import geopandas as gpd
from affine import Affine
from scipy import ndimage
from shapely.geometry import LineString, box

import config as C
from utils import require_demo_folder, write_geotiff

W, H, RES = 2048, 1280, 10
X0, Y0, EPSG = 400000.0, 215000.0, 32648          # arbitrary UTM 48N location (fake)
rng = np.random.default_rng(1)

# class ids: 0 tree, 1 shrub_grass, 2 cropland, 3 built_up, 4 bare_cleared, 5 water
SPECTRA = np.array([[0.03, 0.05, 0.03, 0.30], [0.06, 0.09, 0.05, 0.28], [0.09, 0.12, 0.07, 0.32],
                    [0.20, 0.19, 0.18, 0.25], [0.22, 0.19, 0.15, 0.26], [0.03, 0.04, 0.05, 0.02]])
TO_WC = np.array([10, 30, 40, 50, 60, 80], dtype="uint8")


def smooth(sigma):
    f = ndimage.gaussian_filter(rng.standard_normal((H, W)), sigma)
    return f / f.std()


def to_image(cls):
    refl = SPECTRA[cls] + rng.normal(0, 0.012, (H, W, 4))
    img = np.clip(np.rint(refl * 10000), 1, 10000).astype("uint16")
    return np.moveaxis(img, 2, 0)                  # (4, H, W)


def patch(cls, x_m, y_m, w_px, h_px, value):
    c, r = int((x_m - X0) / RES), int((Y0 - y_m) / RES)
    cls[max(r, 0):r + h_px, max(c, 0):c + w_px] = value


def main():
    require_demo_folder("00_make_synthetic_demo.py")
    tr = Affine(RES, 0, X0, 0, -RES, Y0)
    z = smooth(60)
    cls = np.select([z < -0.4, z < 0.3, z < 1.2], [0, 1, 2], default=4).astype("uint8")   # default 4 = bare
    cls[smooth(25) > 2.0] = 3                                         # built-up patches

    # pipeline (west->east, gently sinuous) and a river crossing it
    xs = np.linspace(X0 + 2500, X0 + W * RES - 2500, 60)
    ys = Y0 - H * RES / 2 + 500 * np.sin((xs - X0) / 2500)
    pipe = LineString(zip(xs, ys))
    ry = np.linspace(Y0, Y0 - H * RES, 60)
    river = LineString(zip(X0 + 11000 + 900 * np.sin((Y0 - ry) / 1800), ry))
    rr = np.zeros((H, W), "uint8")
    from rasterio.features import rasterize
    rr = rasterize([(river.buffer(30), 1)], out_shape=(H, W), transform=tr, fill=0, dtype="uint8")
    cls[rr == 1] = 5

    cls1 = cls.copy()
    # ---- T2 changes: new clearings + new buildings, near and far from the pipeline ---------------
    cls2 = cls.copy()
    for k in range(10):
        f = rng.uniform(0.15, 0.85)
        x = float(pipe.interpolate(f, normalized=True).x) + rng.uniform(-60, 60)
        y = float(pipe.interpolate(f, normalized=True).y) + rng.uniform(-60, 60)
        patch(cls2, x, y, rng.integers(10, 25), rng.integers(8, 18), 4 if k % 3 else 3)
    for k in range(10):                                                # far from the pipeline
        patch(cls2, X0 + rng.uniform(500, W * RES - 500), Y0 - rng.uniform(500, H * RES - 500), 15, 12,
              4 if k % 2 else 3)
    cls2[rr == 1] = 5

    write_geotiff(C.P["s2_T1"], to_image(cls1), tr, f"EPSG:{EPSG}", nodata=0,
                  descriptions=["red", "green", "blue", "nir"])
    write_geotiff(C.P["s2_T2"], to_image(cls2), tr, f"EPSG:{EPSG}", nodata=0,
                  descriptions=["red", "green", "blue", "nir"])
    write_geotiff(C.P["wc_T1"], TO_WC[cls1], tr, f"EPSG:{EPSG}", nodata=0)

    # ---- DEM + water occurrence on a 30 m grid ----------------------------------------------------------
    hd, wd = H // 3, W // 3
    t30 = Affine(30, 0, X0, 0, -30, Y0)
    dem = 40 + 25 * ndimage.gaussian_filter(rng.standard_normal((hd, wd)), 18) * 8 + np.linspace(0, 30, wd)[None]
    write_geotiff(C.P["dem"], dem.astype("float32"), t30, f"EPSG:{EPSG}", nodata=-9999)
    dist = ndimage.distance_transform_edt(rasterize([(river, 1)], out_shape=(hd, wd), transform=t30,
                                                    fill=0, dtype="uint8") == 0) * 30
    write_geotiff(C.P["gsw"], np.clip(100 - dist / 4, 0, 100).astype("uint8"), t30, f"EPSG:{EPSG}", nodata=255)

    # ---- vectors ----------------------------------------------------------------------------------------
    gpd.GeoDataFrame(geometry=[pipe], crs=EPSG).to_file(C.P["raw_pipeline"], driver="GPKG")
    gpd.GeoDataFrame({"waterway": ["river"]}, geometry=[river], crs=EPSG).to_file(C.P["waterways"], driver="GPKG")
    px, py = pipe.interpolate(0.5, normalized=True).coords[0]
    gpd.GeoDataFrame({"site_id": ["DEMO_SITE_1"]}, geometry=[box(px - 80, py + 120, px + 80, py + 260)],
                     crs=EPSG).to_file(C.VECTOR / "facilities.gpkg", driver="GPKG")
    gpd.GeoDataFrame({"zone": ["flood"]}, geometry=[river.buffer(250)], crs=EPSG).to_file(
        C.VECTOR / "flood_zones.gpkg", driver="GPKG")
    print("Synthetic demo written to", C.WORK)


if __name__ == "__main__":
    main()
