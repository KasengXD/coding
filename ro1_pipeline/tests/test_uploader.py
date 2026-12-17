"""
Unit tests for the imagery upload feature (offline, tiny synthetic rasters):
    python -m pytest tests/test_uploader.py -q
Covers: instruction text, satellite checks + conversion (band order, value scales, CRS, resolution, bad files),
UAV checks + tiling + segment assignment, staging/install with backup and guards, and script 09's image-only path.
"""
import importlib
import shutil
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import LineString, box

import config as C
from uploader import install as I
from uploader import satellite as S
from uploader import specs
from uploader import uav as V

EPSG, X0, Y0 = 32648, 400000.0, 210000.0


@pytest.fixture
def ctx():
    line = LineString([(X0 + 200, Y0 - 300), (X0 + 1200, Y0 - 300)])
    seg = gpd.GeoDataFrame({"segment_id": ["SEG0001", "SEG0002"], "length_m": [500.0, 500.0]},
                           geometry=[LineString([(X0 + 200, Y0 - 300), (X0 + 700, Y0 - 300)]),
                                     LineString([(X0 + 700, Y0 - 300), (X0 + 1200, Y0 - 300)])], crs=EPSG)
    corridor = line.buffer(300)
    minx, miny, maxx, maxy = corridor.bounds
    left, top = np.floor(minx / 10) * 10, np.ceil(maxy / 10) * 10
    W, H = int((np.ceil(maxx / 10) * 10 - left) / 10), int((top - np.floor(miny / 10) * 10) / 10)
    return SimpleNamespace(seg=seg, corridor=corridor, crs=CRS.from_epsg(EPSG), epsg=EPSG, res=10.0,
                           grid=dict(transform=from_origin(left, top, 10, 10), width=W, height=H))


def write_sat(path, arr, ctx, crs=None, transform=None, nodata=0, dtype=None):
    g = ctx.grid
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype=dtype or arr.dtype, crs=crs or ctx.crs, transform=transform or g["transform"], nodata=nodata) as d:
        d.write(arr.astype(dtype or arr.dtype))


@pytest.fixture
def rgbn(ctx):
    """Reflectance x10000 RGBN covering the corridor grid exactly (distinct value per band)."""
    H, W = ctx.grid["height"], ctx.grid["width"]
    rng = np.random.default_rng(0)
    base = np.array([500, 800, 400, 3000], "float64")[:, None, None]
    return np.clip(base + rng.normal(0, 40, (4, H, W)), 50, 9000).astype("uint16")


# ============================================================================= instructions
def test_instructions_list_the_required_file_types():
    md = specs.instructions_markdown(256, 0.5, 32648, (0, 0, 1, 1))
    for must in ("GeoTIFF", ".tif", "At least 4 bands", "Near-infrared", "Cloud-free", "JPEG/PNG", "8-bit", "256 x 256", "EPSG:32648",
                 "Not accepted", "segment_id"):
        assert must in md, must


# ============================================================================= satellite
def test_conform_identity_and_band_orders_and_scales(ctx, rgbn, tmp_path):
    p = tmp_path / "a.tif"; write_sat(p, rgbn, ctx)
    out = tmp_path / "o.tif"
    st = S.conform_satellite(p, ctx, (0, 1, 2, 3), "reflectance_x10000", out)
    with rasterio.open(out) as d:
        assert d.count == 4 and d.dtypes[0] == "uint16" and d.crs == ctx.crs and d.transform == ctx.grid["transform"]
        assert np.array_equal(d.read(), rgbn)                                   # same grid: values untouched
    assert st["valid_frac_corridor"] == 1.0 and not [i for i in st["issues"] if i["level"] == "error"]
    # blue-green-red-nir order
    write_sat(p, rgbn[[2, 1, 0, 3]], ctx)
    S.conform_satellite(p, ctx, (2, 1, 0, 3), "reflectance_x10000", out)
    assert np.array_equal(rasterio.open(out).read(), rgbn)
    # Sentinel-2 DN with +1000 offset
    write_sat(p, rgbn + 1000, ctx)
    S.conform_satellite(p, ctx, (0, 1, 2, 3), "s2_dn_offset1000", out)
    assert np.array_equal(rasterio.open(out).read(), rgbn)
    # float reflectance
    write_sat(p, (rgbn / 10000.0).astype("float32"), ctx, dtype="float32", nodata=None)
    S.conform_satellite(p, ctx, (0, 1, 2, 3), "float_reflectance", out)
    assert np.abs(rasterio.open(out).read().astype(int) - rgbn.astype(int)).max() <= 1


def test_conform_reprojects_from_another_crs(ctx, rgbn, tmp_path):
    src_t = ctx.grid["transform"]
    H, W = rgbn.shape[1:]
    bounds = rasterio.transform.array_bounds(H, W, src_t)
    dt, dw, dh = calculate_default_transform(ctx.crs, "EPSG:4326", W, H, *bounds)
    G = np.zeros((4, dh, dw), "uint16")
    for k in range(4):
        reproject(rgbn[k], G[k], src_transform=src_t, src_crs=ctx.crs, dst_transform=dt, dst_crs="EPSG:4326",
                  resampling=Resampling.bilinear, src_nodata=0, dst_nodata=0)
    p, out = tmp_path / "w.tif", tmp_path / "o.tif"
    write_sat(p, G, ctx, crs=CRS.from_epsg(4326), transform=dt)
    ins = S.inspect_satellite(p, ctx)
    assert ins["ok"] and ins["info"]["crs"] == "EPSG:4326"
    st = S.conform_satellite(p, ctx, (0, 1, 2, 3), "reflectance_x10000", out)
    O = rasterio.open(out).read().astype(float)
    v = (O > 0).all(0)
    assert st["valid_frac_corridor"] > 0.95 and np.abs(O[:, v] - rgbn[:, v]).mean() < 120      # double resampling: close, not exact


@pytest.mark.parametrize("make,expect", [
    ("three_band", "Four bands are required"), ("uint8", "8-bit"), ("no_crs", "No coordinate system"), ("far", "does not overlap"),
])
def test_satellite_rejections(ctx, rgbn, tmp_path, make, expect):
    p = tmp_path / "bad.tif"
    if make == "three_band":
        write_sat(p, rgbn[:3], ctx)
    elif make == "uint8":
        write_sat(p, (rgbn / 40).astype("uint8"), ctx)
    elif make == "no_crs":
        with rasterio.open(p, "w", driver="GTiff", height=rgbn.shape[1], width=rgbn.shape[2], count=4, dtype="uint16") as d:
            d.write(rgbn)
    else:
        write_sat(p, rgbn, ctx, transform=from_origin(900000, Y0, 10, 10))
    r = S.inspect_satellite(p, ctx)
    assert not r["ok"] and any(expect in i["text"] for i in r["issues"] if i["level"] == "error")


def test_unreadable_file_is_reported_not_raised(ctx, tmp_path):
    p = tmp_path / "x.tif"; p.write_text("not a tiff")
    r = S.inspect_satellite(p, ctx)
    assert not r["ok"] and "Cannot be read" in r["issues"][0]["text"]


def test_cloud_and_scale_warnings(ctx, rgbn, tmp_path):
    cloudy = rgbn.copy(); cloudy[:3, :, :cloudy.shape[2] // 3] = 9000
    p, out = tmp_path / "c.tif", tmp_path / "o.tif"; write_sat(p, cloudy, ctx)
    st = S.conform_satellite(p, ctx, (0, 1, 2, 3), "reflectance_x10000", out)
    assert any("clouds" in i["text"] for i in st["issues"])
    write_sat(p, (rgbn.astype("uint32") * 7).clip(0, 65000).astype("uint16"), ctx)          # wrong scale
    st = S.conform_satellite(p, ctx, (0, 1, 2, 3), "reflectance_x10000", out)
    assert any("implausible" in i["text"] or "clipped" in i["text"] for i in st["issues"])


def test_partial_coverage_is_flagged(ctx, rgbn, tmp_path):
    half = rgbn.copy(); half[:, :, half.shape[2] // 2:] = 0
    p, out = tmp_path / "h.tif", tmp_path / "o.tif"; write_sat(p, half, ctx)
    st = S.conform_satellite(p, ctx, (0, 1, 2, 3), "reflectance_x10000", out)
    assert 0.3 < st["valid_frac_corridor"] < 0.7 and any("valid pixels" in i["text"] for i in st["issues"])


# ============================================================================= UAV
def make_rgb(h=256, w=256, seed=1):
    return np.random.default_rng(seed).integers(40, 200, (3, h, w), dtype="uint8")


def write_uav(path, arr, transform, crs=EPSG, dtype="uint8"):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0], dtype=dtype,
                       crs=CRS.from_epsg(crs) if crs else None, transform=transform) as d:
        d.write(arr.astype(dtype))


def test_uav_geotiff_is_assigned_to_the_right_segment(ctx, tmp_path):
    t = from_origin(X0 + 900 - 0.64, Y0 - 300 + 0.64, 0.005, 0.005)        # centred on SEG0002, 0.5 cm/px
    p = tmp_path / "a.tif"; write_uav(p, make_rgb(), t)
    r = V.inspect_uav(p, ctx)
    assert r["ok"] and r["georef"] and r["auto_segment"] == "SEG0002" and abs(r["gsd_m"] - 0.005) < 1e-9 and r["n_tiles"] == 1
    rows, sm = V.prepare_tiles([{"path": p, "segment": V.AUTO}], ctx, tmp_path / "out", batch="B1")
    assert sm["n_tiles"] == 1 and rows[0]["segment_id"] == "SEG0002" and rows[0]["has_mask"] is False and rows[0]["source"] == "upload"
    with rasterio.open(tmp_path / "out" / f"{rows[0]['tile_id']}_img.tif") as d:
        assert (d.count, d.dtypes[0], d.width, d.height) == (3, "uint8", 256, 256) and d.crs == ctx.crs and d.transform == t


def test_large_image_is_cut_into_tiles_and_remainder_dropped(ctx, tmp_path):
    t = from_origin(X0 + 200, Y0 - 300 + 1, 0.005, 0.005)
    p = tmp_path / "big.tif"; write_uav(p, make_rgb(600, 530), t)           # 2 x 2 full tiles of 256, remainder dropped
    assert V.inspect_uav(p, ctx)["n_tiles"] == 4
    rows, sm = V.prepare_tiles([{"path": p, "segment": V.AUTO}], ctx, tmp_path / "o", batch="B2")
    assert sm["n_tiles"] == 4 and {r["tile_id"][-4:] for r in rows} == {"r0c0", "r0c1", "r1c0", "r1c1"}


def test_uav_far_from_pipeline_is_skipped_and_warned(ctx, tmp_path):
    t = from_origin(X0 + 900, Y0 - 300 + 400, 0.005, 0.005)                   # ~400 m north of the pipeline
    p = tmp_path / "far.tif"; write_uav(p, make_rgb(), t)
    assert any("from the nearest segment" in i["text"] for i in V.inspect_uav(p, ctx)["issues"])
    rows, sm = V.prepare_tiles([{"path": p, "segment": V.AUTO}], ctx, tmp_path / "o", batch="B3")
    assert sm["n_tiles"] == 0 and sm["skipped_unassigned"] == 1
    rows, sm = V.prepare_tiles([{"path": p, "segment": "SEG0001"}], ctx, tmp_path / "o", batch="B4")   # manual choice wins
    assert sm["n_tiles"] == 1 and rows[0]["segment_id"] == "SEG0001"


def test_plain_image_needs_segment_and_gsd(ctx, tmp_path):
    p = tmp_path / "p.jpg"; Image.fromarray(make_rgb().transpose(1, 2, 0)).save(p)
    r = V.inspect_uav(p, ctx)
    assert r["ok"] and not r["georef"] and r["gsd_m"] is None and r["n_tiles"] == 1
    for item, msg in [({"path": p, "segment": V.AUTO, "gsd_m": 0.005}, "choose a segment"), ({"path": p, "segment": "SEG0001", "gsd_m": None}, "ground resolution"),
                      ({"path": p, "segment": "SEG9999", "gsd_m": 0.005}, "not a segment_id")]:
        with pytest.raises(ValueError, match=msg):
            V.prepare_tiles([item], ctx, tmp_path / "o", batch="B5")
    rows, sm = V.prepare_tiles([{"path": p, "segment": "SEG0001", "gsd_m": 0.005}], ctx, tmp_path / "o", batch="B6")
    assert sm["n_tiles"] == 1 and rows[0]["segment_id"] == "SEG0001"


@pytest.mark.parametrize("kind,expect", [("u16", "8-bit RGB is required"), ("two_band", "RGB (3 channels)"), ("tiny", "Too small"), ("txt", "not supported")])
def test_uav_rejections(ctx, tmp_path, kind, expect):
    t = from_origin(X0 + 900, Y0 - 300, 0.005, 0.005)
    p = tmp_path / ("f.txt" if kind == "txt" else "f.tif")
    if kind == "u16":
        write_uav(p, make_rgb().astype("uint16") * 200, t, dtype="uint16")
    elif kind == "two_band":
        write_uav(p, make_rgb()[:2], t)
    elif kind == "tiny":
        write_uav(p, make_rgb(100, 100), t)
    else:
        p.write_text("x")
    r = V.inspect_uav(p, ctx)
    assert not r["ok"] and any(expect in i["text"] for i in r["issues"] if i["level"] == "error")


def test_uav_gsd_far_from_training_value_is_warned(ctx, tmp_path):
    p = tmp_path / "g.tif"; write_uav(p, make_rgb(), from_origin(X0 + 900, Y0 - 300, 0.02, 0.02))      # 2 cm/px
    assert any("differs from the" in i["text"] for i in V.inspect_uav(p, ctx)["issues"])


# ============================================================================= staging / install
@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Redirect every path the installer touches into tmp_path, and declare the folder a real (non-demo) one."""
    up = tmp_path / "uploads"
    monkeypatch.setattr(I, "UPLOADS", up); monkeypatch.setattr(I, "STAGE_SAT", up / "staging" / "satellite")
    monkeypatch.setattr(I, "STAGE_UAV", up / "staging" / "uav"); monkeypatch.setattr(I, "RAW", up / "raw")
    ras, uavd = tmp_path / "raster", tmp_path / "uav"; ras.mkdir(); (uavd / "tiles").mkdir(parents=True)
    paths = dict(C.P); paths.update({"s2_T1": ras / "s2_T1.tif", "s2_T2": ras / "s2_T2.tif", "uav_index": uavd / "uav_tile_index.csv"})
    monkeypatch.setattr(C, "P", paths); monkeypatch.setattr(C, "UAV_TILES", uavd / "tiles")
    monkeypatch.setattr(I.U, "is_simulated", lambda: False)
    return tmp_path


def test_satellite_stage_and_install_with_backup(ctx, rgbn, sandbox):
    a, b = sandbox / "a.tif", sandbox / "b.tif"; write_sat(a, rgbn, ctx); write_sat(b, rgbn[:, ::-1].copy(), ctx)
    old = np.full((4, 20, 20), 7, "uint16")
    for k in ("s2_T1", "s2_T2"):
        write_sat(C.P[k], old, ctx, transform=from_origin(X0, Y0, 10, 10))
    rep = I.stage_satellite(ctx, a, b, (0, 1, 2, 3), "reflectance_x10000")
    assert rep["ok"] and I.staged_satellite_ok()
    d = I.install_satellite()
    assert set(d["backed_up"]) == {"s2_T1.tif", "s2_T2.tif"}
    assert np.array_equal(rasterio.open(d["backup_dir"] + "/s2_T1.tif").read(), old)             # backup = the previous file
    assert np.array_equal(rasterio.open(C.P["s2_T1"]).read(), rgbn)                              # pipeline file = upload
    assert len(I.install_history()) == 1


def test_satellite_install_refuses_invalid_or_missing_staging(ctx, rgbn, sandbox):
    with pytest.raises(I.InstallBlocked):
        I.install_satellite()
    bad = sandbox / "bad.tif"; write_sat(bad, rgbn[:3], ctx)
    ok = sandbox / "ok.tif"; write_sat(ok, rgbn, ctx)
    rep = I.stage_satellite(ctx, bad, ok, (0, 1, 2, 3), "reflectance_x10000")
    assert not rep["ok"] and not I.staged_satellite_ok()
    with pytest.raises(I.InstallBlocked):
        I.install_satellite()
    assert not C.P["s2_T1"].exists()                                                               # nothing was installed


def test_demo_folder_blocks_install_unless_overridden(ctx, rgbn, sandbox, monkeypatch):
    a = sandbox / "a.tif"; write_sat(a, rgbn, ctx)
    I.stage_satellite(ctx, a, a, (0, 1, 2, 3), "reflectance_x10000")
    monkeypatch.setattr(I.U, "is_simulated", lambda: True)
    with pytest.raises(I.InstallBlocked, match="DEMO"):
        I.install_satellite()
    assert not C.P["s2_T1"].exists()
    assert I.install_satellite(allow_demo=True)["installed"] == ["s2_T1.tif", "s2_T2.tif"]


def test_uav_install_appends_index_and_keeps_old_rows(ctx, sandbox):
    old = pd.DataFrame({"tile_id": ["SEG0001_t0"], "segment_id": ["SEG0001"], "tile_k": [0], "x_center": [1.0], "y_center": [1.0],
                        "gsd_m": [0.005], "tile_px": [256]})
    old.to_csv(C.P["uav_index"], index=False)
    (C.UAV_TILES / "SEG0001_t0_mask.tif").write_bytes(b"x")                                         # an old tile that HAS a mask
    p = sandbox / "a.tif"; write_uav(p, make_rgb(), from_origin(X0 + 900 - 0.64, Y0 - 300 + 0.64, 0.005, 0.005))
    I.stage_uav(ctx, [{"path": p, "segment": V.AUTO}], batch="Z1")
    d = I.install_uav()
    idx = pd.read_csv(C.P["uav_index"])
    assert len(idx) == 2 and list(idx.has_mask) == [True, False] and list(idx.source) == ["generated", "upload"]
    assert (C.UAV_TILES / f"{idx.tile_id.iloc[1]}_img.tif").exists() and d["backed_up"] == ["uav_tile_index.csv"]
    with pytest.raises(I.InstallBlocked, match="already exist"):                                    # same tile ids again
        I.install_uav()


def test_uav_install_without_staging_is_blocked(sandbox):
    with pytest.raises(I.InstallBlocked):
        I.install_uav()


# ============================================================================= script 09: image-only tiles
def test_script09_image_only_reader_matches_the_normal_path(tmp_path, monkeypatch):
    m = importlib.import_module("09_train_and_infer_segformer")
    monkeypatch.setattr(C, "UAV_TILES", tmp_path)
    a = make_rgb(64, 64)
    write_uav(tmp_path / "T_img.tif", a, from_origin(0, 0, 0.005, 0.005))
    write_uav(tmp_path / "T_mask.tif", np.zeros((1, 64, 64), "uint8"), from_origin(0, 0, 0.005, 0.005))
    x_only = m.read_image_only("T")
    x_norm, y = m.UavTiles(["T"], False)[0]
    assert x_only.shape == (3, 64, 64) and x_only.dtype.is_floating_point
    assert np.allclose(x_only.numpy(), x_norm.numpy())                                             # identical normalisation
