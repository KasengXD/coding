"""
08 - SYNTHETIC data for RO2/RO3  (Micro-Asset UAV tiles + tabular asset / inspection records).

    SIMULATED - synthetic data.  Nothing here is real. Never put these numbers in the thesis.

Needs the RO1 outputs of the SAME work folder (segments.gpkg, segment_indicators.csv):
    $env:RO1_WORK_DIR="work_demo"      # PowerShell      |  export RO1_WORK_DIR=work_demo  (bash)
    python 08_make_ro2_synthetic_demo.py

Writes
    work/uav/tiles/<segment>_t<k>_{img,mask,pipe}.tif   0.5 cm/px RGB orthomosaic tile, defect mask
                                                        (0 bg, 1 corrosion, 2 crack, 3 coating_loss),
                                                        pipe-surface mask. All georeferenced (EPSG of RO1).
    work/uav/uav_tile_index.csv                         one row per tile
    work/outputs/asset_records.csv                      tabular asset records (many assets per segment)
    work/SIMULATED.flag                                 makes every later script label its output SIMULATED

How the fake world is built (so the evaluation in script 12 is meaningful but NOT real):
    * every segment gets a hidden "true condition" driven by its RO1 exposure / terrain / hydrology scores,
      pipe age, cathodic protection, soil resistivity AND an unobserved spatial field + noise
      -> no model can recover the truth perfectly;
    * UAV defects, failure events and the independent severity label are all generated from that hidden
      condition; failure times follow a Weibull model, observation is right-censored;
    * ~40 % of segments are NOT flown by the UAV (tests the missing-coverage handling).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from scipy import ndimage

import config as C
import ro2_utils as U
from utils import require_demo_folder, write_geotiff


# ----------------------------------------------------------------------------- latent world
def zscore(x):
    x = np.nan_to_num(np.asarray(x, dtype="float64"), nan=np.nanmean(x) if np.isfinite(x).any() else 0.0)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def smooth_field(rng, n, sigma=2.0):
    """Spatially autocorrelated field along the pipeline (neighbouring segments are alike)."""
    return zscore(ndimage.gaussian_filter1d(rng.standard_normal(n), sigma, mode="nearest"))


def make_assets(rng, seg_ids, pill, n_assets, target_rate):
    n = len(seg_ids)
    z_env, z_ter, z_haz = zscore(pill["E_s"]), zscore(pill["T_s"]), zscore(pill["H_s"])
    hidden = smooth_field(rng, n, 2.0)                           # unobserved by every model
    age_mu = 12 + 7 * smooth_field(rng, n, 3.0) + 10
    cp_rate = np.clip(0.72 + 0.12 * smooth_field(rng, n, 3.0), 0.35, 0.95)
    res_mu = np.log(80) - 0.30 * z_haz + 0.25 * smooth_field(rng, n, 2.0)
    diam = np.array([300, 400, 500, 600])[np.clip(((smooth_field(rng, n, 4.0) + 2) / 4 * 4).astype(int), 0, 3)]
    press_mu = 45 + 5 * smooth_field(rng, n, 3.0)

    rows = []
    for i, sid in enumerate(seg_ids):
        A = np.clip(rng.normal(age_mu[i], 8, n_assets), 3, 55)            # years in service so far
        cp = (rng.random(n_assets) < cp_rate[i]).astype(int)
        logres = rng.normal(res_mu[i], 0.45, n_assets)
        wall = np.clip(diam[i] / rng.normal(55, 8, n_assets), 5, 16)
        press = np.clip(rng.normal(press_mu[i], 3, n_assets), 15, 75)
        maint = rng.poisson(0.08 * A)
        for j in range(n_assets):
            rows.append(dict(segment_id=sid, A=A[j], cp=cp[j], logres=logres[j], wall=wall[j],
                             press=press[j], maint=maint[j], diam=diam[i], i=i))
    a = pd.DataFrame(rows)
    i = a["i"].values
    # log-hazard multiplier (hazard proportional to exp(lh))
    lh = (0.55 * z_env[i] + 0.35 * z_haz[i] + 0.25 * z_ter[i] + 0.70 * (1 - a.cp.values)
          - 0.35 * zscore(a.logres) + 0.30 * zscore(a.press) - 0.30 * zscore(a.wall)
          - 0.15 * zscore(a.maint) + 0.50 * hidden[i] + rng.normal(0, 0.4, len(a)))
    beta = 2.2
    E = rng.exponential(1.0, len(a))

    def prevalence(log_eta0):
        T = np.exp(log_eta0) * np.exp(-lh / beta) * E ** (1 / beta)
        return (T <= a.A.values).mean()

    lo, hi = np.log(1.0), np.log(2000.0)
    for _ in range(60):                                                  # bisection -> target failure rate
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if prevalence(mid) < target_rate else (mid, hi)   # smaller eta0 -> more failures
    T = np.exp((lo + hi) / 2) * np.exp(-lh / beta) * E ** (1 / beta)
    fail = (T <= a.A.values).astype(int)
    service = np.minimum(T, a.A.values)      # Weibull duration: time to failure, or censoring time (= years in service)
    out = pd.DataFrame({
        "asset_id": [f"{s}_A{k:02d}" for s, k in zip(a.segment_id, a.groupby("segment_id").cumcount())],
        "segment_id": a.segment_id,
        "pipe_age_yr": np.round(a.A.values + rng.uniform(0, 2, len(a)), 2),   # CURRENT age (same definition for all assets)
        "diameter_mm": a["diam"].astype(int),
        "wall_thickness_mm": np.round(a.wall, 1),
        "operating_pressure_bar": np.round(a.press, 1),
        "cathodic_protection": a.cp.astype(int),
        "soil_resistivity_ohm_m": np.round(np.clip(np.exp(a.logres), 5, 500), 1),
        "maintenance_count": a.maint.astype(int),
        "service_time_yr": np.round(service, 2),
        "failure_event": fail,
    })
    seg_lh = pd.Series(lh).groupby(a.segment_id.values).mean().reindex(seg_ids).values
    seg_age = a.groupby("segment_id").A.mean().reindex(seg_ids).values
    seg_cp = a.groupby("segment_id").cp.mean().reindex(seg_ids).values
    return out, dict(hidden=hidden, z_env=z_env, z_ter=z_ter, z_haz=z_haz, seg_lh=seg_lh,
                     seg_age=seg_age, seg_cp=seg_cp)


# ----------------------------------------------------------------------------- UAV tile synthesis
def blob_mask(rng, px, region, frac, sigma):
    """Smooth blobs covering ~`frac` of `region` pixels."""
    if frac <= 0 or region.sum() == 0:
        return np.zeros((px, px), bool)
    f = ndimage.gaussian_filter(rng.standard_normal((px, px)), sigma)
    thr = np.quantile(f[region], 1 - min(frac, 0.9))
    return (f >= thr) & region


def crack_mask(rng, px, region, n_cracks, scale):
    m = np.zeros((px, px), bool)
    ys, xs = np.nonzero(region)
    if len(ys) == 0:
        return m
    for _ in range(n_cracks):
        k = rng.integers(len(ys))
        y, x, ang = float(ys[k]), float(xs[k]), rng.uniform(0, 2 * np.pi)
        for _ in range(int(rng.uniform(25, 90) * scale)):
            ang += rng.normal(0, 0.25)
            y, x = y + np.sin(ang), x + np.cos(ang)
            if 0 <= int(y) < px and 0 <= int(x) < px:
                m[int(y), int(x)] = True
    return ndimage.binary_dilation(m, iterations=1) & region


def make_tile(rng, px, sev):
    yy, xx = np.mgrid[0:px, 0:px].astype("float32")
    th = rng.uniform(-0.15, 0.15)
    half = px * rng.uniform(0.28, 0.37)
    dist = (yy - px / 2) * np.cos(th) - (xx - px / 2) * np.sin(th)
    pipe = np.abs(dist) < half
    shade = np.cos(np.clip(dist / half, -1, 1) * np.pi / 2)[None]               # cylinder lighting
    g = lambda s: ndimage.gaussian_filter(rng.standard_normal((px, px)), s).astype("float32")

    soil = np.array([0.36, 0.30, 0.22], "float32")[:, None, None] * (0.85 + 0.15 * g(8) / 0.05)
    veg = (g(14) > 0.012)[None]
    img = np.where(veg, np.array([0.20, 0.34, 0.15], "float32")[:, None, None] * (0.9 + 0.1 * g(5) / 0.07), soil)
    metal = np.array([0.56, 0.59, 0.61], "float32")[:, None, None] * (0.55 + 0.45 * shade)
    img = np.where(pipe[None], metal, img)

    s = float(np.clip(sev * rng.lognormal(0, 0.25), 0.02, 1.0))
    corr = blob_mask(rng, px, pipe, 0.004 + 0.30 * s, 7)
    coat = blob_mask(rng, px, pipe & ~corr, 0.003 + 0.14 * s * rng.uniform(0.3, 1.0), 9)
    crack = crack_mask(rng, px, pipe, rng.poisson(0.4 + 2.6 * s), 0.5 + s)
    mask = np.zeros((px, px), "uint8")
    mask[corr], mask[coat], mask[crack] = 1, 3, 2
    rust = np.array([0.55, 0.28, 0.12], "float32")[:, None, None] * (0.75 + 0.25 * (g(2) / 0.25 + 1) / 2 + 0.2 * shade)
    bare = np.array([0.70, 0.68, 0.63], "float32")[:, None, None] * (0.7 + 0.3 * shade)
    img = np.where(corr[None], rust, img)
    img = np.where(coat[None], bare, img)
    img = np.where(crack[None], 0.08, img)
    img = np.clip(img + rng.normal(0, 0.02, img.shape).astype("float32"), 0, 1)
    return (img * 255).astype("uint8"), mask, pipe.astype("uint8")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--uav-fraction", type=float, default=0.60, help="share of segments flown by the UAV")
    ap.add_argument("--tiles-per-segment", type=int, default=3)
    ap.add_argument("--assets-per-segment", type=int, default=20)
    ap.add_argument("--failure-rate", type=float, default=0.12)
    ap.add_argument("--tile-px", type=int, default=C.UAV_TILE_PX)
    args = ap.parse_args()
    require_demo_folder("08_make_ro2_synthetic_demo.py")
    rng = np.random.default_rng(args.seed)

    if not (C.P["segments"].exists() and C.P["indicators_csv"].exists()):
        raise SystemExit("RO1 outputs missing in this work folder. Run RO1 steps 01-07 first "
                         f"(work folder: {C.WORK}).")
    seg = gpd.read_file(C.P["segments"], layer="segments").sort_values("segment_id").reset_index(drop=True)
    ind = pd.read_csv(C.P["indicators_csv"]).set_index("segment_id").reindex(seg.segment_id).reset_index()
    pill = U.build_pillars(ind)
    ids, n = seg.segment_id.values, len(seg)
    print(f"[{U.SIM_TAG}] {n} segments, CRS EPSG:{seg.crs.to_epsg()}")

    # ---- tabular asset records ----------------------------------------------------------------------
    assets, lat = make_assets(rng, ids, pill, args.assets_per_segment, args.failure_rate)

    # hidden UAV-visible corrosion condition and the independent field-severity label
    corr_lat = (0.6 * lat["z_haz"] + 0.4 * lat["z_env"] + 0.6 * zscore(lat["seg_age"])
                - 0.5 * zscore(lat["seg_cp"]) + 0.6 * lat["hidden"] + rng.normal(0, 0.4, n))
    sev = 1 / (1 + np.exp(-corr_lat))
    truth = (0.35 * zscore(corr_lat) + 0.30 * zscore(lat["seg_lh"])
             + 0.15 * zscore(lat["z_env"] + lat["z_haz"] + lat["z_ter"]) + rng.normal(0, 0.35, n))
    order = np.argsort(-truth)
    indep = np.zeros(n, int)
    n2, n1 = max(1, round(0.12 * n)), max(1, round(0.28 * n))
    indep[order[:n2]], indep[order[n2:n2 + n1]] = 2, 1
    assets["independent_severity"] = assets.segment_id.map(dict(zip(ids, indep))).astype(int)
    assets.to_csv(C.P["asset_records"], index=False)
    print(f"asset_records.csv: {len(assets)} rows, failure rate {assets.failure_event.mean():.1%}, "
          f"independent_severity counts {dict(zip(*np.unique(indep, return_counts=True)))}")

    # ---- UAV tiles on a subset of segments --------------------------------------------------------------
    n_fly = int(round(args.uav_fraction * n))
    flown = set(rng.choice(ids, n_fly, replace=False))
    gsd, px = C.UAV_GSD_M, args.tile_px
    half = px * gsd / 2
    recs = []
    for i, row in seg.iterrows():
        if row.segment_id not in flown:
            continue
        for k in range(args.tiles_per_segment):
            f = (k + 1) / (args.tiles_per_segment + 1)
            pt = row.geometry.interpolate(f, normalized=True)
            tr = Affine(gsd, 0, pt.x - half, 0, -gsd, pt.y + half)
            img, mask, pipe = make_tile(rng, px, float(sev[i]))
            tid = f"{row.segment_id}_t{k}"
            for suffix, arr, nod in (("img", img, None), ("mask", mask, None), ("pipe", pipe, None)):
                write_geotiff(C.UAV_TILES / f"{tid}_{suffix}.tif", arr, tr, seg.crs, nodata=nod)
            recs.append(dict(tile_id=tid, segment_id=row.segment_id, tile_k=k, x_center=pt.x, y_center=pt.y,
                             gsd_m=gsd, tile_px=px))
    idx = pd.DataFrame(recs)
    idx.to_csv(C.P["uav_index"], index=False)
    C.P["sim_flag"].write_text(U.SIM_TAG + "\n")
    print(f"UAV: {len(idx)} tiles of {px}x{px} px at {gsd * 100:.1f} cm/px on {n_fly}/{n} segments "
          f"({100 * (n - n_fly) / n:.0f}% left uninspected)")
    print("Written to", C.UAV_TILES, "and", C.P["asset_records"])


if __name__ == "__main__":
    main()
