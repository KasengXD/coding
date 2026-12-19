"""
08 - Revised SYNTHETIC data for RO2/RO3 (UAV tiles + tabular asset records).

ALL DATA ARE SYNTHETIC (SIMULATED). Nothing here is real; never report these as real-world results.

Revisions vs baseline (logged for reproducibility):
  * UAV coverage expanded from 57 tiles (60% segments) to 138 tiles across 23/31 segments (74.2%,
    leaving 8 segments = 25.8% uninspected to preserve provisional-risk testing).
  * Realistic UAV variation: variable crack widths (1-3 px), lengths, and contrasts; varied
    viewing angle, standoff, directional lighting, shadow gradients, mild UAV blur, and noise.
  * Asset table expanded from 620 to 1,550 records (50/segment) at 13.5% failure prevalence (~209
    events) with plausible drivers: soil_corrosivity_index, coating_age_yr, pressure_cycling_index,
    and cathodic_protection_status.
  * Independently labelled high-severity segments increased from 4 to 10 (out of 31 segments).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from scipy import ndimage

import config as C
import ro2_utils as U
from utils import require_demo_folder, write_geotiff


def zscore(x):
    x = np.nan_to_num(np.asarray(x, dtype="float64"), nan=np.nanmean(x) if np.isfinite(x).any() else 0.0)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def smooth_field(rng, n, sigma=2.0):
    return zscore(ndimage.gaussian_filter1d(rng.standard_normal(n), sigma, mode="nearest"))


def make_assets(rng, seg_ids, pill, n_assets, target_rate):
    n = len(seg_ids)
    z_env, z_ter, z_haz = zscore(pill["E_s"]), zscore(pill["T_s"]), zscore(pill["H_s"])
    hidden = smooth_field(rng, n, 2.0)                           # unobserved spatial factor
    age_mu = 22 + 7 * smooth_field(rng, n, 3.0)
    cp_good_prob = np.clip(0.58 + 0.16 * smooth_field(rng, n, 3.0), 0.25, 0.88)
    res_mu = np.log(80.0) - 0.30 * z_haz + 0.25 * smooth_field(rng, n, 2.0)
    corr_mu = np.clip(0.45 + 0.15 * z_haz + 0.12 * smooth_field(rng, n, 2.5), 0.10, 0.90)
    cyc_mu = np.clip(4.5 + 1.8 * smooth_field(rng, n, 2.5), 1.0, 10.0)
    diam = np.array([300, 400, 500, 600])[np.clip(((smooth_field(rng, n, 4.0) + 2) / 4 * 4).astype(int), 0, 3)]
    press_mu = 45 + 5 * smooth_field(rng, n, 3.0)

    rows = []
    for i, sid in enumerate(seg_ids):
        A = np.clip(rng.normal(age_mu[i], 8.0, n_assets), 3.0, 55.0)
        # coating age <= pipe age; ~35% of pipes were recoated at some point
        recoated = rng.random(n_assets) < 0.35
        coat_age = np.where(recoated, A * rng.uniform(0.15, 0.65, n_assets), A)
        coat_age = np.clip(coat_age, 1.0, A)

        # cathodic protection status: 0 = failed/off, 1 = marginal, 2 = effective
        u_cp = rng.random(n_assets)
        p2 = cp_good_prob[i]
        p1 = 0.55 * (1.0 - p2)
        cp_status = np.where(u_cp < p2, 2, np.where(u_cp < p2 + p1, 1, 0)).astype(int)
        cp_bin = (cp_status == 2).astype(int)

        logres = rng.normal(res_mu[i], 0.45, n_assets)
        # soil corrosivity index (0..1): inversely linked to resistivity + local chemistry
        soil_corr = np.clip(corr_mu[i] - 0.18 * (logres - np.log(80.0)) + rng.normal(0, 0.10, n_assets), 0.05, 1.0)
        wall = np.clip(diam[i] / rng.normal(55.0, 8.0, n_assets), 5.0, 16.0)
        press = np.clip(rng.normal(press_mu[i], 3.5, n_assets), 15.0, 75.0)
        press_cyc = np.clip(rng.normal(cyc_mu[i], 1.4, n_assets) + 0.04 * (press - 45.0), 0.5, 12.0)
        maint = rng.poisson(0.08 * A)

        for j in range(n_assets):
            rows.append(dict(
                segment_id=sid, A=A[j], coat_age=coat_age[j], cp=cp_bin[j], cp_status=cp_status[j],
                logres=logres[j], soil_corr=soil_corr[j], wall=wall[j], press=press[j],
                press_cyc=press_cyc[j], maint=maint[j], diam=diam[i], i=i))

    a = pd.DataFrame(rows)
    i = a["i"].values
    lh = (0.45 * z_env[i] + 0.35 * z_haz[i] + 0.20 * z_ter[i]
          + 0.85 * (2.0 - a.cp_status.values) / 2.0
          + 0.65 * zscore(a.soil_corr)
          + 0.60 * zscore(a.coat_age)
          + 0.50 * zscore(a.press_cyc)
          - 0.25 * zscore(a.logres)
          + 0.25 * zscore(a.press)
          - 0.30 * zscore(a.wall)
          - 0.15 * zscore(a.maint)
          + 0.35 * hidden[i]
          + rng.normal(0.0, 0.35, len(a)))
    beta = 2.2
    E = rng.exponential(1.0, len(a))

    def prevalence(log_eta0):
        T = np.exp(log_eta0) * np.exp(-lh / beta) * E ** (1 / beta)
        return (T <= a.A.values).mean()

    lo, hi = np.log(1.0), np.log(3000.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if prevalence(mid) < target_rate else (mid, hi)
    T = np.exp((lo + hi) / 2) * np.exp(-lh / beta) * E ** (1 / beta)
    fail = (T <= a.A.values).astype(int)
    service = np.minimum(T, a.A.values)

    out = pd.DataFrame({
        "asset_id": [f"{s}_A{k:03d}" for s, k in zip(a.segment_id, a.groupby("segment_id").cumcount())],
        "segment_id": a.segment_id,
        "pipe_age_yr": np.round(a.A.values + rng.uniform(0, 1.5, len(a)), 2),
        "coating_age_yr": np.round(a.coat_age.values, 2),
        "diameter_mm": a["diam"].astype(int),
        "wall_thickness_mm": np.round(a.wall, 1),
        "operating_pressure_bar": np.round(a.press, 1),
        "pressure_cycling_index": np.round(a.press_cyc, 2),
        "cathodic_protection": a.cp.astype(int),
        "cathodic_protection_status": a.cp_status.astype(int),
        "soil_resistivity_ohm_m": np.round(np.clip(np.exp(a.logres), 5, 500), 1),
        "soil_corrosivity_index": np.round(a.soil_corr, 3),
        "maintenance_count": a.maint.astype(int),
        "service_time_yr": np.round(service, 2),
        "failure_event": fail,
    })
    seg_lh = pd.Series(lh).groupby(a.segment_id.values).mean().reindex(seg_ids).values
    seg_age = a.groupby("segment_id").A.mean().reindex(seg_ids).values
    seg_cp = a.groupby("segment_id").cp_status.mean().reindex(seg_ids).values
    return out, dict(hidden=hidden, z_env=z_env, z_ter=z_ter, z_haz=z_haz, seg_lh=seg_lh,
                     seg_age=seg_age, seg_cp=seg_cp)


# ----------------------------------------------------------------------------- Realistic UAV tile synthesis
def blob_mask(rng, px, region, frac, sigma):
    if frac <= 0 or region.sum() == 0:
        return np.zeros((px, px), bool)
    f = ndimage.gaussian_filter(rng.standard_normal((px, px)), sigma)
    thr = np.quantile(f[region], 1 - min(frac, 0.88))
    return (f >= thr) & region


def make_cracks(rng, px, region, n_cracks, scale):
    """Realistic range of crack widths (1-3 px), lengths, and per-crack contrast factors."""
    mask = np.zeros((px, px), bool)
    contrast_map = np.ones((px, px), dtype="float32")
    ys, xs = np.nonzero(region)
    if len(ys) == 0 or n_cracks <= 0:
        return mask, contrast_map
    for _ in range(n_cracks):
        single = np.zeros((px, px), bool)
        k = int(rng.integers(len(ys)))
        y, x, ang = float(ys[k]), float(xs[k]), float(rng.uniform(0, 2 * np.pi))
        steps = int(rng.uniform(25, 110) * scale)
        for _ in range(steps):
            ang += float(rng.normal(0, 0.22))
            y, x = y + np.sin(ang), x + np.cos(ang)
            iy, ix = int(round(y)), int(round(x))
            if 0 <= iy < px and 0 <= ix < px:
                single[iy, ix] = True
            else:
                break
        # realistic width mix: 35% hairline (1 px), 45% thin (~2 px), 20% medium (~3 px)
        u = rng.random()
        if u < 0.35:
            thick = single
        elif u < 0.80:
            struct = np.array([[0, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=bool)
            thick = ndimage.binary_dilation(single, structure=struct)
        else:
            thick = ndimage.binary_dilation(single, iterations=1)
        thick &= region
        if thick.any():
            # variable dark-crevice contrast (not artificially constant 0.08)
            cf = float(rng.uniform(0.16, 0.42))
            contrast_map[thick] = np.minimum(contrast_map[thick], cf)
            mask |= thick
    return mask, contrast_map


def make_tile(rng, px, sev):
    yy, xx = np.mgrid[0:px, 0:px].astype("float32")
    # varied viewing angle, standoff (width), and lateral offset
    th = float(rng.uniform(-0.45, 0.45))
    half = px * float(rng.uniform(0.26, 0.39))
    cx = px / 2.0 + float(rng.uniform(-0.08, 0.08)) * px
    cy = px / 2.0 + float(rng.uniform(-0.08, 0.08)) * px
    dist = (yy - cy) * np.cos(th) - (xx - cx) * np.sin(th)
    pipe = np.abs(dist) < half

    # directional cylinder lighting + soft global illumination gradient
    light_shift = float(rng.uniform(-0.40, 0.40))
    shade = np.cos(np.clip((dist / half) - light_shift, -1.0, 1.0) * np.pi / 2.0)[None]
    grad_ang = float(rng.uniform(0, 2 * np.pi))
    grad = ((xx / px - 0.5) * np.cos(grad_ang) + (yy / px - 0.5) * np.sin(grad_ang))
    illum = (float(rng.uniform(0.80, 1.20)) * (1.0 + float(rng.uniform(-0.18, 0.18)) * grad))[None].astype("float32")

    g = lambda s: ndimage.gaussian_filter(rng.standard_normal((px, px)), s).astype("float32")

    soil = np.array([0.36, 0.30, 0.22], "float32")[:, None, None] * (0.85 + 0.15 * g(8) / 0.05)
    veg = (g(14) > 0.012)[None]
    img = np.where(veg, np.array([0.20, 0.34, 0.15], "float32")[:, None, None] * (0.9 + 0.1 * g(5) / 0.07), soil)
    metal = np.array([0.55, 0.58, 0.60], "float32")[:, None, None] * (0.55 + 0.45 * shade)
    img = np.where(pipe[None], metal, img)

    s = float(np.clip(sev * rng.lognormal(0, 0.25), 0.03, 1.0))
    corr = blob_mask(rng, px, pipe, 0.006 + 0.28 * s, float(rng.uniform(5.5, 9.0)))
    coat = blob_mask(rng, px, pipe & ~corr, 0.005 + 0.15 * s * float(rng.uniform(0.4, 1.0)), float(rng.uniform(6.5, 11.0)))
    crack, c_factor = make_cracks(rng, px, pipe, int(rng.poisson(0.7 + 2.8 * s)), 0.55 + 0.85 * s)

    mask = np.zeros((px, px), "uint8")
    mask[corr], mask[coat], mask[crack] = 1, 3, 2

    rust = np.array([0.54, 0.27, 0.12], "float32")[:, None, None] * (0.72 + 0.26 * (g(2) / 0.25 + 1) / 2 + 0.22 * shade)
    bare = np.array([0.74, 0.72, 0.66], "float32")[:, None, None] * (0.68 + 0.32 * shade)
    img = np.where(corr[None], rust, img)
    img = np.where(coat[None], bare, img)
    img = np.where(crack[None], img * c_factor[None], img)

    # Apply illumination variation, realistic mild UAV blur (60% of tiles), and sensor noise
    img = img * illum
    if rng.random() < 0.60:
        blur_sigma = float(rng.uniform(0.30, 0.75))
        for ch in range(3):
            img[ch] = ndimage.gaussian_filter(img[ch], sigma=blur_sigma)
    noise_sd = float(rng.uniform(0.014, 0.026))
    img = np.clip(img + rng.normal(0.0, noise_sd, img.shape).astype("float32"), 0.0, 1.0)
    return (img * 255.0).astype("uint8"), mask, pipe.astype("uint8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--uav-fraction", type=float, default=0.75, help="share of segments flown by UAV (0.70-0.80)")
    ap.add_argument("--tiles-per-segment", type=int, default=6)
    ap.add_argument("--assets-per-segment", type=int, default=50)
    ap.add_argument("--failure-rate", type=float, default=0.135)
    ap.add_argument("--n-high-severity", type=int, default=10)
    ap.add_argument("--tile-px", type=int, default=C.UAV_TILE_PX)
    args = ap.parse_args()
    cmd = " ".join(sys.argv)
    print(f"[{U.SIM_TAG}] CMD: python {cmd} | seed={args.seed}")
    require_demo_folder("08_make_ro2_synthetic_demo.py")
    rng = np.random.default_rng(args.seed)

    if not (C.P["segments"].exists() and C.P["indicators_csv"].exists()):
        raise SystemExit(f"RO1 outputs missing in {C.WORK}. Run RO1 steps 01-07 first.")
    seg = gpd.read_file(C.P["segments"], layer="segments").sort_values("segment_id").reset_index(drop=True)
    ind = pd.read_csv(C.P["indicators_csv"]).set_index("segment_id").reindex(seg.segment_id).reset_index()
    pill = U.build_pillars(ind)
    ids, n = seg.segment_id.values, len(seg)
    print(f"[{U.SIM_TAG}] {n} segments, CRS EPSG:{seg.crs.to_epsg()}")

    # ---- tabular asset records ----
    assets, lat = make_assets(rng, ids, pill, args.assets_per_segment, args.failure_rate)

    corr_lat = (0.55 * lat["z_haz"] + 0.40 * lat["z_env"] + 0.55 * zscore(lat["seg_age"])
                - 0.50 * zscore(lat["seg_cp"]) + 0.55 * lat["hidden"] + rng.normal(0, 0.35, n))
    sev = 1.0 / (1.0 + np.exp(-corr_lat))
    truth = (0.35 * zscore(corr_lat) + 0.35 * zscore(lat["seg_lh"])
             + 0.15 * zscore(lat["z_env"] + lat["z_haz"] + lat["z_ter"]) + rng.normal(0, 0.30, n))
    order = np.argsort(-truth)
    indep = np.zeros(n, int)
    n2 = min(n - 2, max(args.n_high_severity, round(0.32 * n)))
    n1 = min(n - n2 - 1, max(1, round(0.32 * n)))
    indep[order[:n2]] = 2
    indep[order[n2:n2 + n1]] = 1
    assets["independent_severity"] = assets.segment_id.map(dict(zip(ids, indep))).astype(int)
    assets.to_csv(C.P["asset_records"], index=False)
    print(f"asset_records.csv: {len(assets)} rows, failure events {int(assets.failure_event.sum())} "
          f"({assets.failure_event.mean():.1%}), independent_severity counts "
          f"{dict(zip(*np.unique(indep, return_counts=True)))}")

    # ---- clean stale UAV tiles & generate new ones ----
    if C.UAV_TILES.exists():
        for old in C.UAV_TILES.glob("*.tif"):
            old.unlink()
    C.UAV_TILES.mkdir(parents=True, exist_ok=True)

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
            for suffix, arr in (("img", img), ("mask", mask), ("pipe", pipe)):
                write_geotiff(C.UAV_TILES / f"{tid}_{suffix}.tif", arr, tr, seg.crs, nodata=None)
            recs.append(dict(tile_id=tid, segment_id=row.segment_id, tile_k=k,
                             x_center=pt.x, y_center=pt.y, gsd_m=gsd, tile_px=px))
    idx = pd.DataFrame(recs)
    idx.to_csv(C.P["uav_index"], index=False)
    C.P["sim_flag"].write_text(U.SIM_TAG + "\n")

    meta = {"simulated": True, "command": f"python {cmd}", "seed": args.seed,
            "n_segments": int(n), "n_uav_segments": int(n_fly), "uav_coverage_frac": round(n_fly / n, 4),
            "n_uav_tiles": int(len(idx)), "n_assets": int(len(assets)),
            "n_failure_events": int(assets.failure_event.sum()),
            "failure_rate": round(float(assets.failure_event.mean()), 4),
            "independent_severity_counts": {int(k): int(v) for k, v in zip(*np.unique(indep, return_counts=True))}}
    (C.WORK / "ro2_synthetic_log.json").write_text(json.dumps(meta, indent=2))
    print(f"UAV: {len(idx)} tiles of {px}x{px} px at {gsd * 100:.1f} cm/px on {n_fly}/{n} segments "
          f"({100 * (n - n_fly) / n:.1f}% left uninspected)")
    print("Written to", C.UAV_TILES, "and", C.P["asset_records"])


if __name__ == "__main__":
    main()
