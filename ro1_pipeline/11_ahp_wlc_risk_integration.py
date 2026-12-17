"""
11 - RO2 multi-tier risk index:  AHP weights  ->  Weighted Linear Combination  ->  risk tiers.

    python 11_ahp_wlc_risk_integration.py
    python 11_ahp_wlc_risk_integration.py --missing prior            # alternative handling of un-flown segments
    python 11_ahp_wlc_risk_integration.py --ahp-matrix my_ahp.json   # YOUR expert judgements
    python 11_ahp_wlc_risk_integration.py --postgis-uri postgresql+psycopg2://user:pw@localhost:5432/pipeline

Four pillars, each scaled 0..1 (1 = more risk):
    E_s  Environmental & ROW exposure      RO1 satellite indicators (encroachment, vegetation loss, land cover)
    D_s  UAV asset defect condition        SegFormer physical metrics (corrosion / crack / coating loss).
                                           NaN for segments the UAV did not fly.
    T_s  Terrain instability               RO1 DEM slope / relief
    H_s  Hydrological & flood hazard       RO1 distance to rivers, crossings, surface-water occurrence, flood zones
  + P_s  (optional 5th pillar) predictive failure probability from script 10 (pf_xgboost, pf_weibull)

    R_s = w_e E_s + w_d D_s + w_t T_s + w_h H_s   in [0, 1]     (WLC)      -> Low / Moderate / High / Critical

MISSING UAV COVERAGE is never treated as "no defects":
    --missing renorm (default): the segment is scored on the pillars that exist, weights re-normalised;
                                `evidence_weight` = share of the AHP weight that was actually observed;
    --missing prior           : the missing pillar is replaced by the mean of the flown segments.
    Either way `uav_inspected` and `evidence_weight` stay in the output so inspectors see how sure the score is.

AHP: principal eigenvector of the pairwise matrix; Consistency Ratio CR = CI / RI must be < 0.10 or the script stops.
The default matrices in config.py are ILLUSTRATIVE - replace them with your expert-survey judgements.
--ahp-matrix JSON: {"names": ["E","D","T","H"], "matrix": [[1,"1/2",2,1], ...], "names5": [...], "matrix5": [[...]]}
                   (fractions are written as strings, e.g. "1/3")

Outputs: work/outputs/final_segment_risk.gpkg (+ .csv), ahp_weights.json
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json

import geopandas as gpd
import numpy as np
import pandas as pd

import config as C
import ro2_utils as U

PILLAR_COL = {"E": "E_s", "D": "D_s", "T": "T_s", "H": "H_s", "P": "P_s"}


def _num(x):
    """JSON cannot hold 1/3, so accept strings such as "1/3" as well as numbers."""
    from fractions import Fraction
    return float(Fraction(x)) if isinstance(x, str) else float(x)


def load_ahp(path):
    if path:
        j = json.loads(open(path).read())
        m4, n4 = [[_num(v) for v in r] for r in j["matrix"]], j["names"]
        m5 = [[_num(v) for v in r] for r in j["matrix5"]] if "matrix5" in j else C.AHP_MATRIX_5
        n5 = j.get("names5", C.AHP_NAMES_5)
    else:
        m4, n4, m5, n5 = C.AHP_MATRIX_4, C.AHP_NAMES_4, C.AHP_MATRIX_5, C.AHP_NAMES_5
    a4, a5 = U.ahp(m4, n4), U.ahp(m5, n5)
    for a in (a4, a5):
        assert a["CR"] < 0.10, f"AHP matrix inconsistent: CR = {a['CR']:.3f} >= 0.10 - revise your judgements"
    return a4, a5, m4, m5


def export_postgis(gdf, uri, table):
    """Optional. Needs: pip install sqlalchemy geoalchemy2 psycopg2-binary  and a running PostGIS server."""
    try:
        from sqlalchemy import create_engine
        import geoalchemy2                                          # noqa: F401
    except ImportError:
        print("! PostGIS export skipped: pip install sqlalchemy geoalchemy2 psycopg2-binary"); return
    try:
        gdf.to_postgis(table, create_engine(uri), if_exists="replace", index=False)
        print(f"PostGIS: wrote table '{table}' ({len(gdf)} rows)")
    except Exception as ex:                                         # noqa: BLE001
        print(f"! PostGIS export failed ({type(ex).__name__}: {str(ex).splitlines()[0][:120]}). "
              "GPKG/CSV outputs are unaffected.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ahp-matrix", default=None)
    ap.add_argument("--missing", choices=["renorm", "prior"], default="renorm")
    ap.add_argument("--postgis-uri", default=None)
    ap.add_argument("--postgis-table", default="final_segment_risk")
    args = ap.parse_args()
    tag = f"[{U.SIM_TAG}] " if U.is_simulated() else ""

    seg = gpd.read_file(C.P["segments"], layer="segments")[["segment_id", "length_m", "geometry"]]
    ind = pd.read_csv(C.P["indicators_csv"])
    ind = seg[["segment_id"]].merge(ind.drop(columns=["length_m"], errors="ignore"), on="segment_id", how="left")

    pill = U.build_pillars(ind)                                     # E_s, T_s, H_s
    if C.P["uav_segment_defects"].exists():
        uav = seg[["segment_id"]].merge(pd.read_csv(C.P["uav_segment_defects"]), on="segment_id", how="left")
        uav["uav_inspected"] = uav["uav_inspected"].fillna(False).astype(bool)
        pill["D_s"] = U.uav_defect_score(uav).values
        pill["uav_inspected"] = uav["uav_inspected"].values
        pill["n_uav_tiles"] = uav["n_tiles"].fillna(0).astype(int).values
    else:
        print("! uav_segment_defects.csv missing -> D_s = NaN for all segments (run script 09)")
        pill["D_s"], pill["uav_inspected"], pill["n_uav_tiles"] = np.nan, False, 0
    pf = None
    if C.P["segment_pf"].exists():
        pf = seg[["segment_id"]].merge(pd.read_csv(C.P["segment_pf"]), on="segment_id", how="left")
        pill["P_s"] = U.predictive_score(pf).values
    else:
        print("! segment_pf.csv missing -> predictive pillar P_s skipped (run script 10)")
        pill["P_s"] = np.nan

    # ---- AHP ------------------------------------------------------------------------------------------------
    a4, a5, m4, m5 = load_ahp(args.ahp_matrix)
    print(f"{tag}AHP 4 pillars: " + ", ".join(f"w_{k.lower()}={v:.3f}" for k, v in a4["weights"].items())
          + f" | lambda_max={a4['lambda_max']:.4f} CI={a4['CI']:.4f} CR={a4['CR']:.4f} (<0.10 OK)")
    print(f"      AHP 5 pillars: " + ", ".join(f"w_{k.lower()}={v:.3f}" for k, v in a5["weights"].items())
          + f" | CR={a5['CR']:.4f}")

    # ---- WLC ----------------------------------------------------------------------------------------------------
    w4 = {PILLAR_COL[k]: v for k, v in a4["weights"].items()}
    w5 = {PILLAR_COL[k]: v for k, v in a5["weights"].items()}
    R4, ev4, n4 = U.wlc(pill, w4, args.missing)
    out = pd.DataFrame({"segment_id": pill.segment_id.values})
    for c in ("E_s", "D_s", "T_s", "H_s", "P_s"):
        out[c] = pill[c].values
    out["uav_inspected"] = pill["uav_inspected"].values
    out["n_uav_tiles"] = pill["n_uav_tiles"].values
    out["R_s"] = R4.values
    out["risk_tier"] = U.classify(R4).astype(str).values
    out["evidence_weight"] = ev4.values
    out["n_pillars_used"] = n4.values
    out["rank_R_s"] = R4.rank(ascending=False, method="min").values
    if pill["P_s"].notna().any():
        R5, ev5, _ = U.wlc(pill, w5, args.missing)
        out["R_s_pf"] = R5.values
        out["risk_tier_pf"] = U.classify(R5).astype(str).values
        out["rank_R_s_pf"] = R5.rank(ascending=False, method="min").values
    # context columns for the dashboard / report
    if pf is not None:
        for c in [c for c in pf if c.startswith("pf_")]:
            out[c] = pf[c].values
    for c in ("enc_density_100", "vegloss_density_100", "slope_mean_deg", "relief_m", "dist_water_m",
              "water_crossings", "water_occ_mean", "flood_zone_frac_100", "obs_valid_frac", "low_coverage"):
        if c in ind:
            out[c] = ind[c].values
    if C.P["uav_segment_defects"].exists():
        for c in ("corrosion_area_cm2", "coating_loss_area_cm2", "crack_length_m", "defect_density"):
            out[c] = uav[c].values
    out["missing_handling"] = args.missing
    out["simulated"] = U.is_simulated()

    gdf = gpd.GeoDataFrame(seg[["segment_id", "length_m", "geometry"]].merge(out, on="segment_id"), crs=seg.crs)
    gdf.to_file(C.P["final_gpkg"], layer="segments", driver="GPKG")
    gdf.drop(columns="geometry").to_csv(C.P["final_csv"], index=False)
    C.P["ahp_json"].write_text(json.dumps({
        "simulated": U.is_simulated(), "missing_handling": args.missing,
        "ahp4": {**a4, "matrix": np.asarray(m4).tolist()}, "ahp5": {**a5, "matrix": np.asarray(m5).tolist()},
        "pillar_indicators": {k: [(c, d, w) for c, d, w in v] for k, v in C.PILLAR_INDICATORS.items()},
        "defect_subweights": C.DEFECT_SUBWEIGHTS, "pf_weights": C.PF_WEIGHTS,
        "tier_breaks": C.RISK_TIER_BREAKS, "tier_names": C.RISK_TIER_NAMES}, indent=2))

    n_fly = int(out.uav_inspected.sum())
    print(f"{tag}{len(out)} segments | UAV-inspected {n_fly}, NOT inspected {len(out) - n_fly} "
          f"(scored with --missing {args.missing}; mean evidence weight "
          f"{out.evidence_weight[~out.uav_inspected].mean():.2f} for un-flown segments)")
    print("risk tiers:", out.risk_tier.value_counts().reindex(C.RISK_TIER_NAMES).fillna(0).astype(int).to_dict())
    print("top 5 by R_s:", out.nsmallest(5, "rank_R_s")[["segment_id", "R_s", "risk_tier", "uav_inspected"]]
          .round(3).to_dict("records"))
    print("saved", C.P["final_gpkg"].name, "|", C.P["final_csv"].name, "|", C.P["ahp_json"].name)
    if args.postgis_uri:
        export_postgis(gdf, args.postgis_uri, args.postgis_table)


if __name__ == "__main__":
    main()
