"""
STEP 6 - GIS spatial integration: turn the Swin outputs + GIS layers into RISK-FACTOR INDICATORS
         for every 500 m pipeline segment  (this is the core deliverable of Objective 1).

    python 06_gis_indicators.py

Indicators per segment  (all columns end up in work/outputs/segment_indicators.gpkg / .csv)

 A. ROW encroachment (satellite tier)           E_i = B_i ∩ L_encroachment ,  D_i = A(E_i) / A(B_i)
      enc_area_m2_{10,50,100}  enc_density_{10,50,100}   clear_density_100  built_new_density_100
      vegloss_density_100  ndvi_loss_frac_100  n_enc_polys_100  enc_min_dist_m
 B. Land cover around the pipeline (Swin, T2)   fractions inside the 100 m buffer
      built_frac_100  cropland_frac_100  tree_frac_100  shrub_frac_100  bare_frac_100  water_frac_100
 C. Terrain (DEM)                               slope_mean_deg  slope_max_deg  elev_mean_m  relief_m
 D. Hydrology / flood                           dist_water_m  water_crossings  water_occ_mean
      water_occ_max  flood_zone_frac_100 (if you supply flood polygons)
 E. Data quality                                obs_valid_frac (share of the 100 m buffer observed at BOTH dates), low_coverage
      (< MIN_OBS_COVERAGE). A segment with too little observation is NOT low risk: all its satellite-derived
      indicators become NaN, so E_s is missing and script 11 lowers its evidence_weight.
 F. *_norm columns : min-max 0..1 version of every indicator in config.INDICATOR_DIRECTION, oriented so
      that 1.0 always means higher exposure (inputs for AHP / WLC in Objective 2)

If config.FACILITIES_PATH is set, the same terrain / hydrology / threat-density indicators are also
computed for every facility (Meso-Site tier) -> work/outputs/facility_indicators.gpkg
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterstats import zonal_stats
from shapely import union_all

import config as C
from utils import minmax

CLS = {n: i for i, n in enumerate(C.CLASS_NAMES)}
NODATA = -9999.0


# ----------------------------------------------------------------------------- helpers
def overlap_area(zones, feats, id_col):
    """Sum of area(zone ∩ feature) per zone id  (vector intersection, report Section 2.3.2)."""
    if feats is None or feats.empty:
        return pd.Series(0.0, index=zones[id_col].values)
    inter = gpd.overlay(zones[[id_col, "geometry"]], feats[["geometry"]],
                        how="intersection", keep_geom_type=True)
    s = inter.groupby(id_col).apply(lambda g: g.geometry.area.sum(), include_groups=False) \
        if len(inter) else pd.Series(dtype=float)
    return s.reindex(zones[id_col].values).fillna(0.0)


def zstats(zones, path, stats=None, categorical=False, nodata=None, all_touched=True, array=None):
    """rasterstats wrapper; `zones` is a GeoSeries. Returns list of dicts."""
    with rasterio.open(path) as src:
        arr = array if array is not None else src.read(1)
        nod = src.nodata if nodata is None else nodata
        aff, crs = src.transform, src.crs
    geoms = list(zones.to_crs(crs).geometry)
    if categorical:
        return zonal_stats(geoms, arr, affine=aff, nodata=nod, categorical=True, all_touched=all_touched)
    return zonal_stats(geoms, arr, affine=aff, nodata=nod, stats=stats, all_touched=all_touched)


def slope_degrees(dem_path):
    """Slope (deg) from the DEM with finite differences; invalid cells = NODATA."""
    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype("float64")
        dem[(dem == src.nodata) | ~np.isfinite(dem)] = np.nan
        dy, dx = np.gradient(dem, abs(src.transform.e), abs(src.transform.a))
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    dem_f = np.where(np.isfinite(dem), dem, NODATA).astype("float32")
    return np.where(np.isfinite(slope), slope, NODATA).astype("float32"), dem_f


def terrain_hydro(zones, centre_geoms, water, id_col, out):
    """Terrain + hydrology indicators shared by segments and facilities."""
    if C.P["dem"].exists():
        slope, dem = slope_degrees(C.P["dem"])
        s = zstats(zones, C.P["dem"], stats=["mean", "max"], nodata=NODATA, array=slope)
        e = zstats(zones, C.P["dem"], stats=["mean", "min", "max"], nodata=NODATA, array=dem)
        out["slope_mean_deg"] = [d["mean"] for d in s]
        out["slope_max_deg"] = [d["max"] for d in s]
        out["elev_mean_m"] = [d["mean"] for d in e]
        out["relief_m"] = [None if d["max"] is None else d["max"] - d["min"] for d in e]
    else:
        print("  ! dem.tif missing -> terrain indicators skipped")
    if water is not None and not water.empty:
        wu = union_all(list(water.geometry))
        out["dist_water_m"] = shapely.distance(np.array(list(centre_geoms)), wu)
        cross = gpd.sjoin(gpd.GeoDataFrame({id_col: zones[id_col].values}, geometry=list(centre_geoms),
                                           crs=zones.crs), water[["geometry"]], predicate="intersects")
        out["water_crossings"] = cross.groupby(id_col).size().reindex(zones[id_col].values).fillna(0).astype(int).values
    else:
        print("  ! no waterways -> dist_water_m / water_crossings skipped")
    if C.P["gsw"].exists():
        g = zstats(zones.geometry, C.P["gsw"], stats=["mean", "max"], nodata=255)
        out["water_occ_mean"] = [0.0 if d["mean"] is None else d["mean"] for d in g]
        out["water_occ_max"] = [0.0 if d["max"] is None else d["max"] for d in g]
    if C.FLOOD_ZONES_PATH:
        fz = gpd.read_file(C.FLOOD_ZONES_PATH).to_crs(zones.crs)
        a = overlap_area(zones, fz, id_col)
        out["flood_zone_frac_100"] = (a.values / zones.geometry.area.values).clip(0, 1)
    return out


# ----------------------------------------------------------------------------- main
def main():
    seg = gpd.read_file(C.P["segments"], layer="segments")
    buf = gpd.read_file(C.P["segments"], layer="row_buffers")
    crs = seg.crs
    change = gpd.read_file(C.P["change_polys"], layer="change").to_crs(crs)
    water = gpd.read_file(C.P["waterways"]).to_crs(crs) if C.P["waterways"].exists() else None
    ids = seg["segment_id"].values
    ind = pd.DataFrame({"segment_id": ids, "length_m": seg["length_m"].values})
    print(f"{len(seg)} segments; {len(change)} change polygons")

    def feats(kind):
        return change[change.change_type == kind]

    # ---- A. ROW encroachment: E_i = B_i ∩ L_enc, D_i = A(E_i)/A(B_i) -------------------------------
    for b in C.BUFFERS_M:
        zb = buf[buf.buffer_m == b]
        area_b = zb.set_index("segment_id")["area_m2"].reindex(ids).values
        a = overlap_area(zb, feats("encroachment"), "segment_id").reindex(ids).values
        ind[f"enc_area_m2_{b}"] = a
        ind[f"enc_density_{b}"] = a / area_b
    z100 = buf[buf.buffer_m == max(C.BUFFERS_M)]
    area100 = z100.set_index("segment_id")["area_m2"].reindex(ids).values
    for kind, col in (("clearing", "clear_density_100"), ("built_new", "built_new_density_100"),
                      ("vegloss", "vegloss_density_100"), ("ndvi_loss", "ndvi_loss_frac_100"),
                      ("encroachment_swin", "enc_swin_density_100"), ("ndvi_only", "ndvi_only_density_100")):
        if kind in set(change.change_type):                         # older prediction files lack the new layers
            ind[col] = overlap_area(z100, feats(kind), "segment_id").reindex(ids).values / area100
    enc = feats("encroachment")
    hit = gpd.sjoin(z100[["segment_id", "geometry"]], enc[["geometry"]], predicate="intersects") if len(enc) else None
    ind["n_enc_polys_100"] = (hit.groupby("segment_id").size().reindex(ids).fillna(0).astype(int).values
                              if hit is not None and len(hit) else 0)
    d = (shapely.distance(seg.geometry.values, union_all(list(enc.geometry))) if len(enc)
         else np.full(len(seg), C.CORRIDOR_HALF_WIDTH_M))
    ind["enc_min_dist_m"] = np.minimum(d, C.CORRIDOR_HALF_WIDTH_M)

    # ---- B. land-cover composition + E. coverage (Swin class map at T2, 100 m buffer) -------------
    cat = zstats(z100.set_index("segment_id").loc[ids].geometry, C.P["class_T2"],
                 categorical=True, nodata=C.IGNORE, all_touched=False)
    with rasterio.open(C.P["class_T2"]) as src:
        pix_area = abs(src.transform.a * src.transform.e)
    for name, col in (("built_up", "built_frac_100"), ("cropland", "cropland_frac_100"),
                      ("tree_cover", "tree_frac_100"), ("shrub_grass", "shrub_frac_100"), ("bare_cleared", "bare_frac_100"),
                      ("water", "water_frac_100")):
        ind[col] = [(c.get(CLS[name], 0) / sum(c.values())) if c else np.nan for c in cat]
    if C.P["valid_both"].exists():      # observed at BOTH dates, share of the 100 m buffer (re-run script 05 if missing)
        vb = zstats(z100.set_index("segment_id").loc[ids].geometry, C.P["valid_both"], stats=["mean"],
                    nodata=255, all_touched=False)
        ind["obs_valid_frac"] = np.clip([0.0 if d["mean"] is None else d["mean"] for d in vb], 0, 1)
    else:
        print("  ! valid_both.tif missing -> coverage from the T2 class map only (re-run script 05)")
        ind["obs_valid_frac"] = np.clip([sum(c.values()) * pix_area / a if c else 0.0
                                         for c, a in zip(cat, area100)], 0, 1)
    ind["low_coverage"] = ind["obs_valid_frac"] < C.MIN_OBS_COVERAGE

    # ---- NDVI context (model-free) ------------------------------------------------------------------
    nd = zstats(z100.set_index("segment_id").loc[ids].geometry, C.PRED / "dndvi.tif",
                stats=["mean"], all_touched=False)
    ind["dndvi_mean_100"] = [d["mean"] for d in nd]

    # ---- C + D. terrain and hydrology --------------------------------------------------------------
    zones = z100.set_index("segment_id").loc[ids].reset_index()
    ind = terrain_hydro(zones, seg.geometry.values, water, "segment_id", ind)

    # ---- coverage rule: low-coverage segments are UNKNOWN for every satellite-derived indicator -------------
    sat_cols = [c for c in ind.columns if c.startswith(("enc_area_m2_", "enc_density_", "enc_swin_density_"))
                or c in ("clear_density_100", "built_new_density_100", "vegloss_density_100", "ndvi_loss_frac_100",
                         "ndvi_only_density_100", "n_enc_polys_100", "enc_min_dist_m", "dndvi_mean_100")
                or c.endswith("_frac_100") and c not in ("flood_zone_frac_100", "obs_valid_frac")]
    ind["satellite_masked"] = False
    if C.MASK_LOW_COVERAGE and ind["low_coverage"].any():
        low = ind["low_coverage"].values
        ind[sat_cols] = ind[sat_cols].astype("float64")
        ind.loc[low, sat_cols] = np.nan
        ind.loc[low, "satellite_masked"] = True

    # ---- F. normalise (0..1, risk direction aligned) -------------------------------------------------
    for col, sign in C.INDICATOR_DIRECTION.items():
        if col in ind:
            n = minmax(ind[col].astype(float))
            ind[col + "_norm"] = n if sign > 0 else 1.0 - n

    out = seg[["segment_id", "geometry"]].merge(ind, on="segment_id")
    out.to_file(C.P["indicators_gpkg"], layer="segments", driver="GPKG")
    ind.to_csv(C.P["indicators_csv"], index=False)
    print(f"Saved {C.P['indicators_gpkg']}  and  {C.P['indicators_csv']}")
    print(f"  segments with encroachment inside 100 m: {(ind.enc_density_100 > 0).sum()} / {len(ind)}")
    print(f"  low-coverage segments (< {C.MIN_OBS_COVERAGE:.0%} observed): {int(ind.low_coverage.sum())} -> satellite indicators "
          f"{'set to NaN (unknown, NOT zero)' if C.MASK_LOW_COVERAGE else 'kept (MASK_LOW_COVERAGE=False)'}")

    # ---- Meso-Site tier (optional facilities) ---------------------------------------------------------
    if C.FACILITIES_PATH:
        fac = gpd.read_file(C.FACILITIES_PATH).to_crs(crs).reset_index(drop=True)
        if "site_id" not in fac:
            fac["site_id"] = [f"SITE{i + 1:03d}" for i in range(len(fac))]
        fz = fac[["site_id", "geometry"]].copy()
        fz["geometry"] = fac.geometry.buffer(100)           # facility + 100 m surroundings
        fi = pd.DataFrame({"site_id": fz.site_id.values})
        fi["threat_density_100m"] = (overlap_area(fz, feats("encroachment"), "site_id").values
                                     / fz.geometry.area.values)
        fi = terrain_hydro(fz, fac.geometry.values, water, "site_id", fi)
        fac[["site_id", "geometry"]].merge(fi, on="site_id").to_file(
            C.P["facility_gpkg"], layer="facilities", driver="GPKG")
        print(f"Saved facility indicators for {len(fac)} sites -> {C.P['facility_gpkg']}")


if __name__ == "__main__":
    main()
