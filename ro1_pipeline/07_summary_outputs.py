"""
STEP 7 - Turn the indicators into thesis-ready evidence for Objective 1.

    python 07_summary_outputs.py

Writes to work/outputs/:
    factor_summary.csv        every risk factor: mean, median, p90, max, % segments non-zero, missing %
    top_segments_<factor>.csv ten most exposed segments for each headline factor
    correlation_heatmap.png   Spearman correlation between normalised factors (redundant factors?)
    map_<factor>.png          static maps of the segments coloured by factor (thesis figures)
    risk_factor_map.html      interactive Folium map (switch layers on/off, click for values)
    model_metrics.txt         Swin mIoU / precision / recall copied from step 4
"""
import json

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from shapely import union_all

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

HEADLINE = ["enc_density_10", "enc_density_50", "enc_density_100", "vegloss_density_100",
            "built_frac_100", "slope_mean_deg", "dist_water_m", "water_occ_mean", "flood_zone_frac_100"]


def main():
    seg = gpd.read_file(C.P["indicators_gpkg"], layer="segments")
    factors = [c for c in C.INDICATOR_DIRECTION if c in seg]
    extra = [c for c in ("elev_mean_m", "relief_m", "water_crossings", "enc_min_dist_m", "n_enc_polys_100",
                         "tree_frac_100", "bare_frac_100", "dndvi_mean_100") if c in seg]

    # ---- factor table ----------------------------------------------------------------------------
    rows = []
    for c in factors + extra:
        v = seg[c].astype(float)
        rows.append(dict(factor=c, mean=v.mean(), median=v.median(), p90=v.quantile(0.9), max=v.max(),
                         pct_nonzero=100 * (v.fillna(0) > 0).mean(), pct_missing=100 * v.isna().mean()))
    tab = pd.DataFrame(rows).round(4)
    tab.to_csv(C.OUT / "factor_summary.csv", index=False)
    print(tab.to_string(index=False))

    for c in [h for h in HEADLINE if h in seg]:
        asc = C.INDICATOR_DIRECTION.get(c, 1) < 0
        top = seg.sort_values(c, ascending=asc).head(10)[["segment_id", c, "obs_valid_frac"]]
        top.to_csv(C.OUT / f"top_segments_{c}.csv", index=False)

    # ---- correlation heatmap (are two factors telling the same story?) ----------------------------
    normc = [c + "_norm" for c in factors if c + "_norm" in seg]
    if len(normc) > 2:
        corr = seg[normc].corr(method="spearman")
        fig, ax = plt.subplots(figsize=(0.55 * len(normc) + 3, 0.5 * len(normc) + 2.5))
        im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(normc)), [c.replace("_norm", "") for c in normc], rotation=90, fontsize=8)
        ax.set_yticks(range(len(normc)), [c.replace("_norm", "") for c in normc], fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman rho")
        ax.set_title("Correlation between normalised exposure factors")
        fig.tight_layout(); fig.savefig(C.OUT / "correlation_heatmap.png", dpi=200); plt.close(fig)

    # ---- static maps -----------------------------------------------------------------------------------
    for c in [h for h in HEADLINE if h in seg]:
        fig, ax = plt.subplots(figsize=(9, 6))
        cmap = "YlOrRd_r" if C.INDICATOR_DIRECTION.get(c, 1) < 0 else "YlOrRd"   # dark = more exposed
        seg.plot(column=c, cmap=cmap, linewidth=3, legend=True, ax=ax, missing_kwds={"color": "lightgrey"},
                 legend_kwds={"label": c, "shrink": 0.7})
        ax.set_title(f"Pipeline segments - {c}"); ax.set_axis_off()
        fig.tight_layout(); fig.savefig(C.OUT / f"map_{c}.png", dpi=200); plt.close(fig)

    # ---- interactive map ----------------------------------------------------------------------------------
    import folium
    ll = seg.to_crs(4326)
    cx, cy = union_all(list(ll.geometry)).centroid.coords[0]
    m = folium.Map(location=[cy, cx], zoom_start=12, tiles="OpenStreetMap")
    tip = ["segment_id", "obs_valid_frac"] + [c for c in HEADLINE if c in ll]
    for c in [h for h in HEADLINE if h in ll][:6]:
        col = ll[c].astype(float)
        lo, hi = col.min(), col.max()
        def style(f, c=c, lo=lo, hi=hi):
            v = f["properties"].get(c)
            t = 0.0 if v is None or hi == lo else (v - lo) / (hi - lo)
            t = 1 - t if C.INDICATOR_DIRECTION.get(c, 1) < 0 else t
            return {"color": matplotlib.colors.to_hex(plt.cm.YlOrRd(t)), "weight": 6}
        folium.GeoJson(ll[["segment_id", "obs_valid_frac", c, "geometry"]].to_json(), name=c, style_function=style,
                       tooltip=folium.GeoJsonTooltip(fields=["segment_id", c, "obs_valid_frac"]),
                       show=(c == "enc_density_100")).add_to(m)
    folium.LayerControl().add_to(m)
    m.save(C.OUT / "risk_factor_map.html")

    # ---- copy model metrics ----------------------------------------------------------------------------------
    if C.P["metrics"].exists():
        mt = json.loads(C.P["metrics"].read_text())
        lines = [f"Swin init: {mt['init']}   epochs: {mt['epochs']}", mt["note"], ""]
        for sp in ("val", "test"):
            if sp in mt:
                lines.append(f"[{sp}] mIoU={mt[sp]['mIoU']:.4f}  pixel acc={mt[sp]['pixel_accuracy']:.4f}")
                for k, v in mt[sp]["per_class"].items():
                    lines.append(f"   {k:13s} IoU={v['IoU']}  precision={v['precision']}  recall={v['recall']}")
        (C.OUT / "model_metrics.txt").write_text("\n".join(lines))
    print("Outputs written to", C.OUT)


if __name__ == "__main__":
    main()
