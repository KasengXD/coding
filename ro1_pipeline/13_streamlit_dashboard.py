"""
13 - RO2 interactive decision-support demonstrator (Streamlit).

    PowerShell:  $env:RO1_WORK_DIR="work_demo"; streamlit run 13_streamlit_dashboard.py
    bash:        RO1_WORK_DIR=work_demo streamlit run 13_streamlit_dashboard.py

Reads work/outputs/final_segment_risk.gpkg (script 11). Move the AHP weight sliders and R_s, the risk tier and
the inspection ranking are recomputed live. Filter by tier or UAV-inspected status, look at the map, export CSV.
A second tab, "Research Assistant" (assistant/ package), answers method and segment questions (read-only).
A third tab, "Upload imagery" (uploader/ package), lets you add your own satellite or UAV imagery (checked first, installed only on request).
Segments the UAV did not fly are NOT treated as defect-free: they are scored on the remaining pillars
(or with the mean of flown segments) and show a lower `evidence_weight`.
"""
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
if not os.environ.get("RO1_WORK_DIR"):
    _here = Path(__file__).resolve().parent
    if (_here / "work" / "outputs" / "final_segment_risk.gpkg").exists():
        os.environ["RO1_WORK_DIR"] = str(_here / "work")
    elif (_here / "work_demo" / "outputs" / "final_segment_risk.gpkg").exists():
        os.environ["RO1_WORK_DIR"] = str(_here / "work_demo")

import json

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

import config as C
import ro2_utils as U

st.set_page_config(page_title="Pipeline risk decision support", layout="wide")
_V = tuple(int(x) for x in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _V >= (1, 49) else {"use_container_width": True}   # works on old + new Streamlit
PILLARS = {"E": ("E_s", "Environmental & ROW exposure"), "D": ("D_s", "UAV asset defect condition"),
           "T": ("T_s", "Terrain instability"), "H": ("H_s", "Hydrology & flood hazard"),
           "P": ("P_s", "Predictive failure probability (optional)")}


@st.cache_data(show_spinner=False)
def load(path, mtime):
    g = gpd.read_file(path, layer="segments")
    return g.to_crs(4326)


def default_weights():
    p = C.P["ahp_json"]
    if p.exists():
        j = json.loads(p.read_text())
        return j["ahp4"]["weights"], j["ahp5"]["weights"]
    return U.ahp(C.AHP_MATRIX_4, C.AHP_NAMES_4)["weights"], U.ahp(C.AHP_MATRIX_5, C.AHP_NAMES_5)["weights"]


# ----------------------------------------------------------------------------- sidebar
st.title("Multi-tier pipeline risk - decision support")
tab_dash, tab_assist, tab_upload = st.tabs(["Risk dashboard", "Research Assistant", "Upload imagery"])
with tab_assist:      # rendered FIRST so that a dashboard st.stop() (e.g. missing file) cannot hide it
    from assistant.ui import render_assistant_tab
    render_assistant_tab()
with tab_upload:      # lets the user add their own satellite / UAV imagery (checked, staged, installed on request)
    from uploader.ui import render_upload_tab
    render_upload_tab()
with tab_dash:        # everything below is the unchanged dashboard (only indented)
    path = st.sidebar.text_input("Risk file (GPKG from script 11)", str(C.P["final_gpkg"]), key="path")
    if not Path(path).exists():
        st.error(f"File not found: {path}\nRun scripts 08-11 first (and set RO1_WORK_DIR to the right folder).")
        st.stop()
    gdf = load(path, os.path.getmtime(path))
    if bool(gdf.get("simulated", pd.Series([False])).iloc[0]) or U.is_simulated():
        st.warning(U.SIM_TAG + " - these numbers test the software; they are NOT thesis results.")

    w4, w5 = default_weights()
    st.sidebar.header("AHP weights")
    use_p = st.sidebar.checkbox("Include predictive P_f pillar", value=False, key="use_p",
                                disabled=not gdf["P_s"].notna().any())
    base = w5 if use_p else w4
    raw = {}
    for k in (["E", "D", "T", "H"] + (["P"] if use_p else [])):
        raw[k] = st.sidebar.slider(f"w_{k.lower()}  {PILLARS[k][1]}", 0, 100, int(round(100 * base[k])), key=f"w_{k.lower()}")
    tot = sum(raw.values())
    if tot == 0:
        st.sidebar.error("At least one weight must be > 0"); st.stop()
    weights = {PILLARS[k][0]: v / tot for k, v in raw.items()}
    st.sidebar.caption("Normalised: " + ", ".join(f"{k}={v / tot:.2f}" for k, v in raw.items()))
    missing = st.sidebar.radio("Segments the UAV did not fly", ["renorm", "prior"], key="missing",
                               format_func=lambda x: {"renorm": "score on available pillars (re-normalised weights)",
                                                      "prior": "assume the average of flown segments"}[x])
    st.sidebar.header("Filters")
    tiers = st.sidebar.multiselect("Risk tier", list(C.RISK_TIER_NAMES), default=list(C.RISK_TIER_NAMES), key="tiers")
    uav_f = st.sidebar.radio("UAV status", ["All", "Inspected", "Not inspected"], key="uav")
    top_n = st.sidebar.slider("Rows in priority table", 5, 50, 10, key="topn")

    # ----------------------------------------------------------------------------- recompute
    pill = gdf[[v[0] for v in PILLARS.values()]].copy()
    R, ev, nused = U.wlc(pill, weights, missing)
    d = gdf.copy()
    d["R_live"] = R.values
    d["tier_live"] = U.classify(R).astype(str).values
    d["evidence_weight"] = ev.values
    d["rank_live"] = R.rank(ascending=False, method="min").values.astype(int)
    d["rank_baseline"] = gdf["rank_R_s"].values.astype(int)
    d["rank_shift"] = d["rank_baseline"] - d["rank_live"]
    d["uav_inspected"] = d["uav_inspected"].astype(bool)

    view = d[d.tier_live.isin(tiers)]
    if uav_f == "Inspected":
        view = view[view.uav_inspected]
    elif uav_f == "Not inspected":
        view = view[~view.uav_inspected]

    # ----------------------------------------------------------------------------- summary
    c = st.columns(6)
    c[0].metric("Segments shown", f"{len(view)} / {len(d)}")
    for i, t in enumerate(C.RISK_TIER_NAMES):
        c[i + 1].metric(t, int((d.tier_live == t).sum()))
    c[5].metric("Not flown by UAV", int((~d.uav_inspected).sum()))

    # ----------------------------------------------------------------------------- map
    import folium
    cmap = matplotlib.colormaps["YlOrRd"]
    ctr = d.geometry.union_all().centroid if hasattr(d.geometry, "union_all") else d.geometry.unary_union.centroid
    m = folium.Map(location=[ctr.y, ctr.x], zoom_start=12, tiles="OpenStreetMap")
    shown = view[["segment_id", "R_live", "tier_live", "uav_inspected", "evidence_weight", "rank_live", "geometry"]].copy()
    shown["R_live"] = shown["R_live"].round(3); shown["evidence_weight"] = shown["evidence_weight"].round(2)
    if len(shown):
        folium.GeoJson(
            shown.to_json(),
            style_function=lambda f: {"color": matplotlib.colors.to_hex(cmap(min(max(f["properties"]["R_live"] or 0, 0), 1))),
                                      "weight": 7, "opacity": 0.95,
                                      "dashArray": None if f["properties"]["uav_inspected"] else "6 8"},
            tooltip=folium.GeoJsonTooltip(fields=["segment_id", "R_live", "tier_live", "uav_inspected", "evidence_weight", "rank_live"],
                                          aliases=["segment", "R_s", "tier", "UAV inspected", "evidence", "rank"])).add_to(m)
        b = shown.total_bounds
        m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    st.caption("Colour = R_s (yellow low -> dark red high). Dashed = segment NOT inspected by the UAV.")
    try:
        from streamlit_folium import st_folium
        st_folium(m, height=430, use_container_width=True, returned_objects=[])
    except ImportError:
        st.info("pip install streamlit-folium for the interactive map. Showing a static view instead.")
        st.map(pd.DataFrame({"lat": shown.geometry.centroid.y, "lon": shown.geometry.centroid.x}))

    # ----------------------------------------------------------------------------- table + export
    st.subheader(f"Top {top_n} inspection priorities")
    cols = ["rank_live", "segment_id", "R_live", "tier_live", "E_s", "D_s", "T_s", "H_s", "P_s", "uav_inspected",
            "evidence_weight", "rank_baseline", "rank_shift"]
    table = view.sort_values("R_live", ascending=False)[cols].head(top_n).round(3)
    st.dataframe(table, hide_index=True, **STRETCH)
    st.caption("rank_shift > 0 : the segment moved UP compared with the AHP baseline weights from script 11.")
    export = view.sort_values("R_live", ascending=False).drop(columns="geometry").copy()
    for k, v in raw.items():
        export[f"w_{k.lower()}"] = v / tot
    export["missing_handling_live"] = missing
    st.download_button("Download filtered table (CSV)", export.to_csv(index=False).encode("utf-8"),
                       file_name="risk_priorities_live.csv", mime="text/csv", key="dl")
