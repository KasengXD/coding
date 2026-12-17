"""
uploader/ui.py - the "Upload imagery" tab of the Streamlit dashboard (13_streamlit_dashboard.py).

Flow:  read the instructions -> upload -> automatic checks + conversion (staging) -> review -> Install (backup first).
Nothing in the pipeline folders changes until the Install button is pressed.
"""
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

import config as C
import ro2_utils as U
from uploader import install as I
from uploader import specs
from uploader import uav as V
from uploader.context import ProjectNotReady, load_context

ICON = {"error": "ERROR", "warning": "WARNING", "info": "NOTE"}
_V = tuple(int(x) for x in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _V >= (1, 49) else {"use_container_width": True}      # works on old + new Streamlit


def _save(uploaded, folder, prefix=""):
    """Stream an uploaded file to disk (raw copy) and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{prefix}{Path(uploaded.name).name}"
    with open(p, "wb") as f:
        f.write(uploaded.getbuffer())
    return p


def _show_issues(issues):
    if not issues:
        st.success("No problems found.")
    for i in issues:
        {"error": st.error, "warning": st.warning}.get(i["level"], st.info)(f"{ICON[i['level']]}: {i['text']}")


def _tile_preview(path):
    import numpy as np
    import rasterio
    from PIL import Image
    with rasterio.open(path) as ds:
        a = ds.read([1, 2, 3]).transpose(1, 2, 0)
    buf = io.BytesIO()
    Image.fromarray(np.asarray(a, dtype="uint8")).save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------- A. satellite
def _satellite(ctx):
    st.markdown("Upload **two** GeoTIFFs of the corridor: the **baseline (older)** and the **recent (newer)** image.")
    mode = st.radio("How do you want to provide the files?", ["Upload files here", "Use files on this computer (best for very large files)"],
                    key="sat_mode", horizontal=True)
    c1, c2 = st.columns(2)
    if mode.startswith("Upload"):
        f1 = c1.file_uploader("Baseline image (older date), GeoTIFF", type=["tif", "tiff"], key="sat_t1")
        f2 = c2.file_uploader("Recent image (newer date), GeoTIFF", type=["tif", "tiff"], key="sat_t2")
    else:
        f1 = c1.text_input("Full path of the baseline GeoTIFF", key="sat_p1", placeholder=r"D:\imagery\s2_2021.tif")
        f2 = c2.text_input("Full path of the recent GeoTIFF", key="sat_p2", placeholder=r"D:\imagery\s2_2025.tif")
    o1, o2 = st.columns(2)
    order = o1.selectbox("Band order in your files", list(specs.BAND_ORDERS), key="sat_order")
    scale = o2.selectbox("Pixel values in your files", list(specs.VALUE_SCALES), key="sat_scale",
                         format_func=lambda k: specs.VALUE_SCALES[k])
    d1, d2 = st.columns(2)
    date1 = d1.text_input("Baseline date or period (optional note)", key="sat_d1", placeholder="2021")
    date2 = d2.text_input("Recent date or period (optional note)", key="sat_d2", placeholder="2025")

    if st.button("Check and prepare images", key="sat_go", type="primary"):
        if not f1 or not f2:
            st.error("Provide both the baseline and the recent image.")
        else:
            with st.spinner("Checking, reprojecting and converting (large files can take a minute) ..."):
                raw = I.RAW / "satellite"
                p1 = _save(f1, raw, "T1_") if mode.startswith("Upload") else Path(f1.strip().strip('"'))
                p2 = _save(f2, raw, "T2_") if mode.startswith("Upload") else Path(f2.strip().strip('"'))
                missing = [p for p in (p1, p2) if not Path(p).exists()]
                if missing:
                    st.error(f"File not found: {missing[0]}")
                else:
                    st.session_state["upl_sat_report"] = I.stage_satellite(
                        ctx, p1, p2, specs.BAND_ORDERS[order], scale, {"T1": date1, "T2": date2})
    rep = st.session_state.get("upl_sat_report")
    if not rep:
        return
    st.markdown("##### Result of the checks")
    for tag, label in (("T1", "Baseline image"), ("T2", "Recent image")):
        e = rep["images"][tag]
        with st.container(border=True):
            st.markdown(f"**{label}**: `{e['file']}`")
            info, stats = e.get("info", {}), e.get("stats", {})
            m = st.columns(5)
            m[0].metric("Bands", info.get("bands", "-"))
            m[1].metric("Data type", info.get("dtype", "-"))
            m[2].metric("CRS", (info.get("crs") or "-").replace("EPSG:", "EPSG "))
            m[3].metric("Pixel size (m)", info.get("native_res_m", "-"))
            m[4].metric("Corridor covered", f"{stats['valid_frac_corridor']:.0%}" if stats else "-")
            _show_issues(e["issues"])
            if (I.STAGE_SAT / f"s2_{tag}.tif").exists():
                from uploader import satellite as S
                st.image(S.thumbnail_png(I.STAGE_SAT / f"s2_{tag}.tif"), caption="Preview of the converted image (corridor grid, 10 m)", width=420)
    if rep.get("pair"):
        st.markdown(f"**Both dates together:** {rep['pair']['both_valid_share']:.0%} of the valid corridor pixels are shared.")
        _show_issues(rep["pair"]["issues"])
    if not rep["ok"]:
        st.error("Not installable yet: fix the errors above and run the check again.")
        return
    st.success("Both images passed the checks and were converted to the project grid (4 bands, 10 m, corridor only).")
    _install_box("sat", "satellite imagery",
                 "Installing REPLACES the current baseline and recent composites (`s2_T1.tif`, `s2_T2.tif`). The old files are copied to a backup folder first.",
                 I.install_satellite, "satellite")


# ----------------------------------------------------------------------------- B. UAV
def _uav(ctx):
    st.markdown("Upload close-up images of the pipe (one or many). Large images are cut into "
                f"{C.UAV_TILE_PX} x {C.UAV_TILE_PX} pixel tiles.")
    files = st.file_uploader("UAV images (GeoTIFF, JPEG or PNG)", type=[e.lstrip(".") for e in specs.UAV_GEO_EXTS + specs.UAV_PLAIN_EXTS],
                             accept_multiple_files=True, key="uav_files")
    if not files:
        return
    cache = st.session_state.setdefault("upl_uav_cache", {})
    rows, paths = [], {}
    for f in files:
        key = (f.name, f.size)
        if key not in cache:
            p = _save(f, I.RAW / "uav")
            cache[key] = (str(p), V.inspect_uav(p, ctx))
        p, ins = cache[key]
        paths[f.name] = p
        rows.append({"file": f.name, "usable": ins["ok"], "georeferenced": ins["georef"],
                     "gsd_cm": round(ins["gsd_m"] * 100, 3) if ins["gsd_m"] else None,
                     "segment": V.AUTO if ins["georef"] else None,
                     "size_px": f"{ins['info'].get('width', 0)} x {ins['info'].get('height', 0)}", "tiles": ins["n_tiles"],
                     "notes": " | ".join(f"{ICON[i['level']]}: {i['text']}" for i in ins["issues"] if i["level"] != "info") or "ok"})
    df = pd.DataFrame(rows)
    st.markdown("Check the table. **Georeferenced GeoTIFFs** are linked to segments automatically. For **JPEG/PNG** (or any file without "
                "georeferencing) choose the **segment** and type the **ground resolution (cm/pixel)** in the two editable columns.")
    edited = st.data_editor(
        df, key="uav_table", hide_index=True, **STRETCH,
        disabled=["file", "usable", "georeferenced", "size_px", "tiles", "notes"],
        column_config={"gsd_cm": st.column_config.NumberColumn("gsd_cm (cm/px)", min_value=0.05, max_value=100.0, step=0.01),
                       "segment": st.column_config.SelectboxColumn("segment", options=[V.AUTO] + list(ctx.seg.segment_id))})
    if st.button("Cut and prepare tiles", key="uav_go", type="primary"):
        items, problems = [], []
        for _, r in edited.iterrows():
            if not r["usable"]:
                problems.append(f"{r['file']}: skipped (not usable, see notes)")
                continue
            seg = r["segment"] if isinstance(r["segment"], str) and r["segment"] else V.AUTO      # empty cell may arrive as NaN
            items.append({"path": paths[r["file"]], "segment": seg,
                          "gsd_m": (r["gsd_cm"] / 100.0) if pd.notna(r["gsd_cm"]) else None})
        for p in problems:
            st.warning(p)
        if items:
            try:
                with st.spinner("Cutting tiles ..."):
                    rows_, summ = I.stage_uav(ctx, items)
                st.session_state["upl_uav_summary"] = summ
            except ValueError as ex:
                st.error(str(ex))
                st.session_state.pop("upl_uav_summary", None)
    summ = st.session_state.get("upl_uav_summary")
    if not summ:
        return
    m = st.columns(4)
    m[0].metric("Tiles prepared", summ["n_tiles"])
    m[1].metric("Segments covered", summ["n_segments"])
    m[2].metric("Skipped: empty/black", summ["skipped_empty"])
    m[3].metric("Skipped: too far from the pipeline", summ["skipped_unassigned"])
    if summ["n_tiles"] == 0:
        st.error("No tile could be prepared. Check the location (segment assignment) and the image content.")
        return
    idx = pd.read_csv(I.STAGE_UAV / "uav_upload_index.csv")
    st.dataframe(idx[["tile_id", "segment_id", "gsd_m", "original_file"]], hide_index=True, **STRETCH)
    st.image([_tile_preview(I.STAGE_UAV / "tiles" / f"{t}_img.tif") for t in idx.tile_id[:6]], caption=list(idx.tile_id[:6]), width=150)
    st.info("These tiles have no ground-truth mask, so they are only PREDICTED (never used for training or scored). "
            "Segments that receive tiles change from 'not inspected' to 'inspected' after script 09 is re-run.")
    _install_box("uav", "UAV tiles",
                 "Installing ADDS the tiles to the UAV tile folder and index (the old index is backed up first).",
                 I.install_uav, "uav")


# ----------------------------------------------------------------------------- shared install box
def _install_box(prefix, noun, warning_text, fn, kind):
    st.markdown(f"##### Install the {noun} into the pipeline")
    st.warning(warning_text)
    demo = U.is_simulated()
    allow = True
    if demo:
        allow = st.checkbox("This is a DEMO work folder: I only want to test the upload (not for real results)", key=f"{prefix}_demo_ok")
    ok = st.checkbox(f"I understand; install the {noun}", key=f"{prefix}_confirm")
    if st.button(f"Install {noun}", key=f"{prefix}_install", disabled=not (ok and allow)):
        try:
            d = fn(allow_demo=demo and allow)
            st.success(f"Installed. A backup of anything replaced is in `{d['backup_dir']}`.")
            st.markdown("**Now run these commands in the project folder** (they use the installed files):")
            st.code("\n".join(I.next_steps(kind)), language="powershell")
            if kind == "satellite":
                st.caption("The Swin model is not retrained: it keeps the training done on the earlier imagery. If your new imagery is "
                           "from a different sensor or area, expect a domain shift and re-train (scripts 02-04) before trusting the maps.")
        except I.InstallBlocked as ex:
            st.error(str(ex))


# ----------------------------------------------------------------------------- tab
def render_upload_tab():
    st.subheader("Upload your own imagery")
    st.caption("Add your own satellite or UAV imagery. Files are checked and converted automatically; **nothing in the pipeline changes "
               "until you press Install**, and replaced files are backed up first.")
    try:
        ctx = load_context()
    except ProjectNotReady as ex:
        st.error(str(ex))
        return
    if U.is_simulated():
        st.warning(U.SIM_TAG + ": this work folder is a demo folder. Uploading is allowed for testing, but installing real imagery here "
                   "needs an extra confirmation, because real and simulated data must not be mixed.")
    with st.expander("Which files can I upload?  (required file types - read this first)", expanded=True):
        st.markdown(specs.instructions_markdown(C.UAV_TILE_PX, C.UAV_GSD_M * 100, ctx.epsg, ctx.corridor.bounds))
    t_sat, t_uav, t_hist = st.tabs(["A. Satellite imagery", "B. UAV imagery", "Installed uploads"])
    with t_sat:
        _satellite(ctx)
    with t_uav:
        _uav(ctx)
    with t_hist:
        h = I.install_history()
        if h.empty:
            st.info("Nothing has been installed from uploads yet.")
        else:
            st.dataframe(h.iloc[::-1], hide_index=True, **STRETCH)
        st.caption(f"Staging and backups are in `{I.UPLOADS}`.")
