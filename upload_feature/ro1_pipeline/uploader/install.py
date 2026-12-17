"""
uploader/install.py - stage uploaded imagery, then (only on request) install it into the pipeline folders.

    <work>/uploads/staging/satellite/{s2_T1.tif, s2_T2.tif, manifest.json}     converted, validated
    <work>/uploads/staging/uav/{tiles/*_img.tif, uav_upload_index.csv, manifest.json}
    <work>/uploads/backup/<timestamp>/...     copies of every file an install replaced
    <work>/uploads/install_log.csv            one row per install

Staging never touches pipeline files. Installing (a) refuses blocking errors, (b) backs up what it replaces,
(c) refuses a demo/simulated work folder unless explicitly allowed, because real imagery mixed into simulated
results would be labelled wrongly.
"""
import csv
import json
import shutil
import time
from pathlib import Path

import pandas as pd

import config as C
import ro2_utils as U
from uploader import satellite as S
from uploader import uav as V

UPLOADS = C.WORK / "uploads"
STAGE_SAT, STAGE_UAV = UPLOADS / "staging" / "satellite", UPLOADS / "staging" / "uav"
RAW = UPLOADS / "raw"
INDEX_COLS = ["tile_id", "segment_id", "tile_k", "x_center", "y_center", "gsd_m", "tile_px", "has_mask", "source", "original_file"]


class InstallBlocked(RuntimeError):
    pass


def _json_safe(o):
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items() if k != "valid_mask_corridor"}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    return o.item() if hasattr(o, "item") else o


# ----------------------------------------------------------------------------- satellite
def stage_satellite(ctx, t1_path, t2_path, perm, scale_kind, dates=None):
    """Validate + convert both dates onto the project grid -> staging. Returns a report dict (never raises for bad data)."""
    STAGE_SAT.mkdir(parents=True, exist_ok=True)
    rep = {"images": {}, "pair": {}, "ok": False, "scale_kind": scale_kind, "band_perm": list(perm),
           "dates": dates or {}, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    valid = {}
    for tag, path in (("T1", t1_path), ("T2", t2_path)):
        ins = S.inspect_satellite(path, ctx)
        entry = {"file": Path(path).name, "info": ins["info"], "issues": list(ins["issues"])}
        if ins["ok"]:
            try:
                st = S.conform_satellite(path, ctx, perm, scale_kind, STAGE_SAT / f"s2_{tag}.tif")
                valid[tag] = st.pop("valid_mask_corridor")
                entry["issues"] += st.pop("issues")
                entry["stats"] = st
            except Exception as ex:                                             # noqa: BLE001
                entry["issues"].append(S.issue("error", f"Conversion failed: {type(ex).__name__}: {str(ex)[:120]}"))
        rep["images"][tag] = entry
    if len(valid) == 2:
        pair = S.check_pair(valid["T1"], valid["T2"])
        rep["pair"] = {"both_valid_share": pair["both_valid_share"], "issues": pair["issues"]}
    all_issues = [i for e in rep["images"].values() for i in e["issues"]] + rep["pair"].get("issues", [])
    rep["ok"] = len(valid) == 2 and not any(i["level"] == "error" for i in all_issues)
    (STAGE_SAT / "manifest.json").write_text(json.dumps(_json_safe(rep), indent=2))
    if not rep["ok"]:                                                           # never leave half-valid staged rasters
        for tag in ("T1", "T2"):
            (STAGE_SAT / f"s2_{tag}.tif").unlink(missing_ok=True)
    return rep


def staged_satellite_ok():
    m = STAGE_SAT / "manifest.json"
    return m.exists() and json.loads(m.read_text()).get("ok") and (STAGE_SAT / "s2_T1.tif").exists() and (STAGE_SAT / "s2_T2.tif").exists()


# ----------------------------------------------------------------------------- UAV
def stage_uav(ctx, items, batch=None):
    """items: [{path, segment, gsd_m}] -> rows, summary (tiles written to staging)."""
    tiles = STAGE_UAV / "tiles"
    shutil.rmtree(STAGE_UAV, ignore_errors=True)
    tiles.mkdir(parents=True, exist_ok=True)
    rows, summary = V.prepare_tiles(items, ctx, tiles, batch=batch)
    pd.DataFrame(rows, columns=INDEX_COLS).to_csv(STAGE_UAV / "uav_upload_index.csv", index=False)
    (STAGE_UAV / "manifest.json").write_text(json.dumps({**summary, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                         "files": [Path(i["path"]).name for i in items]}, indent=2))
    return rows, summary


def staged_uav_n():
    f = STAGE_UAV / "uav_upload_index.csv"
    return len(pd.read_csv(f)) if f.exists() else 0


# ----------------------------------------------------------------------------- install
def _guard(allow_demo):
    if U.is_simulated() and not allow_demo:
        raise InstallBlocked("This work folder is a DEMO (simulated) folder. Installing real imagery here would mix real and "
                             "simulated data under a 'simulated' label. Set RO1_WORK_DIR to your real work folder, or tick the "
                             "override if you are only testing.")


def _log(kind, detail):
    f = UPLOADS / "install_log.csv"
    UPLOADS.mkdir(parents=True, exist_ok=True)
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp", "kind", "detail"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), kind, json.dumps(detail)])


def _backup(paths, stamp):
    out = UPLOADS / "backup" / stamp
    saved = []
    for p in paths:
        p = Path(p)
        if p.exists():
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out / p.name)
            saved.append(p.name)
    return str(out), saved


def install_satellite(allow_demo=False):
    _guard(allow_demo)
    if not staged_satellite_ok():
        raise InstallBlocked("No valid staged satellite pair. Run 'Check and prepare images' first and fix any errors.")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bdir, saved = _backup([C.P["s2_T1"], C.P["s2_T2"]], stamp)
    for tag in ("T1", "T2"):
        shutil.copy2(STAGE_SAT / f"s2_{tag}.tif", C.P[f"s2_{tag}"])
    detail = {"installed": ["s2_T1.tif", "s2_T2.tif"], "backup_dir": bdir, "backed_up": saved}
    _log("satellite", detail)
    return detail


def install_uav(allow_demo=False):
    _guard(allow_demo)
    f = STAGE_UAV / "uav_upload_index.csv"
    if not f.exists() or staged_uav_n() == 0:
        raise InstallBlocked("No staged UAV tiles. Run 'Cut and prepare tiles' first.")
    new = pd.read_csv(f)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bdir, saved = _backup([C.P["uav_index"]], stamp)
    C.UAV_TILES.mkdir(parents=True, exist_ok=True)
    existing_ids = set()
    if C.P["uav_index"].exists():
        old = pd.read_csv(C.P["uav_index"])
        existing_ids = set(old.tile_id)
        if "has_mask" not in old:
            old["has_mask"] = [(C.UAV_TILES / f"{t}_mask.tif").exists() for t in old.tile_id]
        if "source" not in old:
            old["source"] = "generated"
        if "original_file" not in old:
            old["original_file"] = ""
    else:
        old = pd.DataFrame(columns=INDEX_COLS)
    clash = existing_ids & set(new.tile_id)
    if clash:
        raise InstallBlocked(f"{len(clash)} tile id(s) already exist (e.g. {sorted(clash)[0]}); prepare the tiles again.")
    for t in new.tile_id:
        shutil.copy2(STAGE_UAV / "tiles" / f"{t}_img.tif", C.UAV_TILES / f"{t}_img.tif")
    pd.concat([old, new], ignore_index=True).to_csv(C.P["uav_index"], index=False)
    detail = {"n_tiles": len(new), "segments": sorted(new.segment_id.unique()), "backup_dir": bdir, "backed_up": saved}
    _log("uav", detail)
    return detail


def next_steps(kind):
    if kind == "satellite":
        return ["python 05_infer_and_change.py", "python 06_gis_indicators.py", "python 07_summary_outputs.py",
                "python 10_predictive_and_reliability.py", "python 11_ahp_wlc_risk_integration.py",
                "python 12_ro3_evaluation_and_ablation.py"]
    return ["python 09_train_and_infer_segformer.py --skip-train", "python 11_ahp_wlc_risk_integration.py",
            "python 12_ro3_evaluation_and_ablation.py"]


def install_history():
    f = UPLOADS / "install_log.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["timestamp", "kind", "detail"])
