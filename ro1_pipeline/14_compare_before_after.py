"""
14 - Generate before-and-after metrics comparison and RO1-RO3 target-achievement table.

    python 14_compare_before_after.py --before work_demo --after work_demo_v2
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def load_json(p):
    return json.loads(p.read_text()) if p.exists() else None


def load_csv(p):
    return pd.read_csv(p) if p.exists() else None


def extract(work_dir: Path):
    m = {}
    sw = load_json(work_dir / "models" / "metrics.json")
    ca = load_json(work_dir / "predictions" / "change_agreement.json")
    um = load_json(work_dir / "models" / "uav_metrics.json")
    pe = load_csv(work_dir / "outputs" / "physical_error.csv")
    mc = load_csv(work_dir / "outputs" / "model_comparison.csv")
    ab = load_csv(work_dir / "outputs" / "ablation_table.csv")
    ar = load_csv(work_dir / "outputs" / "asset_records.csv")
    us = load_csv(work_dir / "outputs" / "uav_segment_defects.csv")
    ti = load_csv(work_dir / "tiles" / "tile_index.csv")

    if ti is not None:
        m["ro1_tiles_total"] = int(len(ti))
        m["ro1_tiles_split"] = ti.groupby("split").size().to_dict()
    if sw and "test" in sw:
        m["ro1_test_mIoU"] = round(sw["test"]["mIoU"], 4)
        m["ro1_test_pixel_acc"] = round(sw["test"]["pixel_accuracy"], 4)
        m["ro1_all_classes_in_test"] = all(v["support_px"] > 0 for v in sw["test"]["per_class"].values())
        for c, v in sw["test"]["per_class"].items():
            m[f"ro1_test_{c}_IoU"] = v["IoU"]
            m[f"ro1_test_{c}_recall"] = v["recall"]
    if ca:
        m["ro1_change_jaccard"] = ca["jaccard"]
    if um and "test" in um:
        m["ro2_uav_tiles_total"] = int(sum(um["tiles"].values()))
        m["ro2_uav_tiles_test"] = int(um["tiles"].get("test", 0))
        m["ro2_test_mIoU_defects"] = round(um["test"]["mIoU_defects"], 4) if um["test"]["mIoU_defects"] is not None else None
        m["ro2_test_mIoU_all"] = round(um["test"]["mIoU"], 4)
        for c, v in um["test"]["per_class"].items():
            m[f"ro2_test_{c}_IoU"] = v["IoU"]
    if us is not None:
        m["ro2_segments_inspected"] = int(us["uav_inspected"].sum())
        m["ro2_segments_total"] = int(len(us))
        m["ro2_uav_coverage_%"] = round(100.0 * us["uav_inspected"].mean(), 1)
    if pe is not None:
        sub = pe[pe["scope"] == "tile / test"]
        for _, r in sub.iterrows():
            v = r["variable"]
            m[f"ro2_{v}_MAE"] = r["MAE"]
            m[f"ro2_{v}_bias"] = r["bias"]
            m[f"ro2_{v}_rel_err_%"] = r["rel_error_%"]
            if "median_rel_error_%" in r:
                m[f"ro2_{v}_med_rel_err_%"] = r["median_rel_error_%"]
    if ar is not None:
        m["ro3_assets"] = int(len(ar))
        m["ro3_failure_events"] = int(ar["failure_event"].sum())
        m["ro3_failure_rate_%"] = round(100.0 * ar["failure_event"].mean(), 2)
        seg_sev = ar.groupby("segment_id")["independent_severity"].first()
        m["ro3_segments"] = int(len(seg_sev))
        m["ro3_high_severity_segments"] = int((seg_sev == 2).sum())
    if mc is not None:
        ml = mc[mc["model"] != "weibull_age_only"]
        wb = mc[mc["model"] == "weibull_age_only"]
        if len(ml):
            best = ml.sort_values("ROC_AUC", ascending=False).iloc[0]
            m["ro3_best_model"] = best["model"]
            m["ro3_best_ROC_AUC"] = round(float(best["ROC_AUC"]), 4)
            m["ro3_best_Brier"] = round(float(best["Brier"]), 4)
        if len(wb):
            m["ro3_weibull_ROC_AUC"] = round(float(wb.iloc[0]["ROC_AUC"]), 4)
            m["ro3_weibull_Brier"] = round(float(wb.iloc[0]["Brier"]), 4)
    if ab is not None:
        sub = ab[ab["subset"] == "all segments"]
        for _, r in sub.iterrows():
            m[f"ro3_ablation_{r['variant']}_auc"] = r["auc_high"]
            m[f"ro3_ablation_{r['variant']}_cap20"] = r["capture@20%"]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="work_demo")
    ap.add_argument("--after", default="work_demo_v2")
    args = ap.parse_args()

    b = extract(Path(args.before))
    a = extract(Path(args.after))

    print("=" * 88)
    print("BEFORE-AND-AFTER SIMULATION REPORT   [ALL DATA REMAIN SYNTHETIC / SIMULATED]")
    print(f"Before dir: {args.before}  |  After dir: {args.after}")
    print("=" * 88)

    keys = sorted(set(b.keys()) | set(a.keys()))
    comp = pd.DataFrame([{"metric": k, "before": b.get(k, "N/A"), "after": a.get(k, "N/A")} for k in keys])
    print("\n1. ALL METRICS (BEFORE vs AFTER):")
    print(comp.to_string(index=False))

    def fmt(val):
        return "N/A" if val is None else str(val)

    def met(cond):
        return "Yes" if cond else "No"

    rows = [
        ("RO1", "Satellite tiles >= 60 (40/10/10)",
         f"{a.get('ro1_tiles_total')} ({a.get('ro1_tiles_split')})",
         met((a.get("ro1_tiles_total") or 0) >= 60)),
        ("RO1", "Test mIoU >= 0.60 with all 6 classes in test",
         f"mIoU={fmt(a.get('ro1_test_mIoU'))}, all_6={a.get('ro1_all_classes_in_test')}",
         met((a.get("ro1_test_mIoU") or 0) >= 0.60 and bool(a.get("ro1_all_classes_in_test")))),
        ("RO1", "Seg-vs-NDVI change Jaccard >= 0.50",
         fmt(a.get("ro1_change_jaccard")),
         met((a.get("ro1_change_jaccard") or 0) >= 0.50)),
        ("RO2", "UAV tiles >= 120, >= 20 test, 70-80% segments",
         f"{a.get('ro2_uav_tiles_total')} tiles ({a.get('ro2_uav_tiles_test')} test), {a.get('ro2_segments_inspected')}/{a.get('ro2_segments_total')} segs ({a.get('ro2_uav_coverage_%')}%)",
         met((a.get("ro2_uav_tiles_total") or 0) >= 120 and (a.get("ro2_uav_tiles_test") or 0) >= 20
             and 70.0 <= (a.get("ro2_uav_coverage_%") or 0) <= 80.0)),
        ("RO2", "Defect-only test mIoU >= 0.70",
         fmt(a.get("ro2_test_mIoU_defects")),
         met((a.get("ro2_test_mIoU_defects") or 0) >= 0.70)),
        ("RO2", "Area bias reduced (|bias| < MAE)",
         f"corr bias={a.get('ro2_corrosion_area_cm2_bias')} vs MAE={a.get('ro2_corrosion_area_cm2_MAE')}; "
         f"coat bias={a.get('ro2_coating_loss_area_cm2_bias')} vs MAE={a.get('ro2_coating_loss_area_cm2_MAE')}",
         met(abs(a.get("ro2_corrosion_area_cm2_bias") or 999) < (a.get("ro2_corrosion_area_cm2_MAE") or 0)
             and abs(a.get("ro2_coating_loss_area_cm2_bias") or 999) < (a.get("ro2_coating_loss_area_cm2_MAE") or 0))),
        ("RO3", "Assets >= 1,500 at 12-15% failure rate",
         f"{a.get('ro3_assets')} assets, {a.get('ro3_failure_events')} events ({a.get('ro3_failure_rate_%')}%)",
         met((a.get("ro3_assets") or 0) >= 1500 and 12.0 <= (a.get("ro3_failure_rate_%") or 0) <= 15.0)),
        ("RO3", "Best model ROC AUC >= 0.75",
         f"{a.get('ro3_best_model')}: {fmt(a.get('ro3_best_ROC_AUC'))}",
         met((a.get("ro3_best_ROC_AUC") or 0) >= 0.75)),
        ("RO3", "Best model Brier < age-only Weibull Brier",
         f"{fmt(a.get('ro3_best_Brier'))} vs Weibull {fmt(a.get('ro3_weibull_Brier'))}",
         met((a.get("ro3_best_Brier") or 1.0) < (a.get("ro3_weibull_Brier") or 0.0))),
        ("RO3", "31 segments with >= 10 high-severity labels",
         f"{a.get('ro3_segments')} segments, {a.get('ro3_high_severity_segments')} high-severity",
         met((a.get("ro3_segments") == 31) and (a.get("ro3_high_severity_segments") or 0) >= 10)),
    ]
    summary = pd.DataFrame(rows, columns=["Objective", "Target", "Achieved", "Met?"])
    print("\n2. TARGET ACHIEVEMENT TABLE:")
    print(summary.to_string(index=False))

    out_dir = Path(args.after) / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out_dir / "before_after_metrics.csv", index=False)
    summary.to_csv(out_dir / "target_achievement_table.csv", index=False)
    print(f"\nSaved {out_dir / 'before_after_metrics.csv'} and {out_dir / 'target_achievement_table.csv'}")


if __name__ == "__main__":
    main()
