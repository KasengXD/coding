"""
12 - RO3 evaluation: measurement accuracy, efficiency, ablation, event capture, AHP sensitivity.

    python 12_ro3_evaluation_and_ablation.py
    python 12_ro3_evaluation_and_ablation.py --bootstrap 1000 --perturb 0.15

Evaluations
  A. Physical defect measurement error (SegFormer vs ground-truth masks): MAE, RMSE, bias and relative error
     of corrosion_area_cm2, crack_length_m, coating_loss_area_cm2 - on TEST tiles (primary; the model never saw
     them) and on all tiles / segments (informative only, includes training tiles).
  B. Efficiency: inference seconds per tile, peak memory, parameters, training time (from script 09).
  C. Ablation, 4 variants ranked against the INDEPENDENT field-severity label:
       1 satellite-only exposure (E_s)      2 satellite + UAV (E_s, D_s)
       3 full GIS-MCDA (E,D,T,H)            4 full GIS-MCDA + predictive P_f (E,D,T,H,P)
     Event capture = % of segments with independent_severity == 2 that fall inside the top 10 / 20 / 30 % of the
     ranking (inspection budget), + Spearman rho and ROC-AUC (high vs rest) with bootstrap 95 % intervals.
     Reported for ALL segments and for UAV-INSPECTED segments only.
  D. AHP weight sensitivity: every weight +/- 15 % (re-normalised): Spearman, Kendall tau, top-5 stability, tier
     changes and event capture under each perturbation.

CAUTION: with tens of segments one segment moves the percentages a lot - read the bootstrap intervals.
Outputs (work/outputs): ablation_event_capture.png, ahp_sensitivity.png, calibration_roc_pr.png, final_risk_map.png,
 ro3_evaluation_summary.txt, physical_error.csv, ablation_table.csv, ahp_sensitivity.csv
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
import ro2_utils as U

FRACS = (0.10, 0.20, 0.30)
COL = {"E": "E_s", "D": "D_s", "T": "T_s", "H": "H_s", "P": "P_s"}


# ----------------------------------------------------------------------------- metrics
def capture(score, sev, frac):
    n = len(score)
    k = int(np.ceil(frac * n))
    order = np.argsort(-np.nan_to_num(np.asarray(score, float), nan=-np.inf), kind="stable")
    top = np.zeros(n, bool)
    top[order[:k]] = True
    hi = np.asarray(sev) == 2
    return float((top & hi).sum() / hi.sum()) if hi.any() else np.nan


def rho(score, sev):
    return float(spearmanr(score, sev, nan_policy="omit")[0])


def auc_high(score, sev):
    hi = np.asarray(sev) == 2
    return float(roc_auc_score(hi, np.nan_to_num(score))) if 0 < hi.sum() < len(hi) else np.nan


def evaluate(score, sev, n_boot, rng):
    score, sev = np.asarray(score, float), np.asarray(sev)
    pt = {f"capture@{int(f * 100)}%": capture(score, sev, f) for f in FRACS}
    pt["spearman"], pt["auc_high"] = rho(score, sev), auc_high(score, sev)
    boots = {k: [] for k in pt}
    for _ in range(n_boot):
        i = rng.integers(len(score), size=len(score))
        if (sev[i] == 2).sum() == 0:
            continue
        for f in FRACS:
            boots[f"capture@{int(f * 100)}%"].append(capture(score[i], sev[i], f))
        boots["spearman"].append(rho(score[i], sev[i]))
        boots["auc_high"].append(auc_high(score[i], sev[i]))
    res = {}
    for k, v in pt.items():
        b = np.array(boots[k], float)
        res[k] = v
        res[k + "_lo"] = float(np.nanpercentile(b, 2.5)) if len(b) > 20 else np.nan
        res[k + "_hi"] = float(np.nanpercentile(b, 97.5)) if len(b) > 20 else np.nan
    return res


def phys_error(df, var):
    e = df["pred_" + var] - df["gt_" + var]
    return {"n": len(df), "gt_mean": df["gt_" + var].mean(), "MAE": e.abs().mean(),
            "RMSE": float(np.sqrt((e ** 2).mean())), "bias": e.mean(),
            "rel_error_%": 100 * e.abs().sum() / max(df["gt_" + var].sum(), 1e-9)}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--perturb", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    tag = U.SIM_TAG if U.is_simulated() else "real data"
    need = [C.P["final_csv"], C.P["ahp_json"], C.P["asset_records"]]
    miss = [p.name for p in need if not p.exists()]
    if miss:
        raise SystemExit(f"Missing {miss}. Run scripts 08-11 first.")

    risk = pd.read_csv(C.P["final_csv"])
    ahp = json.loads(C.P["ahp_json"].read_text())
    missing = ahp["missing_handling"]
    assets = pd.read_csv(C.P["asset_records"])
    chk = assets.groupby("segment_id").independent_severity.nunique()
    assert (chk == 1).all(), "independent_severity must be constant within a segment"
    sev_map = assets.groupby("segment_id").independent_severity.first()
    risk["independent_severity"] = risk.segment_id.map(sev_map)
    risk = risk.dropna(subset=["independent_severity"]).reset_index(drop=True)
    sev = risk.independent_severity.astype(int).values
    insp = risk.uav_inspected.astype(bool).values
    lines = [f"RO3 EVALUATION SUMMARY   [{tag}]", "=" * 78,
             f"segments: {len(risk)} | UAV-inspected: {int(insp.sum())} | independent_severity counts: "
             f"{dict(zip(*np.unique(sev, return_counts=True)))} | missing-UAV handling: {missing}", ""]

    # ---- A. physical measurement error ---------------------------------------------------------------------------
    perr = []
    if C.P["uav_tile_defects"].exists():
        t = pd.read_csv(C.P["uav_tile_defects"])
        s = pd.read_csv(C.P["uav_segment_defects"])
        # uploaded tiles have no reference mask (gt_* = NaN): they cannot be scored for measurement error
        no_ref = set(t.loc[t["gt_corrosion_area_cm2"].isna(), "segment_id"])      # segments that contain uploaded tiles
        t = t.dropna(subset=["gt_corrosion_area_cm2"])
        s = s[s.uav_inspected & ~s.segment_id.isin(no_ref)].dropna(subset=["gt_corrosion_area_cm2"])
        s = s.assign(split=s.segment_id.map(dict(zip(t.segment_id, t.split))))
        for scope, d, pre in (("tile / test", t[t.split == "test"], ""), ("tile / all", t, ""),
                              ("segment / test", s[s.split == "test"], "seg")):
            for var in ("corrosion_area_cm2", "crack_length_m", "coating_loss_area_cm2"):
                dd = d.copy()
                if pre:
                    dd = dd.rename(columns={var: "pred_" + var})
                if len(dd) == 0:
                    continue
                perr.append({"scope": scope, "variable": var, **phys_error(dd, var)})
        pe = pd.DataFrame(perr).round(3)
        pe.to_csv(C.OUT / "physical_error.csv", index=False)
        lines += ["A. PHYSICAL DEFECT MEASUREMENT ERROR (SegFormer vs ground-truth masks)",
                  "   primary = 'tile / test' (unseen tiles). 'all' includes training tiles = optimistic.",
                  pe.to_string(index=False), ""]
    if C.P["metrics"].exists():                                  # Swin land-cover model (RO1, script 04)
        sw = json.loads(C.P["metrics"].read_text())
        lines += ["B0. SWIN TRANSFORMER LAND-COVER METRICS (RO1, script 04)",
                  f"   init={sw['init']} epochs={sw['epochs']} | {sw['note']}"]
        for sp in ("val", "test"):
            if sp in sw:
                lines.append(f"   [{sp}] mIoU={sw[sp]['mIoU']:.4f} pixel acc={sw[sp]['pixel_accuracy']:.4f}")
                for k, v in sw[sp]["per_class"].items():
                    lines.append(f"       {k:13s} IoU={v['IoU']}  precision={v['precision']}  recall={v['recall']}")
        lines.append("")
    if C.P["uav_metrics"].exists():
        m = json.loads(C.P["uav_metrics"].read_text())
        lines += ["B. SEGFORMER (UAV) SEGMENTATION QUALITY + EFFICIENCY",
                  f"   model={m['model']} mode={m['mode']} device={m['device']} params={m['parameters']:,} "
                  f"epochs={m['epochs']} batch={m['batch_size']} train_time={m['train_time_s']} s",
                  f"   inference {m['inference_sec_per_tile']} s/tile ({1 / m['inference_sec_per_tile']:.1f} tiles/s) | "
                  f"peak memory {m['peak_memory_mb']} MB | tiles {m['tiles']}"]
        for sp in ("val", "test"):
            if sp in m:
                lines.append(f"   [{sp}] mIoU={m[sp]['mIoU']:.4f} mIoU(defects)={m[sp]['mIoU_defects']:.4f} "
                             f"pixel acc={m[sp]['pixel_accuracy']:.4f}")
                for k, v in m[sp]["per_class"].items():
                    lines.append(f"       {k:13s} IoU={v['IoU']}  precision={v['precision']}  recall={v['recall']}")
        lines.append("")

    # ---- C. ablation -----------------------------------------------------------------------------------------------------
    a4, a5 = ahp["ahp4"]["weights"], ahp["ahp5"]["weights"]
    pill = risk[[COL[k] for k in COL if COL[k] in risk]].copy()
    w_ed = {COL["E"]: a4["E"], COL["D"]: a4["D"]}
    w4 = {COL[k]: v for k, v in a4.items()}
    w5 = {COL[k]: v for k, v in a5.items()}
    has_p = "P_s" in pill and pill["P_s"].notna().any()
    variants = {"1 satellite-only (E)": pill["E_s"],
                "2 satellite+UAV (E,D)": U.wlc(pill, w_ed, missing)[0],
                "3 full GIS-MCDA (E,D,T,H)": U.wlc(pill, w4, missing)[0]}
    if has_p:
        variants["4 full + P_f (E,D,T,H,P)"] = U.wlc(pill, w5, missing)[0]
    rows = []
    for subset, mask in (("all segments", np.ones(len(risk), bool)), ("UAV-inspected only", insp)):
        for name, sc in variants.items():
            r = evaluate(sc.values[mask], sev[mask], args.bootstrap, rng)
            rows.append({"subset": subset, "variant": name, "n": int(mask.sum()),
                         "n_high": int((sev[mask] == 2).sum()), **r})
    ab = pd.DataFrame(rows)
    ab.round(3).to_csv(C.OUT / "ablation_table.csv", index=False)
    show = ["subset", "variant", "n", "n_high"] + [f"capture@{int(f * 100)}%" for f in FRACS] + ["spearman", "auc_high"]
    lines += ["C. ABLATION - ranking vs INDEPENDENT field severity (capture = share of severity-2 segments inside the top x %)",
              "   random ranking would capture ~10 / 20 / 30 %. Bootstrap 95 % intervals are in ablation_table.csv."]
    for subset, g in ab.groupby("subset", sort=False):
        lines += [f"   -- {subset}", g[show].round(3).to_string(index=False)]
    lines.append("")

    # ---- D. AHP sensitivity ------------------------------------------------------------------------------------------------
    def sens(weights, label):
        base, _, _ = U.wlc(pill, weights, missing)
        base_tier = U.classify(base).astype(str)
        top5 = set(base.nlargest(5).index)
        out = []
        for k in weights:
            for f in (1 - args.perturb, 1 + args.perturb):
                w = U.perturb_weights(weights, k, f)
                R, _, _ = U.wlc(pill, w, missing)
                out.append({"model": label, "pillar": k[0], "factor": f"x{f:.2f}",
                            "weights": " ".join(f"{c[0]}={v:.3f}" for c, v in w.items()),
                            "spearman": rho(base, R), "kendall_tau": float(kendalltau(base, R)[0]),
                            "top5_stability": len(top5 & set(R.nlargest(5).index)) / 5,
                            "tier_change_%": 100 * float((U.classify(R).astype(str) != base_tier).mean()),
                            "capture@20%": capture(R.values, sev, 0.20)})
        return out
    sd = pd.DataFrame(sens(w4, "4 pillars") + (sens(w5, "5 pillars") if has_p else []))
    sd.round(3).to_csv(C.OUT / "ahp_sensitivity.csv", index=False)
    lines += [f"D. AHP SENSITIVITY (each weight x{1 - args.perturb:.2f} / x{1 + args.perturb:.2f}, re-normalised)",
              f"   baseline weights 4 pillars: " + ", ".join(f"{k}={v:.3f}" for k, v in a4.items()) +
              f" | CR={ahp['ahp4']['CR']:.4f}",
              sd.drop(columns="weights").round(3).to_string(index=False),
              f"   minimum over scenarios: Spearman={sd.spearman.min():.3f}, Kendall={sd.kendall_tau.min():.3f}, "
              f"top-5 stability={sd.top5_stability.min():.2f}", ""]

    # ---- tabular models --------------------------------------------------------------------------------------------------------
    if C.P["model_comparison"].exists():
        mc = pd.read_csv(C.P["model_comparison"])
        lines += ["E. TABULAR FAILURE MODELS (pooled out-of-fold, spatial-block CV)", mc.round(3).to_string(index=False), ""]
    lines += ["F. HONESTY NOTES",
              "   * independent_severity is the validation label; it was never a feature or an AHP input.",
              "   * Few segments => wide intervals; differences between variants smaller than the bootstrap",
              "     intervals are NOT evidence that one variant is better.",
              "   * Uninspected segments are scored on the pillars that exist (see evidence_weight in script 11)."]
    if U.is_simulated():
        lines += ["   * ALL NUMBERS ABOVE COME FROM SYNTHETIC DATA. They test the code, not the thesis hypothesis."]
    C.P["ro3_summary"].write_text("\n".join(lines))

    # ===================================================== plots ==========================================================
    # 1. ablation event capture
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    cols = ["#9aa5b1", "#5b8def", "#1f4fb4", "#e8590c"]
    for ax, (subset, g) in zip(axs, ab.groupby("subset", sort=False)):
        x = np.arange(len(FRACS))
        wbar = 0.8 / len(g)
        for j, (_, r) in enumerate(g.iterrows()):
            vals = [r[f"capture@{int(f * 100)}%"] * 100 for f in FRACS]
            lo = [r[f"capture@{int(f * 100)}%_lo"] * 100 for f in FRACS]
            hi = [r[f"capture@{int(f * 100)}%_hi"] * 100 for f in FRACS]
            ax.bar(x + j * wbar, vals, wbar, label=r["variant"], color=cols[j % 4],
                   yerr=[np.maximum(np.array(vals) - lo, 0), np.maximum(np.array(hi) - vals, 0)],
                   capsize=2, error_kw={"lw": 0.8})
        ax.plot(x + 0.4 - wbar / 2, [f * 100 for f in FRACS], "k_", ms=28, label="random expectation")
        ax.set_xticks(x + 0.4 - wbar / 2, [f"top {int(f * 100)}%" for f in FRACS])
        ax.set_title(f"{subset} (n={int(g.n.iloc[0])}, high={int(g.n_high.iloc[0])})", fontsize=10)
        ax.set_ylim(0, 105); ax.grid(axis="y", alpha=.3)
    axs[0].set_ylabel("% of severity-2 segments captured")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(U.sim_title("Ablation: event capture vs independent field severity (error bars = bootstrap 95% CI)"),
                 fontsize=11)
    fig.tight_layout(rect=[0, 0.07, 1, 0.94]); fig.savefig(C.OUT / "ablation_event_capture.png", dpi=200); plt.close(fig)

    # 2. AHP sensitivity
    models = sd.model.unique()
    fig, axs = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.4), squeeze=False)
    for ax, mname in zip(axs[0], models):
        g = sd[sd.model == mname].reset_index(drop=True)
        lab = [f"{r.pillar} {r.factor}" for r in g.itertuples()]
        x = np.arange(len(g))
        ax.bar(x - 0.2, g.kendall_tau, 0.4, label="Kendall tau vs baseline", color="#5b8def")
        ax.bar(x + 0.2, g.top5_stability, 0.4, label="top-5 stability", color="#e8590c")
        ax.set_xticks(x, lab, rotation=60, fontsize=8); ax.set_ylim(0, 1.05)
        ax.axhline(0.8, color="k", lw=0.7, ls="--"); ax.set_title(f"{mname}", fontsize=10); ax.grid(axis="y", alpha=.3)
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(U.sim_title(f"AHP weight sensitivity (each weight ±{int(args.perturb * 100)}%)"), fontsize=11)
    fig.tight_layout(); fig.savefig(C.OUT / "ahp_sensitivity.png", dpi=200); plt.close(fig)

    # 3. calibration / ROC / PR
    if C.P["oof_predictions"].exists():
        o = pd.read_csv(C.P["oof_predictions"])
        y = o.failure_event.values
        pc = [c for c in o if c.startswith("p_") and c != "p_weibull_Hyr"]
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
        for c in pc:
            name = c[2:]
            fp, mp = calibration_curve(y, np.clip(o[c], 0, 1), n_bins=6, strategy="quantile")
            axs[0].plot(mp, fp, "o-", ms=3, label=name)
            fpr, tpr, _ = roc_curve(y, o[c]); axs[1].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, o[c]):.2f})")
            pr, rc, _ = precision_recall_curve(y, o[c]); axs[2].plot(rc, pr, label=name)
        axs[0].plot([0, 1], [0, 1], "k--", lw=.7); axs[0].set_xlabel("mean predicted probability")
        axs[0].set_ylabel("observed failure fraction"); axs[0].set_title("Calibration (quantile bins)", fontsize=10)
        axs[1].plot([0, 1], [0, 1], "k--", lw=.7); axs[1].set_xlabel("false positive rate"); axs[1].set_ylabel("true positive rate")
        axs[1].set_title("ROC (AUC in legend)", fontsize=10)
        axs[2].axhline(y.mean(), color="k", ls="--", lw=.7); axs[2].set_xlabel("recall"); axs[2].set_ylabel("precision")
        axs[2].set_title("Precision-Recall (dashed = prevalence)", fontsize=10)
        for a in axs:
            a.grid(alpha=.3); a.legend(fontsize=7)
        fig.suptitle(U.sim_title("Failure models - out-of-fold, spatial-block cross-validation"), fontsize=11)
        fig.tight_layout(); fig.savefig(C.OUT / "calibration_roc_pr.png", dpi=200); plt.close(fig)

    # 4. final risk map
    seg = gpd.read_file(C.P["final_gpkg"], layer="segments")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    norm = matplotlib.colors.Normalize(0, max(0.75, float(seg.R_s.max())))
    cmap = plt.cm.YlOrRd
    for flag, ls in ((True, "-"), (False, (0, (2, 1.5)))):
        sub = seg[seg.uav_inspected.astype(bool) == flag]
        if len(sub):
            sub.plot(column="R_s", cmap=cmap, norm=norm, linewidth=5, linestyle=ls, ax=ax)
    for lab, ls in (("UAV-inspected", "-"), ("NOT inspected by UAV", ":")):
        ax.plot([], [], color="k", ls=ls, lw=3, label=lab)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.75, label="composite risk index R_s (0-1)")
    fig.legend(handles=ax.get_lines()[-2:], fontsize=8, loc="lower center", ncol=2, frameon=False)
    ax.set_title(U.sim_title("Multi-tier segment risk R_s  (tiers: <0.25 Low, <0.50 Moderate, <0.75 High, else Critical)"),
                 fontsize=10)
    ax.set_axis_off(); fig.tight_layout(rect=[0, 0.06, 1, 1]); fig.savefig(C.OUT / "final_risk_map.png", dpi=200); plt.close(fig)

    print("\n".join(lines))
    print("\nSaved plots + summary to", C.OUT)


if __name__ == "__main__":
    main()
