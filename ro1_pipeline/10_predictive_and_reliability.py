"""
10 - RO2 tabular failure forecasting + Weibull reliability.

    python 10_predictive_and_reliability.py
    python 10_predictive_and_reliability.py --weights none --folds 5 --n-jobs 1

Data   : asset_records.csv (one row per asset) merged with the RO1 segment indicators on segment_id.
Target : failure_event (0/1, imbalanced).
Models : XGBoost, RandomForest, LightGBM, LogisticRegression  (+ a two-parameter Weibull, age only).

LEAKAGE CONTROL
  * spatial-block GROUP cross-validation: neighbouring segments are grouped in blocks of BLOCK segments and a
    whole block is held out together -> a segment is never predicted by a model that saw it or its neighbours;
  * `independent_severity` (the RO3 validation label), ids, `service_time_yr` and the target are NEVER features
    (service_time_yr is the Weibull duration and equals the age for survivors);
  * every pf_* value written for the segments is OUT-OF-FOLD, so script 11/12 never evaluate in-sample predictions.

Weibull:  R(t) = exp(-(t/eta)^beta),  P_f = 1 - R(t)  evaluated at the asset's current age.  Fitted on
  (service_time_yr, failure_event) with right-censoring, by lifelines when available, otherwise by a scipy
  maximum-likelihood fit (both are run and compared when lifelines exists).  `pf_weibull_Hyr` is the
  conditional probability of failing within the next H years given survival to the current age.

Outputs (work/outputs): model_comparison.csv, oof_predictions.csv, segment_pf.csv, weibull_fit.json,
                        feature_importance_xgboost.csv
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
import ro2_utils as U

warnings.filterwarnings("ignore", category=UserWarning)
ASSET_FEATURES = ["pipe_age_yr", "diameter_mm", "wall_thickness_mm", "operating_pressure_bar",
                  "cathodic_protection", "soil_resistivity_ohm_m", "maintenance_count"]


# ----------------------------------------------------------------------------- Weibull
def weibull_scipy(t, e):
    """Censored maximum-likelihood fit of a 2-parameter Weibull. Returns (beta, eta)."""
    t = np.clip(np.asarray(t, float), 1e-3, None)
    e = np.asarray(e, float)

    def nll(th):
        b, eta = np.exp(th)
        z = (t / eta) ** b
        return -(e * (np.log(b) - np.log(eta) + (b - 1) * (np.log(t) - np.log(eta)))).sum() + z.sum()

    r = minimize(nll, [np.log(1.5), np.log(np.median(t) * 2)], method="L-BFGS-B")
    b, eta = np.exp(r.x)
    return float(b), float(eta)


def weibull_fit(t, e, backend="auto"):
    """Returns (beta, eta, backend_used)."""
    if backend in ("auto", "lifelines"):
        try:
            from lifelines import WeibullFitter
            wf = WeibullFitter().fit(np.clip(t, 1e-3, None), event_observed=e)
            return float(wf.rho_), float(wf.lambda_), "lifelines"
        except Exception as ex:                                     # noqa: BLE001 - any lifelines problem -> scipy
            if backend == "lifelines":
                raise
            print(f"  (lifelines unavailable: {type(ex).__name__}; using scipy fit)")
    b, eta = weibull_scipy(t, e)
    return b, eta, "scipy"


def weibull_pf(age, beta, eta, horizon=None):
    age = np.asarray(age, float)
    R = lambda x: np.exp(-(x / eta) ** beta)
    if horizon is None:
        return 1 - R(age)
    return 1 - R(age + horizon) / np.maximum(R(age), 1e-12)


# ----------------------------------------------------------------------------- models
def make_models(spw, weights, n_jobs, seed):
    cw = "balanced" if weights == "balanced" else None
    models = {}
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = make_pipeline(SimpleImputer(strategy="median"), XGBClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=2, scale_pos_weight=spw if cw else 1.0, eval_metric="logloss",
            tree_method="hist", n_jobs=n_jobs, random_state=seed, verbosity=0))
    except ImportError:
        print("! xgboost not installed -> skipped (pip install xgboost)")
    models["random_forest"] = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=3,
        class_weight="balanced_subsample" if cw else None, n_jobs=n_jobs, random_state=seed))
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = make_pipeline(SimpleImputer(strategy="median"), LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=10, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, class_weight=cw, n_jobs=n_jobs, random_state=seed,
            verbose=-1))
    except ImportError:
        print("! lightgbm not installed -> skipped (pip install lightgbm)")
    models["logistic_regression"] = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                  LogisticRegression(C=0.5, class_weight=cw, max_iter=3000))
    return models


def metrics(y, p, name):
    k = max(1, int(round(0.20 * len(y))))
    top = np.zeros(len(y), bool)
    top[np.argsort(-p)[:k]] = True
    pred = p >= 0.5
    return {"model": name, "ROC_AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, np.clip(p, 0, 1)),
            "Recall@0.5": float((pred & (y == 1)).sum() / max((y == 1).sum(), 1)),
            "Precision@0.5": float((pred & (y == 1)).sum() / max(pred.sum(), 1)),
            "Recall@top20%": float((top & (y == 1)).sum() / max((y == 1).sum(), 1))}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--block", type=int, default=3, help="segments per spatial block")
    ap.add_argument("--weights", choices=["balanced", "none"], default="balanced")
    ap.add_argument("--weibull-backend", choices=["auto", "lifelines", "scipy"], default="auto")
    ap.add_argument("--weibull-strata", default=None, help="optional column, e.g. cathodic_protection")
    ap.add_argument("--horizon-yr", type=float, default=5.0)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    if not C.P["asset_records"].exists():
        raise SystemExit("asset_records.csv missing. Run 08_make_ro2_synthetic_demo.py (or supply real records).")
    tag = f"[{U.SIM_TAG}] " if U.is_simulated() else ""
    a = pd.read_csv(C.P["asset_records"])
    ind = pd.read_csv(C.P["indicators_csv"])
    ro1 = pd.DataFrame({"segment_id": ind.segment_id})
    for col in [c for c in ind if c.endswith("_norm")]:
        ro1[col] = ind[col].astype("float32")
    rel = U.norm_col(ind, "relief_m", +1)                       # relief has no *_norm column in RO1
    if rel is not None and "relief_m_norm" not in ro1:
        ro1["relief_m_norm"] = rel
    df = a.merge(ro1, on="segment_id", how="left")
    feats = ASSET_FEATURES + [c for c in ro1 if c != "segment_id"]
    feats = [c for c in feats if df[c].notna().any() and df[c].nunique(dropna=True) > 1]
    X, y = df[feats].astype("float32"), df["failure_event"].values
    print(f"{tag}{len(df)} assets, {df.segment_id.nunique()} segments, {len(feats)} features, "
          f"failure rate {y.mean():.1%} ({int(y.sum())} events)")
    assert "independent_severity" not in feats and "service_time_yr" not in feats

    # ---- spatial-block group folds ----------------------------------------------------------------------
    seg_order = {s: i for i, s in enumerate(sorted(df.segment_id.unique()))}
    block = df.segment_id.map(seg_order) // args.block
    k = min(args.folds, block.nunique())
    folds = list(GroupKFold(n_splits=k).split(X, y, groups=block))
    print(f"spatial-block GroupKFold: {k} folds, block = {args.block} neighbouring segments")

    oof = {}
    fold_auc = {}
    for tr, te in folds:
        spw = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
        for name, m in make_models(spw, args.weights, args.n_jobs, args.seed).items():
            m.fit(X.iloc[tr], y[tr])
            p = m.predict_proba(X.iloc[te])[:, 1]
            oof.setdefault(name, np.zeros(len(df)))[te] = p
            if len(np.unique(y[te])) == 2:
                fold_auc.setdefault(name, []).append(roc_auc_score(y[te], p))

    # ---- Weibull (out-of-fold as well) -----------------------------------------------------------------------
    used = "scipy"
    pw, pwh = np.zeros(len(df)), np.zeros(len(df))
    strata = df[args.weibull_strata].values if args.weibull_strata else np.zeros(len(df))
    for tr, te in folds:
        gb, ge, used = weibull_fit(df.service_time_yr.values[tr], y[tr], args.weibull_backend)
        for s in np.unique(strata[te]):
            m_tr = tr[strata[tr] == s]
            b, eta = (gb, ge)
            if args.weibull_strata and y[m_tr].sum() >= 8:
                b, eta, _ = weibull_fit(df.service_time_yr.values[m_tr], y[m_tr], args.weibull_backend)
            ii = te[strata[te] == s]
            pw[ii] = weibull_pf(df.pipe_age_yr.values[ii], b, eta)
            pwh[ii] = weibull_pf(df.pipe_age_yr.values[ii], b, eta, args.horizon_yr)
    oof["weibull_age_only"] = pw

    # full-data parameters for reporting + cross-check of both back-ends
    fit_info = {"backend_used": used, "horizon_yr": args.horizon_yr}
    for be in ("scipy", "lifelines"):
        try:
            b, eta, u = weibull_fit(df.service_time_yr.values, y, be)
            fit_info[be] = {"beta": round(b, 4), "eta_yr": round(eta, 3)}
        except Exception as ex:                                      # noqa: BLE001
            fit_info[be] = f"unavailable ({type(ex).__name__})"
    print("Weibull fit (all data):", fit_info)

    # ---- metrics -------------------------------------------------------------------------------------------------
    rows = []
    for name, p in oof.items():
        r = metrics(y, p, name)
        r["ROC_AUC_fold_mean"] = float(np.mean(fold_auc[name])) if name in fold_auc else np.nan
        r["ROC_AUC_fold_sd"] = float(np.std(fold_auc[name])) if name in fold_auc else np.nan
        rows.append(r)
    comp = pd.DataFrame(rows).round(4)
    comp.insert(0, "n_events", int(y.sum()))
    comp.to_csv(C.P["model_comparison"], index=False)
    print(comp.to_string(index=False))

    out = df[["asset_id", "segment_id", "failure_event"]].copy()
    for name, p in oof.items():
        out["p_" + name] = p
    out["p_weibull_Hyr"] = pwh
    out.to_csv(C.P["oof_predictions"], index=False)

    # ---- segment level (mean of OUT-OF-FOLD asset probabilities) ------------------------------------------
    g = out.groupby("segment_id")
    seg = pd.DataFrame({
        "pf_xgboost": g["p_xgboost"].mean() if "p_xgboost" in out else np.nan,
        "pf_xgboost_max": g["p_xgboost"].max() if "p_xgboost" in out else np.nan,
        "pf_random_forest": g["p_random_forest"].mean(),
        "pf_lightgbm": g["p_lightgbm"].mean() if "p_lightgbm" in out else np.nan,
        "pf_logistic": g["p_logistic_regression"].mean(),
        "pf_weibull": g["p_weibull_age_only"].mean(),
        f"pf_weibull_{int(args.horizon_yr)}yr": g["p_weibull_Hyr"].mean(),
        "observed_failure_rate": g["failure_event"].mean()}).reset_index()
    if "p_xgboost" not in out:                                       # xgboost missing -> best available model
        alt = "pf_lightgbm" if "p_lightgbm" in out else "pf_random_forest"
        seg["pf_xgboost"] = seg[alt]
        print(f"! pf_xgboost filled from {alt}")
    seg.to_csv(C.P["segment_pf"], index=False)
    C.P["reliability_json"].write_text(json.dumps(fit_info, indent=2))

    # feature importance (XGBoost on all data; descriptive only)
    models_all = make_models((y == 0).sum() / max((y == 1).sum(), 1), args.weights, args.n_jobs, args.seed)
    if "xgboost" in models_all:
        mm = models_all["xgboost"].fit(X, y)
        imp = pd.Series(mm[-1].feature_importances_, index=feats).sort_values(ascending=False)
        imp.round(4).to_csv(C.OUT / "feature_importance_xgboost.csv", header=["importance"])
        print("top features:", imp.head(6).round(3).to_dict())
    print(f"saved {C.P['segment_pf'].name} ({len(seg)} segments), {C.P['model_comparison'].name}")


if __name__ == "__main__":
    main()
