"""ro2_utils.py - shared helpers for RO2/RO3 (scripts 09-13): pillars, AHP, WLC, UAV physical metrics."""
import numpy as np
import pandas as pd

import config as C
from utils import minmax

SIM_TAG = "SIMULATED – synthetic data"
RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


# ----------------------------------------------------------------------------- honesty label
def is_simulated():
    """True for demo/synthetic work folders (flag file written by script 08, or 'demo' in the name)."""
    return C.P["sim_flag"].exists() or "demo" in C.WORK.name.lower()


def sim_title(title):
    return f"{title}\n[{SIM_TAG}]" if is_simulated() else title


# ----------------------------------------------------------------------------- pillars
def norm_col(df, col, direction=+1):
    """0..1 exposure value (1 = more exposed). Uses RO1's `<col>_norm` when present, else min-max here."""
    if col + "_norm" in df:
        return df[col + "_norm"].astype("float32")
    if col not in df:
        return None
    n = minmax(df[col].astype("float32"))
    return n if direction > 0 else 1.0 - n


def weighted_available(parts):
    """parts = [(Series, weight)], NaN-aware weighted mean. Returns (score, n_used)."""
    if not parts:
        return None, None
    X = np.column_stack([s.values for s, _ in parts]).astype("float32")
    w = np.array([w for _, w in parts], dtype="float32")[None, :]
    ok = np.isfinite(X)
    num = np.where(ok, X, 0) @ w.T
    den = (ok * w).sum(1, keepdims=True)
    score = np.where(den[:, 0] > 0, num[:, 0] / np.maximum(den[:, 0], 1e-9), np.nan)
    return pd.Series(score, index=parts[0][0].index, dtype="float32"), pd.Series(ok.sum(1), index=parts[0][0].index)


def build_pillars(ind):
    """E_s, T_s, H_s from the RO1 indicator table."""
    out = pd.DataFrame({"segment_id": ind["segment_id"].values}, index=ind.index)
    for key, name in (("E", "E_s"), ("T", "T_s"), ("H", "H_s")):
        parts = []
        for col, d, w in C.PILLAR_INDICATORS[key]:
            s = norm_col(ind, col, d)
            if s is not None:
                parts.append((s, w))
        score, n = weighted_available(parts)
        out[name] = np.nan if score is None else score
        out[name + "_nind"] = 0 if n is None else n
    return out


def uav_defect_score(seg_def):
    """D_s from the segment-level UAV table; NaN for segments that were NOT inspected."""
    d = seg_def.copy()
    insp = d["uav_inspected"].astype(bool) & (d["inspected_area_cm2"] > 0)
    area_cm2 = d["inspected_area_cm2"].where(insp)
    comp = pd.DataFrame({
        "corrosion_frac": d["corrosion_area_cm2"] / area_cm2,
        "coating_frac": d["coating_loss_area_cm2"] / area_cm2,
        "crack_density": d["crack_length_m"] / (area_cm2 / 1e4),
    }, index=d.index).astype("float32")
    parts = []
    for k, w in C.DEFECT_SUBWEIGHTS.items():
        v = comp[k]
        n = (v - v.min()) / (v.max() - v.min()) if v.notna().sum() > 1 and v.max() > v.min() else v * 0.0
        parts.append((n, w))
    score, _ = weighted_available(parts)
    return score.where(insp)


def predictive_score(pf):
    """P_s from pf_xgboost / pf_weibull (min-max across segments, weighted)."""
    parts = [(minmax(pf[k].astype("float32")), w) for k, w in C.PF_WEIGHTS.items() if k in pf]
    score, _ = weighted_available(parts)
    return score


# ----------------------------------------------------------------------------- AHP
def ahp(matrix, names=None):
    A = np.asarray(matrix, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n) or not np.allclose(A * A.T, 1.0, atol=1e-6):
        raise ValueError("AHP matrix must be square and reciprocal (a_ji = 1/a_ij).")
    vals, vecs = np.linalg.eig(A)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    lam = float(vals[k].real)
    ci = (lam - n) / (n - 1) if n > 2 else 0.0
    cr = ci / RI[n] if RI[n] > 0 else 0.0
    names = names or [f"c{i}" for i in range(n)]
    return {"names": list(names), "weights": dict(zip(names, map(float, w))),
            "lambda_max": lam, "CI": float(ci), "CR": float(cr), "consistent": bool(cr < 0.10)}


def perturb_weights(weights, key, factor):
    w = dict(weights)
    w[key] = w[key] * factor
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


# ----------------------------------------------------------------------------- WLC
def wlc(pillars, weights, missing="renorm"):
    """Weighted linear combination R = sum_k w_k S_k.

    pillars : DataFrame with columns named by the keys of `weights` (e.g. E_s, D_s ...).
    missing : 'renorm' -> weights of the pillars that exist for a segment are re-normalised
                          (unknown is NOT zero risk; the segment is judged on what is known)
              'prior'  -> a missing pillar is replaced by that pillar's mean over segments that have it
    Returns (R, evidence_weight, n_pillars_used). evidence_weight = share of total AHP weight that was
    actually observed for the segment (1.0 = all pillars available).
    """
    cols = list(weights)
    X = pillars[cols].astype("float32").values
    w = np.array([weights[c] for c in cols], dtype="float32")
    w = w / w.sum()
    ok = np.isfinite(X)
    if missing == "prior":
        means = np.nanmean(np.where(ok, X, np.nan), axis=0)
        Xf = np.where(ok, X, means[None, :])
        R = np.where(np.isfinite(Xf).all(1), Xf @ w, np.nan)
    else:
        num = np.where(ok, X, 0) @ w
        den = (ok * w[None, :]).sum(1)
        R = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    evidence = (ok * w[None, :]).sum(1)
    return (pd.Series(R, index=pillars.index, dtype="float32"),
            pd.Series(evidence, index=pillars.index, dtype="float32"),
            pd.Series(ok.sum(1), index=pillars.index))


def classify(R, breaks=None, names=None):
    breaks = breaks or C.RISK_TIER_BREAKS
    names = names or C.RISK_TIER_NAMES
    return pd.cut(R, bins=[-np.inf, *breaks, np.inf], labels=list(names), right=False)


# ----------------------------------------------------------------------------- UAV physical metrics
def crack_length_m(crack, gsd_m):
    """Length of crack centrelines in metres: skeletonise, then sum 8-neighbour link lengths
    (1 px for orthogonal, sqrt(2) px for diagonal links). Fallback without scikit-image: N_px * GSD."""
    crack = np.asarray(crack, dtype=bool)
    if not crack.any():
        return 0.0
    try:
        from skimage.morphology import skeletonize
    except ImportError:
        return float(crack.sum() * gsd_m)
    s = skeletonize(crack).astype(np.uint8)
    orth = (s[:, 1:] & s[:, :-1]).sum() + (s[1:, :] & s[:-1, :]).sum()
    diag = (s[1:, 1:] & s[:-1, :-1]).sum() + (s[1:, :-1] & s[:-1, 1:]).sum()
    return float((orth + np.sqrt(2.0) * diag) * gsd_m)


def tile_defect_metrics(mask, gsd_m, roi=None):
    """Physical quantities of one tile. Pixel counts -> areas via the GSD:
        area_cm2 = N * GSD_m**2 * 10000.   `roi` (pipe-surface mask) restricts counting + gives the
        inspected surface area; without it the whole tile is the inspected area."""
    m = np.asarray(mask)
    if roi is not None:
        m = np.where(np.asarray(roi) > 0, m, 0)
    px_cm2 = gsd_m ** 2 * 10000.0
    n_corr, n_crack, n_coat = (int((m == k).sum()) for k in (1, 2, 3))
    insp_px = int((np.asarray(roi) > 0).sum()) if roi is not None else m.size
    corr, coat = n_corr * px_cm2, n_coat * px_cm2
    crack_len = crack_length_m(m == 2, gsd_m)
    defect_area = corr + coat + n_crack * px_cm2
    return {"corrosion_area_cm2": corr, "coating_loss_area_cm2": coat, "crack_length_m": crack_len,
            "crack_px": n_crack, "inspected_area_cm2": insp_px * px_cm2,
            "defect_density": defect_area / max(insp_px * px_cm2, 1e-9)}
