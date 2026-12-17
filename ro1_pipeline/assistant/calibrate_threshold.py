"""
Choose the out-of-scope threshold TAU from a LABELLED VALIDATION set (not from the test set).

    python -m assistant.calibrate_threshold --val assistant/eval/calibration_questions_EXAMPLE.csv
    python -m assistant.calibrate_threshold --val my_val.csv --test my_test.csv --max-frr 0.05 --write

CSV columns: question, label   (label = in_scope | out_of_scope)        extra columns (note) are ignored.

For every question the script computes s_max (best cosine score of the retrieved chunks), then scans thresholds:
    OOS rejection rate  = out-of-scope questions with s_max <  TAU   (want high)
    false-rejection rate = in-scope questions with s_max <  TAU      (want low)
Objective: default = maximise balanced accuracy (OOS rejection + (1 - false rejection)) / 2.
           --max-frr X = maximise OOS rejection subject to false rejection <= X.
Among equally good thresholds the middle one is taken (largest margin). The scores depend on the embedding model:
RE-CALIBRATE whenever you change the model, the knowledge base or the chunking.
--write stores the chosen TAU in assistant_config.json. --test refuses to run if a validation question also
appears in the test set (no tuning on the test set).
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from assistant.rag import RagPipeline
from assistant.settings import CONFIG_PATH, load_settings


def norm(q):
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


def read_csv(path, need):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in need:
            if k not in r:
                raise SystemExit(f"{path}: missing column '{k}'")
    return rows


def scan(scores, labels, max_frr=None):
    """-> (best_tau, table). scores: s_max array; labels: 1 = out_of_scope, 0 = in_scope."""
    s = np.asarray(scores)
    y = np.asarray(labels)
    u = np.unique(np.round(s, 6))
    cand = np.concatenate([[u[0] - 1e-3], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-3]])
    rows = []
    for t in cand:
        rej = s < t
        oos = rej[y == 1].mean() if (y == 1).any() else np.nan
        frr = rej[y == 0].mean() if (y == 0).any() else np.nan
        rows.append((float(t), float(oos), float(frr), float((oos + 1 - frr) / 2)))
    if max_frr is None:
        key = lambda r: r[3]
        ok = rows
    else:
        ok = [r for r in rows if r[2] <= max_frr] or rows
        key = lambda r: r[1]
    best = max(key(r) for r in ok)
    tied = [r for r in ok if abs(key(r) - best) < 1e-9]
    return float(np.median([r[0] for r in tied])), rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", help="test CSV: used ONLY to check that no question overlaps")
    ap.add_argument("--max-frr", type=float)
    ap.add_argument("--write", action="store_true", help="store the chosen TAU in assistant_config.json")
    ap.add_argument("--plot", default=None, help="PNG path for the score histogram")
    args = ap.parse_args(argv)

    val = read_csv(args.val, ["question", "label"])
    if args.test:
        tq = {norm(r["question"]) for r in read_csv(args.test, ["question"])}
        dup = [r["question"] for r in val if norm(r["question"]) in tq]
        if dup:
            raise SystemExit(f"{len(dup)} validation question(s) also occur in the test set (e.g. '{dup[0]}'). "
                             "Remove them: TAU must not be tuned on the test set.")
    s = load_settings()
    rag = RagPipeline(s)
    scores, labels = [], []
    for r in val:
        lab = r["label"].strip().lower()
        if lab not in ("in_scope", "out_of_scope"):
            raise SystemExit(f"bad label '{r['label']}' (use in_scope | out_of_scope)")
        scores.append(rag.retrieve(r["question"])[1])
        labels.append(int(lab == "out_of_scope"))
    scores, labels = np.array(scores), np.array(labels)
    n_in, n_out = int((labels == 0).sum()), int((labels == 1).sum())
    if min(n_in, n_out) < 20:
        print(f"! only {n_in} in-scope / {n_out} out-of-scope questions - use at least ~30 of each for a stable TAU")
    tau, table = scan(scores, labels, args.max_frr)
    rej = scores < tau
    print(f"embedder: {s.embedding_backend} / {s.embedding_model if s.embedding_backend != 'hashing' else '(offline hashing)'}")
    print(f"s_max in-scope     : min {scores[labels == 0].min():.3f}  median {np.median(scores[labels == 0]):.3f}  max {scores[labels == 0].max():.3f}")
    print(f"s_max out-of-scope : min {scores[labels == 1].min():.3f}  median {np.median(scores[labels == 1]):.3f}  max {scores[labels == 1].max():.3f}")
    print(f"current TAU in config: {s.tau}")
    cur = scores < s.tau
    print(f"   at current TAU: OOS rejection {cur[labels == 1].mean():.0%}, false rejection {cur[labels == 0].mean():.0%}")
    print(f"BEST TAU = {tau:.3f}: OOS rejection {rej[labels == 1].mean():.0%}, false rejection {rej[labels == 0].mean():.0%}")
    if scores[labels == 1].max() >= scores[labels == 0].min():
        print("! the score ranges overlap: no threshold separates the classes perfectly (near-domain questions or a weak embedder).")
    print("misplaced at BEST TAU:")
    for r, sc, y in zip(val, scores, labels):
        if (sc < tau) != bool(y):
            print(f"   {'in-scope REFUSED' if y == 0 else 'out-of-scope ANSWERED':22s} s_max={sc:.3f}  {r['question']}")
    out = Path(args.plot) if args.plot else None
    if out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.5))
        bins = np.linspace(min(scores) - 0.02, max(scores) + 0.02, 25)
        ax.hist(scores[labels == 0], bins, alpha=.6, label="in-scope", color="#1f77b4")
        ax.hist(scores[labels == 1], bins, alpha=.6, label="out-of-scope", color="#d62728")
        ax.axvline(tau, color="k", ls="--", label=f"best TAU {tau:.2f}")
        ax.set_xlabel("s_max (cosine)"); ax.set_ylabel("questions"); ax.legend()
        fig.tight_layout(); fig.savefig(out, dpi=150)
        print("figure:", out)
    if args.write:
        cfg = json.loads(Path(CONFIG_PATH).read_text(encoding="utf-8"))
        cfg["tau"] = round(tau, 3)
        cfg["tau_calibrated_for"] = {"embedding_backend": s.embedding_backend, "embedding_model": s.embedding_model,
                                     "n_in_scope": n_in, "n_out_of_scope": n_out, "validation_file": Path(args.val).name}
        Path(CONFIG_PATH).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"TAU = {tau:.3f} written to {CONFIG_PATH}")
    else:
        print("(dry run: add --write to store it in assistant_config.json)")


if __name__ == "__main__":
    sys.exit(main())
