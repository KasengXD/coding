"""
Evaluate the assistant on a labelled TEST CSV.

    python -m assistant.evaluate_assistant --test assistant/eval/test_questions_EXAMPLE.csv
    python -m assistant.evaluate_assistant --test my_test.csv --llm-judge --no-log

Test CSV columns:  question, type, expected_answer_or_sql_result      (extra columns, e.g. note, are ignored)
    type = rag         in-scope methodology question. expected = a short reference answer (used only for a rough
                       'reference overlap'; faithfulness does not need it)
    type = oos         out-of-scope question; the assistant must refuse
    type = structured  expected = a read-only reference SELECT (run on the SAME database) OR a JSON list of
                       segment_ids. The assistant's result rows are compared with the reference result.

Metrics
  RAG faithfulness        share of answer claims supported by the retrieved chunks. Default check is LEXICAL: a claim
                          (sentence, citations removed) is supported when >= 60 % of its content words and ALL its
                          numbers occur in the retrieved text. --llm-judge adds an LLM verdict per claim (needs
                          ASSISTANT_LLM_PROVIDER=anthropic|openai). The lexical check cannot see paraphrase errors
                          and is trivially satisfied by the extractive generator - read it as a floor/sanity check.
  OOS rejection rate      out-of-scope questions that were refused
  false-rejection rate    in-scope (rag) questions that were refused by the gate
  structured accuracy     result rows equal to the reference query result (order matters only if the reference has
                          ORDER BY); plus rule compliance: un-inspected segments shown as NOT INSPECTED, and
                          [Simulated] present whenever a returned row is simulated
  latency                 median and 95th percentile (ms) per route, after a warm-up query

Outputs (work/outputs): assistant_eval_results.csv, assistant_eval_summary.csv, assistant_eval_summary.png
"""
import argparse
import csv
import json
import re
import sys

import numpy as np

import config as C
import ro2_utils as U
from assistant.embeddings import STOP
from assistant.engine import Assistant
from assistant.llm import LLMClient, LLMError
from assistant.settings import load_settings


# ----------------------------------------------------------------------------- claim support
def _stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_words(text):
    return {_stem(w) for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in STOP and len(w) > 2 and not w.isdigit()}


def numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def split_claims(answer):
    t = answer.replace("[Simulated]", " ")
    t = re.sub(r"(?im)^(?:sections consulted|source):.*$", " ", t)
    t = re.sub(r"^From the retrieved excerpts:", " ", t.strip())
    t = re.sub(r"\[[^\]]*\]", " ", t)                                   # citations
    parts = re.split(r"(?<=[.!?])\s+|\n+", t)
    return [p.strip() for p in parts if len(p.split()) >= 4]


def claim_supported(claim, evidence, thr=0.6):
    cw = content_words(claim)
    if not cw:
        return True
    ev = content_words(evidence)
    recall = len(cw & ev) / len(cw)
    return recall >= thr and numbers(claim) <= numbers(evidence)


def llm_judge(llm, claim, evidence):
    system = "You verify claims against evidence. Reply with exactly one word: SUPPORTED or UNSUPPORTED."
    user = f"Evidence:\n{evidence}\n\nClaim: {claim}\n\nIs the claim fully supported by the evidence?"
    try:
        return llm.generate(system, user).strip().upper().startswith("SUPPORTED")
    except LLMError:
        return None


# ----------------------------------------------------------------------------- structured comparison
def _norm(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, bool):
        return int(v)
    return v


def compare_rows(got, ref_rows, ref_sql):
    """Template result rows vs reference rows. Compare on the reference columns."""
    if not ref_rows:
        return len(got) == 0
    cols = list(ref_rows[0].keys())
    if any(c not in g for g in got for c in cols):
        return False
    a = [tuple(_norm(g[c]) for c in cols) for g in got]
    b = [tuple(_norm(r[c]) for c in cols) for r in ref_rows]
    if re.search(r"(?i)\border\s+by\b", ref_sql):
        return a == b
    key = lambda t: tuple(str(x) for x in t)
    return sorted(a, key=key) == sorted(b, key=key)


def rule_checks(resp):
    """-> (uninspected_ok, simulated_ok) for a structured response."""
    unin = [r["segment_id"] for r in resp.rows if "segment_id" in r and not r.get("uav_inspected")]
    lines = {ln.strip().lstrip("-0123456789. ").split(":")[0]: ln for ln in resp.answer.split("\n")}
    unin_ok = all("NOT INSPECTED" in lines.get(sid, "") for sid in unin)
    sim_rows = any(r.get("simulated") for r in resp.rows)
    sim_ok = (not sim_rows) or resp.answer.rstrip().endswith("[Simulated]")
    return unin_ok, sim_ok


# ----------------------------------------------------------------------------- main
def pct(a, b):
    return float("nan") if b == 0 else a / b


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--llm-judge", action="store_true")
    ap.add_argument("--no-log", action="store_true", help="do not append to the query log")
    ap.add_argument("--support-threshold", type=float, default=0.6)
    args = ap.parse_args(argv)

    with open(args.test, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for need in ("question", "type", "expected_answer_or_sql_result"):
        if need not in (rows[0] if rows else {}):
            raise SystemExit(f"missing column '{need}'")
    example = any("EXAMPLE" in (r.get("note") or "").upper() for r in rows)
    if example:
        print("! This is the EXAMPLE test set shipped with the code - replace it with your own questions before "
              "quoting any number.")
    settings = load_settings()
    a = Assistant(settings, log=not args.no_log)
    judge = None
    if args.llm_judge:
        judge = LLMClient(settings.llm_provider, settings.llm_model)
        if judge.provider == "extractive":
            print("! --llm-judge needs ASSISTANT_LLM_PROVIDER=anthropic|openai; judge skipped")
            judge = None
    # warm-up: load index, embedder, database (not timed)
    a.backend
    a.rag.retrieve("warm up")

    results, lat = [], {"rag": [], "structured": [], "policy": []}
    faith_micro = [0, 0]
    faith_rows, judge_rows = [], []
    for r in rows:
        q, typ, exp = r["question"], r["type"].strip().lower(), r["expected_answer_or_sql_result"]
        resp = a.ask(q)
        rec = {"question": q, "type": typ, "route": resp.route, "template": resp.template or "",
               "refused": resp.refused, "s_max": resp.s_max, "latency_ms": round(resp.latency_ms, 1),
               "answer": resp.answer.replace("\n", " | ")[:400]}
        lat.setdefault(resp.route, []).append(resp.latency_ms)
        if typ == "rag":
            rec["answered"] = not resp.refused
            if not resp.refused:
                ev = " ".join(h["text"] for h in resp.retrieved)
                claims = split_claims(resp.answer)
                sup = [claim_supported(c, ev, args.support_threshold) for c in claims]
                rec["claims"], rec["claims_supported"] = len(claims), int(sum(sup))
                faith_micro[0] += sum(sup); faith_micro[1] += len(claims)
                if claims:
                    faith_rows.append(sum(sup) / len(claims))
                if judge:
                    jv = [llm_judge(judge, c, ev) for c in claims]
                    jv = [v for v in jv if v is not None]
                    if jv:
                        judge_rows.append(sum(jv) / len(jv))
                        rec["judge_supported_share"] = round(sum(jv) / len(jv), 3)
                ew, aw = content_words(exp), content_words(resp.answer)
                rec["reference_overlap"] = round(len(ew & aw) / len(ew), 3) if ew else ""
        elif typ == "oos":
            rec["correct"] = bool(resp.refused)
        elif typ == "structured":
            ok = False
            if resp.route == "structured" and not resp.refused:
                if exp.strip().upper().startswith("SELECT"):
                    ref = a.backend.reference(exp)
                    ok = compare_rows(resp.rows, ref, exp)
                elif exp.strip().startswith("["):
                    ids = json.loads(exp)
                    ok = [x["segment_id"] for x in resp.rows] == ids
                un_ok, sim_ok = rule_checks(resp)
                rec["uninspected_rule_ok"], rec["simulated_tag_ok"] = un_ok, sim_ok
            rec["correct"] = ok
        results.append(rec)

    n_rag = sum(1 for r in results if r["type"] == "rag")
    n_oos = sum(1 for r in results if r["type"] == "oos")
    n_st = sum(1 for r in results if r["type"] == "structured")
    refused_rag = sum(1 for r in results if r["type"] == "rag" and not r["answered"])
    oos_ok = sum(1 for r in results if r["type"] == "oos" and r["correct"])
    st_ok = sum(1 for r in results if r["type"] == "structured" and r["correct"])
    st_rules = [r for r in results if r["type"] == "structured" and "uninspected_rule_ok" in r]
    summary = [
        ("rag_faithfulness_claim_level", pct(faith_micro[0], faith_micro[1]), faith_micro[1]),
        ("rag_faithfulness_answer_mean", float(np.mean(faith_rows)) if faith_rows else float("nan"), len(faith_rows)),
        ("rag_llm_judge_supported_share", float(np.mean(judge_rows)) if judge_rows else float("nan"), len(judge_rows)),
        ("oos_rejection_rate", pct(oos_ok, n_oos), n_oos),
        ("false_rejection_rate", pct(refused_rag, n_rag), n_rag),
        ("structured_execution_accuracy", pct(st_ok, n_st), n_st),
        ("structured_uninspected_rule_compliance", pct(sum(r["uninspected_rule_ok"] for r in st_rules), len(st_rules)), len(st_rules)),
        ("structured_simulated_tag_compliance", pct(sum(r["simulated_tag_ok"] for r in st_rules), len(st_rules)), len(st_rules)),
    ]
    for route, v in lat.items():
        if v:
            summary += [(f"latency_median_ms_{route}", float(np.median(v)), len(v)),
                        (f"latency_p95_ms_{route}", float(np.percentile(v, 95)), len(v))]

    # ---- save ------------------------------------------------------------------------------------------------
    res_path, sum_path, fig_path = (C.OUT / n for n in ("assistant_eval_results.csv", "assistant_eval_summary.csv",
                                                        "assistant_eval_summary.png"))
    keys = sorted({k for r in results for k in r}, key=lambda k: ["question", "type", "route", "template"].index(k)
                  if k in ("question", "type", "route", "template") else 9)
    with open(res_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(results)
    with open(sum_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "n"]); w.writerows([(m, "" if np.isnan(v) else round(v, 4), n) for m, v, n in summary])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    names = ["RAG faithfulness\n(claim-level)", "OOS rejection", "False rejection\n(lower = better)", "Structured\nexec. accuracy"]
    vals = [summary[0][1], summary[3][1], summary[4][1], summary[5][1]]
    ns = [summary[0][2], n_oos, n_rag, n_st]
    cols = ["#2a9d8f", "#2a9d8f", "#e76f51", "#2a9d8f"]
    bars = ax[0].bar(names, [0 if np.isnan(v) else v for v in vals], color=cols)
    for b, v, n in zip(bars, vals, ns):
        ax[0].text(b.get_x() + b.get_width() / 2, (0 if np.isnan(v) else v) + 0.02, f"{v:.0%}\n(n={n})", ha="center", fontsize=9)
    ax[0].set_ylim(0, 1.18); ax[0].set_ylabel("rate"); ax[0].set_title("Quality metrics")
    routes = [r for r in lat if lat[r]]
    x = np.arange(len(routes))
    med = [np.median(lat[r]) for r in routes]; p95 = [np.percentile(lat[r], 95) for r in routes]
    ax[1].bar(x - 0.2, med, 0.4, label="median", color="#264653"); ax[1].bar(x + 0.2, p95, 0.4, label="p95", color="#e9c46a")
    ax[1].set_xticks(x, [f"{r}\n(n={len(lat[r])})" for r in routes]); ax[1].set_ylabel("latency (ms)")
    ax[1].set_title("Latency per route"); ax[1].legend()
    tag = []
    if example:
        tag.append("EXAMPLE test set")
    if U.is_simulated():
        tag.append(U.SIM_TAG)
    fig.suptitle("Research Assistant evaluation" + (f"   [{' | '.join(tag)}]" if tag else ""), fontsize=11)
    fig.tight_layout(); fig.savefig(fig_path, dpi=170); plt.close(fig)

    print(f"{'metric':42s} {'value':>8s}  n")
    for m, v, n in summary:
        print(f"{m:42s} {'n/a' if np.isnan(v) else (f'{v:.3f}' if 'latency' not in m else f'{v:.1f}'):>8s}  {n}")
    bad = [r for r in results if r["type"] != "rag" and not r.get("correct")]
    print(f"\nfailures (oos answered / structured mismatch): {len(bad)}")
    for r in bad[:8]:
        print(f"  [{r['type']}] {r['question']}  -> route={r['route']} refused={r['refused']}")
    print("saved:", res_path.name, sum_path.name, fig_path.name, "in", C.OUT)


if __name__ == "__main__":
    sys.exit(main())
