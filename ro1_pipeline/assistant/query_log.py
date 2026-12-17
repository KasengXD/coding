"""assistant/query_log.py - append every query to a CSV (stays on your machine)."""
import csv
import json
import time
from pathlib import Path

FIELDS = ["timestamp", "question", "route", "template", "s_max", "retrieved_sections", "parameters", "answer",
          "latency_ms", "simulated"]


def log_query(path, resp):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    row = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "question": resp.question, "route": resp.route,
           "template": resp.template or "", "s_max": "" if resp.s_max is None else round(resp.s_max, 4),
           "retrieved_sections": " | ".join(h["label"] for h in resp.retrieved),
           "parameters": json.dumps(resp.params, default=str), "answer": resp.answer,
           "latency_ms": round(resp.latency_ms, 1), "simulated": resp.simulated}
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
