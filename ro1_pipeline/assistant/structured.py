"""
assistant/structured.py - STRUCTURED LOOKUP route.

The language model NEVER writes SQL. Only the fixed templates below exist; the router extracts parameters with
regex, every parameter is validated against a whitelist, and values reach the database ONLY as bound parameters
(":name"). Table and column names are constants of this file (the table name comes from the config and must be a
plain identifier).

Templates:  segment_by_id | list_by_risk_class | list_uninspected | top_n_by_rs | count_by_class

Backends (same templates in both):
  1. PostGIS / PostgreSQL via ASSISTANT_DB_URI (use a READ-ONLY role, see assistant/sql/create_readonly_role.sql;
     the connection additionally sets default_transaction_read_only=on)
  2. fallback: final_segment_risk.csv loaded into an in-memory SQLite database (PRAGMA query_only=ON), so the
     CSV is queried with the very same SQL templates.

Presentation rules (enforced in the formatter):
  * a segment with uav_inspected = False is reported as "NOT INSPECTED by UAV" - never as low risk, and no risk
    tier is printed for it;
  * if any returned row has simulated = True, the answer ends with "[Simulated]".
"""
import math
import re
from decimal import Decimal

from assistant.common import apply_simulated_tag, cite_ids

COLUMNS = ["segment_id", "length_m", "E_s", "D_s", "T_s", "H_s", "P_s", "R_s", "risk_tier", "rank_R_s",
           "uav_inspected", "n_uav_tiles", "evidence_weight", "low_coverage", "simulated"]
REQUIRED = {"segment_id", "R_s", "risk_tier", "uav_inspected"}
BOOL_COLS = {"uav_inspected", "low_coverage", "simulated"}
INTENTS = ("segment_by_id", "list_by_risk_class", "list_uninspected", "top_n_by_rs", "count_by_class")
ORDER_RS = '(CASE WHEN "R_s" IS NULL THEN 1 ELSE 0 END), "R_s" DESC, "segment_id"'
DISCLAIMER = ("Screening scores support inspection prioritisation only; they are not engineering safety decisions.")


class ParamError(ValueError):
    """A parameter failed whitelist validation."""


def build_templates(cols, table):
    sel = ", ".join(f'"{c}"' for c in cols)
    t = f'"{table}"'
    count_cols = '"risk_tier", "uav_inspected"' + (', "simulated"' if "simulated" in cols else "")
    return {
        "segment_by_id": f'SELECT {sel} FROM {t} WHERE "segment_id" = :segment_id',
        "list_by_risk_class": f'SELECT {sel} FROM {t} WHERE "risk_tier" = :risk_tier ORDER BY {ORDER_RS} LIMIT :limit',
        "list_uninspected": f'SELECT {sel} FROM {t} WHERE "uav_inspected" = :uav_flag ORDER BY {ORDER_RS} LIMIT :limit',
        "top_n_by_rs": f'SELECT {sel} FROM {t} ORDER BY {ORDER_RS} LIMIT :limit',
        "count_by_class": f'SELECT {count_cols}, COUNT(*) AS n FROM {t} GROUP BY {count_cols} ORDER BY {count_cols}',
        "_known_ids": f'SELECT "segment_id" FROM {t}',
    }


def assert_read_only(sql):
    s = sql.strip().rstrip(";").strip()
    if not re.match(r"(?is)^select\b", s) or ";" in s or re.search(r"(?i)\b(insert|update|delete|drop|alter|attach|pragma|create|truncate|grant)\b", s):
        raise PermissionError("Only single read-only SELECT statements are allowed.")


# ----------------------------------------------------------------------------- validation
def validate_params(intent, params, settings):
    """-> dict of cleaned values. Raises ParamError. Values are later bound, never formatted into SQL."""
    if intent not in INTENTS:
        raise ParamError(f"unknown template '{intent}'")
    wl = re.compile(settings.segment_id_whitelist_regex)
    out = {}
    if intent == "segment_by_id":
        ids = params.get("segment_ids") or []
        if not ids or len(ids) > 5:
            raise ParamError("give between 1 and 5 segment IDs")
        for sid in ids:
            if not isinstance(sid, str) or not wl.fullmatch(sid):
                raise ParamError(f"'{str(sid)[:30]}' is not a valid segment_id")
        out["segment_ids"] = list(ids)
    if intent in ("list_by_risk_class",) or (intent == "count_by_class" and params.get("risk_tier")):
        if params.get("risk_tier") not in settings.tiers:
            raise ParamError(f"risk tier must be one of {list(settings.tiers)}")
        out["risk_tier"] = params["risk_tier"]
    if intent == "count_by_class":
        out["risk_tier"] = params.get("risk_tier") if params.get("risk_tier") in settings.tiers else None
        out["uav_focus"] = bool(params.get("uav_focus"))
    if intent == "list_uninspected":
        if params.get("uav_flag") is not False:
            raise ParamError("only uav_inspected = False is supported")
        out["uav_flag"] = False
    if intent in ("list_by_risk_class", "list_uninspected", "top_n_by_rs"):
        n = params.get("limit")
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= settings.max_rows:
            raise ParamError(f"N must be an integer between 1 and {settings.max_rows}")
        out["limit"] = n
    return out


def sql_params_for(intent, clean, segment_id=None):
    """The ONLY values that are sent to the database (as bound parameters)."""
    if intent == "segment_by_id":
        return {"segment_id": segment_id}
    if intent == "list_by_risk_class":
        return {"risk_tier": clean["risk_tier"], "limit": clean["limit"]}
    if intent == "list_uninspected":
        return {"uav_flag": clean["uav_flag"], "limit": clean["limit"]}
    if intent == "top_n_by_rs":
        return {"limit": clean["limit"]}
    return {}


# ----------------------------------------------------------------------------- backend
def _py(v, col):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, Decimal):
        v = float(v)
    if hasattr(v, "item"):
        v = v.item()
    if col in BOOL_COLS:
        return bool(v)
    return v


class DataBackend:
    """PostGIS if ASSISTANT_DB_URI works, else CSV in in-memory SQLite. Read-only either way."""

    def __init__(self, settings, csv_path=None):
        from sqlalchemy import create_engine, text
        from sqlalchemy.pool import StaticPool
        self.s, self.kind, self.note = settings, None, ""
        self.table = settings.db_table
        engine = None
        if settings.db_uri:
            try:
                args = {"options": "-c default_transaction_read_only=on"} if settings.db_uri.startswith("postgres") else {}
                engine = create_engine(settings.db_uri, connect_args=args, pool_pre_ping=True)
                with engine.connect() as c:
                    c.execute(text(f'SELECT 1 FROM "{self.table}" LIMIT 1'))
                self.kind = "postgis" if settings.db_uri.startswith("postgres") else "sql-database"
            except Exception as ex:                                              # noqa: BLE001 -> CSV fallback
                self.note = f"database unavailable ({type(ex).__name__}); using CSV fallback"
                engine = None
        if engine is None:
            engine = self._csv_engine(csv_path, create_engine, StaticPool)
            self.kind = "csv-sqlite"
        self.engine = engine
        with engine.connect() as c:
            keys = list(c.execute(text(f'SELECT * FROM "{self.table}" LIMIT 0')).keys())
        missing = REQUIRED - set(keys)
        if missing:
            raise RuntimeError(f"table '{self.table}' lacks required columns {sorted(missing)}")
        self.columns = [c for c in COLUMNS if c in keys]
        self.templates = build_templates(self.columns, self.table)
        self.known_ids = {r["segment_id"] for r in self._exec(self.templates["_known_ids"], {})}

    def _csv_engine(self, csv_path, create_engine, StaticPool):
        import pandas as pd
        import config as C
        import ro2_utils as U
        path = csv_path or C.P["final_csv"]
        if not path or not __import__("pathlib").Path(path).exists():
            raise FileNotFoundError(f"{path} not found. Run script 11 first (or set ASSISTANT_DB_URI).")
        df = pd.read_csv(path)
        if "simulated" not in df:                                                # older table: derive from the folder flag
            df["simulated"] = U.is_simulated()
        self.csv_path = str(path)
        eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        df.to_sql(self.table, eng, index=False)
        with eng.connect() as c:
            c.exec_driver_sql("PRAGMA query_only = ON")
        return eng

    def _exec(self, sql, params):
        from sqlalchemy import text
        assert_read_only(sql)
        with self.engine.connect() as c:
            res = c.execute(text(sql), params)                                   # bound parameters only
            keys = list(res.keys())
            return [{k: _py(v, k) for k, v in zip(keys, row)} for row in res.fetchall()]

    def run(self, intent, clean):
        """Execute one template with validated params -> (rows, sql, bound_params_list)."""
        sql = self.templates[intent]
        if intent == "segment_by_id":
            rows, bound = [], []
            for sid in clean["segment_ids"]:
                p = sql_params_for(intent, clean, sid)
                bound.append(p)
                rows += self._exec(sql, p)
            return rows, sql, bound
        p = sql_params_for(intent, clean)
        return self._exec(sql, p), sql, [p]

    def reference(self, sql):
        """Evaluation only: run a user-supplied reference SELECT (validated read-only)."""
        assert_read_only(sql)
        return self._exec(sql, {})


# ----------------------------------------------------------------------------- formatting
def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def line(r, with_tier=True):
    sid, rs, ev = r["segment_id"], r.get("R_s"), r.get("evidence_weight")
    extra = " (low satellite coverage)" if r.get("low_coverage") else ""
    if not r.get("uav_inspected"):
        return (f"{sid}: NOT INSPECTED by UAV - no UAV defect evidence; screening score R_s = {_f(rs)} from the other "
                f"pillars only (evidence weight {_f(ev, 2)}); condition unknown, not a low-risk finding{extra}")
    tier = f"{r.get('risk_tier')} (R_s = {_f(rs)})" if with_tier else f"R_s = {_f(rs)}"
    return f"{sid}: {tier}; UAV inspected; evidence weight {_f(ev, 2)}{extra}"


def detail(r):
    sid = r["segment_id"]
    pill = " | ".join(f"{k} {_f(r.get(k))}" if k != "D_s" or r.get("uav_inspected") else "D_s n/a (not inspected)"
                      for k in ("E_s", "D_s", "T_s", "H_s", "P_s") if k in r)
    head = line(r)
    ln = f" Length {_f(r.get('length_m'), 0)} m." if r.get("length_m") is not None else ""
    rk = f" Rank by R_s: {int(r['rank_R_s'])}." if r.get("rank_R_s") is not None and r.get("uav_inspected") else ""
    return f"{head}\n    Pillar scores: {pill}.{ln}{rk}"


def format_answer(intent, clean, rows, backend):
    """-> (answer_text_with_tag, cited_ids, simulated_flag)"""
    parts, ids = [], [r["segment_id"] for r in rows if "segment_id" in r]
    insp = [r for r in rows if r.get("uav_inspected")]
    unin = [r for r in rows if not r.get("uav_inspected")]

    if intent == "segment_by_id":
        found = {r["segment_id"] for r in rows}
        for sid in clean["segment_ids"]:
            if sid not in found:
                parts.append(f"No record found for {sid} in {backend.table}.")
        parts += [detail(r) for r in rows]
    elif intent == "list_by_risk_class":
        tier = clean["risk_tier"]
        parts.append(f"{len(insp)} UAV-inspected segment(s) in the {tier} tier:" if insp
                     else f"No UAV-inspected segment is in the {tier} tier.")
        parts += [f"  - {line(r)}" for r in insp]
        if unin:
            parts.append(f"Also matched but NOT INSPECTED by UAV ({len(unin)}; no tier is reported for them, "
                         "condition unknown):")
            parts += [f"  - {line(r)}" for r in unin]
    elif intent == "list_uninspected":
        parts.append(f"{len(rows)} segment(s) were not inspected by UAV:" if rows
                     else "Every segment has UAV coverage (none is un-inspected).")
        parts += [f"  - {line(r)}" for r in rows]
        if rows:
            parts.append("They have no UAV defect evidence; their R_s is a screening score from satellite, terrain and "
                         "hydrology only and must not be read as low risk.")
    elif intent == "top_n_by_rs":
        parts.append(f"Top {len(rows)} segment(s) by R_s (stored baseline weights):")
        parts += [f"  {i}. {line(r)}" for i, r in enumerate(rows, 1)]
        if unin:
            parts.append(f"Note: {len(unin)} of these were not inspected by UAV; their score is provisional.")
    elif intent == "count_by_class":
        ids = []
        counts, n_unin, total = {}, 0, 0
        for r in rows:
            total += r["n"]
            if r.get("uav_inspected"):
                counts[r["risk_tier"]] = counts.get(r["risk_tier"], 0) + r["n"]
            else:
                n_unin += r["n"]
        order = [t for t in backend.s.tiers if t in counts] + [t for t in counts if t not in backend.s.tiers]
        if clean.get("uav_focus") and not clean.get("risk_tier"):
            parts.append(f"{n_unin} of {total} segments were not inspected by UAV (no risk tier is reported for them).")
        elif clean.get("risk_tier"):
            parts.append(f"{counts.get(clean['risk_tier'], 0)} UAV-inspected segment(s) are in the {clean['risk_tier']} tier "
                         f"(plus {n_unin} not inspected by UAV, which are not counted in any tier; {total} segments in total).")
        else:
            parts.append("UAV-inspected segments by risk tier: " + ", ".join(f"{t} {counts[t]}" for t in order)
                         + f". Not inspected by UAV: {n_unin} (no tier reported). Total: {total}.")
    simulated = any(r.get("simulated") for r in rows) or (not rows and False)
    cite = cite_ids(ids) if ids else "all segments"
    parts.append(f"Source: {backend.table} via {backend.kind}; {cite}.")
    parts.append(DISCLAIMER)
    return apply_simulated_tag("\n".join(parts), simulated), ids, simulated
