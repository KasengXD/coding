"""
assistant/engine.py - the orchestrator: question -> route -> answer (+ log).

    from assistant.engine import Assistant
    a = Assistant();  r = a.ask("Show SEG0012");  print(r.answer, r.route, r.s_max)

The assistant is READ-ONLY: it never changes data, never recomputes R_s and never gives engineering safety decisions.
"""
import time
from dataclasses import dataclass, field

from assistant.query_log import log_query
from assistant.rag import RagPipeline
from assistant.router import Router
from assistant.settings import load_settings
from assistant.structured import DataBackend, ParamError, format_answer, validate_params
from assistant.vector_store import IndexMissingError

POLICY_TEXT = {
    "data_change": ("This assistant is read-only. It cannot change data, re-run analysis scripts or recompute R_s. "
                    "Use the analysis scripts (or the dashboard weight sliders for what-if weights) instead."),
    "safety_decision": ("This assistant cannot give engineering safety or operational decisions. R_s and the risk tiers "
                        "are screening scores for prioritising inspections; decisions about operation, repair or "
                        "shutdown must be made by qualified engineers using inspection data and applicable standards."),
}


@dataclass
class Response:
    question: str
    answer: str
    route: str
    template: str = None
    sql: str = None
    params: dict = field(default_factory=dict)
    s_max: float = None
    tau: float = None
    retrieved: list = field(default_factory=list)       # [{"label","score","chunk_id","simulated","text"}]
    backend: str = ""
    generator: str = ""
    latency_ms: float = 0.0
    refused: bool = False
    simulated: bool = False
    cited: list = field(default_factory=list)
    rows: list = field(default_factory=list)            # raw result rows of a structured query (for evaluation)
    note: str = ""


class Assistant:
    def __init__(self, settings=None, backend=None, rag=None, log=True):
        self.s = settings or load_settings()
        self.router = Router(self.s)
        self._backend, self._rag, self.log = backend, rag, log

    @property
    def backend(self):
        if self._backend is None:
            self._backend = DataBackend(self.s)
        return self._backend

    @property
    def rag(self):
        if self._rag is None:
            self._rag = RagPipeline(self.s)
        return self._rag

    def ask(self, question):
        t0 = time.perf_counter()
        q = (question or "").strip()
        if not q:
            resp = Response(question or "", "Please type a question.", "none")
        elif len(q) > 1000:
            resp = Response(q[:80] + "...", "Please keep the question under 1000 characters.", "none")
        else:
            d = self.router.route(q)
            try:
                resp = getattr(self, "route_" + d.route)(q, d)
            except IndexMissingError as ex:
                resp = Response(q, f"The knowledge index is not available. {ex}", "rag", note=str(ex))
            except FileNotFoundError as ex:
                resp = Response(q, f"The risk table is not available: {ex}", d.route, template=d.intent, note=str(ex))
        resp.latency_ms = (time.perf_counter() - t0) * 1000
        resp.tau = self.s.tau
        if self.log:
            log_query(self.s.query_log, resp)
        return resp

    # ------------------------------------------------------------------ routes
    def route_policy(self, q, d):
        return Response(q, POLICY_TEXT[d.intent], "policy", template=d.intent, refused=True)

    def route_structured(self, q, d):
        try:
            clean = validate_params(d.intent, d.params, self.s)
        except ParamError as ex:
            return Response(q, f"I could not run that lookup: {ex}.", "structured", template=d.intent,
                            params=d.params, refused=True)
        be = self.backend
        rows, sql, bound = be.run(d.intent, clean)
        text, ids, sim = format_answer(d.intent, clean, rows, be)
        return Response(q, text, "structured", template=d.intent, sql=sql, params={"bound": bound, "validated": clean},
                        backend=be.kind + (f" ({be.note})" if be.note else ""), simulated=sim, cited=ids, rows=rows)

    def route_rag(self, q, d):
        r = self.rag.answer(q)
        retrieved = [{"label": c["label"], "score": round(sc, 4), "chunk_id": c["chunk_id"],
                      "simulated": c.get("simulated", False), "text": c["text"]} for c, sc in r.hits]
        return Response(q, r.answer, "rag", s_max=r.s_max, retrieved=retrieved, generator=r.generator,
                        refused=r.refused, simulated=r.simulated, note=r.note,
                        cited=[] if r.refused else list(dict.fromkeys(h["label"] for h in retrieved)))
