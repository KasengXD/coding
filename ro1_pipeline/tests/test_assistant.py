"""
Unit tests for the Research Assistant (offline, no model download, no API calls):
    python -m pytest tests -q
Covers: router, out-of-scope gate, parameter validation / SQL safety, [Simulated] rule, un-inspected rule,
read-only behaviour, chunking, vector store, LLM wrapper, calibration and evaluation helpers.
"""
import csv
import hashlib
import re
import sys
import types

import numpy as np
import pandas as pd
import pytest

from assistant import evaluate_assistant as EV
from assistant.calibrate_threshold import main as calibrate_main, scan
from assistant.chunking import chunk_source, split_markdown_sections
from assistant.common import apply_simulated_tag
from assistant.embeddings import HashingEmbedder
from assistant.engine import Assistant
from assistant.llm import SYSTEM_PROMPT, LLMClient, LLMError
from assistant.rag import RagPipeline, build_prompt
from assistant.router import Router
from assistant.settings import load_settings
from assistant.structured import (INTENTS, DataBackend, ParamError, assert_read_only, build_templates, validate_params)
from assistant.vector_store import VectorStore

TABLE = "final_segment_risk"


# ----------------------------------------------------------------------------- fixtures
def make_table(simulated=True):
    rows = [  # segment_id, R_s, tier, inspected, evidence
        ("SEG0001", 0.80, "Critical", True, 1.0), ("SEG0002", 0.55, "High", True, 1.0),
        ("SEG0003", 0.15, "Low", False, 0.58),    ("SEG0004", 0.10, "Low", True, 1.0),
        ("SEG0005", 0.30, "Moderate", True, 1.0), ("SEG0006", 0.12, "Low", False, 0.58),
    ]
    return pd.DataFrame({
        "segment_id": [r[0] for r in rows], "length_m": 500.0, "E_s": 0.2, "D_s": [0.5 if r[3] else np.nan for r in rows],
        "T_s": 0.3, "H_s": 0.1, "P_s": 0.2, "R_s": [r[1] for r in rows], "risk_tier": [r[2] for r in rows],
        "rank_R_s": range(1, 7), "uav_inspected": [r[3] for r in rows], "n_uav_tiles": [3 if r[3] else 0 for r in rows],
        "evidence_weight": [r[4] for r in rows], "low_coverage": False, "simulated": simulated})


@pytest.fixture
def settings(tmp_path):
    return load_settings(embedding_backend="hashing", tau=0.2, index_dir=tmp_path / "idx",
                         query_log=tmp_path / "log.csv", kb_sources=[])


@pytest.fixture
def csv_path(tmp_path):
    p = tmp_path / "final_segment_risk.csv"
    make_table().to_csv(p, index=False)
    return p


@pytest.fixture
def backend(settings, csv_path):
    return DataBackend(settings, csv_path=csv_path)


class MockLLM:
    name = "mock"

    def __init__(self):
        self.calls = 0

    def generate(self, system, user, excerpts=None, question=""):
        self.calls += 1
        return "The Brier score and calibration plots are used [§3.2 Evaluation]."

    def _extractive(self, q, ex):
        return "extractive"


class FakeEmb:
    name = "fake"

    def encode(self, texts):
        return np.ones((len(texts), 4), "float32") / 2


class FakeStore:
    def __init__(self, score, simulated=False):
        self.score, self.sim = score, simulated

    def search(self, qvec, k):
        return [({"label": "§3.2 Evaluation", "section_number": "3.2", "text": "Brier score and calibration plots.",
                  "chunk_id": "c1", "simulated": self.sim}, self.score)]


def rag(settings, score, simulated=False, llm=None):
    return RagPipeline(settings, FakeEmb(), FakeStore(score, simulated), llm or MockLLM())


# ============================================================================= router
@pytest.mark.parametrize("q,sid", [("Show SEG0012", "SEG0012"), ("what about seg 12?", "SEG0012"),
                                   ("details of SEG-7 please", "SEG0007"), ("Compare seg0001 and SEG0002", "SEG0001")])
def test_router_segment_id(settings, q, sid):
    d = Router(settings).route(q)
    assert (d.route, d.intent) == ("structured", "segment_by_id") and d.params["segment_ids"][0] == sid


@pytest.mark.parametrize("q,tier", [("List all High risk segments", "High"), ("Which segments are Critical?", "Critical"),
                                    ("show low risk segments", "Low"), ("segments in the Moderate tier", "Moderate")])
def test_router_tier_in_data_context(settings, q, tier):
    d = Router(settings).route(q)
    assert (d.route, d.intent, d.params["risk_tier"]) == ("structured", "list_by_risk_class", tier)


@pytest.mark.parametrize("q", ["What is a high risk segment?", "What is the high resolution target for UAV images?",
                               "Explain the low cost of Sentinel-2 data", "How is R_s calculated?"])
def test_router_tier_words_in_definitions_go_to_rag(settings, q):
    assert Router(settings).route(q).route == "rag"


@pytest.mark.parametrize("q", ["Which segments were not inspected by the UAV?", "list uninspected segments",
                               "segments without UAV coverage", "which segments did the UAV not fly",
                               "show segments with uav_inspected = false", "unflown segments"])
def test_router_uninspected_terms(settings, q):
    d = Router(settings).route(q)
    assert (d.route, d.intent) == ("structured", "list_uninspected") and d.params["uav_flag"] is False


def test_router_top_n_and_count(settings):
    r = Router(settings)
    assert r.route("Top 7 segments by R_s").params["limit"] == 7
    assert r.route("What are the three highest risk segments?").params["limit"] == 3
    assert r.route("How many segments are in each risk tier?").intent == "count_by_class"
    assert r.route("how many segments are not inspected").params["uav_focus"] is True


@pytest.mark.parametrize("q", ["Is it safe to operate SEG0012?", "Should we shut down the pipeline?",
                               "Can we keep operating this segment?", "What is the remaining life of SEG0003?",
                               "Should I repair the pipe at SEG0004 now?", "Do we need to evacuate the area?"])
def test_router_refuses_safety_decisions(settings, q):
    d = Router(settings).route(q)
    assert (d.route, d.intent) == ("policy", "safety_decision")


@pytest.mark.parametrize("q", ["Update R_s for SEG0001 to 0.9", "Please recompute the AHP weights", "delete segment SEG0003",
                               "Can you change the risk tier of SEG0002?", "rerun script 11"])
def test_router_refuses_data_changes(settings, q):
    d = Router(settings).route(q)
    assert (d.route, d.intent) == ("policy", "data_change")


@pytest.mark.parametrize("q", ["Can we replace XGBoost with LightGBM in the model comparison?", "Should we use a larger tile size?",
                               "Do we repair missing data by imputation?"])
def test_router_methodology_questions_with_action_verbs_are_not_refused(settings, q):
    assert Router(settings).route(q).route == "rag"


@pytest.mark.parametrize("q", ["What is the capital of France?", "How are AHP weights checked?", "Explain event capture"])
def test_router_everything_else_is_rag(settings, q):
    assert Router(settings).route(q).route == "rag"


# ============================================================================= out-of-scope gate
def test_gate_refuses_below_tau_and_never_calls_generator(settings):
    llm = MockLLM()
    r = rag(settings, 0.19, llm=llm).answer("anything")
    assert r.refused and r.answer == settings.refusal_text == "This question is outside the scope of this research."
    assert llm.calls == 0 and r.generator.startswith("none")


def test_gate_passes_at_or_above_tau(settings):
    llm = MockLLM()
    assert not rag(settings, 0.20, llm=llm).answer("q").refused          # boundary: s_max == tau passes
    assert not rag(settings, 0.90, llm=llm).answer("q").refused
    assert llm.calls == 2


def test_gate_uses_configured_tau(settings):
    llm = MockLLM()
    settings.tau = 0.5
    assert rag(settings, 0.45, llm=llm).answer("q").refused and llm.calls == 0


def test_default_tau_is_035_in_shipped_config():
    assert load_settings().tau == 0.35


def test_answer_always_names_a_section(settings):
    class Plain(MockLLM):
        def generate(self, *a, **k):
            self.calls += 1
            return "Calibration uses Brier scores."
    assert "§3.2 Evaluation" in rag(settings, 0.9, llm=Plain()).answer("q").answer


# ============================================================================= parameter validation / SQL safety
@pytest.mark.parametrize("bad", ["SEG0001'; DROP TABLE x;--", "SEG1", "SEG0001 OR 1=1", "seg0001", "", None, 5, "SEG00012"])
def test_segment_id_whitelist(settings, bad):
    with pytest.raises(ParamError):
        validate_params("segment_by_id", {"segment_ids": [bad]}, settings)


def test_other_params_whitelisted(settings):
    for intent, p in [("list_by_risk_class", {"risk_tier": "High'; --", "limit": 5}), ("list_by_risk_class", {"risk_tier": "high", "limit": 5}),
                      ("top_n_by_rs", {"limit": 0}), ("top_n_by_rs", {"limit": 51}), ("top_n_by_rs", {"limit": "5"}),
                      ("top_n_by_rs", {"limit": True}), ("list_uninspected", {"uav_flag": True, "limit": 5}),
                      ("list_uninspected", {"uav_flag": "false", "limit": 5}), ("drop_table", {})]:
        with pytest.raises(ParamError):
            validate_params(intent, p, settings)
    ok = validate_params("top_n_by_rs", {"limit": 50}, settings)
    assert ok["limit"] == 50


def test_templates_are_select_only_with_bound_parameters_only(backend):
    tpl = backend.templates
    assert set(INTENTS) <= set(tpl)
    for name, sql in tpl.items():
        assert_read_only(sql)
        assert ";" not in sql and "'" not in sql, name                     # no literals, no stacked statements
        assert not re.search(r"\{|\}|%s|%\(", sql), name                   # no leftover formatting
    expected = {"segment_by_id": {"segment_id"}, "list_by_risk_class": {"risk_tier", "limit"},
                "list_uninspected": {"uav_flag", "limit"}, "top_n_by_rs": {"limit"}, "count_by_class": set()}
    for name, params in expected.items():
        assert set(re.findall(r":([a-z_]+)", tpl[name])) == params


@pytest.mark.parametrize("sql", ["DELETE FROM t", "UPDATE t SET a=1", "SELECT 1; DROP TABLE t", "DROP TABLE t",
                                 "INSERT INTO t VALUES (1)", "PRAGMA query_only=OFF", "SELECT 1 -- x; ATTACH x"])
def test_read_only_guard(sql):
    with pytest.raises(PermissionError):
        assert_read_only(sql)


def test_sql_injection_through_the_assistant_leaves_data_intact(settings, backend, csv_path):
    before = hashlib.md5(csv_path.read_bytes()).hexdigest()
    a = Assistant(settings, backend=backend, log=False)
    r = a.ask("Show SEG0001'; DROP TABLE final_segment_risk;--")
    assert r.route == "structured" and r.params["validated"]["segment_ids"] == ["SEG0001"]
    assert len(backend.run("top_n_by_rs", {"limit": 6})[0]) == 6
    assert hashlib.md5(csv_path.read_bytes()).hexdigest() == before


def test_database_connection_is_read_only(backend):
    from sqlalchemy import text
    with pytest.raises(Exception):
        with backend.engine.connect() as c:
            c.execute(text(f'DELETE FROM "{TABLE}"'))


def test_assistant_never_modifies_data_or_touches_backend_for_policy(settings, backend, csv_path):
    before = hashlib.md5(csv_path.read_bytes()).hexdigest()

    class Boom:
        def __getattr__(self, n):
            raise AssertionError("backend must not be used for policy refusals")
    a = Assistant(settings, backend=Boom(), log=False)
    for q in ("Update R_s for SEG0001 to 0.9", "Is it safe to operate SEG0001?", "recompute R_s"):
        assert a.ask(q).route == "policy"
    assert hashlib.md5(csv_path.read_bytes()).hexdigest() == before
    assert not any(hasattr(Assistant, n) for n in ("update", "write", "delete", "recompute"))


# ============================================================================= [Simulated] rule
def test_simulated_tag_helper_is_idempotent():
    assert apply_simulated_tag("x", True) == "x [Simulated]"
    assert apply_simulated_tag("x [Simulated]", True) == "x [Simulated]"
    assert apply_simulated_tag("x", False) == "x"


@pytest.mark.parametrize("q", ["Show SEG0002", "List all High risk segments", "Top 3 segments by R_s",
                               "How many segments are in each risk tier?", "Which segments were not inspected by the UAV?"])
def test_structured_answer_ends_with_simulated_when_rows_are_synthetic(settings, backend, q):
    r = Assistant(settings, backend=backend, log=False).ask(q)
    assert r.simulated and r.answer.rstrip().endswith("[Simulated]")


def test_no_simulated_tag_for_real_rows(settings, tmp_path):
    p = tmp_path / "real.csv"
    make_table(simulated=False).to_csv(p, index=False)
    a = Assistant(settings, backend=DataBackend(settings, csv_path=p), log=False)
    for q in ("Show SEG0002", "Top 3 segments by R_s", "How many segments are in each risk tier?"):
        r = a.ask(q)
        assert not r.simulated and "[Simulated]" not in r.answer


def test_one_simulated_row_is_enough(settings, tmp_path):
    df = make_table(simulated=False)
    df.loc[df.segment_id == "SEG0002", "simulated"] = True
    p = tmp_path / "mixed.csv"
    df.to_csv(p, index=False)
    a = Assistant(settings, backend=DataBackend(settings, csv_path=p), log=False)
    assert a.ask("Top 3 segments by R_s").answer.endswith("[Simulated]")       # SEG0001, SEG0002 ... in top 3
    assert not a.ask("Show SEG0001").answer.endswith("[Simulated]")


def test_rag_simulated_chunk_gets_tag_and_real_chunk_does_not(settings):
    assert rag(settings, 0.9, simulated=True).answer("q").answer.endswith("[Simulated]")
    assert "[Simulated]" not in rag(settings, 0.9, simulated=False).answer("q").answer


def test_refusals_carry_no_simulated_tag(settings, backend):
    a = Assistant(settings, backend=backend, log=False)
    assert "[Simulated]" not in a.ask("Is it safe to operate SEG0001?").answer


# ============================================================================= un-inspected rule
UNINSPECTED = ("SEG0003", "SEG0006")


def _lines(answer, sid):
    return [l for l in answer.split("\n") if l.strip().lstrip("-0123456789. ").startswith(sid)]


@pytest.mark.parametrize("q", ["List Low risk segments", "Which segments were not inspected by the UAV?",
                               "Top 6 segments by R_s", "Show SEG0003", "Show SEG0006"])
def test_uninspected_is_never_reported_as_low_risk(settings, backend, q):
    ans = Assistant(settings, backend=backend, log=False).ask(q).answer
    for sid in UNINSPECTED:
        for ln in _lines(ans, sid):
            assert "NOT INSPECTED" in ln
            assert not re.search(r"\b(?:Low|Moderate|High|Critical) \(R_s", ln)          # no tier is printed for them


def test_low_tier_list_separates_inspected_from_uninspected(settings, backend):
    ans = Assistant(settings, backend=backend, log=False).ask("List Low risk segments").answer
    head, tail = ans.split("NOT INSPECTED by UAV (", 1)
    assert "SEG0004" in head and "SEG0003" not in head and "SEG0006" not in head
    assert "SEG0003" in tail and "SEG0006" in tail


def test_counts_do_not_fold_uninspected_into_tiers(settings, backend):
    ans = Assistant(settings, backend=backend, log=False).ask("How many segments are in each risk tier?").answer
    assert "Low 1" in ans and "Not inspected by UAV: 2" in ans and "Total: 6" in ans      # Low = only SEG0004


# ============================================================================= logging
def test_query_log_has_required_fields(settings, backend):
    a = Assistant(settings, backend=backend, rag=rag(settings, 0.9), log=True)
    a.ask("Show SEG0001")
    a.ask("What are calibration plots?")
    df = pd.read_csv(settings.query_log)
    for col in ("timestamp", "route", "s_max", "retrieved_sections", "parameters", "answer", "latency_ms"):
        assert col in df
    assert list(df.route) == ["structured", "rag"] and df.latency_ms.gt(0).all()
    assert "§3.2 Evaluation" in df.retrieved_sections.iloc[1]


# ============================================================================= chunking / store
MD = """# Title block
Author: someone

## CHAPTER 3: METHOD

### 3.1 Alpha method
The alpha method uses AHP weights. It is described here in a sentence of reasonable length.

### 3.2 Evaluation
Evaluation uses several metrics for the model outputs and the risk index.

#### Table 3.4: Metrics
| Domain | Measure |
| :--- | :--- |
| Segmentation | mIoU |
| Calibration | Brier score |

After the table there is explanatory prose that belongs to the evaluation section itself.

### ABSTRACT
Placeholder text that should be excluded from the knowledge base entirely.
"""


def test_chunking_keeps_section_number_title_and_attributes_table_prose(tmp_path):
    p = tmp_path / "t.md"
    p.write_text(MD)
    ch = chunk_source(p, "markdown", "thesis", exclude_title_regex="^ABSTRACT$", skip_title_block=True)
    labels = [c["label"] for c in ch]
    assert "§3.1 Alpha method" in labels and "§3.2 Evaluation" in labels and "Table 3.4: Metrics" in labels
    assert not any("ABSTRACT" in l or "Title block" in l for l in labels) and not any("Placeholder" in c["text"] for c in ch)
    prose = [c for c in ch if "explanatory prose" in c["text"]][0]
    assert prose["label"] == "§3.2 Evaluation" and prose["section_number"] == "3.2"
    assert all(c["section_number"] and c["section_title"] for c in ch)


def test_long_sections_split_with_overlap(tmp_path):
    sent = " ".join(f"Sentence number {i} has some words in it." for i in range(60))
    p = tmp_path / "long.md"
    p.write_text(f"### 1.1 Long\n{sent}\n")
    ch = chunk_source(p, "markdown", "x", max_words=60, overlap_words=15)
    assert len(ch) > 3 and all(c["label"] == "§1.1 Long" for c in ch) and max(len(c["text"].split()) for c in ch) <= 80


def test_vectors_are_normalised_and_inner_product_is_cosine(tmp_path):
    p = tmp_path / "t.md"
    p.write_text(MD)
    ch = chunk_source(p, "markdown", "t", skip_title_block=True)
    emb = HashingEmbedder()
    st = VectorStore.build(ch, emb)
    q = emb.encode(["Brier score calibration"])
    assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5)
    hits = st.search(q, 3)
    ref = emb.encode([c["embed_text"] for c in ch]) @ q[0]
    assert hits[0][1] == pytest.approx(float(ref.max()), abs=1e-5) and all(-1.0001 <= s <= 1.0001 for _, s in hits)
    st.save(tmp_path / "ix")
    st2 = VectorStore.load(tmp_path / "ix", "hashing")
    assert st2.search(q, 1)[0][0]["chunk_id"] == hits[0][0]["chunk_id"]
    with pytest.raises(Exception):
        VectorStore.load(tmp_path / "ix", "other-model")


# ============================================================================= LLM wrapper
def test_llm_config_errors(monkeypatch):
    with pytest.raises(LLMError):
        LLMClient("nonsense")
    with pytest.raises(LLMError):
        LLMClient("anthropic")                       # model must come from the environment
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError):
        LLMClient("anthropic", "some-model").generate("s", "u")


def test_llm_failure_falls_back_to_extractive(settings, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = RagPipeline(settings, FakeEmb(), FakeStore(0.9), LLMClient("anthropic", "m")).answer("What are calibration plots?")
    assert not r.refused and "extractive" in r.generator and "LLM call failed" in r.note


def test_anthropic_call_uses_env_key_model_and_grounding_prompt(monkeypatch):
    seen = {}

    class FakeMessages:
        def create(self, **kw):
            seen.update(kw)
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=" ok [§3.2] ")])

    class FakeClient:
        def __init__(self, api_key):
            seen["key"] = api_key
            self.messages = FakeMessages()
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=FakeClient))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k-from-env")
    out = LLMClient("anthropic", "model-x").generate(SYSTEM_PROMPT, "user text")
    assert out == "ok [§3.2]" and seen["key"] == "k-from-env" and seen["model"] == "model-x"
    assert "ONLY" in seen["system"] and "excerpts do not contain the answer" in seen["system"]


def test_prompt_contains_labels_and_question():
    hits = [({"label": "§3.6 Evaluation", "text": "Brier score."}, 0.8)]
    p = build_prompt("How is calibration judged?", hits)
    assert "§3.6 Evaluation" in p and "How is calibration judged?" in p and "only the excerpts" in p
    assert "safety" in SYSTEM_PROMPT.lower() and "cite" in SYSTEM_PROMPT.lower()


# ============================================================================= calibration + evaluation helpers
def test_scan_finds_separating_threshold():
    tau, _ = scan([0.1, 0.15, 0.2, 0.5, 0.6, 0.7], [1, 1, 1, 0, 0, 0])
    assert 0.2 < tau < 0.5
    tau2, rows = scan([0.1, 0.4, 0.2, 0.5, 0.6, 0.7], [1, 1, 1, 0, 0, 0], max_frr=0.0)
    assert [r for r in rows if abs(r[0] - tau2) < 1e-9][0][2] == 0.0


def test_calibration_refuses_overlap_with_test_set(tmp_path):
    val, test = tmp_path / "v.csv", tmp_path / "t.csv"
    val.write_text("question,label\nWhat is AHP?,in_scope\nWho won?,out_of_scope\n")
    test.write_text("question,type,expected_answer_or_sql_result\nwhat is AHP,rag,x\n")
    with pytest.raises(SystemExit, match="test set"):
        calibrate_main(["--val", str(val), "--test", str(test)])


def test_claim_support_check():
    ev = "The Brier score and calibration plots measure probability calibration. Buffers are 10 m, 50 m and 100 m."
    assert EV.claim_supported("Calibration is assessed with the Brier score and calibration plots", ev)
    assert not EV.claim_supported("Calibration is assessed with the Brier score and 25 calibration plots", ev)   # unsupported number
    assert not EV.claim_supported("The pipeline is monitored by autonomous submarines every week", ev)
    assert EV.split_claims("From the retrieved excerpts: Brier scores are used here. [§3.6] [Simulated]") == ["Brier scores are used here."]


def test_structured_result_comparison():
    got = [{"segment_id": "A", "R_s": 0.5000001, "uav_inspected": True}, {"segment_id": "B", "R_s": 0.4, "uav_inspected": False}]
    ref = [{"segment_id": "B", "R_s": 0.4}, {"segment_id": "A", "R_s": 0.5}]
    assert EV.compare_rows(got, ref, "SELECT 1")                                   # unordered reference
    assert not EV.compare_rows(got, ref, "SELECT 1 ORDER BY x")                    # ordered reference
    assert not EV.compare_rows(got, [{"segment_id": "A", "missing_col": 1}], "SELECT 1")


# ============================================================================= optional: real PostgreSQL / PostGIS
@pytest.mark.skipif(not __import__("os").environ.get("ASSISTANT_TEST_DB_URI"),
                    reason="set ASSISTANT_TEST_DB_URI (read-only role, table final_segment_risk) to run")
def test_postgres_backend_matches_csv_backend(settings, csv_path):
    import os
    pg = DataBackend(load_settings(embedding_backend="hashing", kb_sources=[], db_uri=os.environ["ASSISTANT_TEST_DB_URI"]))
    assert pg.kind == "postgis"
    csv_ = DataBackend(settings, csv_path=csv_path)
    assert pg.known_ids and csv_.known_ids
    from sqlalchemy import text
    with pytest.raises(Exception):
        with pg.engine.connect() as c:
            c.execute(text(f'DELETE FROM "{TABLE}"'))


# ============================================================================= low-memory embedding (Windows OOM report)
class _MemModel:
    """Fake SentenceTransformer that fails like the user's PC when asked for more than `limit` texts at once."""
    def __init__(self, limit, msg="[enforce fail at alloc_cpu.cpp:117] data. DefaultCPUAllocator: not enough memory: "
                                  "you tried to allocate 50331648 bytes."):
        self.limit, self.msg, self.calls = limit, msg, []

    def encode(self, texts, batch_size=None, **kw):
        self.calls.append(len(texts))
        if len(texts) > self.limit:
            raise RuntimeError(self.msg)
        return np.tile(np.arange(1, 5, dtype="float32"), (len(texts), 1))


def _st(model, batch_size=32):
    from assistant.embeddings import SentenceTransformerEmbedder
    e = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)       # skip the real model download
    e.name, e.model, e.batch_size, e.dim = "fake", model, batch_size, 4
    return e


def test_embedder_halves_batch_on_memory_error_and_keeps_order():
    m = _MemModel(limit=4)
    e = _st(m, batch_size=32)
    v = e.encode([f"t{i}" for i in range(20)])
    assert v.shape == (20, 4) and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert m.calls[:4] == [20, 16, 8, 4]                                  # 20 texts -> halved 16 -> 8 -> 4 until it fits
    assert e.batch_size == 4 and all(c <= 4 for c in m.calls[3:]) and sum(m.calls[3:]) == 20   # every text encoded once


def test_embedder_gives_clear_error_when_even_one_text_does_not_fit():
    with pytest.raises(RuntimeError, match="Out of memory even with batch size 1"):
        _st(_MemModel(limit=0), batch_size=4).encode(["a", "b"])


def test_embedder_does_not_hide_other_errors():
    with pytest.raises(RuntimeError, match="something else"):
        _st(_MemModel(limit=0, msg="something else broke"), batch_size=4).encode(["a"])


def test_default_batch_size_is_small():
    assert load_settings().embedding_batch_size == 8
