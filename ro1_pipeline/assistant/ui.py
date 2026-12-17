"""
assistant/ui.py - the "Research Assistant" chat tab for the Streamlit dashboard (13_streamlit_dashboard.py).

 * conversation kept in st.session_state["assistant_history"]
 * the Assistant (FAISS index, embedder, database connection) is cached with st.cache_resource
 * each answer has an expander showing route, s_max vs tau, SQL template / bound parameters, retrieved sections
"""
import json
import re

import streamlit as st

import config as C
import ro2_utils as U
from assistant.engine import Assistant
from assistant.settings import load_settings

EXAMPLES = ("What is event capture?  |  What does uav_inspected False mean?  |  Show SEG0012  |  "
            "List Low risk segments  |  Which segments were not inspected by the UAV?  |  Top 5 segments by R_s")


@st.cache_resource(show_spinner="Loading assistant ...")
def get_assistant(cache_key):
    """Cached per (index file, risk table, settings) so rebuilding the index or re-running script 11 reloads it."""
    return Assistant(load_settings())


def _cache_key(s):
    def mt(p):
        try:
            return p.stat().st_mtime
        except OSError:
            return 0
    return f"{mt(s.index_dir / 'index.faiss')}|{mt(C.P['final_csv'])}|{s.tau}|{s.embedding_backend}|{s.db_uri}|{s.llm_provider}"


def _md(text):
    """Plain assistant text -> safe markdown (keeps R_s underscores, $ and line breaks)."""
    t = re.sub(r"([_*$`])", r"\\\1", text)
    return "  \n".join(l.strip() if l.startswith("  ") else l for l in t.split("\n"))


def _meta_panel(m):
    with st.expander(f"How this answer was produced  -  route: {m['route']}", expanded=False):
        c = st.columns(3)
        c[0].metric("Route", m["route"] + (f" / {m['template']}" if m.get("template") else ""))
        if m.get("s_max") is not None:
            c[1].metric("s_max (cosine)", f"{m['s_max']:.3f}", f"tau = {m['tau']:.2f}", delta_color="off")
            st.caption("Gate: refused when s_max < tau." + ("  -> REFUSED (generator not called)." if m["refused"] else "  -> passed."))
        c[2].metric("Latency", f"{m['latency_ms']:.0f} ms")
        if m.get("sql"):
            st.markdown("**SQL template** (fixed text; values are bound parameters only)")
            st.code(m["sql"], language="sql")
            st.json(m["params"])
            st.caption(f"Backend: {m['backend']}")
        if m.get("retrieved"):
            st.markdown("**Retrieved sections**")
            st.dataframe([{"section": h["label"], "cosine": h["score"], "simulated": h["simulated"]} for h in m["retrieved"]],
                         hide_index=True)
            st.caption(f"Generator: {m['generator']}")
        if m.get("note"):
            st.caption(f"Note: {m['note']}")


def _show(msg):
    with st.chat_message(msg["role"]):
        st.markdown(_md(msg["content"]))
        if msg.get("meta"):
            _meta_panel(msg["meta"])


def render_assistant_tab():
    st.subheader("Research Assistant")
    st.caption("Domain-bounded and read-only. Method questions are answered from the thesis knowledge base with section "
               "citations; segment questions run fixed, parameterised queries on the stored baseline risk table "
               "(not the live slider weights). It gives screening information only - never engineering safety decisions.")
    if U.is_simulated():
        st.warning(U.SIM_TAG + " - risk-table answers come from synthetic data and end with [Simulated].")
    settings = load_settings()
    if not (settings.index_dir / "index.faiss").exists():
        st.info("The knowledge index is not built yet (segment lookups still work). Build it with:  "
                "`python -m assistant.build_index`")
    st.caption("Examples:  " + EXAMPLES)
    hist = st.session_state.setdefault("assistant_history", [])
    if hist and st.button("Clear conversation", key="assistant_clear"):
        st.session_state["assistant_history"] = []
        st.rerun()
    for m in hist:
        _show(m)
    q = st.chat_input("Ask about the research method or about segment results", key="assistant_chat_input")
    if q:
        user = {"role": "user", "content": q}
        _show(user)
        r = get_assistant(_cache_key(settings)).ask(q)
        meta = {"route": r.route, "template": r.template, "s_max": r.s_max, "tau": r.tau, "refused": r.refused,
                "latency_ms": r.latency_ms, "sql": r.sql, "params": r.params, "backend": r.backend,
                "generator": r.generator, "note": r.note,
                "retrieved": [{k: h[k] for k in ("label", "score", "simulated")} for h in r.retrieved]}
        bot = {"role": "assistant", "content": r.answer, "meta": meta}
        _show(bot)
        hist.extend([user, bot])
