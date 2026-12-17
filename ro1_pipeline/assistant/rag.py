"""
assistant/rag.py - methodology RAG route with the OUT-OF-SCOPE GATE.

    question -> embed -> FAISS top-k (cosine) -> s_max = best score
        s_max <  TAU  -> fixed refusal text, the generator is NOT called
        s_max >= TAU  -> generator answers only from the retrieved excerpts, citing section labels
"""
import re
from dataclasses import dataclass, field

from assistant.common import apply_simulated_tag
from assistant.embeddings import get_embedder
from assistant.llm import SYSTEM_PROMPT, LLMClient, LLMError
from assistant.vector_store import VectorStore


@dataclass
class RagResult:
    answer: str
    refused: bool
    s_max: float
    hits: list = field(default_factory=list)          # [(chunk, score)]
    generator: str = ""
    simulated: bool = False
    note: str = ""


def build_prompt(question, hits):
    ex = "\n\n".join(f"[Excerpt {i}] Section label: {c['label']}\n{c['text']}" for i, (c, _) in enumerate(hits, 1))
    return f"Excerpts:\n{ex}\n\nQuestion: {question}\n\nAnswer using only the excerpts, citing section labels in square brackets."


def ensure_citations(answer, hits):
    """Guarantee that the answer names at least one retrieved section."""
    if any(c["label"] in answer or (c["section_number"] and f"§{c['section_number']}" in answer) for c, _ in hits):
        return answer
    labels = "; ".join(dict.fromkeys(c["label"] for c, _ in hits))
    return f"{answer.rstrip()}\nSections consulted: {labels}."


class RagPipeline:
    def __init__(self, settings, embedder=None, store=None, llm=None):
        self.s, self._emb, self._store = settings, embedder, store
        self.llm = llm or LLMClient(settings.llm_provider, settings.llm_model)

    def _load(self):
        if self._emb is None:
            self._emb = get_embedder(self.s)
        if self._store is None:
            self._store = VectorStore.load(self.s.index_dir, getattr(self._emb, "name", None))
        return self._emb, self._store

    def retrieve(self, question):
        emb, store = self._load()
        hits = store.search(emb.encode([question]), self.s.top_k)
        return hits, (hits[0][1] if hits else 0.0)

    def answer(self, question):
        hits, s_max = self.retrieve(question)
        if s_max < self.s.tau:                                                     # --- the gate ---
            return RagResult(self.s.refusal_text, True, s_max, hits, generator="none (gate)")
        excerpts = [{"label": c["label"], "text": c["text"]} for c, _ in hits]
        note = ""
        try:
            text = self.llm.generate(SYSTEM_PROMPT, build_prompt(question, hits), excerpts, question)
            gen = self.llm.name
        except LLMError as ex:
            text = self.llm._extractive(question, excerpts)
            gen, note = "extractive (LLM unavailable)", f"LLM call failed: {ex}"
        text = ensure_citations(text, hits)
        sim = any(c.get("simulated") for c, _ in hits)
        return RagResult(apply_simulated_tag(text, sim), False, s_max, hits, gen, sim, note)
