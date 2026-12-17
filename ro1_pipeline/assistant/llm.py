"""
assistant/llm.py - ONE wrapper class for the text generator. Provider and model come from environment variables.

    ASSISTANT_LLM_PROVIDER = anthropic | openai | extractive      (default: extractive = no API call)
    ASSISTANT_LLM_MODEL    = model id (required for anthropic / openai)   e.g. claude-sonnet-5-5
    ANTHROPIC_API_KEY / OPENAI_API_KEY                               (read from the environment only)

'extractive' needs no network: it returns the most relevant sentences of the retrieved excerpts, with their
section labels. It is the safe offline default and the fallback if an API call fails.
The generator is only ever called AFTER the out-of-scope gate has passed.
"""
import os
import re

from assistant.embeddings import STOP

SYSTEM_PROMPT = (
    "You are the research assistant of a final-year project on multi-tier pipeline infrastructure risk analytics "
    "(satellite Swin Transformer, UAV SegFormer, GIS, AHP-WLC risk index).\n"
    "Rules:\n"
    "1. Answer ONLY from the numbered excerpts provided. Do not use outside knowledge.\n"
    "2. Cite the section label of every statement in square brackets, exactly as written in the excerpt header, e.g. [§3.6 Evaluation].\n"
    "3. If the excerpts do not contain the answer, say exactly: \"The retrieved excerpts do not contain the answer.\" "
    "Do not guess and do not fill gaps.\n"
    "4. Never give engineering safety, operational, repair or shutdown advice, and never claim to have changed, "
    "recomputed or re-run any data or score.\n"
    "5. Be concise (at most 6 sentences). Quote numbers exactly as in the excerpts."
)


class LLMError(RuntimeError):
    pass


def _words(text):
    return {w for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in STOP and len(w) > 2}


class LLMClient:
    def __init__(self, provider=None, model=None):
        self.provider = (provider or os.environ.get("ASSISTANT_LLM_PROVIDER") or "extractive").lower()
        self.model = model or os.environ.get("ASSISTANT_LLM_MODEL")
        if self.provider not in ("anthropic", "openai", "extractive"):
            raise LLMError(f"unknown provider '{self.provider}' (anthropic | openai | extractive)")
        if self.provider != "extractive" and not self.model:
            raise LLMError("set ASSISTANT_LLM_MODEL (e.g. claude-sonnet-5-5) for provider " + self.provider)

    @property
    def name(self):
        return self.provider if self.provider == "extractive" else f"{self.provider}:{self.model}"

    def generate(self, system, user, excerpts=None, question=""):
        if self.provider == "extractive":
            return self._extractive(question, excerpts or [])
        try:
            return self._anthropic(system, user) if self.provider == "anthropic" else self._openai(system, user)
        except LLMError:
            raise
        except Exception as ex:                                              # noqa: BLE001
            raise LLMError(f"{type(ex).__name__}: {str(ex)[:160]}") from ex

    # ------------------------------------------------------------------ providers
    def _anthropic(self, system, user):
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        import anthropic
        msg = anthropic.Anthropic(api_key=key).messages.create(
            model=self.model, max_tokens=700, system=system, messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()

    def _openai(self, system, user):
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise LLMError("OPENAI_API_KEY is not set")
        from openai import OpenAI
        r = OpenAI(api_key=key).chat.completions.create(
            model=self.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return (r.choices[0].message.content or "").strip()

    @staticmethod
    def _extractive(question, excerpts):
        qw = _words(question)
        picks = []
        for ex in excerpts[:2]:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", ex["text"]) if len(s.split()) >= 5]
            scored = sorted(((len(qw & _words(s)), s) for s in sents), key=lambda t: -t[0])
            best = [s for sc, s in scored[:2] if sc > 0] or sents[:1]
            if best:
                picks.append(f"{' '.join(best)} [{ex['label']}]")
        return "From the retrieved excerpts: " + " ".join(picks) if picks else \
            "The retrieved excerpts do not contain the answer."
