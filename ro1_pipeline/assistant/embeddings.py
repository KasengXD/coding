"""
assistant/embeddings.py - text -> L2-normalised float32 vectors.

Backends
  sentence-transformers : any SentenceTransformer model (default sentence-transformers/all-MiniLM-L6-v2, or a
                          local folder). Needs internet the first time to download the model.
  hashing               : OFFLINE lexical fallback (hashed word + bigram counts). Same interface, no download.
                          For tests / machines without model access. Its cosine scores measure word overlap, NOT
                          meaning, so TAU must be re-calibrated for it (calibrate_threshold.py).

Vectors are L2-normalised here (not trusted to the library), so inner product == cosine similarity.
"""
import re
import zlib

import numpy as np

STOP = set("""a an and are as at be been by do does for from has have how i in is it its of on or that the their this to
was were what when where which who why will with you your can could should would about into than then there these those
we our us not no yes if so such also may might shall""".split())


def l2_normalise(x):
    x = np.ascontiguousarray(x, dtype="float32")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim=1024):
        self.dim = dim

    @staticmethod
    def _tokens(text):
        toks = [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in STOP and len(t) > 1]
        toks = [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in toks]        # crude plural stemming
        return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]

    def encode(self, texts, batch_size=64):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in self._tokens(t):
                h = zlib.crc32(tok.encode("utf-8"))
                out[i, h % self.dim] += 1.0 if (zlib.crc32((tok + "#").encode()) & 1) else -1.0
        return l2_normalise(np.sign(out) * np.log1p(np.abs(out)))


def _is_memory_error(ex):
    t = f"{type(ex).__name__} {ex}".lower()
    return isinstance(ex, MemoryError) or any(k in t for k in ("not enough memory", "out of memory", "defaultcpuallocator",
                                                              "alloc", "paging file", "cuda out of memory"))


class SentenceTransformerEmbedder:
    """MiniLM etc. Encodes in SMALL batches and halves the batch automatically when the machine runs out of memory
    (a batch of 32 chunks x 256 tokens needs only ~50 MB per layer, but a PC with almost no free RAM can still fail)."""

    def __init__(self, model_name, batch_size=8):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as ex:
            raise RuntimeError("pip install sentence-transformers  (or set ASSISTANT_EMBEDDING_BACKEND=hashing "
                               "for the offline fallback)") from ex
        self.name = model_name
        self.batch_size = max(1, int(batch_size))
        self.model = SentenceTransformer(model_name)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()

    def encode(self, texts, batch_size=None):
        import gc
        texts = list(texts)
        bs = max(1, int(batch_size or self.batch_size))
        out, i = [], 0
        while i < len(texts):
            part = texts[i:i + bs]
            try:
                v = self.model.encode(part, batch_size=bs, convert_to_numpy=True, normalize_embeddings=False,
                                      show_progress_bar=False)
            except (RuntimeError, MemoryError) as ex:
                if not _is_memory_error(ex):
                    raise
                gc.collect()
                if bs == 1:
                    raise RuntimeError(
                        "Out of memory even with batch size 1. Close other programs (browser, the Streamlit dashboard, "
                        "other Python windows), increase the Windows paging file (virtual memory), or build the index "
                        "on another machine (Google Colab) and copy the folder <work>\\assistant\\index back.") from ex
                bs = max(1, bs // 2)
                self.batch_size = bs
                print(f"  low memory -> batch size reduced to {bs}")
                continue
            out.append(np.asarray(v, dtype="float32"))
            i += len(part)
        return l2_normalise(np.vstack(out)) if out else np.zeros((0, self.dim), dtype="float32")


def get_embedder(settings):
    if settings.embedding_backend == "hashing":
        return HashingEmbedder()
    if settings.embedding_backend in ("sentence-transformers", "sbert"):
        return SentenceTransformerEmbedder(settings.embedding_model, getattr(settings, "embedding_batch_size", 8))
    raise ValueError(f"unknown embedding_backend '{settings.embedding_backend}'")
