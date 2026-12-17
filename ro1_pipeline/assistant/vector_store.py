"""
assistant/vector_store.py - FAISS IndexFlatIP over L2-normalised vectors (inner product == cosine similarity).

Files in the index folder:  index.faiss  chunks.jsonl  meta.json
meta.json records the embedding backend/model: loading with a different embedder is refused, because the
cosine scores (and TAU) would be meaningless.
"""
import json
import time
from pathlib import Path

import numpy as np


class IndexMissingError(RuntimeError):
    pass


class VectorStore:
    def __init__(self, index, chunks, meta):
        self.index, self.chunks, self.meta = index, chunks, meta

    # ------------------------------------------------------------------ build / save / load
    @classmethod
    def build(cls, chunks, embedder, extra_meta=None):
        import faiss
        vecs = embedder.encode([c["embed_text"] for c in chunks])
        assert vecs.dtype == np.float32 and np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4), "not L2-normalised"
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        meta = {"embedding_backend": getattr(embedder, "name", "?"), "dim": int(vecs.shape[1]),
                "n_chunks": len(chunks), "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "metric": "inner product on L2-normalised vectors = cosine", **(extra_meta or {})}
        return cls(index, chunks, meta)

    def save(self, folder):
        import faiss
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        with open(folder / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        (folder / "meta.json").write_text(json.dumps(self.meta, indent=2))

    @classmethod
    def load(cls, folder, expected_embedder_name=None):
        import faiss
        folder = Path(folder)
        if not (folder / "index.faiss").exists():
            raise IndexMissingError(f"No index in {folder}. Build it with:  python -m assistant.build_index")
        meta = json.loads((folder / "meta.json").read_text())
        if expected_embedder_name and meta["embedding_backend"] != expected_embedder_name:
            raise IndexMissingError(
                f"Index was built with '{meta['embedding_backend']}' but the config uses '{expected_embedder_name}'. "
                "Rebuild:  python -m assistant.build_index")
        chunks = [json.loads(l) for l in (folder / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        return cls(faiss.read_index(str(folder / "index.faiss")), chunks, meta)

    # ------------------------------------------------------------------ search
    def search(self, qvec, k=4):
        """qvec: (1,d) or (d,) normalised. Returns [(chunk, cosine)] best first."""
        q = np.ascontiguousarray(np.asarray(qvec, dtype="float32").reshape(1, -1))
        scores, ids = self.index.search(q, min(k, self.index.ntotal))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]
