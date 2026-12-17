"""
Rebuild the knowledge-base index with ONE command (run from the project folder):

    python -m assistant.build_index
    python -m assistant.build_index --backend hashing            # offline fallback, no model download
    python -m assistant.build_index --batch-size 2               # PC with little free RAM
    python -m assistant.build_index --model sentence-transformers/all-MiniLM-L6-v2
"""
import argparse
import hashlib
import sys

from assistant.chunking import chunk_source
from assistant.embeddings import get_embedder
from assistant.settings import load_settings
from assistant.vector_store import VectorStore


def collect_chunks(settings):
    chunks, report = [], []
    for src in settings.kb_sources:
        path = src["path"]
        if not path.exists():
            if src.get("optional"):
                report.append((path.name, "skipped (optional, not found)", 0))
                continue
            raise SystemExit(f"Knowledge-base source not found: {path}")
        c = chunk_source(path, src.get("kind", "markdown"), src.get("tag", path.stem),
                         settings.chunk_max_words, settings.chunk_overlap_words,
                         src.get("exclude_title_regex"), src.get("simulated"), src.get("skip_title_block", False))
        chunks += c
        report.append((path.name, "ok", len(c)))
    return chunks, report


def build(settings):
    chunks, report = collect_chunks(settings)
    emb = get_embedder(settings)
    print(f"Encoding {len(chunks)} chunks with '{getattr(emb, 'name', '?')}' (batch size {getattr(emb, 'batch_size', 'n/a')}) ...", flush=True)
    sig = hashlib.md5("".join(c["chunk_id"] for c in chunks).encode()).hexdigest()[:12]
    store = VectorStore.build(chunks, emb, {"embedding_model": settings.embedding_model, "content_signature": sig,
                                            "sources": [r[0] for r in report if r[1] == "ok"]})
    store.save(settings.index_dir)
    return store, report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", help="sentence-transformers | hashing")
    ap.add_argument("--model")
    ap.add_argument("--batch-size", type=int, help="chunks encoded at once (default 8; use 1-4 on a PC with little free RAM)")
    args = ap.parse_args(argv)
    over = {}
    if args.backend:
        over["embedding_backend"] = args.backend
    if args.model:
        over["embedding_model"] = args.model
    if args.batch_size:
        over["embedding_batch_size"] = args.batch_size
    s = load_settings(**over)
    store, report = build(s)
    for name, status, n in report:
        print(f"  {name:32s} {status:32s} {n:4d} chunks")
    sim = sum(c["simulated"] for c in store.chunks)
    print(f"Index: {store.meta['n_chunks']} chunks, dim {store.meta['dim']}, embedder '{store.meta['embedding_backend']}', "
          f"{sim} simulated chunk(s) -> {s.index_dir}")


if __name__ == "__main__":
    sys.exit(main())
