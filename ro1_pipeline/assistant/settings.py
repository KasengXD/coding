"""
assistant/settings.py - one place that reads assistant_config.json and ASSISTANT_* environment variables.

Environment overrides (all optional):
    ASSISTANT_CONFIG             path to another JSON config
    ASSISTANT_TAU                out-of-scope threshold (cosine)
    ASSISTANT_TOP_K              retrieved chunks
    ASSISTANT_EMBEDDING_BACKEND  sentence-transformers | hashing   (hashing = offline lexical fallback, for tests)
    ASSISTANT_EMBEDDING_MODEL    e.g. sentence-transformers/all-MiniLM-L6-v2, or a local folder
    ASSISTANT_EMBEDDING_BATCH_SIZE  chunks encoded at once (default 8; lower it on a PC with little free RAM)
    ASSISTANT_INDEX_DIR, ASSISTANT_QUERY_LOG
    ASSISTANT_DB_URI             read-only SQLAlchemy URI of the PostGIS database (unset -> CSV fallback)
    ASSISTANT_LLM_PROVIDER       anthropic | openai | extractive      ASSISTANT_LLM_MODEL  model id
    (API keys: ANTHROPIC_API_KEY / OPENAI_API_KEY - never stored in files)
"""
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))                      # so `import config` finds the project's config.py
CONFIG_PATH = Path(os.environ.get("ASSISTANT_CONFIG", Path(__file__).with_name("assistant_config.json")))


@dataclass
class Settings:
    tau: float = 0.35
    top_k: int = 4
    embedding_backend: str = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 8                       # small on purpose: low-RAM safe (auto-halves on memory errors)
    index_dir: Path = Path("assistant_index")
    query_log: Path = Path("assistant_query_log.csv")
    kb_sources: list = field(default_factory=list)
    chunk_max_words: int = 170
    chunk_overlap_words: int = 30
    refusal_text: str = "This question is outside the scope of this research."
    db_table: str = "final_segment_risk"
    max_rows: int = 50
    segment_id_pattern: str = r"\bSEG[\s_-]?(\d{1,4})\b"
    segment_id_format: str = "SEG{:04d}"
    segment_id_whitelist_regex: str = r"^SEG\d{4}$"
    tiers: tuple = ("Low", "Moderate", "High", "Critical")
    db_uri: str = None
    llm_provider: str = None
    llm_model: str = None
    source_file: str = ""


def _expand(value, work, out):
    return Path(str(value).replace("{ROOT}", str(ROOT)).replace("{WORK}", str(work)).replace("{OUT}", str(out)))


def load_settings(path=None, **overrides):
    """Read the JSON config, apply ASSISTANT_* env variables, then explicit keyword overrides."""
    import config as C                                  # project config (RO1_WORK_DIR, tier names, ...)
    cfg = json.loads(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))
    env = os.environ
    s = Settings(tiers=tuple(C.RISK_TIER_NAMES), source_file=str(path or CONFIG_PATH))
    for k in ("tau", "top_k", "embedding_backend", "embedding_model", "embedding_batch_size", "chunk_max_words", "chunk_overlap_words",
              "refusal_text", "db_table", "max_rows", "segment_id_pattern", "segment_id_format",
              "segment_id_whitelist_regex"):
        if k in cfg:
            setattr(s, k, cfg[k])
    s.index_dir = _expand(cfg.get("index_dir", "{WORK}/assistant/index"), C.WORK, C.OUT)
    s.query_log = _expand(cfg.get("query_log", "{OUT}/assistant_query_log.csv"), C.WORK, C.OUT)
    s.kb_sources = []
    for src in cfg.get("kb_sources", []):
        d = dict(src)
        d["path"] = _expand(d["path"], C.WORK, C.OUT)
        s.kb_sources.append(d)
    if env.get("ASSISTANT_TAU"):
        s.tau = float(env["ASSISTANT_TAU"])
    if env.get("ASSISTANT_TOP_K"):
        s.top_k = int(env["ASSISTANT_TOP_K"])
    s.embedding_backend = env.get("ASSISTANT_EMBEDDING_BACKEND", s.embedding_backend)
    s.embedding_model = env.get("ASSISTANT_EMBEDDING_MODEL", s.embedding_model)
    if env.get("ASSISTANT_EMBEDDING_BATCH_SIZE"):
        s.embedding_batch_size = int(env["ASSISTANT_EMBEDDING_BATCH_SIZE"])
    if env.get("ASSISTANT_INDEX_DIR"):
        s.index_dir = Path(env["ASSISTANT_INDEX_DIR"])
    if env.get("ASSISTANT_QUERY_LOG"):
        s.query_log = Path(env["ASSISTANT_QUERY_LOG"])
    s.db_uri = env.get("ASSISTANT_DB_URI") or None
    s.llm_provider = env.get("ASSISTANT_LLM_PROVIDER") or None
    s.llm_model = env.get("ASSISTANT_LLM_MODEL") or None
    for k, v in overrides.items():
        setattr(s, k, v)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s.db_table):
        raise ValueError(f"db_table '{s.db_table}' is not a plain identifier")
    if not 0.0 <= float(s.tau) <= 1.0:
        raise ValueError("tau must be between 0 and 1")
    return s
