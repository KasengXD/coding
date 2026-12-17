"""pytest set-up: offline, isolated work folder (its name contains 'demo' so it counts as simulated)."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["RO1_WORK_DIR"] = os.path.join(tempfile.gettempdir(), "work_demo_pytest")
os.environ["ASSISTANT_EMBEDDING_BACKEND"] = "hashing"
for k in ("ASSISTANT_DB_URI", "ASSISTANT_LLM_PROVIDER", "ASSISTANT_LLM_MODEL", "ASSISTANT_TAU"):
    os.environ.pop(k, None)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
