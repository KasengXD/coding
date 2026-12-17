# Research Assistant (domain-bounded RAG + spatial query assistant)

A chat tab in the Streamlit dashboard. **Read-only**: it never changes data, never recomputes R_s and never gives engineering safety decisions.

```
question ──► router (rules, no LLM)
              ├─ policy      change-data / safety-decision requests ─► fixed refusal
              ├─ structured  segment_id, risk tier, un-inspected UAV, top-N, counts
              │              ─► 5 fixed SQL templates, regex-extracted + whitelisted parameters, bound values only
              │              ─► PostGIS (read-only role)  or, if unavailable, the CSV (same SQL on in-memory SQLite)
              └─ rag         everything else ─► embed ─► FAISS top-k cosine ─► s_max
                                               s_max < TAU ─► "This question is outside the scope of this research."
                                               else        ─► LLM answers ONLY from the excerpts, cites section labels
```

## Setup (Windows PowerShell, from the project folder)
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements_ro2.txt          # streamlit, streamlit-folium (dashboard)
$env:RO1_WORK_DIR="work_demo"                # or "work" for real data

python -m assistant.build_index              # builds the FAISS index (first run downloads MiniLM, needs internet)
python -m assistant.calibrate_threshold --val assistant\eval\calibration_questions_EXAMPLE.csv --test assistant\eval\test_questions_EXAMPLE.csv
#   add --write to store the chosen TAU in assistant\assistant_config.json
streamlit run 13_streamlit_dashboard.py      # tab "Research Assistant"
python -m assistant.evaluate_assistant --test assistant\eval\test_questions_EXAMPLE.csv
python -m pytest tests -q
```
Rebuild the index (one command, above) after you change the thesis file, `knowledge_base/`, the chunk settings, the embedding model, or after re-running script 12 (its summary is indexed). The index lives in `<work folder>\assistant\index`, so demo and real data never share one.
**Offline test mode:** `$env:ASSISTANT_EMBEDDING_BACKEND="hashing"` (lexical stand-in for the embedding model; needs its own TAU).

## Optional settings (environment variables; keys are never stored in files)
| Variable | Meaning |
|---|---|
| `ASSISTANT_LLM_PROVIDER` / `ASSISTANT_LLM_MODEL` | `anthropic` or `openai`, plus the model id (e.g. `claude-sonnet-5-5`). Default `extractive` = no API call: returns the best sentences of the retrieved excerpts |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | API key |
| `ASSISTANT_DB_URI` | `postgresql+psycopg2://assistant_ro:PASSWORD@localhost:5432/pipeline` - table `final_segment_risk` (script 11 `--postgis-uri`). Unset or unreachable -> CSV fallback |
| `ASSISTANT_TAU`, `ASSISTANT_TOP_K`, `ASSISTANT_EMBEDDING_MODEL`, `ASSISTANT_EMBEDDING_BACKEND`, `ASSISTANT_EMBEDDING_BATCH_SIZE` | override `assistant_config.json` |

Create the read-only database role once with `assistant/sql/create_readonly_role.sql` (SELECT on the one table only).

## What to fill in / replace
* `knowledge_base/thesis/dsp_i_report.md` is a **copy of your uploaded DSP I report**. Its ABSTRACT and LIST OF ABBREVIATIONS were still template placeholder text, so they are excluded in `assistant_config.json` (`exclude_title_regex`); remove that part once you have written them. Replace the file with your final thesis and rebuild.
* `knowledge_base/variable_definitions.md` documents the risk-table columns (generated from the code; edit freely).
* `assistant/eval/*_EXAMPLE.csv` are **examples** (calibration set = 20 in-scope + 20 out-of-scope; test set = 10 rag + 10 oos + 10 structured). Write your own, **keep them disjoint** (the calibrator refuses overlap), use >= 30 questions per class for a stable TAU, and include near-domain out-of-scope questions.

## Answer rules (all unit-tested)
* a segment with `uav_inspected = False` is printed as **NOT INSPECTED by UAV**, never as low risk, and no tier is shown for it; counts never fold it into a tier
* if any returned row (or retrieved excerpt) is synthetic (`simulated = True`) the answer ends with **[Simulated]**
* every answer cites segment IDs (structured) or section labels (RAG); every query is logged to `outputs\assistant_query_log.csv` (timestamp, question, route, template, s_max, retrieved sections, parameters, answer, latency_ms) - it contains your questions, keep it private

## Honest limitations
* The assistant reports the **stored baseline R_s** from script 11, not the live slider weights of the dashboard.
* TAU = 0.35 is a starting value. It is **not validated for MiniLM** - calibrate it on your own validation questions.
* The faithfulness metric is lexical (content-word and number overlap); it cannot detect subtle paraphrase errors. `--llm-judge` adds an LLM verdict.
* Router refinements: a tier name counts only in a data context ("high risk segments", not "high resolution"); definition questions go to RAG; top-N and "how many segments" are also structured so those templates can be reached.

## Troubleshooting
**`RuntimeError: DefaultCPUAllocator: not enough memory` during `build_index`.** The index builder encodes the knowledge base in small batches (default 8 chunks) and halves the batch automatically when memory runs out. If it still stops:
1. close other programs (browser tabs, a running Streamlit dashboard, other Python windows), then run `python -m assistant.build_index --batch-size 2`;
2. check free memory in Task Manager (Performance > Memory); if the "Committed" figure is near its limit, enlarge the Windows paging file (System Properties > Advanced > Performance > Settings > Advanced > Virtual memory > automatic);
3. as a last resort build the index on Google Colab (same command), then copy the folder `<work folder>\assistant\index` to the same place on your PC. Asking questions later needs only one short text embedded at a time, so it uses far less memory than the build.

**"You are sending unauthenticated requests to the HF Hub".** A harmless warning. Optionally create a free Hugging Face token and set `$env:HF_TOKEN="..."`. After the model has been downloaded once you can run offline with `$env:HF_HUB_OFFLINE="1"`.
