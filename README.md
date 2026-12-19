# Multi-Tier Pipeline Risk Decision-Support System

- **Live URL:** https://dsp-pipelineriskanalysis.streamlit.app/
- **Main file path:** `ro1_pipeline/13_streamlit_dashboard.py`

End-to-end geospatial, computer vision, reliability modeling, and decision-support pipeline for onshore pipeline corridor risk assessment. The system combines satellite-based corridor exposure indicators (**RO1**), UAV defect quantification, failure-probability modeling, and AHP-WLC risk integration (**RO2**), evaluation and sensitivity analysis (**RO3**), and an interactive **Streamlit** dashboard featuring a domain-bounded **Research Assistant** and imagery upload tab.

> **Important:** This repository supports both an **offline synthetic demo** (`work_demo/`) for testing the code and dashboard, and a **real-data workflow** (`work/`). All synthetic outputs are tagged with `SIMULATED.flag` and `[Simulated]` labels—**never use `work_demo` numbers in a thesis or engineering report.**

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Prerequisites & Installation](#prerequisites--installation)
- [Quick Start: Offline Synthetic Demo](#quick-start-offline-synthetic-demo)
- [Running with Real Data](#running-with-real-data)
- [Pipeline Script Reference](#pipeline-script-reference)
- [Research Assistant (RAG + Spatial SQL)](#research-assistant-rag--spatial-sql)
- [Streamlit Cloud Deployment](#streamlit-cloud-deployment)
- [Updating After Code Changes](#updating-after-code-changes)
- [Troubleshooting](#troubleshooting)
- [Key Limitations & Academic Notes](#key-limitations--academic-notes)
- [Further Documentation](#further-documentation)

---

## Repository Structure

```text
coding/
├── README.md                          # This guide
├── README_upload.md                   # Imagery upload feature docs
└── ro1_pipeline/
    ├── config.py                      # Central settings (dates, buffers, classes, paths, RO2/RO3 params)
    ├── utils.py                       # Shared helpers (includes require_demo_folder safety guard)
    ├── requirements.txt               # Core GIS, ML, STAC, PyTorch, Transformers, RAG dependencies
    ├── requirements_ro2.txt           # RO2/RO3 & Streamlit dashboard dependencies
    ├── 00_make_synthetic_demo.py      # RO1 offline demo generator
    ├── 01_pipeline_and_row.py         # Centreline -> 500 m segments -> 10/50/100 m ROW buffers
    ├── 02_download_data.py            # Download Sentinel-2, WorldCover, DEM, water, OSM rivers
    ├── 03_make_tiles.py               # Labels + 512x512 GeoTIFF tiles + spatial split
    ├── 04_train_swin.py               # Swin-T + UperNet segmentation training & metrics
    ├── 05_infer_and_change.py         # Inference, change detection, NDVI backstop, coverage mask
    ├── 06_gis_indicators.py           # Corridor exposure indicators & normalisation
    ├── 07_summary_outputs.py          # Summary tables, correlation heatmap, static & HTML maps
    ├── 08_make_ro2_synthetic_demo.py  # RO2 offline UAV/asset demo generator
    ├── 09_train_and_infer_segformer.py# SegFormer defect segmentation & physical quantification
    ├── 10_predictive_and_reliability.py # XGBoost/RF/LightGBM/LogReg + Weibull (spatial-block CV)
    ├── 11_ahp_wlc_risk_integration.py # AHP (CR < 0.10) + WLC risk integration & optional PostGIS
    ├── 12_ro3_evaluation_and_ablation.py # Measurement error, ablation, sensitivity analysis
    ├── 13_streamlit_dashboard.py      # Streamlit web app (Risk, Assistant, Upload tabs)
    ├── assistant/                     # Router, FAISS index builder, SQL templates, config, eval CSVs
    ├── uploader/                      # Satellite & UAV imagery upload handlers
    ├── knowledge_base/                # Thesis markdown & variable definitions for RAG
    ├── tests/                         # Unit tests (pytest)
    ├── .streamlit/config.toml         # Streamlit UI configuration
    ├── CHANGES.md                     # Changelog & upgrade re-run order
    ├── README.md                      # Detailed RO1 documentation
    ├── README_RO2_RO3.md              # Detailed RO2 & RO3 documentation
    ├── README_assistant.md            # Detailed Research Assistant documentation
    └── README_upload.md               # Detailed imagery upload documentation
```

Generated work folders (`work/` for real data and `work_demo/` for simulated runs) are created inside `ro1_pipeline/` according to the `RO1_WORK_DIR` environment variable.

---

## Prerequisites & Installation

- **Python:** 3.12 (tested on Windows with `.venv`)
- **Hardware:**
  - Scripts `01`, `02`, `05`, `06`, `07`, `10`, `11`, `12`, and `13` run on a standard CPU laptop.
  - Real-data training (`04_train_swin.py`, `09_train_and_infer_segformer.py --mode gpu`) benefits from an NVIDIA GPU (8 GB VRAM is sufficient with batch size 2–4). If no GPU is available locally, run those steps on Google Colab or Kaggle.

### Windows (PowerShell)

```powershell
cd ro1_pipeline
python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements_ro2.txt
```

### Linux / macOS (Bash)

```bash
cd ro1_pipeline
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements_ro2.txt
```

> **Note:** On Windows, if `pip` fails to build `rasterio` or `geopandas`, install them with conda first:
> `conda install -c conda-forge rasterio geopandas rasterstats`, then re-run the `pip install -r ...` commands.
>
> Optional packages in `requirements_ro2.txt` (`lifelines`, `sqlalchemy`, `geoalchemy2`, `psycopg2-binary`) are not required for core execution.

---

## Quick Start: Offline Synthetic Demo

This runs the full pipeline end-to-end on synthetic data (~16 minutes total on a laptop CPU: ~10 min for RO1, ~6 min for RO2/RO3, with script `09` taking ~3 min) without touching `work/`.

> **Safety guard:** Both `00_make_synthetic_demo.py` and `08_make_ro2_synthetic_demo.py` refuse to run unless `RO1_WORK_DIR` contains the word `demo`.

### Windows (PowerShell)

```powershell
cd ro1_pipeline
.venv\Scripts\Activate.ps1
$env:RO1_WORK_DIR = "work_demo"

# 1. RO1 offline demo (skips 02_download_data.py)
python 00_make_synthetic_demo.py
python 01_pipeline_and_row.py --input work_demo/vector/raw_pipeline.gpkg
python 03_make_tiles.py
python 04_train_swin.py --init scratch-tiny --epochs 14
python 05_infer_and_change.py
python 06_gis_indicators.py
python 07_summary_outputs.py

# 2. RO2 + RO3 offline demo
python 08_make_ro2_synthetic_demo.py
python 09_train_and_infer_segformer.py
python 10_predictive_and_reliability.py
python 11_ahp_wlc_risk_integration.py
python 12_ro3_evaluation_and_ablation.py

# 3. Build Research Assistant FAISS index (first run downloads MiniLM; needs internet)
python -m assistant.build_index

# 4. Launch dashboard locally
streamlit run 13_streamlit_dashboard.py
```

When finished, unset `RO1_WORK_DIR` so later runs do not accidentally target `work_demo/`:

```powershell
Remove-Item Env:RO1_WORK_DIR
```

*(On Linux/macOS, use `export RO1_WORK_DIR=work_demo` before running and `unset RO1_WORK_DIR` afterwards.)*

---

## Running with Real Data

Leave `RO1_WORK_DIR` unset (outputs default to `ro1_pipeline/work/`) and **skip scripts `00` and `08`**.

### 1. Prepare Real Inputs

- **Pipeline centreline (`.gpkg`):** From operator/regulator records, digitised in QGIS/Google Earth Pro, OpenStreetMap (`man_made=pipeline`), or Global Energy Monitor trackers (verify licensing).
- **RO1 data sources (downloaded automatically by `02_download_data.py`):**
  - Sentinel-2 L2A (10 m) via Microsoft Planetary Computer STAC (free, no account required)
  - ESA WorldCover 2021 (10 m, weak training labels)
  - Copernicus DEM GLO-30
  - JRC Global Surface Water occurrence (flood proxy)
  - Rivers & drains via OpenStreetMap Overpass API (or supply your own via `WATERWAYS_PATH`)
- **Optional RO1 layers:** Official flood zones (`FLOOD_ZONES_PATH`), facility sites (`FACILITIES_PATH`), PlanetScope 3 m imagery (Planet E&R programme, manual download), and manual QGIS annotations (`--annotations polys.gpkg` with integer `class_id`).
- **UAV tiles for RO2 (`work/uav/tiles/`):**
  - `<tile_id>_img.tif` (3-band `uint8` GeoTIFF)
  - `<tile_id>_mask.tif` (`uint8`: `0` background, `1` corrosion, `2` crack, `3` coating loss)
  - `<tile_id>_pipe.tif` (optional, `1` = pipe surface; omit with `--no-pipe-mask`)
  - `work/uav/uav_tile_index.csv` with columns: `tile_id`, `segment_id`, `gsd_m`, `tile_px`
- **Asset records:** `asset_records.csv` matching the schema in `08_make_ro2_synthetic_demo.py`, with field-verified `independent_severity` (constant per segment).
- **Expert AHP matrix:** JSON file with fractions stored as strings (e.g., `"1/3"`), passed via `--ahp-matrix my_ahp.json`.

### 2. Execute the Real-Data Pipeline

```powershell
# RO1
python 01_pipeline_and_row.py --input path/to/my_pipeline.gpkg
# Edit config.py: set T1_RANGE (keep T1 = 2021 to match WorldCover), T2_RANGE,
# and TRAIN_BBOX (at least ~40 x 40 km around your 20-50 km corridor)
python 02_download_data.py --what all
python 03_make_tiles.py
python 04_train_swin.py --epochs 40            # GPU recommended (Colab/Kaggle if needed)
python 05_infer_and_change.py
python 06_gis_indicators.py
python 07_summary_outputs.py

# RO2 + RO3
python 09_train_and_infer_segformer.py --mode gpu
python 10_predictive_and_reliability.py
python 11_ahp_wlc_risk_integration.py --ahp-matrix my_ahp.json
python 12_ro3_evaluation_and_ablation.py

# Build FAISS index & launch dashboard
python -m assistant.build_index
streamlit run 13_streamlit_dashboard.py
```

---

## Pipeline Script Reference

| Script | Stage | Description | Key Outputs (`<work_dir>/outputs/`) |
| :--- | :--- | :--- | :--- |
| `00_make_synthetic_demo.py` | RO1 Demo | Generates offline fake corridor & rasters (`demo` folder guard) | `../vector/raw_pipeline.gpkg` |
| `01_pipeline_and_row.py` | RO1 | Splits centreline into 500 m segments & 10/50/100 m ROW buffers | `../vector/segments.gpkg` |
| `02_download_data.py` | RO1 | Fetches Sentinel-2, WorldCover, DEM, water, and OSM waterways | `../raster/*` |
| `03_make_tiles.py` | RO1 | Builds 512×512 GeoTIFF tiles & leakage-free spatial split | `../tiles/*` |
| `04_train_swin.py` | RO1 | Trains Swin-T + UperNet (Hugging Face); reports mIoU/P/R | `model_metrics.txt` |
| `05_infer_and_change.py` | RO1 | Inference, change polygons, NDVI backstop, `valid_both.tif` mask | `../predictions/change_agreement.json` |
| `06_gis_indicators.py` | RO1 | Computes exposure, terrain, hydrology, coverage masks, normalisation | `segment_indicators.gpkg/.csv` |
| `07_summary_outputs.py` | RO1 | Summary stats, heatmap, corridor maps, interactive HTML map | `factor_summary.csv`, `*.png`, `risk_factor_map.html` |
| `08_make_ro2_synthetic_demo.py` | RO2 Demo | Fake 0.5 cm/px UAV tiles + asset records; 40% un-flown | `asset_records.csv`, `../uav/tiles/*` |
| `09_train_and_infer_segformer.py` | RO2 | SegFormer defect segmentation, cm² & m quantification | `uav_tile_defects.csv`, `uav_segment_defects.csv`, `../models/uav_metrics.json` |
| `10_predictive_and_reliability.py` | RO2 | XGBoost / RF / LightGBM / LogReg + Weibull (spatial-block CV) | `model_comparison.csv`, `segment_pf.csv`, `weibull_fit.json` |
| `11_ahp_wlc_risk_integration.py` | RO2 | AHP (CR < 0.10 enforced) + WLC, risk tiers, optional PostGIS | `final_segment_risk.gpkg/.csv`, `ahp_weights.json` |
| `12_ro3_evaluation_and_ablation.py` | RO3 | Measurement error, ablation, event capture, AHP ±15% sensitivity, Swin metrics | `ro3_evaluation_summary.txt`, 4 PNGs, CSV tables |
| `13_streamlit_dashboard.py` | App | Web UI: **Risk dashboard**, **Research Assistant**, **Upload imagery** | Interactive dashboard |

### Useful CLI Flags

- `03_make_tiles.py --annotations polys.gpkg` — refine weak labels with QGIS polygons
- `04_train_swin.py --init scratch-tiny --epochs 14` (demo) | `--epochs 40 --lr <rate>` (training)
- `09_train_and_infer_segformer.py --mode gpu` | `--batch-size 4` | `--no-pipe-mask`
- `10_predictive_and_reliability.py --weibull-strata cathodic_protection`
- `11_ahp_wlc_risk_integration.py --missing prior` | `--ahp-matrix my_ahp.json` | `--postgis-uri postgresql+psycopg2://user:pw@host:5432/db`
- `12_ro3_evaluation_and_ablation.py --bootstrap 1000`
- `python -m assistant.build_index --batch-size 2` — reduced memory batch size

---

## Research Assistant (RAG + Spatial SQL)

The **Research Assistant** tab is strictly **read-only**: it never modifies data, never recomputes `R_s`, and refuses engineering safety decisions.

- **Router (rule-based, no LLM):**
  1. `policy` — fixed refusal for data-change or safety-decision requests.
  2. `structured` — 5 fixed read-only SQL templates (segment lookup, risk tier, un-inspected UAV, top-N, counts) using PostGIS when configured or CSV fallback via in-memory SQLite.
  3. `rag` — MiniLM embeddings + FAISS top-k cosine search. Questions below similarity threshold `TAU` are refused as out of scope.
- **Built-in answer rules:**
  - Segments with `uav_inspected = False` are reported as `NOT INSPECTED by UAV` (never low risk).
  - Any synthetic result or excerpt ends with `[Simulated]`.
  - Queries are logged locally to `<work_dir>/outputs/assistant_query_log.csv` — **keep this file private and do not commit it to GitHub.**

### Optional Environment Variables (Never Hardcode Keys)

| Variable | Purpose |
| :--- | :--- |
| `RO1_WORK_DIR` | Selects active data directory (`work` or `work_demo`) |
| `ASSISTANT_LLM_PROVIDER` | `anthropic` or `openai` (default: `extractive`, no API call required) |
| `ASSISTANT_LLM_MODEL` | Model ID (e.g., `claude-sonnet-5-5`) when using an LLM provider |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | API key for the chosen LLM provider |
| `ASSISTANT_DB_URI` | Read-only PostGIS URI (`assistant_ro` role via `assistant/sql/create_readonly_role.sql`); falls back to CSV if unset/unreachable |
| `ASSISTANT_EMBEDDING_BACKEND` | Set to `hashing` for offline lexical testing (requires its own `TAU`) |
| `ASSISTANT_TAU`, `ASSISTANT_TOP_K`, `ASSISTANT_EMBEDDING_MODEL`, `ASSISTANT_EMBEDDING_BATCH_SIZE` | Override defaults in `assistant/assistant_config.json` |
| `HF_TOKEN` / `HF_HUB_OFFLINE` | Optional Hugging Face token / offline mode after model download |

### Calibration, Evaluation & Tests

```powershell
python -m assistant.calibrate_threshold --val assistant\eval\calibration_questions_EXAMPLE.csv --test assistant\eval\test_questions_EXAMPLE.csv
# Add --write to save the selected TAU to assistant\assistant_config.json

python -m assistant.evaluate_assistant --test assistant\eval\test_questions_EXAMPLE.csv
python -m pytest tests -q
```

Replace `knowledge_base/thesis/dsp_i_report.md` with your final thesis and rebuild the index (`python -m assistant.build_index`) whenever you update documents, chunk settings, or re-run script `12`. Once you fill in the thesis ABSTRACT and LIST OF ABBREVIATIONS, remove their patterns from `exclude_title_regex` in `assistant/assistant_config.json`.

---

## Streamlit Cloud Deployment

Streamlit Community Cloud only runs `ro1_pipeline/13_streamlit_dashboard.py` — it does **not** run model training scripts automatically. Generate your outputs locally first, then push **only** the required files to GitHub.

### 1. Required Files in GitHub

For a `work_demo` deployment (adjust to `work/` for real data):

```powershell
git add -f `
  ro1_pipeline/work_demo/outputs/final_segment_risk.gpkg `
  ro1_pipeline/work_demo/outputs/final_segment_risk.csv `
  ro1_pipeline/work_demo/SIMULATED.flag `
  ro1_pipeline/work_demo/assistant/index
git commit -m "Add dashboard risk outputs and FAISS index"
git push
```

**Do NOT commit:** `.venv/`, `__pycache__/`, `outputs/assistant_query_log.csv`, `.env` files/API keys, or large raw folders (`models/`, `raster/`, `tiles/`, `uav/`). Keep committed files under GitHub's 100 MB per-file limit (use Git LFS or external hosting for larger files).

### 2. Streamlit Cloud Settings

- **Main file path:** `ro1_pipeline/13_streamlit_dashboard.py`
- **Secrets (`Manage app → Settings → Secrets`):**
  ```toml
  RO1_WORK_DIR = "work_demo"
  # Optional: add ANTHROPIC_API_KEY / OPENAI_API_KEY / ASSISTANT_DB_URI here
  ```
- **Sidebar override:** If pointing manually to the demo file in the **Risk file (GPKG from script 11)** field, enter:
  ```text
  /mount/src/coding/ro1_pipeline/work_demo/outputs/final_segment_risk.gpkg
  ```

---

## Updating After Code Changes

When pulling the latest scripts (with NDVI backstop `NDVI_MERGE_INTO_ENCROACHMENT = True` and low-coverage masking `MIN_OBS_COVERAGE = 0.5`, `MASK_LOW_COVERAGE = True`), no retraining is needed if `03`/`04` and `09` outputs already exist. Re-run in this order:

```powershell
python 05_infer_and_change.py
python 06_gis_indicators.py
python 07_summary_outputs.py
python 10_predictive_and_reliability.py
python 11_ahp_wlc_risk_integration.py
python 12_ro3_evaluation_and_ablation.py
python -m assistant.build_index
```

If you keep a custom-edited `config.py` or `utils.py`, check `ro1_pipeline/CHANGES.md` for required constants (`NDVI_MERGE_INTO_ENCROACHMENT`, `MIN_OBS_COVERAGE`, `MASK_LOW_COVERAGE`, `"valid_both"`, `"change_agreement"`) and `require_demo_folder()`.

---

## Troubleshooting

- **`Activate.ps1 cannot be loaded` (Windows):** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then re-activate `.venv`.
- **`rasterio` / `geopandas` pip install fails on Windows:** Install via conda (`conda install -c conda-forge rasterio geopandas rasterstats`).
- **`RuntimeError: DefaultCPUAllocator: not enough memory` during `build_index`:** Close heavy applications and re-run `python -m assistant.build_index --batch-size 2`. If still out of memory, increase the Windows paging file or build the index on Google Colab and copy `<work_dir>/assistant/index` back locally.
- **Streamlit Cloud shows `File not found: /mount/src/coding/ro1_pipeline/work/outputs/final_segment_risk.gpkg`:** Either `final_segment_risk.gpkg` has not been pushed to GitHub yet, or `RO1_WORK_DIR` is not set to `"work_demo"` in Streamlit Secrets (or sidebar path).
- **`git push` rejected (`fetch first`):** Run `git pull --rebase origin main` followed by `git push`.
- **`You are sending unauthenticated requests to the HF Hub`:** Harmless warning; optionally set `HF_TOKEN`, or set `HF_HUB_OFFLINE="1"` after the first download.

---

## Key Limitations & Academic Notes

- **Synthetic demo data:** Generated `work_demo/` files are fake and exist solely to test code execution. The SegFormer in demo mode is a 0.3 M-parameter random-init network.
- **Swin implementation:** Uses Hugging Face (`Swin-T` + `UperNet`) instead of MMSegmentation to avoid Windows build failures.
- **Weak labels & encroachment:** ESA WorldCover 2021 (10 m) provides weak labels. Encroachment is derived from T1→T2 land-cover change backed up by NDVI (`NDVI > 0.5` baseline, drop `> 0.2`), which can also flag seasonal/harvest changes; compare `change_agreement.json`.
- **Missing data & evidence weights:** Un-flown UAV segments and low-coverage satellite segments (`< 50%` valid at both dates, `satellite_masked`) are **not** scored as zero risk — they lose the corresponding pillar (`D` or `E`), set `E_s = NaN`, and lower `evidence_weight`.
- **AHP & predictive modeling:** Default AHP matrices are illustrative placeholders (passing CR < 0.10 only confirms internal consistency). `pf_*` values are out-of-fold spatial-block CV estimates (`independent_severity` and `service_time_yr` are excluded as features). Weibull `P_f` is an age-only baseline.
- **Sample size & RAG threshold:** Small segment counts create wide bootstrap confidence intervals in RO3 ablation plots. `TAU = 0.35` is an unvalidated starting threshold for MiniLM and should be calibrated on disjoint validation questions. The Research Assistant reports baseline stored `R_s` from script `11`, not live dashboard slider weights.

---

## Further Documentation

- [`ro1_pipeline/README.md`](ro1_pipeline/README.md) — RO1 setup, data acquisition, indicators, and limitations
- [`ro1_pipeline/README_RO2_RO3.md`](ro1_pipeline/README_RO2_RO3.md) — RO2/RO3 scripts, real UAV/asset formats, and options
- [`ro1_pipeline/README_assistant.md`](ro1_pipeline/README_assistant.md) — Research Assistant architecture, evaluation, and config
- [`ro1_pipeline/README_upload.md`](ro1_pipeline/README_upload.md) — Imagery upload feature details
- [`ro1_pipeline/CHANGES.md`](ro1_pipeline/CHANGES.md) — Version changes and `config.py` / `utils.py` additions
