# Vision Transformer and GIS Framework for Multi-Tier Pipeline Risk Analytics: what the code does

## 1. Purpose

The code builds a decision-support tool that ranks onshore pipeline segments by risk, so inspection effort goes where it is most needed. It combines three tiers of evidence. Everything is organised by **segment**: the pipeline is cut into ~500 m pieces and each piece gets its own score.

| Tier | Evidence | Question it answers |
|---|---|---|
| **Macro-Corridor** | Satellite images (Sentinel-2) | Is something changing around the pipeline: clearing, construction, vegetation loss? |
| **Meso-Site** | Terrain, river and flood layers | Is the ground unstable or flood-prone near the pipe? |
| **Micro-Asset** | UAV photos and maintenance records | Is the pipe corroded or cracked, and is it likely to fail? |

## 2. Demo mode vs real data

| Script | Role | Demo (`work_demo/`) | Real corridor (`work/`) |
|---|---|---|---|
| `00_make_synthetic_demo.py` | **Demo only.** Generates fake satellite, DEM, river and pipeline data for offline testing | run | **skip** |
| `08_make_ro2_synthetic_demo.py` | **Demo only.** Generates fake UAV tiles and asset records, and writes `SIMULATED.flag` | run | **skip** |
| `02_download_data.py` | Downloads real Sentinel-2, WorldCover, DEM and water data (needs internet) | skip (demo already holds the rasters) | run |
| all other scripts | Real analysis code, identical in both modes | run | run |

In real mode you supply what `00` and `08` only imitate: the pipeline centreline (`01 --input`), the UAV tiles and masks, and `asset_records.csv`. Output folders whose name contains "demo", or that hold `SIMULATED.flag`, label every result **"SIMULATED – synthetic data"**. Both scripts refuse to run unless the work folder name contains "demo", so they cannot overwrite real data in `work/`.

## 3. Objective 1: find risk factors from satellite and GIS data (scripts 01–07)

1. **01**: cuts the centreline into segments and draws 10, 50 and 100 m ROW buffers.
2. **02**: downloads cloud-masked yearly Sentinel-2 composites (baseline and recent), ESA WorldCover labels, DEM, surface-water occurrence and rivers.
3. **03–04**: cuts 512×512 GeoTIFF tiles, splits them by spatial block (no leakage) and trains a **Swin Transformer** (UperNet decoder) to classify **six land-cover classes**: `tree_cover`, `shrub_grass`, `cropland`, `built_up`, `bare_cleared`, `water`. Reports mIoU, precision and recall per class.
4. **05**: runs the model on both dates, georeferences the class maps and detects change: `clearing` (vegetation → bare), `built_new` (→ built-up), `vegloss`, and their union `encroachment`. A **model-free NDVI check** (`ndvi_loss`: NDVI(baseline) > 0.5 and a drop of more than 0.2) backs up the Swin change layers. Vegetation loss it finds that Swin missed (`ndvi_only`) is merged into the final `encroachment` layer (switch `NDVI_MERGE_INTO_ENCROACHMENT`); the Swin-only version is kept as `encroachment_swin`, and the agreement between the two detectors is saved in `change_agreement.json`.
5. **06**: for every segment computes encroachment density D = A(B ∩ L_enc) / A(B) at each buffer size, land-cover fractions, slope and relief, distance to rivers, river crossings, surface-water occurrence and flood-zone overlap, plus 0–1 normalised copies.
6. **07**: factor tables, correlation heatmap, maps, and a copy of the Swin metrics (`model_metrics.txt`).

**Missing-data rule:** a segment whose 100 m buffer is less than 50% observed at both dates (cloud or no data) is flagged `low_coverage`, with `obs_valid_frac` giving the observed share. All its satellite-derived indicators become **NaN** (unknown, never zero), so its exposure pillar is missing and script 11 lowers its `evidence_weight`. This mirrors the `uav_inspected` rule in RO2. Terrain and hydrology indicators come from the DEM and rivers and are unaffected.

**Output:** about 30 risk indicators per segment, plus maps.

## 4. Objective 2: combine all evidence into one risk score (scripts 08–11, 13)

- **08**: demo only, see section 2.
- **09, UAV defects:** a **SegFormer** finds corrosion, cracks and coating loss in drone tiles and converts pixels to physical units: `corrosion_area_cm2 = N × GSD² × 10000`, crack length from the skeleton centreline (m), and defect density. Segments the UAV did not fly get `uav_inspected = False` and **NaN**, never zero.
- **10, failure forecasting:** XGBoost, RandomForest, LightGBM and Logistic Regression plus a two-parameter **Weibull** reliability model, evaluated with spatial-block cross-validation. Produces failure probability `P_f` per segment (`pf_xgboost`, `pf_weibull`).
- **11, integration:** **AHP** derives weights for the four pillars: ROW & environmental exposure (E), UAV defect condition (D), terrain instability (T), hydrological & flood hazard (H). It verifies the **Consistency Ratio CR < 0.10** and stops if the matrix fails. A Weighted Linear Combination gives `R_s` in [0, 1], classed Low / Moderate / High / Critical. An **optional predictive-enhanced variant** adds script 10's `P_f` as a fifth pillar (`R_s_pf`). Segments missing a pillar (un-flown by the UAV, or low satellite coverage) are scored on the pillars that exist, with `evidence_weight` showing how complete the evidence is.
- **13, dashboard:** Streamlit app with live AHP sliders, tier and UAV-status filters, map, priority table and CSV export.

**Output:** `final_segment_risk.gpkg/.csv` and the dashboard.

## 5. Objective 3: test whether the method works (script 12)

- **AI model accuracy:**
  - Segmentation: Swin (land cover) and SegFormer (UAV defects): `mIoU`, `Precision`, `Recall`. Swin metrics come from script 04 and SegFormer metrics from script 09; both are reported in script 12's summary.
  - Failure prediction (tabular models and Weibull): `Recall`, `ROC-AUC`, `PR-AUC`, `Brier score`, plus calibration curves.
  - UAV physical measurement error: MAE and relative error for corrosion area (**cm²**) and crack length (**metres**).
- **Efficiency:** inference seconds per tile, peak memory, parameter count.
- **Ablation:** four variants ranked against an independent field-severity label: satellite only; satellite + UAV; full GIS-MCDA; full GIS-MCDA + `P_f`.
- **Event capture:** share of truly severe segments found in the top 10, 20 and 30% of the ranking, with bootstrap confidence intervals.
- **AHP sensitivity:** each weight ±15%, then rank stability (Spearman, Kendall tau, top-5 stability).

**Output:** four figures and `ro3_evaluation_summary.txt`.

## 6. How the pieces connect

```
[demo only: 00]            [demo only: 08]
 fake RO1 data              fake UAV + asset data
      |                           |
Satellite + GIS ──► RO1 (01–07) ──► E, T, H indicators ─────┐
UAV photos ───────► 09 SegFormer ──► D (defects) ────────────┤
Asset records ────► 10 models + Weibull ──► P_f (optional) ──┤
                                                             ▼
                      11  AHP weights (CR < 0.10) + WLC ──► R_s, risk tier
                                                             │
                              13 dashboard         12 RO3 evaluation
```

## 7. Current status

- The software is complete and tested end to end on synthetic data, including a simulated cloud gap.
- Numbers from `work_demo/` are not thesis results.
- The default AHP matrices are placeholders until replaced with expert-survey judgements.
- Real results need real satellite data, UAV photos, asset records and field-verified severity labels.
