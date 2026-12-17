# Objective 1 pipeline - environmental and ROW risk factors from satellite imagery + GIS layers

**Objective 1:** *To identify environmental and Right-of-Way (ROW) risk factors from satellite imagery and GIS layers
for pipeline corridor exposure assessment.*

This code implements the **Macro-Corridor tier** (flowchart boxes 6, 7a, 8a, 9a, 10) and the **GIS part of the
Meso-Site tier** (box 11) of your framework. Final product: one table with ~30 exposure indicators per 500 m pipeline
segment, plus maps and model metrics. Those indicators are the input of Objective 2 (AHP weighting + WLC).

| Script | What it does | Flowchart box |
|---|---|---|
| `config.py` | all settings (dates, buffers, classes, paths) | - |
| `00_make_synthetic_demo.py` | optional fake area to test everything offline | - |
| `01_pipeline_and_row.py` | centreline -> 500 m segments -> 10/50/100 m ROW buffers | 6, 10 |
| `02_download_data.py` | Sentinel-2 composites, WorldCover labels, DEM, water, rivers | 4, 6 |
| `03_make_tiles.py` | labels + 512x512 GeoTIFF tiles + leakage-free spatial split | 6, 7a |
| `04_train_swin.py` | Swin Transformer segmentation, mIoU / precision / recall | 8a |
| `05_infer_and_change.py` | inference, affine georeferencing, change detection, polygons | 9a |
| `06_gis_indicators.py` | `E_i = B_i ∩ L_enc`, densities, terrain, hydrology, flood, normalisation | 10, 11 |
| `07_summary_outputs.py` | factor table, correlation heatmap, maps, interactive map | 17 |

## 1. Setup
```
python -m venv .venv && .venv\Scripts\activate        (Windows)   |   source .venv/bin/activate   (Linux/macOS)
pip install -r requirements.txt
```
Open the folder in VS Code. **rasterio/geopandas on Windows:** if `pip` fails, use conda (`conda install -c conda-forge rasterio geopandas rasterstats`).
**GPU:** training Swin-T needs a GPU (8 GB is enough with batch size 2-4). No GPU? Use Google Colab or Kaggle (free GPU),
upload this folder and run steps 3-4 there; steps 1, 2, 5, 6, 7 run fine on a normal laptop.

**Smoke test first (10 minutes, offline):**
```
export RO1_WORK_DIR=work_demo            # PowerShell:  $env:RO1_WORK_DIR="work_demo"
python 00_make_synthetic_demo.py
python 01_pipeline_and_row.py --input work_demo/vector/raw_pipeline.gpkg
python 03_make_tiles.py
python 04_train_swin.py --init scratch-tiny --epochs 14
python 05_infer_and_change.py
python 06_gis_indicators.py
python 07_summary_outputs.py
```
The demo data are fake - never put its numbers in the thesis. Unset the variable afterwards.
**Safety guard:** `00_make_synthetic_demo.py` (and `08_make_ro2_synthetic_demo.py`) refuse to run unless the work folder name contains `demo`, so they can never overwrite your real `work/` data. On real data skip both.

## 2. How to obtain the image sources (and the other data)

| Data | Source | Cost / access | How |
|---|---|---|---|
| **Sentinel-2 L2A** (10 m, main imagery) | Microsoft Planetary Computer STAC (also Copernicus Browser) | Free, no account for this script | automatic: `02_download_data.py` |
| **PlanetScope** (3 m, optional) | Planet Education & Research (E&R) Basic programme | Free for university students, limited non-commercial use, ~3,000 km2/month, **30-day delay**; apply with your **university email** at planet.com | manual: Planet Explorer / Orders API, download `analytic_sr` 4-band GeoTIFF of your corridor, reproject to UTM. It is optional - the pipeline is built on Sentinel-2 (see note below) |
| **Land-cover labels** | ESA WorldCover 2021 (10 m, CC-BY-4.0) | Free | automatic (`02`) -> weak training labels |
| **DEM** | Copernicus DEM GLO-30 | Free | automatic (`02`) |
| **Water / flood proxy** | JRC Global Surface Water (occurrence) | Free | automatic (`02`) |
| **Rivers, drains** | OpenStreetMap (Overpass API) | Free | automatic (`02`), or your own file via `WATERWAYS_PATH` |
| **Pipeline centreline** | (1) operator / regulator / your supervisor's industry contact  (2) digitise it yourself in QGIS or Google Earth Pro from visible ROW scars  (3) OpenStreetMap `man_made=pipeline` (incomplete - check it)  (4) Global Energy Monitor oil & gas infrastructure trackers (check licence) | varies | `01 --input file.gpkg` |
| **Flood-hazard polygons, facility sites** | national water/drainage agency, operator | varies | set `FLOOD_ZONES_PATH`, `FACILITIES_PATH` in `config.py` |

**Pick a corridor first:** 20-50 km of onshore pipeline. Sentinel-2 at 10 m is the practical choice: it is free, covers
the whole corridor, and 512 px = 5.1 km. PlanetScope at 3 m means 512 px = 1.5 km and a 3,000 km2 monthly quota that a long corridor
can use up quickly; use it only if you want a finer second opinion on a few sections.

## 3. Run for real
1. `python 01_pipeline_and_row.py --input my_pipeline.gpkg` - note the corridor bbox it prints.
2. Edit `config.py`: `T1_RANGE`, `T2_RANGE` (keep T1 = 2021 so it matches WorldCover 2021) and
   **`TRAIN_BBOX`** = a 40 x 40 km (or bigger) box around your corridor. A 30 km corridor only yields ~5 tiles of 512x512 - far too few to train a
   Swin Transformer, so train on the wider area and *apply* to the corridor.
3. `python 02_download_data.py --what all` (first run takes a while: it reads the pixels over the internet; tropical cloud is why
   it builds a cloud-masked *median* of up to 40 scenes per year).
4. `python 03_make_tiles.py`
5. `python 04_train_swin.py --epochs 40` (GPU). Read the per-class IoU / precision / recall. This is the flowchart decision
   "mIoU acceptable?" - if not, tune (epochs, `--lr`, class weights, better labels) and retrain.
6. `python 05_infer_and_change.py`
7. `python 06_gis_indicators.py`
8. `python 07_summary_outputs.py`  -> everything is in `work/outputs/`.

## 4. What you get (use in Chapter 3/4)
`work/outputs/segment_indicators.gpkg/.csv` columns:
* **ROW encroachment** `enc_density_{10,50,100}` = A(B_i ∩ L_enc)/A(B_i) (your Eq. in 2.3.2 and 2.6.1), `clear_/built_new_/vegloss_density_100`,
  `ndvi_loss_frac_100` (model-free NDVI test), `enc_swin_density_100` (Swin only), `ndvi_only_density_100` (NDVI found it, Swin missed it), `n_enc_polys_100`, `enc_min_dist_m`.
  L_enc = Swin change (clearing + new built-up) **backed up by the NDVI test** (`NDVI_MERGE_INTO_ENCROACHMENT`); `predictions/change_agreement.json` reports how much the two detectors agree.
* **Land cover in 100 m buffer** `built/cropland/tree/shrub/bare/water_frac_100`
* **Terrain** `slope_mean/max_deg`, `elev_mean_m`, `relief_m`
* **Hydrology/flood** `dist_water_m`, `water_crossings`, `water_occ_mean/max`, `flood_zone_frac_100`
* **Quality** `obs_valid_frac` (share of the 100 m buffer observed at BOTH dates), `low_coverage` (< `MIN_OBS_COVERAGE`, default 50 %), `satellite_masked`.
  Low-coverage segments get **NaN** (unknown, not zero) for every satellite-derived indicator, so E_s is missing and script 11 lowers their `evidence_weight`. Terrain/hydrology (DEM, rivers) are unaffected. Set `MASK_LOW_COVERAGE=False` to keep the old behaviour.
* **`*_norm`** columns: min-max 0-1, oriented so 1.0 = more exposed -> ready for AHP-WLC in Objective 2.

Also: `factor_summary.csv`, `correlation_heatmap.png`, `map_*.png`, `risk_factor_map.html`, `model_metrics.txt`, `top_segments_*.csv`.

## 5. Decisions and honest limitations (mention these in the thesis)
* **Swin via Hugging Face, not MMSegmentation.** Same family (Swin-T encoder + UperNet decoder, shifted windows) but installs with `pip`.
  MMSegmentation/mmcv often fails to build, especially on Windows. Your report says MMSegmentation - state this change, or tell me and I will convert.
* **Weak labels.** WorldCover is itself a model product (10 m). The Swin scores from step 4 measure *agreement with WorldCover* on held-out
  spatial blocks, not truth. For a defensible evaluation, annotate 30-50 windows of your corridor in QGIS (polygons with an integer field `class_id`,
  ids as in `config.CLASS_NAMES`), keep some as an independent test set, and pass the rest with `python 03_make_tiles.py --annotations polys.gpkg` to refine labels.
* **"Encroachment" is not a class.** It is derived: natural vegetation -> bare/cleared, or anything -> built-up, between T1 and T2, kept only
  inside ROW buffers. It flags *possible* encroachment; distinguishing it from permitted construction needs official ROW records (as your report says).
* The NDVI backstop (needs NDVI > 0.5 at baseline and a drop > 0.2) can flag harvest or seasonal change as encroachment: compare `change_agreement.json` and set `NDVI_MERGE_INTO_ENCROACHMENT=False` if it over-flags.
* WorldCover has no "disturbed/cleared" notion beyond "bare/sparse vegetation"; seasonal bare fields can appear as clearing. `MIN_MAPPING_UNIT_PX` and the NDVI check reduce noise but do not remove it.
* JRC surface-water occurrence is a *proxy* for flood exposure. Use official flood-hazard polygons (`FLOOD_ZONES_PATH`) if you can get them.
* Slope comes from a 30 m DEM (a surface model); it is coarse for narrow ROWs.
* Scope: this is Objective 1 only. UAV/SegFormer, XGBoost/Weibull, AHP/WLC, PostGIS and the dashboard are Objectives 2-3.
