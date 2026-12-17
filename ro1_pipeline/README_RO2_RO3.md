# RO2 + RO3 add-on  (scripts 08-13)

Plugs into your existing `ro1_pipeline/` folder and the same `RO1_WORK_DIR`. **RO1 scripts 00-07 are unchanged.**

## 1. Install
The complete, current code (scripts 00-13) is in `ro_pipeline_full.zip`. Unzip it, replacing your old `ro1_pipeline` folder.
**If you edited your own `config.py`** (OSM_BBOX, TRAIN_BBOX, dates...), keep your file and add the lines listed in `CHANGES.md` (section "config.py lines to add") instead of overwriting it.
3. In the activated `.venv`:
```powershell
pip install -r requirements_ro2.txt
```
(`lifelines`, `sqlalchemy`, `geoalchemy2`, `psycopg2-binary` are optional - everything runs without them.)

## 2. Run the simulation (Windows PowerShell, offline, ~6 minutes on CPU)
`08` refuses to run unless the work folder name contains `demo`. RO1 must already exist in the same work folder (`work_demo\outputs\segment_indicators.csv`, `work_demo\vector\segments.gpkg`).
```powershell
$env:RO1_WORK_DIR="work_demo"
python 08_make_ro2_synthetic_demo.py
python 09_train_and_infer_segformer.py
python 10_predictive_and_reliability.py
python 11_ahp_wlc_risk_integration.py
python 12_ro3_evaluation_and_ablation.py
streamlit run 13_streamlit_dashboard.py
```
Script 09 is the slow one (about 3 minutes on a laptop CPU; it trains a tiny random SegFormer). Streamlit opens in your browser; stop it with `Ctrl+C`.
Every output and plot is labelled **SIMULATED - synthetic data** (flag file `work_demo\SIMULATED.flag`).

| Script | Does | Main outputs (`work_demo\outputs\`) |
|---|---|---|
| 08 | fake 0.5 cm/px UAV tiles + masks, fake asset records; 40 % of segments un-flown | `asset_records.csv`, `..\uav\tiles\*` |
| 09 | SegFormer, per-class IoU/P/R, s/tile, memory, cm2 and m quantification, segment aggregation | `uav_tile_defects.csv`, `uav_segment_defects.csv`, `..\models\uav_metrics.json` |
| 10 | XGBoost / RF / LightGBM / LogReg + Weibull, spatial-block CV | `model_comparison.csv`, `segment_pf.csv`, `weibull_fit.json` |
| 11 | AHP (CR < 0.10 enforced) + WLC, tiers, optional PostGIS | `final_segment_risk.gpkg/.csv`, `ahp_weights.json` |
| 12 | RO3: measurement error, ablation, event capture, AHP +/-15 % sensitivity | 4 PNGs, `ro3_evaluation_summary.txt`, tables |
| 13 | Streamlit: live AHP sliders, filters, map, CSV export | - |

Useful options: `09 --mode gpu` (SegFormer-B0 pretrained, needs GPU + internet), `09 --batch-size 4`, `10 --weibull-strata cathodic_protection`,
`11 --missing prior`, `11 --ahp-matrix my_ahp.json`, `11 --postgis-uri postgresql+psycopg2://user:pw@host:5432/db`, `12 --bootstrap 1000`.

## 3. Using REAL data instead of the simulation
* **UAV tiles** (`work\uav\tiles\`): per tile `<tile_id>_img.tif` (3-band uint8 GeoTIFF), `<tile_id>_mask.tif` (uint8: 0 bg, 1 corrosion, 2 crack, 3 coating_loss),
  optional `<tile_id>_pipe.tif` (1 = pipe surface). Plus `work\uav\uav_tile_index.csv` with columns `tile_id, segment_id, gsd_m, tile_px`.
  Use `09 --no-pipe-mask` if you have no pipe mask (whole tile = inspected area). Use `--mode gpu`, 512 px tiles.
* **`asset_records.csv`**: one row per asset with the columns listed in script 08. `independent_severity` must come from field-verified inspection, constant per segment.
* **AHP**: replace the illustrative matrices with your expert-survey judgements (`11 --ahp-matrix`, fractions written as strings: `"1/3"`).

## 4. Things you must understand before putting numbers in the thesis
* **Everything printed from `work_demo` is fake.** In the simulation the "independent severity" is generated from the same hidden condition as the defects and failures,
  so the ablation can only test the code, not your hypothesis. Real conclusions need real UAV data and real field severity labels.
* **The default AHP matrices are placeholders**, not expert judgements. A passing CR only means the placeholder is self-consistent.
* **Un-flown segments are not zero-risk, but they are structurally disadvantaged.** With `--missing renorm` they lose the D pillar (the heaviest weight), so
  they rarely reach "High" (in the demo all 4 High segments are UAV-inspected). Read `evidence_weight`, and use the ranking of un-flown segments to *plan UAV flights*.
* **Segments with poor satellite coverage** (cloud / no data) lose the E pillar in the same way: E_s is NaN, the segment is scored on the other pillars and its `evidence_weight` drops.
* **Few segments => huge uncertainty.** With ~4 severity-2 segments the bootstrap intervals in `ablation_event_capture.png` span 0-100 %. Differences between variants
  smaller than those intervals are not evidence. (In the demo the predictive pillar did NOT improve the ranking.)
* `pf_*` values are out-of-fold (spatial-block CV); `independent_severity` and `service_time_yr` are never model features.
* Weibull `P_f = 1 - R(t)` here is an age-only baseline; `pf_weibull_5yr` is the conditional 5-year failure probability.
* Crack length is a skeleton-link estimate (exact on straight lines, approximate on branching cracks). Models trained with class weights over-predict areas slightly
  (visible as a positive bias in `physical_error.csv`).
* The SegFormer in demo mode is a 0.3 M-parameter random-init network on easy synthetic imagery; its mIoU says nothing about real UAV performance.
