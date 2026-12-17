# Changes in this version

| # | Change | Files |
|---|---|---|
| 1 | **NDVI backs up Swin.** `ndvi_only` layer (disturbance NDVI found, Swin missed); final `encroachment` = Swin change OR NDVI loss (switch `NDVI_MERGE_INTO_ENCROACHMENT`); Swin-only kept as `encroachment_swin`; agreement report `predictions/change_agreement.json`; new indicators `enc_swin_density_100`, `ndvi_only_density_100` | `05`, `06`, `config.py` |
| 2 | **Low coverage is now UNKNOWN, not safe.** Coverage is measured at both dates (`valid_both.tif`); segments below `MIN_OBS_COVERAGE` (0.5) get NaN for all satellite-derived indicators (switch `MASK_LOW_COVERAGE`). E_s becomes missing, `evidence_weight` drops in script 11. New column `satellite_masked` | `05`, `06`, `config.py` |
| 3 | **Swin metrics (mIoU / precision / recall) added to the RO3 summary** (section B0) | `12` |
| 4 | **Demo guard:** `00` and `08` refuse to run unless the work folder name contains "demo" | `utils.py`, `00`, `08` |
| 5 | Summary and READMEs updated to match | `research_code_summary.md`, `README*.md` |

Behaviour you will notice: more segments show encroachment (the NDVI backstop adds detections); segments in cloud gaps show E_s = NaN and a lower `evidence_weight`.

## Re-run order after updating (no retraining needed)
```
05  06  07  10  11  12          (03/04 and 09 are unaffected)
```

## config.py lines to add (only if you keep your own edited config.py)
Add after `NDVI_DROP = -0.2`:
```python
NDVI_MERGE_INTO_ENCROACHMENT = True
MIN_OBS_COVERAGE = 0.5
MASK_LOW_COVERAGE = True
```
Add inside the `P = { ... }` dictionary (next to `"ndvi_loss"`):
```python
    "valid_both": PRED / "valid_both.tif",
    "change_agreement": PRED / "change_agreement.json",
```
Also paste `config_RO2_RO3_block.txt` at the bottom if you do not have the RO2/RO3 settings yet.

## Also add to utils.py (if you keep your own copy)
`require_demo_folder()` - see the end of the shipped `utils.py`.
