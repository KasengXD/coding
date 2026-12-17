"""
config.py - single place to change every setting of the Objective 1 pipeline.

Objective 1 (from your report):
    "To identify environmental and Right-of-Way (ROW) risk factors from satellite
     imagery and GIS layers for pipeline corridor exposure assessment."

Everything the scripts read/write lives under WORK (default: ./work).
To use another folder:   Linux/macOS:  export RO1_WORK_DIR=work_demo
                         PowerShell:   $env:RO1_WORK_DIR="work_demo"
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("RO1_WORK_DIR", ROOT / "work"))

VECTOR = WORK / "vector"
RASTER = WORK / "raster"
TILES = WORK / "tiles"
MODELS = WORK / "models"
PRED = WORK / "predictions"
OUT = WORK / "outputs"
for _d in (VECTOR, RASTER, TILES, MODELS, PRED, OUT):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. PIPELINE + ROW GEOMETRY  (script 01)
# ----------------------------------------------------------------------------
# Best option: your own centreline (from the operator, regulator, or digitised in
# QGIS / Google Earth Pro) -> pass it with  python 01_pipeline_and_row.py --input file.gpkg
# Fallback: download pipelines from OpenStreetMap inside this box (lon/lat):
#           (west, south, east, north).  Find a box with https://bboxfinder.com
OSM_BBOX = None            # e.g. (101.50, 3.00, 101.80, 3.30)  <- EXAMPLE FORMAT ONLY
SEGMENT_LENGTH_M = 500     # each pipeline segment is ~500 m (the unit of risk reporting)
BUFFERS_M = (10, 50, 100)  # ROW buffers from your report (Section 2.3.2)
CORRIDOR_HALF_WIDTH_M = 2000   # corridor of interest used to clip downloads and tiles

# ----------------------------------------------------------------------------
# 2. SATELLITE + GIS DATA  (script 02)
# ----------------------------------------------------------------------------
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
# Two annual composites. T1 = baseline. T2 = recent. Use the same months/season span.
# T1 = 2021 on purpose: ESA WorldCover v200 (the free training labels) is for 2021.
T1_RANGE = "2021-01-01/2021-12-31"
T2_RANGE = "2025-01-01/2025-12-31"
S2_MAX_CLOUD = 70          # % scene-level cloud filter (tropics are cloudy -> keep loose)
S2_MAX_SCENES = 40         # use at most this many least-cloudy scenes per composite
S2_RES_M = 10
DEM_RES_M = 30
WORLDCOVER_VERSION = "2.0.0"   # "2.0.0" = year 2021, "1.0.0" = year 2020

# Optional bigger area ONLY for training the Swin model (a 20-50 km corridor gives just
# a handful of 512x512 tiles - too few to train). (west, south, east, north) lon/lat.
# Suggested size: 40 x 40 km or more, covering similar landscapes to your corridor.
TRAIN_BBOX = None

# Optional extra GIS layers you may have (None = skip). Any format GeoPandas can read.
WATERWAYS_PATH = None      # None -> downloaded from OpenStreetMap by script 02
FLOOD_ZONES_PATH = None    # official flood-hazard polygons (e.g. from the water/drainage agency)
FACILITIES_PATH = None     # polygons of compressor / pumping / valve / metering / terminal sites

# ----------------------------------------------------------------------------
# 3. CLASSES (6 land-cover classes mapped from ESA WorldCover codes)
# ----------------------------------------------------------------------------
CLASS_NAMES = ["tree_cover", "shrub_grass", "cropland", "built_up", "bare_cleared", "water"]
WORLDCOVER_TO_CLASS = {10: 0, 20: 1, 30: 1, 40: 2, 50: 3, 60: 4, 80: 5, 90: 1, 95: 0}
IGNORE = 255                          # ignore-label / nodata in label + prediction rasters
VEG = (0, 1)                          # natural vegetation classes
BUILT, CLEARED = 3, 4                 # "new" values of these classes = encroachment signal
MIN_MAPPING_UNIT_PX = 5               # drop change blobs < 5 px (= 500 m2 at 10 m)
NDVI_MIN_T1 = 0.5                     # model-free vegetation-loss test: NDVI(T1) above this ...
NDVI_DROP = -0.2                      # ... and NDVI(T2) - NDVI(T1) below this
NDVI_MERGE_INTO_ENCROACHMENT = True   # True: encroachment = Swin (clearing|built_new) OR ndvi_loss  (NDVI backs up Swin)
                                      # False: NDVI stays a separate indicator; encroachment = Swin only
MIN_OBS_COVERAGE = 0.5                # a segment whose 100 m buffer is < 50 % observed (both dates) is "low coverage"
MASK_LOW_COVERAGE = True              # True: satellite-derived indicators of low-coverage segments become NaN
                                      # (unknown, NOT zero) -> E_s is missing and evidence_weight drops in script 11

# ----------------------------------------------------------------------------
# 4. TILING + MODEL  (scripts 03-05)
# ----------------------------------------------------------------------------
TILE = 512                  # report: 512 x 512 GeoTIFF tiles
INFER_STRIDE = 384          # 128 px overlap when stitching predictions
BLOCK_TILES = 2             # spatial block size (in tiles) for leakage-free split
SPLIT = (0.70, 0.15, 0.15)  # train / val / test fractions of spatial blocks
MIN_VALID_FRAC = 0.5        # skip tiles with < 50 % valid pixels
REFLECTANCE_SCALE = 0.30    # reflectance 0..0.30 is stretched to 0..1 for the network
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_INIT = "openmmlab/upernet-swin-tiny"   # Swin-T encoder + UperNet decoder
SEED = 42

# ----------------------------------------------------------------------------
# 5. INDICATORS  (script 06) - sign = direction of risk after normalisation
#    +1 : larger value  -> higher exposure     -1 : larger value -> LOWER exposure
# ----------------------------------------------------------------------------
INDICATOR_DIRECTION = {
    "enc_density_10": +1, "enc_density_50": +1, "enc_density_100": +1,
    "clear_density_100": +1, "built_new_density_100": +1, "vegloss_density_100": +1,
    "ndvi_loss_frac_100": +1, "enc_min_dist_m": -1, "water_crossings": +1,
    "built_frac_100": +1, "cropland_frac_100": +1,
    "slope_mean_deg": +1, "slope_max_deg": +1,
    "dist_water_m": -1, "water_occ_mean": +1, "flood_zone_frac_100": +1,
}

# ----------------------------------------------------------------------------
# File locations
# ----------------------------------------------------------------------------
P = {
    "raw_pipeline": VECTOR / "raw_pipeline.gpkg",
    "segments": VECTOR / "segments.gpkg",           # layers: segments, row_buffers
    "corridor": VECTOR / "corridor_aoi.gpkg",
    "waterways": VECTOR / "waterways.gpkg",
    "s2_T1": RASTER / "s2_T1.tif", "s2_T2": RASTER / "s2_T2.tif",
    "wc_T1": RASTER / "worldcover_T1.tif",
    "train_s2": RASTER / "train_s2_T1.tif", "train_wc": RASTER / "train_worldcover_T1.tif",
    "labels": RASTER / "labels_T1.tif",
    "dem": RASTER / "dem.tif", "gsw": RASTER / "gsw_occurrence.tif",
    "tile_index": TILES / "tile_index.csv",
    "best_model": MODELS / "best", "metrics": MODELS / "metrics.json",
    "class_T1": PRED / "class_T1.tif", "class_T2": PRED / "class_T2.tif",
    "conf_T2": PRED / "conf_T2.tif",
    "change_polys": PRED / "change_polygons.gpkg",
    "ndvi_loss": PRED / "ndvi_loss_mask.tif",
    "valid_both": PRED / "valid_both.tif",
    "change_agreement": PRED / "change_agreement.json",
    "indicators_gpkg": OUT / "segment_indicators.gpkg",
    "indicators_csv": OUT / "segment_indicators.csv",
    "facility_gpkg": OUT / "facility_indicators.gpkg",
}


# ============================================================================
# RO2 / RO3 additions (scripts 08-13).  Everything above is unchanged RO1.
# ============================================================================
UAV_DIR = WORK / "uav"
UAV_TILES = UAV_DIR / "tiles"
UAV_PRED = UAV_DIR / "pred"
for _d in (UAV_DIR, UAV_TILES, UAV_PRED):
    _d.mkdir(parents=True, exist_ok=True)

UAV_GSD_M = 0.005                  # 0.5 cm per pixel
UAV_TILE_PX = 256                  # CPU demo. Use 512 for real GPU training (script 09 --tile-px)
UAV_CLASS_NAMES = ["background", "corrosion", "crack", "coating_loss"]
UAV_SPLIT = (0.70, 0.15, 0.15)     # train / val / test, split by SEGMENT id (no tile leakage)

P.update({
    "uav_index": UAV_DIR / "uav_tile_index.csv",
    "uav_split": UAV_DIR / "uav_split.csv",
    "uav_model": MODELS / "segformer_best",
    "uav_metrics": MODELS / "uav_metrics.json",
    "asset_records": OUT / "asset_records.csv",
    "uav_tile_defects": OUT / "uav_tile_defects.csv",
    "uav_segment_defects": OUT / "uav_segment_defects.csv",
    "model_comparison": OUT / "model_comparison.csv",
    "oof_predictions": OUT / "oof_predictions.csv",
    "segment_pf": OUT / "segment_pf.csv",
    "reliability_json": OUT / "weibull_fit.json",
    "ahp_json": OUT / "ahp_weights.json",
    "final_gpkg": OUT / "final_segment_risk.gpkg",
    "final_csv": OUT / "final_segment_risk.csv",
    "ro3_summary": OUT / "ro3_evaluation_summary.txt",
    "sim_flag": WORK / "SIMULATED.flag",
})

# ---- pillar definitions: (RO1 column, risk direction, weight INSIDE the pillar) ---------
# If the RO1 table has `<col>_norm` it is used as-is (RO1 already oriented it); otherwise the
# raw column is min-max normalised here.  Columns that do not exist are skipped and the
# remaining weights are re-normalised, so a missing optional layer never silently becomes 0.
PILLAR_INDICATORS = {
    "E": [("enc_density_10", +1, .20), ("enc_density_50", +1, .15), ("enc_density_100", +1, .10),
          ("vegloss_density_100", +1, .10), ("clear_density_100", +1, .05),
          ("built_new_density_100", +1, .10), ("ndvi_loss_frac_100", +1, .10),
          ("enc_min_dist_m", -1, .10), ("built_frac_100", +1, .05), ("cropland_frac_100", +1, .05)],
    "T": [("slope_mean_deg", +1, .40), ("slope_max_deg", +1, .30), ("relief_m", +1, .30)],
    "H": [("dist_water_m", -1, .30), ("water_crossings", +1, .25), ("water_occ_mean", +1, .20),
          ("water_occ_max", +1, .10), ("flood_zone_frac_100", +1, .15)],
}
DEFECT_SUBWEIGHTS = {"corrosion_frac": .40, "crack_density": .35, "coating_frac": .25}   # inside D_s
PF_WEIGHTS = {"pf_xgboost": .60, "pf_weibull": .40}                                      # inside P_s

# ---- AHP pairwise matrices (Saaty 1-9 scale; a_ij = importance of row i over column j) ----
# !! These are ILLUSTRATIVE judgements so the code runs. Replace them with the judgements of your
# !! expert survey (or pass --ahp-matrix file.json to script 11). CR must be < 0.10.
AHP_NAMES_4 = ["E", "D", "T", "H"]     # exposure, UAV defects, terrain, hydrology
AHP_MATRIX_4 = [[1,   1/2, 2,   1],
                [2,   1,   3,   2],
                [1/2, 1/3, 1,   1/2],
                [1,   1/2, 2,   1]]
AHP_NAMES_5 = ["E", "D", "T", "H", "P"]    # + predictive failure probability pillar
AHP_MATRIX_5 = [[1,   1/2, 2,   1,   1/2],
                [2,   1,   3,   2,   1],
                [1/2, 1/3, 1,   1/2, 1/3],
                [1,   1/2, 2,   1,   1/2],
                [2,   1,   3,   2,   1]]
RISK_TIER_BREAKS = (0.25, 0.50, 0.75)  # Low < .25 <= Moderate < .50 <= High < .75 <= Critical
RISK_TIER_NAMES = ("Low", "Moderate", "High", "Critical")
