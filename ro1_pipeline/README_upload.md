# Upload your own imagery (dashboard tab "Upload imagery")

A third tab of the Streamlit dashboard lets you add **your own satellite or UAV imagery**. Files are checked and converted automatically.
**Nothing in the pipeline changes until you press Install**, and every file that an install replaces is copied to a backup folder first.

```powershell
$env:RO1_WORK_DIR="work"            # your REAL work folder (script 01 must have been run: uploads are checked against your segments and corridor)
streamlit run 13_streamlit_dashboard.py     # tab "Upload imagery"
```

## Which files can I upload?  (required file types)

#### A. Satellite imagery  (two images of the same place: a baseline date and a recent date)

| Item | Requirement |
|---|---|
| **File type** | **GeoTIFF** (`.tif` or `.tiff`), one file per date |
| **Bands** | **At least 4 bands: Red, Green, Blue and Near-infrared (NIR).** Choose the band order below (extra bands are ignored). The NIR band is needed for NDVI |
| **Pixel values** | One of: 16-bit reflectance x 10,000 (0 = no data) / Sentinel-2 L2A digital numbers with the +1000 offset / floating-point reflectance 0 to 1 |
| **Georeferencing** | The coordinate system (CRS) must be stored in the file. Any CRS is accepted; it is converted to the project's UTM zone automatically |
| **Resolution** | 10 m per pixel is the design value (Sentinel-2). Other resolutions are resampled to 10 m, but the Swin model was trained at 10 m |
| **Coverage** | Must cover the pipeline corridor (at least 80 % recommended). Files are clipped to the corridor |
| **Quality** | **Cloud-free** composite or scene (clouds are not detected: a cloud looks like a land change). Use the same sensor and season for both dates |
| **Both dates** | Upload baseline (older) and recent (newer) together; both are placed on the same grid |
| **Not accepted** | JPEG/PNG/PDF or screenshots, images without a CRS, 3-band colour images, 8-bit "visual" products (no NIR, not reflectance) |

#### B. UAV (drone) imagery  (close-ups of the pipe surface)

| Item | Requirement |
|---|---|
| **File type** | **GeoTIFF** (`.tif`/`.tiff`, preferred: location is read from the file) **or JPEG/PNG** (`.jpg`, `.jpeg`, `.png`: you type the ground resolution and choose the pipeline segment) |
| **Channels** | **RGB, 8-bit** (3 channels; a 4th alpha channel is ignored). Not accepted: 16-bit, RAW, thermal, multispectral, video |
| **Ground resolution (GSD)** | The SegFormer model was trained at about **0.5 cm per pixel**; within +/-25 % is recommended. GeoTIFF: read from the file. JPEG/PNG: you enter it |
| **Size** | At least **256 x 256 pixels**. Larger images are cut into 256 x 256 tiles (an incomplete strip at the edge is dropped) |
| **View** | Straight-down (nadir), sharp, evenly lit close-ups of the pipe; the pipe should fill a large part of the image |
| **Link to the pipeline** | Every tile needs a `segment_id`: assigned automatically from the GeoTIFF location (nearest centreline within 50 m) or chosen by you |
| **Masks** | Not required. Without a pipe mask the whole tile counts as inspected surface |
| **Not accepted** | Tilted (oblique) photos, videos, images of something other than the pipeline |

## What happens to an upload
1. **Check** - format, bands, pixel type, CRS, resolution, coverage of your corridor, clouds (heuristic), UAV size and resolution. Problems are shown in plain words; errors block installation.
2. **Convert (staging)** - satellite images are reprojected, resampled to 10 m, put in the order Red-Green-Blue-NIR, converted to 16-bit reflectance x 10,000 and clipped to the corridor grid (both dates on the **same** grid, which script 05 needs). UAV images are cut into 256 x 256 tiles, reprojected to the project CRS and linked to a `segment_id`. Staging folder: `<work>\uploads\staging`.
3. **Install (your decision)** - satellite: replaces `raster\s2_T1.tif` and `s2_T2.tif`; UAV: adds the tiles to `uav\tiles` and rows to `uav\uav_tile_index.csv` (columns `has_mask = False`, `source = upload`). Backups: `<work>\uploads\backup\<time>`; log: `<work>\uploads\install_log.csv`.
4. **Run the pipeline** - the tab prints the exact commands. Satellite: `05, 06, 07, 10, 11, 12`. UAV: `09 --skip-train, 11, 12`.

Demo folders (name contains "demo" or `SIMULATED.flag`) need an extra tick before installing, so real imagery is never mixed into simulated results.

## Behaviour you should know about
* **UAV tiles without a mask are only predicted.** Script 09 (now image-only aware) never trains on them and never scores them; their `gt_*` columns stay empty (NaN), not zero. A segment that receives tiles changes from "not inspected" to "inspected" after script 09 is re-run. Script 12 leaves segments that contain uploaded tiles out of the measurement-error comparison.
* **No pipe mask = the whole tile counts as inspected surface.** `inspected_area_cm2` and `defect_density` then include soil and vegetation. Use close-ups of the pipe, or put your own pipe masks (`<tile_id>_pipe.tif`, 1 = pipe) into `uav\tiles` before running script 09.
* **Ground resolution matters.** cm2 and metres come from the GSD. GeoTIFF: read from the file. JPEG/PNG: you type it; georeferencing for these is approximate (centred on the segment you choose) and is only used to place the predicted masks.
* **Clouds are not removed.** Upload cloud-free composites; a cloud looks like land change to script 05.
* **The models are not retrained by uploading.** The Swin / SegFormer models keep what they learned from their training data. The demo models are tiny and random: meaningful results need models trained on real labelled data. If you re-train (scripts 02-04) with new satellite imagery, re-download the labels too (script 02), because they must share the grid of the baseline image.
* **File size and memory.** Streamlit holds an uploaded file in memory. The limit is set to 1 GB (`.streamlit\config.toml`). For very large GeoTIFFs choose **Use files on this computer** and type the path instead of uploading.

## What was tested (and what was not)
Tested with synthetic data derived from the demo: band orders, value scales, reprojection from WGS84, 5 m resolution, bad files (3 bands, 8-bit, no CRS, no overlap, 16-bit), UAV GeoTIFF/JPEG/PNG, a WGS84 mosaic cut into tiles, install with backup, and a full run of scripts 05, 06, 09, 10, 11 and 12 on installed uploads (satellite indicators identical to the originals). **Not tested:** real Sentinel-2 / PlanetScope / drone files, Windows file paths, very large files.
