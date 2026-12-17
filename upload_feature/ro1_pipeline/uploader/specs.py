"""
uploader/specs.py - the ONE place that defines which imagery files the dashboard accepts.
The upload tab, README_upload.md and the validators all use these constants, so the instructions never drift
from what the code really checks.
"""
SAT_EXTS = (".tif", ".tiff")
UAV_GEO_EXTS = (".tif", ".tiff")
UAV_PLAIN_EXTS = (".jpg", ".jpeg", ".png")
ASSIGN_MAX_DIST_M = 50.0            # a georeferenced UAV tile is linked to a segment centreline at most this far away
MIN_COVERAGE_ERROR = 0.20           # corridor covered by valid pixels: below -> error
MIN_COVERAGE_WARN = 0.80            #                                     below -> warning
BRIGHT_WARN_FRAC = 0.05             # share of near-white pixels that triggers the cloud warning

# source band positions (0-based) that become Red, Green, Blue, NIR
BAND_ORDERS = {
    "Red, Green, Blue, NIR  (pipeline order; e.g. an export of Sentinel-2 B4, B3, B2, B8)": (0, 1, 2, 3),
    "Blue, Green, Red, NIR  (PlanetScope, Sentinel-2 B2, B3, B4, B8 in numeric order)": (2, 1, 0, 3),
}
VALUE_SCALES = {
    "reflectance_x10000": "16-bit integers: reflectance x 10,000 (about 0 to 10,000; 0 = no data)  - PlanetScope analytic_sr, most Earth Engine exports",
    "s2_dn_offset1000": "Sentinel-2 L2A digital numbers WITH the +1000 offset (raw Copernicus download, processing baseline 04.00 or newer)",
    "float_reflectance": "Floating-point reflectance from 0.0 to 1.0",
}


def instructions_markdown(tile_px, gsd_cm, epsg=None, bbox=None):
    crs = f"EPSG:{epsg}" if epsg else "the project's UTM zone"
    cor = (f" Your pipeline corridor spans x {bbox[0]:.0f} to {bbox[2]:.0f} m, y {bbox[1]:.0f} to {bbox[3]:.0f} m in {crs}."
           if bbox else "")
    return f"""
#### A. Satellite imagery  (two images of the same place: a baseline date and a recent date)

| Item | Requirement |
|---|---|
| **File type** | **GeoTIFF** (`.tif` or `.tiff`), one file per date |
| **Bands** | **At least 4 bands: Red, Green, Blue and Near-infrared (NIR).** Choose the band order below (extra bands are ignored). The NIR band is needed for NDVI |
| **Pixel values** | One of: 16-bit reflectance x 10,000 (0 = no data) / Sentinel-2 L2A digital numbers with the +1000 offset / floating-point reflectance 0 to 1 |
| **Georeferencing** | The coordinate system (CRS) must be stored in the file. Any CRS is accepted; it is converted to {crs} automatically |
| **Resolution** | 10 m per pixel is the design value (Sentinel-2). Other resolutions are resampled to 10 m, but the Swin model was trained at 10 m |
| **Coverage** | Must cover the pipeline corridor (at least 80 % recommended).{cor} Files are clipped to the corridor |
| **Quality** | **Cloud-free** composite or scene (clouds are not detected: a cloud looks like a land change). Use the same sensor and season for both dates |
| **Both dates** | Upload baseline (older) and recent (newer) together; both are placed on the same grid |
| **Not accepted** | JPEG/PNG/PDF or screenshots, images without a CRS, 3-band colour images, 8-bit "visual" products (no NIR, not reflectance) |

#### B. UAV (drone) imagery  (close-ups of the pipe surface)

| Item | Requirement |
|---|---|
| **File type** | **GeoTIFF** (`.tif`/`.tiff`, preferred: location is read from the file) **or JPEG/PNG** (`.jpg`, `.jpeg`, `.png`: you type the ground resolution and choose the pipeline segment) |
| **Channels** | **RGB, 8-bit** (3 channels; a 4th alpha channel is ignored). Not accepted: 16-bit, RAW, thermal, multispectral, video |
| **Ground resolution (GSD)** | The SegFormer model was trained at about **{gsd_cm:.1f} cm per pixel**; within +/-25 % is recommended. GeoTIFF: read from the file. JPEG/PNG: you enter it |
| **Size** | At least **{tile_px} x {tile_px} pixels**. Larger images are cut into {tile_px} x {tile_px} tiles (an incomplete strip at the edge is dropped) |
| **View** | Straight-down (nadir), sharp, evenly lit close-ups of the pipe; the pipe should fill a large part of the image |
| **Link to the pipeline** | Every tile needs a `segment_id`: assigned automatically from the GeoTIFF location (nearest centreline within {ASSIGN_MAX_DIST_M:.0f} m) or chosen by you |
| **Masks** | Not required. Without a pipe mask the whole tile counts as inspected surface |
| **Not accepted** | Tilted (oblique) photos, videos, images of something other than the pipeline |
"""
