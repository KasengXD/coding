"""
STEP 1 - Pipeline centreline -> 500 m segments -> ROW buffers (10 / 50 / 100 m).

Run:
    python 01_pipeline_and_row.py --input my_pipeline.gpkg      # your own centreline (best)
    python 01_pipeline_and_row.py                               # OSM fallback (needs config.OSM_BBOX)

Outputs (work/vector/):
    segments.gpkg   layer "segments"     one LineString per segment  (segment_id, length_m)
                    layer "row_buffers"  nested buffers B_i, one row per (segment, distance)
    corridor_aoi.gpkg                    corridor of interest (centreline +/- CORRIDOR_HALF_WIDTH_M)
"""
import argparse

import geopandas as gpd
import pandas as pd
from shapely import union_all
from shapely.ops import linemerge, substring, unary_union

import config as C
from utils import load_lines, overpass_lines, utm_epsg


def split_into_segments(lines_gdf, target_len):
    """Merge touching lines, then cut into ~equal pieces close to target_len metres."""
    u = unary_union(list(lines_gdf.geometry))
    merged = linemerge(u) if u.geom_type == "MultiLineString" else u   # single line: nothing to merge
    parts = list(merged.geoms) if merged.geom_type == "MultiLineString" else [merged]
    parts.sort(key=lambda g: (round(g.bounds[0]), round(g.bounds[1])))   # stable west->east ids
    pieces = []
    for part in parts:
        n = max(1, int(round(part.length / target_len)))
        step = part.length / n
        pieces += [substring(part, k * step, (k + 1) * step) for k in range(n)]
    return pieces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="your pipeline centreline file (gpkg/shp/geojson/kml)")
    args = ap.parse_args()

    # 1) load -----------------------------------------------------------------------
    if args.input:
        lines = load_lines(args.input)
        print(f"Loaded {len(lines)} line(s) from {args.input}")
    else:
        if C.OSM_BBOX is None:
            raise SystemExit("No input given. Use --input file.gpkg or set OSM_BBOX in config.py")
        print("Downloading pipelines from OpenStreetMap ...")
        lines = overpass_lines(C.OSM_BBOX, '["man_made"="pipeline"]')
        if lines.empty:
            raise SystemExit("OSM returned no pipelines in OSM_BBOX. Use your own file (--input).")
        print(f"OSM returned {len(lines)} way(s). CHECK them on a map - OSM is often incomplete.")
    lines.to_file(C.P["raw_pipeline"], driver="GPKG")

    # 2) reproject to a metric CRS (UTM) ------------------------------------------------
    cx, cy = union_all(list(lines.to_crs(4326).geometry)).centroid.coords[0]
    epsg = utm_epsg(cx, cy)
    lines = lines.to_crs(epsg)
    print(f"Analysis CRS: EPSG:{epsg}")

    # 3) segments ---------------------------------------------------------------------
    pieces = split_into_segments(lines, C.SEGMENT_LENGTH_M)
    seg = gpd.GeoDataFrame(
        {"segment_id": [f"SEG{i + 1:04d}" for i in range(len(pieces))],
         "length_m": [p.length for p in pieces]},
        geometry=pieces, crs=epsg)
    print(f"{len(seg)} segments, total {seg.length_m.sum() / 1000:.1f} km "
          f"(mean {seg.length_m.mean():.0f} m)")

    # 4) nested ROW buffers B_i (flat caps -> neighbouring segments tile cleanly) ------------
    recs = []
    for d in C.BUFFERS_M:
        b = seg.copy()
        b["geometry"] = seg.geometry.buffer(d, cap_style="flat")
        b["buffer_m"] = d
        b["area_m2"] = b.geometry.area
        recs.append(b[["segment_id", "buffer_m", "area_m2", "geometry"]])
    buffers = gpd.GeoDataFrame(pd.concat(recs, ignore_index=True), geometry="geometry", crs=epsg)

    seg.to_file(C.P["segments"], layer="segments", driver="GPKG")
    buffers.to_file(C.P["segments"], layer="row_buffers", driver="GPKG")

    # 5) corridor of interest (limits downloads + tiles to where you actually need them) -------
    corridor = gpd.GeoDataFrame(
        geometry=[union_all(list(seg.geometry.buffer(C.CORRIDOR_HALF_WIDTH_M)))], crs=epsg)
    corridor.to_file(C.P["corridor"], driver="GPKG")
    w, s, e, n = corridor.to_crs(4326).total_bounds
    print(f"Corridor bbox (lon/lat): ({w:.4f}, {s:.4f}, {e:.4f}, {n:.4f})")
    print("Saved:", C.P["segments"], "and", C.P["corridor"])


if __name__ == "__main__":
    main()
