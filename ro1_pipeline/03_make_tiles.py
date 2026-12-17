"""
STEP 3 - Labels + 512x512 GeoTIFF tiles with a LEAKAGE-FREE spatial split.

    python 03_make_tiles.py
    python 03_make_tiles.py --annotations my_corrections.gpkg   # burn your own polygons into the labels

1. WorldCover codes -> the 6 project classes (config.CLASS_NAMES)  -> work/raster/labels_T1.tif
   (optional) polygons with an integer field `class_id` overwrite the labels inside them.
   This is how you replace weak WorldCover labels by your own manual annotation in QGIS.
2. Cut image + label into non-overlapping TILE x TILE windows. Every tile is a GeoTIFF that keeps
   its CRS + affine transform (report Section 2.2.1).
3. Split by SPATIAL BLOCKS (BLOCK_TILES x BLOCK_TILES tiles) into train / val / test, so neighbouring
   pixels of one scene never end up in different partitions (report Section 3.2, data leakage).

Source rasters: work/raster/train_s2_T1.tif + train_worldcover_T1.tif if they exist (bigger training
area), otherwise the corridor composite s2_T1.tif + worldcover_T1.tif.
"""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window

import config as C
from utils import starts, write_geotiff


def remap_worldcover(wc):
    out = np.full(wc.shape, C.IGNORE, dtype="uint8")
    for code, cls in C.WORLDCOVER_TO_CLASS.items():
        out[wc == code] = cls
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", help="polygon file with integer field class_id")
    args = ap.parse_args()
    rng = np.random.default_rng(C.SEED)

    if C.P["train_s2"].exists() and C.P["train_wc"].exists():
        img_path, wc_path = C.P["train_s2"], C.P["train_wc"]
    else:
        img_path, wc_path = C.P["s2_T1"], C.P["wc_T1"]
    print("Image :", img_path.name, "| labels from:", wc_path.name)

    # ---- 1. labels -------------------------------------------------------------------
    with rasterio.open(wc_path) as src:
        labels = remap_worldcover(src.read(1))
        lbl_transform, lbl_crs = src.transform, src.crs
    if args.annotations:
        ann = gpd.read_file(args.annotations).to_crs(lbl_crs)
        shapes = [(g, int(v)) for g, v in zip(ann.geometry, ann["class_id"])]
        burned = rasterize(shapes, out_shape=labels.shape, transform=lbl_transform,
                           fill=C.IGNORE, dtype="uint8")
        labels = np.where(burned != C.IGNORE, burned, labels).astype("uint8")
        print(f"Burned {len(shapes)} annotation polygons into the labels")
    write_geotiff(C.P["labels"], labels, lbl_transform, lbl_crs, nodata=C.IGNORE)

    # ---- 2. tiles ------------------------------------------------------------------------
    records = []
    with rasterio.open(img_path) as img, rasterio.open(C.P["labels"]) as lab:
        assert (img.height, img.width) == (lab.height, lab.width), "image/label grids differ"
        for r in starts(img.height, C.TILE, C.TILE):
            for c in starts(img.width, C.TILE, C.TILE):
                win = Window(c, r, C.TILE, C.TILE)
                x = img.read(window=win, boundless=True, fill_value=0)            # (4,T,T)
                y = lab.read(1, window=win, boundless=True, fill_value=C.IGNORE)  # (T,T)
                valid = (x[:3] > 0).all(axis=0) & (y != C.IGNORE)
                if valid.mean() < C.MIN_VALID_FRAC:
                    continue
                y = np.where(valid, y, C.IGNORE).astype("uint8")
                records.append(dict(row=r // C.TILE, col=c // C.TILE, win=win, x=x, y=y,
                                    transform=img.window_transform(win), valid_frac=valid.mean()))
        crs = img.crs
    print(f"{len(records)} usable tiles of {C.TILE}x{C.TILE}")
    if not records:
        raise SystemExit("No usable tiles - check that image and labels overlap and contain data.")

    # ---- 3. blocked spatial split --------------------------------------------------------
    blocks = sorted({(t["row"] // C.BLOCK_TILES, t["col"] // C.BLOCK_TILES) for t in records})
    rng.shuffle(blocks)
    n = len(blocks)
    n_val = max(1, round(C.SPLIT[1] * n)) if n >= 3 else 0
    n_test = max(1, round(C.SPLIT[2] * n)) if n >= 3 else 0
    split_of = {}
    for i, b in enumerate(blocks):
        split_of[b] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    if n < 3:
        print("! fewer than 3 spatial blocks: everything goes to 'train'. Use a larger TRAIN_BBOX.")

    rows = []
    for t in records:
        split = split_of[(t["row"] // C.BLOCK_TILES, t["col"] // C.BLOCK_TILES)]
        d = C.TILES / split
        d.mkdir(parents=True, exist_ok=True)
        name = f"r{t['row']:03d}_c{t['col']:03d}"
        write_geotiff(d / f"img_{name}.tif", t["x"], t["transform"], crs, nodata=0,
                      descriptions=["red", "green", "blue", "nir"])
        write_geotiff(d / f"lbl_{name}.tif", t["y"], t["transform"], crs, nodata=C.IGNORE)
        counts = np.bincount(t["y"][t["y"] != C.IGNORE], minlength=len(C.CLASS_NAMES))
        rows.append(dict(tile=name, split=split, row=t["row"], col=t["col"],
                         valid_frac=round(float(t["valid_frac"]), 3),
                         **{f"px_{k}": int(v) for k, v in zip(C.CLASS_NAMES, counts)}))
    idx = pd.DataFrame(rows)
    idx.to_csv(C.P["tile_index"], index=False)
    print(idx.groupby("split").size().to_string())
    print("Class pixel totals (train):")
    tr = idx[idx.split == "train"][[f"px_{k}" for k in C.CLASS_NAMES]].sum()
    print((tr / tr.sum()).round(3).to_string())
    print("Tile index:", C.P["tile_index"])


if __name__ == "__main__":
    main()
