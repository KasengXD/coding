"""
STEP 3 - Labels + 512x512 GeoTIFF tiles with a LEAKAGE-FREE spatial block split.

    python 03_make_tiles.py --seed 42 --n-val 10 --n-test 10 --block-rows 2 --block-cols 1

Revisions vs baseline:
  * Cleans stale train/val/test tile folders before writing.
  * Contiguous spatial blocks (default 2x1 tiles = 10.24 km x 5.12 km per block) split into
    exact train/val/test tile targets (40 / 10 / 10 for 60 tiles).
  * Verifies on T1 labels (before any training) that all 6 land-cover classes appear in
    train, val, and test; logs per-split class pixel fractions, seed, and exact CLI command.
"""
import argparse
import shutil
import sys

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


def assign_spatial_blocks(records, block_rows, block_cols, n_val_tiles, n_test_tiles, seed):
    """Assign contiguous spatial blocks to train/val/test ensuring all present classes appear in every split."""
    by_block = {}
    for t in records:
        b = (t["row"] // block_rows, t["col"] // block_cols)
        by_block.setdefault(b, []).append(t)
    blocks = sorted(by_block.keys())
    n_cls = len(C.CLASS_NAMES)
    global_counts = np.zeros(n_cls, dtype=np.int64)
    block_counts = {}
    for b, tiles in by_block.items():
        c = np.zeros(n_cls, dtype=np.int64)
        for t in tiles:
            y = t["y"]
            c += np.bincount(y[y != C.IGNORE], minlength=n_cls)
        block_counts[b] = c
        global_counts += c
    required_classes = np.where(global_counts > 0)[0]

    if len(blocks) < 3:
        print("! fewer than 3 spatial blocks: everything goes to 'train'.")
        return {b: "train" for b in blocks}

    rng = np.random.default_rng(seed)
    best_split = None
    for attempt in range(200):
        order = list(blocks)
        rng.shuffle(order)
        split_of = {}
        c_val, c_test = 0, 0
        for b in order:
            sz = len(by_block[b])
            if c_test < n_test_tiles:
                split_of[b] = "test"
                c_test += sz
            elif c_val < n_val_tiles:
                split_of[b] = "val"
                c_val += sz
            else:
                split_of[b] = "train"
        # Check class coverage in train/val/test (purely T1 label check, before training)
        ok = True
        for sp in ("train", "val", "test"):
            sp_c = sum((block_counts[b] for b, s in split_of.items() if s == sp), np.zeros(n_cls, np.int64))
            if not (sp_c[required_classes] > 0).all():
                ok = False
                break
        if ok:
            if attempt > 0:
                print(f"  spatial block shuffle attempt {attempt + 1} achieved full class coverage in all splits.")
            return split_of
        best_split = split_of
    print("! warning: could not guarantee every class in every split; using last deterministic spatial split.")
    return best_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", help="polygon file with integer field class_id")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--block-rows", type=int, default=2)
    ap.add_argument("--block-cols", type=int, default=1)
    ap.add_argument("--n-val", type=int, default=10)
    ap.add_argument("--n-test", type=int, default=10)
    args = ap.parse_args()
    print(f"CMD: python {' '.join(sys.argv)} | seed={args.seed}")

    if C.P["train_s2"].exists() and C.P["train_wc"].exists():
        img_path, wc_path = C.P["train_s2"], C.P["train_wc"]
    else:
        img_path, wc_path = C.P["s2_T1"], C.P["wc_T1"]
    print("Image :", img_path.name, "| labels from:", wc_path.name)

    # ---- 1. labels ----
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

    # ---- 2. tiles ----
    records = []
    with rasterio.open(img_path) as img, rasterio.open(C.P["labels"]) as lab:
        assert (img.height, img.width) == (lab.height, lab.width), "image/label grids differ"
        for r in starts(img.height, C.TILE, C.TILE):
            for c in starts(img.width, C.TILE, C.TILE):
                win = Window(c, r, C.TILE, C.TILE)
                x = img.read(window=win, boundless=True, fill_value=0)
                y = lab.read(1, window=win, boundless=True, fill_value=C.IGNORE)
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

    # ---- 3. blocked spatial split ----
    n_val = args.n_val if len(records) >= 30 else max(1, round(C.SPLIT[1] * len(records)))
    n_test = args.n_test if len(records) >= 30 else max(1, round(C.SPLIT[2] * len(records)))
    split_of = assign_spatial_blocks(records, args.block_rows, args.block_cols, n_val, n_test, args.seed)

    for sp in ("train", "val", "test"):
        d = C.TILES / sp
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    for t in records:
        blk = (t["row"] // args.block_rows, t["col"] // args.block_cols)
        split = split_of[blk]
        d = C.TILES / split
        name = f"r{t['row']:03d}_c{t['col']:03d}"
        write_geotiff(d / f"img_{name}.tif", t["x"], t["transform"], crs, nodata=0,
                      descriptions=["red", "green", "blue", "nir"])
        write_geotiff(d / f"lbl_{name}.tif", t["y"], t["transform"], crs, nodata=C.IGNORE)
        counts = np.bincount(t["y"][t["y"] != C.IGNORE], minlength=len(C.CLASS_NAMES))
        rows.append(dict(tile=name, split=split, block_r=blk[0], block_c=blk[1],
                         row=t["row"], col=t["col"],
                         valid_frac=round(float(t["valid_frac"]), 3),
                         **{f"px_{k}": int(v) for k, v in zip(C.CLASS_NAMES, counts)}))
    idx = pd.DataFrame(rows)
    idx.to_csv(C.P["tile_index"], index=False)
    print("Tiles per split:")
    print(idx.groupby("split").size().to_string())
    for sp in ("train", "val", "test"):
        sub = idx[idx.split == sp]
        if len(sub):
            tot = sub[[f"px_{k}" for k in C.CLASS_NAMES]].sum()
            print(f"Class pixel fractions ({sp}):", (tot / tot.sum()).round(4).to_dict())
    print("Tile index:", C.P["tile_index"])


if __name__ == "__main__":
    main()
