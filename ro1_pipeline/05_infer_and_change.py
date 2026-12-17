"""
STEP 5 - Swin inference on the corridor (T1 and T2), change detection, raster -> vector polygons.

    python 05_infer_and_change.py

For each composite (T1 baseline, T2 recent):
    * slide a 512x512 window (128 px overlap, Hann-weighted blending) over the corridor only
    * save the land-cover class map as a GeoTIFF -> CRS + affine transform are inherited, which
      IS the georeferencing step (pixel (x,y) -> map (X,Y), report Section 2.3.1)
Then compare T1 vs T2:
    clearing    : natural vegetation (tree / shrub-grass) -> bare_cleared
    built_new   : anything except built_up / water      -> built_up
    vegloss     : natural vegetation                    -> bare_cleared OR built_up
    encroachment_swin = clearing OR built_new            (Swin only)
    ndvi_loss   : independent, model-free check: NDVI(T1) > NDVI_MIN_T1 and NDVI drop > NDVI_DROP
    ndvi_only   : ndvi_loss pixels that the Swin layers missed
    encroachment= encroachment_swin OR ndvi_loss  (when config.NDVI_MERGE_INTO_ENCROACHMENT)  <- L_encroachment
                  in  E_i = B_i ∩ L_encroachment .  An agreement report is saved to change_agreement.json.
Small blobs (< MIN_MAPPING_UNIT_PX pixels) are removed, remaining blobs are polygonised.

Outputs: work/predictions/*.tif and work/predictions/change_polygons.gpkg (layer "change")
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import torch
from rasterio.features import rasterize, shapes
from rasterio.windows import Window
from scipy import ndimage
from shapely.geometry import shape

import config as C
from utils import pixel_to_geo, starts, to_network_input, write_geotiff

N = len(C.CLASS_NAMES)
WATER = C.CLASS_NAMES.index("water")


@torch.no_grad()
def predict_composite(model, device, path, corridor):
    T, S = C.TILE, C.INFER_STRIDE
    with rasterio.open(path) as src:
        H, W, transform, crs = src.height, src.width, src.transform, src.crs
        corr = rasterize([(g, 1) for g in corridor.to_crs(crs).geometry], out_shape=(H, W),
                         transform=transform, fill=0, dtype="uint8").astype(bool)
        valid_img = (src.read([1, 2, 3]) > 0).all(axis=0)
        acc = np.zeros((N, H, W), np.float32)
        wsum = np.zeros((H, W), np.float32)
        w1 = np.hanning(T + 2)[1:-1]
        wt = (np.outer(w1, w1) + 1e-3).astype("float32")
        n_win = 0
        for r in starts(H, T, S):
            for c in starts(W, T, S):
                r1, c1 = min(r + T, H), min(c + T, W)
                if not corr[r:r1, c:c1].any() or valid_img[r:r1, c:c1].mean() < 0.05:
                    continue
                x = src.read([1, 2, 3], window=Window(c, r, T, T), boundless=True,
                             fill_value=0).astype("float32") / 10000.0
                xin = torch.from_numpy(to_network_input(x))[None].to(device)
                prob = torch.softmax(model(pixel_values=xin).logits, 1)[0].cpu().numpy()
                h, w = r1 - r, c1 - c
                acc[:, r:r1, c:c1] += prob[:, :h, :w] * wt[:h, :w]
                wsum[r:r1, c:c1] += wt[:h, :w]
                n_win += 1
    print(f"  {path.name}: {n_win} windows")
    prob = acc / np.maximum(wsum, 1e-6)
    cls = prob.argmax(0).astype("uint8")
    conf = np.rint(prob.max(0) * 100).astype("uint8")
    ok = (wsum > 0) & valid_img
    cls[~ok] = C.IGNORE
    conf[~ok] = 0
    return cls, conf, corr, transform, crs


def remove_small(mask, min_px):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def polygonise(mask, transform, crs, change_type):
    geoms = [shape(g) for g, v in shapes(mask.astype("uint8"), mask=mask, transform=transform) if v == 1]
    gdf = gpd.GeoDataFrame({"change_type": [change_type] * len(geoms)}, geometry=geoms, crs=crs)
    gdf["area_m2"] = gdf.geometry.area
    return gdf


def main():
    from transformers import UperNetForSemanticSegmentation
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UperNetForSemanticSegmentation.from_pretrained(C.P["best_model"]).to(device).eval()
    corridor = gpd.read_file(C.P["corridor"])

    print("Predicting land cover ...")
    c1, _, corr, transform, crs = predict_composite(model, device, C.P["s2_T1"], corridor)
    c2, conf2, _, _, _ = predict_composite(model, device, C.P["s2_T2"], corridor)
    write_geotiff(C.P["class_T1"], c1, transform, crs, nodata=C.IGNORE)
    write_geotiff(C.P["class_T2"], c2, transform, crs, nodata=C.IGNORE)
    write_geotiff(C.P["conf_T2"], conf2, transform, crs, nodata=0)

    # ---- georeferencing sanity check (report equation, Section 2.3.1) -----------------------
    X, Y = pixel_to_geo(transform, 100, 200)
    X2, Y2 = transform * (100, 200)
    assert abs(X - X2) < 1e-6 and abs(Y - Y2) < 1e-6
    print(f"  georeference check OK: pixel (100,200) -> ({X:.1f}, {Y:.1f}) in {crs}")

    # ---- change layers ---------------------------------------------------------------------------
    valid = (c1 != C.IGNORE) & (c2 != C.IGNORE) & corr
    veg1 = np.isin(c1, C.VEG)
    clearing = valid & veg1 & (c2 == C.CLEARED)
    built_new = valid & ~np.isin(c1, (C.BUILT, WATER)) & (c2 == C.BUILT)
    vegloss = valid & veg1 & np.isin(c2, (C.BUILT, C.CLEARED))
    swin_enc = clearing | built_new
    layers = {"clearing": clearing, "built_new": built_new, "vegloss": vegloss,
              "encroachment_swin": swin_enc}
    # coverage layer for script 06: pixels observed at BOTH dates (255 = unobserved / cloud / no data)
    write_geotiff(C.P["valid_both"], ((c1 != C.IGNORE) & (c2 != C.IGNORE)).astype("uint8"), transform, crs)

    # ---- NDVI-based, model-free vegetation-loss indicator -----------------------------------------
    with rasterio.open(C.P["s2_T1"]) as a, rasterio.open(C.P["s2_T2"]) as b:
        r1, n1 = a.read(1).astype("float32"), a.read(4).astype("float32")
        r2, n2 = b.read(1).astype("float32"), b.read(4).astype("float32")
    ok = (r1 > 0) & (r2 > 0)
    ndvi1 = np.where(ok, (n1 - r1) / np.maximum(n1 + r1, 1), np.nan)
    ndvi2 = np.where(ok, (n2 - r2) / np.maximum(n2 + r2, 1), np.nan)
    dndvi = ndvi2 - ndvi1
    ndvi_loss = ok & corr & (ndvi1 > C.NDVI_MIN_T1) & (dndvi < C.NDVI_DROP)
    layers["ndvi_loss"] = ndvi_loss
    layers["ndvi_only"] = ndvi_loss & ~swin_enc          # disturbance the Swin change layers did NOT flag
    # final encroachment layer L_enc: Swin change, backed up by the model-free NDVI test
    layers["encroachment"] = (swin_enc | ndvi_loss) if C.NDVI_MERGE_INTO_ENCROACHMENT else swin_enc
    write_geotiff(C.PRED / "ndvi_T2.tif", ndvi2.astype("float32"), transform, crs, nodata=np.nan)
    write_geotiff(C.PRED / "dndvi.tif", dndvi.astype("float32"), transform, crs, nodata=np.nan)

    # ---- clean + polygonise -----------------------------------------------------------------------
    polys, clean = [], {}
    for name, m in layers.items():
        m = remove_small(m, C.MIN_MAPPING_UNIT_PX)
        clean[name] = m
        write_geotiff(C.PRED / f"change_{name}.tif", m.astype("uint8"), transform, crs, nodata=255)
        g = polygonise(m, transform, crs, name)
        print(f"  {name:13s}: {int(m.sum()):7d} px  ->  {len(g):5d} polygons, {g.area_m2.sum() / 1e4:9.2f} ha")
        polys.append(g)
    # agreement between the two independent detectors (report this in the thesis)
    sw, nd = clean["encroachment_swin"], clean["ndvi_loss"]
    both, sw_only, nd_only = int((sw & nd).sum()), int((sw & ~nd).sum()), int((nd & ~sw).sum())
    agree = {"merge_ndvi_into_encroachment": bool(C.NDVI_MERGE_INTO_ENCROACHMENT), "px_both": both,
             "px_swin_only": sw_only, "px_ndvi_only": nd_only,
             "jaccard": round(both / max(both + sw_only + nd_only, 1), 4)}
    C.P["change_agreement"].write_text(__import__("json").dumps(agree, indent=2))
    print(f"  Swin vs NDVI agreement: both={both} px, Swin-only={sw_only}, NDVI-only={nd_only} "
          f"(Jaccard {agree['jaccard']}); NDVI merged into encroachment: {C.NDVI_MERGE_INTO_ENCROACHMENT}")
    allp = gpd.GeoDataFrame(pd.concat(polys, ignore_index=True), geometry="geometry", crs=crs)
    allp.to_file(C.P["change_polys"], layer="change", driver="GPKG")
    print("Saved", C.P["change_polys"])


if __name__ == "__main__":
    main()
