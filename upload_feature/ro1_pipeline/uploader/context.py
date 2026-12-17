"""uploader/context.py - project geometry needed to validate uploads (segments, corridor, 10 m grid)."""
import math
from dataclasses import dataclass

import geopandas as gpd
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

import config as C


class ProjectNotReady(RuntimeError):
    pass


@dataclass
class Ctx:
    seg: object            # GeoDataFrame of segments (project CRS)
    corridor: object       # shapely geometry (project CRS)
    crs: object            # rasterio CRS
    epsg: int
    grid: dict             # transform, width, height  (10 m, snapped to the corridor bounding box)
    res: float


def load_context():
    if not (C.P["segments"].exists() and C.P["corridor"].exists()):
        raise ProjectNotReady("The pipeline geometry is missing. Run script 01 (01_pipeline_and_row.py) first: uploads are "
                              "checked against your segments and corridor.")
    seg = gpd.read_file(C.P["segments"], layer="segments")
    cor = gpd.read_file(C.P["corridor"]).to_crs(seg.crs)
    geom = cor.geometry.union_all() if hasattr(cor.geometry, "union_all") else cor.geometry.unary_union
    res = float(C.S2_RES_M)
    minx, miny, maxx, maxy = geom.bounds
    left, bottom = math.floor(minx / res) * res, math.floor(miny / res) * res
    right, top = math.ceil(maxx / res) * res, math.ceil(maxy / res) * res
    grid = dict(transform=from_origin(left, top, res, res), width=int((right - left) / res), height=int((top - bottom) / res))
    crs = CRS.from_wkt(seg.crs.to_wkt())
    return Ctx(seg=seg, corridor=geom, crs=crs, epsg=seg.crs.to_epsg(), grid=grid, res=res)
