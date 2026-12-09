# Author: Christian Ricardo Conchari Cabrera (a1504)
"""Area-average the global CHIRPS monthly rasters over a country polygon.

CHIRPS v2.0 monthly GeoTIFFs are 0.05° grids of precipitation (mm/month) with
-9999 where there is no estimate. A cell belongs to the polygon when its centre
falls inside it, and is weighted by cos(latitude), proportional to its area.
"""

from __future__ import annotations

import gzip
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as PolygonPath
from PIL import Image

NODATA = -9999.0
MIN_VALID_SHARE = 0.95  # below this the area mean would not represent the country

# GeoTIFF tags
PIXEL_SCALE = 33550
TIEPOINT = 33922


@dataclass(frozen=True)
class Grid:
    values: np.ndarray  # rows from north to south, columns from west to east
    west: float
    north: float
    res: float

    @property
    def lons(self) -> np.ndarray:
        return self.west + (np.arange(self.values.shape[1]) + 0.5) * self.res

    @property
    def lats(self) -> np.ndarray:
        return self.north - (np.arange(self.values.shape[0]) + 0.5) * self.res


def read_tif_gz(path: Path) -> Grid:
    Image.MAX_IMAGE_PIXELS = None  # a global 0.05° grid exceeds Pillow's decompression-bomb limit
    with Image.open(io.BytesIO(gzip.decompress(path.read_bytes()))) as im:
        res = im.tag_v2[PIXEL_SCALE][0]
        _, _, _, west, north, _ = im.tag_v2[TIEPOINT]
        return Grid(np.asarray(im), west, north, round(res, 6))


def _rings(geojson: dict) -> list[np.ndarray]:
    rings = []
    for feature in geojson["features"]:
        geom = feature["geometry"]
        polygons = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        rings += [np.asarray(ring)[:, :2] for polygon in polygons for ring in polygon]
    return rings


def polygon_mask(geojson: dict, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """Boolean (lat, lon) mask of cell centres inside the polygons; holes are excluded (even-odd)."""
    x, y = np.meshgrid(lons, lats)
    points = np.column_stack([x.ravel(), y.ravel()])
    inside = np.zeros(len(points), dtype=bool)
    for ring in _rings(geojson):
        inside ^= PolygonPath(ring).contains_points(points)
    return inside.reshape(x.shape)


def area_mean(values: np.ndarray, mask: np.ndarray, lats: np.ndarray) -> float:
    weights = np.where(mask, np.cos(np.radians(lats))[:, None], 0.0)
    valid = values != NODATA
    share = weights[valid].sum() / weights.sum()
    if share < MIN_VALID_SHARE:
        raise ValueError(f"only {share:.1%} of the area has data")
    return float(np.average(values[valid], weights=weights[valid]))


def monthly_area_means(rasters: dict[pd.Timestamp, Path], boundary: Path) -> pd.DataFrame:
    """One row per month: month, precip_mm averaged over the boundary polygon."""
    geojson = json.loads(boundary.read_text())
    corners = np.concatenate(_rings(geojson))
    (west, south), (east, north) = corners.min(axis=0), corners.max(axis=0)
    window = mask = lats = None
    rows = []
    for month, path in sorted(rasters.items()):
        grid = read_tif_gz(path)
        if window is None:
            cols = np.flatnonzero((grid.lons >= west) & (grid.lons <= east))
            lines = np.flatnonzero((grid.lats >= south) & (grid.lats <= north))
            window = np.ix_(lines, cols)
            lats = grid.lats[lines]
            mask = polygon_mask(geojson, grid.lons[cols], lats)
        rows.append((month, area_mean(grid.values[window], mask, lats)))
    return pd.DataFrame(rows, columns=["month", "precip_mm"])
