"""The Copernicus programme's 30 m heights of the whole world (GLO-30): what stands behind a country's own finer ones.

One cloud-optimised GeoTIFF for each degree square on its public bucket, in WGS84, heights above the EGM2008 geoid. A
square with none is sea. It was measured by radar from space between 2010 and 2015 and shows the tops of woods and houses,
not the ground under them, so a road built on it alone comes out about a metre off, and under tall forest up to 15 m
(165 stretches in six countries against fine heights, 29 Dec 2026). A build uses it for holes in a finer model, for a
road that has nothing finer, and for the land seen from kilometres off.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from shapely.geometry import LineString

from mapcreator.providers.base import LONLAT_CRS, Attribution
from mapcreator.providers.raster import BlockRaster

# The licence (read 29 Dec 2026) lets anyone adapt it and pass it on with this notice, and with the second sentence.
ATTRIBUTION = Attribution(
    dataset="Copernicus DEM GLO-30",
    holder="produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 "
           "provided under COPERNICUS by the European Union and ESA; all rights reserved",
    licence="Copernicus DEM licence",
    licence_url="https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/"
                "collections-description/COP-DEM",
    note="The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for "
         "any use of the Copernicus WorldDEM-30.",
)
URL = "/vsicurl/https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/{name}/{name}.tif"


def square_name(lon: int, lat: int) -> str:
    """The file of the degree square with its south-west corner here."""
    return (f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_"
            f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM")


class Glo30:
    """The squares near a road as one model of heights."""

    name = "copernicus_glo30"
    resolution_m = 30.0
    attribution = ATTRIBUTION

    def __init__(self, cache_dir: Path, region_epsg: int, *, overview: int = 0, url: str = URL):
        self._cache_dir, self._epsg, self._overview, self._url = cache_dir, region_epsg, overview, url
        self._to_lonlat = Transformer.from_crs(region_epsg, LONLAT_CRS, always_xy=True)
        self._squares: dict[tuple[int, int], BlockRaster | None] = {}

    def _square(self, lon: int, lat: int) -> BlockRaster | None:
        if (lon, lat) not in self._squares:
            try:
                found = BlockRaster(self._url.format(name=square_name(lon, lat)), self._cache_dir,
                                    region_epsg=self._epsg, cache_name="glo30", overview=self._overview)
            except rasterio.errors.RasterioIOError as e:
                if "404" not in str(e) and "does not exist" not in str(e) and "No such file" not in str(e):
                    raise
                found = None  # the sea
            self._squares[lon, lat] = found
        return self._squares[lon, lat]

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        x0, y0, x1, y1 = LineString(line_xy).buffer(buffer_m).bounds
        lon, lat = self._to_lonlat.transform([x0, x0, x1, x1], [y0, y1, y0, y1])
        return sum(square.load_corridor(line_xy, buffer_m)
                   for a in range(math.floor(min(lon)), math.floor(max(lon)) + 1)
                   for b in range(math.floor(min(lat)), math.floor(max(lat)) + 1)
                   if (square := self._square(a, b)) is not None)

    def sample(self, x, y) -> np.ndarray:
        """Heights at region-CRS points. Between two squares' outermost cells, half a cell from their edge, the nearer
        cell's; 0 over the sea's squares; NaN off what was loaded."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        out = np.full(x.shape, np.nan)
        for how in ("sample", "sample_nearest"):
            for square in self._squares.values():
                want = ~np.isfinite(out)
                if square is not None and want.any():
                    got = (square.sample(x[want], y[want]) if how == "sample" else
                           square.sample_nearest(x[want], y[want], fill=np.nan))
                    out[want] = got
        want = ~np.isfinite(out)
        if want.any() and None in self._squares.values():
            lon, lat = self._to_lonlat.transform(x[want], y[want])
            sea = [k for k, square in self._squares.items() if square is None]
            on = np.zeros(int(want.sum()), dtype=bool)
            for a, b in sea:
                on |= (np.floor(lon) == a) & (np.floor(lat) == b)
            out[want] = np.where(on, 0.0, np.nan)
        return out
