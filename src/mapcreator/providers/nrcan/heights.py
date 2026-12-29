"""Canada's own heights, Natural Resources Canada's, from its open data bucket (`canelevation-dem`, no sign-in).

- **`Lidar`**, 1 m: every laser survey it holds, joined into one model of the ground and kept as cloud-optimised GeoTIFFs of
  500 km by 500 km (the "HRDEM mosaic"). It has no data where nothing was flown, which is most of the country and little of
  its south. Where a road has gaps in it, the same mosaic at 2 m fills those it can: Charlevoix's river road is a fifth at
  1 m and all there at 2.
- **`Medium`**, 30 m, the whole country (the "MRDEM"): the laser surveys where they are, and Copernicus's GLO-30 elsewhere with
  the height of the woods and houses taken off, by a model. It stands in for GLO-30 behind the first one, and draws the land
  seen from kilometres off. British Columbia's surveys follow the valleys, so a road over a pass may be part one and part
  the other (`Lidar.enough`).

Both are on the Canada Atlas Lambert plan of NAD83(CSRS) (EPSG:3979), above CGVD2013, under the Open Government Licence -
Canada (both datasets' pages on open.canada.ca, read 29 Dec 2026).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from mapcreator.config import Settings
from mapcreator.providers import cache
from mapcreator.providers.base import Attribution
from mapcreator.providers.raster import GDAL_ENV, BlockRaster

BUCKET = "/vsicurl/https://canelevation-dem.s3.ca-central-1.amazonaws.com"
EPSG = 3979
OGL = {"licence": "Open Government Licence - Canada", "licence_url": "https://open.canada.ca/en/open-government-licence-canada"}
HOLDER = "Natural Resources Canada. Contains information licensed under the Open Government Licence - Canada"
SURVEY = Attribution(dataset="High Resolution Digital Elevation Model Mosaic, 1 m and 2 m", holder=HOLDER, **OGL)
MODEL = Attribution(
    dataset="Medium Resolution Digital Elevation Model, 30 m", holder=HOLDER + ". Produced in part using Copernicus "
    "WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European "
    "Union and ESA; all rights reserved", note="The organisations in charge of the Copernicus programme by law or by delegation "
    "do not incur any liability for any use of the Copernicus WorldDEM-30.", **OGL)
SQUARE_M, WEST, NORTH = 500_000, -2_500_000.0, 4_000_000.0  # the mosaic's squares, `column_row`, both from 1 at the south-west
COLUMNS, ROWS = range(1, 12), range(1, 11)
BLOCK = 500  # cells of a block, which divide a square, as the files' own of 512 don't: GDAL keeps what it read for the next one
ENV = GDAL_ENV | {"CPL_VSIL_CURL_CACHE_SIZE": str(128 * 2 ** 20)}


def square_name(east: float, north: float) -> str:
    """The square a place on the plan is in."""
    return f"{int((east - WEST) // SQUARE_M) + 1}_{ROWS[-1] - int((NORTH - north) // SQUARE_M)}"


class Mosaic(BlockRaster):
    """The mosaic as one raster, with cells of `metres`, 1 or 2. `at`: the folder of its files."""

    def __init__(self, cache_dir: Path, region_epsg: int | str, metres: int = 1, *, at: str = "", workers: int = 8):
        self.at = at = at or f"{BUCKET}/hrdem-mosaic-{metres}m"
        self.metres, self.resolution_m = metres, float(metres)
        self._none: set[str] = set()  # squares there are no files of
        super().__init__(at, cache_dir, region_epsg=region_epsg, block=BLOCK, cache_name="nrcan", workers=workers)

    def _header(self) -> dict:
        cell = float(self.metres)
        return {"grid": [WEST, NORTH, cell, -cell], "nodata": -32767.0, "epsg": EPSG,
                "size": [len(COLUMNS) * SQUARE_M // self.metres, len(ROWS) * SQUARE_M // self.metres]}

    def _read_block(self, key: tuple[int, int]) -> np.ndarray:
        path = self.cache / f"{key[0]}_{key[1]}.npy"
        if path.exists():
            try:
                return np.load(path)
            except (OSError, ValueError, EOFError):
                pass  # cut short: read the block again
        out = self._fetch(key)
        cache.save_npy(path, out)
        return out

    def _fetch(self, key: tuple[int, int]) -> np.ndarray:
        (column, col0), (row, row0) = (divmod(n * BLOCK, SQUARE_M // self.metres) for n in key)
        name = f"{column + 1}_{ROWS[-1] - row}"
        nothing = np.full((BLOCK, BLOCK), np.nan, dtype=np.float32)
        if name in self._none:
            return nothing
        try:
            with rasterio.Env(**ENV), rasterio.open(f"{self.at}/{name}-mosaic-{self.metres}m-dtm.tif") as ds:
                raw = ds.read(1, window=Window(col0, row0, BLOCK, BLOCK))
        except rasterio.errors.RasterioIOError as e:
            if not any(said in str(e) for said in ("404", "does not exist", "No such file")):
                raise
            self._none.add(name)
            return nothing
        return np.where(raw < -1000, np.nan, raw).astype(np.float32)


class Lidar:
    """The laser surveys, as one of `NationalElevation`'s fine sources: the 1 m mosaic, with the 2 m one in its gaps on a road
    that has any."""

    name = "nrcan_1m"
    attribution = SURVEY
    resolution_m = 1.0
    enough = 0.1  # of the road: the rest of it is `Medium`'s

    def __init__(self, cache_dir: Path, region_epsg: int | str, *, at: tuple[str, str] = ("", "")):
        self.one, self.two = (Mosaic(cache_dir, region_epsg, metres, at=folder) for metres, folder in zip((1, 2), at))
        self.gaps = False

    def covers(self, west: float, south: float, east: float, north: float) -> bool:
        """Whether to ask: `NationalElevation` then measures how much of the road it has heights for."""
        return north > 41.0

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        line = np.asarray(line_xy, float)
        blocks = self.one.load_corridor(line, buffer_m)
        self.gaps = bool(np.isfinite(self.one.sample(line[:, 0], line[:, 1])).mean() < 0.98)
        return blocks + (self.two.load_corridor(line, buffer_m) if self.gaps else 0)

    def sample(self, x, y) -> np.ndarray:
        out = np.asarray(self.one.sample(x, y), float)
        hole = ~np.isfinite(out)
        if self.gaps and hole.any():
            out[hole] = self.two.sample(np.asarray(x, float)[hole], np.asarray(y, float)[hole])
        return out


class Medium(BlockRaster):
    name = "nrcan_30m"
    attribution = MODEL
    resolution_m = 30.0

    def __init__(self, cache_dir: Path, region_epsg: int | str, *, overview: int = 0,
                 source: str = f"{BUCKET}/mrdem-30/mrdem-30-dtm.tif"):
        super().__init__(source, cache_dir, region_epsg=region_epsg, cache_name="nrcan", overview=overview)


def heights(settings: Settings, epsg: int | str) -> list:
    """As `regions.mapped.Country.fine`."""
    return [Lidar(settings.cache_dir, epsg)]


def coarse(settings: Settings, epsg: int | str) -> tuple[Medium, Attribution]:
    """As `regions.mapped.Country.coarse`."""
    return Medium(settings.cache_dir, epsg), MODEL


def far(settings: Settings, epsg: int | str, overview: int) -> tuple[Medium, Attribution]:
    """As `regions.Region.far_heights`: the land seen from kilometres off."""
    return Medium(settings.cache_dir, epsg, overview=overview), MODEL
