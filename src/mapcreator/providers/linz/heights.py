"""New Zealand's heights: LINZ's national 1 m LiDAR model, and its 8 m one from contours where no survey flew.

The 1 m model joins every survey LINZ holds (2008 to 2026, about nine tenths of the mainland) and is what a road is
built on. The 8 m one covers the country whole. LINZ calls it "suitable for cartographic visualisation purposes only",
so it only fills holes, and draws the land seen from kilometres off (`far`), at cells several times as wide.

Both are above NZVD2016, and both CC BY 4.0 by the `license` of their own `collection.json` (read 27 Dec 2026), credited
as LINZ asks: linz.govt.nz, "Attributing LINZ data".
"""

from __future__ import annotations

from pathlib import Path

from pyproj import Transformer

from mapcreator.providers.base import LONLAT_CRS, Attribution
from mapcreator.providers.linz.sheets import COLUMNS, EPSG, ORIGIN, ROWS, SHEET_M, Mosaic, sheet_name

LICENCE = {"licence": "CC BY 4.0", "licence_url": "https://creativecommons.org/licenses/by/4.0/"}
ATTRIBUTION = Attribution(dataset="New Zealand LiDAR 1m DEM", holder="Sourced from LINZ (Toitū Te Whenua Land "
                          "Information New Zealand)", **LICENCE)
CONTOURS = Attribution(dataset="New Zealand Contour-Interpolated 8m DEM", holder="Geographx, sourced from LINZ (Toitū "
                       "Te Whenua Land Information New Zealand)", **LICENCE)
DEM_1M = "new-zealand/new-zealand/dem_1m/2193"
DEM_8M = "new-zealand/new-zealand-contour/dem_8m/2193"
FAR_CELLS = {1: (4, 375), 8: (20, 75)}  # `far`: how many 8 m cells to one, and a block's cells


class Lidar1m(Mosaic):
    """The 1 m model, as one of `NationalElevation`'s fine sources."""

    name = "linz_1m"
    attribution = ATTRIBUTION
    resolution_m = 1.0

    def __init__(self, cache_dir: Path, **kw):
        super().__init__(DEM_1M, 1.0, cache_dir, block=500, **kw)

    def covers(self, west: float, south: float, east: float, north: float) -> bool:
        """Whether LINZ has any sheet under a box (degrees): `NationalElevation` then measures how much of the road it
        holds heights for."""
        x, y = Transformer.from_crs(LONLAT_CRS, EPSG, always_xy=True).transform([west, east, west, east],
                                                                                [south, south, north, north])
        columns = range(int((min(x) - ORIGIN[0]) // SHEET_M[0]), int((max(x) - ORIGIN[0]) // SHEET_M[0]) + 1)
        rows = range(int((ORIGIN[1] - max(y)) // SHEET_M[1]), int((ORIGIN[1] - min(y)) // SHEET_M[1]) + 1)
        return any(sheet_name(r, c) in self.sheets() for r in rows for c in columns
                   if 0 <= r < len(ROWS) and 0 <= c < COLUMNS)


class Contours8m(Mosaic):
    resolution_m = 8.0
    attribution = CONTOURS

    def __init__(self, cache_dir: Path, *, coarser: int = 1, block: int = 500, **kw):
        super().__init__(DEM_8M, 8.0, cache_dir, block=block, coarser=coarser, **kw)
        self.resolution_m = 8.0 * coarser


def far(cache_dir: Path, overview: int = 0, **kw) -> Contours8m:
    """The heights of far land, at 32 m, or at 160 m for `overview` 8, which is the skyline's (`far_ground`)."""
    coarser, block = FAR_CELLS[overview or 1]
    return Contours8m(cache_dir, coarser=coarser, block=block, **kw)
