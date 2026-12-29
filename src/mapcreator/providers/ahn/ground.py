"""The Actueel Hoogtebestand Nederland (AHN), the Netherlands' own heights: laser surveys of the whole country, made into a model
of the ground with cells of 0.5 m, on PDOK, the government's map service (no sign-in).

It's in cloud-optimised GeoTIFFs, one a sheet of the national map: 5 km by 6.25 km in RD New (EPSG:28992), above NAP. PDOK's
list (`INDEX`) says which sheet is where. It's in the public domain (CC0 1.0: the service's own feed, and data.overheid.nl, read
29 Dec 2026).

**`Ground`** lays the sheets on one grid at cells of 1 m, from the files' own smaller copies: the road's profile is smoothed over
more than that, and it's a quarter of the download. It has no data where the survey saw no ground: on water, and under buildings
and bridges.

**`Filled`** is the same at 5 m with those gaps filled in, and stands in for it there: a canal lies between the heights of its
banks. Water wider than REACH_M is Copernicus's, so the sea and the IJsselmeer are flat. (Mapterhorn's tiles have the survey at 5 m
with its gaps filled too, but in December 2026 only for the west of the country.)

PROJ's own shift from RD New to ETRS89 is within a few centimetres at Amersfoort and 0.25 m anywhere.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from scipy.spatial import cKDTree

from mapcreator.config import Settings
from mapcreator.providers import cache, patience
from mapcreator.providers.base import Attribution
from mapcreator.providers.copernicus import glo30
from mapcreator.providers.raster import GDAL_ENV, BlockRaster

log = logging.getLogger(__name__)

FOLDER = "https://service.pdok.nl/rws/actueel-hoogtebestand-nederland/atom/downloads/dtm_05m"
INDEX = f"{FOLDER}/kaartbladindex.json"
EPSG = 28992  # Amersfoort / RD New
SHEET_M = (5000, 6250)
WEST, NORTH = 10_000.0, 618_750.0
COLUMNS, ROWS = 54, 50
FILE_CELL_M, CELL_M, FILLED_CELL_M = 0.5, 1.0, 5.0
REACH_M, NEAREST = 400.0, 12  # how far a gap's own banks are looked for, and how many of the nearest heights fill it
BLOCK = 250  # cells of a block, which divide a sheet either way
LIST_KEPT_S = 30 * 86400  # PDOK's list is asked for again after this
ENV = GDAL_ENV | {"CPL_VSIL_CURL_CACHE_SIZE": str(128 * 2 ** 20)}
SURVEY = Attribution(dataset="Actueel Hoogtebestand Nederland (AHN), DTM 0.5 m", holder="Rijkswaterstaat and Het Waterschapshuis",
                     licence="CC0 1.0", licence_url="https://creativecommons.org/publicdomain/zero/1.0/")


def sheets(cache_dir: Path, user_agent: str = "mapcreator") -> dict[str, str]:
    """The sheets' names by their place on the grid ("column_row" from the north-west), by PDOK's list, kept for LIST_KEPT_S;
    an older list where PDOK can't be asked."""
    path = cache_dir / "ahn" / "sheets.json"
    kept = cache.read_json(path)
    if kept is not None and time.time() - path.stat().st_mtime < LIST_KEPT_S:
        return kept

    def names(r) -> dict[str, str]:
        r.raise_for_status()
        return {_place(f["geometry"]["coordinates"][0]): str(f["properties"]["kaartbladNr"]) for f in r.json()["features"]}

    try:
        got = patience.ask(INDEX, lambda timeout: patience.get(INDEX, params={}, timeout=timeout, headers={"User-Agent": user_agent}),
                           names)
    except Exception as e:  # noqa: BLE001 - the last list is nearly always still right
        if kept is None:
            raise
        log.warning("The AHN's list of sheets unavailable (%s: %s); using the last one", type(e).__name__, e)
        return kept
    cache.write_json(path, got)
    return got


def _place(ring) -> str:
    """A sheet's place on the grid, from its outline."""
    x, y = min(p[0] for p in ring), max(p[1] for p in ring)
    return f"{round((x - WEST) / SHEET_M[0])}_{round((NORTH - y) / SHEET_M[1])}"


class Ground(BlockRaster):
    """The ground as one raster, as one of `NationalElevation`'s fine sources. `at`: the folder of its files; `names`: as `sheets`."""

    name = "ahn_1m"
    attribution = SURVEY
    cell_m = resolution_m = CELL_M

    def __init__(self, cache_dir: Path, region_epsg: int | str, *, at: str = f"/vsicurl/{FOLDER}", names: dict[str, str] | None = None,
                 workers: int = 8, user_agent: str = "mapcreator"):
        self.at, self._names, self._cache_dir, self._user_agent = at, names, Path(cache_dir), user_agent
        super().__init__(f"{at}#{self.cell_m}", cache_dir, region_epsg=region_epsg, block=BLOCK, cache_name="ahn", workers=workers)

    def _header(self) -> dict:
        cell = self.cell_m
        return {"grid": [WEST, NORTH, cell, -cell], "nodata": None, "epsg": EPSG,
                "size": [int(COLUMNS * SHEET_M[0] / cell), int(ROWS * SHEET_M[1] / cell)]}

    def covers(self, west: float, south: float, east: float, north: float) -> bool:
        """Whether to ask: `NationalElevation` then measures how much of the road it has heights for."""
        return west < 7.3 and east > 3.2 and south < 53.7 and north > 50.7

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
        """A block from its sheet's file; no data where there's no such sheet (the sea, and abroad)."""
        if self._names is None:
            self._names = sheets(self._cache_dir, self._user_agent)
        (column, col0), (row, row0) = (divmod(n * BLOCK, int(m / self.cell_m)) for n, m in zip(key, SHEET_M))
        name, k = self._names.get(f"{column}_{row}"), round(self.cell_m / FILE_CELL_M)
        if name is None:
            return np.full((BLOCK, BLOCK), np.nan, dtype=np.float32)
        with rasterio.Env(**ENV), rasterio.open(f"{self.at}/{name}.tif") as ds:
            raw = ds.read(1, window=Window(col0 * k, row0 * k, BLOCK * k, BLOCK * k), out_shape=(BLOCK, BLOCK),
                          resampling=Resampling.average, masked=True)
        out = np.ma.filled(raw.astype(np.float32), np.nan)
        return np.where(np.abs(out) > 1000.0, np.nan, out)  # its "no data" is the largest number there is


def heights(settings: Settings, epsg: int | str) -> list:
    """As `regions.mapped.Country.fine`."""
    return [Ground(settings.cache_dir, epsg, user_agent=settings.user_agent)]


class Filled(Ground):
    """The ground at 5 m with the survey's gaps filled from the nearest heights in it. `sea`: what's further from any."""

    name = "ahn_5m"
    cell_m = resolution_m = FILLED_CELL_M
    meets = True  # `Ground` at the edges of its gaps, so nothing has to be moved to fit (`NationalElevation._step`)

    def __init__(self, cache_dir: Path, region_epsg: int | str, *, sea, **how):
        super().__init__(cache_dir, region_epsg, **how)
        self.sea = sea
        self._found: tuple[cKDTree, np.ndarray] | None = None

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        self._found = None
        self.sea.load_corridor(line_xy, buffer_m)
        return super().load_corridor(line_xy, buffer_m + REACH_M)

    def _heights(self) -> tuple[cKDTree, np.ndarray]:
        """Every height read that has a gap beside it, by its row and column, and those heights."""
        if self._found is None:
            places, values = [np.full((1, 2), 1e9)], [np.zeros(1)]
            for (bx, by), block in self.blocks.items():
                has = np.isfinite(block)
                if has.all() or not has.any():
                    rim = np.zeros_like(has)
                    rim[[0, -1]] = rim[:, [0, -1]] = has.all()  # the gap may be the next block's
                else:
                    inner = has.copy()
                    inner[1:-1, 1:-1] &= has[:-2, 1:-1] & has[2:, 1:-1] & has[1:-1, :-2] & has[1:-1, 2:]
                    inner[[0, -1]] = inner[:, [0, -1]] = False
                    rim = has & ~inner
                r, c = np.nonzero(rim)
                places.append(np.column_stack([r + by * self.block, c + bx * self.block]))
                values.append(block[r, c])
            self._found = cKDTree(np.concatenate(places)), np.concatenate(values)
        return self._found

    def sample(self, x, y) -> np.ndarray:
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = np.asarray(super().sample(x, y), float)
        gap = ~np.isfinite(out)
        if gap.any():
            tree, values = self._heights()
            far, i = tree.query(np.column_stack(self._rc(x[gap], y[gap])), k=min(NEAREST, len(values)),
                                distance_upper_bound=REACH_M / self.cell_m)
            far, i = far.reshape(gap.sum(), -1), i.reshape(gap.sum(), -1)
            weight = np.where(np.isfinite(far), 1.0 / np.maximum(far, 0.5) ** 2, 0.0)
            total = weight.sum(axis=1)
            filled = (weight * np.append(values, 0.0)[i]).sum(axis=1) / np.maximum(total, 1e-12)
            out[gap] = np.where(total > 0, filled, self.sea.sample(x[gap], y[gap]))
        return out


def filled(settings: Settings, epsg: int | str) -> tuple[Filled, Attribution]:
    """As `regions.mapped.Country.coarse`."""
    return Filled(settings.cache_dir, epsg, sea=glo30.Glo30(settings.cache_dir, epsg), user_agent=settings.user_agent), SURVEY
