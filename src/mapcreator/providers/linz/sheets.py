"""Toitū Te Whenua Land Information New Zealand's (LINZ) national height rasters, read as one raster each.

LINZ keeps them on its open data bucket (`nz-elevation`, no sign-in) as cloud-optimised GeoTIFFs, one a sheet of its
Topo50 maps: 24 km by 36 km in NZTM2000 (EPSG:2193), named by row and column (`CB11`). The rows run south from `AS` with
no I and no O, the columns east from 00, both from the corner at ORIGIN; four sheets' own headers from Northland to
Queenstown agree (27 Dec 2026). Each raster's `collection.json` lists the sheets there are, with its licence.

`Mosaic` lays every sheet on one grid, so a road over a sheet's edge reads across it. Its blocks divide a sheet
exactly, which the files' own tiles don't, so a block takes up to four of them: GDAL keeps those it has read
(`CURL_CACHE_BYTES`) for the block beside it.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from mapcreator.providers import cache, patience
from mapcreator.providers.raster import GDAL_ENV, BlockRaster

log = logging.getLogger(__name__)

BUCKET = "https://nz-elevation.s3-ap-southeast-2.amazonaws.com"
EPSG = 2193  # NZGD2000 / New Zealand Transverse Mercator 2000
ORIGIN = (988000.0, 6234000.0)  # the west and north edges of sheet AS00
SHEET_M = (24000.0, 36000.0)
COLUMNS = 47
_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # no I and no O
ROWS = tuple(a + b for a in "ABC" for b in _LETTERS if a + b >= "AS" and a + b <= "CK")
LIST_KEPT_S = 30 * 86400  # the list of sheets is asked for again after this
CURL_CACHE_BYTES = 128 * 2 ** 20
ENV = GDAL_ENV | {"CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tiff", "CPL_VSIL_CURL_CACHE_SIZE": str(CURL_CACHE_BYTES)}


def sheet_name(row: int, column: int) -> str:
    return f"{ROWS[row]}{column:02d}"


def sheets(folder: str, cache_dir: Path, user_agent: str = "mapcreator") -> frozenset[str]:
    """The sheets a raster has, by its own list (`collection.json`), kept for LIST_KEPT_S; an older list where the
    bucket can't be asked."""
    path = cache_dir / "linz" / f"{folder.replace('/', '_')}.json"
    kept = cache.read_json(path)
    if kept is not None and time.time() - path.stat().st_mtime < LIST_KEPT_S:
        return frozenset(kept)
    url = f"{BUCKET}/{folder}/collection.json"

    def names(r) -> list[str]:
        r.raise_for_status()
        return sorted(link["href"].rsplit("/", 1)[-1].removesuffix(".json")
                      for link in r.json()["links"] if link["rel"] == "item")

    try:
        got = patience.ask(url, lambda timeout: patience.get(url, params={}, timeout=timeout,
                                                                headers={"User-Agent": user_agent}),
                           names)
    except Exception as e:  # noqa: BLE001 - the last list is nearly always still right
        if kept is None:
            raise
        log.warning("LINZ's list of sheets unavailable (%s: %s); using the last one", type(e).__name__, e)
        return frozenset(kept)
    cache.write_json(path, got)
    return frozenset(got)


class Mosaic(BlockRaster):
    """One of LINZ's national rasters: `folder` is its place in the bucket and `cell_m` its cells. `coarser`: read every
    block at cells this many times as wide, from the files' own smaller copies, for land seen from kilometres off."""

    def __init__(self, folder: str, cell_m: float, cache_dir: Path, *, block: int, coarser: int = 1, workers: int = 8,
                 source: str = "", user_agent: str = "mapcreator"):
        self.folder, self.file_cell_m, self.coarser = folder, cell_m, coarser
        self.sheet_px = tuple(int(round(m / (cell_m * coarser))) for m in SHEET_M)
        if any(px * cell_m * coarser != m or px % block for px, m in zip(self.sheet_px, SHEET_M)):
            raise ValueError(f"blocks of {block} cells of {cell_m * coarser} m don't divide a sheet")
        self.at = source or f"/vsicurl/{BUCKET}/{folder}"
        self._sheets: frozenset[str] | None = None
        self._cache_dir, self._user_agent = Path(cache_dir), user_agent
        super().__init__(f"{self.at}#{coarser}", cache_dir, region_epsg=EPSG, block=block, workers=workers,
                         cache_name="linz")

    def _header(self) -> dict:
        cell = self.file_cell_m * self.coarser
        return {"grid": [*ORIGIN, cell, -cell], "size": [COLUMNS * self.sheet_px[0], len(ROWS) * self.sheet_px[1]],
                "nodata": -9999.0, "epsg": EPSG}

    def sheets(self) -> frozenset[str]:
        if self._sheets is None:
            local = Path(self.at)
            self._sheets = (frozenset(p.stem for p in local.glob("*.tiff")) if not self.at.startswith("/vsi") else
                            sheets(self.folder, self._cache_dir, self._user_agent))
        return self._sheets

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
        """A block from its sheet's file; no data where there's no such sheet (the sea)."""
        b, k = self.block, self.coarser
        (column, col0), (row, row0) = (divmod(n * b, px) for n, px in zip(key, self.sheet_px))
        name = sheet_name(row, column)
        if name not in self.sheets():
            return np.full((b, b), np.nan, dtype=np.float32)
        with rasterio.Env(**ENV), rasterio.open(f"{self.at}/{name}.tiff") as ds:
            raw = ds.read(1, window=Window(col0 * k, row0 * k, b * k, b * k), out_shape=(b, b),
                          resampling=Resampling.average if k > 1 else Resampling.nearest)
            nodata = ds.nodata
        out = raw.astype(np.float32)
        out[(raw == nodata) | (out < -1000)] = np.nan
        return out
