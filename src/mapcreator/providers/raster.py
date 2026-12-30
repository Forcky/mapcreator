"""Read big single-band rasters (cloud-optimised GeoTIFFs or local mirrors) one tile at a time.

Statewide rasters are tens of gigabytes. Reading the bounding box of a
winding road would fetch hundreds of tiles it never uses. Instead we fetch
only the tiles a corridor touches, aligned to the file's own tiling, so each
is one range request. Each tile is cached on disk as .npy, so a rebuild reads
nothing over the network.

Callers work in their region's metric CRS. If the raster uses another CRS
(e.g. a global WGS84 product), points and corridors are reprojected here.
Sampling works across tile edges, so the caller never sees the tiling.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlsplit

import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.windows import Window
from shapely.geometry import LineString

from mapcreator.providers import cache
from mapcreator.providers.base import LONLAT_CRS

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
}

log = logging.getLogger(__name__)
T = TypeVar("T")

# How long one request to a web server may take: a read that fails, or isn't done by then, is made again with the next. A
# tile of the 30 m heights is 2 MB, and a busy line has brought them at 20 KB/s; at 60 s and no second try, one slow tile
# failed a whole build (29 Dec 2026).
LIMITS_S = (60.0, 120.0, 240.0)
WAIT_S = 3.0  # before the next try
ASK_AGAIN_S = 600.0  # a site that failed at every try has only one for each read, for this long
_failing: dict[str, float] = {}  # such sites, and since when
CURL = "/vsicurl/"
LOT_POINTS = 2 ** 18  # how many points' values are looked up at once (`in_lots`)


def reading(source: str, do: Callable[[rasterio.DatasetReader], T], env: dict = GDAL_ENV, **how) -> T:
    """`do` of the raster `source`, opened with `how`. From a web server it's tried again where it fails, unless the
    server's answer was that there's no such file, or not for us."""
    if not source.startswith(CURL):
        with rasterio.Env(**env), rasterio.open(source, **how) as ds:
            return do(ds)
    site = urlsplit(source.removeprefix(CURL)).netloc
    limits = LIMITS_S[:1] if time.monotonic() - _failing.get(site, float("-inf")) < ASK_AGAIN_S else LIMITS_S
    for i, limit in enumerate(limits):
        # GDAL remembers a part of a file that it couldn't read, and wouldn't ask for it again: a second try is to read past
        # what it remembers.
        afresh = {"CPL_VSIL_CURL_NON_CACHED": source} if i else {}
        try:
            with rasterio.Env(**env, **afresh, GDAL_HTTP_TIMEOUT=limit), rasterio.open(source, **how) as ds:
                return do(ds)
        except rasterio.errors.RasterioIOError as e:
            if refused(e):
                raise
            if i == len(limits) - 1:
                _failing[site] = time.monotonic()
                raise
            log.warning("%s: a read failed (%s); trying again", site, e.__cause__ or e)
            time.sleep(WAIT_S)
    raise AssertionError("unreachable")


def refused(e: Exception) -> bool:
    """Whether the server, or a proxy before it, answered that it won't give the file, or has none."""
    return re.search(r"(?:code\W*|response )4\d\d\b|does not exist|No such file", str(e)) is not None


class BlockRaster:
    def __init__(self, source: str, cache_dir: Path, *, region_epsg: int | None = None, block: int | None = None,
                 categorical: bool = False, workers: int = 8, cache_name: str = "raster", overview: int = 0):
        """`overview`: read the file's own smaller copy, its cells this many times as wide (a power of two it has), for
        land seen from kilometres off: one tile of it covers what hundreds would."""
        self.source = source
        self.level = {"overview_level": overview.bit_length() - 2} if overview else {}
        self.workers = workers
        self.categorical = categorical
        self.cache = cache_dir / cache_name / hashlib.sha256(
            f"{source}#{overview}".encode() if overview else source.encode()).hexdigest()[:12]
        self.cache.mkdir(parents=True, exist_ok=True)
        header = self._header()
        self.x0, self.y0, self.res_x, self.res_y = header["grid"]  # res_y is negative
        self.width, self.height = header["size"]
        self.nodata = header["nodata"]
        self.block = block or header["block"]
        raster_epsg = header["epsg"]
        self.to_raster = None
        if raster_epsg == 4326:
            # WGS84 rasters (DEM-S, WorldCover) are GDA2020 to within decimetres: take the same datum shift
            # as OSM coordinates (providers.base.LONLAT_CRS), not PROJ's null shift from GDA94.
            raster_epsg = LONLAT_CRS
        if region_epsg and raster_epsg and region_epsg != raster_epsg:
            self.to_raster = Transformer.from_crs(region_epsg, raster_epsg, always_xy=True)
        self.blocks: dict[tuple[int, int], np.ndarray] = {}

    def _header(self) -> dict:
        """The file's grid, size and so on. A remote file's is kept with the tiles read from it: asking for it took a
        second or more of each stage that reads one, and a build that has the tiles needs nothing else from there."""
        path = self.cache / "header.json"
        remote = self.source.startswith("/vsi")
        kept = cache.read_json(path) if remote else None
        if kept is not None:
            return kept

        def of(ds) -> dict:
            t = ds.transform
            if abs(t.b) > 1e-12 or abs(t.d) > 1e-12:
                raise ValueError("rotated raster transforms are not supported")
            return {"grid": [t.c, t.f, t.a, t.e], "size": [ds.width, ds.height], "nodata": ds.nodata,
                    "block": ds.block_shapes[0][0], "epsg": ds.crs.to_epsg() if ds.crs else None}

        header = reading(self.source, of, **self.level)
        if remote:
            cache.write_json(path, header)
        return header

    # -- tiles ---------------------------------------------------------------

    def _read_block(self, key: tuple[int, int]) -> np.ndarray:
        bx, by = key
        path = self.cache / f"{bx}_{by}.npy"
        if path.exists():
            try:
                return np.load(path)
            except (OSError, ValueError, EOFError):
                pass  # cut short by an older writer: read the tile again
        b = self.block
        col0, row0 = bx * b, by * b
        w, h = min(b, self.width - col0), min(b, self.height - row0)
        raw = reading(self.source, lambda ds: ds.read(1, window=Window(col0, row0, w, h)), **self.level)
        dtype = raw.dtype if self.categorical else np.float32
        arr = raw.astype(dtype)
        if not self.categorical:
            if self.nodata is not None:
                arr[raw == self.nodata] = np.nan
            arr[arr < -1000] = np.nan  # float-min sentinels seen in the wild
        full = np.zeros((b, b), dtype=dtype) if self.categorical else np.full((b, b), np.nan, dtype=np.float32)
        full[:h, :w] = arr
        cache.save_npy(path, full)
        return full

    def blocks_for(self, geom) -> list[tuple[int, int]]:
        """Tile keys whose footprint intersects a shapely geometry in the raster's CRS."""
        minx, miny, maxx, maxy = geom.bounds
        size_x, size_y = self.block * self.res_x, self.block * -self.res_y
        bx0, bx1 = int((minx - self.x0) // size_x), int((maxx - self.x0) // size_x)
        by0, by1 = int((self.y0 - maxy) // size_y), int((self.y0 - miny) // size_y)
        last_bx = (self.width - 1) // self.block
        last_by = (self.height - 1) // self.block
        bys, bxs = np.meshgrid(np.arange(max(by0, 0), min(by1, last_by) + 1),
                               np.arange(max(bx0, 0), min(bx1, last_bx) + 1), indexing="ij")
        bxs, bys = bxs.ravel(), bys.ravel()
        if not len(bxs):
            return []
        x, y = self.x0 + bxs * size_x, self.y0 - bys * size_y
        # One vectorised test against the prepared corridor: one call per tile took seconds on a 63 km road.
        shapely.prepare(geom)
        hit = shapely.intersects(geom, shapely.box(x, y - size_y, x + size_x, y))
        return [(int(bx), int(by)) for bx, by in zip(bxs[hit], bys[hit])]

    def _to_raster_geom(self, geom):
        if self.to_raster is None:
            return geom
        return shapely.transform(geom, lambda c: np.column_stack(self.to_raster.transform(c[:, 0], c[:, 1])))

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        """Fetch every tile within `buffer_m` of the polyline (region CRS). Returns tiles held."""
        corridor = self._to_raster_geom(LineString(line_xy).buffer(buffer_m))
        keys = [k for k in self.blocks_for(corridor) if k not in self.blocks]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for key, arr in zip(keys, pool.map(self._read_block, keys)):
                self.blocks[key] = self._held(arr)
        return len(self.blocks)

    def _held(self, arr: np.ndarray):
        """A tile as it's held in memory: anything that gives `arr[rows, cols]`."""
        return arr

    # -- sampling ------------------------------------------------------------

    def _rc(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if self.to_raster is not None:
            x, y = self.to_raster.transform(x, y)
            x, y = np.asarray(x), np.asarray(y)
        return (y - self.y0) / self.res_y - 0.5, (x - self.x0) / self.res_x - 0.5

    def _cells(self, rows: np.ndarray, cols: np.ndarray, fill) -> np.ndarray:
        dtype = np.int32 if self.categorical else np.float64
        out = np.full(rows.shape, fill, dtype=dtype)
        b = self.block
        bx, by = cols // b, rows // b
        keys = (by * 1_000_000 + bx).ravel()
        # Each tile's points at once, in the order given: looked for tile by tile, the preview's million points in 2,400
        # tiles took most of a minute (29 Dec 2026).
        order = np.argsort(keys, kind="stable")
        tiles, first = np.unique(keys[order], return_index=True)
        flat, rows, cols = out.reshape(-1), rows.ravel(), cols.ravel()
        for key, m in zip(tiles.tolist(), np.split(order, first[1:])):
            k = (key % 1_000_000, key // 1_000_000)
            arr = self.blocks.get(k)
            if arr is not None:
                flat[m] = arr[rows[m] - k[1] * b, cols[m] - k[0] * b]
        return out

    def sample(self, x, y) -> np.ndarray:
        """Bilinear values at region-CRS points. NaN outside loaded tiles or the data."""
        return in_lots(self._sample, x, y)

    def _sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        row, col = self._rc(x, y)
        c0, r0 = np.floor(col).astype(np.int64), np.floor(row).astype(np.int64)
        fc, fr = col - c0, row - r0
        z00 = self._cells(r0, c0, np.nan)
        z01 = self._cells(r0, c0 + 1, np.nan)
        z10 = self._cells(r0 + 1, c0, np.nan)
        z11 = self._cells(r0 + 1, c0 + 1, np.nan)
        return (z00 * (1 - fc) + z01 * fc) * (1 - fr) + (z10 * (1 - fc) + z11 * fc) * fr

    def sample_nearest(self, x, y, fill: int = 0) -> np.ndarray:
        """Nearest-cell values (for class maps). `fill` outside loaded tiles."""
        def nearest(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            row, col = self._rc(x, y)
            return self._cells(np.round(row).astype(np.int64), np.round(col).astype(np.int64), fill)

        return in_lots(nearest, x, y)


def in_lots(at: Callable[[np.ndarray, np.ndarray], np.ndarray], x, y) -> np.ndarray:
    """`at(x, y)`, LOT_POINTS at a time: finding the tile of each takes some fifteen arrays as long as the points, which
    was over 2 GB for the ground beside 25 km of New Zealand's roads (30 Dec 2026)."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    if x.size <= LOT_POINTS:
        return at(x, y)
    shape, x, y = x.shape, x.ravel(), y.ravel()
    return np.concatenate([at(x[i:i + LOT_POINTS], y[i:i + LOT_POINTS]) for i in range(0, len(x), LOT_POINTS)]).reshape(shape)
