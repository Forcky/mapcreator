"""Meta and WRI's High Resolution Canopy Height Maps (2024), CC BY 4.0: where the canopy is, worldwide.

Canopy heights estimated by machine learning from Maxar satellite imagery: about 1 m pixels in Web Mercator
(EPSG:3857), uint8 whole metres, one GeoTIFF per zoom-9 quadkey on public cloud storage
(https://registry.opendata.aws/dataforgood-fb-forests). The files are deflated in one-row strips 65,536 px
wide, not in tiles, so a pixel costs its whole row: a 50 km road down a tile is over 600 MB. A corridor is read a
few rows at a time over several connections, and only the answer this module gives is cached.

Checked against theLIST's 2 m LiDAR canopy model on two Tasmanian roads (mapcreator#8): it matches only
12-13% of real crowns, reads about 0.6 of their height and much less in tall forest, so it never places or
sizes a tree. But where it sees canopy there usually is canopy. Requiring it as well as ESA WorldCover's tree
class brought the forest's extent from about 55% too much to within about 20% of the LiDAR's, and raised the
share of 10 m cells classed right from 0.74-0.77 to 0.81. That mask is its only use.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import Affine
from rasterio.windows import Window
from scipy.ndimage import maximum_filter
from shapely.geometry import LineString, box

from mapcreator.providers import cache as cache_io
from mapcreator.providers.base import Attribution

ATTRIBUTION = Attribution(
    dataset="High Resolution Canopy Height Maps (canopy extent only)",
    holder="Meta and World Resources Institute (WRI) 2024; source imagery © 2016 Maxar",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)
URL = "/vsicurl/https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/{quadkey}.tif"
ZOOM = 9
CANOPY_M = 2.0  # a pixel above this is canopy...
REACH_M = 5.0  # ...and counts for every point within this distance (a 10 m square), as checked in #8
CHUNK = 1024  # pixels; cached in chunks this size
READ_ROWS = 128  # read at a time, over the columns wanted: 8 MB at most
# Connections to the file at once. One brought 2 MB/s over the Pacific, and a long road took nine minutes (Dec 2026).
READERS = 8
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_CACHEMAX": 16 * 1024 * 1024,  # bytes; each strip is read once
}


def tile_xy(lon: float, lat: float, zoom: int = ZOOM) -> tuple[int, int]:
    """Web Mercator tile column and row (the slippy-map scheme)."""
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


def quadkey(x: int, y: int, zoom: int = ZOOM) -> str:
    digits = []
    for i in range(zoom, 0, -1):
        mask = 1 << (i - 1)
        digits.append(str((1 if x & mask else 0) + (2 if y & mask else 0)))
    return "".join(digits)


def _missing(e: Exception) -> bool:
    """The dataset has no file for this quadkey (open sea, no imagery), as opposed to a failed read. A 404 counts only as
    the server's answer: the message can hold the file's path and byte counts too."""
    text = str(e)
    return re.search(r"code\W*404\b", text) is not None or "No such file" in text or "does not exist" in text


class MetaCanopy:
    def __init__(self, cache_dir: Path, region_epsg: int, *, url_template: str = URL):
        self.cache_dir = Path(cache_dir) / "meta_canopy"
        self.url_template = url_template
        self.to_merc = Transformer.from_crs(region_epsg, 3857, always_xy=True)
        self.to_lonlat = Transformer.from_crs(region_epsg, 4326, always_xy=True)
        self.missing: set[str] = set()
        self.tiles: dict[str, tuple] = {}  # quadkey -> (transform, width, height)
        self.chunks: dict[tuple[str, int, int], np.ndarray] = {}  # (quadkey, cx, cy) -> bool "canopy near"

    def _quadkeys(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        n = 2 ** ZOOM  # `tile_xy` for many points
        x = (np.atleast_1d(lon) + 180.0) / 360.0 * n
        y = (1.0 - np.arcsinh(np.tan(np.radians(np.atleast_1d(lat)))) / np.pi) / 2.0 * n
        tiles = np.clip(np.column_stack([x, y]).astype(np.int64), 0, n - 1)
        key, which = np.unique(tiles[:, 0] * n + tiles[:, 1], return_inverse=True)
        return np.array([quadkey(int(k) // n, int(k) % n) for k in key], dtype=f"<U{ZOOM}")[which]

    def load_corridor(self, line_xy: np.ndarray, buffer_m: float) -> None:
        """Read (or take from the cache) every chunk the corridor touches. Raises if a file can't be read for any
        reason except not existing."""
        poly = LineString(line_xy).buffer(buffer_m + REACH_M)
        minx, miny, maxx, maxy = poly.bounds
        lons, lats = self.to_lonlat.transform([minx, maxx, minx, maxx], [miny, miny, maxy, maxy])
        x0, y1 = tile_xy(min(lons), min(lats))  # south-west corner: the highest tile row
        x1, y0 = tile_xy(max(lons), max(lats))
        merc = shapely.transform(poly, lambda c: np.column_stack(self.to_merc.transform(c[:, 0], c[:, 1])))
        shapely.prepare(merc)
        for tx in range(x0, x1 + 1):
            for ty in range(y0, y1 + 1):
                self._load_tile(quadkey(tx, ty), merc, (min(lats) + max(lats)) / 2)

    def _load_tile(self, qk: str, merc, mid_lat: float) -> None:
        if qk in self.missing:
            return
        cache = self.cache_dir / qk
        if (cache / "missing").exists():
            self.missing.add(qk)
            return
        meta = cache / "tile.json"
        if meta.exists():
            info = json.loads(meta.read_text(encoding="utf-8"))
            self.tiles[qk] = (Affine(*info["transform"]), info["width"], info["height"])
            if self._from_cache(qk, self._wanted(qk, merc), cache):
                return  # a rebuild: nothing read over the network
        try:
            with rasterio.Env(**GDAL_ENV), rasterio.open(self.url_template.format(quadkey=qk)) as ds:
                self.tiles[qk] = (ds.transform, ds.width, ds.height)
                cache.mkdir(parents=True, exist_ok=True)
                meta.write_text(json.dumps({"transform": list(ds.transform)[:6], "width": ds.width,
                                            "height": ds.height}), encoding="utf-8")
                reach_px = max(1, math.ceil(REACH_M / (abs(ds.transform.a) * math.cos(math.radians(mid_lat)))))
            self._read(qk, self._wanted(qk, merc), reach_px, cache)
        except rasterio.errors.RasterioIOError as e:
            if not _missing(e):
                raise
            self.missing.add(qk)
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "missing").touch()

    def _window(self, qk: str, cx: int, cy: int) -> Window:
        _, w, h = self.tiles[qk]
        return Window(cx * CHUNK, cy * CHUNK, min(CHUNK, w - cx * CHUNK), min(CHUNK, h - cy * CHUNK))

    def _wanted(self, qk: str, merc) -> list[tuple[int, int]]:
        t, w, h = self.tiles[qk]
        out = []
        for cy in range(math.ceil(h / CHUNK)):
            for cx in range(math.ceil(w / CHUNK)):
                if merc.intersects(box(*rasterio.windows.bounds(self._window(qk, cx, cy), t))):
                    out.append((cx, cy))
        return out

    def _from_cache(self, qk: str, wanted: list[tuple[int, int]], cache: Path) -> bool:
        """Take the chunks the cache holds; whether they're all held now."""
        for cx, cy in wanted:
            if (qk, cx, cy) in self.chunks:
                continue
            win = self._window(qk, cx, cy)
            try:
                packed = np.load(cache / f"{cx}_{cy}.npy")
                self.chunks[(qk, cx, cy)] = np.unpackbits(packed, count=win.height * win.width).reshape(
                    win.height, win.width).astype(bool)
            except (OSError, ValueError, EOFError):
                pass  # not there, or cut short by an older writer: read it again
        return all((qk, cx, cy) in self.chunks for cx, cy in wanted)

    def _read(self, qk: str, wanted: list[tuple[int, int]], reach_px: int, cache: Path) -> None:
        """Read the chunks not held yet, each a "canopy near" mask, and cache them."""
        rows: dict[int, list[int]] = {}
        for cx, cy in wanted:
            if (qk, cx, cy) not in self.chunks:
                rows.setdefault(cy, []).append(cx)
        _, width, height = self.tiles[qk]
        bands = []  # (cy, first row, end row, first column, end column): a chunk's rows, over the columns wanted there
        for cy, cxs in rows.items():
            # Each chunk with a border, so canopy just over its edge still counts.
            r0, r1 = max(cy * CHUNK - reach_px, 0), min((cy + 1) * CHUNK + reach_px, height)
            c0, c1 = max(min(cxs) * CHUNK - reach_px, 0), min((max(cxs) + 1) * CHUNK + reach_px, width)
            bands += [(cy, r, min(r + READ_ROWS, r1), c0, c1) for r in range(r0, r1, READ_ROWS)]

        def read(band) -> np.ndarray:
            _, r0, r1, c0, c1 = band
            with rasterio.Env(**GDAL_ENV), rasterio.open(self.url_template.format(quadkey=qk)) as ds:
                return ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)) > CANOPY_M

        with ThreadPoolExecutor(READERS) as pool:
            got = zip(bands, pool.map(read, bands))
            for cy, those in itertools.groupby(got, key=lambda pair: pair[0][0]):
                those = list(those)
                (_, r0, _, c0, _), _ = those[0]
                canopy = np.concatenate([part for _, part in those])
                for cx in rows[cy]:
                    win = self._window(qk, cx, cy)
                    # Nothing past the file's edge is canopy.
                    raw = np.zeros((win.height + 2 * reach_px, win.width + 2 * reach_px), bool)
                    top, left = win.row_off - reach_px, win.col_off - reach_px  # of the chunk with its border
                    y0, x0 = max(top, 0), max(left, 0)
                    part = canopy[y0 - r0:top + raw.shape[0] - r0, x0 - c0:left + raw.shape[1] - c0]
                    raw[y0 - top:y0 - top + part.shape[0], x0 - left:x0 - left + part.shape[1]] = part
                    near = maximum_filter(raw, size=2 * reach_px + 1)[reach_px:-reach_px, reach_px:-reach_px]
                    cache_io.save_npy(cache / f"{cx}_{cy}.npy", np.packbits(near))
                    self.chunks[(qk, cx, cy)] = near

    def canopy_near(self, x, y) -> np.ndarray:
        """True where Meta sees canopy above CANOPY_M within REACH_M of the point. Where it has no data (no file
        for the quadkey, or a chunk the corridor didn't load), True: the caller's own answer stands there."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = np.ones(x.shape, bool)
        if not len(x):
            return out
        lon, lat = self.to_lonlat.transform(x, y)
        mx, my = self.to_merc.transform(x, y)
        mx, my = np.asarray(mx), np.asarray(my)
        qks = self._quadkeys(lon, lat)
        for qk in np.unique(qks):
            if qk not in self.tiles:
                continue
            t, w, h = self.tiles[qk]
            m = np.nonzero(qks == qk)[0]
            col = np.floor((mx[m] - t.c) / t.a).astype(np.int64)
            row = np.floor((my[m] - t.f) / t.e).astype(np.int64)
            inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
            m, row, col = m[inside], row[inside], col[inside]
            keys = (row // CHUNK) * 1_000_000 + col // CHUNK
            for key in np.unique(keys):
                chunk = self.chunks.get((qk, int(key % 1_000_000), int(key // 1_000_000)))
                if chunk is None:
                    continue
                k = keys == key
                out[m[k]] = chunk[row[k] % CHUNK, col[k] % CHUNK]
        return out
