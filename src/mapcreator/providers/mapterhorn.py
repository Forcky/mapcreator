"""Heights of about 35 countries' own laser surveys, from one set of map tiles: Mapterhorn (mapterhorn.com).

Mapterhorn joins the open height models of national mapping agencies into tiles of the web's usual square map, 512 by 512
heights each, and gives them away as PMTiles files read a tile at a time (`providers.pmtiles`): one file for each square
of zoom 6, holding zoom 13 and finer. A height is a whole number of 1/256 m, and coarser zooms keep fewer of its bits:
0.03 m at zoom 16. So one reader, and one web site, does for every country (`regions.britain` was the first), and a
country gives:

- `zoom`: the finest it has everywhere. A 1 m survey is at 16 north of about 50 degrees, its cells 0.7 m there.
- `credit`: its agency's own licence and words. Mapterhorn asks for no licence of its own.
- `place`, where the tiles don't have the ground at its true place: British data was put there with a shift up to 5 m
  out (`providers.britain.grid`).
- `cover`, where the survey doesn't hold the whole country. A tile with a gap in it is filled in from Copernicus's 30 m
  model with nothing to say so; outside `cover` a height is no data here, and `NationalElevation` does what it does with
  any hole.
"""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from pyproj import Transformer

from mapcreator.providers import cache
from mapcreator.providers.base import Attribution
from mapcreator.providers.pmtiles import NotThere, PmTiles
from mapcreator.providers.raster import BlockRaster

BASE = "https://download.mapterhorn.com"
SPLIT = 6  # one file for each tile of this zoom
FINEST = 13  # the coarsest zoom in those files
SIDE = 512
HALF = math.pi * 6378137.0  # the square's half side, in EPSG:3857's metres
# The tiles read are kept, 1 MB each and about 90 for a road of 12 km, so building one again needs no download. At most this
# much, and never the disk's last LEAVE_FREE: the oldest go first, and are read again if a road needs them.
MOST_KEPT, LEAVE_FREE = 3 * 2 ** 30, 3 * 2 ** 30
PARTS_M = 1000.0  # the land beside a road that has the survey's heights
Cover = Callable[[np.ndarray, np.ndarray], np.ndarray]
TILES = Attribution(dataset="Mapterhorn terrain tiles, which hold the national surveys", holder="Mapterhorn",
                    licence="as the surveys in them", licence_url="https://mapterhorn.com/attribution")


class Mapterhorn(BlockRaster):
    """One country's survey, as one of `NationalElevation`'s fine sources. `parts`: where each owner's part of it lies, in
    longitude and latitude, where it has several: those within PARTS_M of the road are credited, and `credit` if none is."""

    def __init__(self, cache_dir: Path, region_epsg: int, *, name: str, zoom: int, credit: Attribution,
                 resolution_m: float = 1.0, place=None, cover: Cover | None = None, base: str = "",
                 user_agent: str = "mapcreator", workers: int = 8,
                 parts: Sequence[tuple[shapely.Geometry, Attribution]] = ()):
        self.zoom, self.name, self.attribution, self.resolution_m = zoom, name, credit, resolution_m
        self.cover, self.parts, self._epsg = cover, tuple(parts), region_epsg
        self._credits: tuple[Attribution, ...] = (credit,)
        self._files: dict[str, PmTiles] = {}
        self._base, self._cache_dir, self._agent = base or BASE, Path(cache_dir), user_agent
        super().__init__(f"mapterhorn#{zoom}", cache_dir, region_epsg=region_epsg, block=SIDE, cache_name="mapterhorn",
                         workers=workers)
        if place is not None:
            self.to_raster = place

    @property
    def attributions(self) -> tuple[Attribution, ...]:
        return *self._credits, TILES

    def _header(self) -> dict:
        n = SIDE * 2 ** self.zoom
        cell = 2 * HALF / n
        return {"grid": [-HALF, HALF, cell, -cell], "size": [n, n], "nodata": None, "block": SIDE, "epsg": 3857}

    def covers(self, west: float, south: float, east: float, north: float) -> bool:
        """Any road of its region may be: `NationalElevation` then measures how much of it has heights."""
        return True

    def _file(self, x: int, y: int) -> PmTiles:
        name = f"{SPLIT}-{x >> (self.zoom - SPLIT)}-{y >> (self.zoom - SPLIT)}.pmtiles"
        if name not in self._files:
            self._files[name] = PmTiles(f"{self._base}/{name}", self._cache_dir, user_agent=self._agent)
        return self._files[name]

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        if self.cover is not None and not self.cover(*np.asarray(line_xy, float).T).any():
            return len(self.blocks)  # none of its ground: no need to ask
        if self.parts:
            degrees = Transformer.from_crs(self._epsg, 4326, always_xy=True).transform
            near = shapely.transform(shapely.LineString(line_xy).simplify(20.0).buffer(PARTS_M), degrees, interleaved=False)
            self._credits = tuple(owner for land, owner in self.parts if land.intersects(near)) or (self.attribution,)
        tiles = super().load_corridor(line_xy, buffer_m)
        cache.trim(self.cache, most=MOST_KEPT, leave_free=LEAVE_FREE)
        return tiles

    def _read_block(self, key: tuple[int, int]) -> np.ndarray:
        path = self.cache / f"{key[0]}_{key[1]}.npy"
        if path.exists():
            try:
                return np.load(path)
            except (OSError, ValueError, EOFError):
                pass  # cut short: read the tile again
        try:
            data = self._file(*key).tile(self.zoom, *key)
        except NotThere:
            data = None
        out = np.full((SIDE, SIDE), np.nan, dtype=np.float32) if data is None else heights(data)
        cache.save_npy(path, out)
        return out

    def _held(self, arr: np.ndarray):
        return Packed.of(arr)

    def sample(self, x, y) -> np.ndarray:
        out = super().sample(x, y)
        if self.cover is not None:
            out[~self.cover(np.asarray(x, float), np.asarray(y, float))] = np.nan
        return out


class Packed:
    """A tile's heights in half the room, and exactly: they're whole 256ths of a metre, and few tiles hold 256 m between
    their lowest and highest. 51 km of motorway reads 800 of them, a megabyte each, in both of the stages that run side by
    side (Manchester's M60, Dec 2026)."""

    __slots__ = ("base", "steps")

    def __init__(self, base: float, steps: np.ndarray):
        self.base, self.steps = base, steps

    @classmethod
    def of(cls, arr: np.ndarray) -> Packed | np.ndarray:
        """`arr` packed, or as it is where it doesn't fit: a cliff higher than that, or no heights."""
        base = float(arr.min())  # NaN with any missing
        if not np.isfinite(base) or float(arr.max()) - base >= 256.0:
            return arr
        steps = (arr.astype(np.float64) - base) * 256.0
        whole = steps.astype(np.uint16)
        return cls(base, whole) if np.array_equal(whole, steps) else arr

    def __getitem__(self, at) -> np.ndarray:
        return self.base + self.steps[at] / 256.0


def heights(tile: bytes) -> np.ndarray:
    """A tile's heights: red, green and blue are its 256s, ones and 256ths of a metre, from 32,768 m down."""
    with Image.open(io.BytesIO(tile)) as picture:
        if picture.size != (SIDE, SIDE):
            raise ValueError(f"a tile of {picture.size}, not {SIDE} square")
        r, g, b = np.moveaxis(np.asarray(picture.convert("RGB"), dtype=np.float32), 2, 0)
    return r * 256.0 + g + b / 256.0 - 32768.0
