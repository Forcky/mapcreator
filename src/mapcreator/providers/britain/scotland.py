"""The Scottish Government's open laser surveys: ground that `providers.mapterhorn` doesn't have yet, and what stands on it.

They're on its open data bucket (`srsp-open-data`, no sign-in; described at remotesensingdata.gov.scot): one GeoTIFF for
each square of the National Grid, of the ground (DTM) and beside it of the first thing the laser met (DSM). All but some
point clouds, which nothing here reads, are under the Open Government Licence v3 (registry.opendata.aws/scottish-lidar,
read 29 Dec 2026).

- `ground`: Mapterhorn holds everything up to 2019. This adds what came after, over it: Orkney in 2023, the National LiDAR
  Programme (Galloway, Kintyre, Deeside and Buchan first; it's still being flown, so its list is asked for again every
  `LIST_KEPT_S`) and the coast of 2025 and 2026. One gives way to the next over 40 m (`providers.feathered`).
- `Canopy`: tree heights, the DSM less the DTM of the same survey, wherever one of the wide surveys went.

Every square is read at 1 m, though most hold 0.5 m: a road is as well told, for a quarter of the bytes.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy.ndimage import median_filter
from shapely.geometry import LineString

from mapcreator.providers import cache, patience
from mapcreator.providers.base import Attribution
from mapcreator.providers.britain.grid import ToGrid
from mapcreator.providers.feathered import Feathered, laid
from mapcreator.providers.linz.sheets import ENV as LINZ_ENV
from mapcreator.providers.raster import BlockRaster, reading
from mapcreator.providers.tas_list.canopy import Crowns

log = logging.getLogger(__name__)

BUCKET = "https://srsp-open-data.s3.eu-west-2.amazonaws.com"
OGL = {"licence": "Open Government Licence v3.0",
       "licence_url": "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"}
HOLDER = "Crown copyright Scottish Government © Crown copyright and database right (2025)"  # its own words, data.gov.uk
ATTRIBUTION = Attribution(dataset="Scottish public sector LiDAR", holder=HOLDER, **OGL)
LIST_KEPT_S = 30 * 86400
CELL_M, BLOCK = 1.0, 250  # a block divides the smallest square
EAST, NORTH = 500_000, 1_250_000  # the corner Scotland fits in, from the grid's own
SOUTH_M = 520_000  # and where it begins: the Mull of Galloway is at 530 km
ENV = LINZ_ENV | {"CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif"}
TALLEST_M = 70.0  # no tree in Britain is known to be higher: what is, is a bird, a mast or a cloud


@dataclass(frozen=True)
class Survey:
    folder: str  # up to the model's own (`dtm`, `dsm`)
    ending: str  # of a file's name after its square, {} the model
    side_m: int  # of a square: 1, 5 or 10 km

    def path(self, model: str) -> str:
        return f"lidar/{self.folder}/{model}/27700/gridded"


PROGRAMME = Survey("national-lidar-programme", "_50cm_{}_ScotlandNationalLiDAR", 1000)
ORKNEY = Survey("orkney-islands-council-23", "_50CM_{}_ORKNEY2023", 1000)
COAST = Survey("coastal/coastal-2025-2026", "_50CM_{}_COASTAL20252026", 1000)
NEWER = (PROGRAMME, ORKNEY, COAST)  # the best first
PHASES = tuple(Survey(f"phase-{n}", f"_50CM_{{}}_PHASE{n}", 5000) for n in (6, 5, 4, 3)) + tuple(
    Survey(f"phase-{n}", f"_1M_{{}}_PHASE{n}", 10_000) for n in (2, 1))


def square(east: float, north: float, side_m: int) -> str:
    """The Ordnance Survey's name for the square of a side that a point of the grid is in: `NN15`, `NN15SE`, `NN1756`."""
    e, n = int(east // 100_000), int(north // 100_000)
    a, b = (19 - n) - (19 - n) % 5 + (e + 10) // 5, (19 - n) * 5 % 25 + e % 5
    letters = "".join(chr(65 + i + (i > 7)) for i in (a, b))  # no I
    e, n = int(east % 100_000), int(north % 100_000)
    if side_m == 1000:
        return f"{letters}{e // 1000:02d}{n // 1000:02d}"
    name = f"{letters}{e // 10_000}{n // 10_000}"
    return name if side_m == 10_000 else name + "SN"[n % 10_000 >= 5000] + "WE"[e % 10_000 >= 5000]


def squares(survey: Survey, model: str, cache_dir: Path, user_agent: str = "mapcreator") -> frozenset[str]:
    """The squares a survey has, by the bucket's own list, kept for `LIST_KEPT_S`; an older one where it can't be asked."""
    folder = survey.path(model)
    path = Path(cache_dir) / "scotland" / f"{folder.replace('/', '_')}.json"
    kept = cache.read_json(path)
    if kept is not None and time.time() - path.stat().st_mtime < LIST_KEPT_S:
        return frozenset(kept)
    name = re.compile(re.escape(f"<Key>{folder}/") + r"([A-Z0-9]+)" + re.escape(survey.ending.format(model.upper()) + ".tif"))
    found, after = [], ""
    try:
        while True:  # a thousand at a time
            query = {"list-type": "2", "prefix": f"{folder}/", "start-after": after}
            text = patience.ask(BUCKET, lambda timeout, q=query: patience.get(
                BUCKET, params=q, headers={"User-Agent": user_agent}, timeout=timeout), lambda r: r.text)
            found += name.findall(text)
            keys = re.findall(r"<Key>([^<]+)</Key>", text)
            if "<IsTruncated>true" not in text or not keys or keys[-1] <= after:
                break
            after = keys[-1]
    except Exception as e:  # noqa: BLE001 - the last list is nearly always still right
        if kept is None:
            raise
        log.warning("Scotland's list of squares unavailable (%s: %s); using the last one", type(e).__name__, e)
        return frozenset(kept)
    cache.write_json(path, sorted(found))
    return frozenset(found)


class Surveys(BlockRaster):
    """Several surveys of one model (`dtm` or `dsm`) as one raster: the first that has a height at a place gives it."""

    def __init__(self, surveys: tuple[Survey, ...], model: str, cache_dir: Path, region_epsg: int, *, at: str = "",
                 lists: Callable[[Survey, str], frozenset[str]] | None = None, workers: int = 8,
                 user_agent: str = "mapcreator"):
        self.surveys, self.model = surveys, model
        self.at = at or f"/vsicurl/{BUCKET}"
        self._lists = lists or (lambda survey, model: squares(survey, model, cache_dir, user_agent))
        self._have: dict[Survey, frozenset[str]] = {}
        super().__init__(f"{self.at}#{model}#{','.join(s.folder for s in surveys)}", cache_dir, region_epsg=region_epsg,
                         block=BLOCK, cache_name="scotland", workers=workers)
        self.to_raster = ToGrid(region_epsg)

    def _header(self) -> dict:
        return {"grid": [0.0, float(NORTH), CELL_M, -CELL_M], "size": [int(EAST / CELL_M), int(NORTH / CELL_M)],
                "nodata": None, "epsg": None}

    def _corner(self, key: tuple[int, int]) -> tuple[float, float]:
        """A block's south-west corner on the grid."""
        side = BLOCK * CELL_M
        return key[0] * side, NORTH - (key[1] + 1) * side

    def _files(self, key: tuple[int, int]) -> list[str]:
        """The files that hold a block, the best first."""
        out = []
        for s in self.surveys:
            if s not in self._have:
                self._have[s] = self._lists(s, self.model)
            name = square(*self._corner(key), s.side_m)
            if name in self._have[s]:
                out.append(f"{s.path(self.model)}/{name}{s.ending.format(self.model.upper())}.tif")
        return out

    def has_block(self, key: tuple[int, int]) -> bool:
        return min(key) >= 0 and bool(self._files(key))

    def box(self) -> tuple[float, float, float, float]:
        return -np.inf, -np.inf, np.inf, np.inf

    def blocks_for(self, geom) -> list[tuple[int, int]]:
        return [key for key in super().blocks_for(geom) if self.has_block(key)]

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
        out = np.full((BLOCK, BLOCK), np.nan, dtype=np.float32)
        for name in self._files(key):
            empty = np.isnan(out)
            if not empty.any():
                break
            out[empty] = self._read(name, key)[empty]
        return out

    def _read(self, name: str, key: tuple[int, int]) -> np.ndarray:
        """A block from one file, which may hold only a part of its square."""
        west, south = self._corner(key)
        side = BLOCK * CELL_M
        out = np.full((BLOCK, BLOCK), np.nan, dtype=np.float32)

        def part_of(ds) -> tuple | None:
            left, bottom, right, top = (round(v) for v in ds.bounds)
            left, right = max(left, west), min(right, west + side)
            bottom, top = max(bottom, south), min(top, south + side)
            if left >= right or bottom >= top:
                return None
            shape = int(round((top - bottom) / CELL_M)), int(round((right - left) / CELL_M))
            window = from_bounds(left, bottom, right, top, ds.transform).round_offsets().round_lengths()
            return left, top, ds.read(1, window=window, out_shape=shape, masked=True, boundless=False,
                                      resampling=Resampling.average if ds.res[0] < CELL_M else Resampling.nearest)

        found = reading(f"{self.at}/{name}", part_of, ENV)
        if found is None:
            return out
        left, top, raw = found
        part = np.where(np.ma.getmaskarray(raw) | (raw.data < -1000), np.nan, raw.data).astype(np.float32)
        row, col = int(round((south + side - top) / CELL_M)), int(round((left - west) / CELL_M))
        out[row:row + part.shape[0], col:col + part.shape[1]] = part
        return out


class Ground:
    """The newer surveys laid over `beyond`, as one of `NationalElevation`'s fine sources."""

    name = "scotland_newer_lidar"
    resolution_m = 1.0

    def __init__(self, cache_dir: Path, region_epsg: int, *, beyond, surveys: Surveys | None = None, **kw):
        self.beyond = beyond
        self.over = Feathered(surveys or Surveys(NEWER, "dtm", cache_dir, region_epsg, **kw))
        self._used = False

    @property
    def attributions(self) -> tuple[Attribution, ...]:
        others = getattr(self.beyond, "attributions", None) or (self.beyond.attribution,)
        return (*((ATTRIBUTION,) if self._used and ATTRIBUTION not in others else ()), *others)

    def covers(self, west: float, south: float, east: float, north: float) -> bool:
        return self.beyond.covers(west, south, east, north)

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        line_xy = np.asarray(line_xy, float)
        m = self.over.mosaic
        if float(m.to_raster.transform(*line_xy.T)[1].max()) < SOUTH_M:  # no use asking Scotland's bucket about Kent
            return self.beyond.load_corridor(line_xy, buffer_m)
        tiles = m.load_corridor(line_xy, buffer_m)
        for key in m.blocks_for(m._to_raster_geom(LineString(line_xy).buffer(buffer_m))):
            self.over.weigh(key)
        self._used = tiles > 0
        return tiles + self.beyond.load_corridor(line_xy, buffer_m)

    def sample(self, x, y) -> np.ndarray:
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        z, w = self.over.at(x.ravel(), y.ravel())
        return laid(np.asarray(self.beyond.sample(x.ravel(), y.ravel()), float), [z], [w]).reshape(x.shape)


class Canopy(Crowns, Surveys):
    """How high the first thing a laser met stands above the ground: crowns, and roofs, poles and wires, which aren't
    trees. The stage that places trees keeps them off buildings and roads; the middle one of each cell and its eight
    neighbours drops what's a cell or two wide."""

    window_px = 8  # 8 m, as Tasmania's: one crown peak a window
    min_tree_m = 2.5
    attributions = (ATTRIBUTION,)

    def __init__(self, cache_dir: Path, region_epsg: int, **kw):
        super().__init__((*NEWER[:2], *PHASES), "dsm", cache_dir, region_epsg, **kw)

    def _read(self, name: str, key: tuple[int, int]) -> np.ndarray:
        """The surface less the ground of the same survey."""
        top = super()._read(name, key)
        if not np.isfinite(top).any():
            return top
        above = top - super()._read(name.replace("/dsm/", "/dtm/").replace("_DSM_", "_DTM_"), key)
        known = np.isfinite(above)
        smooth = median_filter(np.where(known, above, 0.0), size=3)
        return np.where(known & (smooth < TALLEST_M), smooth, np.where(known, 0.0, np.nan)).astype(np.float32)

    def crowns(self) -> tuple[np.ndarray, np.ndarray]:
        xy, height = super().crowns()
        return (np.column_stack(self.to_raster.back(xy[:, 0], xy[:, 1])) if len(xy) else xy), height

    def known(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether the models have a height at points: without one there's no telling whether a tree stands there."""
        return np.isfinite(self.sample(x, y))
