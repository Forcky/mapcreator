"""Geoscience Australia's 5 m LiDAR DEM (CC BY 4.0), and how the national fallback picks its elevation.

"Digital Elevation Model (DEM) of Australia derived from LiDAR 5 Metre Grid" covers about 245,000 km²: the
populated coastal zone, the Murray-Darling floodplains, and towns large and small (236 surveys, 2001-2015).
It's read through GA's WCS service in small tiles of the service's own cells (GDA94 lon/lat), cached on disk like
the other rasters. The service gives the nearest cell's height, so on any other grid some cells come twice, some not
at all, and each height lies up to half a cell from its place.
Where there's no LiDAR the service answers 0.0 rather than no-data, so an exact 0.0 counts as no data.
Its ground lies a few metres from its true place, by a steady amount in each state: heights are read that much to
the side (`shift_at`).

`NationalElevation` is what the national regions use. It has a ranked list of fine sources (finest first:
state LiDAR where a state publishes it, then this 5 m DEM) and DEM-S (~30 m) behind them all. It decides
once per road: the first fine source that covers (nearly) all of the centreline is used, with DEM-S
filling any small holes, and the build gets the fine-DEM treatment (DEM camber, guard rails). If none
covers the road, the whole build uses DEM-S, so a road never steps between two models where coverage ends.
The decision is kept in the cache, keyed by the centreline, so every stage of a build agrees even if a
service fails halfway through. One made while a finer source couldn't be asked is kept for that build only
(`OUTAGE_S`), so the road gets the finer heights when it's built again.
"""

from __future__ import annotations

import hashlib
import io
import logging
import time
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer

from mapcreator.providers import cache
from mapcreator.providers.base import LONLAT_CRS, Attribution
from mapcreator.providers.tiled import Fetcher, TiledDem
from mapcreator.regions.states import QUEENSLAND

log = logging.getLogger(__name__)

ATTRIBUTION = Attribution(
    dataset="Digital Elevation Model (DEM) of Australia derived from LiDAR 5 Metre Grid",
    holder="© Commonwealth of Australia (Geoscience Australia)",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="https://doi.org/10.26186/89644",
)
WCS_URL = "https://services.ga.gov.au/gis/services/DEM_LiDAR_5m_2025/MapServer/WCSServer"
CRS = 4283  # GDA94 lon/lat, the service's own
# The service's own cells, as its DescribeCoverage gives them (30 Dec 2026): how wide and how high in degrees, about 5 m
# by 5.7 m, and the north-western corner of the first (it gives that one's centre).
CELL_DEG = (5.5063478185957097e-05, 5.16012325277870332e-05)
CORNER = (114.098579728147413 - CELL_DEG[0] / 2, -9.86610996464120404 + CELL_DEG[1] / 2)
TILE_CELLS = 400  # a request's width and height
# How far the service's ground lies from its true place, east and north in metres, by state. GA merged the surveys
# "into a single dataset for each State", and each of those sits off by its own steady amount. NSW's was measured
# against NSW's 5 m DEM (which lies within 0.1 m of its 1 m LiDAR) in 17 places from Deniliquin to Lismore: 3.2 to 5.7
# m east, 4.3 to 6.9 m south. Queensland's was measured against its 1 m LiDAR: in 33 patches of hilly ground from Mount
# Glorious to Morgan Park (27.3 to 28.3 S) it lies 1.5 to 2.9 m north, and in six from Kuranda to Townsville (16.8 to
# 19.3 S) 0.1 m south to 0.9 m north. Between them it's taken to change evenly. Elsewhere it's the shift at which about
# 90 km of mapped roads an area lie flattest, less what that gives for a DEM known to be right (0.8 m east, 0.3 m
# north). Geelong, Melbourne and Adelaide agree with NSW, Perth and Bunbury have none, and the Northern Territory
# wasn't measured (26 and 27 Dec 2026).
SHIFT_SOUTH_EAST = (4.2, -5.4)
SHIFT_QUEENSLAND = (0.1, 2.1)  # its south
SHIFT_NORTH_QUEENSLAND = (0.2, 0.7)
QUEENSLAND_LAT = (-27.3, -19.3)  # the south's from here down, the north's from here up
# Share of the centreline a fine DEM must cover for a build to use it.
MIN_COVERAGE = 0.98
# How long after its last use a choice made with a source down is kept: longer than a build may take (`worker.BUILD_TIMEOUT_S`).
OUTAGE_S = 2 * 3600.0
# Round a point in a hole of the fine DEM, where it's compared with DEM-S (`NationalElevation._step`).
HOLE_RINGS_M = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
HOLE_WAYS = 8
HOLE_REACH_M = 640.0
HOLE_MAP_M = 16.0  # how far apart `sample_map` works that out


def wcs_fetch(bbox: tuple[float, float, float, float], size: int, *, user_agent: str = "mapcreator") -> np.ndarray:
    """One tile from GA's WCS as float32 rows north to south, with 0.0 (no LiDAR) as NaN."""
    import httpx
    import rasterio

    params = {"service": "WCS", "version": "1.0.0", "request": "GetCoverage", "coverage": "1",
              "crs": f"EPSG:{CRS}", "bbox": ",".join(f"{v:.10f}" for v in bbox),
              "width": str(size), "height": str(size), "format": "GeoTIFF"}
    r = httpx.get(WCS_URL, params=params, timeout=60, headers={"User-Agent": user_agent})
    r.raise_for_status()
    if not r.headers.get("content-type", "").startswith("image/tiff"):
        raise RuntimeError(f"GA WCS answered {r.headers.get('content-type')!r}, not a GeoTIFF")
    with rasterio.MemoryFile(io.BytesIO(r.content)) as mem, mem.open() as ds:
        a = ds.read(1).astype(np.float32)
        if ds.nodata is not None:
            a[a == ds.nodata] = np.nan
    a[a == 0.0] = np.nan
    a[a < -1000] = np.nan
    return a


class Ga5mDem(TiledDem):
    """GA's 5 m DEM in tiles of 400 x 400 of its own cells, sampled in a region's projected CRS, put back where its
    ground is. `fetch` is asked for a box in degrees; everything else here counts in cells."""

    def __init__(self, cache_dir: Path, region_epsg: int, *, fetch: Fetcher | None = None):
        ask = fetch or wcs_fetch
        super().__init__(cache_dir, region_epsg, name="ga_dem_5m", crs=CRS, cell=1.0, tile=float(TILE_CELLS),
                         fetch=lambda box, size: ask(_degrees(box), size), resolution_m=5.0, attribution=ATTRIBUTION)
        self.cache = cache_dir / "ga_dem_5m" / "own_cells"  # beside the tiles of another grid, from before 30 Dec 2026
        self.to_src = _ToCells(self.to_src)
        self._to_lonlat = Transformer.from_crs(region_epsg, LONLAT_CRS, always_xy=True)
        self.shift = (0.0, 0.0)

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        """One shift a road, that of the state most of it is in: two would put a step in it at the border."""
        self.shift = shift_at(*self._to_lonlat.transform(*np.asarray(line_xy, dtype=float).T))
        return super().load_corridor(line_xy, buffer_m + max(map(abs, self.shift)))

    def sample(self, x, y) -> np.ndarray:
        east, north = self.shift
        return super().sample(np.asarray(x, dtype=float) + east, np.asarray(y, dtype=float) + north)


class _ToCells:
    """A region's coordinates in the service's cells: east, and north, from the corner of the first."""

    def __init__(self, to_lonlat: Transformer):
        self.to_lonlat = to_lonlat

    def transform(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        lon, lat = self.to_lonlat.transform(x, y)
        return (np.asarray(lon) - CORNER[0]) / CELL_DEG[0], (np.asarray(lat) - CORNER[1]) / CELL_DEG[1]


def _degrees(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """A box in the service's cells as (west, south, east, north) in degrees."""
    return tuple(CORNER[i % 2] + v * CELL_DEG[i % 2] for i, v in enumerate(box))


def shift_at(lon, lat) -> tuple[float, float]:
    """How far the service's ground lies from its true place for a road through these points."""
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    if np.mean(shapely.contains_xy(QUEENSLAND, lon, lat)) > 0.5:
        north = np.clip((np.mean(lat) - QUEENSLAND_LAT[0]) / (QUEENSLAND_LAT[1] - QUEENSLAND_LAT[0]), 0.0, 1.0)
        return tuple(float(a + north * (b - a)) for a, b in zip(SHIFT_QUEENSLAND, SHIFT_NORTH_QUEENSLAND))
    # NSW, the ACT, Victoria and South Australia: east of the 129th meridian, south of the 26th parallel. Tasmania has
    # its own DEM (its share of this one lies 3.6 m south).
    if np.mean((lon > 129.0) & (lat < -26.0) & (lat > -39.3)) > 0.5:
        return SHIFT_SOUTH_EAST
    return 0.0, 0.0


def fine_sources(cache_dir: Path, region_epsg: int, *, nsw_lidar: str = "", lidar_surveys: str = "") -> list:
    """The DEMs to try ahead of DEM-S for a road outside Tasmania, finest first. Each one only answers
    roads inside its own extent.

    `nsw_lidar` is the local folder of NSW's 1 m LiDAR tiles (`providers.nsw.lidar_1m`): with it, a road wholly inside
    one of the surveys approved there, Mount Panorama's for now, is built on those heights.

    `lidar_surveys` is the local folder of Queensland's and the ACT's 1 m surveys (`providers.lidar_surveys`): a road
    with their data under it is built on them.

    NSW's statewide 5 m (and the ACT's) fills GA's holes at Mount Panorama, in Canberra, the Blue Mountains and the
    Putty Road. It comes after GA's, which is LiDAR throughout where NSW's is partly photogrammetry.

    One more is written, tested against the live service, and left out until its licence is settled:
    `providers.qld.dem_1m.QldDem1m`, Queensland's 1 m LiDAR as a live service. The service says CC BY-SA, the surveys CC BY 4.0;
    share-alike would carry into every track. It would go first of all.
    """
    from mapcreator.providers import lidar_surveys as surveys
    from mapcreator.providers.nsw import lidar_1m
    from mapcreator.providers.nsw.dem_5m import NswDem5m
    from mapcreator.providers.vic.dem_10m import VicDem10m

    ga, nsw = Ga5mDem(cache_dir, region_epsg), NswDem5m(cache_dir, region_epsg)
    return [*lidar_1m.sources(nsw_lidar, cache_dir, region_epsg, beyond=nsw),
            *surveys.sources(lidar_surveys, cache_dir, region_epsg, beyond={"qld": ga, "act": nsw}),
            ga, nsw, VicDem10m(cache_dir, region_epsg)]


class NationalElevation:
    """The finest DEM that covers the whole road, else DEM-S (see the module docstring). Another country gives its own
    `fines` and `coarse`, and that one's credit, which stand in for them (`regions.new_zealand`)."""

    def __init__(self, cache_dir: Path, region_epsg: int, *, fines: list | None = None, fine=None, coarse=None,
                 coarse_credit: Attribution | None = None,
                 nsw_lidar: str = "", lidar_surveys: str = ""):
        from mapcreator.providers.ga.dem_s import ATTRIBUTION as DEM_S
        from mapcreator.providers.ga.dem_s import GaDemS

        if fines is None:
            fines = [fine] if fine is not None else fine_sources(cache_dir, region_epsg, nsw_lidar=nsw_lidar,
                                                                 lidar_surveys=lidar_surveys)
        self.fines = fines
        self.coarse = coarse if coarse is not None else GaDemS(cache_dir, region_epsg)
        self.decisions = cache_dir / "ga_dem_5m" / "decisions"
        self._to_lonlat = Transformer.from_crs(region_epsg, LONLAT_CRS, always_xy=True)
        self.chosen = None
        self.coverage = 0.0  # the chosen source's, or the best any source reached
        self.resolution_m = getattr(self.coarse, "resolution_m", 30.0)
        self.attributions = (coarse_credit or DEM_S,)

    @property
    def use_fine(self) -> bool:
        return self.chosen is not None

    @property
    def mixed_detail(self) -> bool:
        """Whether part of the road is on the coarse model, for a source that says so little of it is `enough`: the profile
        smooths those parts more (`lidar_mask`)."""
        return self.chosen is not None and self.coverage < MIN_COVERAGE

    def _by_name(self, name: str | None):
        return next((f for f in self.fines if f.name == name), None)

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        line_xy = np.asarray(line_xy, dtype=float)
        tiles = self.coarse.load_corridor(line_xy, buffer_m)
        # Keyed by the road and by the list of sources, so adding a source makes every road decide again
        # (a decision made before Victoria's DEM existed would otherwise keep the Dandenongs on DEM-S).
        sources = ",".join(f.name for f in self.fines).encode()
        key = hashlib.sha256(np.round(line_xy, 2).tobytes() + b"|" + sources).hexdigest()[:24]
        path = self.decisions / f"{key}.json"
        decided = cache.read_json(path)
        if decided is not None and None in decided.get("tried", {}).values():  # a source was down
            if time.time() - path.stat().st_mtime > OUTAGE_S:
                decided = None
            else:
                path.touch()  # in use: the build that reads it now must find it to its end
        if decided is not None:
            chosen = self._by_name(decided.get("source"))
            if chosen is not None:
                # An earlier stage built on this source: failing beats mixing models within one build.
                tiles += chosen.load_corridor(line_xy, buffer_m)
            coverage = float(decided.get("coverage", 0.0))
        else:
            chosen, coverage, tried = None, 0.0, {}
            lon, lat = self._to_lonlat.transform(line_xy[:, 0], line_xy[:, 1])
            for fine in self.fines:  # finest first: the first that covers the road wins
                if not fine.covers(float(np.min(lon)), float(np.min(lat)), float(np.max(lon)), float(np.max(lat))):
                    continue
                try:
                    tiles += fine.load_corridor(line_xy, buffer_m)
                except Exception as e:  # noqa: BLE001 - a fine source is a bonus; DEM-S always works
                    log.warning("%s unavailable (%s: %s); trying the next source", fine.name, type(e).__name__, e)
                    tried[fine.name] = None
                    continue
                # A source that's filled in beyond its own data says where that is (`lidar_surveys`).
                has = (fine.has(line_xy) if hasattr(fine, "has")
                       else np.isfinite(fine.sample(line_xy[:, 0], line_xy[:, 1])))
                share = float(has.mean()) if len(has) else 0.0
                tried[fine.name] = round(share, 4)
                coverage = max(coverage, share)
                if share >= getattr(fine, "enough", MIN_COVERAGE):
                    chosen, coverage = fine, share
                    break
            decided = {"source": chosen.name if chosen else None, "coverage": round(coverage, 4), "tried": tried}
            cache.write_json(path, decided)

        self.chosen, self.coverage = chosen, coverage
        if chosen is not None:
            self.resolution_m = chosen.resolution_m
            credits = getattr(chosen, "attributions", None) or (chosen.attribution,)
            self.attributions = (*credits, self.attributions[-1])  # DEM-S still fills any holes
        return tiles

    def reach(self, line_xy, buffer_m: float) -> int:
        """More ground round the same road, from the source it's on: `load_corridor` would choose one for this line."""
        tiles = self.coarse.load_corridor(line_xy, buffer_m)
        return tiles + (self.chosen.load_corridor(line_xy, buffer_m) if self.chosen is not None else 0)

    def sample(self, x, y) -> np.ndarray:
        return self._sample(x, y, self._step)

    def sample_map(self, x, y) -> np.ndarray:
        """`sample` for the millions of points of a whole map: in the chosen source's holes, how far DEM-S is moved (`_step`)
        is worked out every `HOLE_MAP_M` and is straight between. A river through a city took minutes a point at a time."""
        return self._sample(x, y, self._step_between)

    def _sample(self, x, y, step) -> np.ndarray:
        coarse = self.coarse.sample(x, y)
        if self.chosen is None:
            return coarse
        fine = self.chosen.sample(x, y)
        hole = ~np.isfinite(fine)
        if hole.any():
            fine = np.where(hole, coarse, fine)
        if hole.any() and not getattr(self.coarse, "meets", False):
            fine[hole] += step(np.asarray(x, float)[hole], np.asarray(y, float)[hole])
        return fine

    def lidar_mask(self, xy) -> np.ndarray:
        """Which points the chosen source has data of its own at, not filled in from a coarser one."""
        xy = np.asarray(xy, dtype=float)
        if self.chosen is None:
            return np.zeros(len(xy), dtype=bool)
        if hasattr(self.chosen, "has"):  # a source that's filled in beyond its own data
            return np.asarray(self.chosen.has(xy), dtype=bool)
        return np.isfinite(self.chosen.sample(xy[:, 0], xy[:, 1]))

    def sample_own(self, x, y) -> np.ndarray:
        """Heights as `sample` gives them, but NaN in the chosen source's holes (`lidar_mask`): water, mostly."""
        return np.where(self.lidar_mask(np.column_stack([np.ravel(x), np.ravel(y)])).reshape(np.shape(x)),
                        self.sample(x, y), np.nan)

    def _step_between(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """`_step`, from the four corners of the square of HOLE_MAP_M that each point is in."""
        at = np.stack([x, y]) / HOLE_MAP_M
        low = np.floor(at).astype(np.int64)
        (px, py), wide = at - low, int(np.ptp(low[0])) + 2
        west, south = low.min(axis=1)
        corners = [(low[1] + dy - south) * wide + low[0] + dx - west for dy in (0, 1) for dx in (0, 1)]
        used, back = np.unique(np.concatenate(corners), return_inverse=True)
        step = self._step((used % wide + west) * HOLE_MAP_M, (used // wide + south) * HOLE_MAP_M)
        sw, se, nw, ne = step[back].reshape(4, -1)
        return (sw * (1 - px) + se * px) * (1 - py) + (nw * (1 - px) + ne * px) * py

    def _step(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """How far the fine DEM stands above DEM-S round a hole in it, at points in the hole: what DEM-S is moved by
        there so that the two meet. LiDAR sees no water, so every lake is a hole, and DEM-S, which holds buildings and
        trees, can stand metres off (Albert Park's lake was built 5 m above the road beside it). The nearer the rim,
        the more it counts, and none is left far from any."""
        total, weight = np.zeros(len(x)), np.full(len(x), 1.0 / HOLE_REACH_M ** 2)
        for r in HOLE_RINGS_M:
            for a in np.arange(HOLE_WAYS) * 2 * np.pi / HOLE_WAYS:
                px, py = x + r * np.cos(a), y + r * np.sin(a)
                d = self.chosen.sample(px, py) - self.coarse.sample(px, py)
                seen = np.isfinite(d)
                total[seen] += d[seen] / r ** 2
                weight[seen] += 1.0 / r ** 2
        return total / weight
