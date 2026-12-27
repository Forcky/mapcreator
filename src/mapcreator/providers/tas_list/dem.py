"""Tasmania 2 m DEM (Land Tasmania, NRE Tas; CC BY 4.0).

The statewide DEM is a single ~95 GB cloud-optimised GeoTIFF (GDA94 / MGA55, heights in AHD) with 512 x 512 pixel
internal tiles: about 1 km² and ~1 MB each. `BlockRaster` reads only the tiles a corridor touches. Point the source at
a local mirror for production builds (`tas_dem_source` in the config).

**Licence.** The Department of Natural Resources and Environment Tasmania (NRE Tas) confirmed in December 2026 that all
of Tasmania's LiDAR data downloaded through ELVIS, the State DEM included, is released under CC BY 4.0, and gave the
credit "Tracks derived from LiDAR data from the Department of Natural Resources and Environment Tasmania, © State of
Tasmania" (`providers.base.TAS_DEM`). theLIST's vector layers (TASVEG, roads, parcels) are still CC BY 3.0 AU.

**Releases.** NRE Tas updates the State DEM once a year, after the capture season, with every LiDAR survey finished by
then: the 2021 release (14 Aug 2021) was followed by "Tas_DEM_2m_2026-08-07". A release holds only the surveys
finished before it, so what the build says about a place (`lidar_mask`, `surveys`, and `core.dem_age` after them)
depends on which release the source is. `release` reads it from the source:

1. a `YYYY-MM-DD` date in the file's name (`Tas_DEM_2m_2026-08-07.tif`), or a `DD-MM-YYYY` one
   (`Tasmania_Statewide_2m_DEM_14-08-2021.tif`, the default public copy of the 2021 release);
2. otherwise, for a local file, a sidecar beside it (`Tas_DEM.tif.json`, or `Tas_DEM.json`) holding
   `{"release": "YYYY-MM-DD"}`: for a mirror renamed without its date;
3. otherwise the 2021 release (`DEM_DATE`), with one warning that it was assumed.

**What isn't ground.** A bare-earth model should hold no buildings or trees, but the 2021 release has an 18 m cone in a
level city block beside Macquarie Street, Hobart, where something tall wasn't filtered out. No rule tells such a cone
from rock by its shape: the Tasman Peninsula's stacks and Queenstown's crags have the same one. So each is named in
`NOT_GROUND` by its place, and `sample` reads the ground there from the ring round it (`_without`).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import logging
import re
from pathlib import Path

import numpy as np
import shapely

from mapcreator.providers.base import TAS_DEM, Attribution
from mapcreator.providers.raster import BlockRaster
from mapcreator.providers.tas_list import lidar_index

log = logging.getLogger(__name__)

ATTRIBUTION = TAS_DEM
EPSG = 28355
BLOCK = 512


# The 2021 release, the default source's. LiDAR finished after a release isn't in it.
DEM_DATE = dt.date(2021, 8, 14)
# Stations this close to the edge of a LiDAR footprint count as coarse: the DEM blends its sources there.
EDGE_M = 20.0
SIDECAR_KEY = "release"

# What the model holds as ground and isn't: (easting, northing) of the middle and the radius to its foot, in metres.
# Looked for on 27 Dec 2026 in 36 km² of Hobart and in Launceston, as lone peaks over 8 m; this is the only one.
NOT_GROUND = (
    (526720.0, 5251855.0, 15.0),  # a block beside Macquarie Street, Hobart: a 43 m peak on ground of 20 to 23 m
)
RING_POINTS = 48

_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_DMY = re.compile(r"(?<!\d)(\d{2})-(\d{2})-(\d{4})(?!\d)")
_assumed: set[str] = set()  # sources already warned about: once a process, not once a stage


def _name(source: str) -> str:
    """The file name a source ends in: a local path's, or a /vsicurl/ URL's without its query."""
    return re.split(r"[\\/]", source.split("?", 1)[0].rstrip("/\\"))[-1]


def _local(source: str) -> bool:
    return not source.startswith("/vsi") and "://" not in source


def _date_in(name: str) -> dt.date | None:
    """The first real date in a file name, `YYYY-MM-DD` before `DD-MM-YYYY`."""
    for pattern, order in ((_ISO, (1, 2, 3)), (_DMY, (3, 2, 1))):
        for m in pattern.finditer(name):
            y, mo, d = (int(m.group(i)) for i in order)
            try:
                return dt.date(y, mo, d)
            except ValueError:
                continue
    return None


def _sidecar(source: str) -> dt.date | None:
    path = Path(source)
    for side in (path.with_name(path.name + ".json"), path.with_suffix(".json")):
        if side == path or not side.is_file():
            continue
        try:
            return dt.date.fromisoformat(str(json.loads(side.read_text(encoding="utf-8"))[SIDECAR_KEY]))
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{side.name} should hold {{\"{SIDECAR_KEY}\": \"YYYY-MM-DD\"}}: "
                             f"{type(e).__name__}: {e}") from e
    return None


def release(source: str) -> tuple[dt.date, str]:
    """The State DEM release a source is, and how that was found: `"name"`, `"sidecar"` or `"assumed"` (the module
    docstring). A sidecar that can't be read is an error, not a guess."""
    found = _date_in(_name(source))
    if found is not None:
        return found, "name"
    if _local(source):
        found = _sidecar(source)
        if found is not None:
            return found, "sidecar"
    if source not in _assumed:
        _assumed.add(source)
        log.warning("No release date in the Tasmanian DEM's file name (%s) or a .json sidecar beside it: assuming the "
                    "%s release", _name(source), DEM_DATE.isoformat())
    return DEM_DATE, "assumed"


def attribution(dem_date: dt.date) -> Attribution:
    """The credit for one release: `TAS_DEM`, naming it ("Tasmania 2 m DEM (2026-08-07 release)")."""
    return dataclasses.replace(TAS_DEM, dataset=f"{TAS_DEM.dataset} ({dem_date.isoformat()} release)")


class TasDem(BlockRaster):
    resolution_m = 2.0
    # Partly LiDAR (about 65% in the 2021 release); the rest is a coarser model on the same 2 m grid (`lidar_mask`).
    mixed_detail = True

    def __init__(self, source: str, cache_dir: Path, *, workers: int = 8, user_agent: str = "mapcreator"):
        # The DEM's own release: the LiDAR finished before it is what it can hold (`surveys`, `lidar_mask`). A newer
        # project's DEM read beside it has its own (`tas_list.elevation`).
        self.dem_date, self.dem_date_from = release(source)
        # Tiles are cached by the source's path. A release other than 2021's gets its own folder as well, so a mirror
        # replaced in place by a newer release (dated by its sidecar) never reads the older one's tiles.
        name = "tas_dem" if self.dem_date == DEM_DATE else f"tas_dem/{self.dem_date.isoformat()}"
        super().__init__(source, cache_dir, region_epsg=EPSG, block=BLOCK, workers=workers, cache_name=name)
        self._cache_dir = Path(cache_dir)
        self._user_agent = user_agent
        # The release this build read, for ATTRIBUTION.txt (the profile stage writes it; it takes the place of the
        # region's undated `TAS_DEM`).
        self.attributions = (attribution(self.dem_date),)

    def sample(self, x, y) -> np.ndarray:
        """The heights, less what the model holds as ground and isn't (`NOT_GROUND`)."""
        return _without(super().sample(x, y), x, y, super().sample)

    def lidar_mask(self, xy: np.ndarray) -> np.ndarray:
        return lidar_mask(xy, self._cache_dir, self._user_agent, self.dem_date)

    def surveys(self, xy: np.ndarray, *, around: np.ndarray | None = None) -> list[list[dict]]:
        return surveys(xy, self._cache_dir, self._user_agent, around=around, dem_date=self.dem_date)


def _without(z: np.ndarray, x, y, sample, places=NOT_GROUND) -> np.ndarray:
    """`z`, the heights at (x, y), with each of `places` taken off: inside its foot a height is at most the
    ground's as the ring round the foot has it, each point of the ring weighing by 1/distance² (for a circle that's the
    smoothest surface through its rim, and it meets the model there without a step). `sample` reads the model. Never
    raised, so a release without the peak keeps its own ground; left alone where the ring isn't read."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    turn = np.arange(RING_POINTS) * 2 * np.pi / RING_POINTS
    for e, n, r in places:
        inside = np.hypot(x - e, y - n) < r
        if not inside.any():
            continue
        ring = np.column_stack([e + r * np.cos(turn), n + r * np.sin(turn)])
        rim = sample(ring[:, 0], ring[:, 1])
        if not np.isfinite(rim).all():
            continue
        d2 = np.maximum((x[inside][:, None] - ring[:, 0]) ** 2 + (y[inside][:, None] - ring[:, 1]) ** 2, 1e-6)
        ground = (rim / d2).sum(axis=1) / (1 / d2).sum(axis=1)
        z = np.array(z, dtype=float)
        z[inside] = np.fmin(z[inside], ground)
    return z


def _box(xy: np.ndarray) -> tuple[float, float, float, float]:
    """The index query's box round some points: the same box for the same points, so its answer comes from the cache."""
    x0, y0 = np.asarray(xy, dtype=float).min(axis=0) - 100
    x1, y1 = np.asarray(xy, dtype=float).max(axis=0) + 100
    return float(x0), float(y0), float(x1), float(y1)


def surveys(xy: np.ndarray, cache_dir: Path, user_agent: str, *, around: np.ndarray | None = None,
            dem_date: dt.date = DEM_DATE) -> list[list[dict]]:
    """For each point (MGA55): the LiDAR projects whose footprint holds it, from theLIST's LiDAR index, oldest first.
    Each is `{"name", "completed"` (an ISO date)`, "in_dem"}`; `in_dem` is whether it was finished before the
    statewide DEM's release (`dem_date`), so the DEM can hold it. A later one is a newer survey the DEM doesn't have.

    `around` (points, e.g. the route's) sets the box asked for, so the answer `lidar_mask` cached for the same road is
    used again."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if not len(xy):
        return []
    features = lidar_index.projects(_box(xy if around is None else around), cache_dir, user_agent)
    return surveys_in(features, xy, dem_date)


def surveys_in(features: list[dict], xy: np.ndarray, dem_date: dt.date = DEM_DATE) -> list[list[dict]]:
    """`surveys` from index features already read: `in_dem` is whether each was finished before `dem_date`."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    out: list[list[dict]] = [[] for _ in range(len(xy))]
    for name, done, shape in lidar_index.footprints(features):
        shapely.prepare(shape)
        for i in np.flatnonzero(shapely.contains_xy(shape, xy[:, 0], xy[:, 1])):
            out[int(i)].append({"name": name, "completed": done.isoformat(), "in_dem": done < dem_date})
    return out


def lidar_mask(xy: np.ndarray, cache_dir: Path, user_agent: str, dem_date: dt.date = DEM_DATE) -> np.ndarray:
    """For each point (MGA55): is the statewide DEM released on `dem_date` LiDAR-derived there? From theLIST's LiDAR
    index."""
    xy = np.asarray(xy, dtype=float)
    return lidar_mask_in(lidar_index.projects(_box(xy), cache_dir, user_agent), xy, dem_date)


def lidar_mask_in(features: list[dict], xy: np.ndarray, dem_date: dt.date = DEM_DATE) -> np.ndarray:
    """`lidar_mask` from index features already read: inside a project finished before `dem_date`, and over
    `EDGE_M` from its edge."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    area = lidar_index.coverage(features, dem_date).buffer(-EDGE_M)
    if area.is_empty:
        return np.zeros(len(xy), dtype=bool)
    shapely.prepare(area)
    return shapely.contains_xy(area, xy[:, 0], xy[:, 1])
