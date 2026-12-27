"""The mainland states' measured building outlines, for the scenery's buildings and the town roads' kerbs
(`core.measured_buildings` says how they're put together with OpenStreetMap's).

As with the land parcels (`providers.parcels`), a box is first placed in a state by the states' coarse outlines
(`regions.states`), and each state with outlines whose own outline it touches is asked, in the region's CRS:
- Queensland: the building outlines from its laser surveys (`providers.qld.buildings`), CC BY 4.0.

The outlines cover surveyed ground only. Elsewhere, and in a state without any, OSM's buildings stay as they were.

The box is asked for in TILE_M squares of a fixed grid, a few at a time, and each square is cached, so roads near one
another share them. An outline across a square's edge comes with both and is kept once (`Outline.ref`). Of a box round a
road (`core.reach.Box`) only the squares within NEAR_M of the road are asked for: of Cunningham's Gap's 55 km, 36 of 102.

A service that fails costs the measured outlines, never the build: the box falls back on OSM's buildings, and the
service isn't asked again for DOWN_S, so a build's later stages don't each wait for it.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import shapely
from pyproj import Transformer

from mapcreator.config import Settings
from mapcreator.core import reach
from mapcreator.core.buildings import Building
from mapcreator.providers.base import LONLAT_CRS, Attribution

log = logging.getLogger(__name__)

TILE_M = 3000.0
NEAR_M = reach.TERRAIN_M + 300.0  # the ground's edge, and the roofs that say whether it's a city's (`core.paved`)
WORKERS = 4
DOWN_S = 900.0


@dataclass(frozen=True)
class Outline:
    ref: str  # the source's own id for it
    building: Building


@dataclass(frozen=True)
class Source:
    """One state's (or council's) outlines: `outlines(bbox, epsg, settings)` gives those touching a box in the region's
    CRS, their `Building.source` set to `name`. `area` names the state's outline in `regions.states`."""

    name: str
    area: str
    outlines: Callable[[tuple, int, Settings], list[Outline]]
    attribution: Attribution


_down: dict[str, float] = {}  # source -> when it may be asked again (time.monotonic)
_lock = threading.Lock()


def tiles(bbox) -> list[tuple[float, float, float, float]]:
    """The grid's squares a box touches, those near the road if it's a road's."""
    x0, y0, x1, y1 = (math.floor(v / TILE_M) for v in bbox)
    squares = [(i * TILE_M, j * TILE_M, (i + 1) * TILE_M, (j + 1) * TILE_M)
               for i in range(x0, x1 + 1) for j in range(y0, y1 + 1)]
    if not isinstance(bbox, reach.Box):
        return squares
    return [s for s, near in zip(squares, shapely.dwithin(bbox.line, shapely.box(*np.array(squares).T), NEAR_M)) if near]


def _read(source: Source, bbox, epsg: int, settings: Settings) -> list[Building]:
    squares = tiles(bbox)
    pool = ThreadPoolExecutor(WORKERS)
    try:
        got = list(pool.map(lambda box: source.outlines(box, epsg, settings), squares))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)  # one square failing leaves the rest unasked
    once = {o.ref: o.building for square in got for o in square}
    x0, y0, x1, y1 = bbox
    out = []
    for b in once.values():
        a0, b0, a1, b1 = b.poly.bounds
        if a0 <= x1 and a1 >= x0 and b0 <= y1 and b1 >= y0:
            out.append(b)
    return out


def measured(bbox, epsg: int, settings: Settings, sources: tuple[Source, ...]) -> list[Building]:
    """The measured buildings touching the box, from each state it touches that has them; none where there are none or
    the service fails (logged)."""
    from mapcreator.regions import states

    x0, y0, x1, y1 = bbox
    xs, ys = np.array([x0, x1, x1, x0, (x0 + x1) / 2]), np.array([y0, y0, y1, y1, (y0 + y1) / 2])
    lon, lat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform(xs, ys)
    out: list[Building] = []
    for s in sources:
        if not states.may_be_in(getattr(states, s.area), lon, lat):
            continue
        with _lock:
            if _down.get(s.name, 0.0) > time.monotonic():
                continue
        try:
            out += _read(s, bbox, epsg, settings)
        except Exception as e:  # noqa: BLE001 - OSM's buildings stand in, as before there were outlines
            log.warning("%s unavailable (%s: %s); OpenStreetMap's buildings only", s.name, type(e).__name__, e)
            with _lock:
                _down[s.name] = time.monotonic() + DOWN_S
    return out
