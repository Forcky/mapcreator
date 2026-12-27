"""The ACT's safety barriers as a road survey (`core.road_survey`), from the ACT's one mirror (`act.assets`): guard rails,
concrete barriers and wire ropes, each where it stands. The layer isn't every barrier there is (other agencies' may be
missing), so it claims no area as complete: where it has none beside the road, the ground's slope decides as elsewhere.
"""

from __future__ import annotations

from pathlib import Path

import shapely

from mapcreator.core.road_survey import Barrier, Survey
from mapcreator.providers.act import assets
from mapcreator.providers.speed_zones import _bounds, reproject

ATTRIBUTION = assets.BARRIERS_ATTRIBUTION


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int, source: str = "") -> Survey:
    """The mirror's barriers meeting `bbox` (in `epsg`, the route's CRS), their lines in `epsg`."""
    got = assets.barriers(path, bbox if epsg == assets.EPSG else _bounds(bbox, epsg, assets.EPSG))
    lines: list[shapely.LineString] = [line for _, line in got]
    if epsg != assets.EPSG and lines:
        lines = list(reproject(lines, assets.EPSG, epsg))
    return Survey(barriers=[Barrier(line, kind, source) for (kind, _), line in zip(got, lines)])
