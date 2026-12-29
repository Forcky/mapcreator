"""Where the roads of one track meet, by their lines alone: the page's preview (`service.joined`) and the build
(`pipeline.network`) both ask, so a road the page takes is one the build does."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence

import numpy as np
import shapely
from shapely import ops

ON_ROAD_M = 1.5  # a road this near another's line runs along it: both are lines of the same map
NEAR_END_M = 60.0  # an end is moved this far at most to a junction, besides what runs along an earlier road
JOINT_ROOM_M = 40.0  # past this from a joint, two roads must be APART_M from each other
APART_M = 3.0


def leaves(xy: np.ndarray, roads: Sequence[np.ndarray]) -> float:
    """How far along the line `xy` it leaves `roads` for good, where it starts by running along them: 0 where it
    doesn't, and its whole length where it never leaves. It may be off them for NEAR_END_M in all before that."""
    line = shapely.LineString(xy)
    along = line.intersection(shapely.MultiLineString(list(roads)).buffer(ON_ROAD_M))
    spans = sorted(_span(line, g) for g in getattr(along, "geoms", [along]) if g.length > 0)
    left = off = 0.0
    for a, b in spans:
        off += max(a - left, 0.0)
        if off > NEAR_END_M or (b >= line.length - ON_ROAD_M and a > ON_ROAD_M):
            break  # the last: it ends on them, too
        left = max(left, b)
    return left


def _span(line: shapely.LineString, part: shapely.LineString) -> tuple[float, float]:
    a, b = (line.project(shapely.Point(p)) for p in (part.coords[0], part.coords[-1]))
    return min(a, b), max(a, b)


def meets(xy: np.ndarray, joined: Collection[str], roads: Sequence[np.ndarray]) -> tuple[int, tuple[float, float], str | None] | None:
    """Where the line `xy` first comes within APART_M of one of `roads` other than where it's joined to them (`joined`:
    "start", "finish"): which road, the spot, and which of its ends that's at, or None for part way along. Roads that
    cross are cut along the line between them, and nothing joins their surfaces there."""
    line = shapely.LineString(xy)
    a = JOINT_ROOM_M if "start" in joined else 0.0
    b = line.length - (JOINT_ROOM_M if "finish" in joined else 0.0)
    if b <= a:
        return None
    rest = ops.substring(line, a, b)
    best = None
    for k, other in enumerate(roads):
        near = rest.intersection(shapely.LineString(other).buffer(APART_M))
        for part in getattr(near, "geoms", [near]):
            if not part.is_empty:
                at = rest.project(shapely.Point(part.coords[0]))
                if best is None or at < best[0]:
                    best = at, k, part.interpolate(0.5, normalized=True) if part.length else part
    if best is None:
        return None
    _, k, p = best
    spot = (float(p.x), float(p.y))
    end = next((end for end, i in (("start", 0), ("finish", -1))
                if end not in joined and math.dist(spot, xy[i]) <= ON_ROAD_M + APART_M), None)
    return k, spot, end
