"""A closed road line whose corners are at least a given radius.

A map draws two streets meeting as two lines that cross, and a lap that turns from one into the other has a corner with
hardly any radius. A race track laid over them uses the whole junction. Each corner is rounded towards its inside, as an
arc that leaves the line and joins it again, and everywhere else the line is as it was."""

from __future__ import annotations

import numpy as np
import shapely

ARC_SEGMENTS = 16  # to a quarter turn
ON_LINE_M = 0.01


def corners(xy: np.ndarray, radius_m: float) -> tuple[np.ndarray, np.ndarray]:
    """The closed line `xy` (its last point its first) with no corner tighter than `radius_m`, starting where it did and
    going the same way round, and for each of its segments which segment of `xy` it came from. A line that crosses itself,
    or falls apart when it's rounded, comes back as it was."""
    xy = np.asarray(xy, dtype=float)
    same = xy.copy(), np.arange(len(xy) - 1)
    ring = shapely.Polygon(xy)
    if not ring.is_valid or radius_m <= 0:
        return same
    r = float(radius_m)
    for d in (-r, r):  # the corners that turn one way, then those that turn the other
        ring = ring.buffer(d, quad_segs=ARC_SEGMENTS).buffer(-d, quad_segs=ARC_SEGMENTS)
    if ring.geom_type != "Polygon" or ring.is_empty or len(ring.interiors):
        return same
    old = shapely.LineString(xy)
    line = shapely.LineString(shapely.geometry.polygon.orient(ring, 1.0 if shapely.is_ccw(old) else -1.0).exterior)
    # What the rounding left alone keeps its own points; the ring starts at the point nearest the old start.
    p = shapely.get_coordinates(shapely.simplify(line, ON_LINE_M))[:-1]
    s = shapely.line_locate_point(line, shapely.Point(xy[0]))
    start = shapely.get_coordinates(shapely.line_interpolate_point(line, s))[0]
    at = shapely.line_locate_point(line, shapely.points(p))
    k = int(np.searchsorted(at, s + 1e-6))
    ahead = np.vstack([p[k:], p[:k]])
    ahead = ahead[(np.hypot(*(ahead - start).T) > ON_LINE_M)]
    out = np.vstack([start, ahead, start])
    mid = (out[:-1] + out[1:]) / 2
    pieces = shapely.linestrings(np.stack([xy[:-1], xy[1:]], axis=1))
    seg = shapely.STRtree(pieces).nearest(shapely.points(mid))
    return out, np.asarray(seg)
