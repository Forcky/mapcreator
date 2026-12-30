"""Openings for the side roads that the ordinary track has none for.

An ordinary track opens the kerb, the footpath and the verge for a side road, with a few metres of its asphalt. Not for each: where
two arms of one street meet the road close together, where one comes in at a flat angle, or where a corner of a larger junction has
no room, there's a kerb and a footpath across it, as nobody drives there. In a game whose side roads are open, a car does.

**Where** (`runs`). Along a side road's middle, wherever something laid that isn't a road lies on it: from the last of the road
before to a little past it. A road that leaves at a flat angle has the footpath under its edge for some way on, and is open as far
as that: bits of it showed in the road as dark wedges (McRobies Road, Tasmania, December 2026).

**What's drawn** (`Opening`). In plan, the side road's strip there with its two corners rounded, as kerbs are (`outline`). Its
heights are a skin stretched over that outline (`skin`): at its rim it's as high as what's there, the road's edge, the footpath, the
ground, so there's no step anywhere round it, and in between it's as even as that allows. It leans up no bank at its side
(`SOFT`). A narrow `hem` goes on from its rim under what's round it: a road's edge isn't quite where the outline has it, and without one
there was a slit a few centimetres wide between the two, as deep as the ground is under the road. What lay there is cut away by whoever
draws it (`cut`)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import shapely
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree

from mapcreator.core.beamng import formats

EVERY_M = 0.25  # how closely a side road's middle is looked at
EDGES = (-0.45, -0.25, 0.25, 0.45)  # and where across it beside that, as parts of its width
APART_M = 3.0  # two things across a road that are no further from each other than this have one opening
PAST_M = 0.6  # it goes on this far past the last
MOST_M = 40.0  # a longer one is a road along a footpath, not across it
ALONG_M = 25.0  # and one goes on no further than this where only the road's edge is on it
ROUND_M = 5.0  # its corners' radius
RIM_M, GRID_M = 0.5, 0.75  # how far apart its points are, round it and inside
BANK_M = 0.25  # what's at its side is a bank where it's this much higher or lower than the roads it joins have it there
SOFT = 0.03  # and its heights follow a bank only so much, against all else round it
STEEP = 0.35  # one that's mostly steeper than this is against a bank, and no way in
OVER_M = 0.03  # and how far over the ground they are at least
CUT_IN_M, FINE_M = 0.1, 0.2  # what's round it goes on this far under its rim, and is cut this finely
HEM_M, UNDER_M = 0.12, 0.015  # and its hem goes on this far past the rim, this far under what's there


@dataclass(eq=False)
class Opening:
    outline: shapely.Polygon  # in plan
    cut: shapely.Geometry  # where what else was laid goes
    pos: np.ndarray
    tri: np.ndarray


def runs(line: np.ndarray, closed: Callable[[np.ndarray], np.ndarray], road: Callable[[np.ndarray], np.ndarray], width: float = 0.0) -> list[tuple[float, float]]:
    """From where to where along a side road's middle something is `closed` to it, in metres: laid there, and no `road`. Out to
    the road before it and after it where that's near, and otherwise as far as it's under any of the road's `width`."""
    whole = shapely.LineString(line)
    at = np.linspace(0, whole.length, max(int(whole.length / EVERY_M), 1) + 1)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(whole, at))
    on_road = road(xy)
    shut = np.flatnonzero(closed(xy) & ~on_road)
    if not len(shut):
        return []
    way = np.gradient(xy, axis=0)
    left = np.column_stack([-way[:, 1], way[:, 0]]) / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    edge = np.any([closed(p) & ~road(p) for p in (xy + left * width * part for part in EDGES)], axis=0)
    out = []

    def on(k: int, step: int) -> float:  # from place `k`, as far as something's under its edges with no gap over PAST_M
        last, far = k, k
        while 0 <= far + step < len(at) and abs(far - last) * EVERY_M <= PAST_M and abs(at[far] - at[k]) < ALONG_M:
            far += step
            last = far if edge[far] else last
        return float(np.clip(at[last] + step * PAST_M, 0.0, whole.length))
    for some in np.split(shut, np.flatnonzero(np.diff(at[shut]) > APART_M) + 1):
        a, b = at[some[0]], at[some[-1]]
        before, after = (at[on_road & near] for near in ((at < a) & (at > a - APART_M), (at > b) & (at < b + APART_M)))
        if 0 < b - a <= MOST_M - 2 * APART_M:
            out.append((float(before.max()) if len(before) else on(some[0], -1), float(after.min()) if len(after) else on(some[-1], 1)))
    return out


def outline(line: np.ndarray, a: float, b: float, width: float, road: shapely.Geometry) -> shapely.Polygon | None:
    """The strip of a side road from `a` to `b` m along it, with round corners where it meets the `road`."""
    middle = shapely.ops.substring(shapely.LineString(line), max(a - width, 0.0), b)
    if middle.geom_type != "LineString":
        return None
    strip = shapely.buffer(middle, width / 2, cap_style="flat", join_style="mitre")
    here = shapely.intersection(road, shapely.buffer(strip, 4 * ROUND_M))
    whole = shapely.buffer(shapely.buffer(shapely.union(here, strip), ROUND_M), -ROUND_M)
    free = shapely.difference(shapely.intersection(whole, shapely.buffer(strip, ROUND_M)), shapely.buffer(here, 0.01))
    parts = [p for p in shapely.get_parts(shapely.simplify(shapely.buffer(shapely.buffer(free, -0.1), 0.1), 0.03)) if p.geom_type == "Polygon"]
    parts = [p for p in parts if p.intersects(middle)]
    return max(parts, key=lambda p: p.area) if parts else None


def skin(shape: shapely.Polygon, height: Callable[[np.ndarray], np.ndarray], floor: Callable[[np.ndarray], np.ndarray],
         goes_on: shapely.Geometry | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Its points and triangles: at the `height` of what's round it along its rim, and stretched between, over the `floor`. Then
    which way is out at each point of the rim, which come first, and the next one along. `goes_on`: the roads past the rim, in
    plan. It follows a bank at its side only close by the rim, so it's as level across as they are, and the floor's to be lowered under it."""
    rim, tips = [], []
    for ring in (shape.exterior, *shape.interiors):
        n = max(int(np.ceil(ring.length / RIM_M)), 3)
        rim.append(shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(n) * ring.length / n)))
        tips.append(np.roll(rim[-1], -1, axis=0) - np.roll(rim[-1], 1, axis=0))
    after = np.concatenate([np.roll(np.arange(len(q)), -1) + sum(len(p) for p in rim[:i]) for i, q in enumerate(rim)])
    rim, tips = np.concatenate(rim), np.concatenate(tips)
    out = np.column_stack([tips[:, 1], -tips[:, 0]]) / np.maximum(np.linalg.norm(tips, axis=1, keepdims=True), 1e-6)
    shapely.prepare(shape)
    out = np.where(shapely.contains_xy(shape, *(rim + 0.05 * out).T)[:, None], -out, out)
    x0, y0, x1, y1 = shape.bounds
    x, y = np.meshgrid(np.arange(x0, x1, GRID_M), np.arange(y0, y1, GRID_M))
    inside = np.column_stack([x.ravel(), y.ravel()])
    inside = inside[shapely.contains_xy(shape, *inside.T) & (shapely.distance(shape.boundary, shapely.points(inside)) > RIM_M * 0.7)]
    xy = np.concatenate([rim, inside])
    tri = Delaunay(xy).simplices
    a, b, c = (xy[tri[:, k]] for k in range(3))
    area = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    tri = np.where(area[:, None] < 0, tri[:, ::-1], tri)
    tri = tri[(np.abs(area) > 1e-4) & shapely.contains_xy(shape, *((a + b + c) / 3).T)]
    n, m = len(xy), len(rim)
    z = np.zeros(n)
    found = np.stack([height(rim + off * out) for off in (0.04, 0.12, 0.0)])
    z[:m] = np.where(np.isfinite(found[0]), found[0], np.where(np.isfinite(found[1]), found[1], found[2]))
    z[:m] = np.where(np.isfinite(z[:m]), z[:m], floor(rim))
    if n > m:
        i, j = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]).T
        near = sparse.coo_matrix((np.ones(2 * len(i)), (np.concatenate([i, j]), np.concatenate([j, i]))), (n, n)).tocsr()
        near.data[:] = 1.0

        def stretched(pull: np.ndarray) -> np.ndarray:  # between the rim's points, each of which it follows so much
            each = sparse.diags(np.append(pull, np.ones(n - m)))
            held = (each @ near @ each).tocsr()
            free = (sparse.diags(np.asarray(held.sum(axis=1)).ravel() + 1e-9) - held).tocsr()[m:]
            return spsolve(free[:, m:].tocsc(), -free[:, :m] @ z[:m])
        z[m:] = stretched(np.ones(m))
        if goes_on is not None and (to := shapely.contains_xy(goes_on, *(rim + 0.3 * out).T)).any():
            level = stretched(np.where(to, 1.0, SOFT))
            bank = ~to & (np.abs(z[:m] - level[cKDTree(inside).query(rim)[1]]) > BANK_M)
            if bank.any():
                z[m:] = stretched(np.where(bank, SOFT, 1.0))
        else:
            z[m:] = np.maximum(z[m:], np.max([floor(xy[m:] + off) for off in GRID_M / 2 * np.array([(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)])], axis=0) + OVER_M)
    return np.column_stack([xy, z]), tri, out, after


def hem(pos: np.ndarray, out: np.ndarray, after: np.ndarray, height: Callable[[np.ndarray], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The points and triangles of a skin's hem: from its rim, the first of its points `pos`, `out` under what's there."""
    m = len(out)
    xy = pos[:m, :2] + HEM_M * out
    there = height(xy)
    z = np.where(np.isfinite(there), np.minimum(there, pos[:m, 2]), pos[:m, 2]) - UNDER_M
    i, k = np.arange(m), len(pos)
    tri = np.concatenate([np.column_stack([i, k + i, after]), np.column_stack([after, k + i, k + after])])
    whole = np.concatenate([pos, np.column_stack([xy, z])])
    a, b, c = (whole[tri[:, j], :2] for j in range(3))
    down = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0] < 0
    return whole[k:], np.where(down[:, None], tri[:, ::-1], tri)


def opening(shape: shapely.Polygon, road: shapely.Geometry, height: Callable, floor: Callable, ways: shapely.Geometry | None = None) -> Opening | None:
    """What's drawn in an outline beside the `road`. `height` is of whatever is there now, and `floor` of the ground. `ways`: the side
    roads that it's for, in plan."""
    pos, tri, out, after = skin(shape, height, floor, None if ways is None else shapely.union(road, ways))
    if not len(tri):
        return None
    up = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    if up[np.hypot(up[:, 0], up[:, 1]) > STEEP * up[:, 2], 2].sum() > up[:, 2].sum() / 2:
        return None
    beside = shapely.intersection(road, shapely.buffer(shape, 1.0))
    cut = shapely.intersection(shapely.buffer(shapely.union(shapely.buffer(shape, 0.02), beside), -CUT_IN_M - 0.02), shapely.buffer(shape, 0.3))
    more, edge = hem(pos, out, after, height)
    return Opening(shape, cut, np.concatenate([pos, more]), np.concatenate([tri, edge]))


def standing_clear(part: formats.Part, away: shapely.Geometry) -> formats.Part | None:
    """What of a mesh of separate things, such as signs, doesn't stand `away` in plan."""
    if not shapely.intersects(away, shapely.box(*part.pos[:, :2].min(axis=0), *part.pos[:, :2].max(axis=0))):
        return part
    _, point = np.unique(np.round(part.pos, 3), axis=0, return_inverse=True)
    tri = point.ravel()[part.tri]
    n = int(point.max()) + 1
    i, j = tri[:, [0, 1]].ravel(), tri[:, [1, 2]].ravel()
    _, thing = connected_components(sparse.coo_matrix((np.ones(len(i)), (i, j)), (n, n)), directed=False)
    of = thing[point.ravel()]  # which one each corner is of
    order = np.lexsort((part.pos[:, 2], of))
    foot = order[np.unique(of[order], return_index=True)[1]]
    gone = np.zeros(int(of.max()) + 1, bool)
    gone[of[foot]] = shapely.contains_xy(away, *part.pos[foot, :2].T)
    keep = ~gone[of[part.tri[:, 0]]]
    if not keep.any():
        return None
    used, tri = np.unique(part.tri[keep], return_inverse=True)
    return formats.Part(part.material, part.pos[used], part.nrm[used], part.uv[used], tri.reshape(-1, 3))
