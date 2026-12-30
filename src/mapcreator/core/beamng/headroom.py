"""Room for a car on the bridges of a level's side roads, past what else is there.

An ordinary track closes its side roads a few metres in, so nobody drives along a motorway's other carriageway, or down its ramps.
Here a car does. Each deck's height comes from its own two banks and its width from its own lanes (`side_bridges`), and neither
knows of what's beside it. In Brisbane (December 2026) cars were wrecked for that.

- **Two decks side by side** (`apart`), a motorway's two carriageways, say. The map's lines can be nearer to each other than their
  usual lanes are wide, and then each had the other's barrier in its outer lane, for a kilometre on the Story Bridge. They're as
  wide as there's room for.
- **A ramp** (`level_with`) is as high as the road that it leaves, until it's clear of its lanes. It fell away from the first metre,
  and the motorway's edge stood in its lane as a wall. One with no length for that is off the traffic's map.
- **A footbridge over the route** (`raised`) clears the route, and no more. A deck beside the route can be higher, and the footbridge hung
  a metre over it. It's lifted clear of that too, and falls to where it was at a ramp's grade.
- **A building under a deck** (`lowered`) whose storeys aren't mapped has the usual ones, and a shed stood up through the asphalt. It's as
  high as the room under there, or isn't there where that's too low for one."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import shapely
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from mapcreator.core.beamng import side_bridges
from mapcreator.core.beamng.side_bridges import BESIDE_M, DEPTH_M, EASE_M, LIFT_M, STEEPEST, WEDGED_M, Bridge

BARRIER_M = side_bridges.decks.style.PARAPET_W
ALONG = 0.94  # two roads run side by side where their headings are within 20 degrees
LEVEL_M = 3.8  # and stand no further apart than this in height: with more, a car has room on one under the other's edge
SIDE_BY_SIDE_M = 20.0  # for at least so far
LEAST_APART = 0.7  # nearer than this part of the room they need, and with its middle on the other's lanes, one leaves the other
LANE_M = 2.6  # no lane gets narrower than this
SHARES = 4  # how often two that lack room are looked at again, for what one couldn't give
FORK_M, LEAVES_M = 1.0, 0.4  # one that ends this near another's middle, and this near its height, leaves it there: two that end
# at one point each go on a little past it, their own way
LEAST_FORK_M = 8.0
LEDGE_M = 0.3  # a car doesn't get up more than this
ASLANT_M = 1.5  # a road's edge is no further than this over its middle or under it
OVER_SEAL_M = 0.02  # a ramp lies this far under the road that it leaves: in one plane the two flickered
GRADES = (0.05, 0.07, 0.09, 0.12, STEEPEST, 0.2, 0.25)  # how steep it gets from there on, the least of these that does
RAISED_GRADE = 1 / 8  # a footbridge's steepest ramp (`core.rail_and_paths.RAMP_MAX`)
CLEAR_M = 4.6
UNDER = 0.5  # a building with more of it under decks than this is under them, however high it's said to be
PARTLY, POKES_M = 0.2, 10.0  # and so is one with this much, but not if it's so far over the deck: a tower beside it
ROOF_M, LEAST_ROOM_M = 0.3, 2.2  # a roof is this far under the deck, and a building at least so high
UNDER_M = 1.6  # with less room than this no car goes under a deck, so it may be lower
EAVES_M = 0.8  # how far a roof reaches past the walls


@dataclass(eq=False)
class Road:
    """Another road at the height of a deck: its middle, how high it is there, half its lanes, and how far out its barrier reaches.
    `near`: how near its middle the end of one lies that leaves it. `surface`: how high its asphalt is at points in plan, NaN off it.
    `less`: how much narrower than that half it is at each point."""
    line: np.ndarray
    top: np.ndarray
    half: float
    edge: float
    near: float = FORK_M
    surface: Callable[[np.ndarray], np.ndarray] | None = None
    less: np.ndarray | None = None

    def __post_init__(self):
        self.s = side_bridges._along(self.line)
        self.on = shapely.LineString(self.line)

    @classmethod
    def of(cls, b: Bridge) -> Road:
        return cls(b.line, b.top, b.width / 2, b.width / 2 + BESIDE_M + BARRIER_M)

    def beside(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How far its middle is from points in plan, how high it is there, and whether it's beside them, and not before its start or
        past its end."""
        at = shapely.points(xy)
        s = shapely.line_locate_point(self.on, at)
        return shapely.distance(self.on, at), np.interp(s, self.s, self.top), (s > 0.01) & (s < self.s[-1] - 0.01)

    def lanes(self, xy: np.ndarray) -> np.ndarray:
        """Half its lanes beside points in plan."""
        return self.half - (np.interp(shapely.line_locate_point(self.on, shapely.points(xy)), self.s, self.less) if self.less is not None else np.zeros(len(xy)))

    def under(self, b: Bridge, z: np.ndarray) -> np.ndarray:
        """How high a deck may be on its lanes, whose middle is as high as `z`: under all of them where they lie aslant."""
        if self.surface is None:
            return z
        way = np.gradient(b.line, axis=0)
        left = np.column_stack([-way[:, 1], way[:, 0]]) / np.maximum(np.hypot(*way.T), 1e-9)[:, None] * b.width / 2
        low = np.array([self.surface(b.line + side * left) for side in (-1, 0, 1)])
        low = np.fmin.reduce(np.where(np.abs(low - z) < ASLANT_M, low, np.nan))  # and not on a road under its bridge
        known = np.isfinite(low)
        return z + np.interp(b.s, b.s[known], (low - z)[known]) if known.any() else z

    def heading(self, xy: np.ndarray) -> np.ndarray:
        way = np.gradient(self.line, axis=0)
        k = np.clip(np.searchsorted(self.s, shapely.line_locate_point(self.on, shapely.points(xy))), 0, len(way) - 1)
        return way[k] / np.maximum(np.hypot(*way[k].T), 1e-9)[:, None]


def apart(found: Sequence[Bridge], routes: Sequence[Road], lanes: Callable[[Bridge], int]) -> list[Bridge]:
    """The bridges, those that run beside another or beside a route's own no wider than there's room for. Each of two gives as much, and
    one goes on where the other's lanes can't be any narrower."""
    out, pairs = _narrower(found, routes, lanes)
    for _ in range(SHARES):
        before = out
        out, pairs = _narrower(before, routes, lanes, pairs)
        if all(a is b for a, b in zip(out, before)):
            break
    return out


def _narrower(found: Sequence[Bridge], routes: Sequence[Road], lanes: Callable[[Bridge], int],
              pairs: set[tuple[int, int]] | None = None) -> tuple[list[Bridge], set[tuple[int, int]]]:
    """The bridges, each narrower by as much as it and the next are too wide by, which is half on each side, and which of them lie beside
    which: of the `pairs`, if they're known."""
    roads, out, some = [Road.of(b) for b in found], [], set()
    for k, b in enumerate(found):
        less, mine = 0.0, roads[k].heading(b.line)
        for i, other in (*((i, r) for i, r in enumerate(roads) if i != k), *((-1 - i, r) for i, r in enumerate(routes))):
            if pairs is not None and (k, i) not in pairs:
                continue
            its, past = i < 0, other.edge - other.half if i < 0 else BESIDE_M + BARRIER_M
            if not shapely.dwithin(roads[k].on, other.on, b.width / 2 + other.half + past):
                continue
            half = other.lanes(b.line)
            need = b.width / 2 + half + past
            off, z, there = other.beside(b.line)
            near = there & (off < need) & (np.abs(z - b.top) < LEVEL_M)
            beside = near & (np.abs((other.heading(b.line) * mine).sum(axis=1)) > ALONG)
            if beside.sum() * b.s[-1] / (len(b.s) - 1) >= SIDE_BY_SIDE_M and (off > np.minimum(LEAST_APART * need, half))[near].all():
                less = max(less, float((need - off)[near].max()) * (2 if its else 1))
                some.add((k, i))
        width = max(b.width - less, min(LANE_M * lanes(b), b.width))
        out.append(replace(b, width=width) if width < b.width else b)
    return out, some


def _eased(b: Bridge, on: np.ndarray, z: np.ndarray, clear: Callable[[np.ndarray], bool]) -> np.ndarray | None:
    """The deck's heights where it's held at `z` at its points `on`, and from there on as steep as it takes to come back to its own.
    None where that's too steep, or too low for the ground or for what it crosses."""
    held, ends = np.flatnonzero(on), [e for e in (0, len(b.s) - 1) if not on[e]]
    off = np.abs(b.s[:, None] - b.s[held])
    steep = np.append(np.abs(np.diff(b.top)) / np.diff(b.s), 0)
    for grade in GRADES:
        low, high = (z[held] - grade * off).max(axis=1), (z[held] + grade * off).min(axis=1)
        top = np.where(on, z, np.clip(b.top, low, np.maximum(low, high)))
        if (low > high + 0.01)[~on].any() or any(abs(top[e] - b.top[e]) > 0.01 for e in ends):
            continue
        wide = max(round(EASE_M / 2 / (b.s[-1] / (len(b.s) - 1))), 1)
        moved = ndimage.binary_dilation(np.abs(top - b.top) > 0.01, iterations=wide)
        inner = ndimage.binary_erosion(on, iterations=wide, border_value=1)  # on the other's lanes it's as high as they are
        eased = ndimage.uniform_filter1d(top, 2 * (wide // 2) + 1, mode="nearest")
        eased[ends] = top[ends]
        least = np.minimum(b.floor + LIFT_M, b.top)
        top = np.where(moved & ~inner, np.where(on, eased, np.maximum(eased, np.minimum(top, least))), top)  # no lower than it was for the curve
        if (top < least - 0.02)[~on].any() or (np.abs(np.diff(top)) / np.diff(b.s) > np.maximum(max(STEEPEST, grade), steep[:-1]) + 0.01).any():
            continue
        if clear(top):
            return top
    return None


def level_with(found: Sequence[Bridge], routes: Sequence[Road], crossed: Callable[[Bridge], Sequence[tuple[float, float, float]]]) -> tuple[list[Bridge], shapely.Geometry, set[int]]:
    """The bridges, each as high as the wider road that it leaves for as long as it's on that one's lanes. `crossed`: the roads over
    and under one, as how far along it, how far to each side of there, and how high. Then where the routes' own barriers are in the way of
    one, and the ways on those that fall or rise too soon for it: they go on into the side of the other."""
    out, done, through, shut = list(found), [], [], set()
    for k in sorted(range(len(found)), key=lambda k: (-found[k].width, -found[k].s[-1])):
        b = found[k]
        on, z, beside = np.zeros(len(b.s), bool), b.top.copy(), []
        for other in (*routes, *done):
            if not shapely.dwithin(other.on, shapely.MultiPoint(b.line[[0, -1]]), other.near):
                continue
            off, its, there = other.beside(b.line)
            low = None
            for end, way in ((0, slice(None)), (-1, slice(None, None, -1))):
                if off[end] > other.near or abs(its[end] - b.top[end]) > LEAVES_M:
                    continue
                near = (there & (off < b.width / 2 + other.lanes(b.line) + BESIDE_M))[way]
                near[:3] |= near[3]
                n = len(near) - 1 if near.all() else int(near.argmin())  # its other end stays where it is
                if abs(b.s[way][n] - b.s[end]) < LEAST_FORK_M and not near.all():
                    continue
                run = np.zeros(len(near), bool)
                run[:n] = True
                run = run[way] & ~on
                on |= run
                low = other.under(b, its) if low is None else low
                z[run] = low[run] - OVER_SEAL_M
                z[end] = min(b.top[end], low[end] - OVER_SEAL_M)  # as wide as a ramp is, the road's middle is over its sides
                beside.append((other, run))
        if on.any():
            def clear(top: np.ndarray, was: Bridge = b) -> bool:
                for s, half, road in crossed(was):
                    over = np.abs(was.s - s) < half
                    if over.any():
                        room = [float(t[over].min()) - DEPTH_M - road if was.top[over].min() > road else road - DEPTH_M - float(t[over].max()) for t in (was.top, top)]
                        if room[1] < min(room[0], WEDGED_M) - 0.05 and room[0] > UNDER_M:
                            return False
                return True
            if (top := _eased(b, on, z, clear)) is not None:
                beside = [(other, shapely.buffer(shapely.LineString(b.line[run]), b.width / 2 + BESIDE_M + BARRIER_M)) for other, run in beside if run.sum() > 1]
                through += [lanes for other, lanes in beside if other in routes]
                theirs = [shapely.buffer(other.on, other.half + side_bridges.OFF_LANES_M) for other, _ in beside if other not in routes]
                b = replace(b, top=top, gap=np.maximum(b.gap + top - b.top, 0), open_to=shapely.union_all([b.open_to, *theirs]))
                for i, one in enumerate(out):  # nor has the other a barrier across the ramp
                    if across := [lanes for other, lanes in beside if one.line is other.line]:
                        out[i] = replace(one, open_to=shapely.union_all([one.open_to, *across]))
            else:
                if np.abs(b.top - z)[on].max() > LEDGE_M and b.s[-1] >= LEAST_FORK_M:  # a shorter one may stay as it is
                    shut |= set(b.ways)
                # But none lies across the route's lanes, nor across another's if there's still room under it: at their edge it has a step.
                flat = np.where(on, np.minimum(b.top, z), b.top)
                if not clear(flat):
                    flat = np.where(np.any([~on & on, *(run for other, run in beside if other in routes)], axis=0), flat, b.top)
                if (b.top - flat).max() > LEDGE_M:
                    b = replace(b, top=flat)
        out[k] = b
        done.append(Road.of(b))
    return out, shapely.union_all(through), shut


def raised(soffit: np.ndarray, found: Sequence[Bridge]) -> Callable[[np.ndarray], np.ndarray] | None:
    """How much higher a footbridge has to be at points in plan, to clear the lanes of the side roads' bridges under it, or None
    where it does. `soffit`: the triangles of its underside."""
    plan = shapely.polygons(soffit[:, :, :2])
    whole, needs = shapely.box(*soffit[:, :, :2].min(axis=(0, 1)), *soffit[:, :, :2].max(axis=(0, 1))), []
    for b in found:
        lanes = shapely.buffer(shapely.LineString(b.line), b.width / 2, cap_style="flat")
        if not shapely.intersects(whole, lanes):
            continue
        over = shapely.intersection(plan, lanes)
        at, of = shapely.get_coordinates(over, return_index=True)
        if not len(at):
            continue
        a, u, v = soffit[of, 0], soffit[of, 1] - soffit[of, 0], soffit[of, 2] - soffit[of, 0]
        n = np.cross(u, v)
        flat = np.abs(n[:, 2]) > 1e-6
        at, of = at[flat], of[flat]
        z = a[flat, 2] - ((at - a[flat, :2]) * n[flat, :2]).sum(axis=1) / n[flat, 2]
        s = shapely.line_locate_point(shapely.LineString(b.line), shapely.points(at))
        room = z - np.interp(s, b.s, b.top)
        if len(room) and 0 < room.min() + DEPTH_M and room.min() < CLEAR_M:
            needs.append((CLEAR_M - float(room.min()), shapely.union_all(over)))
    if not needs:
        return None

    def up(xy: np.ndarray) -> np.ndarray:
        points = shapely.points(xy)
        return np.max([np.maximum(more - RAISED_GRADE * shapely.distance(shape, points), 0) for more, shape in needs], axis=0)
    return up


def lift(pos: np.ndarray, soffit: np.ndarray, up: Callable[[np.ndarray], np.ndarray], ground: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """How much higher each corner of a footbridge is: its deck as a whole, and its columns and stairs from the ground up."""
    corners = soffit.reshape(-1, 3)
    under = corners[cKDTree(corners[:, :2]).query(pos[:, :2])[1], 2]
    low = ground(pos[:, :2])
    part = np.clip((pos[:, 2] - low) / np.maximum(under - 0.05 - low, 0.5), 0, 1)
    return part * up(pos[:, :2])


def lowered(walls: np.ndarray, roofs: np.ndarray, found: Sequence[Bridge], routes: Sequence[Road] = ()) -> list[tuple[shapely.Geometry, float, float, float]]:
    """The buildings under the bridges that stand up through them, by the triangles of their `walls` and `roofs`. For each its outline, how
    high its foot is, its top, and how high that may be: no higher than its foot where there's no room for it."""
    if not len(walls) or not found:
        return []
    plan = np.array([shapely.buffer(shapely.LineString(b.line), Road.of(b).edge, cap_style="flat") for b in found], object)
    every = shapely.union_all([*plan, *(shapely.buffer(r.on, r.edge) for r in routes)])
    shapely.prepare(every)
    _, corner = np.unique(np.round(walls[:, :, :2].reshape(-1, 2) * 50).astype(int), axis=0, return_inverse=True)
    corner = corner.reshape(-1, 3)
    n = int(corner.max()) + 1
    _, building = connected_components(coo_matrix((np.ones(2 * len(corner)), (corner[:, :2].T.ravel(), corner[:, 1:].T.ravel())), (n, n)), directed=False)
    of, out = building[corner[:, 0]], []
    near = shapely.intersects(every, shapely.linestrings(walls[:, [0, 1, 2, 0], :2]))
    high = roofs[:, :, 2].max(axis=1) if len(roofs) else np.zeros(0)
    middle = roofs[:, :, :2].mean(axis=1) if len(roofs) else np.zeros((0, 2))
    for one in np.unique(of[near]):
        its = walls[of == one]
        shape = _outline(its)
        foot, top = float(its[:, :, 2].min()), float(its[:, :, 2].max())
        mine = shapely.contains_xy(shapely.buffer(shape, EAVES_M), *middle.T)
        top = max(top, float(high[mine].max(initial=top)))
        least = math.inf
        for b, deck in zip(found, plan):
            if shapely.intersects(deck, shape) and (at := shapely.get_coordinates(shapely.intersection(deck, shape))).size:
                z = np.interp(shapely.line_locate_point(shapely.LineString(b.line), shapely.points(at)), b.s, b.top)
                least = min(least, float(z.min())) if z.min() > foot else least
        part = shapely.intersection(every, shape).area / max(shape.area, 1e-9)
        if least - DEPTH_M - ROOF_M < top and least < math.inf and (part > UNDER or part > PARTLY and top < least + POKES_M):
            out.append((shape, foot, top, least - DEPTH_M - ROOF_M))
    return out


def _outline(walls: np.ndarray) -> shapely.Geometry:
    """A building's outline, by the triangles of its walls. One with a wing round a yard isn't all that's between the two."""
    ends = np.round(walls[:, [[0, 1], [1, 2], [2, 0]], :2].reshape(-1, 2, 2), 2)
    ends = np.unique(np.sort(ends.view(complex)[..., 0], axis=1), axis=0)
    ends = ends[np.abs(ends[:, 0] - ends[:, 1]) > 0.01]
    whole = shapely.convex_hull(shapely.multipoints(np.column_stack([ends.real.ravel(), ends.imag.ravel()])))
    lines = shapely.union_all(shapely.linestrings(np.stack([ends.real, ends.imag], axis=-1)))
    shape = shapely.union_all(shapely.get_parts(shapely.polygonize(shapely.get_parts(lines))))
    return shape if shape.area > whole.area / 5 else whole


def under(pos: np.ndarray, tri: np.ndarray, low: Sequence[tuple[shapely.Geometry, float, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """The heights of a mesh's corners, and which of its triangles are left, with the buildings `low` no higher than they may be."""
    z, keep = pos[:, 2].copy(), np.ones(len(tri), bool)
    for shape, foot, top, most in low:
        mine = shapely.contains_xy(shapely.buffer(shape, EAVES_M), *pos[:, :2].T)
        its = mine[tri].all(axis=1)
        if most - foot < LEAST_ROOM_M:
            keep &= ~its
        else:
            k = np.unique(tri[its])
            z[k] = foot + (pos[k, 2] - foot) * min((most - foot) / (top - foot), 1.0)
    return z, keep
