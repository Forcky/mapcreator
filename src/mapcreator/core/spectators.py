"""Spectators beside a rally stage: small groups of made-up people behind a strand of tape.

They're invented. No data says where anyone stands, so a track with them says so in its ATTRIBUTION.txt. The figures are
drawn here from simple shapes, with no faces and no lettering: nobody real is depicted.

**Where a group may stand** follows what's published on rally spectator safety, applied to every layout the track has,
since the groups are the same in each:
- **Never outside a bend.** "The outside of a bend is always considered as a prohibited area for spectators" (FIA Rally
  Safety Guidelines 2021, "90 degree bends"). A car that leaves the road carries straight on, so from every place on the
  road the ground along its line of travel is kept clear for `RUN_OFF_M`, to `RUN_OFF_SIDE_M` past the road's
  half-width (`run_off`). That covers a T-junction's straight-on position too, which guidance keeps clear for 100 m
  (STPR's Spectating Guidelines, https://www.stpr.org/spectators/). The guidelines allow a taped place on top of a
  steep 3 m bank outside a bend; we don't use it.
- **Not after a crest** a car could jump at, for 100 m (STPR: "the 100 m area after the jump must be sterile").
- **Not from the flying finish to the stop line**, which "needs to be protected and free from spectators" (FIA Rally
  Safety Delegates' guidelines), nor before the start, where the cars queue. With both directions built, each one's
  run-off is the other's start, so neither end has any.
- **Back from the road:** `SET_BACK_M` from the route's edge, or `SET_BACK_BANK_M` on ground `BANK_M` or more above it,
  and never on ground more than `BELOW_M` below it. The guidelines give no one figure; these are our choice.
- **Away from everything built or marked:** side roads' mouths by `MOUTH_CLEAR_M` (STPR: 15 m from the stage's edge at a
  side road behind it), bridges, tunnels, kerbed streets, buildings, water, trees, and the lines drivers see
  the stage boards and the tape across tracks along.

**Where they gather**, in this order (`KINDS`): the last stretch before a finish, the first after a start, near side
roads (which is how people walk in), and inside bends within `ACCESS_M` of a side road. Each group needs a clear view:
a driver must be able to see it past the trees and banks from `VIEW_MIN` places or more on the way to it.

**No collision:** cars pass through them, as they do the stage boards. **Drawing:** one mesh a group, with a `lodOut` of
`LOD_OUT_M` that the game didn't act on. A driver is seldom near more than one or two groups.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from mapcreator.core.layout import RoadModel
from mapcreator.core.scene import Z_SIGN, LocalFrame, Material, Mesh

FORMAT_VERSION = 1

# -- where ------------------------------------------------------------------------------------------------------------
KINDS = ("finish", "start", "junction", "bend")
SIZE = {"finish": (5, 9), "start": (4, 8), "junction": (3, 7), "bend": (2, 5)}  # people in a group: our choice
RUN_OFF_M = 100.0
RUN_OFF_SIDE_M = 3.0
CREST_M = 100.0
CREST_G = 0.5  # a crest that takes this much of a car's weight off its wheels
CORNER_ACCEL = 8.0  # m/s2, and MAX_SPEED: a rally car's likely speed at a place, for the crests alone
MAX_SPEED = 36.0
FINISH_BEFORE_M = 30.0  # none within this before the flying finish, nor from there on
START_AFTER_M = 10.0
SET_BACK_M = 10.0
SET_BACK_BANK_M = 6.0
BANK_M = 1.5
BELOW_M = 0.5
SURFACE_CLEAR_M = 4.5  # from any other drivable surface: a side road's stub, a crossing road
MOUTH_CLEAR_M = 15.0
TRUNK_CLEAR_M = 1.0
BUSH_CLEAR_M = 0.3  # from a bush's spread (`core.shrubs`), and from a tree's branches below HEAD_M
HEAD_M = 2.1
BUSH_HIDES_M = 1.2  # a bush this tall hides who's behind it; a lower one doesn't
STANDING_CLEAR_M = 1.5  # from anything else built
SIGHT_CLEAR_M = 1.5
SLOPE_MAX = 0.35
WATER_CLEAR_M = 3.0

FINISH_WINDOW_M = (30.0, 300.0)  # before the finish gate
START_WINDOW_M = (10.0, 250.0)  # after the start gate
JUNCTION_WINDOW_M = 90.0  # from the end of a side road's mouth
BEND_RADIUS_M = 150.0
BEND_WINDOW_M = 15.0  # along the road, either side of the bend's tightest place
ACCESS_M = 600.0
SPACING_M = 250.0  # between groups along the road
MAX_GROUPS = 60  # on the longest stage

VIEW_BACK_M = (25.0, 45.0, 70.0)  # a driver's places before the group, in each layout
VIEW_MIN = 2
VIEW_TRUNK_M = 0.4  # a trunk this near the line of sight hides them
VIEW_CROWN_BELOW_M = 8.0  # a tree shorter than this hides them with its crown, VIEW_CROWN_PER_M of its height across
VIEW_CROWN_PER_M = 0.2
VIEW_GROUND_M = 30.0  # the last stretch before them is looked at for a bank or a batter's edge in the way
EYE_M = 1.1  # a driver's eye above the road
CHEST_M = 1.2  # what they must see of someone, above the ground they stand on

STEP_M = 5.0
OFFSETS_M = (SET_BACK_BANK_M, 8.0, SET_BACK_M, 12.0, 15.0)
ABREAST_M = 0.85
ROW_M = 1.0
TAPE_AHEAD_M = 1.0  # the tape stands this far in front of the front row

LOD_OUT_M = 400.0  # CSP still draws them past it (seen at 420 m in game)
MESH_PREFIX = "SPECTATORS"  # SPECTATORS_k, one a group
MATERIAL = "spectators"
TEXTURE = "spectators"
KN5_PROPERTIES = {"ksAmbient": 0.4, "ksDiffuse": 0.6, "ksSpecular": 0.0, "ksSpecularEXP": 10.0}
NIGHT_DIFFUSE = 0.35  # as the closures' plain material, which the headlights washed out at 0.6


@dataclass
class Group:
    kind: str
    d_m: float  # along the first layout's road
    side: str  # "L", "R" of it
    offset_m: float  # from the road's edge to the front row
    people: np.ndarray  # (n, 3): easting, northing, ground height
    facing: np.ndarray  # (n,) headings, radians (east = 0, CCW)
    tape: np.ndarray  # (k, 3): its stakes' feet
    seed: int
    views: int

    def record(self) -> dict:
        e, n = self.people[:, :2].mean(axis=0)
        return {"kind": self.kind, "d_m": round(self.d_m, 1), "side": self.side, "offset_m": round(self.offset_m, 1),
                "people": len(self.people), "views": self.views, "e": round(float(e), 1), "n": round(float(n), 1)}


@dataclass
class Surroundings:
    """What a group keeps clear of, in region metres."""

    mouths: Sequence[tuple[float, float]] = ()  # side roads', along the first layout
    keep_off: Sequence[tuple[float, float]] = ()  # stretches with none beside them (bridges, tunnels, kerbs, rings ...)
    access: Sequence[float] = ()  # where people can walk in: side roads and tracks, along the first layout
    standing: list = field(default_factory=list)  # shapes built beside the road (`footprints`)
    drivable: list = field(default_factory=list)  # every drivable surface's triangles but the route's own terrain
    water: list = field(default_factory=list)
    sight: Sequence[shapely.Geometry] = ()  # lines to keep open
    trunks: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    tree_height: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bushes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # each one's place, spread and height
    branches: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # trees' places, and how far branches reach
    #                                                                         from the trunk below HEAD_M


# =====================================================================================================================
# Where
# =====================================================================================================================

def _backwards(road: RoadModel, first: RoadModel) -> bool:
    """Whether `road` is the first layout's the other way round."""
    return road is not first and np.hypot(road.e[0] - first.e[0], road.n[0] - first.n[0]) > 1e-3


def _pose(road: RoadModel, d: float) -> tuple[np.ndarray, float, int]:
    """The road's middle `d` along it, its height there, and the nearest station (`RoadModel.at` works through the whole
    road each time, too slow for thousands of places)."""
    k = int(np.clip(np.searchsorted(road.d, d), 1, len(road.d) - 1))
    t = float(np.clip((d - road.d[k - 1]) / (road.d[k] - road.d[k - 1]), 0.0, 1.0))
    a, b = k - 1, k
    return (np.array([road.e[a] + t * (road.e[b] - road.e[a]), road.n[a] + t * (road.n[b] - road.n[a])]),
            float(road.z[a] + t * (road.z[b] - road.z[a])), b if t > 0.5 else a)


def run_off(roads: Sequence[RoadModel], step_m: float = STEP_M) -> tuple[shapely.STRtree, np.ndarray]:
    """The line a car leaving the road carries on along, `RUN_OFF_M` from every `step_m` of each layout, and how wide
    each is kept clear either side of it."""
    lines, wide = [], []
    for road in roads:
        d = np.arange(0.0, road.length, step_m)
        e, n = np.interp(d, road.d, road.e), np.interp(d, road.d, road.n)
        h = np.interp(d, road.d, np.unwrap(road.heading))
        a = np.column_stack([e, n])
        b = a + RUN_OFF_M * np.column_stack([np.cos(h), np.sin(h)])
        lines.append(shapely.linestrings(np.stack([a, b], axis=1)))
        wide.append(np.maximum(np.interp(d, road.d, road.half_left), np.interp(d, road.d, road.half_right))
                    + RUN_OFF_SIDE_M)
    return shapely.STRtree(np.concatenate(lines)), np.concatenate(wide)


def in_run_off(zone: tuple[shapely.STRtree, np.ndarray], xy: np.ndarray) -> np.ndarray:
    tree, wide = zone
    out = np.zeros(len(xy), bool)
    if len(xy):
        i, j = tree.query(shapely.points(xy), predicate="dwithin", distance=float(wide.max()))
        near = shapely.distance(shapely.points(xy[i]), tree.geometries[j]) < wide[j]
        out[i[near]] = True
    return out


def crests(road: RoadModel) -> np.ndarray:
    """Distances along `road` where a car at a rally car's likely speed loses `CREST_G` of its weight over a crest."""
    step = float(road.d[1] - road.d[0])
    w = max(int(round(5.0 / step)), 1)
    pad = np.pad(np.asarray(road.z, float), w, mode="edge")
    bend = (pad[2 * w:] - 2 * pad[w:-w] + pad[:-2 * w]) / (w * step) ** 2
    v2 = np.minimum(CORNER_ACCEL / np.maximum(np.abs(road.curvature), 1e-6), MAX_SPEED ** 2)
    return road.d[-bend * v2 > CREST_G * 9.81]


def allowed(roads: Sequence[tuple[RoadModel, float, float]], near: Surroundings) -> np.ndarray:
    """Which stations of the first layout may have anyone beside them: by the start and finish, the crests, the mouths
    and `keep_off`. `roads`: each layout's road with its start and finish gates; all share the first's stations, the
    reverse layout's in the other order."""
    first = roads[0][0]
    ok = np.ones(len(first.d), bool)
    for road, start, finish in roads:
        own = (road.d >= start + START_AFTER_M) & (road.d <= finish - FINISH_BEFORE_M)
        c = crests(road)
        if len(c):
            i = np.searchsorted(c, road.d, side="right") - 1
            own &= (i < 0) | (road.d - c[np.maximum(i, 0)] > CREST_M)
        ok &= own[::-1] if _backwards(road, first) else own
    for a, b in near.mouths:
        ok &= (first.d < a - MOUTH_CLEAR_M) | (first.d > b + MOUTH_CLEAR_M)
    for a, b in near.keep_off:
        ok &= (first.d < a - STEP_M) | (first.d > b + STEP_M)
    return ok


def anchors(roads: Sequence[tuple[RoadModel, float, float]], near: Surroundings) -> list[tuple[str, float, float, str]]:
    """Where a group is wanted: (kind, from, to, sides) along the first layout, the most wanted first."""
    first = roads[0][0]
    total = first.length
    out = []
    for kind, (lo, hi) in (("finish", FINISH_WINDOW_M), ("start", START_WINDOW_M)):
        for road, start, finish in roads:
            a, b = (finish - hi, finish - lo) if kind == "finish" else (start + lo, start + hi)
            if _backwards(road, first):
                a, b = total - b, total - a
            out.append((kind, a, b, "LR"))
    for a, b in sorted(near.mouths):
        out.append(("junction", a - JUNCTION_WINDOW_M, b + JUNCTION_WINDOW_M, "LR"))
    k = np.asarray(first.curvature, float)
    tight = np.abs(k) > 1 / BEND_RADIUS_M
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (np.sign(k) * tight).astype(int), [0]])))
    bends = []
    for a, b in zip(edges, edges[1:]):
        if not tight[a]:
            continue
        i = a + int(np.argmax(np.abs(k[a:b])))
        if any(abs(first.d[i] - x) <= ACCESS_M for x in near.access):
            bends.append((abs(k[i]), float(first.d[i]), "L" if k[i] > 0 else "R"))
    for _, d, inside in sorted(bends, key=lambda x: (-x[0], x[1])):
        out.append(("bend", d - BEND_WINDOW_M, d + BEND_WINDOW_M, inside))
    return out


class _Clear:
    """Whether each place stands clear of everything that doesn't depend on the ground's height."""

    def __init__(self, roads, near: Surroundings):
        first = roads[0][0]
        self.first, self.near = first, near
        self.ok = allowed(roads, near)
        self.zone = run_off([r for r, _, _ in roads])
        self.tree = cKDTree(np.column_stack([first.e, first.n]))
        self.trunks = cKDTree(near.trunks) if len(near.trunks) else None
        tall = near.bushes[near.bushes[:, 3] >= BUSH_HIDES_M]
        bushes, tall = (list(shapely.buffer(shapely.points(b[:, :2]), b[:, 2])) for b in (near.bushes, tall))
        self.tall = shapely.STRtree(tall) if tall else None
        bushes += list(shapely.buffer(shapely.points(near.branches[:, :2]), near.branches[:, 2]))
        self.shapes = [(shapely.STRtree(g), gap) for g, gap in (
            (near.standing, STANDING_CLEAR_M), (near.drivable, SURFACE_CLEAR_M), (near.water, WATER_CLEAR_M),
            (bushes, BUSH_CLEAR_M),
            ([g for g in near.sight if g is not None], SIGHT_CLEAR_M)) if len(g)]

    def edge(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each place's distance from the nearest edge of the route anywhere along it, and the station that's at."""
        d, i = self.tree.query(xy)
        return d - np.maximum(self.first.half_left[i], self.first.half_right[i]), i

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        edge, i = self.edge(xy)
        ok = self.ok[i] & (edge >= SET_BACK_BANK_M - TAPE_AHEAD_M - 0.01)
        if self.trunks is not None:
            ok &= self.trunks.query(xy)[0] >= TRUNK_CLEAR_M
        for tree, gap in self.shapes:
            idx = np.flatnonzero(ok)
            if len(idx):
                hit, _ = tree.query(shapely.points(xy[idx]), predicate="dwithin", distance=gap)
                ok[idx[hit]] = False
        idx = np.flatnonzero(ok)
        ok[idx] = ~in_run_off(self.zone, xy[idx])
        return ok


def _views(roads, at: float, xy: np.ndarray, near: Surroundings, trunks: cKDTree | None, height=None,
           tall: shapely.STRtree | None = None) -> int:
    """From how many of a driver's places before it (`VIEW_BACK_M`, each layout) a group at `xy`, `at` along the first
    layout, is seen past the trees and bushes (`tall`) and over the ground in front of it. With two
    layouts, the better of the two counts."""
    best = 0
    own = float(height(*xy)) + CHEST_M if height is not None else 0.0
    for road, _, _ in roads:
        d = road.length - at if _backwards(road, roads[0][0]) else at
        seen = 0
        for back in VIEW_BACK_M:
            if d - back < 0:
                continue
            eye, z, _ = _pose(road, d - back)
            if height is not None:
                full = float(np.hypot(*(eye - xy)))
                t = np.arange(1.0, min(VIEW_GROUND_M, full), 1.5) / full
                q = xy + t[:, None] * (eye - xy)
                h = np.asarray(height(q[:, 0], q[:, 1]), float)
                if (h > own + t * (z + EYE_M - own)).any():  # False where there's no ground known
                    continue
            if tall is not None and len(tall.query(shapely.LineString([eye, xy]), predicate="intersects")):
                continue
            if trunks is None:
                seen += 1
                continue
            v = xy - eye
            length = float(np.hypot(*v))
            idx = trunks.query_ball_point(eye + v / 2, length / 2 + 2.0)
            if idx:
                q = near.trunks[idx] - eye
                along = np.clip(q @ v / length ** 2, 0.0, 1.0)
                gap = np.hypot(*(q - along[:, None] * v).T)
                h = near.tree_height[idx]
                wide = np.where(h < VIEW_CROWN_BELOW_M, VIEW_CROWN_PER_M * h, VIEW_TRUNK_M)
                if (gap < np.maximum(wide, VIEW_TRUNK_M)).any():
                    continue
            seen += 1
        best = max(best, seen)
    return best


def _beside(road: RoadModel, d: float, side: str, offset: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """A place `offset` past the road's edge: it, the way along the road, the way out from it, and the edge's height."""
    middle, z, k = _pose(road, d)
    fwd = np.array([math.cos(road.heading[k]), math.sin(road.heading[k])])
    out = np.array([-fwd[1], fwd[0]]) * (1.0 if side == "L" else -1.0)
    half, slope = ((road.half_left[k], road.slope_left[k]) if side == "L"
                   else (road.half_right[k], road.slope_right[k]))
    return middle + out * (half + offset), fwd, out, float(z - slope * half)


def _spread(count: int, rng: np.random.Generator) -> np.ndarray:
    """(along, back) of each person from the group's middle: a front row, and a looser one behind."""
    front = max(int(math.ceil(count * 0.65)), min(count, 2))
    rows = []
    for k, m in ((0, front), (1, count - front)):
        x = (np.arange(m) - (m - 1) / 2) * ABREAST_M + (0.4 if k else 0.0)
        rows.append(np.column_stack([x + rng.uniform(-0.15, 0.15, m), k * ROW_M + rng.uniform(0.0, 0.25, m)]))
    return np.concatenate(rows)


def place(roads: Sequence[tuple[RoadModel, float, float]], near: Surroundings,
          ground: Callable[[list[tuple[float, float, float, float]]], Callable]) -> tuple[list[Group], dict]:
    """The groups, in order along the first layout, and how many places were wanted of each kind. `roads`: each layout's
    road, start gate and finish gate. `ground(areas)` gives a function for the built ground's height at (e, n) within
    those areas, NaN where there's none (`stub_closures.TopSurface`)."""
    first = roads[0][0]
    clear = _Clear(roads, near)
    wanted = anchors(roads, near)
    # Places clear in plan first, and the ground's height only around those.
    plans, areas = [], []
    for kind, a, b, sides in wanted:
        spots = []
        for d in np.arange(max(a, 0.0), min(b, first.length) + 1e-6, STEP_M):
            for side in sides:
                spots += [(float(d), side, o, *_beside(first, float(d), side, o)) for o in OFFSETS_M]
        if spots:
            ok = clear(np.array([s[3] for s in spots]))
            spots = [s for s, k in zip(spots, ok) if k]
        plans.append(spots)
        if spots:
            xy = np.array([s[3] for s in spots])
            areas.append((*(xy.min(axis=0) - VIEW_GROUND_M), *(xy.max(axis=0) + VIEW_GROUND_M)))
    height = ground(areas) if areas else None
    groups: list[Group] = []
    for (kind, a, b, _), spots in zip(wanted, plans):
        if len(groups) >= MAX_GROUPS:
            break
        spots = [s for s in spots if all(abs(s[0] - g.d_m) >= SPACING_M for g in groups)]
        got = _best(kind, spots, roads, near, clear, height)
        if got is not None:
            groups.append(got)
    groups.sort(key=lambda g: g.d_m)
    counts = {k: sum(w[0] == k for w in wanted) for k in KINDS}
    return groups, counts


def _best(kind: str, spots: list, roads, near: Surroundings, clear: _Clear, height) -> Group | None:
    """The group at the best of `spots`: the one seen from most places, then on a bank, then nearest the road."""
    if not spots:
        return None
    xy = np.array([s[3] for s in spots])
    rise = np.asarray(height(xy[:, 0], xy[:, 1]), float) - np.array([s[6] for s in spots])
    offset = np.array([s[2] for s in spots])
    ok = np.isfinite(rise) & (rise >= -BELOW_M) & ((offset >= SET_BACK_M) | (rise >= BANK_M))
    order = sorted(np.flatnonzero(ok), key=lambda i: (rise[i] < BANK_M, offset[i], spots[i][0], spots[i][1]))
    partly = []
    for i in order:  # one seen from everywhere is taken at once, so few places need looking at
        seen = _views(roads, spots[i][0], xy[i], near, clear.trunks, height, clear.tall)
        if seen == len(VIEW_BACK_M):
            got = _group(kind, spots[i], seen, roads, clear, height)
            if got is not None:
                return got
        elif seen >= VIEW_MIN:
            partly.append((seen, i))
    for seen, i in sorted(partly, key=lambda x: -x[0]):
        got = _group(kind, spots[i], seen, roads, clear, height)
        if got is not None:
            return got
    return None


def _group(kind: str, spot: tuple, views: int, roads, clear: _Clear, height) -> Group | None:
    """A group at `spot`, or None where someone in it, or its tape, would stand where nobody may."""
    d, side, off, at, fwd, out, edge_h = spot
    seed = int(round(d * 10)) * 2 + (side == "R")
    rng = np.random.default_rng(seed)
    lo, hi = SIZE[kind]
    spread = _spread(int(rng.integers(lo, hi + 1)), rng)
    people = at + spread[:, :1] * fwd + spread[:, 1:] * out
    half = np.abs(spread[:, 0]).max() + 0.8
    stakes = at - out * TAPE_AHEAD_M + np.linspace(-half, half, 3 if half < 3 else 4)[:, None] * fwd
    everyone = np.concatenate([people, stakes])
    if not clear(everyone).all():
        return None
    h = np.asarray(height(everyone[:, 0], everyone[:, 1]), float)
    edge, _ = clear.edge(people)
    back = np.where(h[:len(people)] - edge_h >= BANK_M, SET_BACK_BANK_M, SET_BACK_M)
    if not (np.isfinite(h).all() and (h >= edge_h - BELOW_M).all() and (edge >= back - 0.3).all()):
        return None
    reach = max(float(np.ptp(everyone @ fwd)), float(np.ptp(everyone @ out)), 1.0)
    if np.ptp(h) > SLOPE_MAX * reach:
        return None
    # Each looks at the road, up it or down it: with one direction built, towards the cars coming.
    mostly = -1.0 if len(roads) == 1 else rng.choice([-1.0, 1.0])
    look = -out[None] + fwd[None] * (mostly * rng.uniform(0.1, 1.2, len(people)))[:, None]
    return Group(kind, d, side, float(off), np.column_stack([people, h[:len(people)]]),
                 np.arctan2(look[:, 1], look[:, 0]), np.column_stack([stakes, h[len(people):]]), seed, views)


def footprints(meshes: Sequence[Mesh], frame: LocalFrame, road: RoadModel, reach_m: float = 45.0) -> list:
    """The plan shapes (region metres) of `meshes`' triangles within `reach_m` of the road: upright ones as lines."""
    tree = cKDTree(np.column_stack([road.e, road.n]))
    out = []
    for m in meshes:
        if not len(m.triangles):
            continue
        e, n, _ = frame.from_ac(np.asarray(m.positions, float))
        t = np.column_stack([e, n])[np.asarray(m.triangles)]
        mid = t.mean(axis=1)
        size = np.linalg.norm(t - mid[:, None], axis=2).max(axis=1)
        t = t[tree.query(mid)[0] <= reach_m + size]
        if not len(t):
            continue
        area = np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
                      - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])) / 2
        flat = area > 1e-4
        if flat.any():
            out += list(shapely.polygons(t[flat]))
        if (~flat).any():
            out += list(shapely.linestrings(np.concatenate([t[~flat], t[~flat][:, :1]], axis=1)))
    return out


def sight_lines(roads: Sequence[RoadModel], targets: Sequence[tuple[RoadModel, float, np.ndarray]],
                back_m: Sequence[float] = (15.0, 30.0, 50.0, 75.0)) -> list:
    """Lines from a driver's places before each target to it. `targets`: (the layout it faces, how far along it, its
    place)."""
    out = []
    for road, d, at in targets:
        for back in back_m:
            if d - back >= 0:
                out.append(shapely.LineString([_pose(road, d - back)[0], at]))
    return out


# =====================================================================================================================
# The texture: plain cloth, skin and hair. No faces, lettering or badges.
# =====================================================================================================================

CELLS_ACROSS = 8
CELL_PX = 64
SKINS = ((236, 200, 174), (214, 168, 134), (172, 122, 88), (120, 80, 56), (84, 56, 42))
HAIRS = ((38, 30, 26), (78, 54, 36), (134, 96, 56), (186, 156, 104), (150, 148, 146))
TOPS = ((178, 44, 40), (32, 66, 122), (44, 92, 60), (206, 160, 44), (52, 54, 58), (150, 152, 154), (214, 106, 40),
        (92, 60, 110), (70, 130, 150), (196, 190, 176), (112, 38, 48), (86, 92, 56))
LEGS = ((44, 58, 88), (72, 88, 118), (36, 36, 40), (120, 106, 82), (82, 82, 78))
HATS = ((36, 40, 52), (168, 40, 36), (196, 186, 160), (60, 84, 58))
SHOES = ((52, 42, 36), (128, 128, 126))
DARK = ((26, 26, 28),)
TAPE = ((60, 168, 82),)  # green: the closures' striped tape means a closed road, so this mustn't read as that
STAKE = ((132, 108, 78),)
OVERALLS = ((34, 44, 74),)  # navy, for a race track's marshals (`core.race.marshal_posts`)
SWATCHES = {"skin": SKINS, "hair": HAIRS, "top": TOPS, "leg": LEGS, "hat": HATS, "shoe": SHOES, "dark": DARK,
            "tape": TAPE, "stake": STAKE, "overalls": OVERALLS}


@lru_cache(maxsize=1)
def _cells() -> dict[str, list[tuple[int, int]]]:
    out, k = {}, 0
    for name, colours in SWATCHES.items():
        out[name] = [((k + i) % CELLS_ACROSS, (k + i) // CELLS_ACROSS) for i in range(len(colours))]
        k += len(colours)
    return out


@lru_cache(maxsize=1)
def atlas() -> Image.Image:
    """Every colour the figures wear, one cell each: cloth with a soft weave and creases (shared: don't draw on it)."""
    size = CELLS_ACROSS * CELL_PX
    rng = np.random.default_rng(7)
    img = Image.new("RGB", (size, size), (120, 120, 120))
    d = ImageDraw.Draw(img)
    for name, colours in SWATCHES.items():
        for (i, j), colour in zip(_cells()[name], colours):
            x, y = i * CELL_PX, j * CELL_PX
            rough = {"top": 0.09, "leg": 0.08, "hair": 0.12, "overalls": 0.08}.get(name, 0.03)
            grain = rng.normal(0.0, rough / 2, (CELL_PX, CELL_PX))
            v = np.linspace(0, 1, CELL_PX)[:, None]
            across = np.linspace(0, 2 * np.pi, CELL_PX)[None]
            crease = rough * np.sin(2 * np.pi * (v * 3 + rng.uniform() + 0.3 * np.sin(across)))
            px = np.clip(np.asarray(colour) * (1 + grain + crease)[..., None], 0, 235).astype(np.uint8)
            img.paste(Image.fromarray(px), (x, y))
            if name == "top":  # a zip down the front
                dark = tuple(int(c * 0.72) for c in colour)
                d.line([x + CELL_PX // 2, y, x + CELL_PX // 2, y + CELL_PX - 1], fill=dark, width=2)
    return img


def materials() -> dict[str, Material]:
    return {MATERIAL: Material(MATERIAL, TEXTURE, properties=dict(KN5_PROPERTIES), night_diffuse=NIGHT_DIFFUSE)}


# =====================================================================================================================
# The figures, in their own frame: x to the figure's right, y up, z forward, metres, feet at the origin
# =====================================================================================================================

class _Figure:
    def __init__(self):
        self.pos, self.nrm, self.uv, self.tri, self.n = [], [], [], [], 0
        self.scale = 1.0

    def add(self, pos, nrm, uv, tri) -> None:
        self.pos.append(np.asarray(pos, float))
        self.nrm.append(np.asarray(nrm, float))
        self.uv.append(np.asarray(uv, float))
        self.tri.append(np.asarray(tri, int) + self.n)
        self.n += len(pos)

    def tube(self, centres, radii, sides: int, cell: tuple[int, int], *, close: bool = False,
             span: float = 1.0) -> None:
        """Rings of `sides` corners about `centres`, `radii` (across, front to back) each, joined up. `close` brings
        each end to a point, for a head. `span`: how much of the cell it wears, for a sleeve with no zip."""
        c = np.asarray(centres, float)
        r = np.asarray(radii, float).reshape(len(c), -1)
        r = np.repeat(r, 2, axis=1) if r.shape[1] == 1 else r
        axis = np.gradient(c, axis=0)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        # Across is the figure's own right, squared to the tube's axis; a tube along x takes forward instead.
        ref = np.array([1.0, 0.0, 0.0]) if np.abs(axis[:, 0]).max() < 0.9 else np.array([0.0, 1.0, 0.0])
        across = ref - (axis @ ref)[:, None] * axis
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        front = np.cross(across, axis)  # right x up = forward's opposite or forward, by the tube's direction
        front *= np.where(front[:, 2:] < 0, -1.0, 1.0)
        a = np.linspace(-np.pi, np.pi, sides + 1)  # u 0.5 at the front, where a jacket's zip is
        s, k = np.sin(a)[None, :, None], np.cos(a)[None, :, None]
        pos = c[:, None] + across[:, None] * s * r[:, :1, None] + front[:, None] * k * r[:, 1:, None]
        nrm = across[:, None] * s / np.maximum(r[:, :1, None], 1e-3) + front[:, None] * k / np.maximum(r[:, 1:, None],
                                                                                                       1e-3)
        nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
        if close:
            nrm[0], nrm[-1] = -axis[0], axis[-1]
        v = np.linspace(1.0, 0.0, len(c))[:, None]
        u = np.linspace(0.0, span, sides + 1)[None]
        uv = _uv(cell, np.broadcast_to(u, (len(c), sides + 1)), np.broadcast_to(v, (len(c), sides + 1)))
        i, j = np.meshgrid(np.arange(len(c) - 1), np.arange(sides), indexing="ij")
        p = (i * (sides + 1) + j).ravel()
        tri = np.concatenate([np.column_stack([p, p + 1, p + sides + 2]), np.column_stack([p, p + sides + 2,
                                                                                           p + sides + 1])])
        self.add(pos.reshape(-1, 3), nrm.reshape(-1, 3), uv, tri)

    def box(self, lo, hi, cell: tuple[int, int]) -> None:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        for ax in range(3):
            for sign in (-1.0, 1.0):
                u, v = [k for k in range(3) if k != ax]
                q = np.zeros((4, 3))
                q[:, ax] = hi[ax] if sign > 0 else lo[ax]
                q[:, u] = [lo[u], hi[u], hi[u], lo[u]]
                q[:, v] = [lo[v], lo[v], hi[v], hi[v]]
                n = np.zeros(3)
                n[ax] = sign
                self.add(q, np.tile(n, (4, 1)), _uv(cell, np.array([0, 1, 1, 0.0]), np.array([1, 1, 0, 0.0])),
                         [[0, 1, 2], [0, 2, 3]])


def _uv(cell: tuple[int, int], u, v, margin: float = 0.08) -> np.ndarray:
    i, j = cell
    u, v = np.asarray(u, float).ravel(), np.asarray(v, float).ravel()
    return np.column_stack([(i + margin + (1 - 2 * margin) * u) / CELLS_ACROSS,
                            (j + margin + (1 - 2 * margin) * v) / CELLS_ACROSS])


# Each arm's elbow and hand (x outward from the shoulder's side, y, z forward), at a height of 1.75 m, left then right.
POSES = {
    "relaxed": (((0.27, 1.10, -0.02), (0.26, 0.86, 0.08)), ((0.27, 1.10, -0.02), (0.26, 0.86, 0.08))),
    "pockets": (((0.32, 1.12, -0.06), (0.19, 0.93, 0.10)), ((0.32, 1.12, -0.06), (0.19, 0.93, 0.10))),
    "folded": (((0.27, 1.14, 0.08), (-0.08, 1.20, 0.22)), ((0.27, 1.12, 0.08), (-0.08, 1.16, 0.25))),
    "filming": (((0.25, 1.24, 0.20), (0.06, 1.52, 0.34)), ((0.25, 1.24, 0.20), (0.06, 1.52, 0.34))),
    "flag": (((0.24, 1.16, 0.16), (0.02, 1.22, 0.36)), ((0.24, 1.18, 0.22), (0.02, 1.29, 0.46))),
    "waving": (((0.27, 1.10, -0.02), (0.26, 0.86, 0.08)), ((0.34, 1.58, 0.04), (0.38, 1.88, 0.08))),
}
POSE_SHARE = {"relaxed": 0.3, "pockets": 0.22, "folded": 0.2, "filming": 0.18, "waving": 0.1}
DESIGN_HEIGHT_M = 1.75


def figure(rng: np.random.Generator, pose: str | None = None, *, overalls: bool = False) -> _Figure:
    """One adult, dressed and posed by `rng`; with `overalls`, in those, long sleeves and a cap to match."""
    cells = _cells()

    def pick(name: str) -> tuple[int, int]:
        return cells[name][int(rng.integers(len(cells[name])))]

    if pose is None:
        pose = str(rng.choice(list(POSE_SHARE), p=list(POSE_SHARE.values())))
    f = _Figure()
    skin, hair, top, leg, shoe = pick("skin"), pick("hair"), pick("top"), pick("leg"), pick("shoe")
    if overalls:
        top = leg = cells["overalls"][0]
    build = float(rng.uniform(0.9, 1.18))
    stance = float(rng.uniform(0.09, 0.14))
    for s in (-1.0, 1.0):
        x = s * stance
        f.tube([(x * 1.1, 0.07, 0.0), (x * 1.05, 0.48, 0.015), (s * 0.07, 0.93, 0.0)],
               [(0.055, 0.06), (0.065, 0.07), (0.07 * build, 0.08 * build)], 6, leg)  # inside the jacket's hem
        f.box((x * 1.1 - 0.045, 0.0, -0.08), (x * 1.1 + 0.045, 0.075, 0.165), shoe)
    f.tube([(0, 0.84, 0), (0, 0.98, 0), (0, 1.14, 0.005), (0, 1.32, 0.01), (0, 1.43, 0.0), (0, 1.50, -0.005)],
           [(0.185 * build, 0.13 * build), (0.172 * build, 0.128 * build), (0.165 * build, 0.12 * build),
            (0.195 * build, 0.125 * build), (0.165 * build, 0.09), (0.062, 0.062)], 8, top)
    f.tube([(0, 1.47, 0.0), (0, 1.56, 0.01)], [(0.052, 0.055), (0.05, 0.055)], 6, skin)
    a = np.linspace(-1.0, 1.0, 6)
    ring = np.sqrt(np.maximum(1 - a ** 2, 0.0004))
    f.tube([(0, 1.635 + 0.118 * k, 0.015) for k in a], np.column_stack([0.076 * ring, 0.095 * ring]), 8, skin,
           close=True)
    hat = rng.uniform() < 0.45
    # Hair sits further back the lower it goes, so it frames the face; a hat sits level on top.
    a = np.linspace(0.15 if hat else -0.55, 1.0, 5)
    ring = np.sqrt(np.maximum(1 - a ** 2, 0.0004))
    cover = (top if overalls else pick("hat")) if hat else hair
    f.tube([(0, 1.64 + 0.13 * k, 0.01 if hat else 0.012 - 0.05 * min(max(0.75 - k, 0.0), 1.0)) for k in a],
           np.column_stack([0.088 * ring, 0.107 * ring]), 8, cover, close=True)
    if hat:  # a brim over the eyes
        f.box((-0.07, 1.64, 0.08), (0.07, 1.655, 0.19), cover)
    sleeves = rng.uniform() < 0.7 or overalls
    for s, (elbow, hand) in zip((-1.0, 1.0), POSES[pose]):
        side = np.array([s, 1.0, 1.0])
        shoulder = np.array([s * 0.15 * build, 1.415, 0.0])
        elbow, hand = np.array(elbow) * side, np.array(hand) * side
        arm = (elbow - shoulder) / np.linalg.norm(elbow - shoulder)
        f.tube([shoulder - 0.03 * arm, shoulder, shoulder + 0.35 * (elbow - shoulder), elbow],
               [(0.012,), (0.05,), (0.062,), (0.048,)], 6, top, span=0.4)
        wrist = elbow + 0.85 * (hand - elbow)
        f.tube([elbow - 0.05 * arm, elbow, wrist], [(0.03,), (0.045,), (0.034,)], 6, top if sleeves else skin, span=0.4)
        f.tube([wrist, wrist + 0.5 * (hand - wrist) + 1e-4, hand + 0.25 * (hand - wrist)],
               [(0.03,), (0.042,), (0.02,)], 5, skin)
    if pose == "filming":
        f.box((-0.08, 1.50, 0.355), (0.08, 1.585, 0.37), cells["dark"][0])
    scale = float(rng.normal(1.71, 0.075)) / DESIGN_HEIGHT_M
    f.scale = min(max(scale, 0.88), 1.1)
    f.pos = [p * f.scale for p in f.pos]
    return f


def _to_ac(pos: np.ndarray, nrm: np.ndarray, tri: np.ndarray, at, heading: float, frame: LocalFrame):
    """The figure's frame onto AC's axes at `at` (e, n, h), facing `heading`; triangles wound to their normals."""
    fwd = np.array([math.cos(heading), math.sin(heading)])
    right = np.array([fwd[1], -fwd[0]])
    en = pos[:, :1] * right + pos[:, 2:] * fwd
    p = frame.to_ac(at[0] + en[:, 0], at[1] + en[:, 1], at[2] + pos[:, 1])
    q = nrm[:, :1] * right + nrm[:, 2:] * fwd
    out = np.column_stack([q[:, 0], nrm[:, 1], Z_SIGN * q[:, 1]])
    face = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    good = (face * out[tri].sum(axis=1)).sum(axis=1) >= 0
    return p, out, np.where(good[:, None], tri, tri[:, [0, 2, 1]])


STAKE_H = 1.05
TAPE_TOP = 0.98
TAPE_H = 0.07
TAPE_SAG = 0.06


def _tape(stakes: np.ndarray) -> _Figure:
    """The strand in front of a group and its stakes, in plan metres about the first stake (x east, z north)."""
    f, cells = _Figure(), _cells()
    p = np.column_stack([stakes[:, 0] - stakes[0, 0], stakes[:, 2] - stakes[0, 2], stakes[:, 1] - stakes[0, 1]])
    for q in p:
        f.box(q + (-0.02, -0.25, -0.02), q + (0.02, STAKE_H, 0.02), cells["stake"][0])
    for a, b in zip(p, p[1:]):
        t = np.linspace(0, 1, 5)
        mid = a + t[:, None] * (b - a) + np.array([0, 1, 0]) * (TAPE_TOP - 4 * TAPE_SAG * t * (1 - t))[:, None]
        way = (b - a) / np.linalg.norm((b - a)[[0, 2]])
        n = np.array([way[2], 0.0, -way[0]])
        for sign in (1.0, -1.0):  # both faces, a hair apart
            q = np.concatenate([mid, mid - (0, TAPE_H, 0)]) + n * sign * 0.022
            i = np.arange(4)
            f.add(q, np.tile(n * sign, (10, 1)), _uv(cells["tape"][0], np.tile(t, 2), np.repeat([0.0, 1.0], 5)),
                  np.concatenate([np.column_stack([i, i + 1, i + 6]), np.column_stack([i, i + 6, i + 5])]))
    return f


def build(groups: Sequence[Group], frame: LocalFrame) -> list[Mesh]:
    """One mesh a group: its people, and the tape in front of them where it has any (a race track's crowd hasn't)."""
    out = []
    for k, g in enumerate(groups):
        rng = np.random.default_rng(g.seed)
        parts = [(figure(rng), at, h) for at, h in zip(g.people, g.facing)]
        if len(g.tape):
            parts.append((_tape(g.tape), g.tape[0], math.pi / 2))  # facing north: x is east and z north
        pos, nrm, uv, tri, n = [], [], [], [], 0
        for f, at, heading in parts:
            p, q, t = _to_ac(np.concatenate(f.pos), np.concatenate(f.nrm), np.concatenate(f.tri), at, heading, frame)
            pos.append(p)
            nrm.append(q)
            uv.append(np.concatenate(f.uv))
            tri.append(t + n)
            n += len(p)
        out.append(Mesh(f"{MESH_PREFIX}_{k:03d}", MATERIAL, np.concatenate(pos).astype(np.float32),
                        np.concatenate(nrm).astype(np.float32), np.concatenate(uv).astype(np.float32),
                        np.concatenate(tri).astype(np.int64), lod_out_m=LOD_OUT_M))
    return out
