"""The made-up crowd at a race track: knots of people on its viewing banks and in its grandstands, where the job asks
for spectators (`Job.spectators`). The figures are the rally spectators' (`core.spectators`): nobody real, no faces.

**Where people may stand** follows from what's mapped, never from a guess at where a crowd would like to be:

- in a grandstand (`core.race.stands`);
- in one of the venue's `viewing_areas` facts ({"outline"});
- within PATH_REACH_M of a public path OpenStreetMap has (footway, path, steps ...), where no barrier or building stands
  between the two. That's how a spectator bank shows on the map: the path along it, between the track's own barrier and
  the outer fence. A track with no paths and no facts has no crowd.

Everywhere but in a stand, all of these hold too, for each person:

- **a barrier stands between them and the road**, as built (`ctx.records["barriers"]`), on the way to the road's
  nearest place, and they're SET_BACK_M or more from any tarmac;
- they stand on ground no more than BELOW_M under the road there, no steeper than SLOPE_MAX;
- they keep off service roads and yards, everything else built, water, trees and bushes.

**Which places are taken.** Middles of knots are tried every SEEK_M and scored by how much of the road within VIEW_M is
seen from there over the ground and the barriers (`_seen`), and more for a corner and for being near the front. The
best are taken first, KNOT_APART_M or more from each other and fewer where some stand already, to CROWD_MAX people. How
many come, and how they stand about, are our choices.

**The cost.** Each figure is about 420 vertices and each knot is one mesh, all on one material. CROWD_MAX bounds it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator.core import spectators
from mapcreator.core.along import Along
from mapcreator.core.race import Context, Venue, stands

CROWD_MAX = 240
KNOT = (3, 9)  # people in one
KNOT_APART_M = 9.0
KNOT_WIDE_M = 1.9  # how far they spread about its middle (a standard deviation), along the road; half that across it
PERSON_APART_M = 0.75
STAND_SHARE = 0.3  # of a stand's places
STAND_MAX = 160  # in all of them
STAND_KNOT = 12  # people to a mesh there
STAND_APART_M = 0.6

PATH_REACH_M = 40.0
SET_BACK_M = 10.0
BARRIER_CLEAR_M = 1.2
ROAD_CLEAR_M = 1.0  # from a service road or yard
BUILT_CLEAR_M = 1.5
BELOW_M = 0.5
SLOPE_MAX = spectators.SLOPE_MAX

SEEK_M = 5.0
VIEW_M = 160.0
VIEW_STEP_M = 12.0  # the road is looked at this often
VIEW_SHARE_MIN = 0.35  # of the road that near, or it's no place to watch from
CORNER_WORTH = 0.35  # what a corner within CORNER_M is worth, as a share of the road seen
CORNER_M = 90.0
NEAR_WORTH = 0.8  # and being right behind the barrier, falling to none NEAR_M from the road's middle
NEAR_M = 60.0
AREA_WORTH = 0.4  # and standing in one of the venue's own viewing areas
CROWDED_WORTH, CROWDED_M = 0.12, 25.0  # what each knot taken takes from the places this near it, so they spread out
RAYS = 14
SIGHTS = 4096  # lines of sight tried at once
BARRIER_M = 1.1


@dataclass
class Surroundings:
    """What else a knot keeps clear of, in the region's metres."""

    built: list = field(default_factory=list)  # shapes standing on the ground, and water
    trunks: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    bushes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # as `spectators.Surroundings`
    branches: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


def _lines(ctx: Context) -> list[shapely.LineString]:
    return [shapely.LineString(r["line"]) for r in ctx.records.get("barriers", []) if len(r.get("line") or ()) > 1]


def areas(venue: Venue) -> list[shapely.Polygon]:
    fact = venue.facts.get("viewing_areas") or []
    return [shapely.make_valid(shapely.Polygon(f["xy"])) for f in (fact if isinstance(fact, list) else [fact])]


class _Places:
    """Whether people may stand at places on the ground."""

    def __init__(self, venue: Venue, ctx: Context, near: Surroundings):
        self.ctx, self.route, self.along = ctx, shapely.LineString(ctx.xy), Along(np.asarray(ctx.xy, dtype=float))
        lines = _lines(ctx)
        self.barriers = shapely.union_all(lines) if lines else shapely.LineString()
        self.paths = shapely.union_all([shapely.LineString(p["xy"]) for p in venue.paths
                                        if len(p["xy"]) > 1 and p["tags"].get("bridge") in (None, "no")
                                        and p["tags"].get("tunnel") in (None, "no")])
        self.areas = shapely.union_all(areas(venue))
        roads = [p.outline for p in ctx.patches]
        built = [*near.built,
                 *(shapely.make_valid(shapely.Polygon(b["xy"])) for b in venue.buildings if len(b["xy"]) > 3)]
        self.walls = shapely.union_all([self.barriers, *(g for g in built if g.area > 1.0)])
        # What a place keeps off, and by how much.
        self.off = [(shapely.STRtree(g), gap) for g, gap in (
            (lines, BARRIER_CLEAR_M), (roads, ROAD_CLEAR_M),
            ([*built, *ctx.zones.values()], BUILT_CLEAR_M),
            (list(shapely.points(near.trunks)) if len(near.trunks) else [], spectators.TRUNK_CLEAR_M),
            ([shapely.Point(x, y).buffer(r) for x, y, r in [*near.bushes[:, :3], *near.branches]],
             spectators.BUSH_CLEAR_M)) if len(g)]
        for g in (self.barriers, self.walls, self.areas, self.paths, ctx.tarmac):
            shapely.prepare(g)

    def region(self) -> shapely.Geometry:
        """Where it's worth looking."""
        return shapely.union(self.areas, self.paths.buffer(PATH_REACH_M))

    def ok(self, xy: np.ndarray) -> np.ndarray:
        points = shapely.points(xy)
        good = ~shapely.dwithin(self.ctx.tarmac, points, SET_BACK_M)
        for tree, gap in self.off:
            good[tree.query(points, predicate="dwithin", distance=gap)[0]] = False
        at = np.flatnonzero(good)
        good[at] = shapely.intersects(shapely.shortest_line(points[at], self.route), self.barriers)
        at = np.flatnonzero(good)
        inside = shapely.intersects(self.areas, points[at])
        if not self.paths.is_empty:
            way = shapely.shortest_line(points[at], self.paths)
            inside |= (shapely.length(way) <= PATH_REACH_M) & ~shapely.intersects(way, self.walls)
        good[at] = inside
        at = np.flatnonzero(good)
        if len(at):
            h = self.height(xy[at])
            d = self.along(xy[at])
            steep = np.hypot(self.height(xy[at] + (1, 0)) - self.height(xy[at] - (1, 0)),
                             self.height(xy[at] + (0, 1)) - self.height(xy[at] - (0, 1))) / 2
            good[at] = np.isfinite(h) & (h >= np.interp(d, self.ctx.s, self.ctx.z) - BELOW_M) & (steep <= SLOPE_MAX)
        return good

    def height(self, xy: np.ndarray) -> np.ndarray:
        return np.asarray(self.ctx.ground(xy[:, 0], xy[:, 1]), dtype=float)


def _seen(places: _Places, at: np.ndarray, trunks: cKDTree | None) -> np.ndarray:
    """How good a place each of `at` is to watch from: the share of the road within VIEW_M that's seen over the ground,
    the barriers and past the trees, weighed for a corner and for how near the road is. 0 where too little is seen."""
    ctx = places.ctx
    step = max(int(round(VIEW_STEP_M / (ctx.s[1] - ctx.s[0]))), 1)
    road, z = ctx.xy[::step], np.asarray(ctx.z)[::step] + 0.6  # a car's flank
    corner = np.zeros(len(road), dtype=bool)
    for c in ctx.corners:
        corner |= np.hypot(*(road - ctx.beside(c.apex_m, 0.0)).T) < 25.0
    eye = places.height(at) + 1.6
    t = np.linspace(0.0, 1.0, RAYS + 1)[1:-1]
    out = np.zeros(len(at))
    barriers = shapely.get_parts(places.barriers)
    crossed = shapely.STRtree(barriers)
    # Every place's lines of sight to the road: whose each is, and which of the road's points it goes to. The ground under
    # them is asked for thousands at a time: place by place, Albert Park's crowd took over a minute (Dec 2026).
    pairs = [np.flatnonzero(np.hypot(*(road - p).T) <= VIEW_M) for p in at]
    who, to = np.repeat(np.arange(len(at)), [len(x) for x in pairs]), np.concatenate(pairs) if pairs else np.zeros(0, int)
    over = np.zeros(len(who), dtype=bool)
    for k in range(0, len(who), SIGHTS):
        i, j = who[k:k + SIGHTS], to[k:k + SIGHTS]
        q = at[i][:, None] + t[None, :, None] * (road[j] - at[i])[:, None]
        sight = eye[i][:, None] + t * (z[j] - eye[i])[:, None]
        over[k:k + SIGHTS] = ~(places.height(q.reshape(-1, 2)).reshape(sight.shape) > sight).any(axis=1)
    first = np.cumsum([0, *(len(x) for x in pairs)])
    for i, p in enumerate(at):
        idx, clear = pairs[i], over[first[i]:first[i + 1]]  # no ground known hides nothing
        if not len(idx) or clear.mean() < VIEW_SHARE_MIN:
            continue
        far = np.hypot(*(road - p).T)
        ks = np.flatnonzero(clear)
        lines = shapely.linestrings(np.stack([np.broadcast_to(p, (len(ks), 2)), road[idx[ks]]], axis=1))
        a, b = crossed.query(lines, predicate="intersects")
        if len(a):
            c, of = shapely.get_coordinates(shapely.intersection(lines[a], barriers[b]), return_index=True)
            k = ks[a[of]]
            u = np.hypot(*(c - p).T) / np.maximum(far[idx[k]], 1e-6)
            clear[k[places.height(c) + BARRIER_M > eye[i] + u * (z[idx[k]] - eye[i])]] = False
        if trunks is not None:
            near = trunks.query_ball_point(p, VIEW_M)
            if near:
                tr = trunks.data[near] - p
                for k in np.flatnonzero(clear):
                    v = (road[idx[k]] - p) / far[idx[k]]
                    along = tr @ v
                    clear[k] = not ((along > 0) & (along < far[idx[k]]) & (np.abs(tr @ (-v[1], v[0])) < 1.0)).any()
        share = float(clear.mean())
        if share >= VIEW_SHARE_MIN:
            turn = (clear & corner[idx] & (far[idx] < CORNER_M)).any()
            out[i] = share + CORNER_WORTH * turn + NEAR_WORTH * max(1 - far.min() / NEAR_M, 0.0)
    return out + AREA_WORTH * ((out > 0) & shapely.intersects(places.areas, shapely.points(at)))


def _facing(ctx: Context, xy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each looks at the nearest road, or up or down it a little."""
    to = shapely.get_coordinates(shapely.shortest_line(shapely.points(xy), shapely.LineString(ctx.xy)))[1::2] - xy
    return np.arctan2(to[:, 1], to[:, 0]) + rng.normal(0.0, 0.35, len(xy))


def _group(kind: str, ctx: Context, xy: np.ndarray, h: np.ndarray, seed: int, rng, seen: float) -> spectators.Group:
    d, off = ctx.station(*xy.mean(axis=0))
    side = "L" if off > 0 else "R"
    half = ctx.at(d)["half_left" if off > 0 else "half_right"]
    return spectators.Group(kind, d, side, abs(off) - half, np.column_stack([xy, h]), _facing(ctx, xy, rng),
                            np.zeros((0, 3)), seed, round(seen, 2))


def place(venue: Venue, ctx: Context, near: Surroundings) -> list[spectators.Group]:
    """The crowd, a `spectators.Group` a mesh. The same for every layout: `ctx` is the main loop's, and `ctx.tarmac` and
    `ctx.patches` hold the others' roads."""
    out = _in_stands(ctx)
    left = CROWD_MAX - sum(len(g.people) for g in out)
    places = _Places(venue, ctx, near)
    region = places.region()
    if region.is_empty or places.barriers.is_empty:
        return out
    x0, y0, x1, y1 = region.bounds
    x, y = np.meshgrid(np.arange(x0, x1 + SEEK_M, SEEK_M), np.arange(y0, y1 + SEEK_M, SEEK_M))
    at = np.column_stack([x.ravel(), y.ravel()])
    shapely.prepare(region)
    at = at[shapely.contains_xy(region, at[:, 0], at[:, 1])]
    at = at[places.ok(at)]
    if not len(at):
        return out
    worth = _seen(places, at, cKDTree(near.trunks) if len(near.trunks) else None)
    while left >= KNOT[0] and worth.max() > 0:
        i = int(np.argmax(worth))
        seen = float(worth[i])
        worth[i] = 0.0
        seed = int(abs(at[i, 0] * 7 + at[i, 1] * 13)) % 2**31
        rng = np.random.default_rng(seed)
        want = min(int(rng.integers(KNOT[0], KNOT[1] + 1)), left)
        d, _ = ctx.station(*at[i])
        way = ctx.at(d)["heading"]
        spread = rng.normal(0.0, 1.0, (4 * want, 2)) * (KNOT_WIDE_M, KNOT_WIDE_M / 2)
        xy = at[i] + spread @ np.array([[np.cos(way), np.sin(way)], [-np.sin(way), np.cos(way)]])
        xy = _apart(xy[places.ok(xy)], PERSON_APART_M)[:want]
        if len(xy) < 2:
            continue
        away = np.hypot(*(at - at[i]).T)
        worth[away < CROWDED_M] -= CROWDED_WORTH
        worth[away < KNOT_APART_M] = 0.0
        left -= len(xy)
        out.append(_group("bank", ctx, xy, places.height(xy), seed, rng, seen))
    return out


def _apart(xy: np.ndarray, gap: float) -> np.ndarray:
    kept: list[np.ndarray] = []
    for p in xy:
        if all(np.hypot(*(p - q)) >= gap for q in kept):
            kept.append(p)
    return np.array(kept).reshape(-1, 2)


def _in_stands(ctx: Context) -> list[spectators.Group]:
    """People in the grandstands, a mesh for each STAND_KNOT of them side by side."""
    records: Sequence[dict] = ctx.records.get("stands", [])
    seats = [stands.places(r, ctx, STAND_APART_M) for r in records]
    total = sum(len(s) for s in seats)
    share = min(STAND_SHARE, STAND_MAX / total) if total else 0.0
    out = []
    for r, all_ in zip(records, seats):
        rng = np.random.default_rng((r["way"] + r.get("piece", 0)) % 2**31)
        p = all_[rng.random(len(all_)) < share]
        a, z = np.asarray(r["front"], dtype=float)
        p = p[np.argsort((p[:, :2] - a) @ (z - a), kind="stable")]
        for k in range(0, len(p), STAND_KNOT):
            q = p[k:k + STAND_KNOT]
            out.append(_group("stand", ctx, q[:, :2], q[:, 2], int(rng.integers(2**31)), rng, 1.0))
    return out
