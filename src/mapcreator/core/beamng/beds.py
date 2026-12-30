"""The ground levelled across under a side road (`docs/beamng.md`).

The height data has a road's own cutting and bank in it only where it's fine enough to: a road along a hillside comes out as
steep across as the hill, and a car slides down it. Here the ground goes no further up or down from a road's middle than its
camber lets it, as far out as the road's edge, and from there no steeper than a bank. Ground that's level enough stays as it is.

Along the road its middle is smoothed (`smooth`), as the drawn line wanders off the real road by a metre or two, and on a hillside
that's a hump or a dip: a car went light over one and landed with 2.6 g (Pinnacle Road, Tasmania, December 2026).

What the track has laid stays as it is, and so does the ground right at its edge. A road's own ground comes to its bed within a
metre of there, as a car drives over where the two meet: over six, its low side was a hole 0.9 m deep past the end of an opening
(Turnip Fields Road, Tasmania, December 2026). One that has something laid beside it, as it has where it leaves a street at a
narrow angle, lies as high as that does."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import shapely
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from mapcreator import cpus

EVERY_M = 1.0  # how far apart the places on a road are, or half a square of a coarser grid: a city's roads are 3,000 km
EVERY_AT_MOST_M = 4.0
CAMBER = 0.06  # how much a road may lean, to either side
BANK = 1.0  # and how steep its bank may be, up or down (m a metre)
REACH_M = 10.0  # its bank ends no further than this past the road's edge
MOST_GRADE = 0.4  # a road's own slope, as far as it's followed between two places
FREE_M = 6.0  # a bank is whole this far from anything that stays as it is
ON_M = 1.0  # and the road itself is this far from it
BESIDE_M = 1.0  # something laid this near a road's edge is beside it
DECK_M = 1.5  # but not a bridge over it, which is this much higher at least
LEAN = 0.12  # and how much it may lean from there to the road's own middle
HOLDS = 30.0  # how much more a place beside something laid weighs than another
JOINED_M = 0.75  # two roads meet where the end of one is this near the other
WAVE_M = 40.0  # humps and dips along a road that are shorter than this are smoothed away, as the route's own are (`core.profile`)
STRAIGHT = -0.5  # a way on that turns less than 60 degrees (the cosine between two ways out of a joint)
HELD = 1e4  # and how much more a place that stays as it is weighs than another
TOGETHER = 5.0  # and how much two roads' lanes being as high as each other weighs, where they lie in each other's way
FOLLOWS = 1000.0  # or a road being as high as the wider one that it crosses, as far as that one's edge
IN_WAY_M, WHOLLY_M = 0.5, 2.0  # by over this much, and all of that weight from here
LEVEL_M = 1.0, 2.0  # as long as neither is further over the other than this, and none from the second
ABREAST_M, NEAREST, ALIKE = 8.0, 32, 0.9  # looked for this near, among so many places, and where they run about the same way (the cosine)
FIXED = 5.0  # what weighs more than this is somewhere that the road can't leave
STEEP = 0.2  # a road climbs no more than this, unless its own ground does so
STEEP_OVER_M = 60.0  # over this much of it: a street up a hill does, but not one down a wall or a bank that lies in its way
TAPER = 6.0  # where a road goes on as a wider one its bed is as wide there, and 1 m narrower to each side so many metres on
STEEPER = 1.05  # and it may be this much steeper than its ground is over that much


def share(apart: np.ndarray, past: np.ndarray | float) -> np.ndarray:
    """How much of a change a point has that's `apart` m from what stays as it is, and `past` m outside a road's edge."""
    return np.clip(apart / np.interp(past, (0, FREE_M / 2), (ON_M, FREE_M)), 0, 1)


class Laid:
    """The outer edges of what's laid on the ground, of its triangles' corners (n, 3, 3)."""

    def __init__(self, tri: np.ndarray):
        ends = np.asarray(tri, float)[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3)
        plan = np.round(ends[:, :, :2], 2)
        turned = (plan[:, 0, 0] > plan[:, 1, 0]) | (plan[:, 0, 0] == plan[:, 1, 0]) & (plan[:, 0, 1] > plan[:, 1, 1])
        plan[turned] = plan[turned][:, ::-1]
        _, first, times = np.unique(plan.reshape(-1, 4), axis=0, return_index=True, return_counts=True)
        ends = ends[first[times == 1]]
        self.ends = ends[np.linalg.norm(ends[:, 1, :2] - ends[:, 0, :2], axis=1) > 0]
        self.tree = shapely.STRtree(shapely.linestrings(self.ends[:, :, :2]))

    def nearest(self, xy: np.ndarray, within: float) -> tuple[np.ndarray, np.ndarray]:
        """How far each point is from the nearest of them, and where that is (x, y, z). None `within` m is as good as none."""
        far, at = np.full(len(xy), np.inf), np.full((len(xy), 3), np.nan)
        if len(self.ends) and len(xy):
            (i, k), off = self.tree.query_nearest(shapely.points(xy), max_distance=within, return_distance=True, all_matches=False)
            a, way = self.ends[k, 0], self.ends[k, 1] - self.ends[k, 0]
            on = np.einsum("ij,ij->i", xy[i] - a[:, :2], way[:, :2]) / np.einsum("ij,ij->i", way[:, :2], way[:, :2])
            far[i], at[i] = off, a + np.clip(on, 0, 1)[:, None] * way
        return far, at


@dataclass
class Beds:
    """Roads as places along their middles, a row each: x, y, the way they run there, and half the road's width."""
    xy: np.ndarray
    along: np.ndarray
    half: np.ndarray
    first: np.ndarray  # where a road begins, and where one ends
    last: np.ndarray
    road: np.ndarray  # which one it is
    every: float = EVERY_M
    z: np.ndarray | None = None

    @classmethod
    def of(cls, lines: Sequence[tuple[np.ndarray, float]], every: float = EVERY_M) -> Beds:
        """`lines`: each road's middle in plan, and its width."""
        xy, along, half, first, last, road = ([np.zeros(s, t)] for s, t in (
            ((0, 2), float), ((0, 2), float), (0, float), (0, bool), (0, bool), (0, int)))
        for k, (line, width) in enumerate(lines):
            line = shapely.LineString(line)
            n = max(int(np.ceil(line.length / every)), 1) + 1
            at = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, line.length, n)))
            step = np.gradient(at, axis=0)
            size = np.linalg.norm(step, axis=1, keepdims=True)
            if line.length < min(every, EVERY_M) or not size.all():
                continue
            ends = np.arange(n)
            for to, value in zip((xy, along, half, first, last, road),
                                 (at, step / size, np.full(n, width / 2), ends == 0, ends == n - 1, np.full(n, k))):
                to.append(value)
        return cls(*(np.concatenate(a) for a in (xy, along, half, first, last, road)), every)

    def standing(self, height, apart=None, laid: Laid | None = None) -> Beds:
        """The same with their middles at the ground's `height` (of points in plan), smoothed. `apart`: how far (m) each point is
        from what stays as it is. `laid`: what a road beside it lies as high as."""
        self.z = np.asarray(height(self.xy), float)
        apart = np.full(len(self.z), np.inf) if apart is None else np.asarray(apart(self.xy), float)
        weight = 1 + HELD * (1 - share(apart, 0.0)) ** 2
        if laid is not None and len(self.z):
            off, at = laid.nearest(self.xy, float(self.half.max()) + BESIDE_M)
            to = at[:, :2] - self.xy
            abreast = np.abs(np.einsum("ij,ij->i", to, self.along)) < np.abs(to[:, 0] * self.along[:, 1] - to[:, 1] * self.along[:, 0])
            on = np.flatnonzero((off < self.half + BESIDE_M) & abreast & (apart > 0) & (np.abs(at[:, 2] - self.z) < DECK_M))
            most = LEAN * off[on] + BANK * np.maximum(off[on] - self.half[on], 0)
            self.z[on] = np.clip(self.z[on], at[on, 2] - most, at[on, 2] + most)
            weight[on] = np.maximum(weight[on], 1 + HOLDS * np.clip((self.half[on] + BESIDE_M - off[on]) / BESIDE_M, 0, 1) ** 2)
        if np.isfinite(self.z).any():
            own = self.z
            self.z = even = self.smooth(weight)(own)
            self.z = self.no_steeper(weight > FIXED)
            i, j, pull, both = self._in_the_way
            i, j, pull = i[~both], j[~both], pull[~both] * np.isfinite(self.z[j[~both]])
            more = np.bincount(i, pull, len(self.z))
            to = np.bincount(i, pull * np.nan_to_num(self.z[j]), len(self.z))
            own = np.where(np.abs(self.z - even) > 0.01, self.z, own)
            self.z = self.smooth(weight + more)((weight * own + to) / (weight + more))
        return self

    @cached_property
    def _joints(self) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """The places where roads meet are one: how many that leaves, which of them each place is, the roads' ends, and the places
        that are another road's as well."""
        ends = np.flatnonzero(self.first | self.last)
        near = self._places.query_ball_point(self.xy[ends], JOINED_M, workers=cpus.count())
        i, j = np.repeat(ends, [len(n) for n in near]), np.concatenate([np.asarray(n, int) for n in near])
        other = (self.road[i] != self.road[j]) | (np.abs(i - j) > 2)  # or where one comes back to itself
        n = len(self.xy)
        count, node = connected_components(sparse.coo_matrix((np.ones(other.sum()), (i[other], j[other])), (n, n)), directed=False)
        return count, node, ends, i[other]

    @cached_property
    def _wide(self) -> np.ndarray:
        """Half the width of the bed at each place: the road's own, but for one that goes on as a wider one. Its bed is as wide where they meet
        and tapers from there (`TAPER`), as a car in the wider one's outer lane would run into its bank otherwise."""
        _, node, ends, _ = self._joints
        out = np.where(self.first[ends], ends + 1, ends - 1)
        way = self.xy[out] - self.xy[ends]
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        order = np.argsort(node[ends], kind="stable")
        wide = self.half.copy()
        for met in np.split(order, np.flatnonzero(np.diff(node[ends[order]])) + 1):
            straight = way[met] @ way[met].T < STRAIGHT
            for k, on in zip(met, straight):
                most = float(self.half[ends[met[on]]].max(initial=0))
                if most > self.half[ends[k]]:
                    k, far = ends[k], int(np.ceil((most - self.half[ends[k]]) * TAPER / self.every))
                    at = np.arange(k, k + far + 1) if self.first[k] else np.arange(k - far, k + 1)
                    at = at[(at >= 0) & (at < len(self.road))]
                    at = at[self.road[at] == self.road[k]]
                    wide[at] = np.maximum(wide[at], most - np.linalg.norm(self.xy[at] - self.xy[k], axis=1) / TAPER)
        return wide

    @cached_property
    def _in_the_way(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Places of a road that lie in another's lanes: the place, the nearest of the other's, how much it weighs that it's as high, and
        whether the other gives way as well. It does where two run side by side, as where a ramp leaves a street at a flat angle. One that crosses a
        wider road, or comes to it, is as high as that is as far as its edge: it's there that a street starts to climb."""
        found = [(np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0, bool))]
        widest = 2 * float(self.half.max(initial=0))
        _, node, _, met_at = self._joints
        order = met_at[np.argsort(node[met_at], kind="stable")]
        roads = np.int64(self.road.max(initial=0)) + 1
        meet = {int(self.road[i] * roads + self.road[j]) for some in np.split(order, np.flatnonzero(np.diff(node[order])) + 1) for i in some for j in some}
        meet = np.array(sorted(meet), np.int64)
        ends = self.xy[self.first], self.xy[self.last]
        by_an_end = np.minimum(*(np.linalg.norm(self.xy - e[self._number], axis=1) for e in ends)) < ABREAST_M
        rank = self.half + np.where(by_an_end, 0, 0.02) - 1e-9 * self.road  # of two as wide, the one that goes on
        for a in range(0, len(self.xy), 100_000):
            here = np.arange(a, min(a + 100_000, len(self.xy)))
            off, j = self._places.query(self.xy[here], k=NEAREST, distance_upper_bound=min(widest, ABREAST_M), workers=cpus.count())
            row, column = np.nonzero(np.isfinite(off))
            i, j, off = here[row], j[row, column], off[row, column]
            by = self.half[i] + self.half[j] - off
            on = (self.road[i] != self.road[j]) & (by > IN_WAY_M) & (node[i] != node[j])
            i, j, by, off = i[on], j[on], by[on], off[on]
            on = np.abs(np.einsum("ij,ij->i", self.xy[i] - self.xy[j], self.along[j])) < 0.75 * self.every
            i, j, by, off = i[on], j[on], by[on], off[on]
            beside = np.abs(np.einsum("ij,ij->i", self.along[i], self.along[j])) > ALIKE
            level = np.nan_to_num(np.interp(np.abs(self.z[i] - self.z[j]), LEVEL_M, (1, 0)))  # one that's much higher has a wall between
            joined = np.isin(self.road[i] * roads + self.road[j], meet)
            within = ~beside & (off < self.half[j]) & (rank[j] > rank[i])
            weight = np.where(beside, TOGETHER * np.clip((by - IN_WAY_M) / (WHOLLY_M - IN_WAY_M), 0, 1) * level, FOLLOWS * np.where(joined, 1, level))
            on = (beside & (i > j) | within) & (weight > 0)
            found.append((i[on], j[on], weight[on], beside[on]))
        return tuple(np.concatenate(k) for k in zip(*found))

    @cached_property
    def _number(self) -> np.ndarray:
        """Which road each place is on, counted from none without a gap."""
        return np.cumsum(self.first) - 1

    def no_steeper(self, fixed: np.ndarray) -> np.ndarray:
        """The middles' heights with no road over `STEEP`, or than its ground is over a longer way: half way between the highest
        that would go down to them all and the lowest that would go up to them all, so that a step is cut at its top and filled at its
        foot by as much. What's `fixed` stays where it is, and the road up to it gives way."""
        count, node, _, _ = self._joints
        k = np.flatnonzero(~self.last)
        a, b, run = node[k], node[k + 1], self._run(k, k + 1)
        known = np.bincount(node, np.isfinite(self.z), count) > 0
        z = np.bincount(node, np.nan_to_num(self.z), count) / np.maximum(np.bincount(node, np.isfinite(self.z), count), 1)
        on = known[a] & known[b] & (a != b)
        a, b, run = a[on], b[on], run[on]
        if not (np.abs(z[b] - z[a]) > STEEP * run).any():
            return self.z
        order = np.argsort(np.concatenate([a, b]), kind="stable")
        to = np.concatenate([b, a])[order]
        at, first = np.unique(np.concatenate([a, b])[order], return_index=True)

        def most(value: np.ndarray) -> np.ndarray:
            """The most of a value there is within half of `STEEP_OVER_M` along the roads."""
            for _ in range(int(np.ceil(STEEP_OVER_M / 2 / self.every))):
                value[at] = np.maximum(value[at], np.maximum.reduceat(value[to], first))
            return value

        climbs = STEEPER * (most(z.copy()) + most(-z)) / STEEP_OVER_M
        grade = np.maximum(most(climbs), STEEP)
        rise = np.minimum(grade[a], grade[b]) * run
        if not (np.abs(z[b] - z[a]) > rise).any():
            return self.z
        # Each pair of places once, by the shorter way, and one more place that leads to them all.
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        order = np.lexsort((rise, hi, lo))
        once = np.concatenate([[True], (np.diff(lo[order]) != 0) | (np.diff(hi[order]) != 0)])
        lo, hi, rise = lo[order][once], hi[order][once], rise[order][once]

        def under(value: np.ndarray, only: np.ndarray) -> np.ndarray:
            """The highest that's over none of the values and nowhere too steep."""
            least = value[only].min() - 1.0  # no way has a length of nothing
            ways = sparse.coo_matrix((np.concatenate([rise, value[only] - least]), (np.concatenate([lo, np.full(only.sum(), count)]),
                                      np.concatenate([hi, np.flatnonzero(only)]))), (count + 1, count + 1)).tocsr()
            return dijkstra(ways, directed=False, indices=count)[:count] + least

        out = (under(z, known) - under(-z, known)) / 2
        still = np.zeros(count, bool)
        still[node[fixed & np.isfinite(self.z)]] = True
        if still.any():
            top, low = under(z, still), -under(-z, still)  # endless for a road that nothing fixed leads to
            between = low > top
            out = np.clip(out, low, np.maximum(low, top))
            out[between] = (low[between] + top[between]) / 2
            out[still] = z[still]
        return np.where(np.isfinite(self.z), out[node], self.z)

    def smooth(self, weight: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        """What takes the short humps and dips out of the middles' heights: the line that stays near them and bends least (Whittaker's),
        over the whole network, so that it goes on where one road ends on another, and is as high as a road that it runs in the lanes of. `weight`:
        how much each counts."""
        known = np.isfinite(self.z)
        count, node, ends, met_at = self._joints
        # How much the line bends at each: from one place to the next but one, and from a road's end on into the straightest way.
        k = np.flatnonzero(~self.first & ~self.last)
        bends = [np.column_stack([node[k - 1], node[k], node[k + 1], self._run(k - 1, k), self._run(k, k + 1)])]
        out = np.where(self.first[ends], ends + 1, ends - 1)  # the place before each end
        ways: dict[int, list[tuple[int, np.ndarray, float]]] = {}
        met = np.flatnonzero(np.isin(node, node[met_at]) & ~self.first & ~self.last)  # and a road that goes on past it is two ways
        for here, there in (*zip(ends, out), *zip(met, met - 1), *zip(met, met + 1)):
            run = max(float(np.linalg.norm(self.xy[there] - self.xy[here])), EVERY_M / 4)
            ways.setdefault(int(node[here]), []).append((int(there), (self.xy[there] - self.xy[here]) / run, run))
        for here, at in ways.items():
            for there, way, run in at if len(at) > 1 else ():
                on, back, far = min((float(w @ way), t, r) for t, w, r in at)
                if on < STRAIGHT:
                    bends.append(np.array([[node[there], here, node[back], run, far]]))
        a, c, b, before, after = np.concatenate(bends).T
        rows = np.arange(len(a))
        bend = sparse.coo_matrix((np.concatenate([1 / before, 1 / after, -1 / before - 1 / after]),
                                  (np.tile(rows, 3), np.concatenate([a, b, c]).astype(int))), (len(rows), count)).tocsr()
        weight = np.where(known, weight, 1e-6)
        total = np.bincount(node, weight, count)
        i, j, pull, both = self._in_the_way
        i, j, pull = node[i[both]], node[j[both]], pull[both]
        level = sparse.coo_matrix((np.concatenate([pull, pull, -pull, -pull]), (np.concatenate([i, j, i, j]), np.concatenate([i, j, j, i]))), (count, count))
        solve = splu((sparse.diags(total) + level + (WAVE_M / (2 * np.pi)) ** 4 / self.every**2 * (bend.T @ bend)).tocsc())
        return lambda z: np.where(known, solve.solve(np.bincount(node, weight * np.where(known, z, 0), count))[node], np.nan)

    def _run(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.maximum(np.linalg.norm(self.xy[b] - self.xy[a], axis=1), EVERY_M / 4)

    def levelled(self, points: np.ndarray, apart: np.ndarray, wider: float = 0.0) -> np.ndarray:
        """The heights of `points` (x, y, z) after it. `apart`: how far (m) each is from what stays as it is, 0 for one that does
        itself; `wider`: how far past the road's edge its camber goes on, which on a coarse grid is a square."""
        out = np.array(points[:, 2], float)
        if not len(self.xy) or not len(points):
            return out
        most = float(self._wide.max()) + wider + REACH_M
        off, i = self._places.query(points[:, :2], distance_upper_bound=most, workers=cpus.count())
        at = np.flatnonzero((apart > 0) & np.isfinite(out) & np.isfinite(off))
        at = at[np.isfinite(self.z[i[at]])]
        off, i = off[at], i[at]
        edge = self._wide[i] + wider
        on = np.einsum("ij,ij->i", points[at, :2] - self.xy[i], self.along[i])
        middle = self.z[i] + self.grade[i] * np.clip(on, -self.every, self.every)
        room = CAMBER * np.minimum(off, edge) + BANK * np.maximum(off - edge, 0)
        now = middle + np.clip(out[at] - middle, -room, room)
        out[at] += np.clip((edge + REACH_M - off) / (REACH_M / 2), 0, 1) * share(apart[at], off - edge) * (now - out[at])
        return out

    @cached_property
    def _places(self) -> cKDTree:
        return cKDTree(self.xy)

    @property
    def grade(self) -> np.ndarray:
        """How steeply each road climbs along itself, at each of its places."""
        up = np.zeros(len(self.z))
        same = ~self.last[:-1]
        up[:-1][same] = (np.diff(self.z) / np.maximum(np.linalg.norm(np.diff(self.xy, axis=0), axis=1), 1e-6))[same]
        up[self.last] = up[np.flatnonzero(self.last) - 1]
        return np.clip(np.nan_to_num(up), -MOST_GRADE, MOST_GRADE)

