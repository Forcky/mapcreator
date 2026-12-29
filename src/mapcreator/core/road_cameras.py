"""Trackside cameras for the game's replays on any road that isn't a race track: `data/cameras.ini`, a set per layout.

A race track's are `core.race.cameras`, which also says what's known of the file. These go by the same rule, and
**every place is an estimate** in the same way: a camera by each bend, one at the start and one at the finish, and more
between them so that none has more than MAX_GAP_M to itself. Each shows the cars coming and a little of them going, then
hands over to the next.

A country road differs from a race track in what stands beside it. Of the places within reach, a camera takes the one
that sees most of its stretch over the ground as built, past the buildings and past the trees, and none stands in a
tree or a building. In dense forest that is often the road's own verge.

Places are metres along the layout's AI line, which is what the file's fractions go by.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from mapcreator.core import race
from mapcreator.core.ai_line import AiLine
from mapcreator.core.layout import RoadModel
from mapcreator.core.race import cameras
from mapcreator.core.scene import LocalFrame
from mapcreator.core.treefx import TreeModel

FORMAT_VERSION = 1
FILE = cameras.FILE
APART_M = cameras.CORNERS_APART_M  # bends nearer than this share a camera
MAX_GAP_M = cameras.MAX_GAP_M
CAMERAS_MAX = 200  # about: on a long road both of those grow, so that there are no more
SEEN_LEAST = 0.6  # a camera seeing less of its stretch than this gets another before it, halfway to the last one,
HELPER_APART_M = 70.0  # where that leaves them this far apart
SEEN_NONE = 0.1  # one seeing no more than this, as on the hill over a tunnel, isn't used: the next ones show its ends
RUN_OFF_M = 100.0  # a run-off after the finish longer than this has a camera at its end
AFTER_M = cameras.AFTER_M  # a camera keeps a car this long after it passes, or a third of the way to the next
ALONG_M = (0.0, 20.0, -20.0, 40.0, -40.0)  # places tried: along the road from the bend,
OUT_M = (3.5, 6.0, 10.0, 15.0)  # out from its edge: the nearest is on the verge, before the first trees,
UP_M = (3.0, 5.0)  # and over the ground, or over the road beside a bridge or a drop:
BELOW_M = 1.0  # no camera is stood on ground further below the road than this
ROAD_CLEAR_M = 3.0  # from the edge of any other part of the road, as where a hairpin comes back
TREE_CLEAR_M = 2.5  # nearer a trunk or leaves than this, they fill much of the view: a place there
BY_TREE = 0.6  # loses this much, as much as seeing 15% less of its stretch
FROM_M = 14.0  # how near the cars pass at best
FRAME_M = 6.0  # what a view is high, at the car
CAR_M = 0.6  # the height looked at, over the AI line
SAMPLE_M = 20.0
RAY = np.linspace(0.08, 0.9, 10)
VIEWS_AT_ONCE = 2_000_000  # views times trees worked out together: about 0.2 GB
TRUNK_M = 0.7  # a view passing this near a trunk's middle is hidden by it
LEAVES_FROM, LEAVES_OUT = 2.0, 90.0  # a crown starts above this percentage of its leaves and reaches past this many

Height = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Surroundings:
    """What stands round the road, in the region's metres. `ground` and `roofs` give a height at (e, n), NaN for none;
    `plants` is (n, 5), upright cylinders that hide what's behind them: (e, n, radius, bottom, top)."""

    ground: Height
    roofs: Height | None = None
    plants: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))


def crown(model: TreeModel) -> tuple[float, float, float]:
    """Where the leaves of a tree or bush are, drawn at size 1: (bottom, top, reach from the trunk), in metres."""
    leaves = np.vstack([g.pos for name, g in model.lods[0].items() if name != "bark"])
    out = np.hypot(leaves[:, 0], leaves[:, 2])
    return (float(np.percentile(leaves[:, 1], LEAVES_FROM)), float(leaves[:, 1].max()),
            float(np.percentile(out, LEAVES_OUT)))


def plants(foot: np.ndarray, crowns: np.ndarray, size: np.ndarray, width: np.ndarray) -> np.ndarray:
    """`Surroundings.plants` of trees standing at `foot` (n, 3), each with its model's `crown` (n, 3) and the `size` and
    `width` it's drawn at: a trunk and a crown each."""
    low, high, reach = (crowns * size[:, None]).T
    z = foot[:, 2]
    trunks = np.column_stack([foot[:, :2], np.full(len(foot), TRUNK_M), z, z + high])
    return np.vstack([trunks, np.column_stack([foot[:, :2], reach * width, z + low, z + high])])


class _Trees:
    """`Surroundings.plants`, to be found by place."""

    def __init__(self, own: np.ndarray):
        self.own, self.tree, self.reach = own, cKDTree(own[:, :2]), float(own[:, 2].max())

    def near(self, points: np.ndarray, more: float = 0.0) -> np.ndarray:
        """Those that may reach within `more` of any of `points`, or of a line between two."""
        middle = (points.min(axis=0) + points.max(axis=0)) / 2
        return self.own[self.tree.query_ball_point(middle, np.hypot(*(points - middle).T).max() + self.reach + more)]

    def beside(self, points: np.ndarray) -> np.ndarray:
        """Which of `points` (n, 3) stand within TREE_CLEAR_M of one."""
        by, z = self.near(points[:, :2], TREE_CLEAR_M), points[:, 2:]
        near = np.linalg.norm(points[:, None, :2] - by[None, :, :2], axis=2) < by[:, 2] + TREE_CLEAR_M
        return (near & (z > by[:, 3] - TREE_CLEAR_M) & (z < by[:, 4] + TREE_CLEAR_M)).any(axis=1)


class _Drive:
    """A layout as its AI line runs: metres along that line, from 0 to `length`."""

    def __init__(self, road: RoadModel, line: AiLine, frame: LocalFrame):
        self.road, self.closed = road, road.closed
        self.at, self.along = np.asarray(line.station, float), np.asarray(line.length, float)
        pos = np.column_stack(frame.from_ac(np.asarray(line.pos, float)))
        if road.closed:  # on to its first point again
            self.at = np.append(self.at, self.at[0] + road.length)
            self.along, pos = np.append(self.along, line.lap), np.vstack([pos, pos[:1]])
        self.pos, self.length = pos, float(self.along[-1])

    def on(self, station: float) -> float:
        """How far along the line a place on the road is."""
        d = float(station)
        if self.closed:
            d = self.at[0] + (d - self.at[0]) % self.road.length
        return float(np.interp(d, self.at, self.along))

    def points(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float) % self.length if self.closed else np.asarray(x, float)
        return np.column_stack([np.interp(x, self.along, v) for v in self.pos.T])

    def beside(self, x: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        """The road's middle at `x`, the way to its left, and its half-widths to the left and right."""
        if self.closed:
            x %= self.length
        r, d = self.road, float(np.interp(np.clip(x, 0.0, self.length), self.along, self.at))
        if self.closed:
            d %= r.length
        i = int(np.clip(np.searchsorted(r.d, d), 1, len(r.d) - 1))
        i -= d - r.d[i - 1] < r.d[i] - d
        h = float(r.heading[i])
        return (np.array([r.e[i], r.n[i], r.z[i]]), np.array([-math.sin(h), math.cos(h)]), float(r.half_left[i]),
                float(r.half_right[i]))


def places(drive: _Drive, gates: Sequence[float]) -> list[float]:
    """Where along the line the cameras go: at the start and the finish (`gates`, metres along the road; a circuit's
    line, which is its end too), by the bends between, then evenly between those far apart."""
    road, total = drive.road, drive.length
    apart, gap = max(APART_M, total / CAMERAS_MAX), max(MAX_GAP_M, total / CAMERAS_MAX)
    first, last = (0.0, total) if drive.closed else (drive.on(gates[0]), drive.on(gates[-1]))
    at = [first]
    for x in sorted(drive.on(c.apex_m) for c in race.corners(road.d, road.curvature, float(gates[0]), road.closed)):
        if x - at[-1] >= apart and last - x >= apart:
            at.append(x)
    at += [last] * (last > at[-1]) + [total] * (total - last > RUN_OFF_M)  # and one where the cars come to a stop
    out = [first]
    for a, b in zip(at, at[1:]):
        n = math.ceil((b - a) / gap)
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return out[1:] if drive.closed and len(out) > 1 else out  # the start line's camera is the last one's


def _stretches(at: list[float], drive: _Drive) -> list[tuple[float, float]]:
    """What each camera shows, end to end: from 0 to the line's end, or on a circuit round to where it began."""
    n = len(at)
    if drive.closed:
        gaps = [at[(k + 1) % n] - at[k] + (drive.length if k == n - 1 else 0.0) for k in range(n)]
        to = [x + min(AFTER_M, g / 3) for x, g in zip(at, gaps)]
        return [(to[k - 1] - (drive.length if k == 0 else 0.0), to[k]) for k in range(n)]
    to = [x + min(AFTER_M, (after - x) / 3) for x, after in zip(at, at[1:])]
    return list(zip([0.0, *to], [*to, drive.length]))


def _spots(drive: _Drive, x: float, near: Surroundings, road: cKDTree) -> np.ndarray:
    """The places a camera could stand for the cars passing `x`: (n, 3)."""
    found = []
    for along in ALONG_M:
        mid, left, half_left, half_right = drive.beside(x + along)
        for side, half in ((1.0, half_left), (-1.0, half_right)):
            found += [(*(mid[:2] + left * side * (half + out)), mid[2]) for out in OUT_M]
    spots = np.array(found)
    half = np.maximum(drive.road.half_left, drive.road.half_right)
    gap, i = road.query(spots[:, :2])
    ok = gap - half[i] >= ROAD_CLEAR_M
    if near.roofs is not None:
        ok &= ~np.isfinite(near.roofs(spots[:, 0], spots[:, 1]))
    spots = spots[ok]
    if not len(spots):
        return spots
    spots[:, 2] = np.fmax(near.ground(spots[:, 0], spots[:, 1]), spots[:, 2] - BELOW_M)
    return np.vstack([spots + [0.0, 0.0, up] for up in UP_M])


def _seen(cams: np.ndarray, cars: np.ndarray, near: Surroundings, trees: _Trees | None) -> np.ndarray:
    """The share of `cars` in sight of each of `cams`."""
    way = cars[None] - cams[:, None]
    clear = np.ones(way.shape[:2], bool)
    if trees is not None:
        ends = np.vstack([cams, cars])
        by = trees.near(ends[:, :2])
        by = by[(by[:, 3] < ends[:, 2].max()) & (by[:, 4] > ends[:, 2].min())]
        # A few trees at a time, and only for the views none has hidden yet: past a tunnel one camera has the cars of
        # kilometres, and through a wooded city all of them at once took 13 GB (Sydney's M4, Dec 2026).
        k = 0
        while k < len(by):
            i, j = np.nonzero(clear)
            if not len(i):
                break
            some = by[k:k + max(VIEWS_AT_ONCE // len(i), 1)]
            k += len(some)
            flat = way[i, j, :2]
            to = some[None, :, :2] - cams[i, None, :2]
            t = np.einsum("ci,cpi->cp", flat, to) / np.maximum((flat ** 2).sum(axis=1), 1e-6)[:, None]
            t = np.clip(t, 0.0, 1.0)
            gap = to - t[..., None] * flat[:, None]
            z = cams[i, None, 2] + t * way[i, j, 2:]  # the height the view passes each at its nearest
            clear[i, j] = ~(((gap ** 2).sum(axis=2) < some[:, 2] ** 2) & (z > some[:, 3]) & (z < some[:, 4])).any(axis=1)
    i, j = np.nonzero(clear)
    rays = cams[i, None] + way[i, j, None] * RAY[None, :, None]
    over = np.asarray(near.ground(rays[..., 0], rays[..., 1]), float)
    if near.roofs is not None:
        over = np.fmax(over, near.roofs(rays[..., 0], rays[..., 1]))
    clear[i, j] = ~(np.where(np.isfinite(over), over, -np.inf) > rays[..., 2]).any(axis=1)
    return clear.mean(axis=1)


def plan(road: RoadModel, line: AiLine, gates: Sequence[float], near: Surroundings, frame: LocalFrame) -> list[dict]:
    """One layout's cameras in the order it passes them: `at`, `look` (the middle of the stretch), `from` and `to`
    (metres along the AI line), the share of the stretch `seen` and the narrowest and widest `fov`. `gates`: the
    layout's timing gates, metres along the road."""
    drive = _Drive(road, line, frame)
    centre = cKDTree(np.column_stack([road.e, road.n]))
    trees = _Trees(near.plants) if len(near.plants) else None

    @functools.cache
    def camera(x: float, a: float, b: float) -> dict | None:
        """The best one for the cars from `a` to `b` that pass it at `x`, or None with no room beside the road."""
        cams = _spots(drive, x, near, centre)
        if not len(cams):
            return None
        cars = drive.points(np.linspace(a, b, max(int((b - a) / SAMPLE_M), 2) + 1)) + [0.0, 0.0, CAR_M]
        far = np.linalg.norm(cars[None] - cams[:, None], axis=2)
        seen = _seen(cams, cars, near, trees)
        score = 4 * seen - np.abs(far.min(axis=1) - FROM_M) / 20
        if trees is not None:
            score -= BY_TREE * trees.beside(cams)
        k = int(np.argmax(np.round(score, 9)))
        return {"at": cams[k], "look": drive.points(np.array([(a + b) / 2]))[0], "from": a, "to": b,
                "seen": float(seen[k]), "fov": (cameras.fov(far[k].max(), cameras.FOV_FAR, FRAME_M),
                                                cameras.fov(far[k].min(), cameras.FOV_NEAR, FRAME_M))}

    at = places(drive, gates)
    found = [camera(x, *ab) for x, ab in zip(at, _stretches(at, drive))]
    before = [at[-1] - drive.length if drive.closed else None, *at[:-1]]
    more = [(p + x) / 2 % drive.length for p, x, v in zip(before, at, found)
            if v is not None and v["seen"] < SEEN_LEAST and p is not None and x - p >= 2 * HELPER_APART_M]
    if more:  # where trees or a bank hide the cars, one more on the way to it
        at = sorted([*at, *more])
        found = [camera(x, *ab) for x, ab in zip(at, _stretches(at, drive))]
    seeing = [x for x, v in zip(at, found) if v is None or v["seen"] > SEEN_NONE]
    if 0 < len(seeing) < len(at):
        at = seeing
        found = [camera(x, *ab) for x, ab in zip(at, _stretches(at, drive))]
    out: list[dict] = []
    begin = None
    for v, (a, _) in zip(found, _stretches(at, drive)):
        if v is None:  # the next one takes the cars from here
            begin = a if begin is None else begin
            continue
        out.append(v if begin is None else {**v, "from": begin})
        begin = None
    if begin is not None and out:
        out[-1] = {**out[-1], "to": drive.length}
    return out


def write(views: list[dict], line: AiLine, closed: bool, frame: LocalFrame) -> str | None:
    """`data/cameras.ini` of `plan`'s cameras, or None without any. A circuit's camera over the start line is written
    twice, first and last (`core.race.cameras`)."""
    if not views:
        return None
    total = line.lap if closed else float(line.length[-1])
    parts = []
    for v in views:
        for shift in (0.0, total, -total) if closed else (0.0,):
            a, b = max(v["from"] + shift, 0.0), min(v["to"] + shift, total)
            if b - a > 1e-6:
                parts.append((a / total, b / total, v))
    parts.sort(key=lambda p: p[0])
    ends = [round(b, 5) for _, b, _ in parts[:-1]] + [1.0]
    return cameras.document([(frame.to_ac(*v["at"]), frame.to_ac(*v["look"]), v["fov"], a, b)
                             for (_, _, v), a, b in zip(parts, [0.0, *ends], ends) if b > a])
