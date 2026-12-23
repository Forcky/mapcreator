"""A route preview that turns back on itself, put right where the person's points allow it.

No build accepts a route that drives road twice, makes a U-turn or takes a corner of 150 degrees, so the preview refuses
one. But most aren't what the person asked for: they're what a router makes of a click a few metres out. A survey of
random routes (`scripts/route_survey.py`, Dec 2026) found 18% of plain two-point routes refused, nearly all for one of
these:

- a start or finish on the far side of a divided or one-way road, so the route drives off the wrong way and turns round;
- a point just inside a side street, so the route drives in and straight back out;
- a corner between two roads that meet in a narrow V, which the router, counting only distance, takes.

A point says where the road should go, to within the width of a finger on the map. So the route has to pass within
PASS_M of each point, not touch it: `ease` starts the track where the route comes back past the start, ends it where
it last passes the finish before the turn, leaves out a point the route passes without it, and asks the router for a way that doesn't use a
corner no car can take. Each change is routed again and judged by the same checks as any preview, and nothing about them
is loosened. If no change gives a route a build accepts, the person gets the first answer: what's wrong, and where.

The preview then carries the points as moved (`waypoints`, which the page and `api.submit_job` build from) and a line
for the person about each change (`eased`), and the map draws the route as it will be built.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence

import numpy as np
from scipy.spatial import cKDTree

from mapcreator.core.centreline import cumulative
from mapcreator.job import Waypoint

log = logging.getLogger(__name__)

# How near a point the route must pass for the point to have been followed.
PASS_M = 50.0
# A moved start or finish stands at least this far from the turn it leaves out.
CLEAR_M = 10.0
# The most road a moved start or finish may leave out: past that it isn't a stray click. On a route that finishes this
# near its start, it's a share of the route as well, or a drive out and round would be cut to nothing.
SKIP_MAX_M = 1500.0
LOOP_M = 150.0
LOOP_SKIP_SHARE = 0.3
# A way round a corner may be this much longer than the route that took it.
ROUND_SHARE, ROUND_M = 1.25, 1000.0
# A turn this close to the last one hasn't been put right.
SAME_TURN_M = 5.0
# A way round a turn that comes back beside itself, the other way, within BESIDE_M for BESIDE_RUN_M more of the route
# than before has only turned round further on: at the next gap in a divided road's median, say (Darwin, Dec 2026).
BESIDE_M, BESIDE_RUN_M, BESIDE_STEP_M = 30.0, 100.0, 10.0
# How far past a corner the road it turns into is kept off (`_changes`).
CORNER_M = 15.0
# Router requests, the first aside, and how long to go on asking: someone is dragging a marker about.
MAX_ASKS = 10
BUDGET_S = 4.0

START_MOVED = ("The start has moved to the nearest place the route passes it going your way, because the route would "
               "have had to turn round to begin at the point.")
FINISH_MOVED = ("The track ends where it first passes the finish, because the route would have had to turn round to "
                "reach the point.")
OTHER_WAY = "The route goes a slightly longer way, because the shortest has a corner too sharp for a car."

# (waypoints, spots a route may not turn at) -> the preview. Raises where there's no route.
Route = Callable[[Sequence[Waypoint], Sequence[tuple[float, float]]], dict]


def passed_message(n: int) -> str:
    return f"Point {n} is just off the road, so the route passes it without turning in."


class _Line:
    """A preview's line in metres, sampled every STEP_M, to measure along."""

    STEP_M = 2.0

    def __init__(self, preview: dict, to_xy):
        c = np.array(preview["coordinates"], dtype=float)
        xy = np.column_stack(to_xy.transform(c[:, 0], c[:, 1]))
        s = cumulative(xy)
        self.length = float(s[-1])
        self.nodes = s
        self.s = np.unique(np.concatenate([s, np.arange(0.0, self.length, self.STEP_M)]))
        self.xy = np.column_stack([np.interp(self.s, s, xy[:, k]) for k in (0, 1)])
        self._lonlat = c

    def _gap(self, p: np.ndarray, lo: float, hi: float) -> np.ndarray:
        gap = np.hypot(*(self.xy - p).T)
        gap[(self.s < lo) | (self.s > hi)] = np.inf
        return gap

    def nearest(self, p: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
        """(metres along, distance) of the place between `lo` and `hi` metres along nearest `p`."""
        gap = self._gap(p, lo, hi)
        k = int(np.argmin(gap))
        return float(self.s[k]), float(gap[k])

    def first_within(self, p: np.ndarray, within_m: float, after: float) -> float | None:
        """Where the line first comes within `within_m` of `p`, from `after` metres along."""
        near = np.flatnonzero(self._gap(p, after, self.length) <= within_m)
        return float(self.s[near[0]]) if len(near) else None

    def at(self, m: float) -> Waypoint:
        return Waypoint(lon=round(float(np.interp(m, self.nodes, self._lonlat[:, 0])), 7),
                        lat=round(float(np.interp(m, self.nodes, self._lonlat[:, 1])), 7))


def ease(route: Route, waypoints: Sequence[Waypoint], to_xy, errors: tuple[type[Exception], ...]) -> dict:
    """The preview for `waypoints`, eased where it turns back (module notes). `route` asks the router; `errors` are
    what it raises where there's no route."""
    first = route(waypoints, ())
    if "turns_back" not in first or "too_short" in first:
        return first
    started = time.monotonic()
    points = [(i, w) for i, w in enumerate(waypoints)]  # with the number the person knows each by
    preview, notes, avoid, asks = first, [], [], 0
    needed = set()  # points no route without them passes: not worth asking about at the next turn
    while "turns_back" in preview:
        turn = preview["turns_back"]
        found = None
        for new_points, new_avoid, note in _changes(preview, points, avoid, needed, to_xy):
            if asks >= MAX_ASKS or time.monotonic() - started > BUDGET_S:
                return first
            asks += 1
            try:
                got = route([w for _, w in new_points], new_avoid)
            except errors:
                continue
            if "too_short" in got:
                continue
            if not _follows(got, new_points, waypoints, to_xy):
                needed |= {i for i, _ in points} - {i for i, _ in new_points}
                continue
            if len(new_avoid) > len(avoid) and got["length_m"] > first["length_m"] * ROUND_SHARE + ROUND_M:
                continue
            if len(new_avoid) > len(avoid) and _beside_m(got, to_xy) > _beside_m(first, to_xy) + BESIDE_RUN_M:
                continue
            again = got.get("turns_back")
            if again is not None and _apart(again, turn, to_xy) < SAME_TURN_M:
                continue
            if found is None or again is None:
                found = (got, new_points, new_avoid, note)
            if again is None:
                break
        if found is None:
            return first
        preview, points, avoid, note = found
        if note not in notes:
            notes.append(note)
    log.info("route preview eased: %d changes, %d more requests", len(notes), asks)
    return {**preview, "eased": notes, "waypoints": [{"lon": w.lon, "lat": w.lat} for _, w in points]}


def _changes(preview: dict, points: list, avoid: list, needed: set, to_xy):
    """The changes to try for a preview that turns back, likeliest first: (points, spots to avoid, the note)."""
    line = _Line(preview, to_xy)
    total = line.length
    turn = min(float(preview["turns_back"]["along_m"]), total)
    xy = _xy([w for _, w in points], to_xy)
    loop = np.hypot(*(xy[-1] - xy[0])) < LOOP_M
    skip = min(SKIP_MAX_M, LOOP_SKIP_SHARE * total) if loop else SKIP_MAX_M
    # Where the route is at each point, in order.
    at = [0.0]
    for p in xy[1:-1]:
        at.append(line.nearest(p, at[-1], total)[0])
    at.append(total)
    # A point the route turns at. If the route doesn't pass it anyway, `_follows` says so.
    for i in sorted(range(1, len(points) - 1), key=lambda i: abs(at[i] - turn))[:2]:
        if points[i][0] in needed:
            continue
        yield points[:i] + points[i + 1:], avoid, passed_message(points[i][0] + 1)
    m, d = line.nearest(xy[0], turn + CLEAR_M, min(skip, at[1]))
    if d <= PASS_M:
        yield [(points[0][0], line.at(m)), *points[1:]], avoid, START_MOVED
    m, d = line.nearest(xy[-1], max(total - skip, at[-2]), turn - CLEAR_M)
    if d <= PASS_M:
        yield [*points[:-1], (points[-1][0], line.at(m))], avoid, FINISH_MOVED
    # On the road the corner turns into, not the one it leaves.
    ahead = line.nodes[line.nodes > turn + 0.2]
    if len(ahead):
        spot = line.at(min((turn + float(ahead[0])) / 2, turn + CORNER_M))
        yield points, [*avoid, (spot.lon, spot.lat)], OTHER_WAY


def _follows(preview: dict, points: list, asked: Sequence[Waypoint], to_xy) -> bool:
    """Whether a route still goes where the person's points say: it starts and finishes within PASS_M of theirs, and
    passes that near each of the others, in order. A point that wasn't changed is the router's to judge: it may move
    one further onto a road than that (`job.MAX_SNAP_M`)."""
    line = _Line(preview, to_xy)
    xy = _xy(asked, to_xy)
    kept = {i for i, w in points if w == asked[i]}
    last = len(asked) - 1
    if 0 not in kept and np.hypot(*(line.xy[0] - xy[0])) > PASS_M:
        return False
    if last not in kept and np.hypot(*(line.xy[-1] - xy[-1])) > PASS_M:
        return False
    after = 0.0
    for i in range(1, last):
        m = line.first_within(xy[i], PASS_M, after)
        if m is not None:
            after = m
        elif i not in kept:
            return False
    return True


def _beside_m(preview: dict, to_xy) -> float:
    """How much of a route runs back beside another part of itself (BESIDE_M), the opposite way."""
    line = _Line(preview, to_xy)
    s = np.arange(0.0, line.length, BESIDE_STEP_M)
    xy = np.column_stack([np.interp(s, line.s, line.xy[:, k]) for k in (0, 1)])
    if len(xy) < 3:
        return 0.0
    d = np.gradient(xy, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    pairs = cKDTree(xy).query_pairs(BESIDE_M, output_type="ndarray")
    a, b = pairs[:, 0], pairs[:, 1]
    back = (np.abs(s[a] - s[b]) > 2 * BESIDE_M) & ((d[a] * d[b]).sum(axis=1) < -0.9)
    return float(len(np.unique(np.maximum(a, b)[back])) * BESIDE_STEP_M)


def _xy(points: Sequence[Waypoint], to_xy) -> np.ndarray:
    return np.column_stack(to_xy.transform([w.lon for w in points], [w.lat for w in points]))


def _apart(a: dict, b: dict, to_xy) -> float:
    (ax, bx), (ay, by) = to_xy.transform([a["lon"], b["lon"]], [a["lat"], b["lat"]])
    return float(np.hypot(ax - bx, ay - by))
