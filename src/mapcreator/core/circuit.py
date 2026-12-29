"""Closed circuits: a loop of road, kept as a line whose last station is its first.

Every stage was written for a road with two ends. A circuit keeps that shape: the line starts and finishes at the
seam, a place on a plain straight chosen by `seam`, and its first and last stations are the same point of the same
road, to the last bit. So the stages read it as they read any road, and only what would tell the two ends apart is
handled here and where a stage says so: smoothing (`Wrap`: a stretch of road from beyond each end is put on before the
filter and cut off after), values made row by row (`closed`), and distances between two parts of the line (`gap`).

The route stage refuses a loop that meets itself (`crosses_itself`), at a junction or over a bridge: a lap would then
have two roads at one place, which the ground, the gates and the AI line can't tell apart. A race track known to pass
over itself on a bridge is the exception (docs/race-tracks.md, "A lap that passes over itself").
"""

from __future__ import annotations

import numpy as np
import shapely

from mapcreator.core.centreline import CORNER_MIN_DEG, cumulative

# A road that meets itself this short a way along is a point's own splice into the line, not a crossing.
MEETS_GAP_M = 5.0
SAME_PLACE_M = 0.05  # two points nearer than this are one node (as `crossings.SAME_POINT_M`)
UNRINGED_M = 5e-7  # within `is_closed`'s tolerance

DRIVEN_TWICE_M = 1.0

SEAM_STEP_M = 2.0
SEAM_CORNER_M = 20.0  # no corner this near the seam: its arc has to end before the line does
SEAM_STRAIGHT_M = 15.0  # and the road turns no more than SEAM_TURN_DEG in all this far either side
SEAM_TURN_DEG = 20.0
# The grids of both directions stand within this of the seam, so a seam with straighter, emptier road here is better.
SEAM_GRID_M = 60.0
# What a worse place costs, in metres further from the person's first point.
SEAM_TURN_COST_M = 4.0  # per degree the road turns within SEAM_GRID_M
SEAM_JUNCTION_COST_M = 60.0  # per side road, signal or crossing within SEAM_GRID_M

WRAP_M = 1000.0  # road put on beyond each end before a filter: five of the longest cutoff (`profile`, 200 m)
MATCH_M = 40.0  # what's left between the two ends after a filter is taken out over this far either side


def gap(a, b, length: float, closed: bool):
    """The distance along the road between stations `a` and `b`: the shorter way round on a circuit."""
    d = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    return np.minimum(d, length - d) if closed else d


def is_closed(xy: np.ndarray, tol_m: float = 1e-6) -> bool:
    """Whether a line's last point is its first."""
    return len(xy) > 3 and float(np.hypot(*(np.asarray(xy[-1]) - np.asarray(xy[0])))) <= tol_m


def unringed(xy: np.ndarray) -> np.ndarray:
    """The line as it is, but a closed lap that passes over itself ends half a micrometre short: closed to `is_closed`,
    no ring to GEOS. It takes a closed line for a ring round an area, and one shaped like an 8 has no inside: 150 m round
    PF International's kart track left out part of the track (GEOS 3.14, Dec 2026)."""
    xy = np.array(xy, dtype=float)
    if not is_closed(xy) or shapely.is_simple(shapely.LineString(xy)):
        return xy
    back = xy[-2] - xy[-1]
    xy[-1] += back / np.hypot(*back) * UNRINGED_M
    return xy


def roll(xy: np.ndarray, seg_way: np.ndarray, at_m: float) -> tuple[np.ndarray, np.ndarray]:
    """The closed polyline started again `at_m` along, with each segment's way kept: a new point is put there unless
    one stands within a centimetre."""
    xy, seg_way = np.asarray(xy, dtype=float), np.asarray(seg_way)
    s = cumulative(xy)
    at_m = float(at_m) % float(s[-1])
    k = int(np.clip(np.searchsorted(s, at_m, side="right") - 1, 0, len(xy) - 2))
    if at_m - s[k] < 0.01 or s[k + 1] - at_m < 0.01:
        k += int(at_m - s[k] >= 0.01)
        if k in (0, len(xy) - 1):  # it starts there already
            return xy, seg_way
        start, before, after = xy[k], k, k
    else:
        start = xy[k] + (xy[k + 1] - xy[k]) * (at_m - s[k]) / (s[k + 1] - s[k])
        before, after = k + 1, k
    # From the new start to the old end, then from the old start (the same point) round to the new start.
    tail = xy[after + 1:]
    head = xy[1:before]
    out = np.vstack([start[None], tail, head, start[None]])
    ways = np.concatenate([seg_way[after:], seg_way[:before]])
    keep = np.concatenate([[True], np.hypot(*np.diff(out, axis=0).T) > 1e-6])
    out, ways = out[keep], ways[keep[1:]]
    out[-1] = out[0]
    return out, ways


def driven_twice(xy: np.ndarray, at_m: np.ndarray) -> np.ndarray:
    """Whether a closed line has another part of itself within DRIVEN_TWICE_M of each place `at_m` along it, as up a
    side road and back. Started there, the line would begin half way round its own turn back, and hide it."""
    import shapely

    xy, at_m = np.asarray(xy, dtype=float), np.asarray(at_m, dtype=float)
    s = cumulative(xy)
    length = float(s[-1])
    places = shapely.points(np.interp(at_m, s, xy[:, 0]), np.interp(at_m, s, xy[:, 1]))
    segments = shapely.linestrings(np.stack([xy[:-1], xy[1:]], axis=1))
    i, k = shapely.STRtree(segments).query(places, predicate="dwithin", distance=DRIVEN_TWICE_M)
    before, after = (s[k] - at_m[i]) % length, (at_m[i] - s[k + 1]) % length  # to the segment, either way round
    on_it = (at_m[i] >= s[k]) & (at_m[i] <= s[k + 1])
    out = np.zeros(len(at_m), dtype=bool)
    out[i[~on_it & (np.minimum(before, after) > MEETS_GAP_M)]] = True
    return out


def longest_segment_middle(xy: np.ndarray) -> float:
    """The middle of the line's longest segment on road it drives once, in metres along: a place to start a loop where
    nothing happens."""
    s = cumulative(np.asarray(xy, dtype=float))
    middles, lengths = (s[:-1] + s[1:]) / 2, np.diff(s)
    once = ~driven_twice(xy, middles)
    return float(middles[np.argmax(np.where(once, lengths, 0.0) if once.any() else lengths)])


def crosses_itself(xy: np.ndarray, level: np.ndarray | None = None) -> tuple[list[tuple[float, float]], list]:
    """Where a closed line meets or crosses itself other than where it closes, each as (metres along, metres along the
    earlier time), in order: the places it meets itself (a shared node, or two of its segments crossing), and those
    where it only passes over itself. `level`, one a segment (`crossings.level`): two that cross at different levels don't
    meet, as on a bridge over the lap's own road. Without it every crossing is a meeting."""
    import shapely

    xy = np.asarray(xy, dtype=float)
    s = cumulative(xy)
    length = float(s[-1])
    segments = shapely.linestrings(np.stack([xy[:-1], xy[1:]], axis=1))
    a, b = shapely.STRtree(segments).query(segments, predicate="intersects")
    later = a > b
    a, b = a[later], b[later]
    # The road between the two segments, whichever way round.
    between = np.minimum(s[a] - s[b + 1], length - s[a + 1] + s[b])
    far = between > MEETS_GAP_M
    meets, passes = [], []
    for i, j in sorted(zip(a[far].tolist(), b[far].tolist())):
        p = np.asarray(shapely.get_coordinates(shapely.intersection(segments[i], segments[j])))[0]
        at = (float(s[i] + np.hypot(*(p - xy[i]))), float(s[j] + np.hypot(*(p - xy[j]))))
        node = max(np.hypot(*(xy[k:k + 2] - p).T).min() for k in (i, j)) < SAME_PLACE_M
        over = level is not None and not node and level[i] != level[j]
        (passes if over else meets).append(at)
    return meets, passes


def seam(xy: np.ndarray, start_m: float, avoid: list[tuple[float, float]], busy: np.ndarray) -> float | None:
    """Where on the closed line the lap should start and finish, in metres along: the place nearest `start_m` (the
    person's first point) with a plain piece of road, or None where there is none.

    Never within an `avoid` stretch (from, to; a junction's middle, a bridge, a tunnel, a roundabout, each with its
    clearance), near a corner, on a bend or on road driven twice. Of the rest, straighter road for the grids is worth going further for, and
    so is road without a side road, signal or crossing (`busy`, metres along)."""
    xy = np.asarray(xy, dtype=float)
    s = cumulative(xy)
    length = float(s[-1])
    seg = np.diff(xy, axis=0)
    h = np.arctan2(seg[:, 1], seg[:, 0])
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (np.roll(h, -1) - h)))))  # at the end of each segment
    at = s[1:]  # the last is the join itself, at `length`
    c = np.arange(0.0, length, SEAM_STEP_M)

    def near(points, reach):
        d = np.abs(c[:, None] - np.asarray(points, dtype=float)[None])
        return np.minimum(d, length - d) <= reach

    corners = at[turn >= CORNER_MIN_DEG]
    ok = ~near(corners, SEAM_CORNER_M).any(axis=1) if len(corners) else np.ones(len(c), dtype=bool)
    ok &= near(at, SEAM_STRAIGHT_M) @ turn <= SEAM_TURN_DEG
    for a, b in avoid:
        for shift in (-length, 0.0, length):
            ok &= ~((c >= a + shift) & (c <= b + shift))
    if ok.any():
        ok[ok] = ~driven_twice(xy, c[ok])
    if not ok.any():
        return None
    d = np.abs(c - start_m % length)
    cost = np.minimum(d, length - d) + SEAM_TURN_COST_M * (near(at, SEAM_GRID_M) @ turn)
    if len(busy):
        cost = cost + SEAM_JUNCTION_COST_M * near(busy, SEAM_GRID_M).sum(axis=1)
    return float(c[np.argmin(np.where(ok, cost, np.inf))])


class Wrap:
    """Puts road from beyond each end onto a circuit's station values before a filter, and takes it off after.

    `out(a)` is `a` over the padded line, whose own stations are `s` (even steps from 0); `back(a)` is the circuit's
    part of a value found there, its last station made equal to its first (`match`). On a road with two ends (`closed`
    False) both leave a value as it is, so a stage can go through one either way."""

    def __init__(self, s: np.ndarray, closed: bool, pad_m: float = WRAP_M):
        self.closed = closed
        self.n = len(s)
        self.step = float(s[1] - s[0]) if len(s) > 1 else 1.0
        self.pad = int(round(pad_m / self.step)) if closed else 0
        # The last station is the first again, so a lap is n - 1 stations; a short circuit goes round more than once.
        self.index = (np.arange(-self.pad, self.n + self.pad) % (self.n - 1)) if closed else None
        self.s = np.arange(self.n + 2 * self.pad) * self.step if closed else s

    def out(self, a: np.ndarray) -> np.ndarray:
        return np.asarray(a)[self.index] if self.closed else a

    def at(self, stations: np.ndarray) -> np.ndarray:
        """Places along the circuit (metres) as the padded line has them, every time it passes each."""
        stations = np.asarray(stations, dtype=float)
        if not self.closed:
            return stations
        lap = (self.n - 1) * self.step
        first = stations % lap + self.pad * self.step
        turns = np.arange(-(self.pad // (self.n - 1)) - 1, self.pad // (self.n - 1) + 2)
        every = (first[:, None] + turns[None] * lap).ravel()
        return np.sort(every[(every >= 0.0) & (every <= self.s[-1])])

    def back(self, a: np.ndarray) -> np.ndarray:
        if not self.closed:
            return a
        out = np.array(a[self.pad:self.pad + self.n])
        return match(out, self.step) if out.dtype.kind == "f" else ends_equal(out)


def ends_equal(a: np.ndarray) -> np.ndarray:
    """`a` with its last row its first: for a circuit's flags and kinds, which can't be blended."""
    out = np.array(a)
    out[-1] = out[0]
    return out


def match(a: np.ndarray, step: float = 1.0, over_m: float = MATCH_M) -> np.ndarray:
    """A circuit's station values with the last made exactly the first: half the difference is taken out over
    `over_m` at each end, easing in with no slope at either end of the stretch. A value that isn't a number is
    left."""
    out = np.array(a, dtype=float)
    diff = out[-1] - out[0]
    m = min(max(int(round(over_m / step)), 1), (len(out) - 1) // 2)
    if np.all(np.isfinite(diff)) and np.any(diff != 0):
        t = np.arange(m + 1) / m
        ease = 1.0 - t * t * (3.0 - 2.0 * t)
        ease = ease.reshape(-1, *([1] * (out.ndim - 1)))
        out[:m + 1] += ease * diff / 2
        out[-m - 1:] -= ease[::-1] * diff / 2
    out[-1] = out[0]
    return out
