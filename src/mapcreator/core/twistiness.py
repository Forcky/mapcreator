"""How twisty a road is, from its line alone: how far it turns in its bends, per kilometre.

A road's line is sampled every `STEP_M` and lightly smoothed, so a mapper's wobble on a straight isn't read as bends.
Where it keeps turning one way, tighter than `BEND_RADIUS_M`, is one bend, and a bend counts once it has turned
`BEND_DEG`. The score is the degrees turned in all the bends for each kilometre of road, with any one bend counted for at
most `MOST_DEG`: a mountain road is good to drive for having bend after bend, and without that limit three hairpins
between two straights would beat it.

As a guide, 300 is a road with a clear bend every 150 m or so, and 1,000 is hardly ever straight.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from mapcreator.core.centreline import resample

STEP_M = 10.0
SMOOTH_M = 12.0  # standard deviation of the smoothing along the line
BEND_RADIUS_M = 250.0  # gentler than this isn't a bend
BEND_DEG = 20.0
MOST_DEG = 120.0


class Bends(NamedTuple):
    length_m: float
    start_m: np.ndarray  # where each bend begins and ends along the road
    end_m: np.ndarray
    turn_deg: np.ndarray  # how far it turns, positive to the left

    @property
    def per_km(self) -> float:
        """The score (module notes)."""
        return float(np.minimum(np.abs(self.turn_deg), MOST_DEG).sum() / max(self.length_m / 1000.0, 1e-9))

    def between(self, start_m: float, end_m: float) -> Bends:
        """The bends whose middle is on this stretch of the road, as a road of its own."""
        mid = (self.start_m + self.end_m) / 2
        keep = (mid >= start_m) & (mid < end_m)
        return Bends(end_m - start_m, self.start_m[keep] - start_m, self.end_m[keep] - start_m, self.turn_deg[keep])


def _smoothed(xy: np.ndarray) -> np.ndarray:
    """A Gaussian mean along the line, whose ends stay where they are: past each end the line carries on, turned about it."""
    reach = int(np.ceil(3 * SMOOTH_M / STEP_M))
    reach = min(reach, len(xy) - 1)
    if reach < 1:
        return xy
    weight = np.exp(-0.5 * (np.arange(-reach, reach + 1) * STEP_M / SMOOTH_M) ** 2)
    padded = np.concatenate([2 * xy[0] - xy[reach:0:-1], xy, 2 * xy[-1] - xy[-2:-reach - 2:-1]])
    return np.column_stack([np.convolve(padded[:, k], weight / weight.sum(), mode="valid") for k in (0, 1)])


def bends(xy: np.ndarray) -> Bends:
    """The bends of a road whose line is `xy` (n, 2), in metres."""
    xy = np.asarray(xy, dtype=float)
    points, s, _ = resample(xy, STEP_M)
    none = np.zeros(0)
    if len(points) < 4:
        return Bends(float(s[-1]), none, none, none)
    way = np.diff(_smoothed(points), axis=0)
    heading = np.unwrap(np.arctan2(way[:, 1], way[:, 0]))
    turn = np.diff(heading)  # at each point but the first and the last
    step = np.hypot(*way.T)
    tight = np.abs(turn) > (step[:-1] + step[1:]) / 2 / BEND_RADIUS_M
    side = np.where(tight, np.sign(turn), 0.0)
    cut = np.flatnonzero(np.diff(side)) + 1
    first, last = np.concatenate([[0], cut]), np.concatenate([cut, [len(side)]])
    total = np.degrees(np.add.reduceat(turn, first))
    keep = (side[first] != 0) & (np.abs(total) >= BEND_DEG)
    return Bends(float(s[-1]), s[first[keep] + 1] - STEP_M / 2, s[last[keep]] + STEP_M / 2, total[keep])


def best_stretch(b: Bends, length_m: float, *, step_m: float = 250.0) -> tuple[float, float]:
    """Where the twistiest `length_m` of a road starts and ends (all of a shorter road)."""
    if b.length_m <= length_m:
        return 0.0, b.length_m
    starts = np.arange(0.0, b.length_m - length_m + 1e-6, step_m)
    order = np.argsort((b.start_m + b.end_m) / 2)
    mid = ((b.start_m + b.end_m) / 2)[order]
    total = np.concatenate([[0.0], np.cumsum(np.minimum(np.abs(b.turn_deg[order]), MOST_DEG))])
    scores = total[np.searchsorted(mid, starts + length_m)] - total[np.searchsorted(mid, starts)]
    start = float(starts[int(np.argmax(scores))])
    return start, start + length_m


def stretches(b: Bends, lengths_m: tuple[float, ...], shortest_m: float, *, gain: float = 2.0) -> list[tuple[float, float]]:
    """A road cut into stretches to drive, as (start, end) in order: its twistiest first, then the twistiest of what's
    left on either side of that, and so on, until a piece is under `shortest_m`.

    Each is as long as the first of `lengths_m` (the longest first), or a later one where that's `gain` times as twisty:
    a road that crosses a plain to a mountain pass is best as the pass alone."""
    if b.length_m < shortest_m:
        return []
    start, end = best_stretch(b, lengths_m[0])
    for length_m in lengths_m[1:]:
        shorter = best_stretch(b, length_m)
        if b.between(*shorter).per_km > gain * b.between(start, end).per_km:
            start, end = shorter
    return (stretches(b.between(0.0, start), lengths_m, shortest_m, gain=gain) + [(start, end)]
            + [(end + s, end + e) for s, e in stretches(b.between(end, b.length_m), lengths_m, shortest_m, gain=gain)])
