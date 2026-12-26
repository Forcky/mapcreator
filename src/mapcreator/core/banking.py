"""The banking of an oval, from what its venue's facts say of it (`banking`): Calder Park's Thunderdome leans 24 degrees in
its bends, where the road rules (`core.section`) stop at 10, and 5 m heights smear the bank into the wall behind it.

The fact's `stretches` each lean by `deg` from one end of their `line` to the other, always down to the inside of the lap.
Between two of them the road turns from one lean to the next, eased at both ends.

    camber(s, xy, stretches) -> slope       the road's rise to its left per metre across, + or -, at each station
    level_beside(xy, heading, slope, half, sample) -> z    the ground on the flat inside the track

An oval's heights are read there, not under the road: a metre sideways on the bank is half a metre up, and a mapped line
is easily that far off. The road's middle then stands above it by half its width at the bank's own slope.

`Oval` is one that another circuit's lap goes round (`core.race.layouts`): Calder Park's longest leaves the road circuit
for it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import shapely
import shapely.ops

from mapcreator.core import centreline, circuit
from mapcreator.core.profile import smooth_profile

INSIDE_M = (2.0, 4.0, 6.0, 8.0, 10.0)  # how far in from the track's inside edge the flat is read; the lowest counts
ON_M = 1.5  # a road's point this near the oval's own line is on it
TURN_RADIUS_M = 16.0  # a road turns on and off it no tighter than this (an estimate, as a street circuit's corners)
FOLD_M = 2.0  # between the lines across it that its surface is shaped along


def camber(s: np.ndarray, xy: np.ndarray, stretches: Sequence[dict]) -> np.ndarray:
    """The road's lean at each station of a closed lap (`xy`, its last the first again): its rise to the left per metre
    across, so above 0 where the lap's inside is on the right."""
    s, xy = np.asarray(s, dtype=float), np.asarray(xy, dtype=float)
    lap = float(s[-1])
    known = []
    for part in stretches:
        a, b = (float(s[int(np.argmin(np.hypot(*(xy - p).T)))]) for p in np.asarray(part["xy"], dtype=float)[[0, -1]])
        if (b - a) % lap > lap / 2:  # driven the other way round
            a, b = b, a
        known.append((a % lap, (b - a) % lap, np.tan(np.radians(float(part["deg"])))))
    known.sort()
    if not known:
        return np.zeros(len(s))
    out = np.full(len(s), known[0][2])
    for (a, long, lean), (after, _, then) in zip(known, [*known[1:], known[0]]):
        gap = (after - a - long) % lap or lap
        on = (s - a) % lap
        x = np.clip((on - long) / gap, 0.0, 1.0)
        here = on < long + gap
        out[here] = (lean + (then - lean) * x**3 * (10 - 15 * x + 6 * x**2))[here]
    x, y = xy[:-1].T
    left_inside = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
    return -out if left_inside else out


def level_beside(xy: np.ndarray, heading: np.ndarray, slope: np.ndarray, half: np.ndarray,
                 sample: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    """The height of the flat just inside the track at each station (`slope` as `camber` gives it)."""
    inside = np.where(slope < 0, 1.0, -1.0)[:, None] * np.column_stack([-np.sin(heading), np.cos(heading)])
    at = xy[:, None] + inside[:, None] * (half[:, None] + np.asarray(INSIDE_M))[..., None]
    z = np.asarray(sample(at[..., 0].ravel(), at[..., 1].ravel()), dtype=float).reshape(at.shape[:2])
    return np.min(z, axis=1)


@dataclass(frozen=True)
class Oval:
    """A banked oval beside a circuit: its line, closed (the last station is the first), and how it leans there."""

    way: int
    s: np.ndarray
    xy: np.ndarray
    heading: np.ndarray
    slope: np.ndarray  # as `camber`
    half: float

    @classmethod
    def of(cls, way: int, xy: np.ndarray, width_m: float, stretches: Sequence[dict]) -> Oval:
        line = centreline.smooth(np.asarray(xy, dtype=float), closed=True)
        return cls(way, line.s, line.xy, line.heading, camber(line.s, line.xy, stretches), width_m / 2)

    @property
    def line(self) -> shapely.LineString:
        return shapely.LineString(self.xy)

    def _left(self) -> np.ndarray:
        return np.column_stack([-np.sin(self.heading), np.cos(self.heading)])

    def onto(self, road: np.ndarray) -> np.ndarray | None:
        """A road that comes to the oval, goes round it and leaves, along the oval's own smooth line where the mapped one
        has a point every 25 m, and turning on and off it as a car would. None for a road that doesn't."""
        road, line, lap = np.asarray(road, dtype=float), self.line, float(self.s[-1])
        on = np.flatnonzero(shapely.distance(line, shapely.points(road)) <= ON_M)
        if len(on) < 3 or on[0] == 0 or on[-1] == len(road) - 1:
            return None
        at = line.project(shapely.points(road[on]))
        step = np.median((np.diff(at) + lap / 2) % lap - lap / 2)  # which way round
        way = 1.0 if step > 0 else -1.0
        long = (way * (at[-1] - at[0])) % lap

        def place(d):
            return np.column_stack([np.interp((at[0] + way * np.asarray(d, dtype=float)) % lap, self.s, self.xy[:, k])
                                    for k in (0, 1)])

        start = _turn(road[:on[0] + 1], place)
        end = _turn(road[on[-1]:][::-1], lambda d: place(long - np.asarray(d, dtype=float)))
        if start is None or end is None or start[1] + end[1] >= long:
            return None
        return np.vstack([start[0], place(np.arange(start[1], long - end[1], 1.0))[1:], end[0][::-1]])

    def folds(self) -> list[shapely.LineString]:
        """Lines across it and along it, for a mesh of its surface."""
        k = np.linspace(0, len(self.s) - 1, int(self.s[-1] / FOLD_M) + 1).round().astype(int)
        left = self._left() * self.half
        across = [shapely.LineString([self.xy[i] - left[i], self.xy[i] + left[i]]) for i in k[:-1]]
        return across + [shapely.LineString(self.xy[k] + left[k] * part) for part in (-0.5, 0.0, 0.5)]

    @property
    def outline(self) -> shapely.Polygon:
        k = np.linspace(0, len(self.s) - 1, int(self.s[-1] / FOLD_M) + 1).round().astype(int)
        left = self._left()[k] * self.half
        a, b = (shapely.Polygon(self.xy[k] + sign * left) for sign in (1, -1))
        return a.difference(b) if a.area > b.area else b.difference(a)

    def surface(self, ground: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> Callable:
        """(e, n) -> the height of its road, and of the same slope carried on beside it, over the flat inside it."""
        flat = level_beside(self.xy, self.heading, self.slope, np.full(len(self.s), self.half), ground)
        wrap = circuit.Wrap(self.s, True)
        flat = wrap.back(smooth_profile(wrap.s, wrap.out(flat), ~np.isfinite(wrap.out(flat))).z)
        middle, line, left = flat + np.abs(self.slope) * self.half, self.line, self._left()

        def height(e, n):
            e, n = np.asarray(e, dtype=float), np.asarray(n, dtype=float)
            by = shapely.line_locate_point(line, shapely.points(e.ravel(), n.ravel()))
            off = sum((v.ravel() - np.interp(by, self.s, self.xy[:, k])) * np.interp(by, self.s, left[:, k])
                      for k, v in enumerate((e, n)))
            return (np.interp(by, self.s, middle) + np.interp(by, self.s, self.slope) * off).reshape(e.shape)

        return height


def _turn(road: np.ndarray, place: Callable) -> tuple[np.ndarray, float] | None:
    """`road`, which ends on the oval, turned onto it in an arc of TURN_RADIUS_M, and how far along it the arc ends.
    `place`: metres along the oval from the road's end -> where that is. None where the road is too short to."""
    own = shapely.LineString(road)
    a, b = np.array(own.interpolate(own.length - 1.0).coords[0]), road[-1]
    into, out = (v / np.hypot(*v) for v in (b - a, place([1.0])[0] - place([0.0])[0]))
    turn = float(np.arccos(np.clip(into @ out, -1.0, 1.0)))
    cut = TURN_RADIUS_M * np.tan(turn / 2)
    if cut >= own.length:
        return None
    p, q = np.array(own.interpolate(own.length - cut).coords[0]), place([cut])[0]
    into = b - p  # along the road, should it bend that near
    into, out = into / max(np.hypot(*into), 1e-9), place([cut + 0.5])[0] - place([cut - 0.5])[0]
    reach = 4 / 3 * np.tan(turn / 4) * TURN_RADIUS_M  # a cubic Bezier this long at each end is an arc
    t = np.linspace(0.0, 1.0, max(int(turn * TURN_RADIUS_M), 2) + 1)[:, None]
    p1, p2 = p + into * reach, q - out / np.hypot(*out) * reach
    arc = (1 - t) ** 3 * p + 3 * t * (1 - t) ** 2 * p1 + 3 * t**2 * (1 - t) * p2 + t**3 * q
    before = shapely.get_coordinates(shapely.ops.substring(own, 0.0, own.length - cut))
    return np.vstack([before[:-1], arc]), cut
