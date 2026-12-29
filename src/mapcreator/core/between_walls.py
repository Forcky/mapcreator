"""A race track's road where walls stand close to it: kept between them.

OpenStreetMap draws a circuit as one line, near the middle of the road but not on it, and seldom says how wide the road
is. Where it also has the walls and rails, the road has to lie between them: Mount Panorama's walls stand 11 m apart over
the top of the mountain, and its line along the pit straight runs 5 m from one and 10 m from the other. So the line is
moved sideways by as little as leaves the usual width clear on both sides, and where there isn't that much room it takes
the middle and the road is as narrow as the walls make it.

Only for a road with no width of its own in OpenStreetMap: one that has is taken at its word.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d, minimum_filter1d

from mapcreator.core.centreline import cumulative

CLEAR_M = 0.75  # from the road's edge to a wall, at least (an estimate: most are nearer 1 m)
REACH_M = 12.0  # a wall further than this from the line doesn't bound the road
EVERY_M = 2.0
MOVE_MAX_M = 4.0  # more than this and the line and the walls don't belong together
WIDTH_MIN_M = 7.0
EASE_M = 15.0  # the sigma the sideways move is smoothed with
NEAR_M = 10.0  # and it counts the walls this far along on either side
SHARE = 0.1  # of a stretch's road may be narrower than its width says


def sides(xy: np.ndarray, walls: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every EVERY_M along a closed line: metres along it, and to the nearest wall on its left and right (infinite where
    there's none within REACH_M)."""
    s = cumulative(xy)
    n = max(int(round(s[-1] / EVERY_M)), 8)
    d = np.arange(n) * s[-1] / n
    p = np.column_stack([np.interp(d, s, xy[:, k]) for k in (0, 1)])
    way = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    left = np.column_stack([-way[:, 1], way[:, 0]])
    lines = shapely.union_all([shapely.LineString(w) for w in walls])
    out = []
    for sign in (1.0, -1.0):
        rays = shapely.linestrings(np.stack([p, p + sign * left * REACH_M], axis=1))
        far = shapely.distance(shapely.points(p), shapely.intersection(rays, lines))
        out.append(np.where(np.isfinite(far), far, np.inf))
    return d, out[0], out[1]


def fit(xy: np.ndarray, walls: Sequence[np.ndarray], half_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The closed line `xy` moved between the `walls`; which of its segments each segment of the moved line comes from;
    and how wide the road may be on each segment of the moved line. `half_m`: half the road's usual width on each segment,
    NaN on one to be left as it is."""
    xy, want = np.asarray(xy, dtype=float), np.asarray(half_m, dtype=float)
    s = cumulative(xy)
    every = np.arange(len(want))
    if not len(walls) or not np.isfinite(want).any():
        return xy, every, 2 * want
    d, left, right = sides(xy, walls)
    step = float(d[1])
    here = want[np.clip(np.searchsorted(s, d, side="right") - 1, 0, len(want) - 1)]
    near = 2 * max(int(round(NEAR_M / step)), 1) + 1
    left, right = (minimum_filter1d(v, near, mode="wrap") for v in (left, right))
    half = np.minimum(here, (left + right) / 2 - CLEAR_M)
    # To the left: at least what clears the wall on the right, at most what clears the one on the left.
    move = np.minimum(np.maximum(half + CLEAR_M - right, 0.0), left - half - CLEAR_M)
    apart = ~np.isfinite(here) | (np.abs(move) > MOVE_MAX_M) | (half < WIDTH_MIN_M / 2)
    move = gaussian_filter1d(np.where(apart, 0.0, move), EASE_M / step, mode="wrap")
    half = np.where(apart, here, half)

    def widths(at):
        """The width between each two of the places `at`, no more than SHARE of it wider than there's room for."""
        out = np.interp((at[:-1] + at[1:]) / 2, d, 2 * half, period=s[-1])
        for k, (a, b) in enumerate(zip(at, at[1:])):
            on = half[(d >= a) & (d < b)]
            if len(on):
                out[k] = 2 * np.quantile(on, SHARE)
        return out

    if np.abs(move).max() < 0.05:
        return xy, every, widths(s)
    moved, seg, at = aside(xy, d, move)
    return moved, seg, widths(at)


def aside(xy: np.ndarray, d: np.ndarray, move: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The closed line `xy` moved to its left by `move` at the metres `d` along it; which of its segments each segment of
    the moved line comes from; and the metres along it each point of the moved line was at."""
    s = cumulative(xy)
    # The line's own points, and enough between them to carry the move along a straight.
    cuts = [np.linspace(a, b, max(int((b - a) // EASE_M), 1) + 1)[:-1] for a, b in zip(s, s[1:])]
    at, seg = np.concatenate(cuts), np.repeat(np.arange(len(s) - 1), [len(c) for c in cuts])
    p = np.column_stack([np.interp(at, s, xy[:, k]) for k in (0, 1)])
    way = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    p += np.column_stack([-way[:, 1], way[:, 0]]) * np.interp(at, d, move, period=s[-1])[:, None]
    return np.vstack([p, p[:1]]), seg, np.append(at, s[-1])
