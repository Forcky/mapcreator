"""A speedway's road, kept in the middle of its banking.

OpenStreetMap draws an oval as one line, somewhere on the road. On a level road a metre to one side matters little, but a
bank of 31 degrees climbs 0.6 m in that metre: Daytona's line wanders two metres up and down its bank, and a road built
along it would climb and fall by a storey through a bend that's as level as a table, with its edge over the wall. 1 m
heights show the bank as a plane with a kink at either edge, the apron's and the wall's. So the line is moved sideways to
where a road as wide as this one lies flattest on what they show (`fit`), by as little as it takes, and evenly.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from mapcreator.core import between_walls
from mapcreator.core.centreline import cumulative

EVERY_M = 2.0
REACH_M = 40.0  # heights are wanted this far from the line
MOVE_MAX_M = 4.0  # to either side
MOVE_STEP_M = 0.25
ACROSS_M = 0.5  # between two heights read across
NEAR_M = 10.0  # how uneven the ground is counts this far along on either side
EASE_M = 20.0  # the sigma the sideways move is smoothed with
STAY_COST = 0.004  # metres of unevenness each metre away from the line has to save
TURN_COST = 0.1  # and each metre more or less than at the place before


def fit(xy: np.ndarray, sample: Callable[[np.ndarray, np.ndarray], np.ndarray],
        half: float) -> tuple[np.ndarray, np.ndarray]:
    """The closed line `xy` moved to the middle of its banking, and which of its segments each segment of the moved line
    comes from. `sample`: (e, n) -> the ground's height. `half`: half the road's width."""
    xy = np.asarray(xy, dtype=float)
    s = cumulative(xy)
    n = max(int(round(s[-1] / EVERY_M)), 8)
    d = np.arange(n) * s[-1] / n
    p = np.column_stack([np.interp(d, s, xy[:, k]) for k in (0, 1)])
    way = np.roll(p, -3, axis=0) - np.roll(p, 3, axis=0)
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    left = np.column_stack([-way[:, 1], way[:, 0]])
    moves = np.arange(-MOVE_MAX_M, MOVE_MAX_M + MOVE_STEP_M / 2, MOVE_STEP_M)
    across = np.linspace(-half, half, int(round(2 * half / ACROSS_M)) + 1)
    # How far the ground is from a plane under the road, at each place and with each move.
    at = np.unique(np.round((moves[:, None] + across[None]).ravel(), 6))
    e, m = (p[:, None] + left[:, None] * at[None, :, None]).reshape(-1, 2).T
    z = np.asarray(sample(e, m), dtype=float).reshape(n, len(at))
    rough = np.zeros((n, len(moves)))
    level = across / np.sqrt(np.sum(across**2))
    for k, move in enumerate(moves):
        h = z[:, np.searchsorted(at, np.round(move + across, 6))]
        h = h - h.mean(axis=1, keepdims=True)
        rough[:, k] = np.sqrt(np.mean((h - (h @ level)[:, None] * level) ** 2, axis=1))
    rough = np.where(np.isfinite(rough), rough, 0.0)
    rough = uniform_filter1d(rough, 2 * max(int(round(NEAR_M / EVERY_M)), 1) + 1, axis=0, mode="wrap")
    move = moves[_way(rough + STAY_COST * np.abs(moves), TURN_COST * np.abs(moves[:, None] - moves[None]))]
    move = gaussian_filter1d(move, EASE_M / EVERY_M, mode="wrap")
    if np.abs(move).max() < 0.05:
        return xy, np.arange(len(xy) - 1)
    return between_walls.aside(xy, d, move)[:2]


def _way(cost: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """The column to be in at each row, going round, with the least `cost` and the least `turn` from row to row."""
    n = len(cost)
    rows = np.r_[np.arange(n), np.arange(n), np.arange(n)]  # round three times: the middle one has no ends
    best, came = cost[0], np.zeros((len(rows), cost.shape[1]), dtype=int)
    for i, r in enumerate(rows[1:], 1):
        total = best[:, None] + turn
        came[i] = np.argmin(total, axis=0)
        best = total[came[i], np.arange(cost.shape[1])] + cost[r]
    out = np.zeros(len(rows), dtype=int)
    out[-1] = int(np.argmin(best))
    for i in range(len(rows) - 1, 0, -1):
        out[i - 1] = came[i, out[i]]
    return out[n:2 * n]
