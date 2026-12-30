"""What the game makes of a level's roads for its traffic (`docs/beamng.md`).

It makes one point of two points of two roads that are nearer to each other than half the width of the wider, their heights counted as
well. So a wide road 5 m over another had a junction with it there, and one of its cars left it for the road below, over the
side of the bridge (Auckland's Southern Motorway, December 2026)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import shapely
from scipy.spatial import cKDTree

OVER_M = 2.0  # one road is over another, and doesn't meet it, from this much higher
CLEAR = 1.1  # how far apart their points have to be, in half widths of the wider
MEETS_M = 1.0  # where another road ends this near a point, they meet there
STRAIGHT_M = 0.3  # a road may do without a point if it goes this near it without
SLID_M = 1.0  # one that it can't do without is moved along it, by steps of this much
ROUNDS = 3


def over_each_other(roads: Sequence[np.ndarray]) -> list[np.ndarray]:
    """The `roads`' points (x, y, z, width) without those that the game would make one with a road's over or under them. The road goes on
    straight past such a point, or, if it bends there, has it a little further along. Its ends stay, and where another road meets it."""
    out, meets = [np.asarray(r, float) for r in roads], cKDTree(np.concatenate([np.asarray(r, float)[[0, -1], :3] for r in roads]))
    for _ in range(ROUNDS):  # one that's clear of a road can be by the next
        if not _cleared(out, meets):
            break
    return out


def _cleared(roads: list[np.ndarray], meets: cKDTree) -> bool:
    """Clears each of the `roads` of those over it, and says whether there was any to clear."""
    many = [len(r) for r in roads]
    every, road, place = np.concatenate(roads), np.repeat(np.arange(len(roads)), many), np.concatenate([np.arange(n) for n in many])
    pairs = cKDTree(every[:, :3]).query_pairs(CLEAR * every[:, 3].max() / 2, output_type="ndarray")
    pairs = pairs[(road[pairs[:, 0]] != road[pairs[:, 1]]) & _one(every[pairs[:, 0]], every[pairs[:, 1]])]
    for a, b in pairs:
        for k, other in sorted(((a, b), (b, a)), key=lambda p: -every[p[0], 2]):  # the upper one's first: it's a bridge, whose road isn't seen
            mine, its = roads[road[k]], roads[road[other]]
            at = np.flatnonzero((mine[:, :3] == every[k, :3]).all(axis=1))
            if not len(at) or not _one(mine[at[0]][None], its).any():
                break  # one before it saw to this
            if place[k] in (0, many[road[k]] - 1) or meets.query_ball_point(every[k, :3], MEETS_M):
                continue
            if (without := _without(mine, int(at[0]), its)) is not None:
                roads[road[k]] = without
                break
    return len(pairs) > 0


def _one(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Whether the game makes one of the points `a` and `b`, row by row, though one is on a road over the other's."""
    return (np.linalg.norm(a[:, :3] - b[:, :3], axis=1) < CLEAR * np.maximum(a[:, 3], b[:, 3]) / 2) & (np.abs(a[:, 2] - b[:, 2]) > OVER_M)


def _without(road: np.ndarray, k: int, other: np.ndarray) -> np.ndarray | None:
    """The `road` without its point `k`, or with that moved to where it's clear of the `other` road's. None if neither will do."""
    a, b = road[k - 1], road[k + 1]
    share = shapely.line_locate_point(shapely.LineString([a[:2], b[:2]]), shapely.Point(road[k, :2]), normalized=True)
    if np.linalg.norm((a + share * (b - a) - road[k])[:3]) < STRAIGHT_M:
        return np.delete(road, k, axis=0)
    for far in np.arange(SLID_M, CLEAR * max(road[k, 3], other[:, 3].max()), SLID_M):
        for to in (a, b):
            if (long := np.linalg.norm((to - road[k])[:2])) > 2 * far:
                slid = road[k] + (to - road[k]) * far / long
                if not _one(slid[None], other).any():
                    return np.concatenate([road[:k], slid[None], road[k + 1:]])
    return None
