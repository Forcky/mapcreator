"""The ground levelled across under a side road (`docs/beamng.md`).

The height data has a road's own cutting and bank in it only where it's fine enough to: a road along a hillside comes out as
steep across as the hill, and a car slides down it. Here the ground goes no further up or down from a road's middle than its
camber lets it, as far out as the road's edge, and from there no steeper than a bank. The road's middle stays where it is, and so
does ground that's level enough as it is."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator import cpus

EVERY_M = 1.0
CAMBER = 0.06  # how much a road may lean, to either side
BANK = 1.0  # and how steep its bank may be, up or down (m a metre)
REACH_M = 10.0  # its bank ends no further than this past the road's edge
MOST_GRADE = 0.4  # a road's own slope, as far as it's followed between two places
FREE_M = 6.0  # a bank is whole this far from anything that stays as it is


@dataclass
class Beds:
    """Roads as places along their middles, a row each: x, y, the way they run there, and half the road's width."""
    xy: np.ndarray
    along: np.ndarray
    half: np.ndarray
    first: np.ndarray  # where a road begins, and where one ends
    last: np.ndarray
    road: np.ndarray  # which one it is
    z: np.ndarray | None = None

    @classmethod
    def of(cls, lines: Sequence[tuple[np.ndarray, float]]) -> Beds:
        """`lines`: each road's middle in plan, and its width."""
        xy, along, half, first, last, road = ([np.zeros(s, t)] for s, t in (
            ((0, 2), float), ((0, 2), float), (0, float), (0, bool), (0, bool), (0, int)))
        for k, (line, width) in enumerate(lines):
            line = shapely.LineString(line)
            n = max(int(np.ceil(line.length / EVERY_M)), 1) + 1
            at = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, line.length, n)))
            step = np.gradient(at, axis=0)
            size = np.linalg.norm(step, axis=1, keepdims=True)
            if line.length < EVERY_M or not size.all():
                continue
            ends = np.arange(n)
            for to, value in zip((xy, along, half, first, last, road),
                                 (at, step / size, np.full(n, width / 2), ends == 0, ends == n - 1, np.full(n, k))):
                to.append(value)
        return cls(*(np.concatenate(a) for a in (xy, along, half, first, last, road)))

    def standing(self, height) -> Beds:
        """The same with their middles at the ground's `height` (of points in plan)."""
        self.z = np.asarray(height(self.xy), float)
        return self

    def levelled(self, points: np.ndarray, free: np.ndarray, wider: float = 0.0) -> np.ndarray:
        """The heights of `points` (x, y, z) after it. `free`: how much of it each may have, 0 for one that stays as it is;
        `wider`: how far past the road's edge its camber goes on, which on a coarse grid is a square."""
        out = np.array(points[:, 2], float)
        if not len(self.xy) or not len(points):
            return out
        most = float(self.half.max()) + wider + REACH_M
        far, near = cKDTree(self.xy).query(points[:, :2], k=4, distance_upper_bound=most, workers=cpus.count())
        left, past = (free > 0) & np.isfinite(out), np.full(far.shape, -1)
        for k in range(far.shape[1]):  # the nearest road, but for one that ends before it's beside the point
            at = np.flatnonzero(left & np.isfinite(far[:, k]))
            i = near[at, k]
            on = np.einsum("ij,ij->i", points[at, :2] - self.xy[i], self.along[i])
            over = self.first[i] & (on < -EVERY_M / 2) | self.last[i] & (on > EVERY_M / 2)
            past[at[over], k] = self.road[i[over]]
            beside = np.isfinite(self.z[i]) & (past[at] != self.road[i][:, None]).all(axis=1)
            at, i, on = at[beside], i[beside], on[beside]
            left[at] = False
            off, edge = far[at, k], self.half[i] + wider
            middle = self.z[i] + self.grade[i] * np.clip(on, -EVERY_M, EVERY_M)
            room = CAMBER * np.minimum(off, edge) + BANK * np.maximum(off - edge, 0)
            now = middle + np.clip(out[at] - middle, -room, room)
            fade = np.clip((edge + REACH_M - off) / (REACH_M / 2), 0, 1) * free[at]
            out[at] += fade * (now - out[at])
        return out

    @property
    def grade(self) -> np.ndarray:
        """How steeply each road climbs along itself, at each of its places."""
        up = np.zeros(len(self.z))
        same = ~self.last[:-1]
        up[:-1][same] = (np.diff(self.z) / np.maximum(np.linalg.norm(np.diff(self.xy, axis=0), axis=1), 1e-6))[same]
        up[self.last] = up[np.flatnonzero(self.last) - 1]
        return np.clip(np.nan_to_num(up), -MOST_GRADE, MOST_GRADE)

