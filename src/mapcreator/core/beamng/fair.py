"""How far up or down the ground goes for a side road to run on to something laid without a kink.

A side road comes to the route at the ground's own slope, and goes on there over asphalt that's as high as the route's. At a ramp to a
freeway in Sydney that was 14 % down and then level within half a metre, and each of eight traffic cars bottomed out there.

So the road's surface near such a place is taken as a grid, along it and across it (`_strip`), and bent no sharper than a car's wheels
follow (`evened`): like a thin plate that's pulled to the heights as they are, and held where something's laid that stays. What's drawn
there and the ground under it and beside it go `up` by as much."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import numpy as np
import shapely
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from mapcreator.core.beamng.ground import Grid

ALONG_M, ACROSS_M = 0.5, 0.8  # how far apart the grid's places are, and at most across it
LONG_M = 25.0  # humps and dips shorter than this go
MOST_M = 0.4  # by no more than so much
REACH_M = 12.5  # as far before and after what's laid
BANKS_M = 2.0  # beside the road the ground does as much less the further off it is, up to here
CLEAR_M = 0.3  # and next to something that stays
HELD = 1e6  # how much harder a place that stays pulls


def evened(z: np.ndarray, fixed: np.ndarray, along: float, across: float) -> np.ndarray:
    """How far up each place of a road's surface has to go, of heights `z` by place along it and across it, so many metres apart. None
    that's `fixed` does, nor its two ends, where it goes on as steep as it was."""
    n, m = z.shape
    if n < 5 or m < 3:
        return np.zeros(z.shape)

    def bend(k: int, step: float) -> sparse.spmatrix:
        return sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(k - 2, k)) / step**2

    def slope(k: int, step: float) -> sparse.spmatrix:
        return sparse.diags([-1.0, 1.0], [0, 1], shape=(k - 1, k)) / step
    hold = np.where(fixed, HELD, 1.0)
    hold[[0, 1, -2, -1]] = HELD
    hold = hold.ravel()
    ways = (sparse.kron(bend(n, along), sparse.identity(m)), 1), (sparse.kron(sparse.identity(n), bend(m, across)), 1), (sparse.kron(slope(n, along), slope(m, across)), 2)
    plate = sum(k * (w.T @ w) for w, k in ways) * (LONG_M / (2 * math.pi)) ** 4
    up = spsolve((sparse.diags(hold) + plate).tocsc(), hold * z.ravel()).reshape(z.shape) - z
    return np.where(fixed, 0.0, np.clip(up, -MOST_M, MOST_M))


def _strip(line: shapely.LineString, half: float) -> tuple[np.ndarray, float]:
    """The places of a road's surface, by how far along it they are and how far across it, and how far apart they are across it."""
    s = np.arange(0.0, line.length, ALONG_M)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    way = np.gradient(xy, axis=0) if len(xy) > 1 else np.zeros_like(xy)
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    off = np.linspace(-half, half, max(math.ceil(2 * half / ACROSS_M) + 1, 5))
    return xy[:, None] + np.column_stack([-way[:, 1], way[:, 0]])[:, None] * off[None, :, None], off[1] - off[0]


class Rises:
    """What goes up or down round where the `roads` (their points, with a width each) run on to something `new`. The rest are heights at
    points in plan, NaN where there's none: of what's `laid` and stays but for where there's something new, and of the `floor` round it."""

    def __init__(self, roads: Iterable[np.ndarray], new: Callable, laid: Callable, floor: Callable, stays: shapely.STRtree):
        places, much, self.boxes = [], [], []
        for nodes in roads:
            half = float(nodes[:, 3].max()) / 2
            at, across = _strip(shapely.LineString(nodes[:, :2]), half)
            z, old = (f(at.reshape(-1, 2)).reshape(at.shape[:2]) for f in (new, laid))
            fresh = np.isfinite(z)
            near = np.flatnonzero(ndimage.binary_dilation(fresh.any(axis=1), iterations=int(REACH_M / ALONG_M)))
            z = np.where(fresh, z, np.where(np.isfinite(old), old, floor(at.reshape(-1, 2)).reshape(z.shape)))
            for some in np.split(near, np.flatnonzero(np.diff(near) > 1) + 1):
                if len(some):
                    places.append(at[some].reshape(-1, 2))
                    much.append(evened(z[some], np.isfinite(old[some]) & ~fresh[some], ALONG_M, across).ravel())
        self.near = cKDTree(np.concatenate(places)) if places else None
        self.much, self.stays = np.concatenate([*much, [0.0]]), stays
        self.boxes = [(p.min(axis=0) - BANKS_M, p.max(axis=0) + BANKS_M) for p in places]

    def up(self, xy: np.ndarray) -> np.ndarray:
        """How far up points in plan go."""
        out = np.zeros(len(xy))
        if self.near is None or not len(xy):
            return out
        off, k = self.near.query(xy, k=6, distance_upper_bound=BANKS_M + ACROSS_M / 2)
        on = np.flatnonzero(np.isfinite(off[:, 0]))
        off, k = off[on], k[on]
        weigh = np.where(np.isfinite(off), 1 / (np.where(np.isfinite(off), off, 0) ** 2 + 0.05), 0.0)
        out[on] = (weigh * self.much[k]).sum(axis=1) / weigh.sum(axis=1) * np.clip((BANKS_M + ACROSS_M / 2 - off[:, 0]) / BANKS_M, 0, 1)
        on = np.flatnonzero(np.abs(out) > 1e-3)
        points, clear = shapely.points(xy[on]), np.ones(len(on))
        i, j = self.stays.query(points, predicate="dwithin", distance=CLEAR_M)
        np.minimum.at(clear, i, shapely.distance(points[i], self.stays.geometries[j]) / CLEAR_M)
        out[on] *= clear
        return out

    def of(self, grid: Grid) -> np.ndarray:
        """How far up each of a grid's points goes."""
        out = np.zeros((grid.size, grid.size), np.float32)
        for low, high in self.boxes:
            (x0, y0), (x1, y1) = (np.clip(np.round((p - (grid.x0, grid.y0)) / grid.cell).astype(int), 0, grid.size - 1) for p in (low, high))
            x, y = np.meshgrid(grid.x0 + np.arange(x0, x1 + 1) * grid.cell, grid.y0 + np.arange(y0, y1 + 1) * grid.cell)
            out[y0:y1 + 1, x0:x1 + 1] = self.up(np.column_stack([x.ravel(), y.ravel()])).reshape(x.shape)
        return out
