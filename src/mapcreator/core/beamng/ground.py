"""One height every metre, for a game whose ground is a grid: from the track's own meshes near the road and the height
data beyond them, sunk under everything that's laid on it (`docs/beamng.md`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from mapcreator.core.beamng import formats

# The road, its verges and its footpaths are meshes over the ground. How far (m) the ground is under them at the first post
# in from their edge, at the second and at all the others: just out of sight where it comes out beside them, so no gap
# shows there, and well below the road.
UNDER_M = 0.03, 0.15, 0.3
# The meshes' ground, cut and built up for the road, gives way to the height data over these distances from the road.
MESH_TO_M, DATA_FROM_M = 40.0, 90.0
HELD_SLOPE = 0.4  # the most (m a post) a verge is carried on up or down past its edge
WATER_BED = 0.25, 0.15, 2.0  # how fast it deepens from the shore (m a metre), and its least and greatest depth


@dataclass(frozen=True)
class Grid:
    x0: float  # the south-west corner, level axes
    y0: float
    cell: float
    size: int  # squares a side

    @property
    def side(self) -> float:
        return self.size * self.cell

    def points(self, rows: slice = slice(None)) -> tuple[np.ndarray, np.ndarray]:
        at = np.arange(self.size) * self.cell
        return np.meshgrid(self.x0 + at, self.y0 + at[rows])

    def inside(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        d = np.asarray(xy, float)[..., :2] - (self.x0, self.y0)
        return ((d >= margin) & (d <= (self.size - 1) * self.cell - margin)).all(axis=-1)

    def height(self, z: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """The heightfield `z` at points, between its posts; held at its edge outside it."""
        d = (np.asarray(xy, float)[..., :2] - (self.x0, self.y0)) / self.cell
        return ndimage.map_coordinates(z, [d[..., 1], d[..., 0]], order=1, mode="nearest")


def fitting(xy: np.ndarray, reach_m: float = 64.0, sizes=(1024, 2048, 4096)) -> Grid:
    """The smallest terrain that holds every point of the road with `reach_m` round it: a height every metre, or every
    second metre for a road the largest wouldn't hold."""
    lo, hi = np.min(xy, axis=0), np.max(xy, axis=0)
    need = float((hi - lo).max()) + 2 * reach_m
    for cell in (1.0, 2.0):
        for size in sizes:
            if size * cell >= need:
                mid = np.round((lo + hi) / 2)
                return Grid(mid[0] - size * cell / 2, mid[1] - size * cell / 2, cell, size)
    raise ValueError(f"the road spans {need / 1000:.1f} km: more than one terrain holds")


def rasterise(grid: Grid, tri: np.ndarray, value: np.ndarray | None = None, chunk: int = 4_000_000):
    """The highest of the triangles `tri` ((n, 3, 3), level axes) at every post of the grid, NaN where there's none, and
    the `value` (0 to 254) of the one it is, 255 where there's none."""
    top = np.full(grid.size * grid.size, -np.inf, np.float32)
    which = np.full(grid.size * grid.size, 255, np.uint8)
    value = np.zeros(len(tri), np.uint8) if value is None else np.asarray(value, np.uint8)
    p = (np.asarray(tri, float)[:, :, :2] - (grid.x0, grid.y0)) / grid.cell
    lo = np.clip(np.ceil(p.min(axis=1) - 1e-6), 0, grid.size).astype(np.int64)
    hi = np.clip(np.floor(p.max(axis=1) + 1e-6), -1, grid.size - 1).astype(np.int64)
    area = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    wide = np.maximum(hi - lo + 1, 0)
    count = wide.prod(axis=1) * (np.abs(area) > 1e-9)
    use = np.flatnonzero(count)
    ends = np.cumsum(count[use])
    start = 0
    while start < len(use):
        stop = max(start + 1, int(np.searchsorted(ends, (ends[start - 1] if start else 0) + chunk)))
        t = use[start:stop]
        n = count[t]
        k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        t = np.repeat(t, n)
        ix, iy = lo[t, 0] + k % wide[t, 0], lo[t, 1] + k // wide[t, 0]
        a, b, c = p[t, 0], p[t, 1], p[t, 2]
        u = ((ix - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (iy - a[:, 1])) / area[t]
        v = ((b[:, 0] - a[:, 0]) * (iy - a[:, 1]) - (ix - a[:, 0]) * (b[:, 1] - a[:, 1])) / area[t]
        ok = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        t, u, v, at = t[ok], u[ok], v[ok], (iy * grid.size + ix)[ok]
        z = tri[t, 0, 2] + u * (tri[t, 1, 2] - tri[t, 0, 2]) + v * (tri[t, 2, 2] - tri[t, 0, 2])
        z = z.astype(np.float32)
        np.maximum.at(top, at, z)
        best = z >= top[at]
        which[at[best]] = value[t[best]]
        start = stop
    top[np.isneginf(top)] = np.nan
    return top.reshape(grid.size, grid.size), which.reshape(grid.size, grid.size)


def filled(z: np.ndarray) -> np.ndarray:
    """`z` with every gap taking its nearest neighbour's height."""
    gap = ~np.isfinite(z)
    if not gap.any():
        return z
    if gap.all():
        raise ValueError("no ground at all")
    near = ndimage.distance_transform_edt(gap, return_distances=False, return_indices=True)
    return z[tuple(near)]


def _held_down(z: np.ndarray, laid: np.ndarray) -> np.ndarray:
    """`z` with the posts just outside the laid meshes no higher than the mesh beside them would be, carried on that far.
    A bank that rises straight from the verge would otherwise come up through it, a square at a time, in a jagged line."""
    top = np.pad(laid, 2, constant_values=np.nan)
    size = laid.shape
    most = np.full(size, np.inf, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if not dx and not dy:
                continue
            next_to, past = (top[2 + k * dy:2 + k * dy + size[0], 2 + k * dx:2 + k * dx + size[1]] for k in (1, 2))
            slope = np.clip(np.nan_to_num(next_to - past), -HELD_SLOPE, HELD_SLOPE)
            most = np.fmin(most, next_to + slope)
    return np.where(np.isfinite(laid), z, np.minimum(z, most))


def heights(grid: Grid, data: np.ndarray, built: np.ndarray, laid: np.ndarray, water: np.ndarray) -> np.ndarray:
    """The ground at every post (level z). `data`: the height data's; `built`: the track's own ground meshes'; `laid`: the
    top of the road and everything else drawn over the ground; `water`: the ponds' and rivers' surface. NaN where any has
    nothing."""
    data = filled(np.where(np.isfinite(data), data, built)).astype(np.float32)
    on = np.isfinite(laid)
    if on.any():
        away = ndimage.distance_transform_edt(~on, sampling=grid.cell).astype(np.float32)
        near = np.clip((DATA_FROM_M - away) / (DATA_FROM_M - MESH_TO_M), 0, 1)
        z = np.where(np.isfinite(built), near * np.nan_to_num(built) + (1 - near) * data, data)
        within = ndimage.distance_transform_edt(on).astype(np.float32)  # in posts: 1 at the outermost
        z = np.where(on, np.nan_to_num(laid) - np.select([within < 2, within < 3], UNDER_M[:2], UNDER_M[2]), _held_down(z, laid))
    else:
        z = data
    wet = np.isfinite(water) & ~on
    if wet.any():
        rate, least, most = WATER_BED
        deep = np.clip(ndimage.distance_transform_edt(wet, sampling=grid.cell) * rate, least, most)
        z = np.where(wet, np.minimum(z, np.nan_to_num(water) - deep), z)
    return z.astype(np.float32)


def stored(z: np.ndarray) -> tuple[np.ndarray, float, float]:
    """The heights as the terrain file has them, with the level z of its lowest and its height range in metres."""
    low = float(np.floor(z.min())) - 2.0
    span = float(np.ceil(z.max())) + 2.0 - low
    return np.clip(np.round((z - low) * formats.HEIGHT_STEPS / span), 0, formats.HEIGHT_STEPS - 1).astype(np.uint16), low, span


def beyond(grid: Grid, z: np.ndarray, part: formats.Part, sink_m: float = 6.0) -> formats.Part | None:
    """What of a wide ground mesh lies outside the terrain: its triangles inside are left out, and those across the
    terrain's edge go down under it, so neither shows through the other."""
    inside = grid.inside(part.pos)
    keep = ~inside[part.tri].all(axis=1)
    if not keep.any():
        return None
    pos = np.array(part.pos, float)
    pos[inside, 2] = np.minimum(pos[inside, 2], grid.height(z, pos[inside])) - sink_m
    used, tri = np.unique(part.tri[keep], return_inverse=True)
    return formats.Part(part.material, pos[used], part.nrm[used], part.uv[used], tri.reshape(-1, 3))
