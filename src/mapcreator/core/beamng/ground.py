"""The land for a game whose ground is a grid: from the track's own meshes near the road and the height data beyond them,
sunk under everything that's laid on it (`docs/beamng.md`).

A road that spans up to about 4 km gets a height every metre, and only the road and its verges lie over it. A longer one gets
them further apart, up to 16 m, which is too coarse beside a road: there the track's own ground is laid over it as well, as far
out as it's the finer of the two (`OWN_GROUND_M`), and the terrain runs just under that."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import shapely
from scipy import ndimage

from mapcreator.core.beamng import formats

# The road, its verges and its footpaths are meshes over the ground. How far (m) the ground is under them at the first post
# in from their edge, at the second and at all the others: just out of sight where it comes out beside them, so no gap
# shows there, and well below the road.
UNDER_M = 0.03, 0.15, 0.3
# The meshes' ground, cut and built up for the road, gives way to the height data over these distances from the road.
MESH_TO_M, DATA_FROM_M = 40.0, 90.0
HELD_SLOPE = 0.4  # the most (m a post) a verge is carried on up or down past its edge
DRY_M, SUNK_M = 0.3, 3.0  # a side road lies this far over the water it's mapped in, but for one so far under it: an old road that a lake drowned
WATER_BED = 0.25, 0.15, 2.0  # how fast it deepens from the shore (m a metre), and its least and greatest depth
LAKE_FLAT, LAKE_OFF_M, LAKE_GAP = 0.01, 0.3, 4  # a lake in the height data: its slope, how far off the track's level, and posts between
LAKE_OWN_M = 15.0  # the most of it that the track's own ground may have missed, beside the track's water
# A lake of the far ground: the least there is, how level its heights are, and how far off the track's level where the two are one.
FILL_UP_M, FILL_M = 25.0, 500.0  # a reservoir's bay that was surveyed low is filled up by so much at most, and out from its water by so far
LAKE_M2, LAKE_LEVEL_M, LAKE_OFF_AT_MOST_M = 10_000.0, 1.5, 8.0
RIVER_FALL_M, RIVER_JOIN_M = 4.0, 40.0  # a river that falls no more than this is a lake too, and joins the track's where it's so broad
INSIDE_M = 20.0  # this far in from its shore, what stands up isn't its bank
SHORE_M, SHORE_UP_M = 40.0, 0.3  # as far round one no ground is lower than so much over it
# The game's largest terrain with every feature of it working, in posts a side, and how far apart its posts may be (m).
MOST, CELLS_M = 4096, (1.0, 2.0, 4.0, 8.0, 16.0)
# How far from the road and all that's laid the track's own ground lies over the terrain too, by the metres between posts:
# as far as its triangles are smaller than the terrain's squares.
OWN_GROUND_M = {2.0: 30.0, 4.0: 70.0, 8.0: 160.0, 16.0: np.inf}
CLEAR_M = 0.05  # and how far over the terrain it lies: tufts that grow on the terrain come up through it
EDGE_UNDER_M = 0.3  # where it ends, its edge goes this far down under the terrain
JOIN_M = 250.0  # past the track's own ground the coarse land's heights take over within this distance
SLIVER_M, SLIVER_SHARE = 100.0, 50.0  # a triangle this long, and this many times as long as it's wide, isn't land
STRIP_M = 8.0  # the longest piece of `strip`: `rasterise` looks at every post of the square round a triangle
CHUNK = 200_000  # triangles looked at together: a long road has millions
TOUCHING_M = 0.001
DECK_M = 0.8  # what's laid this far over the track's own ground is a bridge's deck, with the ground under it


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


def between(z: np.ndarray, skip: int, size: int) -> np.ndarray:
    """A heightfield `skip` times finer, `size` posts a side, straight between the posts of `z`."""
    for axis in (0, 1):
        at, part = np.divmod(np.arange(size), skip)
        part = (part / skip).astype(z.dtype)
        part = part[:, None] if axis == 0 else part
        z = np.take(z, at, axis) * (1 - part) + np.take(z, at + 1, axis) * part
    return z


def fitting(xy: np.ndarray, reach_m: float = 64.0, sizes=(MOST // 4, MOST // 2, MOST)) -> Grid:
    """The finest and then the smallest terrain that holds every point of the road with `reach_m` round it."""
    lo, hi = np.min(xy, axis=0), np.max(xy, axis=0)
    need = float((hi - lo).max()) + 2 * reach_m
    for cell in CELLS_M:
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
    laid = under_decks(laid, built)
    on = np.isfinite(laid)
    if on.any():
        away = ndimage.distance_transform_edt(~on, sampling=grid.cell).astype(np.float32)
        near = np.clip((DATA_FROM_M - away) / (DATA_FROM_M - MESH_TO_M), 0, 1)
        z = np.where(np.isfinite(built), near * np.nan_to_num(built) + (1 - near) * data, data)
        within = ndimage.distance_transform_edt(on).astype(np.float32)  # in posts: 1 at the outermost
        z = np.where(on, np.nan_to_num(laid) - np.select([within < 2, within < 3], UNDER_M[:2], UNDER_M[2]),
                     np.where(np.isfinite(built), z, _held_down(z, laid)))
    else:
        z = data
    return dug(grid, z, water, wet(water, built) & ~on).astype(np.float32)


def wet(water: np.ndarray, built: np.ndarray) -> np.ndarray:
    """The posts under water. A lake's or the sea's surface goes on under the banks of the track's own ground (`built`), in squares of 16 m
    or so: where that ground is over it, it's the shore, and dug out it was a steep bank with those squares' teeth."""
    return np.isfinite(water) & ~(built > water)


def under_water(z: np.ndarray, water: np.ndarray, sea: float | None) -> np.ndarray:
    """How high the water stands at every post it's mapped at or that's lower than the `sea`; NaN elsewhere."""
    return water if sea is None else np.fmax(water, np.where(z < sea, np.float32(sea), np.float32(np.nan)))


def causeways(z: np.ndarray, water: np.ndarray, sea: float | None, free: np.ndarray, road_at: Callable[[np.ndarray], np.ndarray]
              ) -> tuple[np.ndarray, np.ndarray]:
    """The posts under a side road that would be under water, and how high it lies there. `road_at` tells which of some posts have a
    road on the ground, and the `free` ones have nothing of the track's. The map has a wharf's road in the sea and a creek's
    culvert as the creek, and the height data has a road by the shore a little under it."""
    over = under_water(z, water, sea)
    on = np.isfinite(over) & free & (z > over - SUNK_M)
    on[on] = road_at(on)
    return on, np.where(on, np.maximum(z, np.nan_to_num(over) + DRY_M), z)


def dug(grid: Grid, z: np.ndarray, water: np.ndarray, wet: np.ndarray) -> np.ndarray:
    """`z` with a bed under the `water` at the posts `wet`."""
    if not wet.any():
        return z
    rate, least, most = WATER_BED
    deep = np.clip(ndimage.distance_transform_edt(wet, sampling=grid.cell) * rate, least, most)
    return np.where(wet, np.minimum(z, np.nan_to_num(water) - deep), z)


def whole_lakes(grid: Grid, data: np.ndarray, water: np.ndarray, level: np.ndarray, off_m: np.ndarray | float = LAKE_OFF_M,
                own: np.ndarray | None = None) -> np.ndarray:
    """`water` with the level ones (`level`) carried on over the rest of their lake, or of the sea. The track's water ends some way
    from the road; past that the height data has the lake's own surface, which is flat and no more than `off_m` higher or lower.
    `own`: where the track's own ground is, which is dry further than LAKE_OWN_M from the track's water: at Inskip Point a wood no
    higher than the sea beside it was the sea's bed."""
    on = np.isfinite(water) & level
    if not on.any():
        return water
    near = ndimage.binary_dilation(on, iterations=LAKE_GAP) & ~np.isfinite(water)
    far, at = ndimage.distance_transform_edt(~on, return_indices=True)
    top, off_m = np.nan_to_num(water)[tuple(at)], np.broadcast_to(off_m, water.shape)[tuple(at)]
    dy, dx = np.gradient(data, grid.cell)
    flat = ndimage.uniform_filter(np.hypot(dx, dy), 5) < LAKE_FLAT
    if own is not None:
        flat &= ~own | (far * grid.cell <= LAKE_OWN_M)
    lake = flat & ~np.isfinite(water) & (np.abs(data - top) <= off_m)
    names, _ = ndimage.label(lake | near)
    joins = np.zeros(names.max() + 1, bool)
    joins[names[near]] = True
    joins[0] = False
    more = joins[names] & lake
    # Up to its shore: the squares beside it aren't flat, but as low.
    more = ndimage.binary_dilation(more, iterations=LAKE_GAP) & ~np.isfinite(water) & (data <= top)
    return np.where(more, top, water)


def far_lakes(grid: Grid, data: np.ndarray, water: np.ndarray, level: np.ndarray, far: np.ndarray, own: np.ndarray,
              sea: float | None = None, dry: np.ndarray | None = None,
              road_on: Callable[[np.ndarray], bool] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The lakes that lie further out than the track's own water, or go on from it, as the far ground has them (`far`). Returns
    `water` with them, `data` with no shore lower than its lake, and which lake each post is in, by number.

    One that goes on from a level water of the track's (`level`) is as high as that. The far heights come from another survey, and
    a reservoir is seldom as full twice: Lake Burbury is 3.4 m lower in the one than in the other. So is a broad river that goes on
    from the track's, and one that falls so little that nobody sees it is level: the Swan in Perth, the Brisbane River. But where
    the track's water is the lower one, that's filled up to the lake instead, unless there's a road on what would be under it
    (`road_on`): the survey near the road found Great Lake 8 m down, and its bays were ponds in pits beside it. `own`: where
    the track's own ground is, which stays as it is. What's as high as the `sea` is part of that: a survey that sees no water has its
    bed filled in, here and there over its surface. `dry`: where a road is, which the land cover is too coarse to show on a causeway:
    it's land, and as high as the shore."""
    names, _ = ndimage.label(far & ~np.isfinite(water) & ~own & (True if dry is None else ~dry), np.ones((3, 3)))
    was, lakes, number = water, np.zeros(water.shape, np.int32), 0
    water, out = water.copy(), data.copy()
    room = max(LAKE_GAP, int(np.ceil(SHORE_M / grid.cell))) + 1
    for k, (rows, cols) in enumerate(ndimage.find_objects(names), 1):
        where = tuple(slice(max(s.start - room, 0), s.stop + room) for s in (rows, cols))
        here, height = names[where] == k, data[where]
        low, top, high = np.percentile(height[here], (10, 50, 90))
        of_sea = sea is not None and abs(top - sea) <= LAKE_LEVEL_M
        if here.sum() * grid.cell**2 < LAKE_M2 or high - low > RIVER_FALL_M and not of_sea:
            continue  # a pond nobody sees from the road, or a river
        # The land cover's shore is a little out, and may be up its bank. Well inside, what stands up is a bridge, but for a river's way
        # up from the sea.
        inside = ndimage.binary_erosion(here, iterations=max(1, round(INSIDE_M / grid.cell)))
        here &= (height <= (sea if of_sea else top) + LAKE_LEVEL_M) | inside & (not of_sea or height <= sea + RIVER_FALL_M)
        if of_sea:
            water[where][here] = sea
            continue
        beside = ndimage.binary_dilation(here, iterations=LAKE_GAP) & np.isfinite(was[where])
        track_s = beside & level[where]
        if not track_s.any() and beside.sum() * grid.cell / LAKE_GAP >= RIVER_JOIN_M:
            track_s = beside
        bays = None
        if track_s.any():
            lake = np.zeros(water.shape, bool)
            lake[where] = here
            bays = _filled(grid, out, water, level, lake, top)
        if bays is not None and (road_on is None or not road_on(bays)):
            water[bays], lakes[bays] = top, number + 1
        elif track_s.any() and abs((joined := float(np.median(was[where][track_s]))) - top) <= LAKE_OFF_AT_MOST_M:
            top = joined
            here |= ndimage.binary_dilation(here, iterations=LAKE_GAP) & ndimage.binary_dilation(track_s, iterations=LAKE_GAP) & ~own[where]
        here &= True if dry is None else ~dry[where]
        here &= ~np.isfinite(water[where])
        if not here.any():
            continue
        number += 1
        water[where][here], lakes[where][here] = top, number
        shore = ndimage.binary_dilation(here, iterations=max(1, round(SHORE_M / grid.cell))) & ~np.isfinite(water[where]) & ~own[where]
        out[where][shore] = np.maximum(out[where][shore], top + SHORE_UP_M)
    return water, out, lakes


def _filled(grid: Grid, data: np.ndarray, water: np.ndarray, level: np.ndarray, lake: np.ndarray, top: float) -> np.ndarray | None:
    """The bays of a `lake` that a survey found lower than its `top`, filled up to that: the level waters that touch it with the
    land round them that's lower, as far as it goes. Nothing if it has none, or that would go on for more than `FILL_M`."""
    wet = np.isfinite(water) & level
    names, _ = ndimage.label(wet, np.ones((3, 3)))
    bays = np.isin(names, np.unique(names[wet & ndimage.binary_dilation(lake, iterations=LAKE_GAP)]))
    bays &= wet
    if not bays.any():
        return None
    low = top - water[bays]
    if low.min() < LAKE_LEVEL_M or low.max() > FILL_UP_M:
        return None
    room = int(np.ceil(FILL_M / grid.cell)) + 2
    where = tuple(slice(max(s.start - room, 0), s.stop + room) for s in ndimage.find_objects(bays.astype(np.uint8))[0])
    bay = bays[where]
    names, _ = ndimage.label(~lake[where] & (bay | wet[where] & (water[where] < top) | (data[where] < top)), np.ones((3, 3)))
    more = np.isin(names, np.unique(names[bay]))
    if ndimage.distance_transform_edt(~(bay | lake[where]), sampling=grid.cell)[more].max() > FILL_M:
        return None
    bays[where] = more
    return bays


def under_decks(laid: np.ndarray, built: np.ndarray) -> np.ndarray:
    """`laid` without what stands well over the track's own ground: a bridge, whose ground is the one under it."""
    return np.where(np.isfinite(built) & (laid - np.nan_to_num(built) > DECK_M), np.nan, laid)


def under_spans(grid: Grid, laid: np.ndarray, tri: np.ndarray, spans: np.ndarray, built: np.ndarray) -> np.ndarray:
    """`laid`, the top of the triangles `tri`, with what's laid under a bridge in place of its deck, and nothing where there's
    only the deck. `spans`: the undersides of the bridges' open parts; `built`: the track's own ground."""
    under = np.isfinite(rasterise(grid, spans)[0])
    if not under.any():
        return laid
    low = -rasterise(grid, tri * (1, 1, -1))[0]
    out = np.where(ndimage.binary_dilation(under, np.ones((3, 3), bool)) & (laid - low > DECK_M), low, laid)
    return np.where(under & (out == laid) & ~np.isfinite(built), np.nan, out)


def spread(values: np.ndarray, on: np.ndarray) -> np.ndarray:
    """`values` where they're known (`on`), and between and past them a smooth surface through them, broader the further they are:
    each place takes what it's missing from a picture half as fine, down to one of a single number."""
    known = [(np.where(on, values, 0).astype(np.float32), on.astype(np.float32))]
    while max(known[-1][0].shape) > 1:
        a, w = (np.pad(x, [(0, n % 2) for n in x.shape]) for x in known[-1])
        a, w = (sum(x[r::2, c::2] for r in (0, 1) for c in (0, 1)) for x in (a * w, w))
        known.append((a / np.maximum(w, 1e-6), np.minimum(w, 1)))
    out = known.pop()[0]
    while known:
        a, w = known.pop()
        for axis in (0, 1):  # twice as fine, three parts of the nearest and one of the next
            x = np.pad(np.moveaxis(out, axis, 0), ((1, 1), (0, 0)), mode="edge")
            x = np.stack([0.75 * x[1:-1] + 0.25 * x[:-2], 0.75 * x[1:-1] + 0.25 * x[2:]], axis=1)
            out = np.moveaxis(x.reshape(-1, x.shape[-1])[:a.shape[axis]], 0, axis)
        out = a * w + out * (1 - w)
    return out


def without_slivers(tri: np.ndarray) -> np.ndarray:
    """The triangles but for the long thin ones that close the outline of a track's own ground: one can reach over a whole valley,
    at the height of its two sides."""
    side = np.roll(tri, -1, axis=1)[..., :2] - tri[..., :2]
    longest = np.hypot(side[..., 0], side[..., 1]).max(axis=1)
    twice = np.abs(side[:, 0, 0] * side[:, 1, 1] - side[:, 0, 1] * side[:, 1, 0])
    return tri[(longest < SLIVER_M) | (twice > longest**2 / SLIVER_SHARE)]


def joined(near: np.ndarray, data: np.ndarray, cell: float) -> np.ndarray:
    """`near`, and where it has nothing the coarser land `data`: from `near`'s own heights along its edge to the land's within
    `JOIN_M`. How far apart the two are changes along that edge, by tens of metres on a ridge, so past it that's evened out
    (`spread`): by the nearest place alone, the land beyond stood in upright slices. A gap in both is a smooth surface too."""
    on, known = np.isfinite(near), np.isfinite(data)
    if not known.any():
        return filled(near).astype(np.float32)
    if not on.any():
        return filled(data).astype(np.float32)
    off, at = ndimage.distance_transform_edt(~known, return_indices=True)
    data = data[tuple(at)].astype(np.float32)
    edge = on & (off < 3) & ndimage.binary_dilation(~on, np.ones((3, 3), bool))
    out = np.where(on, np.nan_to_num(near), data).astype(np.float32)
    if edge.any():
        away = ndimage.distance_transform_edt(~on, sampling=cell)
        out += np.where(on, 0, spread(np.nan_to_num(near) - data, edge) * np.clip(1 - away / JOIN_M, 0, 1)).astype(np.float32)
    have = on | known
    return out if have.all() else np.where(have, out, spread(out, have)).astype(np.float32)


def along_edges(tri: np.ndarray, every: float) -> np.ndarray:
    """Points on the triangles' edges, corners included and no gap over `every` (m, in plan)."""
    a = np.asarray(tri, float).reshape(-1, 3)
    b = np.asarray(tri, float)[:, [1, 2, 0]].reshape(-1, 3)
    n = np.maximum(np.ceil(np.hypot(*(b - a)[:, :2].T) / every), 1).astype(np.int64)
    edge = np.repeat(np.arange(len(a)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / n[edge]
    return a[edge] + (b - a)[edge] * t[:, None]


def squares(grid: Grid, tri: np.ndarray) -> np.ndarray:
    """Which of the grid's squares the triangles touch, each at the place of its south-west post."""
    out = np.zeros((grid.size, grid.size), bool)
    if not len(tri):
        return out
    for at in range(0, len(tri), CHUNK):
        p = np.floor((along_edges(tri[at:at + CHUNK], grid.cell / 4)[:, :2] - (grid.x0, grid.y0)) / grid.cell).astype(np.int32)
        p = p[((p >= 0) & (p < grid.size)).all(axis=1)]
        out[p[:, 1], p[:, 0]] = True
    on = np.isfinite(rasterise(grid, tri)[0])  # the squares round a post that's covered: those wholly inside a triangle too
    out |= on
    out[:-1] |= on[1:]
    out[:, :-1] |= on[:, 1:]
    out[:-1, :-1] |= on[1:, 1:]
    return out


def strip(xy: np.ndarray, half_m: float, z: float = 0.0) -> np.ndarray:
    """A line as wide as `half_m` each side, as triangles for `rasterise`, each piece a little longer than it is so that none
    parts from the next in a bend."""
    xy = shapely.get_coordinates(shapely.segmentize(shapely.LineString(xy), STRIP_M))
    along = np.diff(xy, axis=0)
    length = np.hypot(*along.T)
    along = along[length > 0] / length[length > 0, None]
    side, more = np.column_stack([-along[:, 1], along[:, 0]]) * half_m, along * half_m / 2
    a, b = xy[:-1][length > 0] - more, xy[1:][length > 0] + more
    corners = np.stack([a + side, a - side, b - side, b + side], axis=1)
    return np.dstack([corners, np.full(corners.shape[:2], z)])[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)


def mostly(posts: np.ndarray) -> np.ndarray:
    """The squares with at least two of their four `posts` so, each at the place of its south-west post."""
    n = posts.astype(np.uint8)
    n[:-1] += posts[1:]
    n[:, :-1] += n[:, 1:].copy()
    return n >= 2


def middles(grid: Grid, tri: np.ndarray, value: np.ndarray | None = None) -> np.ndarray:
    """What `rasterise` has of the triangles' values at the middle of every square, by its south-west post: 255 where there's none."""
    return rasterise(Grid(grid.x0 + grid.cell / 2, grid.y0 + grid.cell / 2, grid.cell, grid.size), tri, value)[1]


def sunk(grid: Grid, z: np.ndarray, tri: np.ndarray, clear_m: np.ndarray, holes: np.ndarray, passes: int = 24) -> np.ndarray:
    """`z` lowered, by no more than it takes, until the triangles `tri` lie at least `clear_m` (one each) over it everywhere,
    whichever way the game cuts its squares in two. Not where there's no ground (`holes`, by square).

    The gap between two such surfaces is least on an edge or a post, so points on the triangles' edges are enough."""
    tri = np.array(tri, float)
    tri[:, :, 2] -= np.asarray(clear_m, float)[:, None]
    low = -rasterise(grid, tri * (1, 1, -1))[0]  # at the posts themselves, under a triangle's middle
    out = np.where(holes, z, np.fmin(z, low)).astype(np.float32).ravel()
    del low

    def over(at, u, v, most):
        """How far the ground stands over points in its squares `at`, the higher of its two ways."""
        a, b, c, e = out[at], out[at + 1], out[at + grid.size], out[at + grid.size + 1]
        one = np.where(u > v, a + u * (b - a) + v * (e - b), a + v * (c - a) + u * (e - c))
        other = np.where(u + v < 1, a + u * (b - a) + v * (c - a), e + (1 - u) * (c - e) + (1 - v) * (b - e))
        return np.maximum(one, other) - most

    # The ground only ever goes down, so what's under it now stays under: only the points it stands over are kept.
    left = []
    for k in range(0, len(tri), CHUNK):
        p = along_edges(tri[k:k + CHUNK], grid.cell / 4)
        d = (p[:, :2] - (grid.x0, grid.y0)) / grid.cell
        i = np.floor(d).astype(np.int32)
        ok = ((i >= 0) & (i < grid.size - 1)).all(axis=1)
        ok[ok] = ~holes[i[ok, 1], i[ok, 0]]
        u, v = (d - i)[ok].astype(np.float32).T
        some = i[ok, 1] * grid.size + i[ok, 0], u, v, p[ok, 2].astype(np.float32)
        high = over(*some) > TOUCHING_M
        left.append([a[high] for a in some])
    at, u, v, most = (np.concatenate(a) for a in zip(*left)) if left else (np.zeros(0, np.int32),) * 4
    for k in range(passes + 1):
        too_high = over(at, u, v, most)
        keep = too_high > TOUCHING_M
        if not keep.any():
            break
        at, u, v, most, too_high = at[keep], u[keep], v[keep], most[keep], too_high[keep]
        share = np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v])
        share = np.ones_like(share) if k == passes else share / (share**2).sum(axis=0)
        less = np.zeros_like(out)
        for to, w in zip((0, 1, grid.size, grid.size + 1), share):
            np.maximum.at(less, at + to, too_high * w)
        out -= less
    return out.reshape(z.shape)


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


def parted(part: formats.Part, region, every: float = 0.5) -> tuple[formats.Part | None, formats.Part | None]:
    """A part's triangles outside a prepared `region` of the plan, and those inside it. One across its edge is cut in halves, and
    so is each half that's across it still, until no side of it is longer than `every`."""
    def across(tri: np.ndarray) -> np.ndarray:
        plan = shapely.polygons(point[tri][:, :, :2])
        return shapely.intersects(region, plan) & ~shapely.contains_properly(region, plan)

    point = np.hstack([part.pos, part.nrm, part.uv])
    over = across(part.tri)
    done, left = [part.tri[~over]], part.tri[over]
    while len(left):
        at = point[left][:, :, :3]
        side = np.linalg.norm(at - np.roll(at, -1, axis=1), axis=2)  # from each corner to the next
        k = side.argmax(axis=1)
        small = side.max(axis=1) <= every
        done.append(left[small])
        left, k = left[~small], k[~small]
        a, b, c = (left[np.arange(len(left)), (k + i) % 3] for i in range(3))
        cut, which = np.unique(np.sort(np.column_stack([a, b]), axis=1), axis=0, return_inverse=True)
        middle = which.ravel() + len(point)  # two that share the side they're cut on share its middle too
        point = np.vstack([point, point[cut].mean(axis=1)])
        halves = np.concatenate([np.column_stack([a, middle, c]), np.column_stack([middle, b, c])])
        over = across(halves)
        done.append(halves[~over])
        left = halves[over]
    tri = np.concatenate(done)
    at = point[tri][:, :, :2].mean(axis=1)
    inside = shapely.contains_xy(region, at[:, 0], at[:, 1])
    if len(point) == len(part.pos) and not inside.any():
        return part, None

    def of(some: np.ndarray) -> formats.Part | None:
        if not some.any():
            return None
        used, new = np.unique(tri[some], return_inverse=True)
        p = point[used]
        return formats.Part(part.material, p[:, :3], p[:, 3:6], p[:, 6:8], new.reshape(-1, 3))
    return of(~inside), of(inside)


def corners(pos: np.ndarray) -> np.ndarray:
    """Points by their place in plan to the centimetre, one number each, to find the same one in another mesh."""
    return np.round(pos[..., 0], 2).ravel() + 1j * np.round(pos[..., 1], 2).ravel()


def dipped(grid: Grid, z: np.ndarray, part: formats.Part, use: np.ndarray, ends: np.ndarray) -> formats.Part:
    """The triangles `use` of the track's own ground, which lie over the terrain, with the edge where that ends taken down
    under it. `ends`: the corners of those left out, in whichever mesh (`corners`), each once and in order."""
    used, tri = np.unique(part.tri[use], return_inverse=True)
    pos = np.array(part.pos[used], float)
    here = corners(pos)
    edge = grid.inside(pos) & (ends[np.searchsorted(ends, here).clip(max=len(ends) - 1)] == here if len(ends) else False)
    pos[edge, 2] = np.minimum(pos[edge, 2], grid.height(z, pos[edge]) - EDGE_UNDER_M)
    return formats.Part(part.material, pos, part.nrm[used], part.uv[used], tri.reshape(-1, 3))
