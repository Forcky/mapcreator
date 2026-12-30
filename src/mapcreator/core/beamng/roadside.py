"""What stands along the side roads further out than the track's own scenery reaches.

An ordinary track has its houses and trees as far as `reach.SCENERY_M` from the road, which is all its driver sees up close. Here
the side roads can be driven to the edge of the level, and round Fern Tree 130 of their 158 km are further out than that. So as far
as `OUT_M` from the road there are houses along them (`strips`, `squares`: where to ask a map for them, the nearest first), and trees
as the track has them on ground like that (`trees`). Further out still there's only the ground.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import shapely

from mapcreator.core import reach
from mapcreator.core.beamng import ground

OUT_M = 1500.0  # from the road
HOUSES_M, TREES_M = 60.0, 45.0  # from a side road's middle
MOST_HOUSES, MOST_TREES = 8000, 30_000  # the nearest to the road, for the size of the level
SQUARE_M = 2000.0  # of the ground, that a map is asked for at a time: theLIST takes a second to answer however few there are
EDGE_M = 60.0  # nothing stands nearer to the level's own edge
# Ground that's only known to have trees over it, and the kinds of ground the track's own trees say how close they stand there by.
CANOPY, WOODED = "terrain_canopy", ("terrain_canopy", "terrain_forest", "terrain_woodland", "terrain_rough", "terrain_bracken")
YARDS, OPEN = "terrain_mown", "terrain"  # and what's between a town's houses, by its open ground with its gardens
LEAST_HA = 5.0  # on less ground than this the track's trees say nothing
CANOPY_PER_HA, MOST_PER_HA = 50.0, 120.0


def strips(sides: Sequence[np.ndarray], routes: Sequence[shapely.LineString], within: shapely.Geometry) -> shapely.Geometry:
    """The parts of the `sides`, side roads' lines in plan, that are past the track's own scenery and no further out than `OUT_M`."""
    line = shapely.union_all([shapely.simplify(r, 1.0) for r in routes])
    ring = shapely.difference(shapely.intersection(shapely.buffer(line, OUT_M), within), shapely.buffer(line, reach.SCENERY_M))
    return shapely.intersection(shapely.multilinestrings([shapely.LineString(s) for s in sides]), ring) if len(sides) else shapely.MultiLineString()


def squares(strip: shapely.Geometry, routes: Sequence[shapely.LineString]) -> list[tuple[float, tuple[float, float, float, float]]]:
    """Boxes that hold all that's beside a `strip`, the nearest to the road first, each with how far from it that is."""
    beside = shapely.buffer(strip, HOUSES_M)
    if beside.is_empty:
        return []
    lo, hi = (np.floor(np.array(beside.bounds[k:k + 2]) / SQUARE_M).astype(int) for k in (0, 2))
    boxes = np.array([(i, j, i + 1, j + 1) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1)]) * SQUARE_M
    shapely.prepare(beside)
    boxes = boxes[shapely.intersects(beside, shapely.box(*boxes.T))]
    far = shapely.distance(shapely.union_all(list(routes)), shapely.box(*boxes.T))
    return [(float(far[k]), tuple(map(float, boxes[k]))) for k in np.argsort(far, kind="stable")]


def trees(strip: shapely.Geometry, routes: Sequence[shapely.LineString], blocked: shapely.Geometry, grid: ground.Grid, layers: np.ndarray,
          names: Sequence[str], known: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Trees along a `strip`, off what's `blocked`: as close together as the track's own (`known`: their kind, place, angle and size)
    are on ground of that name, and each one a copy of one of them. `layers`: the ground at each of the `grid`'s posts, as an index
    into `names`. The nearest to the road, if they're too many."""
    none = {k: v[:0] for k, v in known.items()}
    if strip.is_empty or not len(known["pos"]):
        return none
    own, beside = (shapely.buffer(shapely.union_all([shapely.simplify(g, 1.0) for g in gs]), m) for gs, m in (
        (routes, reach.SCENERY_M), (shapely.get_parts(strip), TREES_M)))
    at = np.round((known["pos"][:, :2] - (grid.x0, grid.y0)) / grid.cell).astype(int).clip(0, grid.size - 1)
    of = layers[at[:, 1], at[:, 0]]  # what each tree stands on
    step = max(round(8 / grid.cell), 1)
    seen = shapely.contains_xy(own, *(p[::step, ::step].copy() for p in grid.points()))
    count = len(names)
    hectares = np.bincount(layers[::step, ::step][seen], minlength=count)[:count] * (step * grid.cell)**2 / 1e4
    stand = np.bincount(of, minlength=count)[:count].astype(float)
    group = {CANOPY: [k for k, n in enumerate(names) if n in WOODED], YARDS: [k for k, n in enumerate(names) if n == OPEN]}
    near = _mask(grid, beside)
    out: dict[str, list] = {k: [] for k in known}
    for k, name in enumerate(names):
        here = near & (layers == k)
        if not here.any():
            continue
        like = group.get(name, [k])
        area = hectares[like].sum()
        each = stand[like].sum() / area if area >= LEAST_HA else CANOPY_PER_HA if name == CANOPY else 0.0
        those = np.flatnonzero(np.isin(of, like))
        those = those if len(those) else np.arange(len(of))
        posts = np.flatnonzero(here)
        made = np.repeat(posts, rng.poisson(min(each, MOST_PER_HA) * grid.cell**2 / 1e4, len(posts)))
        copy = rng.choice(those, len(made))
        xy = np.column_stack([made % grid.size, made // grid.size]) + rng.uniform(-0.5, 0.5, (len(made), 2))
        for key, v in known.items():
            out[key].append(v[copy])
        out["pos"][-1] = np.column_stack([xy * grid.cell + (grid.x0, grid.y0), np.zeros(len(made))])
        out["angle"][-1] = rng.uniform(0, 2 * np.pi, len(made))
    got = {k: np.concatenate(v) if v else none[k] for k, v in out.items()}
    shapely.prepare(blocked)
    p = got["pos"]
    keep = np.flatnonzero(shapely.contains_xy(beside, p[:, 0], p[:, 1]) & ~shapely.contains_xy(blocked, p[:, 0], p[:, 1]))
    if len(keep) > MOST_TREES:
        far = shapely.distance(shapely.union_all([shapely.simplify(r, 1.0) for r in routes]), shapely.points(p[keep, :2]))
        keep = np.sort(keep[np.argsort(far, kind="stable")[:MOST_TREES]])
    return {k: v[keep] for k, v in got.items()}


def _mask(grid: ground.Grid, shape: shapely.Geometry) -> np.ndarray:
    """The posts of the `grid` in a `shape`, part by part, as most of the grid is nowhere near it."""
    out = np.zeros((grid.size, grid.size), bool)
    for part in shapely.get_parts(shape):
        shapely.prepare(part)
        a, b = (np.array(part.bounds).reshape(2, 2) - (grid.x0, grid.y0)) / grid.cell
        (i0, j0), (i1, j1) = np.floor(a).astype(int).clip(0, grid.size), (np.ceil(b).astype(int) + 1).clip(0, grid.size)
        for i in range(i0, i1, 256):
            for j in range(j0, j1, 256):
                x, y = np.meshgrid(grid.x0 + np.arange(i, min(i + 256, i1)) * grid.cell, grid.y0 + np.arange(j, min(j + 256, j1)) * grid.cell)
                if shapely.intersects(part, shapely.box(x[0, 0], y[0, 0], x[-1, -1], y[-1, -1])):
                    out[j:j + x.shape[0], i:i + x.shape[1]] |= shapely.contains_xy(part, x, y)
    return out
