"""How a country's houses look, where they aren't Australia's (`core.buildings` has those).

`Houses` is what a country fills in: what the walls and roofs are made of and in what shares, how steep the roofs are, how
many houses have a second floor, and whether they have chimneys. The rest of a building, from its outline to its windows, is
drawn as any other.

**Rows** (`rows`): houses that share a wall (a pair, a terrace) are drawn as one building with one roof along the row, a
chimney where each two meet, and one look. Mapped one by one, each deep and narrow, they'd have their gables to the street.
**Alike:** houses within the same ALIKE_M are mostly of one look, as houses built together are.

The shares are estimates of ours, not counts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Wall looks (`core.facades.wall`), each a bay wide and a storey high as the others are.
WALLS = ("brick_orange", "brick_brown", "stone_buff", "stone_grey", "harling", "pebbledash", "render_cream", "timber_dark",
         "timber_white", "timber_red", "timber_ochre", "half_timbered")
BAY_M, STOREY_M = 3.0, 2.6
TWO_WALLS_MOST_M2 = 260.0  # a building larger than this has its street storey's walls all the way up, where the two differ
ALIKE_M, ALIKE = 90.0, 0.8
ROW_M2 = (22.0, 260.0)  # one house of a row
SHARED_M = 2.5
ROW_FILL = 0.72  # a row that fills less of its rectangle turns a corner, and stays house by house
CHIMNEY_M = (0.55, 0.95)  # along the ridge and across it
CHIMNEY_UP_M, CHIMNEY_DOWN_M = 0.95, 1.2  # above the ridge, and into the roof
POT_M, POT_UP_M = 0.24, 0.35
POTS = "tiles_terracotta"


@dataclass(frozen=True)
class Houses:
    # A look of WALLS and its share; "timber_dark/harling" for a house with one over the other from the street storey up.
    walls: tuple[tuple[str, float], ...]
    roofs: tuple[tuple[str, float], ...]  # of `facades`' roofs
    pitch_deg: tuple[float, float] = (35.0, 45.0)
    two_floors: float = 0.85  # share of the houses of TWO_FROM_M2 or more
    two_from_m2: float = 34.0
    gabled: float = 0.75  # of those with a rectangle's outline and a pitched roof
    flat: float = 0.0  # share with a flat roof behind a parapet
    overhang_m: float = 0.25
    chimneys: float = 0.8
    least_m2: float = 34.0  # in a town, an outline nobody named is a shed under this
    offices: tuple[tuple[str, float], ...] = ()  # of `buildings.OFFICE_WALLS`, tall blocks of flats' too; none: Australia's
    base: str = "base_brick"  # what a shop, an office or a block of flats on a slope stands on, or "base_render"


def pick(u: float, shares: Sequence[tuple[str, float]]) -> str:
    total = np.cumsum([p for _, p in shares])
    return shares[int(min(np.searchsorted(total / total[-1], u, side="right"), len(shares) - 1))][0]


def alike(poly: shapely.Polygon, u: np.ndarray) -> np.ndarray:
    """The draws for one house's walls and roof (`u`, two): those of the houses round it, mostly."""
    x, y = poly.centroid.coords[0]
    if np.random.default_rng([3, *(int(v * 10) for v in (abs(x), abs(y)))]).random() >= ALIKE:
        return u
    return np.random.default_rng([4, *(int(abs(v) // ALIKE_M) for v in (x, y))]).random(2)


def rows(found: list, homes: tuple[str, ...] = ("house", "unknown")) -> list:
    """`core.buildings.Building`s with each row of houses as one, whose `homes` says how many."""
    at = np.array([k for k, b in enumerate(found) if b.kind in homes and b.eave is None and b.poly.is_valid
                   and ROW_M2[0] <= b.poly.area <= ROW_M2[1]], dtype=int)
    if len(at) < 2:
        return found
    polys = np.array([found[k].poly for k in at], dtype=object)
    a, b = shapely.STRtree(polys).query(polys, predicate="intersects")
    a, b = a[a < b], b[a < b]
    if not len(a):
        return found
    met = shapely.length(shapely.intersection(polys[a], polys[b])) >= SHARED_M
    a, b = a[met], b[met]
    _, group = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(at), len(at))), directed=False)
    order = np.argsort(group, kind="stable")
    out, gone = {}, set()
    for part in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        if len(part) < 2:
            continue
        whole = shapely.union_all(polys[part])
        if whole.geom_type != "Polygon" or whole.area < ROW_FILL * shapely.minimum_rotated_rectangle(whole).area:
            continue
        these = [found[k] for k in at[part].tolist()]
        first = int(at[part].min())
        levels = [x.levels for x in these if x.levels is not None]
        heights = [x.height for x in these if x.height is not None]
        out[first] = replace(found[first], poly=shapely.Polygon(whole.exterior), kind="house", homes=len(part),
                             levels=float(np.median(levels)) if levels else None,
                             height=float(np.median(heights)) if heights else None,
                             roof=next((x.roof for x in these if x.roof), None), osm=any(x.osm for x in these))
        gone |= set(at[part].tolist()) - {first}
    return [out.get(k, x) for k, x in enumerate(found) if k not in gone]


def chimneys(slopes: np.ndarray, homes: int, share: float, poly: shapely.Polygon, wall: str, storey_m: float, group, ac,
             ac_dir) -> int:
    """Chimney stacks along a roof's ridge: at each wall two homes of a row share, and at one end or both; the ends are all a
    house on its own has. `slopes`: the roof's triangles (n, 3, 3), easting, northing, height. Gives how many it drew."""
    rng = np.random.default_rng([5, *(int(abs(v) * 10) for v in poly.centroid.coords[0])])
    if not len(slopes) or rng.random() >= share:
        return 0
    points = slopes.reshape(-1, 3)
    top = float(points[:, 2].max())
    ridge = points[points[:, 2] > top - 0.05][:, :2]
    middle = ridge.mean(axis=0)
    along = np.linalg.svd(ridge - middle, full_matrices=False)[2][0] if np.ptp(ridge, axis=0).max() > 0.5 else np.array([1.0, 0.0])
    t = (ridge - middle) @ along
    lo, hi = float(t.min()) + 0.4, float(t.max()) - 0.4
    if homes > 1:
        at = lo + (hi - lo) * np.arange(rng.integers(2), homes + 1) / homes
    else:
        at = np.array([lo, hi]) if hi - lo > 6.0 and rng.random() < 0.35 else np.array([(lo, hi)[rng.integers(2)]])
    if hi <= lo:
        at = np.zeros(1)
    walls, pots = group("wall", f"plain_{wall}"), group("roof", POTS)
    across = np.array([-along[1], along[0]])
    for x in at:
        c = middle + along * x
        _stack(walls, c, along, across, CHIMNEY_M, top - CHIMNEY_DOWN_M, top + CHIMNEY_UP_M, storey_m, ac, ac_dir)
        for side in (-0.24, 0.24):
            _stack(pots, c + across * side, along, across, (POT_M, POT_M), top + CHIMNEY_UP_M, top + CHIMNEY_UP_M + POT_UP_M,
                   storey_m, ac, ac_dir)
    return len(at)


def _stack(into, c, along, across, size, low: float, high: float, storey_m: float, ac, ac_dir) -> None:
    """An upright box, open underneath."""
    a, b = along * size[0] / 2, across * size[1] / 2
    ring = [c - a - b, c + a - b, c + a + b, c - a + b]
    v = (high - low) / storey_m
    for p, q in zip(ring, ring[1:] + ring[:1]):
        d = (q - p) / np.linalg.norm(q - p)
        u = float(np.linalg.norm(q - p)) / BAY_M
        into.quad(ac(*p, low), ac(*q, low), ac(*q, high), ac(*p, high), ac_dir(d[1], -d[0], 0.0),
                  [(0.0, v), (u, v), (u, 0.0), (0.0, 0.0)])
    into.quad(*(ac(*p, high) for p in ring), ac_dir(0.0, 0.0, 1.0),
              [(0.0, 0.0), (size[0] / BAY_M, 0.0), (size[0] / BAY_M, size[1] / BAY_M), (0.0, size[1] / BAY_M)])
