"""OpenStreetMap's rivers, lakes and dams (ODbL), from the local index: the mainland's mapped water.

ESA WorldCover, where water comes from otherwise, is read from 10 m satellite pixels, so a river narrower than that, or
one with trees leaning over it, isn't in it. OSM maps such a river's two banks as an area.

The index keeps (`features.KINDS`, from layout 8) the areas, `natural=water` and the older `waterway=riverbank`, and the
lines of `waterway=river`, which say which of the areas without a `water=*` tag are rivers. What a build draws of them
(`select`):

- Not what's tagged `intermittent` or `seasonal`, nor pools, tanks and treatment ponds, nor water in a tunnel.
- Not a wide area the satellite sees as dry ground (`dry`): many inland rivers and lakes hold water for a few weeks in
  a year, and aren't always tagged so.
- A river mapped only as a line isn't drawn unless it's tagged `intermittent=no`, at an estimated width where it has no
  `width` tag: nothing else says that it runs all year.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import shapely

from mapcreator.core.water import Mapped
from mapcreator.providers.osm import features

FLOWING = frozenset({"river", "stream", "canal", "rapids", "stream_pool", "fish_pass", "lock", "ditch", "drain"})
NOT_WATER = frozenset({"wastewater", "pool", "reflecting_pool", "tank", "moat", "fountain"})
RIVER_WIDTH_M = 4.0  # estimated, for a river mapped as a line without a `width`
WIDTHS_M = (1.5, 100.0)
RIVER_SHARE_M = 20.0  # an area without a `water` tag is a river's where this much of a river's line runs in it

# When a wide area is dry (`dry`), by ESA WorldCover's classes.
CELL_M = 10.0
CORE_M = 10.0  # this far in from the banks, where a cell is all one or the other
CORE_CELLS = 12
WET_SHARE = 0.1
SATELLITE_WATER = 80
UNSEEN = (0, 10, 90, 95)  # no data, trees, wetland and mangroves: water may lie under them


def query(index_path, bbox: tuple[float, float, float, float], epsg: int) -> list[tuple[dict, shapely.Geometry]]:
    """(tags, geometry) of the water areas and river lines crossing `bbox`, in EPSG:`epsg` (`features.query`)."""
    return [(f.tags, f.shape) for kind in ("water", "river") for f in features.query(index_path, kind, bbox, epsg)]


def _yes(value) -> bool:
    return str(value or "no").strip().lower() not in ("no", "")


def _width(tags) -> float | None:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*m?\s*", str(tags.get("width") or ""))
    return float(m[1]) if m and WIDTHS_M[0] <= float(m[1]) <= WIDTHS_M[1] else None


def select(found: list[tuple[dict, shapely.Geometry]], near: shapely.Geometry,
           classes: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> list[Mapped]:
    """The water to draw near the route (`near`, a corridor), of what `query` found. `classes`: ESA WorldCover's class
    at points, for `dry`; without it nothing is held to be dry."""
    rivers = [g for tags, g in found if g.geom_type == "LineString"]
    river = shapely.union_all(rivers) if rivers else None
    wet, not_wet, lines = [], [], []
    for tags, g in found:
        if not g.intersects(near) or _yes(tags.get("tunnel")) or _yes(tags.get("covered")):
            continue
        comes_and_goes = _yes(tags.get("intermittent")) or _yes(tags.get("seasonal"))
        if g.geom_type == "LineString":
            if not comes_and_goes and str(tags.get("intermittent") or "").strip().lower() == "no":
                lines.append(Mapped(g, flowing=True, width_m=_width(tags) or RIVER_WIDTH_M))
            continue
        kind = tags.get("water")
        if kind in NOT_WATER:
            continue
        polygons = shapely.union_all([p for p in shapely.get_parts(shapely.get_parts(g)) if p.geom_type == "Polygon"])
        if comes_and_goes or (classes is not None and dry(polygons.intersection(near), classes)):
            not_wet.append(polygons)
            continue
        flowing = tags.get("waterway") == "riverbank" or kind in FLOWING
        if kind is None and not flowing and river is not None:
            flowing = river.intersection(polygons).length >= RIVER_SHARE_M
        wet += [Mapped(p, flowing=flowing) for p in shapely.get_parts(polygons)]
    if lines and not_wet:
        gone = shapely.union_all(not_wet)
        lines = [Mapped(p, True, m.width_m) for m in lines for p in shapely.get_parts(m.shape.difference(gone))
                 if p.length > 0]
    return wet + lines


def told(found: list[tuple[dict, shapely.Geometry]]) -> shapely.Geometry | None:
    """Where OSM itself says whether there's water: its areas, wet or not, and the lines tagged `intermittent` or
    `seasonal`, either way. None where it says nothing."""
    says = [g for tags, g in found if g.geom_type != "LineString" or "intermittent" in tags or "seasonal" in tags]
    return shapely.union_all(says) if says else None


def dry(area: shapely.Geometry, classes: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> bool:
    """Whether the satellite sees dry ground where the map has water: an area wide enough to hold whole cells, with
    next to none of the cells it can see into being water."""
    core = area.buffer(-CORE_M)
    if core.is_empty or core.area < CORE_CELLS * CELL_M ** 2:
        return False
    shapely.prepare(core)
    seen = []
    for part in shapely.get_parts(core):
        x0, y0, x1, y1 = part.bounds
        x, y = (v.ravel() for v in np.meshgrid(np.arange(x0, x1, CELL_M) + CELL_M / 2,
                                               np.arange(y0, y1, CELL_M) + CELL_M / 2))
        inside = shapely.contains_xy(part, x, y)
        if inside.any():
            seen.append(np.asarray(classes(x[inside], y[inside])))
    cells = np.concatenate(seen) if seen else np.zeros(0)
    cells = cells[~np.isin(cells, UNSEEN)]
    return len(cells) >= CORE_CELLS and bool(np.mean(cells == SATELLITE_WATER) < WET_SHARE)
