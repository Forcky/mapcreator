"""OpenStreetMap's guard rails, concrete barriers and wire rope barriers (ODbL), from the local index, for `core.road_survey`.

The index keeps them as "road_barrier" lines (`features.KINDS`): 4,448 guard rails in Australia, 1,076 concrete barriers and 249
wire rope ones (December 2026). They're beside a small part of the country's roads, so a road with none mapped may still have one.
Its retaining walls, in the same kind, aren't read.
"""

from __future__ import annotations

import numpy as np
import shapely
from pyproj import Transformer

from mapcreator.core.road_survey import CONCRETE, RAIL, WIRE, Barrier, Survey
from mapcreator.providers.osm import features, roads
from mapcreator.providers.osm.car_parks import GONE

SOURCE = "OpenStreetMap"  # `Barrier.source`
KINDS = {"guard_rail": RAIL, "jersey_barrier": CONCRETE, "cable_barrier": WIRE}
# Roadworks' barriers, and what isn't a road's: a row of stones, or tyres round a kart track.
NOT_THESE = frozenset({"plastic", "stone", "tyres", "rubber"})
# On the ground, in the open. A bridge's own barrier is its parapet, which the build draws.
HERE = {"layer": ("0",), "level": ("0",), "location": ("outdoor", "surface", "overground"), "indoor": ("no",),
        "tunnel": ("no",), "bridge": ("no",)}


def on_the_ground(tags: dict) -> bool:
    return all(tags[k].strip().lstrip("+") in ok for k, ok in HERE.items() if k in tags)


def barrier(line: shapely.LineString, tags: dict) -> Barrier | None:
    """One mapped barrier, or None for one that isn't a road's, isn't there any more, or isn't on the ground."""
    kind, material = KINDS.get(tags.get("barrier")), tags.get("material", "").split(";")[0].strip().lower()
    if (kind is None or material in NOT_THESE or any(tags.get(k, "no") != "no" for k in GONE)
            or not on_the_ground(tags)):
        return None
    return Barrier(line, CONCRETE if material == "concrete" else kind, SOURCE, traced=True)


def survey(settings, bbox: tuple[float, float, float, float], epsg: int) -> Survey:
    """The safety barriers crossing `bbox` (EPSG:`epsg`) and, where there are any, the roads one may be beside. An index
    from before they were kept raises `index.IndexUnavailable` (`features.query`)."""
    found = [b for f in features.query(settings.osm_index, "road_barrier", bbox, epsg)
             if f.shape.geom_type == "LineString" and (b := barrier(f.shape, f.tags)) is not None]
    if not found:
        return Survey()
    lonlat = Transformer.from_crs(epsg, features.LONLAT_CRS, always_xy=True).transform_bounds(*bbox, densify_pts=21)
    data = roads.for_bbox(lonlat, settings)["elements"]
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in data if e["type"] == "node"}
    lines = [shapely.LineString([nodes[n] for n in e["nodes"]]) for e in data
             if e["type"] == "way" and len(e["nodes"]) > 1 and on_the_ground(e["tags"])]
    to_xy = Transformer.from_crs(features.LONLAT_CRS, epsg, always_xy=True)
    return Survey(barriers=found, roads=list(shapely.transform(
        np.array(lines, dtype=object), lambda c: np.column_stack(to_xy.transform(*c.T)))) if lines else [])
