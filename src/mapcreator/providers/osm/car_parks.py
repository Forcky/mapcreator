"""OpenStreetMap's car parks (ODbL), from the local index: their outlines and surfaces, and the ways through them.

The index keeps `amenity=parking` areas (`features.KINDS`), and the service roads with their node ids. Only open car parks
on the ground are given: not a building's, a roof's or an underground one, nor bays marked along a street
(`parking=street_side`), which are the street's.
"""

from __future__ import annotations

import logging

import numpy as np
import shapely
from pyproj import Transformer

from mapcreator.core.car_parks import BARE, SEALED, CarPark
from mapcreator.core.car_parks import CONCRETE as SOLID
from mapcreator.core.car_parks import GRASS as GRASSY
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import features, roads

log = logging.getLogger(__name__)

NOT_OPEN = frozenset({"street_side", "lane", "on_kerb", "half_on_kerb", "shoulder", "multi-storey", "underground", "rooftop",
                      "garage", "garages", "garage_boxes", "carport", "carports", "sheds"})
ASPHALT = frozenset({"asphalt", "paved", "chipseal"})
CONCRETE = frozenset({"concrete", "concrete:plates", "concrete:lanes", "paving_stones", "sett", "bricks", "brick",
                      "cobblestone", "unhewn_cobblestone", "metal", "interlock", "tiles"})
GRASS = frozenset({"grass", "grass_paver", "woodchips", "artificial_turf"})
GONE = ("disused", "abandoned", "construction", "proposed")


def kind_of(tags: dict) -> str | None:
    """A car park's ground (`core.car_parks`), "" where OSM doesn't say; None for one that isn't on the ground in the
    open."""
    if (tags.get("parking") in NOT_OPEN or tags.get("building", "no") != "no" or tags.get("covered") == "yes"
            or tags.get("location", "surface") not in ("surface", "outdoor", "overground")
            or tags.get("layer", "0").lstrip("+") not in ("0", "") or any(tags.get(k, "no") != "no" for k in GONE)):
        return None
    surface = tags.get("surface", "").split(";")[0].strip()
    if not surface:
        return ""
    return SEALED if surface in ASPHALT else SOLID if surface in CONCRETE else GRASSY if surface in GRASS else BARE


def car_parks(settings, bbox: tuple[float, float, float, float], epsg: int) -> list[CarPark]:
    """The car parks crossing `bbox` (EPSG:`epsg`). An index from before they were kept raises `index.IndexUnavailable`
    (`features.query`)."""
    found = [(f.shape, ground) for f in features.query(settings.osm_index, "car_park", bbox, epsg)
             if (ground := kind_of(f.tags)) is not None]
    if not found:
        return []
    shapes = np.array([g for g, _ in found], dtype=object)
    ways = _ways(settings, shapely.total_bounds(shapes), epsg)
    aisles, others = ([line for line, aisle in ways if aisle is want] for want in (True, False))
    inside = [_through(shapes, lines) for lines in (aisles, others)]
    return [CarPark(shape, tuple(inside[0][i]), tuple(inside[1][i]), ground) for i, (shape, ground) in enumerate(found)]


def _ways(settings, bbox, epsg: int) -> list[tuple[shapely.LineString, bool]]:
    """The service roads crossing `bbox`, and whether each is a parking aisle; none where they can't be read."""
    box = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform_bounds(*bbox, densify_pts=21)
    try:
        data = roads.service_ways_for_bbox(box, settings)
    except roads.INDEX_ERRORS as e:
        log.warning("the ways through OSM's car parks unavailable: %s", e)
        return []
    nodes = [e for e in data["elements"] if e["type"] == "node"]
    to_xy = Transformer.from_crs(LONLAT_CRS, epsg, always_xy=True)
    at = dict(zip([n["id"] for n in nodes],
                  zip(*to_xy.transform([n["lon"] for n in nodes], [n["lat"] for n in nodes])))) if nodes else {}
    out = []
    for w in data["elements"]:
        if w["type"] == "way" and w["tags"].get("highway") == "service":
            line = [at[n] for n in w["nodes"] if n in at]
            if len(line) > 1:
                out.append((shapely.LineString(line), w["tags"].get("service") == "parking_aisle"))
    return out


def _through(shapes: np.ndarray, lines: list) -> list[list]:
    """The parts of the lines in each shape."""
    out: list[list] = [[] for _ in shapes]
    if lines:
        for i, j in zip(*shapely.STRtree(lines).query(shapes, "intersects")):
            out[i] += [g for g in shapely.get_parts(shapely.intersection(lines[j], shapes[i]))
                       if g.geom_type == "LineString" and g.length > 1.0]
    return out
