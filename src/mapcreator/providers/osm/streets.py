"""OpenStreetMap's streets, driveways and tracks round a route (ODbL), for the ground beside it (`core.streets`)."""

from __future__ import annotations

import shapely
from pyproj import Transformer

from mapcreator.core import section, streets
from mapcreator.core.junctions import driveway_width
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import roads

FAINT_GRADES = frozenset({"grade5"})  # a track that's two lines in the grass
GRASS = frozenset({"grass", "grass_paver"})


def ways(settings, bbox: tuple[float, float, float, float], epsg: int) -> list[streets.Street]:
    """The ways a car can drive on that cross `bbox` (EPSG:`epsg`), on the ground and in the open. The index's errors are the
    caller's (`roads.INDEX_ERRORS`)."""
    box = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform_bounds(*bbox, densify_pts=21)
    to_xy = Transformer.from_crs(LONLAT_CRS, epsg, always_xy=True)
    out = []
    for data in (roads.for_bbox(box, settings), roads.service_ways_for_bbox(box, settings)):
        nodes = [e for e in data["elements"] if e["type"] == "node"]
        if not nodes:
            continue
        at = dict(zip([n["id"] for n in nodes],
                      zip(*to_xy.transform([n["lon"] for n in nodes], [n["lat"] for n in nodes]))))
        for w in data["elements"]:
            if w["type"] != "way" or not drawn(tags := w["tags"]):
                continue
            line = [at[n] for n in w["nodes"] if n in at]
            if len(line) > 1:
                out.append(street(shapely.LineString(line), tags))
    return out


def drawn(tags: dict) -> bool:
    """Whether a way shows on the ground: not a bridge or a tunnel, nor a track or driveway that's grass."""
    if any(tags.get(k, "no") not in ("no", "0") for k in ("bridge", "tunnel", "layer", "area")):
        return False
    return tags.get("surface") not in GRASS and tags.get("tracktype") not in FAINT_GRADES


def street(line: shapely.LineString, tags: dict) -> streets.Street:
    highway = tags.get("highway")
    kind = (streets.TRACK if highway == "track" else streets.ROAD if highway != "service" or tags.get("service") == "alley"
            else streets.DRIVEWAY if tags.get("service") == "driveway" else streets.SERVICE)
    surface = section.surface_class(tags)
    ground = "" if surface is None else streets.SEALED if surface == section.SEALED else streets.BARE
    if highway in ("service", "track"):
        width, _ = driveway_width(tags)
    else:
        width, _ = section.width_from_tags(tags, unsealed=ground == streets.BARE)
    return streets.Street(line, float(width), kind, ground)
