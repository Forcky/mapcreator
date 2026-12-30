"""OpenStreetMap's streets, driveways and tracks round a route (ODbL), for the ground beside it (`core.streets`)."""

from __future__ import annotations

import shapely
from pyproj import Transformer

from mapcreator.core import keep_right, section, streets, usual_roads
from mapcreator.core.junctions import driveway_width
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import roads

FAINT_GRADES = frozenset({"grade5"})  # a track that's two lines in the grass
GRASS = frozenset({"grass", "grass_paver"})


def ways(settings, bbox: tuple[float, float, float, float], epsg: int, usual=None) -> list[streets.Street]:
    """The ways a car can drive on that cross `bbox` (EPSG:`epsg`), on the ground, in the open or through a building, as wide as the country's
    `core.usual_roads` where it has them. The index's errors are the caller's (`roads.INDEX_ERRORS`)."""
    return _read(settings, bbox, epsg, (roads.for_bbox, roads.service_ways_for_bbox),
                 lambda line, tags: street(line, usual_roads.with_usual(tags, usual)) if drawn(_open(tags)) else None)


def _open(tags: dict) -> dict:
    """A way's tags, without the "tunnel" that is a building with a street through it (`core.over_streets`)."""
    return {k: v for k, v in tags.items() if k != "tunnel"} if tags.get("tunnel") == "building_passage" else tags


def _read(settings, bbox, epsg: int, sources, make) -> list[streets.Street]:
    box = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform_bounds(*bbox, densify_pts=21)
    to_xy = Transformer.from_crs(LONLAT_CRS, epsg, always_xy=True)
    out = []
    for data in (keep_right.read(source(box, settings), epsg) for source in sources):
        nodes = [e for e in data["elements"] if e["type"] == "node"]
        if not nodes:
            continue
        at = dict(zip([n["id"] for n in nodes],
                      zip(*to_xy.transform([n["lon"] for n in nodes], [n["lat"] for n in nodes]))))
        for w in data["elements"]:
            line = [at[n] for n in w["nodes"] if n in at] if w["type"] == "way" else ()
            if len(line) > 1 and (made := make(shapely.LineString(line), w["tags"])) is not None:
                out.append(made)
    return out


# How wide a path is where it isn't mapped: the middle of those that are, in Australia (Dec 2026: 18,000 bike paths, 26,000
# footpaths), and of the walking malls'.
PATH_WIDTH_M = {"cycleway": 2.0, "footway": 1.2, "path": 1.2, "pedestrian": 5.0}
PATH_WIDEST_M = 12.0
PAVING = frozenset({"concrete", "concrete:plates", "concrete:lanes", "paving_stones", "bricks", "brick", "sett",
                    "cobblestone", "paved"})
# Surfaces that look like the ground beside them, or stand off it.
NO_GROUND = frozenset({"grass", "dirt", "earth", "ground", "mud", "sand", "rock", "woodchips", "wood", "metal"})


def paths(settings, bbox: tuple[float, float, float, float], epsg: int) -> list[streets.Street]:
    """The footpaths and bike paths crossing `bbox` (EPSG:`epsg`) that show on the ground, as `ways` has the streets."""
    return _read(settings, bbox, epsg, (roads.railways_and_paths_for_bbox,), path)


def path(line: shapely.LineString, tags: dict) -> streets.Street | None:
    """One path, or None for one that isn't drawn: a crossing, steps, a dirt track, and a walking track (`highway=path`)
    nobody has said is made of anything."""
    highway, surface = tags.get("highway"), tags.get("surface")
    if highway not in PATH_WIDTH_M or surface in NO_GROUND or not drawn(tags):
        return None
    if tags.get("footway") in ("crossing", "access_aisle", "traffic_island") or tags.get("covered", "no") != "no":
        return None
    made = section.surface_class(tags)
    if surface in PAVING:
        ground = streets.CONCRETE
    elif made is None:
        if highway == "path":
            return None
        ground = ""  # taken to be concrete (`core.streets.paths`)
    else:
        ground = streets.SEALED if made == section.SEALED else streets.BARE
    width = section._parse_metres(tags.get("width")) or PATH_WIDTH_M[highway]
    return streets.Street(line, float(min(max(width, 0.8), PATH_WIDEST_M)), streets.PATH, ground)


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
    return streets.Street(line, float(width), kind, ground, covered=tags.get("tunnel") == "building_passage" or tags.get("covered", "no") != "no")
