"""OpenStreetMap's fixed speed cameras (`highway=speed_camera`, ODbL), from the local index, for the on-screen app
(`core.road_guide`).

The index keeps them as "speed_camera" points (`features.KINDS`): 1,165 in Australia (14 Dec 2026), 74 in 100 with their
limit. Against Transport for NSW's list of its own (published in 2021 and 2022), 79 in 100 of its 348 places have one within
150 m, 18 to 20 m away in the middle case. Some of the rest are gone since."""

from __future__ import annotations

import re

import shapely
from pyproj import Transformer

from mapcreator.core import road_guide
from mapcreator.core.road_guide import NEAR_M, SLACK_M, Camera
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import features, index
from mapcreator.providers.osm.car_parks import GONE

_KMH = re.compile(r"(\d{2,3})\s*(?:km/?h)?")


def limit(tag: str | None) -> int | None:
    """The limit a camera is mapped with in km/h; None where it isn't given, or not in km/h."""
    found = _KMH.fullmatch((tag or "").strip().lower())
    return int(found[1]) if found and 10 <= int(found[1]) <= 130 else None


def _roads(index_path, p: shapely.Point, epsg: int) -> list[tuple[float, tuple[str, str]]]:
    """How far each road within NEAR_M of a place is, nearest first, and its name (`core.road_guide.named`)."""
    lonlat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True)
    data = index.query(index_path, lonlat.transform_bounds(*p.buffer(NEAR_M).bounds))["elements"]
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in data if e["type"] == "node"}
    back = Transformer.from_crs(LONLAT_CRS, epsg, always_xy=True)
    out = [(p.distance(shapely.LineString(list(back.itransform([nodes[n] for n in way["nodes"]])))), road_guide.named(way["tags"]))
           for way in data if way["type"] == "way" and len(way["nodes"]) > 1]
    return sorted(x for x in out if x[0] <= NEAR_M)


def speed_cameras(index_path, route: shapely.LineString, epsg: int) -> list[Camera]:
    """The cameras within NEAR_M of `route` (EPSG:`epsg`), with the roads each is nearest. An index from before they were
    kept raises `index.IndexUnavailable` (`features.query`)."""
    out = []
    for f in features.query(index_path, "speed_camera", route.buffer(NEAR_M).bounds, epsg):
        if route.distance(f.shape) > NEAR_M or any(f.tags.get(k, "no") != "no" for k in GONE):
            continue
        roads = _roads(index_path, f.shape, epsg)
        least = roads[0][0] if roads else NEAR_M
        out.append(Camera((f.shape.x, f.shape.y), limit(f.tags.get("maxspeed")), least,
                          tuple(dict.fromkeys(name for far, name in roads if far <= least + SLACK_M))))
    return out
