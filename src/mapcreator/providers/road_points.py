"""The states' own records of the gates, cattle grids, fords and floodways on roads, for `core.gates`.

OpenStreetMap maps some of them; a state's topographic map can hold many more (New South Wales has 21,692 cattle grids
to OpenStreetMap's 6,269 there, 26 Dec 2026). The mainland is one region per MGA zone, so a route is first placed in a
state by the states' coarse outlines (`regions.states`), as for the land parcels (`providers.parcels`), and each state
it touches is asked for its points near the route:
- New South Wales: Spatial Services' Transport Theme (`providers.nsw.road_points`), CC BY 4.0.
- Victoria: Vicmap Transport's gates, cattle grids and fords (`providers.vic.road_points`), CC BY 4.0.

A state's points are only near a road, not on OpenStreetMap's line of it, and many belong to a side road or driveway.
So each record brings the state's own road lines through the point (`roads`), and `core.gates` decides from those whether
it's on the route. The lines are never drawn, and no road is made from them.

A state that doesn't answer is left out with a warning: the route keeps what OpenStreetMap has. Answers are cached, and
only complete ones.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx
import numpy as np
import shapely

from mapcreator.config import Settings
from mapcreator.providers import cache as cache_io
from mapcreator.providers import refused
from mapcreator.providers.base import LONLAT_CRS, Attribution

log = logging.getLogger(__name__)

NEAR_M = 15.0  # points this near the route are asked for; `core.gates` keeps those within its own, shorter reach
TOUCH_M = 2.0  # a road line this near a point runs through it
SIMPLIFY_M = 1.0  # the route is sent simplified by this much
PAGE = 2000
POINTS_PER_QUERY = 200
TIMEOUT_S = 40.0
TRIES = 3


@dataclass(frozen=True)
class RoadPoints:
    """One state's records: `near(route, epsg, settings)` gives those within NEAR_M of the route (a line in the region's
    CRS, `epsg`), each `{"id", "kind", "xy", "roads"}`: `kind` one of `core.gates.STATE_KINDS`, `roads` the state's road
    lines through the point as arrays, all in that CRS. `area` names the state's outline in `regions.states`; `source`
    is the short name the build records."""

    source: str
    area: str
    near: Callable[[shapely.LineString, int, Settings], list[dict]]
    attribution: Attribution


class ServiceError(RuntimeError):
    """The service answered, but not with features."""


def arcgis_near(url: str, shape: np.ndarray, kind: str, distance_m: float, epsg: int, where: str, out_fields: str,
                settings: Settings, *, cache: str) -> list[dict]:
    """An ArcGIS layer's features (Esri JSON, in `epsg`) within `distance_m` of a line (`kind` "line") or of any of a set
    of points ("points"), paged and cached. The shape is posted, as a route is too long for an address."""
    pts = [[round(float(x), 1), round(float(y), 1)] for x, y in shape]
    ref = {"wkid": epsg}
    geometry = {"paths": [pts], "spatialReference": ref} if kind == "line" else {"points": pts, "spatialReference": ref}
    form = {
        "geometry": json.dumps(geometry),
        "geometryType": "esriGeometryPolyline" if kind == "line" else "esriGeometryMultipoint",
        "inSR": epsg, "outSR": epsg, "distance": distance_m, "units": "esriSRUnit_Meter",
        "spatialRel": "esriSpatialRelIntersects", "where": where, "outFields": out_fields, "returnGeometry": "true",
        "orderByFields": "topoid" if "topoid" in out_fields else "objectid", "resultRecordCount": PAGE, "f": "json",
    }
    key = hashlib.sha256(json.dumps([url, form], sort_keys=True).encode()).hexdigest()[:16]
    path = settings.cache_dir / cache / f"{key}.json"
    features = cache_io.read_json(path)
    if features is not None:
        return features
    features = []
    while True:
        got = _post(f"{url}/query", form | {"resultOffset": len(features)}, settings)
        features.extend(got["features"])
        if not got.get("exceededTransferLimit") or not got["features"]:
            break
    cache_io.write_json(path, features)
    return features


def _post(url: str, form: dict, settings: Settings) -> dict:
    """One page. ArcGIS reports a failed query as HTTP 200 with an "error" object."""
    for attempt in range(TRIES):
        try:
            r = httpx.post(url, data=form, timeout=TIMEOUT_S, headers={"User-Agent": settings.user_agent})
            r.raise_for_status()
            got = r.json()
            if "error" in got or "features" not in got:
                raise ServiceError(f"{url} failed: {str(got.get('error'))[:200]}")
            return got
        except (httpx.HTTPError, ServiceError, ValueError) as e:
            if attempt == TRIES - 1 or refused.by_proxy(e):
                raise
            time.sleep(3 * (attempt + 1))
    raise AssertionError("unreachable")


def with_roads(points: list[dict], lines: list[np.ndarray]) -> list[dict]:
    """Each point's record with the road lines through it (`roads`)."""
    if not points:
        return []
    shapes = [shapely.LineString(p) for p in lines]
    tree = shapely.STRtree(shapes)
    at = shapely.points([p["xy"] for p in points])
    out = [p | {"roads": []} for p in points]
    if shapes:
        for i, k in zip(*tree.query(at, predicate="dwithin", distance=TOUCH_M)):
            out[int(i)]["roads"].append(lines[int(k)])
    return out


def near(route_xy: np.ndarray, epsg: int, settings: Settings, states: tuple[RoadPoints, ...]) -> list[dict]:
    """The records near the route (points in the region's CRS) of each state whose outline it touches, each with its
    `source`. A state that fails is left out, with a warning."""
    from pyproj import Transformer

    from mapcreator.regions import states as outlines

    xy = np.asarray(route_xy, float)
    if len(xy) < 2:
        return []
    line = shapely.LineString(xy).simplify(SIMPLIFY_M)
    lon, lat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform(*shapely.get_coordinates(line).T)
    out = []
    for state in states:
        if not outlines.may_be_in(getattr(outlines, state.area), np.asarray(lon), np.asarray(lat)):
            continue
        try:
            out += [r | {"source": state.source} for r in state.near(line, epsg, settings)]
        except Exception as e:  # noqa: BLE001 - the route keeps OpenStreetMap's gates, grids and fords
            log.warning("no gates, cattle grids or fords from %s (%s: %s)", state.attribution.dataset,
                        type(e).__name__, e)
    return out
