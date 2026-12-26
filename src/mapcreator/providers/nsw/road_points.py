"""New South Wales' gates, cattle grids, fords and floodways, from Spatial Services' Transport Theme, queried along a
route and cached (`providers.road_points`, `core.gates`).

Three layers of the theme are read, on the MapServer (the FeatureServer of the cadastre left features out of its pages,
`providers.nsw.cadastre`):
- TrafficControlDevice: `classsubtype` 1 is a gate (56,549 in the state) and 2 a cattle grid (21,692). The service gives
  the codes no names, so they were checked against OpenStreetMap: 41% of its NSW cattle grids have a 2 within 10 m.
- Crossing: 3 is a floodway (5,006) and 4 a ford (2,805). Data.NSW's words for them: a floodway is "a section of road
  specifically designed to allow periodic or permanent subjection to water inundation", and a ford "a shallow or flat
  portion of a bed of a watercourse where a crossing may be affected".
- RoadSegment: the road lines through each point, with no other field: they only say which road a point is on.

Only points in use (`operationalstatus` 1) are asked for. The stated accuracy is about 10 m; measured against
OpenStreetMap's roads the middle grid is 1.9 m off the line and the middle floodway 1.5 m (all probed 26 Dec 2026).

Licence: the item's page on the NSW Spatial Collaboration Portal says "Open" and "Creative Commons" and links the
portal's terms, whose clause 7.2 licenses open data under CC BY 4.0 unless stated otherwise (read 26 Dec 2026).
"""

from __future__ import annotations

import numpy as np
import shapely

from mapcreator.config import Settings
from mapcreator.providers import road_points as rp
from mapcreator.providers.base import Attribution

URL = "https://portal.spatial.nsw.gov.au/server/rest/services/NSW_Transport_Theme_multiCRS/MapServer"
DEVICES, CROSSINGS, ROADS = f"{URL}/1", f"{URL}/2", f"{URL}/5"
KINDS = {DEVICES: {1: "gate", 2: "cattle_grid"}, CROSSINGS: {3: "floodway", 4: "ford"}}
CACHE = "nsw_road_points"

ATTRIBUTION = Attribution(
    dataset="NSW Transport Theme (gates, cattle grids, fords and floodways)",
    holder="© State of New South Wales (Spatial Services, a business unit of the Department of Customer Service NSW)",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="For current information go to spatial.nsw.gov.au.",
)


def near(route: shapely.LineString, epsg: int, settings: Settings) -> list[dict]:
    """The points within `road_points.NEAR_M` of the route, with the state's road lines through each."""
    shape = shapely.get_coordinates(route)
    points = []
    for url, kinds in KINDS.items():
        where = f"classsubtype IN ({', '.join(map(str, kinds))}) AND operationalstatus = 1"
        for f in rp.arcgis_near(url, shape, "line", rp.NEAR_M, epsg, where, "topoid,classsubtype", settings,
                                cache=CACHE):
            kind, at = kinds.get(f["attributes"]["classsubtype"]), f.get("geometry") or {}
            if kind is not None and "x" in at:
                points.append({"id": int(f["attributes"]["topoid"]), "kind": kind, "xy": (at["x"], at["y"])})
    lines = {}
    for k in range(0, len(points), rp.POINTS_PER_QUERY):
        some = np.array([p["xy"] for p in points[k:k + rp.POINTS_PER_QUERY]], float)
        for f in rp.arcgis_near(ROADS, some, "points", rp.TOUCH_M, epsg, "1=1", "topoid", settings, cache=CACHE):
            for i, path in enumerate((f.get("geometry") or {}).get("paths") or []):
                if len(path) >= 2:
                    lines[f["attributes"]["topoid"], i] = np.asarray(path, float)[:, :2]
    return rp.with_roads(points, list(lines.values()))


ROAD_POINTS = rp.RoadPoints("nsw", "NSW", near, ATTRIBUTION)
