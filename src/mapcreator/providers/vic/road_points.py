"""Victoria's gates and cattle grids on roads, from Vicmap Transport's road infrastructure points, asked for
along a route by the open WFS and cached (`providers.road_points`, `core.gates`).

Two layers are read:
- `tr_road_infrastructure`: `feature_type_code` says what a point is; only `gate` is read. A gate whose
  `structure_type` is 3 is a cattle grid: the published description lists cattle grids in the layer but its codes
  aren't explained where the data is, so they were checked against OpenStreetMap. Of the points with a 3 that have one of
  its gates or grids within 12 m, 217 are its cattle grids and 53 its gates; with an 8, 20 and 176; with none, 9
  and 539 (27 Dec 2026). The layer runs over the New South Wales border, where nearly all its grids are: only 3 are inside
  Victoria. No code says whether a gate is locked or gone.
  Its fords (`ford`) are left out for now: some are on climbs and above steep banks, where a ford's water isn't drawn
  right yet (`core.gates`), so a route has OpenStreetMap's there. There are no floodways.
- `tr_road`: the road lines through each point. They only say which road a point is on.

Every one of a dozen points sampled of each kind lies on Vicmap's own road lines, where two of them meet. Against
OpenStreetMap's roads and tracks, half the gates are within 3.3 m in the Dandenongs (94 gates) and 1.3 m in inner
Melbourne (102), and 88% and 98% within 15 m (all measured 27 Dec 2026).

Licence: Vicmap Transport's page on DataVic gives Creative Commons Attribution 4.0 International.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
import shapely.geometry
import shapely.ops

from mapcreator.config import Settings
from mapcreator.providers import parcels
from mapcreator.providers import road_points as rp
from mapcreator.providers.base import Attribution

URL = "https://opendata.maps.vic.gov.au/geoserver/wfs"
POINTS = "open-data-platform:tr_road_infrastructure"
ROADS = "open-data-platform:tr_road"
GRID = "3"  # a gate's `structure_type` when it's a cattle grid
CACHE = "vic_road_points"
PAGE = 2000
BOX_M = 2000.0  # the route is asked for in boxes round lengths of it about this long
FETCH_WORKERS = 4

ATTRIBUTION = Attribution(
    dataset='"Vicmap Transport" (gates and cattle grids)',
    holder="© Copyright State Government of Victoria",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)


def near(route: shapely.LineString, epsg: int, settings: Settings) -> list[dict]:
    """The points within `road_points.NEAR_M` of the route, with the state's road lines through each."""
    def ask(layer: str, fields: str, boxes: list) -> list[list[dict]]:
        with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
            try:
                return list(pool.map(lambda box: parcels.wfs_features(URL, layer, box, epsg, fields, settings,
                                                                      cache=CACHE, page=PAGE, sort_by="ufi"), boxes))
            except Exception:
                pool.shutdown(wait=False, cancel_futures=True)  # a service that's down isn't asked for the rest
                raise

    found = {}
    for f in (f for got in ask(POINTS, "ufi,feature_type_code,structure_type,geom", _boxes(route)) for f in got):
        kind, xy = _kind(f["properties"]), _coordinates(f)
        if kind is not None and len(xy) and shapely.dwithin(route, shapely.Point(xy[0]), rp.NEAR_M):
            found[int(f["properties"]["ufi"])] = {"id": int(f["properties"]["ufi"]), "kind": kind,
                                                  "xy": (float(xy[0][0]), float(xy[0][1]))}
    points = [found[k] for k in sorted(found)]
    around = [tuple(round(v, 1) for v in shapely.Point(p["xy"]).buffer(rp.TOUCH_M).bounds) for p in points]
    lines = {}
    for f in (f for got in ask(ROADS, "ufi,geom", around) for f in got):
        for i, part in enumerate(shapely.get_parts(shapely.geometry.shape(f["geometry"])) if f.get("geometry") else ()):
            lines[f["properties"]["ufi"], i] = shapely.get_coordinates(part)
    return rp.with_roads(points, list(lines.values()))


def _kind(properties: dict) -> str | None:
    kind = properties.get("feature_type_code")
    if kind != "gate":
        return None
    return "cattle_grid" if str(properties.get("structure_type")) == GRID else "gate"


def _boxes(route: shapely.LineString) -> list[tuple]:
    """Boxes round lengths of the route, `road_points.NEAR_M` beyond it, to the metre."""
    out = []
    for a in np.arange(0.0, max(route.length, 1e-9), BOX_M):
        x0, y0, x1, y1 = shapely.ops.substring(route, a, min(a + BOX_M, route.length)).buffer(rp.NEAR_M).bounds
        out.append((float(np.floor(x0)), float(np.floor(y0)), float(np.ceil(x1)), float(np.ceil(y1))))
    return out


def _coordinates(feature: dict) -> np.ndarray:
    geometry = feature.get("geometry")
    return shapely.get_coordinates(shapely.geometry.shape(geometry)) if geometry else np.empty((0, 2))


ROAD_POINTS = rp.RoadPoints("vic", "VICTORIA", near, ATTRIBUTION)
