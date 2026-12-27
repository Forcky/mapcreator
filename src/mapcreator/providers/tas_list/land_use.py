"""Tasmanian Land Use 2024 (NRE Tas, on theLIST) around a road, cached: its vineyards, orchards, berry farms and
cropping paddocks.

The State's part of the Australian Collaborative Land Use and Management Program: polygons at catchment scale, each
with an ALUM version 8 code (449 irrigated grapes, 441 tree fruits, 430 cropping), and for some the commodity
("grapes wine", "cherries"). Position accuracy is 25 m by its metadata. It says what a paddock grows, never which way
its rows run or how far apart they are (`core.farm_rows` estimates both).

Each polygon names what it was drawn from (SOURCE_DATA). Those drawn over Google Earth or Esri imagery are left out
(`NOT_FROM`): this project takes nothing from either, even through somebody else's licence. That's about a third of the
crops and orchards, and none of the vineyards, which come from Wine Tasmania.

Layer `Public/CadastreAndAdministrativeV2/MapServer/29` on the same server as TASVEG (`tasveg.py`), asked in the same
way: by the corridor in pieces, and only for the uses drawn. Only complete answers are cached.
"""

from __future__ import annotations

import hashlib
import json
import time

import httpx
import shapely

from mapcreator.config import Settings
from mapcreator.core import farm_rows
from mapcreator.providers import cache as cache_io
from mapcreator.providers import corridor_memo
from mapcreator.providers.base import Attribution
from mapcreator.providers.tas_list import tasveg

ATTRIBUTION = Attribution(
    dataset='"Tasmanian Land Use 2024" from theLIST',
    holder="© State of Tasmania",
    licence="CC BY 3.0 AU",
    licence_url="https://creativecommons.org/licenses/by/3.0/au/",
)
URL = "https://services.thelist.tas.gov.au/arcgis/rest/services/Public/CadastreAndAdministrativeV2/MapServer/29/query"
EPSG = tasveg.EPSG
PAGE = 1000
FIELDS = "OBJECTID,LU_CODEN,COMMOD_DESC,SOURCE_DATA"
# Cropping and horticulture, dryland and irrigated; `farm_rows.kind_of` picks from these.
WHERE = "(LU_CODEN BETWEEN 330 AND 359) OR (LU_CODEN BETWEEN 430 AND 459)"
NOT_FROM = ("google", "esri")


class ServiceError(RuntimeError):
    """theLIST answered, but not with features."""


def _page(geometry: dict, offset: int, settings: Settings) -> dict:
    data = {
        "where": WHERE, "geometry": json.dumps(geometry, separators=(",", ":")),
        "geometryType": "esriGeometryPolygon", "inSR": EPSG, "spatialRel": "esriSpatialRelIntersects",
        "outFields": FIELDS, "returnGeometry": "true", "outSR": EPSG, "maxAllowableOffset": tasveg.SERVER_OFFSET_M,
        "geometryPrecision": 1, "f": "json", "resultOffset": offset, "resultRecordCount": PAGE,
        "orderByFields": "OBJECTID",
    }
    for attempt in range(4):
        try:
            r = httpx.post(URL, data=data, timeout=120, headers={"User-Agent": settings.user_agent})
            r.raise_for_status()
            page = r.json()
            # ArcGIS reports a failed query as HTTP 200 with an "error" object instead of features.
            if "error" in page or "features" not in page:
                raise ServiceError(f"theLIST land use query failed: {str(page.get('error'))[:200]}")
            return page
        except (httpx.HTTPError, ServiceError, ValueError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _answer(geometry: dict, settings: Settings) -> list[dict]:
    key = hashlib.sha256(json.dumps([WHERE, geometry["rings"]]).encode()).hexdigest()[:16]
    cache = settings.cache_dir / "tas_land_use" / f"{key}.json"

    def load() -> list[dict]:
        got = cache_io.read_json(cache)
        if got is None:
            got, more = [], True
            while more:
                page = _page(geometry, len(got), settings)
                got += page["features"]
                more = bool(page.get("exceededTransferLimit") and page["features"])
            cache_io.write_json(cache, got)
        return got

    return corridor_memo.shared(("tas_land_use", str(cache)), load, downloads_to=settings.cache_dir)


def from_features(features: list[dict]) -> list[farm_rows.Farm]:
    """The paddocks drawn, each once (a polygon can come with two pieces of a long road)."""
    out, seen = [], set()
    for f in features:
        a = f.get("attributes") or {}
        oid = int(a.get("OBJECTID") or 0)
        source = (a.get("SOURCE_DATA") or "").lower()
        if oid in seen or any(s in source for s in NOT_FROM):
            continue
        seen.add(oid)
        geom = tasveg.esri_polygon((f.get("geometry") or {}).get("rings") or [])
        # The paddock's own corner seeds its look: an OBJECTID can change when the layer is loaded again.
        for part in shapely.get_parts(geom):
            if part.is_empty or part.geom_type != "Polygon":  # a sliver the server's simplifying closed up
                continue
            seed = int(part.bounds[0]) * 7919 + int(part.bounds[1])
            kind = farm_rows.kind_of(int(a.get("LU_CODEN") or 0), a.get("COMMOD_DESC") or "", seed)
            if kind is not None:
                out.append(farm_rows.Farm(part, kind))
    return out


def farms(centre_xy, reach_m: float, settings: Settings) -> list[farm_rows.Farm]:
    """The vineyards, orchards and crops (MGA55) within `reach_m` of the centreline."""
    features = []
    for piece in tasveg._pieces(centre_xy, reach_m):
        features += _answer(tasveg._esri_json(piece), settings)
    return from_features(features)
