"""Tasmania's railway level crossings, from theLIST's "Railway Crossings" (LIST Transport Nodes, CC BY 3.0 AU): where each
is, and whether it has signals. Queried by bounding box and cached.

`TNODE_FEAT` says "Non-Signalled Level Crossing" (522 of 689, Dec 2026), "Signalled Level Crossing" (122), "Signalled
Level Crossing and Barrier" (1), or a pedestrian crossing's own kinds, which aren't kept. It doesn't say which sign
stands at one without signals.
"""

from __future__ import annotations

import hashlib
import json

import httpx

from mapcreator.config import Settings
from mapcreator.core.railways import BOOMS, LIGHTS, PASSIVE
from mapcreator.providers import cache as cache_io
from mapcreator.providers.base import Attribution

ATTRIBUTION = Attribution(
    dataset='"Railway Crossings" (LIST Transport Nodes) from theLIST',
    holder="© State of Tasmania",
    licence="CC BY 3.0 AU",
    licence_url="https://creativecommons.org/licenses/by/3.0/au/",
)
URL = "https://services.thelist.tas.gov.au/arcgis/rest/services/Public/TopographyAndRelief/MapServer/56/query"
CONTROLS = {"Non-Signalled Level Crossing": PASSIVE, "Signalled Level Crossing": LIGHTS,
            "Signalled Level Crossing and Barrier": BOOMS}


class ServiceError(RuntimeError):
    """theLIST answered, but not with features (or not with all of them)."""


def _fetch(bbox, settings: Settings) -> list[dict]:
    params = {
        "geometry": json.dumps({"xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                                "spatialReference": {"wkid": 4326}}),
        "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
        "outFields": "TNODE_FEAT", "returnGeometry": "true", "outSR": 4326, "f": "json",
    }
    r = httpx.get(URL, params=params, timeout=60, headers={"User-Agent": settings.user_agent})
    r.raise_for_status()
    page = r.json()
    # ArcGIS reports a failed query as HTTP 200 with an "error" object. The whole layer fits in one page (of 2,000).
    if "features" not in page or page.get("exceededTransferLimit"):
        raise ServiceError(f"theLIST railway crossings query failed: {str(page.get('error'))[:200]}")
    return [{"lon": f["geometry"]["x"], "lat": f["geometry"]["y"], "kind": f["attributes"].get("TNODE_FEAT")}
            for f in page["features"] if f.get("geometry")]


def records(bbox: tuple[float, float, float, float], settings: Settings) -> list[dict]:
    """The road level crossings in a box (west, south, east, north): `{"lon", "lat", "control"}`."""
    box = tuple(round(v, 4) for v in bbox)
    key = hashlib.sha256(json.dumps(box).encode()).hexdigest()[:16]
    cache = settings.cache_dir / "tas_level_crossings" / f"{key}.json"
    found = cache_io.read_json(cache)
    if found is None:
        found = _fetch(bbox, settings)
        cache_io.write_json(cache, found)
    return [{"lon": f["lon"], "lat": f["lat"], "control": CONTROLS[f["kind"]]} for f in found
            if f["kind"] in CONTROLS]
