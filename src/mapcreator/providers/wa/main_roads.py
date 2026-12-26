"""Main Roads Western Australia's open road asset layers: one ArcGIS service holding its speed limits, signs, kerbs,
rail crossings and structures, all © Main Roads Western Australia, CC BY 4.0 (`providers.wa.speed_zones` and the
others say which layer each reads). This reads a layer, page by page, for the operator's mirror jobs; no build
fetches it.

Main Roads' record of each layer says it's for information only, may be out of date, and that the signs beside the road
are the only enforceable speed limits.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator

from mapcreator.providers.base import Attribution

SERVICE = "https://gisservices.mainroads.wa.gov.au/arcgis/rest/services/OpenData/RoadAssets_DataPortal/MapServer"
CATALOGUE = "https://catalogue.data.wa.gov.au/dataset/"
LICENCE = "CC BY 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
PAGE = 1000  # the service's maxRecordCount
RETRIES = 4


def attribution(dataset: str, note: str = "") -> Attribution:
    """The credit for one layer, in the words the catalogue asks for: the Commissioner of Main Roads is the data's
    creator and owner."""
    return Attribution(dataset=f'"{dataset}" from Main Roads Western Australia',
                       holder="© Commissioner of Main Roads (Western Australia), creator and owner of the data",
                       licence=LICENCE, licence_url=LICENCE_URL, note=note)


def _get(client, url: str, params: dict) -> dict:
    import httpx

    for attempt in range(RETRIES):
        try:
            page = client.get(url, params=params).raise_for_status().json()
            if "error" in page:  # an error comes back as HTTP 200
                raise RuntimeError(f"Main Roads' service answered: {str(page['error'])[:200]}")
            return page
        except (httpx.HTTPError, RuntimeError, ValueError):
            if attempt == RETRIES - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def features(layer: int, fields: str, *, bbox: tuple[float, float, float, float] | None = None, epsg: int = 4326,
             user_agent: str = "mapcreator mirror", progress=None, client=None) -> Iterator[dict]:
    """A layer's features (`{"attributes", "geometry"}`), all or those meeting `bbox` (in `epsg`), their geometry in
    `epsg`."""
    import httpx

    params = {"where": "1=1", "outFields": fields, "returnGeometry": "true", "outSR": epsg, "f": "json",
              "resultRecordCount": PAGE, "orderByFields": "OBJECTID"}
    if bbox is not None:
        params |= {"geometry": json.dumps(dict(zip(("xmin", "ymin", "xmax", "ymax"), bbox))),
                   "geometryType": "esriGeometryEnvelope", "inSR": epsg, "spatialRel": "esriSpatialRelIntersects"}
    own = client is None
    client = client or httpx.Client(timeout=120.0, headers={"User-Agent": user_agent}, follow_redirects=True)
    try:
        n = 0
        while True:
            page = _get(client, f"{SERVICE}/{layer}/query", params | {"resultOffset": n})
            if "features" not in page:
                raise RuntimeError(f"Main Roads' layer {layer}: a page with no list of features")
            yield from page["features"]
            n += len(page["features"])
            if progress is not None:
                progress(n)
            if not page["features"] or not page.get("exceededTransferLimit"):
                return
    finally:
        if own:
            client.close()
