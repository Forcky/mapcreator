"""NSW Spatial Services' cadastre lots, queried by box and cached: where a NSW road reserve ends, for the footpath's
back edge (`providers.parcels`, `core.kerbs`). Written, tested against the live service, and off.

In the NSW Cadastre a road reserve is a gap between lots: on Crown Street, Surry Hills, no point of the centreline
was in a lot, and the portal's RoadCorridor layer filled the gap exactly (probed 14 Dec 2026). Strata and stratum
lots (`classsubtype` 3 and 4) sit over a standard lot, so only standard and part lots (1 and 2) are asked for, with
no other field.

The layer is `public/NSW_Cadastre/MapServer/9` ("Lot") on the SIX Maps server, which answers up to 1,000 features a
request and pages; it now and then answers HTTP 500 and works on a retry (`providers.parcels._get` retries).

Why it's off: Spatial Services applies CC BY 3.0 AU, credited "© Spatial Services [date of extraction]", and its
cadastral product sheets add that its material "should only be loaded on any external cloud platforms if Spatial
Services' Intellectual Property remains unchanged, maintained and preserved". NSW's 5 m DEM carries the same term and
was turned on with it on 26 Dec 2026 (`providers.nsw.dem_5m`); turning this on is a decision of its own, and then
`CADASTRE` joins `regions._mainland_cadastres`.
"""

from __future__ import annotations

import datetime

import shapely

from mapcreator.config import Settings
from mapcreator.providers import parcels as par
from mapcreator.providers.base import Attribution
from mapcreator.providers.tas_list.cadastre import esri_polygon

URL = "https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Cadastre/MapServer/9"
PAGE = 1000
WHERE = "classsubtype IN (1, 2)"  # StandardLot, StandardPartLot


def attribution(extracted: datetime.date | None = None) -> Attribution:
    when = (extracted or datetime.date.today()).isoformat()
    return Attribution(
        dataset="NSW Cadastre (Lot)",
        holder=f"© Spatial Services {when}",
        licence="CC BY 3.0 AU",
        licence_url="https://creativecommons.org/licenses/by/3.0/au/",
    )


ATTRIBUTION = attribution()


def lots(bbox, epsg: int, settings: Settings) -> list[shapely.Polygon]:
    """The standard lots in the box (the region's CRS): the land beside a road reserve (module notes)."""
    out = []
    for f in par.arcgis_features(URL, bbox, epsg, "classsubtype", settings, cache="nsw_parcels", page=PAGE,
                                 where=WHERE):
        out.extend(par.polygons(esri_polygon((f.get("geometry") or {}).get("rings") or [])))
    return out


CADASTRE = par.Cadastre("NSW Cadastre", "NSW", lots, ATTRIBUTION)
