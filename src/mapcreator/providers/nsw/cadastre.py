"""NSW Spatial Services' cadastre lots, queried by box and cached: where a NSW road reserve ends, for the footpath's
back edge and the paddock fences (`providers.parcels`, `core.kerbs`, `core.fences`).

In the NSW Cadastre a road reserve is a gap between lots: on Crown Street, Surry Hills, no point of the centreline
was in a lot, and the portal's RoadCorridor layer filled the gap exactly (probed 14 Dec 2026). Strata and stratum
lots (`classsubtype` 3 and 4) sit over a standard lot, so only standard and part lots (1 and 2) are asked for, with
no other field.

The layer is "Lot" in the NSW Land Parcel Property Theme on the NSW Spatial Collaboration Portal. Its MapServer is
read, not its FeatureServer: asked for the same 800 m box in Surry Hills, the MapServer's pages held every one of the
1,745 lots its own list of ids gave, and the FeatureServer's left out 56 (26 Dec 2026). A page is 100 lots at most,
whatever is asked for, and takes about 0.7 s.

Licence: the item's own page says "Open" and "Creative Commons" and links the portal's terms of service, whose clause
7.2 licenses open data on the portal under CC BY 4.0 unless stated otherwise (read 26 Dec 2026). The same lots are on
the SIX Maps server too (`public/NSW_Cadastre`), under CC BY 3.0 AU on Spatial Services' product sheets, some of which
add a term about external cloud platforms; the portal's page for this layer has no such term.
"""

from __future__ import annotations

import shapely

from mapcreator.config import Settings
from mapcreator.providers import parcels as par
from mapcreator.providers.base import Attribution
from mapcreator.providers.tas_list.cadastre import esri_polygon

URL = ("https://portal.spatial.nsw.gov.au/server/rest/services/NSW_Land_Parcel_Property_Theme_multiCRS/"
       "MapServer/8")
PAGE = 1000  # the server gives 100 at a time, and says when there's more
WHERE = "classsubtype IN (1, 2)"  # StandardLot, StandardPartLot

ATTRIBUTION = Attribution(
    dataset="NSW Land Parcel Property Theme (Lot)",
    holder="© State of New South Wales (Spatial Services, a business unit of the Department of Customer Service NSW)",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="For current information go to spatial.nsw.gov.au.",
)


def lots(bbox, epsg: int, settings: Settings) -> list[shapely.Polygon]:
    """The standard lots in the box (the region's CRS): the land beside a road reserve (module notes)."""
    out = []
    for f in par.arcgis_features(URL, bbox, epsg, "classsubtype", settings, cache="nsw_parcels", page=PAGE,
                                 where=WHERE):
        out.extend(par.polygons(esri_polygon((f.get("geometry") or {}).get("rings") or [])))
    return out


CADASTRE = par.Cadastre("NSW Cadastre", "NSW", lots, ATTRIBUTION)
