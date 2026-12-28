"""New Zealand's land parcels (LINZ's NZ Primary Parcels, CC BY 4.0): the land beside a road reserve.

LINZ's own item on the ArcGIS Online open data hub says "Attribution 4.0 International" (read 27 Dec 2026).
They come from the local file where there is one (`providers.nz_records`).
"""

from __future__ import annotations

import shapely

from mapcreator.config import Settings
from mapcreator.providers import nz_records
from mapcreator.providers import parcels as par
from mapcreator.providers.base import Attribution
from mapcreator.providers.linz.buildings import SERVICES
from mapcreator.providers.linz.heights import ATTRIBUTION as HEIGHTS
from mapcreator.providers.linz.heights import LICENCE
from mapcreator.providers.tas_list.tasveg import esri_polygon

ATTRIBUTION = Attribution(dataset="NZ Primary Parcels", holder=HEIGHTS.holder, **LICENCE)
# `parcel_intent`s that aren't land beside a road: roads, railways and water. "DCDB", most of the country, only says
# that a parcel came from the old paper maps, so what it's for isn't told.
NOT_LOTS = frozenset({"Road", "Road Strata", "Vesting on Deposit for Road", "Railway", "Hydro", "Riverbed", "Streambed",
                      "Common Marine and Coastal Area (Sec 237A(1)(b) RM Act)"})
LAYER = nz_records.Layer("parcels", f"{SERVICES}/LINZ_NZ_Primary_Parcels/FeatureServer/0", "OBJECTID,parcel_intent",
                         cache="linz_parcels", where="parcel_intent IS NULL OR parcel_intent NOT IN ("
                         + ", ".join(f"'{k}'" for k in sorted(NOT_LOTS)) + ")")


def lots(bbox: tuple, epsg: int, settings: Settings) -> list[shapely.Polygon]:
    """The parcels meeting a box (in `epsg`) that aren't roads, railways or water."""
    return [p for f in nz_records.ask(LAYER, bbox, epsg, settings)
            if (f.get("attributes") or {}).get("parcel_intent") not in NOT_LOTS
            for p in par.polygons(esri_polygon((f.get("geometry") or {}).get("rings") or []))]
