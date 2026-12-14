"""Queensland's Digital Cadastral Database (DCDB) parcels (CC BY 4.0), queried by box and cached: where a Queensland
road reserve ends, for the footpath's back edge (`providers.parcels`, `core.kerbs`).

The DCDB draws road reserves as parcels of their own: on Given Terrace, Paddington, the road is a `Road Type Parcel`
named in `feat_name`, an intersection an `Unlinked parcel or inter` piece, and easements (`cover_typ` `Easement`)
overlay the lots (probed 14 Dec 2026; parcels covered all of a 300 m box). So only base lots (`parcel_typ`
`Lot Type Parcel`, `cover_typ` `Base`) are land beside a reserve; strata and volumetric parcels sit over a base lot
and are left out too. Only those two fields are asked for.

The layer is `PlanningCadastre/LandParcelPropertyFramework/MapServer/4` ("Cadastral parcels") on the Queensland
Government's spatial server. It answers up to 4,000 features a request; pages can come back a feature or two short
with more to come, so the paging follows `exceededTransferLimit` (`providers.parcels.arcgis_features`). Licence:
the service's entry on the Queensland Government's open data portal gives Creative Commons Attribution 4.0; the
layer's copyright text is "© State of Queensland (Department of Resources) 2024".
"""

from __future__ import annotations

import shapely

from mapcreator.config import Settings
from mapcreator.providers import parcels as par
from mapcreator.providers.base import Attribution
from mapcreator.providers.tas_list.cadastre import esri_polygon

ATTRIBUTION = Attribution(
    dataset="Queensland Digital Cadastral Database (Cadastral parcels)",
    holder="© State of Queensland (Department of Resources) 2024",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)
URL = ("https://spatial-gis.information.qld.gov.au/arcgis/rest/services/PlanningCadastre/"
       "LandParcelPropertyFramework/MapServer/4")
PAGE = 1000
LOT, BASE = "Lot Type Parcel", "Base"


def is_lot(attributes: dict) -> bool:
    """A base lot: not a road, an intersection, water, an easement or a strata or volumetric parcel over a lot."""
    return attributes.get("parcel_typ") == LOT and attributes.get("cover_typ") == BASE


def lots(bbox, epsg: int, settings: Settings) -> list[shapely.Polygon]:
    """The base lots in the box (the region's CRS): the land beside a road reserve (module notes)."""
    out = []
    for f in par.arcgis_features(URL, bbox, epsg, "parcel_typ,cover_typ", settings, cache="qld_parcels", page=PAGE):
        if not is_lot(f.get("attributes") or {}):
            continue
        out.extend(par.polygons(esri_polygon((f.get("geometry") or {}).get("rings") or [])))
    return out


CADASTRE = par.Cadastre("Queensland DCDB", "QUEENSLAND", lots, ATTRIBUTION)
