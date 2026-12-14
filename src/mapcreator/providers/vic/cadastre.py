"""Vicmap Property's parcels (CC BY 4.0), queried by box from the Victorian Government's open WFS and cached: where a
Victorian road reserve ends, for the footpath's back edge (`providers.parcels`, `core.kerbs`).

In Vicmap Property a road reserve is a gap between parcels, filled by its own layer (`road_casement_polygon`): on
Sydney Road, Brunswick, every point of the centreline was in a casement and none in a parcel, and the parcels and
casements tiled a 300 m box to within 10 m² (probed 14 Dec 2026). So every parcel in `parcel_view` is land beside a
reserve, and none needs leaving out: no parcel in that box had the PARCEL table's road flag set. `parcel_view` is
the parcels' shapes alone (a multi-parcel property's shape is in `v_parcel_mp` once per parcel), and only its `pfi`
is asked for, to order the pages.

The open WFS (GeoServer, `open-data-platform:parcel_view`) serves MGA coordinates and pages with startIndex. Licence:
the dataset's page on DataVic, "Vicmap Property - Parcel Polygon", gives Creative Commons Attribution 4.0
International and "© Copyright State Government of Victoria".
"""

from __future__ import annotations

import shapely
import shapely.geometry

from mapcreator.config import Settings
from mapcreator.providers import parcels as par
from mapcreator.providers.base import Attribution

ATTRIBUTION = Attribution(
    dataset='"Vicmap Property - Parcel Polygon" (Vicmap Property)',
    holder="© Copyright State Government of Victoria",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)
URL = "https://opendata.maps.vic.gov.au/geoserver/wfs"
TYPE_NAME = "open-data-platform:parcel_view"
PAGE = 1000


def lots(bbox, epsg: int, settings: Settings) -> list[shapely.Polygon]:
    """The parcels in the box (the region's CRS): all of them are land beside a road reserve (module notes)."""
    out = []
    for f in par.wfs_features(URL, TYPE_NAME, bbox, epsg, "pfi,geom", settings, cache="vic_parcels", page=PAGE,
                              sort_by="pfi"):
        geom = f.get("geometry")
        if geom:
            out.extend(par.polygons(shapely.geometry.shape(geom)))
    return out


CADASTRE = par.Cadastre("Vicmap Property", "VICTORIA", lots, ATTRIBUTION)
