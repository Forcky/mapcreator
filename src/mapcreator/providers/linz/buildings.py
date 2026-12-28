"""New Zealand's building outlines (LINZ, CC BY 4.0): every roof over about 10 m² its aerial photographs show.

LINZ's own item on the ArcGIS Online open data hub says "Attribution 4.0 International" (read 27 Dec 2026). The outlines
have no heights, and all but a few in a hundred no use: `regions` gives each the levels and height of the
OpenStreetMap building over it, as it does Tasmania's. They come from the local file where there is one
(`providers.nz_records`).
"""

from __future__ import annotations

import shapely

from mapcreator.config import Settings
from mapcreator.core.buildings import Building
from mapcreator.providers import nz_records
from mapcreator.providers.base import Attribution
from mapcreator.providers.linz.heights import ATTRIBUTION as HEIGHTS
from mapcreator.providers.linz.heights import LICENCE
from mapcreator.providers.tas_list.tasveg import esri_polygon

ATTRIBUTION = Attribution(dataset="NZ Building Outlines", holder=HEIGHTS.holder, **LICENCE)
SERVICES = "https://services.arcgis.com/xdsHIIxuCWByZiCB/ArcGIS/rest/services"
LAYER = nz_records.Layer("buildings", f"{SERVICES}/LINZ_NZ_Building_Outlines/FeatureServer/0", "OBJECTID,use_",
                         cache="linz_buildings")
KINDS = {"School": "civic", "Hospital": "civic", "Supermarket": "commercial", "Hut": "house", "Shelter": "structure"}


def records(bbox: tuple, epsg: int, settings: Settings) -> list[Building]:
    """The outlines meeting a box (in `epsg`), each part its own, with the kind of building its use tells."""
    out = []
    for f in nz_records.ask(LAYER, bbox, epsg, settings):
        shape = esri_polygon((f.get("geometry") or {}).get("rings") or [])
        kind = KINDS.get(str((f.get("attributes") or {}).get("use_") or "").strip(), "unknown")
        out.extend(Building(p, kind) for p in shapely.get_parts(shape) if p.geom_type == "Polygon" and not p.is_empty)
    return out
