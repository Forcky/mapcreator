"""New Zealand's Land Cover Database (LCDB), Manaaki Whenua Landcare Research, CC BY 4.0: what covers the land.

Every polygon over a hectare in one of 33 classes, by satellite, for summers from 1996 on. The owner's own site (LRIS)
has the whole country, version 6.0 the newest, and no service that answers without an account. A copy for one region is
used here: Otago Regional Council's public one, of version 5.0, with the owner's CC BY 4.0, from the local file where
there is one (`providers.nz_records`). Away from Otago `areas` has no answer, and OpenStreetMap's land cover stands in
for it (`providers.osm.land_cover`), until a national copy is kept beside the builder. The licence was read on the layer's own page and in the owner's record of version 6.0
(doi.org/10.26060/WM99-RY32), 27 Dec 2026.
"""

from __future__ import annotations

import shapely

from mapcreator.config import Settings
from mapcreator.providers import nz_records
from mapcreator.providers.base import Attribution
from mapcreator.providers.tas_list.tasveg import esri_polygon

ATTRIBUTION = Attribution(dataset="Land Cover Database version 5.0 (LCDB v5.0), Mainland New Zealand",
                          holder="© Landcare Research NZ Limited", licence="CC BY 4.0",
                          licence_url="https://creativecommons.org/licenses/by/4.0/")
OTAGO = ("https://services6.arcgis.com/ALxeDxaeNjQo1Mf0/ArcGIS/rest/services/Land_Cover_Database_LCDB/"
         "FeatureServer/4")
OTAGO_BBOX = (1214280.0, 4828587.0, 1453585.0, 5127689.0)  # the layer's own extent, NZTM2000
EPSG = 2193
LAYER = nz_records.Layer("land_cover", OTAGO, "OBJECTID,Class_2018", cache="nz_lcdb", page=500, decimals=1)


def areas(boxes: list[tuple], settings: Settings) -> list[tuple[shapely.Geometry, int]]:
    """(polygon, class) for the land in the boxes (NZTM2000), each once; [] where no copy covers any of them."""
    out, seen = [], set()
    for box in boxes:
        if not shapely.box(*box).intersects(shapely.box(*OTAGO_BBOX)):
            continue
        for f in nz_records.ask(LAYER, box, EPSG, settings):
            a = f.get("attributes") or {}
            if a.get("OBJECTID") in seen or a.get("Class_2018") is None:
                continue
            seen.add(a["OBJECTID"])
            shape = esri_polygon((f.get("geometry") or {}).get("rings") or [])
            if not shape.is_empty:
                out.append((shape, int(a["Class_2018"])))
    return out
