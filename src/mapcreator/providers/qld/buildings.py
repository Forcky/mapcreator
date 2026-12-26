"""Queensland's building outlines from its laser surveys (CC BY 4.0), with the heights of each roof, queried by box and
cached (`providers.building_outlines`).

"Building outlines [generated]" is layer 11 of `Structure/BuildingsAndSettlements` on the Queensland Government's
spatial server: 3.07 million current outlines (26 Dec 2026) of buildings of 10 m2 and up, traced by machine from the
surveys' building points for the Queensland Reconstruction Authority. It covers the ground surveyed since 2021, project
by project (the south-east's councils whole, and most towns), not the State. The layer's own notes put finding each
building before the accuracy of its outline.

Four fields are asked for. `bsm_edge` is the mean height of the roof's edge ("Average Building Eave Elevation"),
`bsm_max` its highest point and `dtm_centre` the ground under its middle, all in metres above sea level, and every
current outline has them (Dec 2026). They're used as heights above that ground, never as levels, since a track's own
ground is another elevation model. Of outlines measured twice only the current one is asked for: `status` marks the
older `Superseded`.

Licence: the service's own item record gives "Creative Commons - Attribution 4.0 International", with the attribution
"© State of Queensland (Department of Resources) 2024" (read 26 Dec 2026).
"""

from __future__ import annotations

import numpy as np

from mapcreator.config import Settings
from mapcreator.core import measured_buildings
from mapcreator.providers import building_outlines
from mapcreator.providers import parcels as par
from mapcreator.providers.base import Attribution
from mapcreator.providers.tas_list.cadastre import esri_polygon

SOURCE = "Queensland's building outlines"
ATTRIBUTION = Attribution(
    dataset="Queensland building outlines (Buildings and settlements)",
    holder="© State of Queensland (Department of Resources) 2024",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)
URL = ("https://spatial-gis.information.qld.gov.au/arcgis/rest/services/Structure/"
       "BuildingsAndSettlements/MapServer/11")
FIELDS = "objectid,bsm_edge,bsm_max,dtm_centre"
PAGE = 4000


def outlines(bbox, epsg: int, settings: Settings) -> list[building_outlines.Outline]:
    return from_features(par.arcgis_features(URL, bbox, epsg, FIELDS, settings, cache="qld_buildings", page=PAGE,
                                             where="status='Current'", decimals=2, tries=3))


def from_features(features: list[dict]) -> list[building_outlines.Outline]:
    out = []
    for f in features:
        a = f.get("attributes") or {}
        eave, top, ground = (np.nan if a.get(k) is None else float(a[k]) for k in ("bsm_edge", "bsm_max", "dtm_centre"))
        for n, poly in enumerate(par.polygons(esri_polygon((f.get("geometry") or {}).get("rings") or []))):
            b = measured_buildings.building(poly, eave - ground, top - ground, SOURCE)
            if b is not None:
                out.append(building_outlines.Outline(f"{a.get('objectid')}.{n}", b))
    return out


OUTLINES = building_outlines.Source(SOURCE, "QUEENSLAND", outlines, ATTRIBUTION)
