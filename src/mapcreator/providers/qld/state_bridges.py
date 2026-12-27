"""What the bridges on Queensland's State roads are built of (CC BY 4.0), queried by box and cached, so that a timber
one is drawn as timber (`core.timber_bridges`).

"State controlled bridge" is layer 3 of `Transportation/StateRoadInformation` on the Queensland Government's spatial
server: 4,330 bridges (26 Dec 2026), a point each, with a name, the kind of structure (`cons_type`), its material
(`cons_mtrl`), and where along the road it starts and ends in kilometres (`tdist_strt`, `tdist_end`), so its length.
`road_code` is `ON` for a bridge that carries the State road and `OVER` for one across it. 270 are timber, all of them
`ON`. Bridges on councils' roads aren't in it.

OpenStreetMap keeps saying where the bridge is and how long it's drawn; only the look comes from here, and nothing from
here goes into `centreline.geojson`.

Licence: the service's own item record gives "Creative Commons - Attribution 4.0 International", © State of Queensland
(Department of Transport and Main Roads) 2025 (read 26 Dec 2026).
"""

from __future__ import annotations

from mapcreator.config import Settings
from mapcreator.providers import parcels as par
from mapcreator.providers.base import Attribution

SOURCE = "Queensland's State bridge register"
ATTRIBUTION = Attribution(
    dataset="Queensland State controlled bridges (State road information)",
    holder="© State of Queensland (Department of Transport and Main Roads) 2025",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)
URL = ("https://spatial-gis.information.qld.gov.au/arcgis/rest/services/Transportation/"
       "StateRoadInformation/MapServer/3")
FIELDS = "objectid,name,cons_mtrl,tdist_strt,tdist_end"
PAGE = 2000


def bridges(bbox, epsg: int, settings: Settings) -> list[dict]:
    """The bridges that carry a State road in a box in the region's CRS, as `core.timber_bridges.styles` takes them."""
    return from_features(par.arcgis_features(URL, bbox, epsg, FIELDS, settings, cache="qld_state_bridges", page=PAGE,
                                             where="road_code='ON'", decimals=1, tries=2))


def from_features(features: list[dict]) -> list[dict]:
    out = []
    for f in features:
        a, g = f.get("attributes") or {}, f.get("geometry") or {}
        x, y = g.get("x"), g.get("y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):  # "NaN" is Esri's empty point
            continue
        t0, t1 = a.get("tdist_strt"), a.get("tdist_end")
        length = abs(t1 - t0) * 1000.0 if t0 is not None and t1 is not None else 0.0
        out.append({"xy": (float(x), float(y)), "timber": (a.get("cons_mtrl") or "").strip().lower() == "timber",
                    "length_m": round(length, 1) if length > 0 else None,
                    "name": " ".join((a.get("name") or "").split()) or None,
                    "source": SOURCE})
    return out
