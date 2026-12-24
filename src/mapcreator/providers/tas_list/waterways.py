"""LIST Hydrographic Areas and Lines (theLIST, CC BY 3.0 AU): Tasmania's rivers, lakes, dams and estuaries as mapped.

ESA WorldCover, where water comes from otherwise, is read from 10 m satellite pixels, so a river narrower than that, or
one with trees leaning over it, isn't in it at all: the Coal River at Richmond Bridge has no water cell within 200 m.
theLIST maps such a river's two banks as an area, and says whether it holds water all year (`PERENNIAL`).

- **Areas** (`Public/OpenDataWFS/MapServer/22`): watercourses, canals and water channels (`flowing`), and water bodies,
  estuaries and the sea, which lie level. Those marked `Intermittent` are left out: they're dry much of the year. So are
  swamps, wet areas, tidal flats and rapids' overlays, which aren't open water, and swimming pools and tanks.
- **Lines** (`MapServer/23`): where a river is too narrow for its banks to be mapped apart it's a line, with no width
  and nothing on whether it's perennial. Only those theLIST classes as rivers (`RIVER_WIDTH_M`) are taken, at a width
  that is an estimate. Streams and tributaries drawn as lines aren't: many are dry gullies.
"""

from __future__ import annotations

import shapely

from mapcreator.config import Settings
from mapcreator.core.water import Mapped
from mapcreator.providers import parcels
from mapcreator.providers.base import Attribution
from mapcreator.providers.tas_list.cadastre import esri_polygon

ATTRIBUTION = Attribution(
    dataset='"LIST Hydrographic Areas" and "LIST Hydrographic Lines" from theLIST',
    holder="© State of Tasmania",
    licence="CC BY 3.0 AU",
    licence_url="https://creativecommons.org/licenses/by/3.0/au/",
)
URL = "https://services.thelist.tas.gov.au/arcgis/rest/services/Public/OpenDataWFS/MapServer"
AREAS, LINES = 22, 23
EPSG = 28355
PAGE = 1000  # the layers answer at most 2,000 features a request
FLOWING = {"Watercourse": None, "Artificial Watercourse": ("Canal", "Water channel")}
STILL = {"Water Body": None, "Estuary": None, "Sea": None}
NOT_WATER = frozenset({"Swimming pool", "Water tank"})
# Estimated widths of the rivers mapped as one line. An area is mapped where the banks are far enough apart to draw, so
# these are the narrow ones.
RIVER_WIDTH_M = {"Major River": 4.0, "River": 4.0, "Minor River": 3.0}


def _fetch(layer: int, bbox, fields: str, where: str, settings: Settings) -> list[dict]:
    return parcels.arcgis_features(f"{URL}/{layer}", bbox, EPSG, fields, settings, cache="tas_waterways", page=PAGE,
                                   where=where, order_by="OBJECTID")


def waterways(bbox: tuple[float, float, float, float], settings: Settings) -> list[Mapped]:
    """The water intersecting the box (MGA55): areas holding water all year, and the rivers mapped as a line."""
    out = []
    kinds = ", ".join(f"'{k}'" for k in (*FLOWING, *STILL))
    for f in _fetch(AREAS, bbox, "HYDARTY1,HYDARTY2,PERENNIAL", f"HYDARTY1 IN ({kinds})", settings):
        a = f.get("attributes") or {}
        kind, sub = a.get("HYDARTY1"), a.get("HYDARTY2")
        if a.get("PERENNIAL") == "Intermittent" or sub in NOT_WATER:
            continue
        if kind in FLOWING and FLOWING[kind] is not None and sub not in FLOWING[kind]:
            continue
        for poly in parcels.polygons(esri_polygon((f.get("geometry") or {}).get("rings") or [])):
            out.append(Mapped(poly, flowing=kind in FLOWING))
    classes = ", ".join(f"'{k}'" for k in RIVER_WIDTH_M)
    for f in _fetch(LINES, bbox, "HYDLNTY1,HYD_CLASS", f"HYDLNTY1 = 'Watercourse' AND HYD_CLASS IN ({classes})",
                    settings):
        width = RIVER_WIDTH_M.get((f.get("attributes") or {}).get("HYD_CLASS"))
        for path in (f.get("geometry") or {}).get("paths") or []:
            line = shapely.LineString([p[:2] for p in path]) if len(path) > 1 else None
            if width and line is not None and line.length > 0:
                out.append(Mapped(line, flowing=True, width_m=width))
    return out
