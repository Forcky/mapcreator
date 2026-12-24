"""Tasmania's silos, tanks, lighthouses, wind turbines, communication and fire towers from theLIST (CC BY 3.0 AU), by
bounding box, as `core.landmarks.Landmark`s.

Four theLIST layers, asked live and cached like the building footprints:
- "LIST Building Polygons 2D" and "LIST Building Points", whose copyright text is the CC BY 3.0 AU licence: a structure's
  purpose (BLD_PUR) says it's a silo, lighthouse, reservoir or tower. A polygon gives its width too.
- "Wind Turbines", whose service states CC BY 3.0 AU: each turbine and its farm's name. Its HEIGHT is empty for most and
  means different things for the rest (60 for a 60 m hub, 200 for a 200 m tip), so it isn't read. `FARMS` has the sizes
  the farms' owners and makers publish.
- LIST Infrastructure (points and areas): communication towers, fire towers, windmills and tanks that aren't for water.
  The layers carry no copyright text of their own; theLIST's open data page lists the dataset under CC BY 3.0 AU, and
  they come from the same service as the footprints.
None gives a silo's, tank's or tower's height: `core.landmarks.complete` estimates it.
"""

from __future__ import annotations

import numpy as np
import shapely

from mapcreator.config import Settings
from mapcreator.core import landmarks as lm
from mapcreator.providers import parcels
from mapcreator.providers.base import Attribution

ATTRIBUTION = Attribution(
    dataset='"LIST 2D Building Polygons", "LIST Building Points", "Wind Turbines" and "LIST Infrastructure" from theLIST',
    holder="© State of Tasmania",
    licence="CC BY 3.0 AU",
    licence_url="https://creativecommons.org/licenses/by/3.0/au/",
)
SOURCE = "theLIST"
PUBLIC = "https://services.thelist.tas.gov.au/arcgis/rest/services/Public"
BUILDING_AREAS, BUILDING_POINTS = f"{PUBLIC}/OpenDataWFS/MapServer/13", f"{PUBLIC}/OpenDataWFS/MapServer/12"
TURBINES = f"{PUBLIC}/EmergencyManagementPublic/MapServer/25"
INFRA_AREAS, INFRA_POINTS = f"{PUBLIC}/TopographyAndRelief/MapServer/67", f"{PUBLIC}/TopographyAndRelief/MapServer/69"
EPSG = 28355
PAGE = 1000

PURPOSES = {"Silo": lm.SILO, "Lighthouse": lm.LIGHTHOUSE, "Reservoir": lm.TANK}
# Of LIST Infrastructure. Its wind turbines are the turbine layer's.
WORKS = {("Communication", "Tower"): lm.MAST, ("Other Infrastructure", "Fire Tower"): lm.FIRE_TOWER,
         ("Utility", "Tank (Not Water)"): lm.TANK, ("Other Infrastructure", "Windmill"): lm.WINDMILL}
MIN_TANK_M = 3.0  # across: a smaller "reservoir" is a garden tank, hidden behind a fence

# Hub height and rotor diameter in metres, by the turbine layer's farm name.
FARMS = {
    "Musselroe": (80.0, 90.0),  # Vestas V90 on 80 m towers (Hydro Tasmania; Wikipedia)
    "Studland Bay": (80.0, 90.0),  # Vestas V90, the same
    "Bluff Point": (60.0, 66.0),  # Vestas V66 on 60 m towers, the same
    "Wild Cattle Hill": (100.0, 140.0),  # Goldwind GW140, 170 m to the tip (cattlehillwindfarm.com)
    "Granville Harbour": (137.0, 126.0),  # Vestas V126, about 200 m to the tip (the farm's fact sheet)
}
# The islands' and farms' own few: published models of 29 to 52 m, but not which stands where. An estimate.
SMALL_ROTOR_M = {"Huxley Hill": 45.0, "Flinders Island": 44.0, "Nichols Poultry": 29.0}


def _quoted(names) -> str:
    return ", ".join(f"'{n}'" for n in names)


def landmarks(bbox: tuple[float, float, float, float], settings: Settings) -> list[lm.Landmark]:
    """Every landmark in the box (MGA55), each once."""
    def ask(url: str, fields: str, where: str = "1=1") -> list[dict]:
        layer = "_".join(url.split("/")[-3::2])  # each its own cache: two layers are asked the same thing
        return parcels.arcgis_features(url, bbox, EPSG, fields, settings, cache=f"tas_landmarks/{layer}", page=PAGE,
                                       where=where, order_by="OBJECTID")

    purposes, works = f"BLD_PUR IN ({_quoted(PURPOSES)})", f"INFTY2_TXT IN ({_quoted(b for _, b in WORKS)})"
    areas = from_buildings(ask(BUILDING_AREAS, "OBJECTID,BLD_PUR,BUILD_NAME", purposes))
    areas = lm.merged(areas, from_works(ask(INFRA_AREAS, "OBJECTID,INFTY1_TXT,INFTY2_TXT,NAME", works)))
    points = from_buildings(ask(BUILDING_POINTS, "OBJECTID,BLD_PUR,BUILD_NAME", purposes))
    points += from_works(ask(INFRA_POINTS, "OBJECTID,INFTY1_TXT,INFTY2_TXT,NAME", works))
    return lm.merged(areas, points) + from_turbines(ask(TURBINES, "OBJECTID,NAME"))


def _shapes(feature: dict) -> list[shapely.Geometry]:
    g = feature.get("geometry") or {}
    if g.get("rings"):
        return parcels.polygons(shapely.Polygon(g["rings"][0], g["rings"][1:]).buffer(0))
    return [shapely.Point(g["x"], g["y"])] if isinstance(g.get("x"), (int, float)) else []


def _placed(kind: str, feature: dict, name: str, layer: str) -> list[lm.Landmark]:
    out = []
    ref = f"{layer} {feature['attributes'].get('OBJECTID')}"
    for shape in _shapes(feature):
        c = shape.centroid
        one = lm.Landmark(kind, np.array([c.x, c.y]), name=name, ref=ref, source=SOURCE)
        out += lm.from_footprint(one, shape) if shape.geom_type == "Polygon" else [one]
    return [a for a in out if kind != lm.TANK or a.diameter is None or a.diameter >= MIN_TANK_M]


def from_buildings(features: list[dict]) -> list[lm.Landmark]:
    out = []
    for f in features:
        a = f["attributes"]
        kind = PURPOSES.get(str(a.get("BLD_PUR") or "").strip())
        if kind:
            out += _placed(kind, f, str(a.get("BUILD_NAME") or "").strip(), "building")
    return out


def from_works(features: list[dict]) -> list[lm.Landmark]:
    out = []
    for f in features:
        a = f["attributes"]
        kind = WORKS.get(tuple(str(a.get(k) or "").strip() for k in ("INFTY1_TXT", "INFTY2_TXT")))
        if kind:
            out += _placed(kind, f, str(a.get("NAME") or "").strip(), "infrastructure")
    return out


def from_turbines(features: list[dict]) -> list[lm.Landmark]:
    out = []
    for f in features:
        farm = str(f["attributes"].get("NAME") or "").strip()
        for a in _placed(lm.TURBINE, f, farm, "turbine"):
            if farm in FARMS:
                a.hub, a.rotor = FARMS[farm]
            elif farm in SMALL_ROTOR_M:
                a.rotor = SMALL_ROTOR_M[farm]
                a.estimated.add("rotor")
            out.append(a)
    return out
