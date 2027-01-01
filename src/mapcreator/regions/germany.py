"""Germany.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart over the whole country, the laser surveys of its sixteen states, through Mapterhorn's tiles. A road credits
  the states it's in (`STATES`).
- German lines, posts and signs, on the right (`core.road_rules.GERMANY`).
- Red brick in the north, half-timbered houses among the rendered ones in the middle, and farmhouses under wide low roofs in
  the Alps; spruce on the hills, pine on the sand of the north-east, beech and oak elsewhere. Which land is which is by rough
  lines of ours, and shares are estimates.
"""

from __future__ import annotations

import shapely

from mapcreator.config import Settings
from mapcreator.core import grass, woods
from mapcreator.core.houses import Houses
from mapcreator.core.road_rules import GERMANY as RULES
from mapcreator.providers.base import Attribution
from mapcreator.providers.mapterhorn import Mapterhorn
from mapcreator.regions import alps, borders
from mapcreator.regions.mapped import Country, region

EPSG = 32632  # UTM zone 32N
LAND = borders.land("germany")
CC_BY = ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
DL_BY = ("Datenlizenz Deutschland – Namensnennung – Version 2.0", "https://www.govdata.de/dl-de/by-2-0")
DL_ZERO = ("Datenlizenz Deutschland – Zero – Version 2.0", "https://www.govdata.de/dl-de/zero-2-0")
# Each state by its ISO code: who surveyed it, in the words they ask for, and on what terms (docs/data-sources.md, "Germany and
# France"). A year is the one Mapterhorn fetched the heights in (its attribution.json, `access_year`), where a state asks for one.
OWNERS = {
    "BB": ("Brandenburg", "© GeoBasis-DE/LGB, dl-de/by-2-0", DL_BY),
    "BE": ("Berlin", "Senatsverwaltung für Stadtentwicklung, Bauen und Wohnen Berlin", DL_ZERO),
    "BW": ("Baden-Württemberg", "Datenquelle: LGL, www.lgl-bw.de, dl-de/by-2-0", DL_BY),
    "BY": ("Bayern", "Geobasisdaten: Bayerische Vermessungsverwaltung – www.geodaten.bayern.de", CC_BY),
    "HB": ("Bremen", "Landesamt GeoInformation Bremen", CC_BY),
    "HE": ("Hessen", "Hessische Verwaltung für Bodenmanagement und Geoinformation", DL_ZERO),
    "HH": ("Hamburg", "Freie und Hansestadt Hamburg, Landesbetrieb Geoinformation und Vermessung (LGV)", DL_BY),
    "MV": ("Mecklenburg-Vorpommern", "© GeoBasis-DE/M-V 2025", CC_BY),
    "NI": ("Niedersachsen", "© GeoBasis-DE/LGLN 2025", CC_BY),
    "NW": ("Nordrhein-Westfalen", "Geobasis NRW", DL_ZERO),
    "RP": ("Rheinland-Pfalz", "© GeoBasis-DE / LVermGeoRP, dl-de/by-2-0, www.lvermgeo.rlp.de", DL_BY),
    "SH": ("Schleswig-Holstein", "© GeoBasis-DE/LVermGeo SH/CC BY 4.0", CC_BY),
    "SL": ("Saarland", "© GeoBasis DE/LVGL-SL 2025", DL_BY),
    "SN": ("Sachsen", "GeoSN, dl-de/by-2-0", DL_BY),
    "ST": ("Sachsen-Anhalt", "© GeoBasis-DE / LVermGeo ST 2025, dl-de/by-2-0", DL_BY),
    "TH": ("Thüringen", "© GDI-Th, dl-de/by-2-0", DL_BY),
}
SURVEYS = {code: Attribution(dataset=f"Digitales Geländemodell 1 m (DGM1), {name}", holder=holder, licence=terms[0],
                             licence_url=terms[1], note="The heights were adapted.")
           for code, (name, holder, terms) in OWNERS.items()}
STATES = tuple((borders.land(f"DE-{code}"), SURVEYS[code]) for code in SURVEYS)
BREMERHAVEN = (shapely.box(8.47, 53.47, 8.7, 53.63), SURVEYS["HB"])  # the smaller of Bremen's two pieces

BRICK_LAND = shapely.Polygon([(5.5, 51.6), (7.6, 51.7), (8.3, 52.1), (9.5, 52.35), (11.2, 52.5), (11.2, 53.0), (14.6, 53.5),
                              (14.6, 55.2), (5.5, 55.2)])
FRAMED_LAND = shapely.Polygon([(8.0, 50.0), (8.0, 51.6), (9.0, 52.2), (11.4, 52.05), (11.6, 51.4), (10.8, 50.2), (10.6, 49.0),
                               (8.9, 48.6), (8.2, 48.9)])
ALPS = shapely.Polygon([(9.7, 47.2), (9.7, 47.62), (10.6, 47.75), (11.6, 47.85), (12.3, 47.88), (13.1, 47.85), (13.2, 47.3)])
BLACK_FOREST = shapely.Polygon([(7.7, 47.55), (8.5, 47.6), (8.7, 48.75), (8.25, 48.9), (8.0, 48.5), (7.85, 48.0)])
_SPRUCE = shapely.union_all([BLACK_FOREST, *(shapely.Polygon(p) for p in (
    [(10.15, 51.85), (10.6, 51.97), (11.15, 51.75), (10.9, 51.55), (10.35, 51.6)],  # the Harz
    [(7.6, 51.35), (8.6, 51.45), (8.8, 51.1), (8.0, 50.85), (7.5, 50.95)],  # the Sauerland
    [(6.05, 50.65), (6.5, 50.65), (6.7, 50.2), (6.1, 50.15)],  # the west of the Eifel
    [(10.1, 50.95), (11.2, 50.75), (11.9, 50.35), (12.3, 50.0), (13.0, 49.3), (13.9, 48.75), (13.6, 48.6), (12.6, 49.0), (11.6, 50.1),
     (10.6, 50.5)],  # from the Thuringian Forest to the Bavarian one
    [(12.2, 50.45), (13.2, 50.75), (13.9, 50.85), (13.9, 50.65), (12.4, 50.2)]))])  # the Ore Mountains
SAND = shapely.Polygon([(9.6, 52.6), (10.0, 53.25), (11.2, 53.35), (14.5, 53.4), (14.9, 51.2), (13.3, 51.4), (12.3, 51.85), (11.5, 52.35)])
HILL_WOODS = woods.planting(wood=(woods.C, woods.C, woods.C, woods.D), planted=(woods.C,))
SAND_WOODS = woods.planting(wood=(woods.P, woods.P, woods.P, woods.D), planted=(woods.P,))
MIXED_WOODS = woods.planting(wood=(woods.D, woods.D, woods.D, woods.C), planted=(woods.C, woods.C, woods.P))

_OFFICES = (("office_render", 0.7), ("office_glass", 0.15), ("office_brick", 0.15))
_HOUSE = {"pitch_deg": (38.0, 48.0), "gabled": 0.8, "flat": 0.08, "chimneys": 0.8, "offices": _OFFICES, "base": "base_render"}
_TILES = (("tiles_plain", 0.55), ("tiles_brown", 0.4), ("slate", 0.05))
BRICK = Houses((("brick_orange", 0.45), ("brick_brown", 0.2), ("harling", 0.2), ("render_cream", 0.12), ("half_timbered", 0.03)),
               _TILES, overhang_m=0.3, **_HOUSE)
FRAMED = Houses((("harling", 0.42), ("render_cream", 0.36), ("half_timbered", 0.2), ("brick_orange", 0.02)), _TILES,
                overhang_m=0.45, **_HOUSE)
RENDERED = Houses((("harling", 0.54), ("render_cream", 0.41), ("half_timbered", 0.03), ("brick_orange", 0.02)), _TILES,
                  overhang_m=0.5, **_HOUSE)
FOREST = Houses((("timber_dark/harling", 0.28), ("harling", 0.42), ("render_cream", 0.26), ("half_timbered", 0.04)), _TILES,
                overhang_m=0.8, **_HOUSE)


def _within(land: shapely.Geometry, lonlat: tuple[float, float]) -> bool:
    return land.contains(shapely.Point(lonlat))


def houses(lonlat: tuple[float, float]) -> Houses:
    for land, look in ((ALPS, alps.FARMHOUSES), (BLACK_FOREST, FOREST), (FRAMED_LAND, FRAMED), (BRICK_LAND, BRICK)):
        if _within(land, lonlat):
            return look
    return RENDERED


def planting(lonlat: tuple[float, float]):
    for land, wood in ((ALPS, woods.ALPINE), (_SPRUCE, HILL_WOODS), (SAND, SAND_WOODS)):
        if _within(land, lonlat):
            return wood
    return MIXED_WOODS


def _fine(settings: Settings, epsg: int | str) -> list:
    return [Mapterhorn(settings.cache_dir, epsg, name="germany_1m", zoom=16, credit=SURVEYS["BW"], parts=(*STATES, BREMERHAVEN),
                       user_agent=settings.user_agent)]


GERMANY = region(Country(
    key="de", name="Germany", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=_fine, rules=RULES, planting=planting,
    rough_from_m=1400.0, houses=houses, height_datum="DHHN2016"))
