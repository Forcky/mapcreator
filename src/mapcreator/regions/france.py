"""France with Corsica and Monaco, for now by a job file only (`regions.job_region`); the service doesn't offer it. Not its lands overseas.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart or closer over the whole country, IGN's laser survey (LiDAR HD) and, where that isn't out yet, its older
  model (RGE ALTI), through Mapterhorn's tiles.
- French lines, posts and signs, on the right (`core.road_rules.FRANCE`).
- Straw-coloured summers, pines, holm oaks and low roofs of round tiles by the Mediterranean; granite and slate in Brittany;
  brick in the north; half-timbered houses in Alsace; chalets, spruce and high meadow in the Alps. Which land is which is by rough
  lines of ours, and shares are estimates.

It's built in UTM zone 31, which its middle is in. A road at either end of the country, in Brittany or Corsica, comes out up to 0.4%
too long.
"""

from __future__ import annotations

import shapely

from mapcreator.core import grass, woods
from mapcreator.core.houses import Houses
from mapcreator.core.lcdb import Planting
from mapcreator.core.road_rules import FRANCE as RULES
from mapcreator.providers.base import Attribution
from mapcreator.regions import alps, borders
from mapcreator.regions.mapped import Country, region, survey

EPSG = 32631  # UTM zone 31N
CORSICA = shapely.box(8.4, 41.32, 9.65, 43.1)  # Sardinia ends just south of it
MONACO = shapely.box(7.405, 43.72, 7.445, 43.755)  # in the same survey; its land out at sea too
LAND = shapely.union_all([borders.land("france"), CORSICA, MONACO])
SURVEY = Attribution(dataset="LiDAR HD, MNT, 0.5 m, and RGE ALTI, 1 m",
                     holder="Institut national de l'information géographique et forestière (IGN)",
                     licence="Licence Ouverte / Open Licence 2.0 (Etalab)",
                     licence_url="https://www.data.gouv.fr/pages/legal/licences/etalab-2-0",
                     note="From https://www.data.gouv.fr/datasets/mnt-lidar-hd and https://geoservices.ign.fr/rgealti. The heights "
                          "were adapted.")

# Where grass is straw all summer: the coast from Spain to Italy and up the Rhône to Montélimar.
DRY = shapely.union_all([CORSICA, shapely.Polygon([
    (2.3, 42.3), (2.3, 43.1), (3.0, 43.55), (3.7, 43.95), (4.4, 44.55), (4.9, 44.6), (5.4, 44.25), (6.0, 44.0), (6.5, 43.9), (7.0, 43.9),
    (7.6, 44.0), (7.8, 43.6), (6.5, 42.8), (3.3, 42.3)])])
MOUNTAINS = shapely.Polygon([(6.0, 46.45), (7.2, 46.5), (7.3, 45.0), (7.8, 44.2), (7.1, 43.95), (6.3, 44.1), (5.6, 44.4), (5.3, 44.9),
                             (5.6, 45.5)])  # the Alps
VOSGES = shapely.Polygon([(6.6, 47.75), (6.75, 48.35), (7.1, 48.75), (7.35, 48.75), (7.3, 48.3), (7.2, 47.75)])
PYRENEES = shapely.Polygon([(-1.5, 42.8), (-1.2, 43.15), (0.7, 43.05), (2.3, 42.75), (2.4, 42.2), (0.5, 42.5)])
HIGHLANDS = shapely.Polygon([(2.2, 44.6), (2.2, 45.9), (3.4, 46.0), (4.4, 45.6), (4.5, 44.9), (3.6, 44.2)])  # the Massif Central
PINES = shapely.Polygon([(-1.4, 43.6), (-1.4, 45.4), (-0.7, 44.9), (-0.1, 44.2), (-0.7, 43.8)])  # the Landes
BRITTANY = shapely.Polygon([(-5.3, 47.2), (-5.3, 49.0), (-1.4, 48.75), (-1.4, 47.2)])
ALSACE = shapely.Polygon([(7.15, 47.45), (7.2, 48.3), (7.3, 49.1), (8.4, 49.1), (7.75, 47.45)])
NORTH = shapely.Polygon([(1.5, 50.3), (1.5, 51.2), (4.3, 50.3), (4.2, 49.95), (2.8, 49.85)])
# Everywhere under round tiles: south of a line from the Vendée to Lyon.
ROUND_TILES = shapely.Polygon([(-2.0, 46.9), (0.2, 46.2), (1.0, 45.0), (3.4, 44.4), (4.2, 45.5), (4.6, 46.3), (5.2, 45.9), (5.3, 44.9),
                               (6.0, 44.3), (7.8, 44.1), (7.8, 42.3), (-2.0, 42.3)])

_OFFICES = (("office_render", 0.8), ("office_glass", 0.12), ("office_sandstone", 0.08))
_HOUSE = {"offices": _OFFICES, "base": "base_render"}
_ROUND = (("tiles_terracotta", 1.0),)
SOUTH = Houses((("render_cream", 0.6), ("harling", 0.12), ("stone_buff", 0.28)), _ROUND, pitch_deg=(17.0, 25.0), gabled=0.8, flat=0.08,
               overhang_m=0.35, chimneys=0.55, **_HOUSE)
CORSICAN = Houses((("render_cream", 0.55), ("harling", 0.1), ("stone_grey", 0.35)), _ROUND, pitch_deg=(17.0, 25.0), gabled=0.8,
                  flat=0.08, overhang_m=0.25, chimneys=0.55, **_HOUSE)
BRETON = Houses((("harling", 0.62), ("stone_grey", 0.38)), (("slate", 1.0),), pitch_deg=(42.0, 50.0), gabled=0.95, flat=0.04,
                overhang_m=0.15, chimneys=0.95, **_HOUSE)
BRICK = Houses((("brick_orange", 0.6), ("brick_brown", 0.15), ("harling", 0.15), ("render_cream", 0.1)),
               (("tiles_plain", 0.6), ("tiles_brown", 0.2), ("slate", 0.2)), pitch_deg=(38.0, 48.0), gabled=0.9, flat=0.04, overhang_m=0.2,
               chimneys=0.85, **_HOUSE)
ALSATIAN = Houses((("harling", 0.3), ("render_cream", 0.45), ("half_timbered", 0.25)), (("tiles_brown", 0.6), ("tiles_plain", 0.4)),
                  pitch_deg=(42.0, 52.0), gabled=0.85, flat=0.05, overhang_m=0.45, chimneys=0.8, **_HOUSE)
HIGHLAND = Houses((("stone_grey", 0.45), ("harling", 0.25), ("render_cream", 0.3)), (("slate", 0.6), ("tiles_terracotta", 0.4)),
                  pitch_deg=(30.0, 45.0), gabled=0.85, flat=0.04, overhang_m=0.25, chimneys=0.85, **_HOUSE)
PLAIN = Houses((("render_cream", 0.6), ("harling", 0.15), ("stone_buff", 0.2), ("brick_orange", 0.05)),
               (("tiles_brown", 0.5), ("slate", 0.3), ("tiles_plain", 0.2)), pitch_deg=(38.0, 47.0), gabled=0.85, flat=0.05,
               overhang_m=0.25, chimneys=0.85, **_HOUSE)

LOW_WOODS = woods.planting((woods.D, woods.D, woods.D, woods.D, woods.P))
FIR_WOODS = woods.planting((woods.C, woods.C, woods.D, woods.D))
PINE_WOODS = woods.planting((woods.P, woods.P, woods.P, woods.D), planted=(woods.P,))


def _in(land: shapely.Geometry, lonlat: tuple[float, float]) -> bool:
    return land.contains(shapely.Point(lonlat))


def dry(lonlat: tuple[float, float]) -> bool:
    return _in(DRY, lonlat)


def planting(lonlat: tuple[float, float]) -> Planting:
    if dry(lonlat):
        return woods.MEDITERRANEAN_HILLS if _in(CORSICA, lonlat) or lonlat[1] > 43.6 else woods.MEDITERRANEAN
    for land, wood in ((MOUNTAINS, woods.ALPINE), (VOSGES, FIR_WOODS), (HIGHLANDS, FIR_WOODS), (PYRENEES, FIR_WOODS), (PINES, PINE_WOODS)):
        if _in(land, lonlat):
            return wood
    return LOW_WOODS


def houses(lonlat: tuple[float, float]) -> Houses:
    for land, look in ((CORSICA, CORSICAN), (MOUNTAINS, alps.FARMHOUSES), (DRY, SOUTH), (BRITTANY, BRETON), (ALSACE, ALSATIAN),
                       (NORTH, BRICK), (HIGHLANDS, HIGHLAND), (ROUND_TILES, SOUTH)):
        if _in(land, lonlat):
            return look
    return PLAIN


FRANCE = region(Country(
    key="fr", name="France", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=survey("france_1m", SURVEY), rules=RULES,
    planting=planting, rough_from_m=1500.0, houses=houses, height_datum="NGF-IGN69", look=grass.ALPS, bushes=woods.ALPINE_BUSHES,
    dry=dry))
