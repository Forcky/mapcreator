"""Portugal's mainland, for now by a job file only (`regions.job_region`); the service doesn't offer it. Not Madeira or the Azores,
which have no heights finer than 10 m and 30 m.

`regions.mapped` is most of it. Its own:
- Heights half a metre apart from the State's laser survey, through Mapterhorn's tiles, over four fifths of the country. What it
  hasn't reached isn't offered (`GAPS`): the north-east, strips along the border by Elvas and Barrancos, and pieces round Porto
  and Braga.
- Portuguese lines, posts and signs, on the right (`core.road_rules.PORTUGAL`).
- Pine and eucalyptus in the hills of the middle and north, cork and holm oaks south of the Tagus, straw-coloured summers but in the
  green north-west, and white or stone houses under low tiled roofs. Which land is which is by rough lines of ours, and shares are
  estimates.
"""

from __future__ import annotations

from dataclasses import replace

import shapely

from mapcreator.core import species, woods
from mapcreator.core.houses import Houses
from mapcreator.core.lcdb import Planting
from mapcreator.core.road_rules import PORTUGAL as RULES
from mapcreator.providers.base import Attribution
from mapcreator.regions import borders
from mapcreator.regions.mapped import Country, region, survey

EPSG = 32629  # UTM zone 29N
GAPS = borders.gaps("portugal")
LAND = borders.land("portugal").difference(GAPS)
SURVEY = Attribution(dataset="Modelo Digital do Terreno, LiDAR, 0.5 m", holder="Direção-Geral do Território", licence="CC BY 4.0",
                     licence_url="https://creativecommons.org/licenses/by/4.0/", note="The heights were adapted.")

GREEN = shapely.Polygon([(-9.0, 40.5), (-9.0, 42.0), (-8.1, 42.2), (-8.0, 41.3), (-8.3, 40.5)])  # the north-west, rained on all year
SOUTH = shapely.Polygon([(-9.6, 38.35), (-9.0, 38.75), (-8.3, 39.3), (-7.0, 39.7), (-6.9, 36.8), (-9.6, 36.8)])  # of the Tagus

_LOOK = {"overhang_m": 0.3, "base": "base_render", "offices": (("office_render", 0.9), ("office_glass", 0.1))}
_TILES = (("tiles_terracotta", 1.0),)
NORTHERN = Houses((("harling", 0.5), ("stone_grey", 0.25), ("render_cream", 0.25)), _TILES, pitch_deg=(18.0, 27.0), gabled=0.5, flat=0.12,
                  chimneys=0.6, two_floors=0.65, **_LOOK)
SOUTHERN = Houses((("harling", 0.88), ("render_cream", 0.12)), _TILES, pitch_deg=(16.0, 24.0), gabled=0.65, flat=0.2, chimneys=0.75,
                  two_floors=0.35, **_LOOK)

GUM = species.PLANTATION
OAKS = replace(woods.MEDITERRANEAN_HILLS, wild=(woods.E, woods.E, woods.E, woods.P), tall=woods.E, families={
    **woods.MEDITERRANEAN_HILLS.families, woods.WOOD: (woods.E, woods.E, woods.E, woods.P)})
GUMS_AND_PINES = woods.planting((woods.P, woods.P, GUM, GUM, woods.D), planted=(woods.P,))
GUMS_AND_PINES = replace(GUMS_AND_PINES, tall=GUM, families={**GUMS_AND_PINES.families, woods.BROADLEAVED: (GUM, GUM, woods.D)})


def _in(land: shapely.Geometry, lonlat: tuple[float, float]) -> bool:
    return land.contains(shapely.Point(lonlat))


PORTUGAL = region(Country(
    key="pt", name="Portugal", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=survey("portugal_1m", SURVEY, gaps=GAPS),
    rules=RULES, planting=lambda lonlat: OAKS if _in(SOUTH, lonlat) else GUMS_AND_PINES, rough_from_m=900.0,
    houses=lambda lonlat: SOUTHERN if _in(SOUTH, lonlat) else NORTHERN, height_datum="Cascais 1938",
    dry=lambda lonlat: not _in(GREEN, lonlat)))
