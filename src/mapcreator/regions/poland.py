"""Poland, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart from the State's laser survey over five sixths of the country, and 5 m apart from the same office over the
  rest, a band from Płock past Warsaw to Siedlce and single map sheets in the middle west, through Mapterhorn's tiles, which don't
  say which is which. The little neither has isn't offered (`GAPS`).
- Polish lines, posts and signs, on the right (`core.road_rules.POLAND`).
- Pine on the sand of the plains, spruce, fir and beech in the mountains in the south, rendered houses, and timber ones round
  Zakopane. Which land is which is by rough lines of ours, and shares are estimates.

It's built in UTM zone 34. A road in the far west comes out 0.1% too long.
"""

from __future__ import annotations

import shapely

from mapcreator.core import woods
from mapcreator.core.houses import Houses
from mapcreator.core.lcdb import Planting
from mapcreator.core.road_rules import POLAND as RULES
from mapcreator.providers.base import Attribution
from mapcreator.regions import borders
from mapcreator.regions.mapped import Country, region, survey

EPSG = 32634  # UTM zone 34N
GAPS = borders.gaps("poland")
LAND = borders.land("poland").difference(GAPS)
SURVEY = Attribution(dataset="Numeryczny Model Terenu, 1 m, and 5 m where that isn't out yet",
                     holder="Head Office of Geodesy and Cartography (GUGiK), National Geodetic and Cartographic Resource (PZGiK), Poland",
                     licence="Free for any purpose (Geodetic and Cartographic Law, article 40a)",
                     licence_url="https://www.geoportal.gov.pl/en/data/digital-elevation-model-dem/", note="The heights were adapted.")

MOUNTAINS = shapely.Polygon([(15.0, 51.0), (16.3, 50.8), (17.2, 50.35), (18.5, 49.75), (19.8, 49.85), (21.2, 49.7), (22.6, 49.6),
                             (23.0, 49.0), (18.5, 48.9), (16.5, 49.9), (14.7, 50.7)])  # the Sudetes and the Carpathians
TATRA = shapely.Polygon([(19.6, 49.15), (19.6, 49.5), (20.4, 49.5), (20.4, 49.15)])  # Podhale, the country round Zakopane

_LOOK = {"chimneys": 0.85, "base": "base_render", "offices": (("office_render", 0.75), ("office_glass", 0.2), ("office_brick", 0.05))}
RENDERED = Houses((("harling", 0.42), ("render_cream", 0.38), ("brick_orange", 0.12), ("pebbledash", 0.08)),
                  (("tiles_plain", 0.4), ("tiles_brown", 0.4), ("slate", 0.2)), pitch_deg=(30.0, 45.0), gabled=0.8, flat=0.18,
                  overhang_m=0.55, two_floors=0.6, **_LOOK)
TIMBER = Houses((("timber_dark", 0.35), ("timber_dark/harling", 0.25), ("harling", 0.25), ("render_cream", 0.15)),
                (("slate", 0.45), ("tiles_brown", 0.55)), pitch_deg=(45.0, 54.0), gabled=0.9, overhang_m=0.8, two_floors=0.7, **_LOOK)
SAND_WOODS = woods.planting(wood=(woods.P, woods.P, woods.P, woods.D), planted=(woods.P,))
HILL_WOODS = woods.planting(wood=(woods.C, woods.C, woods.D, woods.D), planted=(woods.C,))


def _in(land: shapely.Geometry, lonlat: tuple[float, float]) -> bool:
    return land.contains(shapely.Point(lonlat))


def planting(lonlat: tuple[float, float]) -> Planting:
    return HILL_WOODS if _in(MOUNTAINS, lonlat) else SAND_WOODS


POLAND = region(Country(
    key="pl", name="Poland", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=survey("poland_1m", SURVEY, gaps=GAPS), rules=RULES,
    planting=planting, rough_from_m=1300.0, houses=lambda lonlat: TIMBER if _in(TATRA, lonlat) else RENDERED, height_datum="EVRF2007"))
