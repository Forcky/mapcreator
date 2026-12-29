"""Britain: England, Wales and Scotland, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart from the three nations' laser surveys (`providers.britain.heights`), all of England and Wales and
  what has been flown of Scotland, over Copernicus's 30 m.
- Trees one by one where Scotland's surveys show them (`providers.britain.scotland.Canopy`); elsewhere ESA WorldCover's.
- Miles an hour, round signs, white chevrons on black and no marker posts (`core.road_rules.BRITAIN`).
- Hedges, walls and fences along the fields where none is mapped (`core.field_edges`), by what stands there most.
- Broadleaved woods and hedgerow trees, spruce plantations, moor above 300 m (`core.woods`).

Not Northern Ireland: its heights are open too, but in no set of tiles this can read.
"""

from __future__ import annotations

import shapely
from pyproj import Transformer

from mapcreator.config import Settings
from mapcreator.core import woods
from mapcreator.core.houses import Houses
from mapcreator.core.road_rules import BRITAIN as RULES
from mapcreator.providers.britain import grid, heights, scotland
from mapcreator.regions import british_edges
from mapcreator.regions.mapped import Country, region

BBOX = (-8.75, 49.8, 1.85, 60.95)
# Down the middle of the seas between it and Ireland, the Isle of Man and France, which its box has parts of.
OUTLINE = shapely.Polygon([
    (-8.75, 60.95), (-8.75, 55.9), (-7.0, 55.5), (-6.1, 55.4), (-5.92, 55.25), (-5.6, 55.1), (-5.35, 54.85), (-5.15, 54.58),
    (-4.6, 54.55), (-4.1, 54.45), (-4.1, 53.9), (-4.9, 53.7), (-5.3, 53.5), (-5.55, 52.3), (-5.75, 51.8), (-6.6, 50.6),
    (-6.6, 49.8), (0.3, 49.8), (0.5, 50.3), (0.9, 50.6), (1.4, 51.0), (1.55, 51.1), (1.85, 51.35), (1.85, 60.95)])


def _fine(settings: Settings, epsg: int | str) -> list:
    return [heights.ground(settings.cache_dir, settings.user_agent)]


def _canopy(settings: Settings, epsg: int | str):
    return scotland.Canopy(settings.cache_dir, epsg, user_agent=settings.user_agent)


# The houses, by what's quarried or fired nearby (estimates): shares of the walls and of the roofs.
BRICK = Houses((("brick_orange", 0.5), ("brick_brown", 0.25), ("harling", 0.15), ("pebbledash", 0.1)),
               (("tiles_plain", 0.35), ("tiles_brown", 0.4), ("slate", 0.25)))
BUFF = Houses((("stone_buff", 0.8), ("harling", 0.1), ("brick_orange", 0.1)),
              (("stone_slate", 0.6), ("tiles_brown", 0.25), ("slate", 0.15)))
GREY = Houses((("stone_grey", 0.65), ("harling", 0.25), ("pebbledash", 0.1)),
              (("slate", 0.75), ("stone_slate", 0.1), ("tiles_brown", 0.15)))
WHITE = Houses((("harling", 0.6), ("stone_grey", 0.25), ("pebbledash", 0.15)), (("slate", 0.8), ("tiles_brown", 0.2)))
LIMESTONE = shapely.LineString([(-2.75, 50.9), (-2.2, 51.4), (-1.85, 51.85), (-1.3, 52.15), (-0.6, 52.6),
                                (-0.5, 53.1)]).buffer(0.3)
UPLANDS = shapely.Polygon([(-1.55, 53.0), (-2.15, 53.1), (-2.1, 53.65), (-2.75, 54.0), (-3.6, 54.2), (-3.6, 54.75),
                           (-2.7, 54.8), (-2.6, 55.2), (-1.8, 55.3), (-1.75, 54.3), (-1.45, 53.7)])


def _houses(lonlat: tuple[float, float]) -> Houses:
    """The limestone belt from Dorset to Lincolnshire, the Pennines and the Lakes in stone; Scotland, Wales and the
    south-west in white or grey; the rest in brick."""
    lon, lat = lonlat
    at = shapely.Point(lon, lat)
    if lat > 55.3 or lat > 54.9 and lon < -2.9:
        return WHITE
    if LIMESTONE.contains(at):
        return BUFF
    if UPLANDS.contains(at):
        return GREY
    if lon < -3.0 and 51.3 < lat < 53.45:
        return GREY if lat > 52.4 else WHITE
    return WHITE if lon < -3.2 and lat <= 51.3 else BRICK


# Where fewer fields have one: the wide arable land of the east, most of whose hedges were taken out, and the Fens, which
# have ditches. Estimates, on the National Grid (metres).
EAST = shapely.Polygon([(490e3, 215e3), (560e3, 200e3), (660e3, 230e3), (660e3, 350e3), (560e3, 350e3), (545e3, 400e3),
                        (490e3, 430e3), (485e3, 330e3), (500e3, 290e3)])
FENS = shapely.Polygon([(520e3, 285e3), (545e3, 270e3), (570e3, 285e3), (562e3, 320e3), (550e3, 365e3), (522e3, 350e3),
                        (510e3, 320e3)])


def _edges(lonlat: tuple[float, float]) -> tuple[float, float, float, float]:
    """How many of the field roadsides have a hedge, a wall or a fence, and the shares of the three (`british_edges`)."""
    e, n = Transformer.from_crs(4326, 27700, always_xy=True).transform(*lonlat)
    row, column = len(british_edges.ROWS) - 1 - int(n // british_edges.SQUARE_M), int(e // british_edges.SQUARE_M)
    pairs = british_edges.ROWS[row].split() if 0 <= row < len(british_edges.ROWS) else []
    pair = pairs[column] if 0 <= column < len(pairs) else ".."
    hedge, wall = (int(d) / 9 for d in pair) if pair != ".." else (0.0, 0.0)
    here = shapely.Point(e, n)
    some = 0.2 if FENS.contains(here) else 0.55 if EAST.contains(here) else 0.87
    return some, hedge, wall, max(1.0 - hedge - wall, 0.0)


WOODS = woods.planting(wood=(woods.D, woods.D, woods.D, woods.D, woods.D, woods.C))
BRITAIN = region(Country(
    key="gb", name="Britain", epsg=grid.EPSG, bbox=BBOX, outline=OUTLINE, fine=_fine, rules=RULES,
    planting=lambda lonlat: WOODS, rough_from_m=300.0,
    canopy=_canopy, drystone=True, houses=_houses, edges=_edges, rail_rise_m=0.915, height_datum="ODN",
    more={"asphalt_footpaths": True}))
