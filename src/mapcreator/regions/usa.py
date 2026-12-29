"""The United States' lower 48, for now by a job file only (`regions.job_region`); the service doesn't offer them. Not Alaska,
Hawaii or the territories.

`regions.mapped` is most of it. Its own:
- The U.S. Geological Survey's heights (`providers.usgs`): 1 m over 88% of the land, and a 10 m model of the ground elsewhere.
- American lines, signs and miles an hour, on the right (`core.road_rules.USA`).
- Woods, ground and houses that go by where a road is (`LANDS`): oak and maple in the east, pine in the south, spruce and aspen
  in the Rockies, fir on the Pacific coast, live oak over straw in California and Texas, juniper over red earth in Utah and
  Arizona. Which land is which is by rough lines of ours, a road is all of one, and shares are estimates.

It's too wide for one plan, so it's ten: UTM zones 10 to 19, each with a degree of its neighbours on either side. A road takes
the one its middle is nearest the middle of.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import shapely

from mapcreator.core import grass, shrubs, species, woods
from mapcreator.core.houses import Houses
from mapcreator.core.lcdb import Planting
from mapcreator.core.road_rules import USA as RULES
from mapcreator.providers import usgs
from mapcreator.regions import borders
from mapcreator.regions.mapped import DRY, Country, Ground, region

ZONES = range(10, 20)  # UTM's, from the Pacific to Maine
LAND = borders.land("usa")
NEVER_M = 9000.0  # no wild land by its height

GUM = species.DRY_SMOOTH  # blue gum and its like, planted all over California
B, C, D, E, P, W = species.DECIDUOUS, woods.C, woods.D, woods.E, woods.P, woods.W
FAN, FEATHER = species.PALM_FAN, species.PALM_FEATHER
SAGE = {grass.HEATH: (0.3, 0.9, shrubs.BUSH), grass.PASTURE_DRY: (0.03, 0.8, shrubs.BUSH)}
CHAPARRAL = {grass.HEATH: (0.6, 1.7, shrubs.BUSH), grass.PASTURE_DRY: (0.02, 1.0, shrubs.BUSH)}
UNDERWOOD = {grass.ROUGH: (0.35, 1.6, shrubs.BUSH), grass.HEATH: (0.12, 0.8, shrubs.BUSH), grass.TUSSOCK: (0.006, 1.0, shrubs.BUSH)}


def _dry_woods(wood: tuple[str, ...], town: tuple[str, ...] = (E, E, B, P), tall: str = P, tall_m: float = 12.0,
               needles: str = P) -> Planting:
    """Where grass is straw: `wood` in the woods, evergreen trees over the fields, and `tall` for one over `tall_m`."""
    hills = woods.MEDITERRANEAN_HILLS
    families = {**hills.families, **dict.fromkeys(woods.TOWN, town), woods.WOOD: wood, woods.NEEDLELEAVED: (needles,)}
    return replace(hills, families=families, wild=wood, tall=tall, tall_m={E: tall_m})


def _west_woods(wood: tuple[str, ...]) -> Planting:
    """The Rockies' and the like: aspen and cottonwood along the fields."""
    made = woods.planting(wood, tuple(t for t in wood if t in (C, P)))
    farm = dict.fromkeys((woods.GRAZED, woods.PLOUGHED, woods.RIPE, woods.GREEN_CROP), (B, B, W))
    return replace(made, families={**made.families, **farm, **dict.fromkeys(woods.TOWN, (B, B, C, P)), woods.BROADLEAVED: (B,)},
                   scrub=(B,))


# -- houses: boards or their like in plastic, brick, and stucco under round tiles; low roofs of grey or brown shingles
_SHINGLES = (("slate", 0.7), ("tiles_brown", 0.3))
_HOUSE = {"offices": (("office_render", 0.45), ("office_brick", 0.3), ("office_glass", 0.25)), "base": "base_render", "least_m2": 45.0}
EASTERN = Houses((("timber_white", 0.55), ("render_cream", 0.2), ("brick_orange", 0.17), ("timber_ochre", 0.08)), _SHINGLES,
                 pitch_deg=(26.0, 38.0), two_floors=0.6, two_from_m2=70.0, gabled=0.85, overhang_m=0.35, chimneys=0.45, **_HOUSE)
SOUTHERN = Houses((("brick_orange", 0.4), ("brick_brown", 0.1), ("timber_white", 0.35), ("render_cream", 0.15)), _SHINGLES,
                  pitch_deg=(22.0, 34.0), two_floors=0.25, two_from_m2=90.0, gabled=0.7, overhang_m=0.45, chimneys=0.3, **_HOUSE)
WESTERN = Houses((("timber_dark", 0.35), ("timber_ochre", 0.15), ("timber_white", 0.25), ("render_cream", 0.25)), _SHINGLES,
                 pitch_deg=(22.0, 38.0), two_floors=0.4, two_from_m2=80.0, gabled=0.85, overhang_m=0.55, chimneys=0.45, **_HOUSE)
STUCCO = Houses((("render_cream", 0.65), ("harling", 0.2), ("timber_white", 0.15)), (("tiles_terracotta", 0.5), ("tiles_brown", 0.25),
                                                                                  ("slate", 0.25)),
                pitch_deg=(16.0, 24.0), two_floors=0.4, two_from_m2=100.0, gabled=0.55, flat=0.12, overhang_m=0.45, chimneys=0.3, **_HOUSE)


@dataclass(frozen=True)
class Land:
    outline: tuple[tuple[float, float], ...]  # longitudes and latitudes
    planting: Planting
    ground: Ground
    houses: Houses = WESTERN
    shape: shapely.Polygon = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "shape", shapely.Polygon(self.outline))


GREEN = Ground(bushes=UNDERWOOD, rough_from_m=1550.0)  # the Appalachians' balds are open from about there
STRAW = Ground(**{**DRY, "bushes": CHAPARRAL}, rough_from_m=-500.0, rough=grass.PASTURE_DRY)
# Sagebrush, creosote and saltbush where nothing is mapped.
DESERT_GROUND = replace(STRAW, bushes=SAGE, rough=grass.HEATH)
RED_GROUND = replace(DESERT_GROUND, look=grass.RED_ROCK)
MOUNTAIN_GROUND = Ground(look=grass.ROCKIES, bushes={**UNDERWOOD, grass.HEATH: SAGE[grass.HEATH]}, rough_from_m=3400.0)
PRAIRIE_GROUND = replace(MOUNTAIN_GROUND, rough_from_m=NEVER_M)

ROCKY_WOODS, PINE_AND_FIR = _west_woods((C, C, P, B)), _west_woods((P, P, P, C))
# The first that holds a road's middle; the rest is the East's.
LANDS = {
    # Arizona's rim: ponderosa pine
    "rim": Land(((-112.6, 35.6), (-111.3, 35.6), (-110.6, 34.8), (-109.0, 34.4), (-108.6, 33.4), (-109.6, 33.5), (-111.2, 34.4),
                 (-111.7, 34.95), (-112.3, 35.05)), PINE_AND_FIR, replace(MOUNTAIN_GROUND, rough_from_m=NEVER_M)),
    # Utah's high plateaus: aspen, spruce and pine
    "high_plateaus": Land(((-111.75, 37.93), (-111.2, 38.0), (-111.3, 38.25), (-111.6, 38.5), (-112.3, 38.7), (-112.95, 37.6),
                           (-112.5, 37.5)), ROCKY_WOODS, MOUNTAIN_GROUND),
    "red_rock": Land(((-113.7, 37.9), (-111.9, 38.6), (-110.9, 39.4), (-109.0, 39.5), (-108.2, 38.6), (-108.2, 37.2), (-107.5, 36.3),
                      (-108.0, 35.2), (-110.5, 34.9), (-111.5, 34.5), (-112.4, 34.6), (-113.7, 36.6)),
                     _dry_woods((E, E, E, P)), RED_GROUND, STUCCO),
    "sierra": Land(((-121.7, 41.95), (-120.5, 41.95), (-119.9, 39.3), (-118.2, 36.5), (-118.2, 35.6), (-118.7, 35.7), (-119.6, 37.2),
                    (-120.9, 38.9), (-121.8, 40.3)), PINE_AND_FIR, replace(MOUNTAIN_GROUND, rough_from_m=3100.0)),
    # The mountains behind Los Angeles
    "pine_tops": Land(((-118.2, 34.28), (-117.6, 34.42), (-116.7, 34.32), (-116.7, 34.05), (-117.7, 34.2)), _dry_woods((P, P, P, E)),
                      STRAW, STUCCO),
    "redwoods": Land(((-124.6, 42.1), (-123.6, 42.1), (-123.2, 39.5), (-122.4, 38.3), (-121.95, 37.2), (-121.7, 36.9), (-121.2, 35.8),
                      (-121.4, 35.6), (-122.5, 36.4), (-125.0, 40.0)), _dry_woods((C, C, C, E), tall=C, tall_m=14.0, needles=C), STRAW),
    "southern_california": Land(((-121.0, 35.6), (-119.0, 35.4), (-118.2, 34.7), (-116.2, 33.9), (-116.2, 32.4), (-118.5, 32.4),
                                 (-121.3, 34.2)), _dry_woods((E, E, E, P), town=(E, E, B, GUM, FAN, FAN, FEATHER), tall=GUM, tall_m=15.0), STRAW, STUCCO),
    "california": Land(((-124.6, 42.1), (-122.0, 42.1), (-121.8, 40.3), (-120.9, 38.9), (-119.6, 37.2), (-118.7, 35.7), (-118.8, 35.2),
                        (-119.0, 35.4), (-121.0, 35.6), (-125.0, 38.5)), _dry_woods((E, E, E, P), tall_m=17.0), STRAW, STUCCO),
    "northwest": Land(((-125.2, 42.0), (-122.0, 42.0), (-121.6, 45.0), (-121.1, 47.2), (-120.8, 49.5), (-125.2, 49.5)),
                      woods.planting((C, C, C, C, D), (C,)), Ground(look=grass.ALPS, bushes=UNDERWOOD, rough_from_m=1850.0)),
    "desert": Land(((-120.0, 41.9), (-117.0, 42.5), (-112.0, 41.5), (-112.2, 39.5), (-112.0, 38.65), (-113.7, 37.9),
                    (-113.7, 36.6), (-112.4, 34.6), (-111.2, 34.4), (-110.5, 34.9), (-108.0, 35.2), (-107.5, 36.3), (-106.0, 35.0),
                    (-104.9, 34.9), (-104.9, 34.5), (-102.5, 31.5), (-101.5, 29.5), (-104.5, 28.8), (-107.0, 31.0), (-111.2, 31.0),
                    (-115.0, 32.3), (-116.2, 32.4), (-116.2, 33.9), (-118.2, 34.7), (-118.8, 34.8), (-118.7, 35.7),
                    (-118.2, 35.6), (-118.0, 36.0), (-119.9, 39.3)), _dry_woods((E, E, P), town=(E, E, B, P, FAN)), DESERT_GROUND, STUCCO),
    # Live oak and juniper
    "texas": Land(((-101.5, 29.5), (-100.5, 28.0), (-97.5, 25.5), (-96.8, 28.0), (-97.0, 31.0), (-97.3, 33.5), (-101.0, 33.5),
                   (-102.5, 31.5)), _dry_woods((E, E, E, E, B), tall=B), replace(STRAW, bushes=woods.DRY_BUSHES), SOUTHERN),
    "rockies": Land(((-121.6, 45.0), (-121.1, 47.2), (-120.8, 49.5), (-112.3, 49.5), (-112.3, 47.0), (-109.3, 45.6), (-108.5, 44.9),
                     (-106.4, 44.9), (-105.2, 42.5), (-104.9, 41.0), (-104.9, 38.4), (-104.8, 35.3), (-106.0, 35.0), (-107.5, 36.3),
                     (-108.2, 37.2), (-108.2, 38.6), (-109.0, 39.5), (-110.9, 39.4), (-112.2, 39.5), (-112.0, 41.5), (-117.0, 42.5),
                     (-120.0, 41.9), (-122.0, 42.0)), ROCKY_WOODS, MOUNTAIN_GROUND),
    "prairies": Land(((-112.3, 49.5), (-112.3, 47.0), (-108.5, 44.9), (-106.4, 44.9), (-105.2, 42.5), (-104.9, 41.0), (-104.8, 35.3),
                      (-104.9, 34.5), (-102.5, 31.5), (-101.0, 33.5), (-97.3, 33.5), (-97.0, 37.0), (-97.0, 43.0), (-97.5, 49.5)),
                     woods.planting((D, D, D, W), (P,)), PRAIRIE_GROUND, EASTERN),
    # Maple and birch with spruce and fir: by the Great Lakes, and from the Adirondacks to Maine
    "lakes": Land(((-97.5, 49.5), (-95.0, 46.2), (-88.0, 44.7), (-83.2, 44.3), (-82.4, 46.5), (-89.0, 49.5)),
                  woods.planting((D, D, B, C, C), (C, P)), GREEN, EASTERN),
    "new_england": Land(((-75.6, 43.2), (-73.2, 43.0), (-72.3, 43.3), (-71.2, 43.6), (-69.0, 43.5), (-66.8, 44.5), (-66.8, 47.6),
                         (-71.6, 45.4), (-75.6, 45.2)), woods.planting((D, D, B, C, C), (C, C, P)), GREEN, EASTERN),
    "florida": Land(((-83.5, 24.3), (-79.5, 24.3), (-79.5, 29.0), (-83.5, 29.0)),
                    replace(woods.planting((P, P, E), (P,)), families={**woods.planting((P, P, E), (P,)).families,
                                                                      **dict.fromkeys(woods.TOWN, (E, E, FAN, FEATHER, P))}),
                    GREEN, STUCCO),
    "south": Land(((-95.8, 29.0), (-95.6, 33.6), (-93.0, 33.9), (-90.0, 34.3), (-87.0, 33.9), (-84.5, 33.9), (-82.3, 34.6), (-79.5, 35.9),
                   (-77.3, 37.3), (-75.6, 37.3), (-75.0, 35.0), (-79.5, 31.5), (-79.5, 29.0), (-83.5, 29.0), (-90.0, 28.5)),
                  woods.planting((P, P, P, D, D), (P,)), GREEN, SOUTHERN),
}
EAST = Land(((-97.5, 24.0), (-97.5, 49.5), (-66.0, 49.5), (-66.0, 24.0)), woods.planting((D, D, D, D, D, P), (P, P, C)), GREEN, EASTERN)
WEST_OF = -97.5
# How high the Rockies' last trees stand, by latitude: New Mexico's, Colorado's, the Beartooth's, Glacier's (round figures).
TREES_TO = ((35.0, 3650.0), (39.0, 3450.0), (45.0, 2900.0), (48.7, 2050.0))


def land(lonlat: tuple[float, float]) -> Land:
    """The first of LANDS that holds a place. The outlines leave gaps between them: in the West one takes the nearest."""
    at = shapely.Point(lonlat)
    found = next((found for found in LANDS.values() if found.shape.contains(at)), None)
    if found is None and lonlat[0] < WEST_OF:
        found = min(LANDS.values(), key=lambda each: each.shape.distance(at))
    return found or EAST


def _ground(lonlat: tuple[float, float]) -> Ground:
    found = land(lonlat).ground
    return replace(found, rough_from_m=float(np.interp(lonlat[1], *zip(*TREES_TO)))) if found is MOUNTAIN_GROUND else found


def _zone(zone: int):
    west = 6.0 * zone - 186.0
    box = (west - 1.0, 24.3, west + 7.0, 49.5)
    return region(Country(
        key=f"us{zone}", name="the United States", epsg=32600 + zone, bbox=box, outline=LAND.intersection(shapely.box(*box)),
        fine=usgs.heights, coarse=usgs.coarse, rules=RULES, planting=lambda lonlat: land(lonlat).planting, ground=_ground,
        houses=lambda lonlat: land(lonlat).houses, height_datum="NAVD 88", unmapped_woods=True, rail_rise_m=0.2,
        more={"country": "United States"}))


USA = tuple(_zone(zone) for zone in ZONES)
