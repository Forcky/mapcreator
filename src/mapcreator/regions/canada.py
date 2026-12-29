"""Canada, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it, and `regions.usa` has what the two share. Its own:
- Natural Resources Canada's heights (`providers.nrcan`): 1 m where a laser survey was flown, and its 30 m model elsewhere.
- Canadian lines and signs, in kilometres an hour, on the right (`core.road_rules.CANADA`), and in Québec its own, in French.
- Woods, ground and houses that go by where a road is (`LANDS`), after the Canadian Encyclopedia's forest regions: hemlock, fir
  and cedar on the Pacific coast, spruce, pine and aspen in the mountains and the north, maple and birch from the Great Lakes to
  Gaspé, spruce and fir with birch in the Maritimes. Which land is which is by rough lines of ours, and shares are estimates.

It's too wide for one plan, so it's UTM's zones 7 to 22, as the United States are. Québec's zones come first, so that a road
wholly in Québec takes one of those, and a road over its border one of the country's.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import shapely

from mapcreator.core import grass, woods
from mapcreator.core.road_rules import CANADA as RULES
from mapcreator.core.road_rules import QUEBEC as QUEBEC_RULES
from mapcreator.providers.nrcan import heights
from mapcreator.regions import borders
from mapcreator.regions.mapped import Country, Ground, region
from mapcreator.regions.usa import (EASTERN, GREEN, MOUNTAIN_GROUND, PINE_AND_FIR, PRAIRIE_GROUND, ROCKY_WOODS, UNDERWOOD, WESTERN, B, C,
                                    D, Land, P, W)

ZONES, QUEBEC_ZONES = range(7, 23), range(17, 22)  # UTM's
SOUTH, TOP = 41.6, 70.0
LAND, QUEBEC = borders.land("canada"), borders.land("quebec")

NORTHERN = replace(GREEN, rough_from_m=1000.0)
PRAIRIE_HOUSES = replace(EASTERN, walls=(("render_cream", 0.45), ("timber_white", 0.3), ("timber_ochre", 0.15), ("brick_brown", 0.1)))
ONTARIO_HOUSES = replace(EASTERN, walls=(("brick_orange", 0.4), ("brick_brown", 0.25), ("timber_white", 0.25), ("render_cream", 0.1)))
QUEBEC_HOUSES = replace(EASTERN, walls=(("timber_white", 0.45), ("brick_brown", 0.25), ("brick_orange", 0.15), ("render_cream", 0.15)),
                        flat=0.15)
MAPLES = woods.planting((D, D, D, B, C, P), (P, C))
# The first that holds a road's middle; the rest is the boreal forest's.
LANDS = {
    "coast": Land(((-125.6, 48.1), (-123.2, 48.2), (-122.8, 49.0), (-121.4, 49.0), (-121.5, 49.6), (-122.6, 50.35), (-123.5, 50.9),
                   (-126.5, 52.3), (-129.0, 55.0), (-130.2, 56.2), (-134.0, 54.6), (-132.0, 51.5), (-128.6, 49.8)),
                  woods.planting((C, C, C, C, D), (C,)), Ground(look=grass.ALPS, bushes=UNDERWOOD, rough_from_m=1650.0), WESTERN),
    # The Fraser's, the Thompson's and the Okanagan's: ponderosa pine and sagebrush
    "dry_valleys": Land(((-121.9, 50.9), (-121.0, 51.1), (-119.9, 50.9), (-119.2, 50.4), (-119.2, 49.0), (-120.0, 49.0), (-121.2, 50.0),
                         (-121.9, 50.4)), PINE_AND_FIR, MOUNTAIN_GROUND, WESTERN),
    "mountains": Land(((-121.4, 49.0), (-113.6, 49.0), (-114.0, 49.6), (-114.6, 50.9), (-115.3, 51.6), (-116.6, 53.0), (-118.5, 54.2),
                       (-121.0, 55.6), (-124.0, 57.0), (-130.2, 56.2), (-129.0, 55.0), (-126.5, 52.3), (-123.5, 50.9), (-122.6, 50.35),
                       (-121.5, 49.6)), ROCKY_WOODS, MOUNTAIN_GROUND, WESTERN),
    "north_west": Land(((-130.2, 56.2), (-124.0, 57.0), (-122.5, 60.0), (-128.0, 65.0), (-134.0, 69.5), (-141.1, 69.7), (-141.1, 59.8),
                        (-137.0, 58.6), (-133.0, 57.0)), ROCKY_WOODS, MOUNTAIN_GROUND, WESTERN),
    "prairies": Land(((-113.6, 48.9), (-95.2, 48.9), (-95.6, 50.0), (-97.0, 51.5), (-101.0, 52.5), (-106.0, 53.5), (-110.0, 54.0),
                      (-113.5, 54.2), (-114.6, 52.8), (-114.6, 50.9), (-114.0, 49.6)), woods.planting((B, B, B, W), (C,)), PRAIRIE_GROUND,
                     PRAIRIE_HOUSES),
    # Maple, birch, pine and hemlock, and oak by Lake Erie
    "ontario": Land(((-83.4, 41.6), (-78.9, 42.7), (-78.9, 43.4), (-76.4, 43.9), (-74.6, 45.0), (-74.4, 45.6), (-76.2, 45.6), (-77.5, 46.3),
                     (-79.5, 47.4), (-84.6, 47.3), (-84.8, 46.2), (-82.6, 45.3)), MAPLES, NORTHERN, ONTARIO_HOUSES),
    "st_lawrence": Land(((-74.6, 45.0), (-71.4, 45.0), (-70.3, 45.9), (-69.2, 47.4), (-66.5, 48.0), (-64.0, 48.1), (-64.0, 49.0),
                         (-66.0, 49.3), (-69.5, 48.4), (-71.5, 47.5), (-76.0, 47.2), (-79.5, 47.4), (-77.5, 46.3), (-76.2, 45.6),
                         (-74.4, 45.6)), woods.planting((D, D, B, C, C), (C, P)), NORTHERN, QUEBEC_HOUSES),
    "maritimes": Land(((-69.2, 47.4), (-66.5, 48.0), (-64.0, 48.1), (-59.5, 47.4), (-59.5, 45.4), (-66.6, 43.2), (-67.9, 45.3), (-68.3, 47.2)),
                      woods.planting((C, C, D, B), (C,)), NORTHERN, EASTERN),
}
BOREAL = Land(((-141.0, 41.6), (-141.0, 70.0), (-52.0, 70.0), (-52.0, 41.6)), woods.planting((C, C, C, B), (C,)), NORTHERN, EASTERN)
# How high the mountains' last trees stand, by latitude. British Columbia's ministry has the alpine tundra begin at 2,250 m in its
# south-east, 1,400 m in the north-east and 1,000 m in the north-west.
TREES_TO = ((49.0, 2250.0), (52.0, 2150.0), (57.0, 1400.0), (60.0, 1200.0), (66.0, 800.0))


def land(lonlat: tuple[float, float]) -> Land:
    at = shapely.Point(lonlat)
    return next((found for found in LANDS.values() if found.shape.contains(at)), BOREAL)


def _ground(lonlat: tuple[float, float]) -> Ground:
    found = land(lonlat).ground
    return replace(found, rough_from_m=float(np.interp(lonlat[1], *zip(*TREES_TO)))) if found is MOUNTAIN_GROUND else found


def _zone(zone: int, name: str, inside: shapely.Polygon, rules):
    west = 6.0 * zone - 186.0
    box = (west - 1.0, SOUTH, west + 7.0, TOP)
    return region(Country(
        key=f"{name}{zone}", name="Canada", epsg=32600 + zone, bbox=box, outline=inside.intersection(shapely.box(*box)),
        fine=heights.heights, coarse=heights.coarse, rules=rules, planting=lambda lonlat: land(lonlat).planting, ground=_ground,
        houses=lambda lonlat: land(lonlat).houses, height_datum="CGVD2013", unmapped_woods=True, rail_rise_m=0.2,
        more={"far_heights": heights.far}))


CANADA = (*(_zone(z, "qc", QUEBEC, QUEBEC_RULES) for z in QUEBEC_ZONES), *(_zone(z, "ca", LAND, RULES) for z in ZONES))
