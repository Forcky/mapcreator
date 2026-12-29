"""The Netherlands, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart from the State's laser survey, which has its own reader (`providers.ahn`).
- Dutch lines, posts and signs, on the right (`core.road_rules.NETHERLANDS`): there are two lines down the middle of a road
  signed at 80 km/h and none on one signed at 60. Streets of brick (`core.usual_roads.UsualRoads.stones`).
- Brick houses under steep tiled roofs, pine woods on the sandy land of the Veluwe and Brabant, and alder, willow and poplar on
  the clay and peat. Which land is sand is a rough line of ours, and shares are estimates.
"""

from __future__ import annotations

import numpy as np
import shapely

from mapcreator.core import woods
from mapcreator.core.houses import Houses
from mapcreator.core.road_rules import NETHERLANDS as RULES
from mapcreator.providers.ahn import ground
from mapcreator.regions import borders
from mapcreator.regions.mapped import Country, region

EPSG = 32631  # UTM zone 31N, which the whole country fits to 0.06%
LAND = borders.land("netherlands")
# The Veluwe, Utrecht's ridge, the east and Brabant
SAND = (shapely.Polygon([(5.15, 52.2), (5.5, 52.35), (5.95, 52.5), (6.2, 53.1), (7.1, 53.0), (7.1, 51.9), (6.0, 51.93), (5.6, 51.97)]),
        shapely.Polygon([(4.25, 51.35), (4.4, 51.6), (5.3, 51.68), (6.0, 51.75), (6.3, 51.4), (6.1, 51.1), (5.5, 51.2), (4.6, 51.4)]))

HOUSES = Houses((("brick_orange", 0.5), ("brick_brown", 0.4), ("harling", 0.06), ("render_cream", 0.04)),
                (("tiles_plain", 0.55), ("tiles_brown", 0.4), ("slate", 0.05)), pitch_deg=(38.0, 50.0), gabled=0.85, flat=0.08,
                overhang_m=0.25, chimneys=0.7, two_floors=0.6, base="base_brick",
                offices=(("office_brick", 0.55), ("office_render", 0.15), ("office_glass", 0.3)))
SAND_WOODS = woods.planting(wood=(woods.P, woods.P, woods.D, woods.D, woods.B), planted=(woods.P, woods.P, woods.C))
CLAY_WOODS = woods.planting(wood=(woods.D, woods.D, woods.D, woods.D, woods.W), planted=(woods.D, woods.D, woods.P))


def sandy(lonlat: tuple[float, float]) -> bool:
    return any(land.contains(shapely.Point(lonlat)) for land in SAND)


NETHERLANDS = region(Country(
    key="nl", name="the Netherlands", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=ground.heights, coarse=ground.filled, rules=RULES,
    planting=lambda at: SAND_WOODS if sandy(at) else CLAY_WOODS, houses=lambda at: HOUSES, height_datum="NAP",
    rough_from_m=np.inf,  # farmed at any height, so none is asked for: it's slow over so much water
    more={"country": "Netherlands"}))
