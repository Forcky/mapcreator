"""Sweden with Gotland, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart from Lantmäteriet's laser survey, over the whole country, through Mapterhorn's tiles. They're read at zoom 15,
  0.9 to 1.4 m apart here, for the tiles have nothing finer north of the 64th parallel.
- Swedish lines, posts and signs, on the right (`core.road_rules.SWEDEN`).
- Spruce, pine and birch, with open fell from `FELL_FROM_M` up in the north; oak, beech and brick houses in the far south; red, ochre and
  white timber houses in the rest. Shares are estimates.

It's built in UTM zone 33, as its own maps are. A road in the far north-east comes out 0.16% too long.
"""

from __future__ import annotations

import shapely

from mapcreator.core import grass, woods
from mapcreator.core.houses import Houses
from mapcreator.core.road_rules import SWEDEN as RULES
from mapcreator.providers.base import Attribution
from mapcreator.regions import borders
from mapcreator.regions.mapped import Country, region, survey

EPSG = 32633  # UTM zone 33N
GOTLAND = shapely.box(17.9, 56.85, 19.45, 58.45)
LAND = shapely.union_all([borders.land("sweden"), GOTLAND])
FELL_FROM_M = 650.0  # the birches stop at 500 m by the Torneträsk and at 900 in Jämtland
SOUTH_TO = 56.4  # degrees north
# Mapterhorn has it as CC0; Lantmäteriet's own terms for these data say CC BY 4.0, which this follows.
SURVEY = Attribution(dataset="Markhöjdmodell Nedladdning, 1 m", holder="©Lantmäteriet", licence="CC BY 4.0",
                     licence_url="https://creativecommons.org/licenses/by/4.0/", note="The heights were adapted.")

_OFFICES = (("office_render", 0.6), ("office_brick", 0.2), ("office_glass", 0.2))
TIMBER = Houses((("timber_red", 0.42), ("timber_ochre", 0.18), ("timber_white", 0.18), ("harling", 0.12), ("brick_brown", 0.1)),
                (("tiles_plain", 0.6), ("tiles_brown", 0.2), ("slate", 0.2)), pitch_deg=(25.0, 42.0), gabled=0.93, two_floors=0.6,
                overhang_m=0.45, chimneys=0.85, base="base_render", offices=_OFFICES)
BRICK = Houses((("brick_orange", 0.4), ("harling", 0.35), ("timber_red", 0.1), ("render_cream", 0.1), ("half_timbered", 0.05)),
               (("tiles_plain", 0.65), ("tiles_brown", 0.2), ("slate", 0.15)), pitch_deg=(35.0, 47.0), gabled=0.93, two_floors=0.4,
               overhang_m=0.3, chimneys=0.85, base="base_render", offices=_OFFICES)
SOUTHERN_WOODS = woods.planting(wood=(woods.D, woods.D, woods.D, woods.C), planted=(woods.C, woods.C, woods.P))

SWEDEN = region(Country(
    key="se", name="Sweden", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=survey("sweden_1m", SURVEY, zoom=15), rules=RULES,
    planting=lambda lonlat: SOUTHERN_WOODS if lonlat[1] < SOUTH_TO else woods.NORDIC, rough_from_m=FELL_FROM_M,
    houses=lambda lonlat: BRICK if lonlat[1] < SOUTH_TO else TIMBER, height_datum="RH 2000", look=grass.ALPS,
    bushes=woods.ALPINE_BUSHES))
