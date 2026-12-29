"""Denmark with Bornholm, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights 0.4 m apart from the State's laser survey, through Mapterhorn's tiles, but for a strip along the German border with Tønder
  in it, which isn't offered (`GAPS`).
- Danish lines, posts and signs, on the right (`core.road_rules.DENMARK`).
- Brick houses under tiled roofs, beech and spruce woods, and heath in the west. Shares are estimates.

It's built in UTM zone 32. Bornholm, in the next one, comes out 0.13% too long.
"""

from __future__ import annotations

import shapely

from mapcreator.core import woods
from mapcreator.core.houses import Houses
from mapcreator.core.road_rules import DENMARK as RULES
from mapcreator.providers.base import Attribution
from mapcreator.regions import borders
from mapcreator.regions.mapped import Country, region, survey

EPSG = 32632  # UTM zone 32N
GAPS = borders.gaps("denmark")
BORNHOLM = shapely.box(14.6, 54.95, 15.25, 55.35)
LAND = shapely.union_all([borders.land("denmark"), BORNHOLM]).difference(GAPS)
SURVEY = Attribution(dataset="Danmarks Højdemodel, Terræn, 0.4 m (fetched 2025)", holder="Indeholder data fra Klimadatastyrelsen",
                     licence="CC BY 4.0", licence_url="https://creativecommons.org/licenses/by/4.0/", note="The heights were adapted.")

HOUSES = Houses((("brick_orange", 0.4), ("brick_brown", 0.15), ("harling", 0.33), ("render_cream", 0.07), ("half_timbered", 0.05)),
                (("tiles_plain", 0.5), ("tiles_brown", 0.15), ("slate", 0.35)), pitch_deg=(35.0, 47.0), gabled=0.92, flat=0.08,
                overhang_m=0.35, chimneys=0.8, two_floors=0.35, base="base_brick",
                offices=(("office_brick", 0.5), ("office_render", 0.3), ("office_glass", 0.2)))
WOODS = woods.planting(wood=(woods.D, woods.D, woods.D, woods.C), planted=(woods.C, woods.C, woods.C, woods.P))

DENMARK = region(Country(
    key="dk", name="Denmark", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=survey("denmark_1m", SURVEY, gaps=GAPS), rules=RULES,
    planting=lambda lonlat: WOODS, houses=lambda lonlat: HOUSES, height_datum="DVR90"))
