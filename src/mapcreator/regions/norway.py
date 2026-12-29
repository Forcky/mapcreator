"""Norway, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart over the whole mainland, the mapping authority's laser survey, through Mapterhorn's tiles.
- Norwegian lines, yellow down the middle, and signs, on the right (`core.road_rules.NORWAY`).
- Spruce, pine and birch, and timber houses painted white, red and ochre. Shares are estimates.

Not Svalbard. It's all built in UTM zone 33, as the country's own maps are, so a road on the west coast comes out up to 0.4%
too long.
"""

from __future__ import annotations

from mapcreator.core import grass, woods
from mapcreator.core.houses import Houses
from mapcreator.core.road_rules import NORWAY as RULES
from mapcreator.providers.base import Attribution
from mapcreator.regions import borders
from mapcreator.regions.mapped import Country, region, survey

EPSG = 32633  # UTM zone 33N
LAND = borders.land("norway")
FELL_FROM_M = 500.0
SURVEY = Attribution(dataset="Terrengmodellar (DTM), national height model of Norway, 1 m", holder="Kartverket",
                     licence="CC BY 4.0", licence_url="https://creativecommons.org/licenses/by/4.0/")
HOUSES = Houses((("timber_white", 0.4), ("timber_red", 0.2), ("timber_ochre", 0.16), ("timber_dark", 0.14), ("harling", 0.1)),
                (("slate", 0.45), ("tiles_plain", 0.3), ("tiles_brown", 0.25)), pitch_deg=(26.0, 40.0), gabled=0.93,
                two_floors=0.7, overhang_m=0.5, chimneys=0.85, base="base_render",
                offices=(("office_render", 0.75), ("office_glass", 0.25)))

NORWAY = region(Country(
    key="no", name="Norway", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=survey("norway_1m", SURVEY), rules=RULES,
    planting=lambda lonlat: woods.NORDIC, rough_from_m=FELL_FROM_M, houses=lambda lonlat: HOUSES, height_datum="NN2000",
    look=grass.ALPS, bushes=woods.ALPINE_BUSHES))
