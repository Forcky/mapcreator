"""Estonia, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart from the State's laser survey, over the whole country, through Mapterhorn's tiles.
- Estonian lines, posts and signs, on the right (`core.road_rules.ESTONIA`). Many of its lesser roads are gravel.
- Pine, spruce and birch, and painted timber and rendered houses. Shares are estimates.
"""

from __future__ import annotations

from mapcreator.core import woods
from mapcreator.core.houses import Houses
from mapcreator.core.road_rules import ESTONIA as RULES
from mapcreator.providers.base import Attribution
from mapcreator.regions import borders
from mapcreator.regions.mapped import Country, region, survey

EPSG = 32635  # UTM zone 35N
LAND = borders.land("estonia")
SURVEY = Attribution(dataset="Elevation data 2021-2024, 1 m", holder="Republic of Estonia Land and Spatial Development Board",
                     licence="Open data licence of the Land and Spatial Development Board (1 January 2025)",
                     licence_url="https://geoportaal.maaruum.ee/opendata-licence", note="The heights were adapted.")
HOUSES = Houses((("timber_ochre", 0.2), ("timber_white", 0.12), ("timber_dark", 0.18), ("harling", 0.3), ("render_cream", 0.1),
                 ("brick_brown", 0.1)),
                (("slate", 0.55), ("tiles_brown", 0.25), ("tiles_plain", 0.2)), pitch_deg=(32.0, 46.0), gabled=0.92, flat=0.06,
                two_floors=0.45, overhang_m=0.4, chimneys=0.9, base="base_render",
                offices=(("office_render", 0.7), ("office_glass", 0.2), ("office_brick", 0.1)))

ESTONIA = region(Country(
    key="ee", name="Estonia", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=survey("estonia_1m", SURVEY), rules=RULES,
    planting=lambda lonlat: woods.NORDIC, houses=lambda lonlat: HOUSES, height_datum="EH2000"))
