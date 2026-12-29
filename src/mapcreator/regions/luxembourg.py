"""Luxembourg, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights half a metre apart over the whole country, its land registry's laser survey of 2019, through Mapterhorn's tiles.
- Lines and signs on the right (`core.road_rules.LUXEMBOURG`), some of them guesses.
- Rendered houses under slate, and oak, beech and spruce as in the Ardennes. Shares are estimates.
"""

from __future__ import annotations

from mapcreator.core.houses import Houses
from mapcreator.core.road_rules import LUXEMBOURG as RULES
from mapcreator.providers.base import Attribution
from mapcreator.regions import borders
from mapcreator.regions.belgium import HILL_WOODS
from mapcreator.regions.mapped import Country, region, survey

EPSG = 32632  # UTM zone 32N
LAND = borders.land("luxembourg")
SURVEY = Attribution(dataset="LiDAR 2019, modèle numérique de terrain (MNT)",
                     holder="Administration du cadastre et de la topographie, Luxembourg", licence="CC0 1.0",
                     licence_url="https://creativecommons.org/publicdomain/zero/1.0/")
HOUSES = Houses((("harling", 0.5), ("render_cream", 0.4), ("stone_buff", 0.1)), (("slate", 0.9), ("tiles_brown", 0.1)),
                pitch_deg=(34.0, 46.0), gabled=0.8, flat=0.05, overhang_m=0.3, chimneys=0.75, base="base_render",
                offices=(("office_render", 0.7), ("office_glass", 0.3)))

LUXEMBOURG = region(Country(
    key="lu", name="Luxembourg", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=survey("luxembourg_0.5m", SURVEY),
    rules=RULES, planting=lambda lonlat: HILL_WOODS, houses=lambda lonlat: HOUSES, height_datum="NG95"))
