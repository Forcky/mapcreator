"""Austria, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it, and `regions.alps` what it shares with the countries beside it. Its own:
- Heights 1 m apart over the whole country, through Mapterhorn's tiles: the national mapping office's laser survey, and the
  states' own in Carinthia, Salzburg, Upper Austria and Burgenland, which lie within 0.6 m of it.
- Austrian lines, posts and signs, on the right (`core.road_rules.AUSTRIA`).

It's all built in UTM zone 33, though its west is in 32: a road at the Swiss border comes out 0.17% too long.
"""

from __future__ import annotations

from mapcreator.config import Settings
from mapcreator.core import grass, woods
from mapcreator.core.road_rules import AUSTRIA as RULES
from mapcreator.providers.base import Attribution
from mapcreator.providers.mapterhorn import Mapterhorn
from mapcreator.regions import alps, borders
from mapcreator.regions.mapped import Country, region

EPSG = 32633  # UTM zone 33N
LAND = borders.land("austria")
# One credit for all of them: the tiles don't say whose survey a height is from.
SURVEY = Attribution(dataset="Digital terrain models of Austria, 1 m (ALS-DGM), and of its states",
                     holder="BEV - Bundesamt für Eich- und Vermessungswesen; Land Kärnten, Land Salzburg, "
                            "Land Oberösterreich and Land Burgenland (data.gv.at)", licence="CC BY 4.0",
                     licence_url="https://creativecommons.org/licenses/by/4.0/")


def _fine(settings: Settings, epsg: int | str) -> list:
    return [Mapterhorn(settings.cache_dir, epsg, name="austria_1m", zoom=16, credit=SURVEY,
                       user_agent=settings.user_agent)]


AUSTRIA = region(Country(
    key="at", name="Austria", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=_fine, rules=RULES,
    planting=alps.planting, rough_from_m=alps.MEADOW_FROM_M, houses=alps.houses, height_datum="MGH", look=grass.ALPS,
    bushes=woods.ALPINE_BUSHES))
