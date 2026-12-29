"""Switzerland, with Liechtenstein, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it, and `regions.alps` what it shares with the countries beside it. Its own:
- Heights half a metre apart over all of both countries, swisstopo's swissALTI3D, through Mapterhorn's tiles.
- Swiss lines, posts and signs, on the right (`core.road_rules.SWITZERLAND`).
"""

from __future__ import annotations

from mapcreator.config import Settings
from mapcreator.core import grass, woods
from mapcreator.core.road_rules import SWITZERLAND as RULES
from mapcreator.providers.base import Attribution
from mapcreator.providers.mapterhorn import Mapterhorn
from mapcreator.regions import alps, borders
from mapcreator.regions.mapped import Country, region

EPSG = 32632  # UTM zone 32N
LAND = borders.land("switzerland")
SURVEY = Attribution(dataset="swissALTI3D, ©swisstopo", holder="Federal Office of Topography swisstopo",
                     licence="free geodata of swisstopo: any use, with its source named",
                     licence_url="https://www.swisstopo.admin.ch/ogd-conditions")


def _fine(settings: Settings, epsg: int | str) -> list:
    return [Mapterhorn(settings.cache_dir, epsg, name="switzerland_0.5m", zoom=16, credit=SURVEY,
                       user_agent=settings.user_agent)]


SWITZERLAND = region(Country(
    key="ch", name="Switzerland and Liechtenstein", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=_fine, rules=RULES,
    planting=alps.planting, rough_from_m=alps.MEADOW_FROM_M, houses=alps.swiss_houses, height_datum="LN02", look=grass.ALPS,
    bushes=woods.ALPINE_BUSHES))
