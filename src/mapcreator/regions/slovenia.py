"""Slovenia, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it, and `regions.alps` what it shares with the countries beside it. Its own:
- Heights 1 m apart over the whole country, the Slovenian Environment Agency's laser survey, through Mapterhorn's tiles.
- Slovenian lines and signs, on the right (`core.road_rules.SLOVENIA`).
"""

from __future__ import annotations

from mapcreator.config import Settings
from mapcreator.core import grass, woods
from mapcreator.core.road_rules import SLOVENIA as RULES
from mapcreator.providers.base import Attribution
from mapcreator.providers.mapterhorn import Mapterhorn
from mapcreator.regions import alps, borders
from mapcreator.regions.mapped import Country, region

EPSG = 32633  # UTM zone 33N
LAND = borders.land("slovenia")
SURVEY = Attribution(dataset="DMR, digital terrain model of Slovenia, 1 m (laser survey)",
                     holder="Slovenian Environment Agency (ARSO)", licence="CC BY 4.0",
                     licence_url="https://creativecommons.org/licenses/by/4.0/")


def _fine(settings: Settings, epsg: int | str) -> list:
    return [Mapterhorn(settings.cache_dir, epsg, name="slovenia_1m", zoom=16, credit=SURVEY,
                       user_agent=settings.user_agent)]


SLOVENIA = region(Country(
    key="si", name="Slovenia", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=_fine, rules=RULES,
    planting=alps.planting, rough_from_m=alps.MEADOW_FROM_M, houses=alps.houses, height_datum="SVS", look=grass.ALPS,
    bushes=woods.ALPINE_BUSHES))
