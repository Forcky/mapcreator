"""Britain: England, Wales and Scotland, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart from the three nations' laser surveys (`providers.britain.heights`), all of England and Wales and
  what has been flown of Scotland, over Copernicus's 30 m.
- Trees one by one where Scotland's surveys show them (`providers.britain.scotland.Canopy`); elsewhere ESA WorldCover's.
- Miles an hour, round signs, white chevrons on black and no marker posts (`core.road_rules.BRITAIN`).
- Broadleaved woods and hedgerow trees, spruce plantations, moor above 300 m (`core.woods`).

Not Northern Ireland: its heights are open too, but in no set of tiles this can read.
"""

from __future__ import annotations

from mapcreator.config import Settings
from mapcreator.core import woods
from mapcreator.core.road_rules import BRITAIN as RULES
from mapcreator.providers.britain import grid, heights, scotland
from mapcreator.regions.mapped import Country, region

BBOX = (-8.75, 49.8, 1.85, 60.95)


def _fine(settings: Settings) -> list:
    return [heights.ground(settings.cache_dir, settings.user_agent)]


def _canopy(settings: Settings):
    return scotland.Canopy(settings.cache_dir, grid.EPSG, user_agent=settings.user_agent)


BRITAIN = region(Country(
    key="gb", name="Britain", epsg=grid.EPSG, bbox=BBOX, fine=_fine, credits=(heights.ENGLAND,), rules=RULES,
    planting=woods.planting(wood=(woods.D, woods.D, woods.D, woods.D, woods.D, woods.C)), rough_from_m=300.0,
    canopy=_canopy, rail_rise_m=0.915, height_datum="ODN"))
