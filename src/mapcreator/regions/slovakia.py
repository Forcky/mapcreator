"""Slovakia, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart over the whole country, the mapping authority's laser survey, through Mapterhorn's tiles.
- Slovak lines and signs, on the right (`core.road_rules.SLOVAKIA`).
- Spruce and beech in the mountains, oak and beech round them, rendered houses under tiled roofs. `MOUNTAINS` is a rough line of
  ours, and shares are estimates.
"""

from __future__ import annotations

import shapely

from mapcreator.core import grass, woods
from mapcreator.core.houses import Houses
from mapcreator.core.road_rules import SLOVAKIA as RULES
from mapcreator.providers.base import Attribution
from mapcreator.regions import borders
from mapcreator.regions.mapped import Country, region, survey

EPSG = 32634  # UTM zone 34N
LAND = borders.land("slovakia")
SURVEY = Attribution(dataset="DMR 5.0, digital terrain model of Slovakia, 1 m (laser survey)", holder="ÚGKK SR",
                     licence="CC BY 4.0", licence_url="https://creativecommons.org/licenses/by/4.0/")
MOUNTAINS = shapely.Polygon([(18.3, 49.7), (18.55, 48.95), (18.7, 48.65), (19.2, 48.55), (20.2, 48.7), (20.75, 48.75), (20.9, 49.0),
                             (20.7, 49.5)])
HOUSES = Houses((("harling", 0.45), ("render_cream", 0.43), ("brick_orange", 0.07), ("timber_dark", 0.05)),
                (("tiles_plain", 0.5), ("tiles_brown", 0.4), ("slate", 0.1)), pitch_deg=(32.0, 45.0), gabled=0.75, flat=0.12,
                overhang_m=0.45, chimneys=0.8, base="base_render", offices=(("office_render", 0.85), ("office_glass", 0.15)))


def mountains(lonlat: tuple[float, float]) -> bool:
    return MOUNTAINS.contains(shapely.Point(lonlat))


SLOVAKIA = region(Country(
    key="sk", name="Slovakia", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=survey("slovakia_1m", SURVEY), rules=RULES,
    planting=lambda at: woods.ALPINE if mountains(at) else woods.planting((woods.D, woods.D, woods.D, woods.C)),
    rough_from_m=1300.0, houses=lambda lonlat: HOUSES, height_datum="Bpv", look=grass.ALPS, bushes=woods.ALPINE_BUSHES))
