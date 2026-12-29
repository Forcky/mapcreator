"""Belgium, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart or finer over the whole country, the laser surveys of Flanders with Brussels, and of Wallonia, through
  Mapterhorn's tiles.
- Belgian lines and signs, on the right (`core.road_rules.BELGIUM`).
- Brick houses under tiled roofs, and in the Ardennes grey stone, render and slate, with spruce in the woods. Which land is
  Ardennes is a rough line of ours, and shares are estimates.
"""

from __future__ import annotations

import shapely

from mapcreator.core import woods
from mapcreator.core.houses import Houses
from mapcreator.core.road_rules import BELGIUM as RULES
from mapcreator.providers.base import Attribution
from mapcreator.regions import borders
from mapcreator.regions.mapped import Country, region, survey

EPSG = 32631  # UTM zone 31N
LAND = borders.land("belgium")
# One credit for both: the tiles don't say whose survey a height is from.
SURVEY = Attribution(dataset="Digitaal Hoogtemodel Vlaanderen II, DTM, raster, 1 m, and Relief de la Wallonie, Modèle "
                             "Numérique de Terrain (MNT) 2021-2022",
                     holder="agentschap Digitaal Vlaanderen (bron: Digitaal Vlaanderen) and Service public de Wallonie (SPW)",
                     licence="Modellicentie Gratis Hergebruik v1.0 (Flanders) and CC BY 4.0 (Wallonia)",
                     licence_url="https://creativecommons.org/licenses/by/4.0/")
ARDENNES = shapely.Polygon([(4.05, 50.12), (4.6, 50.28), (5.0, 50.42), (5.55, 50.5), (5.95, 50.65), (6.45, 50.6), (6.45, 49.4),
                            (4.8, 49.4), (4.0, 49.9)])
_OFFICES = (("office_render", 0.4), ("office_brick", 0.45), ("office_glass", 0.15))
BRICK = Houses((("brick_orange", 0.42), ("brick_brown", 0.34), ("harling", 0.16), ("render_cream", 0.08)),
               (("tiles_plain", 0.5), ("tiles_brown", 0.3), ("slate", 0.2)), pitch_deg=(35.0, 46.0), gabled=0.8, flat=0.05,
               overhang_m=0.2, chimneys=0.8, offices=_OFFICES)
STONE = Houses((("stone_grey", 0.4), ("harling", 0.32), ("brick_brown", 0.16), ("render_cream", 0.12)),
               (("slate", 0.92), ("tiles_brown", 0.08)), pitch_deg=(33.0, 45.0), gabled=0.8, overhang_m=0.25, chimneys=0.8,
               offices=_OFFICES)
PLAIN_WOODS = woods.planting(wood=(woods.D, woods.D, woods.D, woods.P, woods.C), planted=(woods.P, woods.P, woods.C))
HILL_WOODS = woods.planting(wood=(woods.D, woods.D, woods.C), planted=(woods.C, woods.C, woods.C, woods.P))


def ardennes(lonlat: tuple[float, float]) -> bool:
    return ARDENNES.contains(shapely.Point(lonlat))


BELGIUM = region(Country(
    key="be", name="Belgium", epsg=EPSG, bbox=tuple(LAND.bounds), outline=LAND, fine=survey("belgium_1m", SURVEY), rules=RULES,
    planting=lambda at: HILL_WOODS if ardennes(at) else PLAIN_WOODS, houses=lambda at: STONE if ardennes(at) else BRICK,
    height_datum="TAW"))
