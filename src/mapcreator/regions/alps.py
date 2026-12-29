"""What the countries of the Alps share: which of their land is mountain, and how it's planted and built on there.

`HIGH` is a rough line of ours round the mountains, by eye. Inside it the woods are spruce and larch, the houses mostly
chalets under low roofs that stand far out, and open land no map says anything of is alpine meadow from `MEADOW_FROM_M` up;
outside it, the plateau and the hills north and east have mixed woods and rendered houses under steep tiled roofs. Shares
are estimates.
"""

from __future__ import annotations

import shapely

from mapcreator.core import woods
from mapcreator.core.houses import Houses
from mapcreator.core.lcdb import Planting

MEADOW_FROM_M = 1800.0
HIGH = shapely.Polygon([
    (6.75, 45.8), (6.85, 46.4), (7.35, 46.68), (8.15, 46.85), (8.6, 47.08), (9.4, 47.3), (9.75, 47.5), (11.0, 47.65),
    (13.0, 47.88), (14.5, 47.95), (15.9, 47.82), (15.95, 47.35), (15.1, 46.75), (14.95, 46.3), (14.3, 46.2), (13.95, 46.1),
    (13.3, 46.1), (12.0, 46.3), (10.3, 46.1), (9.2, 46.0), (8.3, 46.0), (7.9, 45.8)])
_OFFICES = (("office_render", 0.75), ("office_glass", 0.2), ("office_sandstone", 0.05))
_LOW = {"pitch_deg": (19.0, 27.0), "gabled": 0.95, "overhang_m": 0.9, "chimneys": 0.7, "offices": _OFFICES, "base": "base_render"}
# Dark timber, or timber over a rendered street storey, and render: the first is commoner in Switzerland.
CHALETS = Houses((("timber_dark/harling", 0.3), ("timber_dark", 0.12), ("harling", 0.35), ("render_cream", 0.23)),
                 (("tiles_brown", 0.5), ("slate", 0.3), ("stone_slate", 0.2)), **_LOW)
FARMHOUSES = Houses((("timber_dark/harling", 0.25), ("harling", 0.45), ("render_cream", 0.3)),
                    (("tiles_brown", 0.6), ("slate", 0.25), ("tiles_plain", 0.15)), **_LOW)
RENDERED = Houses((("harling", 0.6), ("render_cream", 0.4)), (("tiles_plain", 0.55), ("tiles_brown", 0.45)),
                  pitch_deg=(32.0, 44.0), gabled=0.7, flat=0.12, overhang_m=0.6, chimneys=0.75, offices=_OFFICES,
                  base="base_render")


def high(lonlat: tuple[float, float]) -> bool:
    return HIGH.contains(shapely.Point(lonlat))


def planting(lonlat: tuple[float, float]) -> Planting:
    return woods.ALPINE if high(lonlat) else woods.FORELAND


def houses(lonlat: tuple[float, float]) -> Houses:
    return FARMHOUSES if high(lonlat) else RENDERED


def swiss_houses(lonlat: tuple[float, float]) -> Houses:
    return CHALETS if high(lonlat) else RENDERED
