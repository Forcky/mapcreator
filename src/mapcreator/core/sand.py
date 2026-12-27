"""Beaches, golf bunkers and other bare sand beside the road, where they're mapped.

The vegetation maps are too coarse for a beach: beside most of the Great Ocean Road's it was heath or paddock down to the
water. What's mapped is drawn as sand (`grass.SAND`), its edge a sharp line like a sports ground's (`core.paved.Roofs`), with
no grass on it. No made-up tree stands on a beach or in a bunker; on wider sand one may, as the river red gums do in the dry
rivers of the inland. In red country (`grass.ARID`) only the beaches are drawn: the map's own ground there is red sand
already, and pale sand would be the wrong one.

Only the look: a car drives on it as on the grass it replaces."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import shapely

from mapcreator.core import reach

LEAST_M2 = 30.0  # smaller than this is too small to see from the road
SIMPLE_M = 0.5  # an outline's corners closer to its line than this are left out
BUNKER_M2 = 2000.0  # a golf bunker, or a playground's sand: no tree grows in a patch up to this size


@dataclass(frozen=True)
class Sand:
    shape: shapely.Geometry
    beach: bool = False

    @property
    def treeless(self) -> bool:
        return self.beach or self.shape.area <= BUNKER_M2


def settled(found: Iterable[Sand], xy: np.ndarray) -> list[Sand]:
    """What's drawn of the sand `found` round the route: the ground's own width of it, as far as anything stands on it."""
    near = shapely.LineString(xy).buffer(reach.TERRAIN_M, quad_segs=4)
    out = []
    for s in found:
        shape = s.shape if shapely.is_valid(s.shape) else shapely.make_valid(s.shape)
        shape = shapely.simplify(shapely.intersection(shape, near), SIMPLE_M)
        shape = shapely.union_all([p for p in shapely.get_parts(shape) if p.geom_type == "Polygon" and p.area >= LEAST_M2])
        if not shape.is_empty:
            out.append(Sand(shape, s.beach))
    return out
