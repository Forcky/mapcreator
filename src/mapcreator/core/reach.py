"""How far the world reaches either side of the road, from the centreline: one set, so the stages agree.

- **Scenery** (`SCENERY_M`): trees and buildings stand within it.
- **Terrain** (`TERRAIN_M`): the ground mesh reaches `TERRAIN_MARGIN_M` further, so no tree or house at the scenery's edge
  stands at the edge of the track's own ground. The coarse far ground carries on from there (`core.far_ground`).
- **Power** (`POWER_M`): power-line supports stand anywhere on the terrain, their whole base within
  `POWER_MARGIN_M` of its edge. Towers are tall, few and cheap to draw, so they reach past the trees (the
  maintainer's decision, 4 Nov 2026).
- **Ground** (`GROUND_M`): the ground's classes are read 10 m past the terrain. The vegetation maps behind the trees
  (out to `SCENERY_M` and 10 m) are read once a build, out to here, and the trees take their part of that read
  (`providers.corridor_memo`).
- **DEM** (`DEM_M`): elevation tiles are read `DEM_MARGIN_M` beyond the terrain, so every terrain point is sampled
  inside them.

With 600 m of scenery, the terrain stays at 700 m, power at 695 m and the DEM at 800 m, where #34 put them.
"""

from __future__ import annotations

import shapely

SCENERY_M = 600.0
TERRAIN_MARGIN_M = 100.0
POWER_MARGIN_M = 5.0
DEM_MARGIN_M = 100.0
TERRAIN_M = SCENERY_M + TERRAIN_MARGIN_M
POWER_M = TERRAIN_M - POWER_MARGIN_M
DEM_M = TERRAIN_M + DEM_MARGIN_M
GROUND_M = TERRAIN_M + 10.0


class Box(tuple):
    """A box (min x, min y, max x, max y) round a road, and the road's `line`. A long road's box is mostly ground far from
    it, which a source that reads a square at a time can leave out."""

    line: shapely.LineString


def scenery_box(centre_xy) -> Box:
    """The box round everything within SCENERY_M of a centreline: the one every stage asks for buildings in, so that one
    read serves them all."""
    line = shapely.LineString(centre_xy)
    box = Box(line.buffer(SCENERY_M).bounds)
    box.line = line
    return box
