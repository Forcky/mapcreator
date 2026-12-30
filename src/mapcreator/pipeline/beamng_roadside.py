"""The houses along a level's side roads further out than its track's own (`core.beamng.roadside`), from the maps the track has its
own from, and drawn as those are.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely

from mapcreator.config import Settings
from mapcreator.core import buildings, canopies, combined, keep_right, over_streets
from mapcreator.core.beamng import roadside
from mapcreator.core.scene import LocalFrame, Material, Scene
from mapcreator.pipeline import mesh_stage, scenery_stage

log = logging.getLogger(__name__)

GIVE_UP_S = 45.0  # after this no more is asked for
OVERLAP = 0.2  # a building with this much of it under another is the same one, from the next square


@dataclass
class Houses:
    scene: Scene
    chosen: list[buildings.Building] = field(default_factory=list)  # in the region's own CRS

    def credits(self, region) -> list:
        """What they're from, as the track says it of its own."""
        found: dict = {}
        for b in self.chosen:
            found |= dict.fromkeys(scenery_stage._building_credits(b, region))
        return list(found)

    def listed(self, folder: Path, region) -> bool:
        """Write the list of them, where it's OpenStreetMap's put together with another's (`core.combined`)."""
        return combined.write(folder, "buildings", scenery_stage._combined_buildings(self.chosen, region), region.to_lonlat())


def houses(region, settings: Settings, frame: LocalFrame, routes: Sequence[shapely.LineString], strip: shapely.Geometry,
           clear: shapely.Geometry, height: Callable[[np.ndarray], np.ndarray], folder: Path) -> Houses:
    """The buildings beside a `strip` and none of the track's own, off what's `clear`, on ground of a `height`. The shapes given
    are in the level's axes. Pictures go in a `folder`. None at all where the maps don't answer: a level does without."""
    out, at = Houses(Scene(frame)), np.array([frame.e0, frame.n0])
    ask = region.building_records or (region.buildings and (lambda box, s: [buildings.Building(p) for p in region.buildings(box, s)]))
    if ask is None or strip.is_empty:
        return out
    line = shapely.union_all([shapely.simplify(r, 1.0) for r in routes])
    line, strip, clear = (shapely.transform(g, lambda xy: xy + at) for g in (line, strip, clear))
    everything, streets, far, began = [], [], np.zeros(0), time.monotonic()
    shapely.prepare([line, strip])
    for off, (x0, y0, x1, y1) in roadside.squares(shapely.transform(strip, lambda xy: xy - at), routes):
        if time.monotonic() - began > GIVE_UP_S or len(far) >= roadside.MOST_HOUSES and off >= np.partition(far, roadside.MOST_HOUSES - 1)[roadside.MOST_HOUSES - 1]:
            break  # there are nearer ones enough
        try:
            found = ask(box := (x0 + frame.e0, y0 + frame.n0, x1 + frame.e0, y1 + frame.n0), settings)
        except Exception as e:  # noqa: BLE001 - any source failure costs these houses, not the level
            log.warning("no more houses along the side roads (%s: %s)", type(e).__name__, e)
            break
        streets += mesh_stage.mapped_streets(region, settings, box)
        found = _new(found, everything)
        everything += found
        far = np.concatenate([far, shapely.distance(line, np.array([b.poly for b, k in zip(found, _beside(found, strip, line)) if k], dtype=object))])
    if not len(far):
        return out
    over_streets.mark(everything, streets)
    route = shapely.get_coordinates(routes[0]) + at
    chosen = buildings.select(everything, route, clear, np.inf)
    chosen = [b for b, k in zip(chosen, _beside(chosen, strip, line)) if k]
    far = shapely.distance(line, np.array([b.poly for b in chosen], dtype=object))
    out.chosen = [chosen[k] for k in np.sort(np.argsort(far, kind="stable")[:roadside.MOST_HOUSES])]
    if not out.chosen:
        return out
    meshes = buildings.building_meshes(
        out.chosen, lambda e, n: height(np.column_stack([np.ravel(e), np.ravel(n)]) - at) + frame.h0, frame, np.random.default_rng(0),
        solar=scenery_stage._solar_share(region, route), style=region.houses(route) if getattr(region, "houses", None) else None)
    names = buildings.materials_used(meshes)
    for name in names:
        keep_right.drawn(region, name, buildings.texture(name), canopies.PATCHES).save(folder / f"{name}.png")
    out.scene = Scene(frame, meshes, {n: Material(n, n, properties=buildings.MATERIAL_PROPS.get(n)) for n in names},
                      textures={n: str(folder / f"{n}.png") for n in names})
    log.info("houses along the side roads further out: %d", len(out.chosen))
    return out


def _beside(some: list[buildings.Building], strip: shapely.Geometry, line: shapely.Geometry) -> np.ndarray:
    """Which stand by the `strip` and aren't the track's own, which has all that reach as far as `reach.SCENERY_M` from its `line`."""
    polys = np.array([b.poly for b in some], dtype=object)
    return shapely.dwithin(strip, polys, roadside.HOUSES_M) & ~shapely.dwithin(line, polys, scenery_stage.scenery.BUILDING_REACH_M)


def _new(found: list[buildings.Building], had: list[buildings.Building]) -> list[buildings.Building]:
    """Those `found` in a square that weren't in the ones before it."""
    if not had or not found:
        return found
    polys, others = (np.array([b.poly for b in some], dtype=object) for some in (found, had))
    a, b = shapely.STRtree(others).query(polys, predicate="intersects")
    under = np.zeros(len(found))
    np.maximum.at(under, a, shapely.area(shapely.intersection(polys[a], others[b])) / np.maximum(shapely.area(polys[a]), 1e-6))
    return [f for f, u in zip(found, under) if u < OVERLAP]
