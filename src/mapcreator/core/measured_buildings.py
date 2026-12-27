"""Building outlines measured from the air, with their real heights, as `core.buildings.Building`s.

A state's laser survey gives each roof an outline, the height of its eaves and of its highest point above the ground,
and often nothing of what the building is. OpenStreetMap knows what many are, and how many storeys some have, but
misses most sheds and country houses (round Samford, Queensland, 782 buildings against the survey's 3,765, Dec 2026).
So the two are put together, `combine`:

- **A measured outline is the building**, at its measured height. It takes its kind, levels and roof shape from the
  OSM building over it, as theLIST's footprints do (`buildings.join_osm`), never OSM's height: the survey has that.
- **An outline over several OSM buildings** (the survey draws one outline round buildings that touch, so a terrace or
  half a city block is one) gives way to them where they fill most of it: each keeps the outline's measured eaves.
- **A tower.** The eaves' height is the mean round the outline, so a tower on a podium, or one whose edge the survey
  blurred, has its eaves far under its top, further than any roof rises (`_gap`). OSM says which part is the tower and
  how tall; its height is held to the measured top. With nothing from OSM, a tall outline is drawn half way between
  the two, and a low one at its eaves: there the "top" is most often a crane, a mast or a neighbour's edge.
- **An OSM building no outline touches is kept** as it was: built since the survey, hidden under trees, or outside the
  surveyed area.

Where the kind is still unknown it's read from the size, the height and the pitch (`buildings.measured_kind`): the
survey sees garages, garden sheds and farm sheds, which the footprint alone would have drawn as small houses or shops.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import shapely
from shapely import STRtree

from mapcreator.core import buildings as bc
from mapcreator.core.buildings import Building

MIN_EAVE_M = 1.8  # under this an outline is a tank, a hedge or a slab, not something with walls
MAX_HEIGHT_M = 330.0
MIN_SHARE = 0.5  # as `buildings.join_osm`: an OSM building is over an outline when they share half of either
SPLIT_SHARE = 0.6  # OSM buildings filling this much of an outline stand in its place
SPLIT_MIN_M2 = 40.0  # a shed inside a house's outline doesn't split it
TOWER_FILL = 0.6  # an OSM building over this much of an outline is the outline, else a tower standing on it
GAP_M = 8.0  # a roof rises no further than this above its eaves...
GAP_SLOPE = np.tan(np.radians(42.0))  # ...nor steeper than this
TALL_EAVE_M = 10.0
LEVEL_M = 3.4  # a tower's storeys, floor to floor, where OSM gives levels and no height


def building(poly: shapely.Polygon, eave: float, top: float, source: str = "", kind: str = "unknown") -> Building | None:
    """One measured building, from its eaves' and highest point's heights above the ground; None where they aren't a
    building's."""
    if not (np.isfinite(eave) and np.isfinite(top)) or eave < MIN_EAVE_M or top > MAX_HEIGHT_M:
        return None
    return Building(poly, kind, height=float(max(top, eave)), eave=float(eave), source=source)


def _gap(b: Building) -> bool:
    """The top is further above the eaves than a roof rises: a tower on a podium, or something standing on the roof."""
    rise = b.height - b.eave
    return rise > GAP_M and rise > GAP_SLOPE * bc._width(b.poly) / 2


def _osm_height(tags: dict) -> float | None:
    b = Building(shapely.Polygon())
    bc._take_osm(b, tags)
    return b.height if b.height is not None else b.levels * LEVEL_M if b.levels is not None else None


def combine(measured: list[Building], osm: list[tuple[shapely.Polygon, dict]]) -> list[Building]:
    """The measured buildings and OSM's (footprints with their tags, in the same CRS) as one list, each building once
    (module notes)."""
    osm = [(p, t) for p, t in osm if not p.is_empty and p.area > 0]
    if not measured:
        return [bc.from_osm_tags(p, t) for p, t in osm]
    polys = np.array([b.poly for b in measured], dtype=object)
    over: dict[int, list[tuple[int, float]]] = {}  # outline -> the OSM buildings on it, with the ground they share
    touched = np.zeros(len(osm), bool)
    if osm:
        theirs = np.array([p for p, _ in osm], dtype=object)
        theirs = np.where(shapely.is_valid(theirs), theirs, shapely.make_valid(theirs))
        i, j = STRtree(theirs).query(polys, predicate="intersects")
        shared = shapely.area(shapely.intersection(polys[i], theirs[j]))
        size = shapely.area(theirs)
        touched[j[shared > 0.1 * size[j]]] = True
        for a, k, area in zip(i.tolist(), j.tolist(), shared.tolist()):
            if area >= MIN_SHARE * min(measured[a].poly.area, size[k]):
                over.setdefault(a, []).append((k, area))
    out: list[Building] = []
    for a, b in enumerate(measured):
        out += _one(b, [(osm[k][0], osm[k][1], area) for k, area in over.get(a, ())])
    out += [bc.from_osm_tags(p, t) for (p, t), on in zip(osm, touched) if not on]
    return out


def fill(there: list[Building], outlines: list[Building]) -> list[Building]:
    """`there` and those of the `outlines` that touch none of them: outlines traced by machine from pictures, which know
    less than a survey or a mapper and stand only where neither has a building."""
    if not there or not outlines:
        return [*there, *outlines]
    taken = np.zeros(len(outlines), bool)
    taken[STRtree([b.poly for b in there]).query([b.poly for b in outlines], predicate="intersects")[0]] = True
    return [*there, *(b for b, on in zip(outlines, taken) if not on)]


def _one(b: Building, osm: list) -> list[Building]:
    """What one outline is drawn as, given the OSM buildings over it: [(footprint, tags, ground shared), ...]."""
    area = b.poly.area
    gap = _gap(b)
    several = [(p, t, s) for p, t, s in osm if p.area >= SPLIT_MIN_M2 and s >= MIN_SHARE * p.area]
    if len(several) > 1 and sum(s for *_, s in several) >= SPLIT_SHARE * area:
        out = []
        for p, t, _ in several:
            part = bc.from_osm_tags(p, t)
            said = _osm_height(t)
            # The outline's one eaves' height is all of theirs, unless OSM says one stands well above or below it.
            tall = said is not None and (gap or said < 0.6 * b.eave)
            # OSM's outline, whatever else it says.
            out.append(replace(part, height=min(said, b.height), eave=None, source=b.source, osm=True) if tall else
                       replace(part, height=min(b.height, b.eave + GAP_M) if gap else b.height, eave=b.eave,
                               source=b.source, osm=True))
        return out
    main = max(osm, key=lambda o: o[2], default=None)
    if main is not None:
        named = bc.from_osm_tags(main[0], main[1])
        b = replace(b, kind=named.kind if b.kind == "unknown" else b.kind, levels=named.levels, roof=named.roof,
                    osm=named.osm or named.kind != "unknown")
    if not gap:
        return [b]
    towers = [(p, t, h) for p, t, _ in osm if (h := _osm_height(t)) is not None]
    if main is not None and main[2] >= TOWER_FILL * area and (said := _osm_height(main[1])) is not None:
        return [replace(b, eave=max(b.eave, min(said, b.height)), height=max(b.eave, min(said, b.height)), roof="flat")]
    if towers:
        podium = replace(b, height=b.eave, levels=None, roof="flat")
        return [podium] + [replace(bc.from_osm_tags(p, t), height=min(h, b.height), source=b.source)
                           for p, t, h in towers if min(h, b.height) > b.eave + 4.0]
    eave = (b.eave + b.height) / 2 if b.eave >= TALL_EAVE_M else b.eave
    return [replace(b, eave=eave, height=eave + (0.0 if b.eave >= TALL_EAVE_M else 1.5), levels=None)]
