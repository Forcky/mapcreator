"""The streets, driveways and tracks beside the road, drawn on the ground.

A side road is built for its first metres only (`core.stubs`), and a driveway not at all, so past its closure a side
street turned into grass and every house, farm, petrol station and car park stood in a paddock. Now the ground under
every way mapped within REACH_M of the road takes a class of its own (`core.grass`: `street`, asphalt, or `gravel`), and
the ground's triangles are cut along its edges (`core.paved.Roofs`, `mesh.cut_along`). It's only the look of the ground:
no kerbs or lines, it lies on the land as the height data has it, and it drives like the grass it replaces. A side road
is closed anyway.

**Sealed or not**, where OSM doesn't say: a public road and an alley are sealed, and a track isn't. A driveway or
another service road is where roofs cover ROOFED (by kind) or more of the ground within NEAR_M of its middle, or where
it runs into other sealed ground (a car park's or a petrol station's). Of the 10,800 driveways with a surface mapped in
central Victoria (Dec 2026) that rule gets 72% right: 58% are sealed at 8 to 12% roofed, 90% at 20% or more, and 30 to
41% below 6%. Of the 19,200 other service roads 65% are sealed at 2 to 4% and 94% at 20% or more; below 2% still 60%,
but those are left unsealed by choice: asphalt across a paddock looks worse where it's wrong than gravel does.

A width that isn't mapped is the class's own, as a side road's is (`section.width_from_tags`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

SEALED, BARE = "sealed", "bare"
DRIVEWAY, SERVICE, TRACK, ROAD = "driveway", "service", "track", "road"

REACH_M = 150.0
OWN_M = 6.0  # a way this near the route's line, running along it, is the route's own
ALONG_DEG = 35.0
PAST_M = 0.5
STEP_M = 4.0
LEAST_M = 3.0
NEAR_M = 100.0
ROOFED = {"driveway": 0.08, "service": 0.02}
JOINS_M = 3.0  # a car park this near a way is one it runs into


@dataclass(frozen=True)
class Street:
    line: shapely.LineString
    width_m: float
    kind: str  # ROAD, SERVICE, DRIVEWAY or TRACK
    ground: str = ""  # SEALED or BARE; "" where the map doesn't say


def settled(street: Street, roofs: tuple[cKDTree, np.ndarray] | None = None, sealed: shapely.STRtree | None = None) -> str:
    """A street's ground: as mapped, or worked out from what it is, the buildings about it (`roofs`: their middles and areas)
    and the other `sealed` ground it runs into."""
    if street.ground or street.kind in (ROAD, TRACK):
        return street.ground or (SEALED if street.kind == ROAD else BARE)
    if sealed is not None and len(sealed.query(street.line, "dwithin", distance=JOINS_M)):
        return SEALED
    if roofs is None:
        return BARE
    middle = street.line.interpolate(0.5, normalized=True)
    cover = roofs[1][roofs[0].query_ball_point((middle.x, middle.y), NEAR_M)].sum() / (np.pi * NEAR_M ** 2)
    return SEALED if cover >= ROOFED[street.kind] else BARE


def beside(line: shapely.LineString, route: cKDTree, heading: np.ndarray) -> list[shapely.LineString]:
    """The parts of a way that are within REACH_M of the route and aren't the route itself, or a part of it mapped as a way
    of its own; the road's own way past the route's ends is one. `route`: the route's points; `heading`: the way it runs at
    each, a unit vector."""
    c = shapely.get_coordinates(shapely.segmentize(line, STEP_M))
    if len(c) < 2:
        return []
    middle, d = (c[1:] + c[:-1]) / 2, np.diff(c, axis=0)
    length = np.hypot(*d.T)
    away, at = route.query(middle, distance_upper_bound=REACH_M)
    near = np.isfinite(away)
    at = np.where(near, at, 0)
    along = np.abs((d * heading[at]).sum(axis=1)) > np.cos(np.radians(ALONG_DEG)) * np.maximum(length, 1e-9)
    past = ((middle - route.data[at]) * heading[at]).sum(axis=1)
    past = np.where(at == 0, -past, np.where(at == route.n - 1, past, 0.0)) > PAST_M
    keep = near & ~(along & (away < OWN_M) & ~past)
    edges = np.flatnonzero(np.diff(np.r_[False, keep, False].astype(int)))
    parts = [shapely.LineString(c[a:b + 1]) for a, b in zip(edges[::2], edges[1::2])]
    return [p for p in parts if p.length >= LEAST_M]


def grounds(streets: list[Street], centre_xy: np.ndarray, footprints=(), sealed=()) -> dict[str, list]:
    """The ground the streets beside the route cover, by SEALED and BARE. `footprints`: the buildings'; `sealed`: other
    sealed ground, as shapes."""
    xy = np.asarray(centre_xy, float)[:, :2]
    out: dict[str, list] = {SEALED: [], BARE: []}
    if len(xy) < 2 or not streets:
        return out
    run = np.gradient(xy, axis=0)
    heading = run / np.maximum(np.hypot(*run.T), 1e-9)[:, None]
    route = cKDTree(xy)
    houses = [f for f in footprints if f is not None and not f.is_empty]
    roofs = (cKDTree(shapely.get_coordinates(shapely.centroid(houses))), shapely.area(houses)) if houses else None
    other = shapely.STRtree(list(sealed)) if len(sealed) else None
    for s in streets:
        parts = beside(s.line, route, heading)
        if parts:
            kind = settled(s, roofs, other)
            out[kind] += [p.buffer(s.width_m / 2, cap_style="flat", join_style="round", quad_segs=2) for p in parts]
    return out
