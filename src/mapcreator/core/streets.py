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

**Footpaths and bike paths** (`paths`) are drawn the same way, within PATH_REACH_M: concrete, asphalt or gravel. The road's
own verge and footpath stay as built, so a path stops at them. A kerbed street's footpath is built at the kerb or left to the
mapped one behind its nature strip (`alongside`, `core.kerbs`); one mapped less than BEHIND_M behind a built one is the same
one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

SEALED, BARE, CONCRETE = "sealed", "bare", "concrete"
DRIVEWAY, SERVICE, TRACK, ROAD, PATH = "driveway", "service", "track", "road", "path"

REACH_M = 150.0
OWN_M = 6.0  # a way this near the route's line, running along it, is the route's own
ALONG_DEG = 35.0
PAST_M = 0.5
STEP_M = 4.0
LEAST_M = 3.0
NEAR_M = 100.0
ROOFED = {"driveway": 0.08, "service": 0.02}
JOINS_M = 3.0  # a car park this near a way is one it runs into
PATH_REACH_M = 60.0
BEHIND_M = 2.5
PATH_LEAST_M = 6.0
PATH_STEP_M = 2.0
PATH_ALONG_COS = 0.9  # a path within 26 degrees of the road's own way runs along it (`alongside`)
PATH_BREAK_M = 24.0
PATH_RUN_M = 20.0


@dataclass(frozen=True)
class Street:
    line: shapely.LineString
    width_m: float
    kind: str  # ROAD, SERVICE, DRIVEWAY, TRACK or PATH
    ground: str = ""  # SEALED or BARE, or a path's CONCRETE; "" where the map doesn't say
    source: str = ""  # whose it is, where it's not OSM's: a council's (`Region.paths_attributions`)
    covered: bool = False  # the map says that it goes through a building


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


def beside_road(centre_xy: np.ndarray, heading: np.ndarray, left: np.ndarray, right: np.ndarray) -> shapely.Geometry:
    """The ground from `left` to `right` metres either side of the route's line. Where it has no width at two stations
    running, nothing: a line there for each metre of a long road would make a collection of it, which GEOS can't index,
    and asking which points are in it took minutes."""
    xy, side = np.asarray(centre_xy, float)[:, :2], np.column_stack([-np.sin(heading), np.cos(heading)])
    left, right = np.asarray(left, float), np.asarray(right, float)
    a, b = xy + side * left[:, None], xy - side * right[:, None]
    wide = left + right != 0.0
    quads = shapely.polygons(np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1)[wide[:-1] | wide[1:]])
    return shapely.union_all(shapely.make_valid(quads))


def bands(centre_xy: np.ndarray, heading: np.ndarray, inner: np.ndarray, outer: np.ndarray, on: np.ndarray) -> list:
    """The ground from `inner` to `outer` metres left of the route's line (right of it, where they're negative), a shape for
    each run of the stations `on`."""
    xy, side = np.asarray(centre_xy, float)[:, :2], np.column_stack([-np.sin(heading), np.cos(heading)])
    ends = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int))).reshape(-1, 2)
    return [beside_road(xy[a:b], heading[a:b], outer[a:b], -inner[a:b]) for a, b in ends if b - a > 1]


def paths(found: list[Street], centre_xy: np.ndarray, built: shapely.Geometry | None = None, sand: list = ()) -> dict[str, list]:
    """The ground the footpaths and bike paths beside the route cover, by CONCRETE, SEALED (asphalt) and BARE. `built`: the
    road with its verges and footpaths (`beside_road`), which keep their own. `sand`: the beaches, where a way nobody has said
    is paved is a walk along the sand."""
    out: dict[str, list] = {CONCRETE: [], SEALED: [], BARE: []}
    xy = np.asarray(centre_xy, float)[:, :2]
    if len(xy) < 2 or not found:
        return out
    near = shapely.LineString(xy).buffer(PATH_REACH_M)
    shapely.prepare(near)
    # One wholly near isn't cut: that goes through every metre of the route's outline again. (One that crosses itself is, as
    # it comes in pieces.)
    lines = [(s, s.line if s.line.is_simple and near.contains_properly(s.line) else s.line.intersection(near))
             for s in found if near.intersects(s.line)]
    if len(sand):
        beach = shapely.union_all(sand)
        lines = [(s, line if s.ground else line.difference(beach)) for s, line in lines]
    if built is not None:
        shapely.prepare(built)
    for s, line in lines:
        cut = built is not None and built.intersects(line)
        for part in shapely.get_parts(line.difference(built) if cut else line):
            if part.geom_type == "LineString" and part.length >= (PATH_LEAST_M if cut else 0.1):
                out[s.ground or CONCRETE].append(
                    part.buffer(s.width_m / 2, cap_style="flat", join_style="mitre", mitre_limit=2.0))
    return out


def alongside(found: list[Street], centre_xy: np.ndarray, heading: np.ndarray, s: np.ndarray, reach_m: np.ndarray) -> dict:
    """The mapped footpath each side of the route ("L", "R") has running along it: its near edge, metres out from the line
    (NaN where it has none), and whether it's concrete, at each station. The nearest one within `reach_m` (a number a
    station, per side) that goes the road's way; a break of up to PATH_BREAK_M (a side street, a driveway) is bridged, and a
    piece shorter than PATH_RUN_M isn't counted."""
    xy, s = np.asarray(centre_xy, float)[:, :2], np.asarray(s, float)
    out = {side: (np.full(len(xy), np.nan), np.zeros(len(xy), bool)) for side in "LR"}
    paths = [p for p in found if p.kind == PATH and p.ground != BARE and p.line.length > 0]
    if len(xy) < 2 or not paths:
        return out
    route, at, way, own = cKDTree(xy), [], [], []
    for i, p in enumerate(paths):
        pts = shapely.get_coordinates(shapely.segmentize(p.line, PATH_STEP_M))
        d = np.diff(pts, axis=0)
        at.append((pts[:-1] + pts[1:]) / 2)
        way.append(d / np.maximum(np.hypot(*d.T), 1e-9)[:, None])
        own.append(np.full(len(d), i))
    at, way, own = np.concatenate(at), np.concatenate(way), np.concatenate(own)
    # The nearest station, or both where a circuit's line, run on past its join, has two on one spot.
    far, i = route.query(at, k=2, distance_upper_bound=float(max(r.max() for r in reach_m.values())))
    here, which = np.nonzero(np.isfinite(far) & (far <= far[:, :1] + 0.01))
    at, way, own, i = at[here], way[here], own[here], i[here, which]
    along = np.column_stack([np.cos(heading[i]), np.sin(heading[i])])
    off = along[:, 0] * (at[:, 1] - xy[i, 1]) - along[:, 1] * (at[:, 0] - xy[i, 0])  # to the left
    width, concrete = np.array([p.width_m for p in paths])[own], np.array([p.ground != SEALED for p in paths])[own]
    goes_with = np.abs((along * way).sum(axis=1)) > PATH_ALONG_COS
    step = float(s[1] - s[0])
    for side, sign in (("L", 1.0), ("R", -1.0)):
        near = sign * off - width / 2
        mine = np.flatnonzero(goes_with & (sign * off > 0) & (near < reach_m[side][i]))
        edge = np.full(len(xy), np.inf)
        np.minimum.at(edge, i[mine], near[mine])
        made = np.zeros(len(xy), bool)
        first = mine[near[mine] <= edge[i[mine]]]
        made[i[first]] = concrete[first]
        have = np.flatnonzero(np.isfinite(edge))
        if not len(have):
            continue
        # Each station takes the nearest one's that has a path, up to half a break away.
        pick = have[np.clip(np.searchsorted((s[have[1:]] + s[have[:-1]]) / 2, s), 0, len(have) - 1)]
        on = np.abs(s - s[pick]) <= PATH_BREAK_M / 2
        ends = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
        for a, b in ends.reshape(-1, 2):
            if (b - a) * step - PATH_BREAK_M < PATH_RUN_M:
                on[a:b] = False
        out[side] = (np.where(on, edge[pick], np.nan), made[pick] & on)
    return out
