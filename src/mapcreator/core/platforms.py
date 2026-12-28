"""Railway and tram platforms near the route, where they're mapped.

**Where:** OpenStreetMap's platforms, as mapped, beside a track that's drawn (`core.railways`): one underground, on a viaduct or
at a line that isn't there any more has no such track, and is left out. What's mapped nearer to a track than its trains
allow is cut back to EDGE_M from the track's middle, and none stands on a road. One mapped as a line only is LINE_WIDTH_M
wide, on the side away from the track.

**How high:** `Found.rise_m` over the rails beside it, and level across. In Australia that's 1.08 m, the nominal height in the
rail industry's standard AS 7633; Queensland's older ones are lower. In New Zealand it's KiwiRail's 0.68 m. A tram's is 0.29 m, as in
Yarra Trams' platform design. Beside a road that's graded across, a low one is lifted out of the ground.

**What they look like:** a slab with a concrete face and coping, topped as it's tagged (asphalt where it isn't, as two in
three of those that are), and a yellow strip along the edge the trains stop at, whose width is an estimate but for the trams'.
One tagged with a shelter has one, where no building or roof is mapped on it. The station's own buildings stand on the
platform they're mapped on.

**The ground** under one is brought down to its track's bed (`Ground`): a height model counts a platform as ground, and the
slab would be buried in it. No road's own height is changed.

Solid within SOLID_M of the route. No name, sign or light is made up.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image
from scipy.spatial import cKDTree

from mapcreator.core import power, railways, sprites, street_items
from mapcreator.core.rail_ground import CLEAR_M, EASE_M, POINTS_CLEAR_M, POINTS_M, SLOPE
from mapcreator.core.scene import LocalFrame, Material, Mesh

RAIL_RISE_M, TRAM_RISE_M = 1.08, 0.29
REACH_M = 400.0  # from the route
EDGE_M, TRAM_EDGE_M = 1.7, 1.42  # from a track's middle: Transport for NSW's 1,690 mm; 700 mm from a tram's rail
BESIDE_M = 1.8  # past that, a platform's edge is no longer at the track: the map is a metre or so out
LINE_WIDTH_M = 3.0
ROAD_CLEAR_M = 0.5
CELL_M = 0.75  # how closely the roads as drawn are looked for under one
UNDER_M = 4.5  # a road this far over the ground is a bridge a platform fits under: 1.08 m, and 3.4 m to stand in
LEAST_M2, LEAST_WIDTH_M, KEPT = 15.0, 1.0, 0.6  # what's left once it's cut back: smaller or less, and it's left out
STEP_M = 8.0  # its height is worked out this far apart along it, and is even between
STRAY_M = 0.6  # the tracks beside it stand no further than this from its own level, or it isn't theirs
ALONG_DEG = 35.0  # an edge at which trains stop runs along the track
ON_BED_M = railways.BED_LIFT_M + railways.RAIL_H  # a rail's top above the levelled ground

LEAST_UP_M, LIFT_M = 0.05, 0.5
COPING_M = 0.3
STRIP_M, TRAM_STRIP_M = 0.6, 0.3
SINK_M, DEEPEST_M = 0.4, 5.0
SHELTER = (6.0, 2.2, 2.5)  # length, depth and height (estimate)
SHELTER_BACK_M = 0.5
SOLID_M = 60.0  # as buildings are (`buildings.COLLIDER_REACH_M`)
FOOT_M = 0.5  # the ground is level this far past its walls
FLOOR_IN_M = 0.5  # a building stands on the platform this far inside its edge

PREFIX, SOLID_PREFIX = "PLATFORM", "1WALL_PLATFORM"
CONCRETE, ASPHALT, STRIP = "platform_concrete", "platform_asphalt", "platform_strip"
SHELTERS = "platform_shelter"  # in the colours of the street's benches and phone boxes (`core.street_items`)
COLOURS = {CONCRETE: (150, 148, 142), ASPHALT: (88, 88, 88)}
TILE_M = {CONCRETE: 3.0, ASPHALT: 3.0, STRIP: 0.3}
CHUNK_M = 250.0
LOD_M = 500.0
NOTE = ("The railway platforms stand where OpenStreetMap has them. Their height and the shelters on them are estimates.",)


@dataclass(frozen=True)
class Found:
    """One platform as mapped (region CRS): its outline, or a line along it."""

    shape: shapely.Geometry
    rise_m: float = RAIL_RISE_M
    tram: bool = False
    top: str = ASPHALT
    shelter: bool = False
    level: float = 0.0


@dataclass
class Platform:
    found: Found
    shape: shapely.Polygon
    origin: np.ndarray
    way: np.ndarray
    knots: np.ndarray  # how far along
    rails: np.ndarray  # the places on the tracks beside it
    head: np.ndarray  # the rails' height at each knot
    edges: shapely.Geometry  # where its trains stop

    def along(self, e, n) -> np.ndarray:
        return (np.asarray(e, float) - self.origin[0]) * self.way[0] + (np.asarray(n, float) - self.origin[1]) * self.way[1]

    def rail(self, e, n) -> np.ndarray:
        return np.interp(self.along(e, n), self.knots, self.head)

    def top(self, e, n) -> np.ndarray:
        return self.rail(e, n) + self.found.rise_m


# =====================================================================================================================
# WHERE THEY STAND
# =====================================================================================================================

def _polygons(g) -> list[shapely.Polygon]:
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and not p.is_empty]


def _off_the_track(line: shapely.LineString, tracks: shapely.STRtree, edge: float) -> shapely.Polygon:
    """The ground of a platform that's only a line: LINE_WIDTH_M across, with its near side no nearer to the track than
    `edge`."""
    track = tracks.geometries[tracks.nearest(line)]
    move = edge + LINE_WIDTH_M / 2 - line.interpolate(0.5, normalized=True).distance(track)
    if move > 0:
        line = max((line.offset_curve(d) for d in (move, -move)), key=lambda g: g.distance(track))
    return line.buffer(LINE_WIDTH_M / 2, cap_style="flat")


def _axis(shape: shapely.Polygon) -> tuple[np.ndarray, np.ndarray]:
    c = np.array(shapely.minimum_rotated_rectangle(shape).exterior.coords)
    sides = np.diff(c[:3], axis=0)
    way = sides[np.hypot(*sides.T).argmax()]
    return c[0], way / np.hypot(*way)


def _along_tracks(lines: Sequence[shapely.LineString]) -> tuple[np.ndarray, np.ndarray]:
    """Places on the tracks, no more than half a step apart, and the way each runs."""
    at, of = shapely.get_coordinates(shapely.segmentize(np.array(lines, dtype=object), STEP_M / 2), return_index=True)
    way = np.zeros_like(at)
    step = np.diff(at, axis=0)
    same = np.diff(of) == 0
    way[:-1][same] = step[same]
    last = np.flatnonzero(np.r_[~same, True])
    way[last] = way[np.maximum(last - 1, 0)]
    return at, way / np.maximum(np.hypot(*way.T), 1e-9)[:, None]


def _off(shape: shapely.Geometry, road: shapely.Geometry | None, area: float) -> list[shapely.Polygon]:
    """What's left of a platform clear of the `road`, in pieces wide and big enough to stand on: none where that's less than
    KEPT of the `area` it has as mapped."""
    if road is not None and shapely.dwithin(road, shape, ROAD_CLEAR_M):
        shape = shape.difference(road.buffer(ROAD_CLEAR_M))
    shape = shape.buffer(-LEAST_WIDTH_M / 2, join_style="mitre").buffer(LEAST_WIDTH_M / 2, join_style="mitre")
    parts = [g for g in _polygons(shapely.simplify(shape, 0.05)) if g.area >= LEAST_M2]
    return parts if sum(g.area for g in parts) >= KEPT * area else []


def _edges(shape: shapely.Polygon, tree: cKDTree, way: np.ndarray, reach: float) -> shapely.Geometry:
    """The parts of a platform's outline that face a track within `reach` of them and run along it."""
    out = []
    for ring in shapely.get_rings(shapely.orient_polygons(shape)):
        c = shapely.get_coordinates(shapely.segmentize(ring, 3.0))
        step, middle = np.diff(c, axis=0), (c[1:] + c[:-1]) / 2
        long = np.hypot(*step.T)
        far, k = tree.query(middle)
        to = tree.data[k] - middle
        faces = step[:, 1] * to[:, 0] - step[:, 0] * to[:, 1] > 0  # a narrow one's back is as near to the track
        runs = faces & (np.abs((step * way[k]).sum(axis=1)) >= np.cos(np.radians(ALONG_DEG)) * long)
        # The nearest place on the track is up to a quarter of a step along it.
        near = far <= np.hypot(reach, STEP_M / 4)
        out += [c[i:i + 2] for i in np.flatnonzero(runs & near & (long > 1e-6))]
    return shapely.line_merge(shapely.multilinestrings(out)) if out else shapely.MultiLineString()


def levels(p: Platform, heads: np.ndarray) -> np.ndarray | None:
    """The rails' height at each knot of a platform, from that at `Platform.rails`; None where it's known nowhere, or the
    tracks beside it stand at levels of their own."""
    ok = np.isfinite(heads)
    if ok.sum() < 2:
        return None
    t, h = p.along(*p.rails[ok].T), heads[ok]
    near = np.maximum(1.0 - np.abs(p.knots[:, None] - t[None]) / (1.5 * STEP_M), 0.0)
    weight = near.sum(axis=1)
    known = weight > 0
    if not known.any():
        return None
    out = np.interp(p.knots, p.knots[known], (near @ h)[known] / weight[known])
    return out if np.percentile(np.abs(np.interp(t, p.knots, out) - h), 90) <= STRAY_M else None


def plan(found: Sequence[Found], doc: dict | None, sample: Callable, route_xy: np.ndarray,
         road: shapely.Geometry | None = None) -> tuple[list[Platform], dict]:
    """The platforms that can stand as mapped, and why the rest can't. `doc`: railways.json; `sample`: the ground's height,
    level under the railways (`core.rail_ground`); `road`: the route's own road and verges in plan."""
    left: Counter = Counter()
    route = shapely.LineString(np.asarray(route_xy, float)[:, :2])
    near = [f for f in found if f.shape.distance(route) <= REACH_M]
    pieces = [p for chain in (doc or {}).get("lines", []) for p in chain if len(p["xy"]) >= 2]
    ground = [p for p in pieces if not p["bridge"]]
    if not near or not ground:
        return [], {"left_out": {"no_track": len(near)} if near else {}}
    every = shapely.STRtree([shapely.LineString(p["xy"]) for p in pieces])
    trams = np.array([p["railway"] == railways.TRAM for p in pieces])
    at, way = _along_tracks([shapely.LineString(p["xy"]) for p in ground])
    tree = cKDTree(at)
    out: list[Platform] = []
    for f in sorted(near, key=lambda f: (abs(f.level), -f.shape.area)):
        edge = TRAM_EDGE_M if f.tram else EDGE_M
        shape = f.shape if shapely.get_dimensions(f.shape) == 2 else shapely.union_all(
            [_off_the_track(g, every, edge) for g in shapely.get_parts(f.shape) if g.length > 0])
        own = every.query(shape, "dwithin", distance=EDGE_M + 0.1)
        rails = [every.geometries[k].buffer(TRAM_EDGE_M if trams[k] else edge) for k in own.tolist()]
        others = [q.shape for q in out if q.shape.intersects(shape)]
        kept = shape.difference(shapely.union_all(rails + others)) if rails or others else shape
        parts = _off(kept, road, shape.area)
        if not parts:
            left["in_the_way" if others else "on_a_track_or_road"] += 1
            continue
        stood = 0
        for g in parts:
            p = _settled(f, g, at, way, tree, edge + BESIDE_M, sample)
            if p is not None:
                out.append(p)
                stood += 1
        if not stood:
            left["no_track"] += 1
    return out, {"left_out": dict(left)}


def _settled(f: Found, shape: shapely.Polygon, at, way, tree: cKDTree, reach: float, sample: Callable) -> Platform | None:
    close = np.array(tree.query_ball_point(shapely.get_coordinates(shape.centroid)[0], shape.length / 2 + reach), int)
    close = close[shapely.dwithin(shape, shapely.points(at[close]), reach)] if len(close) else close
    edges = _edges(shape, tree, way, reach) if len(close) >= 2 else None
    if edges is None or edges.is_empty:
        return None
    p = _laid(f, shape, at[close], edges)
    above = railways.FLUSH_M if f.tram else ON_BED_M
    head = levels(p, np.asarray(sample(*p.rails.T), float) + above)
    if head is None:
        return None
    p.head = head
    return p


def _laid(f: Found, shape: shapely.Polygon, rails: np.ndarray, edges: shapely.Geometry) -> Platform:
    origin, axis = _axis(shape)
    t = (shapely.get_coordinates(shape) - origin) @ axis
    knots = np.linspace(t.min(), t.max(), max(int(np.ceil(np.ptp(t) / STEP_M)), 1) + 1)
    return Platform(f, shape, origin, axis, knots, rails, np.zeros(len(knots)), edges)


def _clear_of(p: Platform, road: Callable) -> list[Platform]:
    """The platform off the roads and footpaths as drawn (`road`, their height; NaN off them): what's left of it, or none of
    it. One UNDER_M over its rails is a bridge."""
    x0, y0, x1, y1 = p.shape.buffer(ROAD_CLEAR_M).bounds
    e, n = (v.ravel() for v in np.meshgrid(np.arange(x0, x1 + CELL_M, CELL_M), np.arange(y0, y1 + CELL_M, CELL_M)))
    near = shapely.dwithin(p.shape, shapely.points(e, n), ROAD_CLEAR_M)
    e, n = e[near], n[near]
    h = np.asarray(road(e, n), float)
    on = np.isfinite(h) & (h - p.rail(e, n) < UNDER_M)
    if not on.any():
        return [p]
    wide = CELL_M / 2 + 1e-3
    roads = shapely.union_all(shapely.box(e[on] - wide, n[on] - wide, e[on] + wide, n[on] + wide))
    cut = [_laid(p.found, g, p.rails, p.edges.intersection(g.buffer(0.1))) for g in _off(p.shape, roads, p.shape.area)]
    return [q for q in cut if not q.edges.is_empty]


def zone(platforms: Sequence[Platform], beyond_m: float) -> shapely.Geometry | None:
    """The ground they stand on, and `beyond_m` round it: no tree stands there."""
    return shapely.union_all([p.shape for p in platforms]).buffer(beyond_m) if platforms else None


class Ground:
    """A DEM whose `sample` is no higher under the platforms than their tracks' bed (module notes). `floor` is what a building
    stands on. Everything else is the DEM's."""

    def __init__(self, dem, platforms: list[Platform], route_xy, route_half):
        self._dem, self.platforms = dem, platforms
        self._route, self._half = cKDTree(np.asarray(route_xy, float)[:, :2]), np.asarray(route_half, float)
        self._reach = FOOT_M + 1.5 / SLOPE + 1.5
        for p in platforms:
            shapely.prepare(p.shape)

    def __getattr__(self, name):
        return getattr(self._dem, name)

    def rail_edges(self, corridor, footprint, beside: np.ndarray) -> np.ndarray:
        """Points for the terrain round the platforms, so that its triangles, 16 m wide far from the road, follow the ground
        under them, with the railways' own (`rail_ground.LevelGround.rail_edges`)."""
        rings = shapely.segmentize([p.shape.buffer(FOOT_M, join_style="mitre").exterior for p in self.platforms], POINTS_M)
        pts = np.unique(np.round(shapely.get_coordinates(rings), 2), axis=0)
        if len(beside):
            pts = pts[cKDTree(beside).query(pts)[0] >= POINTS_CLEAR_M]
        clear = footprint.buffer(POINTS_CLEAR_M)
        for g in (corridor, clear):
            shapely.prepare(g)
        pts = pts[shapely.contains_xy(corridor, *pts.T) & ~shapely.contains_xy(clear, *pts.T)]
        others = getattr(self._dem, "rail_edges", None)
        if others is None:
            return pts
        rail = others(corridor, footprint, beside)
        if len(rail) and len(pts):
            rail = rail[cKDTree(pts).query(rail)[0] >= POINTS_CLEAR_M]
        return np.vstack([rail, pts])

    def _near(self, x, y, reach: float):
        for p in self.platforms:
            x0, y0, x1, y1 = p.shape.bounds
            k = np.flatnonzero((x >= x0 - reach) & (x <= x1 + reach) & (y >= y0 - reach) & (y <= y1 + reach))
            if len(k):
                yield p, k

    def sample(self, x, y):
        ground = np.array(self._dem.sample(x, y), float)
        x, y = (np.ravel(v) for v in np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)))
        out = ground.reshape(-1)
        for p, k in self._near(x, y, self._reach):
            off = shapely.distance(p.shape, shapely.points(x[k], y[k]))
            k, off = k[off < self._reach], off[off < self._reach]
            if not len(k):
                continue
            bed = p.rail(x[k], y[k]) - (railways.FLUSH_M if p.found.tram else ON_BED_M)
            low = np.fmin(out[k], bed + np.maximum(off - FOOT_M, 0.0) * SLOPE)
            far, which = self._route.query(np.column_stack([x[k], y[k]]))
            w = np.clip((far - self._half[which] - CLEAR_M) / EASE_M, 0.0, 1.0) * np.clip(self._reach - off, 0.0, 1.0)
            out[k] += (low - out[k]) * w * w * (3 - 2 * w)
        return out.reshape(ground.shape)[()]

    def floor(self, x, y):
        out = np.array(self.sample(x, y), float)
        flat = out.reshape(-1)
        x, y = (np.ravel(v) for v in np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)))
        for p, k in self._near(x, y, 0.0):
            k = k[shapely.contains_xy(p.shape.buffer(-FLOOR_IN_M), x[k], y[k])]
            flat[k] = p.top(x[k], y[k])
        return out[()]


# =====================================================================================================================
# WHAT'S DRAWN
# =====================================================================================================================

@dataclass
class Built:
    meshes: list[Mesh] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def materials(self) -> dict[str, Material]:
        used = {m.material for m in self.meshes}
        look = {"ksAmbient": 0.4, "ksDiffuse": 0.45, "ksSpecular": 0.05, "ksSpecularEXP": 10.0}
        return {name: Material(name, name, properties=dict(look)) for name in (CONCRETE, ASPHALT, STRIP) if name in used} | (
            {SHELTERS: Material(SHELTERS, SHELTERS, properties=dict(street_items.KN5_PROPERTIES))} if SHELTERS in used else {})

    @property
    def textures(self) -> dict[str, Image.Image]:
        used = {m.material for m in self.meshes}
        return {name: sprites.plain(c) for name, c in COLOURS.items() if name in used} | (
            {STRIP: strip_texture()} if STRIP in used else {}) | (
            {SHELTERS: street_items.atlas()} if SHELTERS in used else {})


def _lift(p: Platform, ground: Callable) -> np.ndarray:
    """How much higher it must stand at each knot to be LEAST_UP_M out of the ground as drawn, LIFT_M at most: beside a road
    that's graded across, the ground isn't its tracks'."""
    x0, y0, x1, y1 = p.shape.bounds
    e, n = (v.ravel() for v in np.meshgrid(np.arange(x0, x1, 1.0) + 0.5, np.arange(y0, y1, 1.0) + 0.5))
    on = shapely.contains_xy(p.shape, e, n)
    e, n = e[on], n[on]
    h = np.asarray(ground(e, n), float)
    over = np.where(np.isfinite(h), h + LEAST_UP_M - p.top(e, n), 0.0)
    if not (over > 0).any():
        return np.zeros(len(p.knots))
    near = np.abs(p.knots[:, None] - p.along(e, n)[None]) <= np.diff(p.knots)[0] + 0.01
    return np.clip(np.where(near, over, 0.0).max(axis=1), 0.0, LIFT_M)


def _slices(area: shapely.Geometry, p: Platform) -> np.ndarray:
    """An area's triangles (n, 3, 2), cut across at the platform's knots, between which its height is even."""
    if area.is_empty:
        return np.empty((0, 3, 2))
    side = np.array([-p.way[1], p.way[0]])
    wide = 2 * p.shape.length
    a, b = (p.origin + t[:, None] * p.way for t in (p.knots[:-1], p.knots[1:]))
    boxes = shapely.polygons(np.stack([a - wide * side, b - wide * side, b + wide * side, a + wide * side], axis=1))
    got = shapely.get_parts(shapely.intersection(area, boxes))
    got = got[(shapely.get_dimensions(got) == 2) & (shapely.area(got) > 1e-4)]
    tri = shapely.get_parts(shapely.constrained_delaunay_triangles(got))
    return shapely.get_coordinates(tri).reshape(-1, 4, 2)[:, :3]


def _flat(area: shapely.Geometry, p: Platform, tile: float) -> tuple | None:
    c = _slices(area, p)
    if not len(c):
        return None
    xy = c.reshape(-1, 2)
    pos = np.column_stack([xy, p.top(*xy.T)])
    uv = np.column_stack([(xy - p.origin) @ p.way, (xy - p.origin) @ np.array([-p.way[1], p.way[0]])]) / tile
    return pos, np.tile([0.0, 0.0, 1.0], (len(xy), 1)), uv, np.arange(len(xy)).reshape(-1, 3)


def _wall(p: Platform, ground: Callable) -> list[tuple]:
    """Its sides, from the ground beside it, or from the rails' height where there's none, up to the top."""
    out = []
    for ring in shapely.get_rings(shapely.orient_polygons(p.shape)):
        c = shapely.get_coordinates(shapely.segmentize(ring, STEP_M))
        top = p.top(*c.T)
        foot = np.asarray(ground(*c.T), float)
        foot = np.where(np.isfinite(foot), foot, top - p.found.rise_m) - SINK_M
        foot = np.clip(foot, top - DEEPEST_M, top - p.found.rise_m)
        a, b, step = c[:-1], c[1:], np.diff(c, axis=0)
        long = np.hypot(*step.T)
        s = np.r_[0.0, np.cumsum(long)]
        pos = np.stack([np.column_stack([a, foot[:-1]]), np.column_stack([b, foot[1:]]), np.column_stack([b, top[1:]]),
                        np.column_stack([a, top[:-1]])], axis=1).reshape(-1, 3)
        out_n = np.column_stack([step[:, 1], -step[:, 0], np.zeros(len(step))]) / np.maximum(long, 1e-9)[:, None]
        uv = np.stack([np.column_stack([s[:-1], top[:-1] - foot[:-1]]), np.column_stack([s[1:], top[1:] - foot[1:]]),
                       np.column_stack([s[1:], 0 * long]), np.column_stack([s[:-1], 0 * long])], axis=1).reshape(-1, 2)
        tri = (np.array([[0, 1, 2], [0, 2, 3]])[None] + 4 * np.arange(len(a))[:, None, None]).reshape(-1, 3)
        out.append((pos, np.repeat(out_n, 4, axis=0), uv / TILE_M[CONCRETE], tri))
    return out


def _shelter(p: Platform) -> list[tuple]:
    """A roof on posts with a glass back and a bench, halfway along: at the back of a platform with trains on one side, and
    in the middle of one between two tracks. None where there's no room behind the strip."""
    t = (p.knots[0] + p.knots[-1]) / 2
    side = np.array([-p.way[1], p.way[0]])
    middle = p.origin + t * p.way
    wide = p.shape.length
    across = shapely.LineString([middle - wide * side, middle + wide * side])
    cut = max((g for g in shapely.get_parts(p.shape.intersection(across)) if g.length > 0), key=lambda g: g.length, default=None)
    if cut is None or not p.shape.contains(cut.centroid.buffer(0.5)) or p.knots[-1] - p.knots[0] < 2 * SHELTER[0]:
        return []
    ends = shapely.get_coordinates(cut)
    trains = shapely.distance(p.edges, shapely.points(ends)) < 1.0
    strip = COPING_M + (TRAM_STRIP_M if p.found.tram else STRIP_M)
    room = cut.length - np.where(trains, strip + 0.3, SHELTER_BACK_M).sum()
    if not trains.any() or room < 1.2:
        return []
    deep = min(SHELTER[1], room)
    if trains.all():
        at, faces = ends.mean(axis=0), side
    else:
        front, back = ends[trains.argmax()], ends[trains.argmin()]
        faces = (front - back) / np.hypot(*(front - back))
        at = back + faces * (SHELTER_BACK_M + deep / 2)
    half, high = SHELTER[0] / 2, SHELTER[2]
    foot = np.r_[at, float(p.top(*at))]

    def box(across, out, z, cell):
        return street_items._box(foot, faces, across, out, z, cell)

    back = 0.0 if trains.all() else -deep / 2 + 0.1  # the glass
    return [box((-half - 0.2, half + 0.2), (-deep / 2 - 0.1, deep / 2 + 0.1), (high, high + 0.12), "steel"),
            *(box((x - 0.05, x + 0.05), (y - 0.05, y + 0.05), (0.0, high), "dark")
              for x in (-half + 0.1, half - 0.1) for y in (-deep / 2 + 0.1, deep / 2 - 0.1)),
            box((-half + 0.1, half - 0.1), (back - 0.02, back + 0.02), (0.15, 2.1), "glass"),
            box((-half / 2, half / 2), (back + 0.1, back + 0.5), (0.42, 0.47), "slats"),
            *(box((x - 0.03, x + 0.03), (back + 0.12, back + 0.48), (0.0, 0.42), "dark") for x in (-half / 3, half / 3))]


def build(platforms: Sequence[Platform], frame: LocalFrame, bed: Callable, ground: Callable, road: Callable,
          route_xy: np.ndarray, buildings: Sequence = ()) -> Built:
    """The platforms on the finished ground. `bed`: the height of the railways' beds as drawn, NaN where there's none;
    `ground`: that of the ground, roads and all; `road`: that of the roads and footpaths alone, on which none stands.
    `buildings`: those mapped, which take the place of a made-up shelter."""
    parts: dict[tuple, list] = {}
    count: Counter = Counter()
    route = shapely.LineString(np.asarray(route_xy, float)[:, :2])
    walls = shapely.STRtree([b for b in buildings if not b.is_empty])
    standing = [_clear_of(p, road) for p in platforms]
    if not all(standing):
        count["on_a_road"] = sum(not q for q in standing)
    for p in (p for q in standing for p in q):
        drawn = np.asarray(bed(*p.rails.T), float) + railways.RAIL_H
        head = levels(p, np.where(np.isfinite(drawn), drawn, np.asarray(ground(*p.rails.T), float) + railways.FLUSH_M))
        if head is None:
            count["no_track"] += 1
            continue
        p.head = head
        p.head = head + _lift(p, ground)
        strip = COPING_M + (TRAM_STRIP_M if p.found.tram else STRIP_M)
        edge, inner = (p.edges.buffer(d, cap_style="flat", join_style="mitre").intersection(p.shape) for d in (COPING_M, strip))
        yellow = inner.difference(edge)
        rest = p.shape.difference(inner)
        geoms = {}
        for name, areas in ((p.found.top, [rest]), (CONCRETE, [edge]), (STRIP, [yellow])):
            for area in areas:
                got = _flat(area, p, TILE_M[name])
                if got is not None:
                    geoms.setdefault(name, []).append(got)
        sides = _wall(p, ground)
        geoms.setdefault(CONCRETE, []).extend(sides)
        if p.found.shelter and not len(walls.query(p.shape, "intersects")):
            made = _shelter(p)
            if made:
                geoms[SHELTERS] = made
                count["shelters"] += 1
        cell = tuple(int(v) for v in np.floor((shapely.get_coordinates(p.shape.centroid)[0] - [frame.e0, frame.n0]) / CHUNK_M))
        for name, got in geoms.items():
            parts.setdefault((name, *cell), []).extend(got)
        if p.shape.distance(route) <= SOLID_M:
            parts.setdefault((SOLID_PREFIX, *cell), []).extend(sides)
            count["solid"] += 1
        count["tram" if p.found.tram else "rail"] += 1
        count["length_m"] += round(float(np.ptp(p.knots)))
    meshes = []
    for k, ((name, *_), geoms) in enumerate(sorted(parts.items())):
        solid = name == SOLID_PREFIX
        got = power._meshes(f"{SOLID_PREFIX if solid else PREFIX}_{k:03d}", "walls" if solid else name, not solid, geoms, frame)
        for m in got:
            m.lod_out_m = 0.0 if solid else LOD_M
        meshes += got
    return Built(meshes, dict(count))


def strip_texture() -> Image.Image:
    """The yellow strip a blind person's cane finds, one tile of 0.3 m: six rows of studs."""
    y, x = np.mgrid[0:96, 0:96]
    stud = np.hypot(x % 16 - 7.5, y % 16 - 7.5) < 5.5
    img = np.zeros((96, 96, 3)) + np.array([196, 156, 34])
    img[stud] = (218, 176, 44)
    return Image.fromarray(img.astype(np.uint8))
