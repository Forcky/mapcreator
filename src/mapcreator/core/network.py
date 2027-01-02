"""Putting several finished roads' meshes together as one track: what each road keeps of the country round it.

Each road (`Piece`) was built on its own, with its own ground, houses and trees all round it, so near a junction two or
more roads have built the same country. Each place goes to the road it's nearest (`territories`): that road's meshes are
drawn there and the others' aren't. Ground and whatever lies on it is cut along the line between two roads
(`cut`), and what stands on it goes whole to one of them (`things`).

The two grounds don't quite agree where they meet: each was shaped to its own road. So the later road's is moved to the
earlier one's along that line, less and less towards its own road, which never moves (`Settled`), and a strip hangs
under each cut edge, so a hairline between them shows ground, not sky (`hems`).

All of it is in AC's axes, seen from above: X and Z.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import shapely

from mapcreator.core import kerbs
from mapcreator.core import mesh as mesh_core

SAMPLE_M = 2.0  # how close together the points along each road that the country is shared out by
BORDER_TOLERANCE_M = 0.1
JOINT_M = 12.0  # near a joint the road itself is never cut: whole triangles go to one road or the other
ON_BORDER_M = 0.02
EDGE_M = 0.002  # ground this far over the road's edge only touches it
FADE_M = 60.0  # the ground a road moves to meet another's, at most this far from the line between them
KEEP_M = 1.5  # past the road's edge, ground that isn't moved
NEAR_GROUND_M = 1.0  # how far a hem hangs under the ground near the roads,
FAR_GROUND_M = 12.0  # and under the far ground, whose large faces agree less
TILE_M = 80.0

# What lies on the ground or the road, cut along the line between two roads.
FLAT = ("1GRASS", "GROUND_", "FARGROUND_", "HORIZON_", "1ROAD", "1GRAVEL", "1DIRT", "1DAMP", "1FOOTWAY", "KERB_", "WEAR_",
        "LANES_", "TGSI_", "TRACKMOUTH_", "CARPARK_LINES", "WATER_", "SPORTS_LINES", "PAINT_", "RAILWAY_BED")
ROAD = ("1ROAD", "1GRAVEL", "1DIRT", "1DAMP")
GROUND = ("1GRASS", "GROUND_", "FARGROUND_", "HORIZON_")  # of those, the ground itself
FAR = ("FARGROUND_", "HORIZON_")
# Long things that run on from one road's country into the other's: each triangle goes by its own place.
LONG = ("FENCE", "FENCING", "1WALL_FENCE", "RAIL_", "1WALL_RAIL", "1WALL_BANK", "POWER_WIRES", "TRAM_WIRES", "RAILWAY",
        "NOISE", "RETAINING", "1WALL_RETAIN", "HEDGE", "1WALL_HEDGE", "TRACKTAPE_", "PARAPET", "1WALL_PARAPET", "1WALL_END")
BUILDINGS = ("BUILDING_", "1WALL_BUILDINGS")


@dataclass
class Piece:
    """One mesh of one road. `extra` is each point's normal, texture place and tangent (n, 8); `about` whatever the KN5
    says of the mesh beside its points."""
    name: str
    material: str
    pos: np.ndarray
    extra: np.ndarray
    tri: np.ndarray
    about: dict = field(default_factory=dict)

    @property
    def xz(self) -> np.ndarray:
        return self.pos[:, [0, 2]]

    def centres(self) -> np.ndarray:
        return self.xz[self.tri].mean(axis=1)

    def only(self, keep: np.ndarray) -> Piece | None:
        """With these of its triangles, and no point they don't use."""
        if keep.all():
            return self
        if not keep.any():
            return None
        used, tri = np.unique(self.tri[keep], return_inverse=True)
        return replace(self, pos=self.pos[used], extra=self.extra[used], tri=tri.reshape(-1, 3))


@dataclass
class Road:
    """A road of the network for the joining: its line and the stubs that lead to other roads, each (n, 2) in X and Z; how
    far the line's edge is, at most; and which ends of the line are joints. `stubs` run away from it, to a joint."""
    line: np.ndarray
    half: float
    stubs: list[np.ndarray] = field(default_factory=list)

    def ways(self) -> shapely.Geometry:
        return shapely.MultiLineString([self.line, *self.stubs])


def _samples(line: np.ndarray) -> np.ndarray:
    """Points along a line, the first and last exactly half of SAMPLE_M from its ends: where another road's line begins
    at one, the place halfway between the two roads is the joint itself, and the border runs straight across it."""
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    half = SAMPLE_M / 2
    n = max(int(round((d[-1] - 2 * half) / SAMPLE_M)), 1)
    at = np.linspace(half, d[-1] - half, n + 1)
    return np.column_stack([np.interp(at, d, line[:, 0]), np.interp(at, d, line[:, 1])])


def territories(roads: list[Road], box: tuple[float, float, float, float]) -> list[shapely.Geometry]:
    """The part of `box` each road is nearest to, its stubs counted as its own. They cover it with no gap or overlap."""
    pts, own = [], []
    for k, r in enumerate(roads):
        for line in (r.line, *r.stubs):
            p = _samples(np.asarray(line, float))
            pts.append(p)
            own.append(np.full(len(p), k))
    pts, own = np.vstack(pts), np.concatenate(own)
    whole = shapely.box(*box)
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(pts), extend_to=whole))
    cell, point = shapely.STRtree(shapely.points(pts)).query(cells, predicate="contains")[:]
    of = np.full(len(cells), -1)
    of[cell] = own[point]
    if (of < 0).any():
        raise ValueError("a place that belongs to no road")
    parts = np.array([shapely.union_all(cells[of == k]) for k in range(len(roads))], dtype=object)
    parts = shapely.coverage_simplify(parts, BORDER_TOLERANCE_M)
    return [shapely.intersection(p, whole) for p in parts]


def border(mine: shapely.Geometry, others: list[shapely.Geometry]) -> shapely.Geometry:
    """The line between one road's country and all of the others'."""
    lines = [shapely.intersection(mine.boundary, o.boundary) for o in others]
    parts = [g for g in shapely.get_parts(lines) for g in shapely.get_parts(g) if shapely.length(g) > 0]
    return shapely.line_merge(shapely.multilinestrings(parts)) if parts else shapely.MultiLineString()


class Country:
    """One road's part of the track, for asking what's in it."""

    def __init__(self, mine: shapely.Geometry, line: shapely.Geometry, joints: np.ndarray):
        self.mine, self.line, self.joints = mine, line, np.asarray(joints, float).reshape(-1, 2)
        shapely.prepare(self.mine)
        # The border as short straight pieces, to find those near a triangle.
        pts, parts = shapely.get_coordinates(line), shapely.get_parts(line)
        of = np.repeat(np.arange(len(parts)), shapely.get_num_coordinates(parts))
        pairs = np.flatnonzero(of[:-1] == of[1:]) if len(of) else np.zeros(0, int)
        self.pieces = shapely.linestrings(np.stack([pts[pairs], pts[pairs + 1]], axis=1)) if len(pairs) else np.array([])
        self.tree = shapely.STRtree(self.pieces)

    def holds(self, xz: np.ndarray) -> np.ndarray:
        return shapely.contains_xy(self.mine, xz[:, 0], xz[:, 1])

    def crossed(self, corners: np.ndarray) -> np.ndarray:
        """Which triangles, (n, 3, 2), the border passes through."""
        out = np.zeros(len(corners), bool)
        if len(self.pieces) and len(corners):
            lo, hi = corners.min(axis=1), corners.max(axis=1)
            near = np.unique(self.tree.query(shapely.box(*lo.T, *hi.T))[0])
            out[near[np.unique(self.tree.query(shapely.polygons(corners[near]), predicate="intersects")[0])]] = True
        return out

    def by_joint(self, xz: np.ndarray) -> np.ndarray:
        if not len(self.joints):
            return np.zeros(len(xz), bool)
        return np.hypot(*(xz[:, None] - self.joints[None]).transpose(2, 0, 1)).min(axis=1) < JOINT_M


def cut(p: Piece, country: Country) -> tuple[Piece, np.ndarray]:
    """A flat mesh cut along the border, and which of its triangles are on this road's side. The road itself isn't cut at
    a joint, where the border runs along a row of its points, and nor is the grass behind its kerb, which has the same
    row: the border can be a few centimetres off it out there, and the kerb then reached past its grass."""
    xz = p.xz
    crossed = country.crossed(xz[p.tri])
    if not p.name.startswith(GROUND) or kerbs.is_grass(p.name):
        crossed &= ~country.by_joint(p.centres())
    if crossed.any():
        corners = xz[p.tri[crossed]]
        size = max(TILE_M, float(np.median(np.ptp(corners, axis=1).max(axis=1))))
        lo = np.floor(corners.min(axis=1) / size).astype(int)
        hi = np.floor(corners.max(axis=1) / size).astype(int)
        cells = {(i, j) for a, b in zip(lo, hi) for i in range(a[0], b[0] + 1) for j in range(a[1], b[1] + 1)}
        tiles = [shapely.clip_by_rect(country.mine, i * size, j * size, (i + 1) * size, (j + 1) * size) for i, j in cells]
        tiles = [g for t in tiles for g in shapely.get_parts(t) if shapely.area(g) > 0]
        # What the other road has of this triangle, however little, is left to its own ground, which may stop there.
        at, tri, y, extra = mesh_core.cut_along(xz, p.tri[crossed], tiles, p.pos[:, 1], p.extra, least_m2=EDGE_M ** 2)
        pos = np.column_stack([at[:, 0], y, at[:, 1]])
        pos[:len(p.pos)] = p.pos
        extra[len(p.pos):] = _unit(extra[len(p.pos):])
        p = replace(p, pos=pos, extra=extra, tri=np.vstack([p.tri[~crossed], tri]))
    return p, country.holds(p.centres())


def paved(pieces: list[Piece], joints: np.ndarray) -> shapely.Geometry:
    """The road round the joints, as all of the roads have it."""
    near = Country(shapely.Polygon(), shapely.MultiLineString(), joints)
    corners = [p.xz[p.tri[near.by_joint(p.centres())]] for p in pieces if p.name.startswith(ROAD)]
    return shapely.union_all(shapely.polygons(np.concatenate(corners))) if corners else shapely.Polygon()


def under(p: Piece, road: shapely.Geometry) -> tuple[Piece, np.ndarray]:
    """A ground mesh, and which of its triangles lie where the road is. Where one road ends its ground comes right up to
    it, and the border, which runs along that same line, cuts a sliver a few centimetres wide off it, level with the
    road: a wheel on it was on grass. One that reaches out from under the road is cut along the road's edge, so that what
    lies beside it stays: a hole a few centimetres wide is still a hole."""
    if not p.name.startswith(GROUND) or road.is_empty:
        return p, np.zeros(len(p.tri), bool)
    faces = shapely.polygons(p.xz[p.tri])
    inner, outer = shapely.buffer(road, -EDGE_M), shapely.buffer(road, EDGE_M)
    shapely.prepare(inner)
    shapely.prepare(outer)
    across = shapely.intersects(inner, faces) & ~shapely.covers(outer, faces)
    if across.any():
        at, tri, y, extra = mesh_core.cut_along(p.xz, p.tri[across], [road], p.pos[:, 1], p.extra, least_m2=EDGE_M ** 2)
        pos = np.column_stack([at[:, 0], y, at[:, 1]])
        pos[:len(p.pos)] = p.pos
        extra[len(p.pos):] = _unit(extra[len(p.pos):])
        p = replace(p, pos=pos, extra=extra, tri=np.vstack([p.tri[~across], tri]))
    return p, shapely.contains_xy(road, *p.centres().T)


def _unit(extra: np.ndarray) -> np.ndarray:
    """New points' values, each normal and tangent (worked out between its triangle's) made one long again."""
    for k in (slice(0, 3), slice(5, 8)):
        long = np.linalg.norm(extra[:, k], axis=1, keepdims=True)
        extra[:, k] /= np.where(long > 1e-6, long, 1.0)
    return extra


def _clusters(boxes: np.ndarray) -> np.ndarray:
    """A number for each box (x0, z0, x1, z1): the same for those that touch, straight or by way of others."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    shapes = shapely.box(*boxes.T)
    a, b = shapely.STRtree(shapes).query(shapes, predicate="intersects")
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(boxes), len(boxes))), directed=False)[1]


def _bodies(p: Piece) -> np.ndarray:
    """A number for each point: the same for those joined by triangles, points at one place counted as one."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, same = np.unique(np.round(p.pos, 3), axis=0, return_inverse=True)
    same, n = same.ravel(), int(same.max()) + 1
    t = same[p.tri]
    a, b = np.concatenate([t[:, 0], t[:, 1]]), np.concatenate([t[:, 1], t[:, 2]])
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1][same]


def things(pieces: list[Piece]) -> list[np.ndarray]:
    """For each mesh that isn't flat, each point's place as a whole thing's: the middle of the house or the sign that it's
    part of, so all of one goes the same way. A house is several meshes, by what each part is made of."""
    out, boxes, of, kinds = [np.zeros((0, 2))] * len(pieces), [], [], []
    for k, p in enumerate(pieces):
        body = _bodies(p)
        n = int(body.max()) + 1
        lo, hi = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
        np.minimum.at(lo, body, p.xz)
        np.maximum.at(hi, body, p.xz)
        out[k] = body
        boxes.append(np.hstack([lo, hi]))
        of.append(np.full(n, k))
        kinds.append(np.full(n, p.name.startswith(BUILDINGS)))
    if not boxes:
        return []
    boxes, of, kinds = np.vstack(boxes), np.concatenate(of), np.concatenate(kinds)
    middle = np.empty((len(boxes), 2))
    for kind in (True, False):
        mine = np.flatnonzero(kinds == kind)
        if not len(mine):
            continue
        group = _clusters(boxes[mine])
        n = int(group.max()) + 1
        lo, hi = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
        np.minimum.at(lo, group, boxes[mine, :2])
        np.maximum.at(hi, group, boxes[mine, 2:])
        middle[mine] = ((lo + hi) / 2)[group]
    first = np.cumsum([0, *(int((of == k).sum()) for k in range(len(pieces)))])
    return [middle[first[k] + body] for k, body in enumerate(out)]


class Heights:
    """The top of a road's ground, under points near a line."""

    def __init__(self, pieces: list[Piece], near: shapely.Geometry):
        tris, far = [], []
        shapely.prepare(near)
        for p in pieces:
            if not p.name.startswith(FLAT) or p.about.get("renderable", True) is False and not p.name.startswith("1"):
                continue
            c = p.xz[p.tri]
            box = shapely.box(*c.min(axis=1).T, *c.max(axis=1).T)
            hit = shapely.intersects(near, box)
            tris.append(p.pos[p.tri[hit]])
            far.append(np.full(int(hit.sum()), p.name.startswith(FAR)))
        self.tri = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        self.far = np.concatenate(far) if far else np.zeros(0, bool)
        self.tree = shapely.STRtree(shapely.polygons(self.tri[:, :, [0, 2]]))

    def __call__(self, xz: np.ndarray) -> np.ndarray:
        """The height at each point, NaN off the ground; the far ground's only where there's no other."""
        out = np.full(len(xz), np.nan)
        if not len(self.tri) or not len(xz):
            return out
        at, k = self.tree.query(shapely.points(xz), predicate="dwithin", distance=ON_BORDER_M)
        a, b, c = np.moveaxis(self.tri[k], 1, 0)
        d = (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (b[:, 2] - a[:, 2]) * (c[:, 0] - a[:, 0])
        ok = np.abs(d) > 1e-6
        at, k, a, b, c, d = at[ok], k[ok], a[ok], b[ok], c[ok], d[ok]
        x, z = xz[at].T
        u = ((x - a[:, 0]) * (c[:, 2] - a[:, 2]) - (z - a[:, 2]) * (c[:, 0] - a[:, 0])) / d
        v = ((b[:, 0] - a[:, 0]) * (z - a[:, 2]) - (b[:, 2] - a[:, 2]) * (x - a[:, 0])) / d
        # The place in the triangle by it, which for a sliver can be far from the point: then it says nothing.
        u, v = np.clip(u, 0, 1), np.clip(v, 0, 1)
        over = np.maximum(u + v, 1.0)
        there = a + (u / over)[:, None] * (b - a) + (v / over)[:, None] * (c - a)
        ok = np.hypot(there[:, 0] - x, there[:, 2] - z) <= 2 * ON_BORDER_M
        at, k, y = at[ok], k[ok], there[ok, 1]
        for far in (True, False):
            pick = self.far[k] == far
            top = np.full(len(xz), -np.inf)
            np.maximum.at(top, at[pick], y[pick])
            out = np.where(np.isfinite(top), top, out)
        return out


class Settled:
    """How far up or down a road's country is moved, by place, for its ground to meet the earlier roads' where they
    meet: all the way on the line between them, and less towards this road, which keeps its place."""

    def __init__(self, road: Road, line: shapely.Geometry, mine: Heights, theirs: Heights):
        self.road, self.half = road.ways(), road.half + KEEP_M
        self.mine, self.theirs = mine, theirs
        shapely.prepare(self.road)
        parts = [shapely.get_coordinates(shapely.segmentize(g, 1.0)) for g in shapely.get_parts(line)
                 if shapely.length(g) > 0]
        self.at = np.vstack(parts) if parts else np.zeros((0, 2))
        gap = theirs(self.at) - mine(self.at)
        ok = np.isfinite(gap)
        self.at, self.gap = self.at[ok], gap[ok]
        from scipy.spatial import cKDTree

        self.tree = cKDTree(self.at) if len(self.at) else None

    def __call__(self, xz: np.ndarray) -> np.ndarray:
        out = np.zeros(len(xz))
        if self.tree is None or not len(xz):
            return out
        far, k = self.tree.query(xz, k=min(4, len(self.at)), distance_upper_bound=FADE_M)
        far, k = far.reshape(len(xz), -1), k.reshape(len(xz), -1)
        near = np.flatnonzero(np.isfinite(far[:, 0]))
        if not len(near):
            return out
        w = 1.0 / np.maximum(far[near], 1e-3)
        w = np.where(np.isfinite(far[near]), w, 0.0)
        gap = (w * self.gap[np.minimum(k[near], len(self.gap) - 1)]).sum(axis=1) / w.sum(axis=1)
        on = far[near, 0] < 1.0  # right by the line: the two grounds themselves, where both are there
        if on.any():
            exact = self.theirs(xz[near[on]]) - self.mine(xz[near[on]])
            gap[on] = np.where(np.isfinite(exact), exact, gap[on])
        to_road = np.maximum(shapely.distance(self.road, shapely.points(xz[near])) - self.half, 0.0)
        to_line = far[near, 0]
        to_line = np.where(to_line < 1.0, 0.0, to_line)
        share = to_road / np.maximum(to_road + to_line, 1e-6) * np.clip(1.0 - to_line / FADE_M, 0.0, 1.0)
        out[near] = gap * share
        return out


def hems(p: Piece, country: Country) -> Piece | None:
    """A strip hanging under a ground mesh's edges along the border, seen from both sides."""
    if not len(country.pieces) or not len(p.tri):
        return None
    edges = np.concatenate([p.tri[:, [0, 1]], p.tri[:, [1, 2]], p.tri[:, [2, 0]]])
    _, first, many = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    edges = edges[first[many == 1]]
    ends = p.xz[edges]
    _, off = country.tree.query_nearest(shapely.points(ends.reshape(-1, 2)), return_distance=True, all_matches=False)
    middle = country.tree.query_nearest(shapely.points(ends.mean(axis=1)), return_distance=True, all_matches=False)[1]
    on = (off.reshape(-1, 2) < ON_BORDER_M).all(axis=1) & (middle < ON_BORDER_M)
    if not on.any():
        return None
    edges = edges[on]
    top = edges.ravel()
    pos = np.vstack([p.pos[top], p.pos[top] - [0.0, FAR_GROUND_M if p.name.startswith(FAR) else NEAR_GROUND_M, 0.0]])
    n = len(top)
    a, b = np.arange(0, n, 2), np.arange(1, n, 2)
    front = np.vstack([np.column_stack([a, b, b + n]), np.column_stack([a, b + n, a + n])])
    return Piece("", p.material, pos, np.vstack([p.extra[top], p.extra[top]]), np.vstack([front, front[:, ::-1]]),
                 {**p.about, "cast_shadows": False})
