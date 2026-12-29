"""Ground other than the road, cut into the verge and terrain already built: a race track's pit lane, the link of another
layout, a gravel trap (`core.race.Patch`).

The road, its verge and the terrain are built first, as for any road. Then `cut` takes the ground's triangles under and
round the patches out of their meshes and puts back the same ground, divided along the patches' outlines:

- All the lines there (the triangles' own edges, the outlines, and a GRID_M grid, or a patch's own `folds`, that gives
  its surface its shape) are noded together, so every piece shares its corners with its neighbours, and the outer edge is the untouched
  triangles' own. No gap or T-junction can open.
- A patch's pieces take its material, KEY and height. Where it meets the road's edge it's the road's own height there,
  easing into its own over JOIN_M.
- The ground round it eases from the patch's height at its outline to its own over EASE_M, less where the road is near:
  the road's edge never moves.
- With `drive_height`, the patch's top is only seen, and an unseen surface under it is driven on (a gravel trap's, which
  the wheels sink into). At the outline the two are one.

A place in two patches is the later one's. The road itself is never cut.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import shapely
import shapely.affinity
from scipy.spatial import cKDTree

from mapcreator.core.along import Along
from mapcreator.core.in_parts import in_parts
from mapcreator.core.mesh import orient_up
from mapcreator.core.scene import MAX_VERTICES, Z_SIGN, LocalFrame, Mesh
from mapcreator.core.unique_rows import unique_rows

GROUND = ("1GRASS_V", "1GRASS_T")  # the verge's and terrain's meshes
GRID_M = 4.0  # between a patch's inner points
EASE_M = 6.0
JOIN_M = 4.0
ROAD_NEAR_M = 0.05  # closer than this to the road's outline is on it
SNAP_M = 1e-4  # corners are noded on this grid
MIN_AREA_M2 = 1e-6  # smaller pieces are slivers of the noding


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _region(positions: np.ndarray, frame: LocalFrame) -> np.ndarray:
    """(easting, northing) of AC positions, from the frame's origin: small numbers, for precision."""
    return np.column_stack([positions[:, 0], Z_SIGN * positions[:, 2]]).astype(float)


def _grid_lines(area: shapely.Geometry) -> list[shapely.Geometry]:
    x0, y0, x1, y1 = area.bounds
    xs = np.arange(np.floor(x0 / GRID_M), np.ceil(x1 / GRID_M) + 1) * GRID_M
    ys = np.arange(np.floor(y0 / GRID_M), np.ceil(y1 / GRID_M) + 1) * GRID_M
    lines = [shapely.LineString([(x, y0 - 1), (x, y1 + 1)]) for x in xs]
    lines += [shapely.LineString([(x0 - 1, y), (x1 + 1, y)]) for y in ys]
    within = in_parts(lambda some: shapely.intersection(some, area), np.array(lines, dtype=object), rows=50)
    return [g for g in within if not g.is_empty]


def _triangles(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The faces divided into triangles: their corners, and which face each is of."""
    parts, of = shapely.get_parts(shapely.constrained_delaunay_triangles(faces), return_index=True)
    real = shapely.area(parts) > 1e-9
    return shapely.get_coordinates(parts[real]).reshape(-1, 4, 2)[:, :3], of[real]


def _middles(faces: np.ndarray, corners: np.ndarray, face_of: np.ndarray) -> np.ndarray:
    """A point well inside each face, the middle of its largest triangle (`_triangles`). `point_on_surface` may fall in
    a spike the noding left, as thin as its grid and in no old triangle: a hole of 0.2 m² beside the Nürburgring."""
    xy = shapely.get_coordinates(shapely.point_on_surface(faces))
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    order = np.argsort(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), kind="stable")  # so a face's largest comes last
    xy[face_of[order]] = corners[order].mean(axis=1)
    return shapely.points(xy)


def _overlaps(shapes: np.ndarray, zone: shapely.Geometry) -> np.ndarray:
    """Which of the shapes share ground with `zone` (prepared), not only an edge or a corner. Only those across its
    outline take the slow test."""
    hit = np.zeros(len(shapes), bool)
    near = np.flatnonzero(shapely.intersects(zone, shapes))
    within = shapely.contains_properly(zone, shapes[near]) & (shapely.area(shapes[near]) > 0)
    hit[near[within]] = True
    hit[near[~within]] = shapely.relate_pattern(shapes[near[~within]], zone, "T********")
    return hit


def shapes(patches: Sequence, tarmac: shapely.Geometry) -> list[shapely.Geometry]:
    """Each patch's outline less the road and every later patch."""
    out, taken = [], tarmac
    for p in reversed(patches):
        shape = shapely.make_valid(p.outline).difference(taken)
        out.append(shapely.union_all([g for g in shapely.get_parts(shape) if g.geom_type == "Polygon"
                                      and g.area > 0.01]))
        taken = shapely.union(taken, p.outline)
    return out[::-1]


def cut(meshes: list[Mesh], patches: Sequence, frame: LocalFrame, ground: Callable, tarmac: shapely.Geometry,
        outlines: list[shapely.Geometry] | None = None) -> tuple[list[Mesh], list[Mesh]]:
    """(`meshes` with the patches cut out of their ground, the patches' own meshes). `ground` is the built surface's
    height at (e, n) and `tarmac` the road's outline, both in the region's metres, and `outlines` the patches' `shapes`
    where they're known."""
    if not patches:
        return meshes, []
    move = (-frame.e0, -frame.n0)

    def local(g):
        return shapely.affinity.translate(g, *move)

    road = local(tarmac)
    mine = [local(g) for g in (shapes(patches, tarmac) if outlines is None else outlines)]
    whole = shapely.union_all(mine)
    if whole.is_empty:
        return meshes, []
    zone = whole.buffer(EASE_M, quad_segs=4).simplify(0.05).difference(road)
    shapely.prepare(zone)

    # The ground's triangles that reach into the zone, with their corners, normals and texture coordinates.
    kept, source, tri_xy, tri_h, tri_n, tri_uv = [], [], [], [], [], []
    for k, m in enumerate(meshes):
        if not m.name.startswith(GROUND) or not len(m.triangles):
            kept.append(m)
            continue
        t = np.asarray(m.triangles)
        xy = _region(m.positions, frame)
        hit = _overlaps(shapely.polygons(xy[t][:, [0, 1, 2, 0]]), zone)
        if not hit.any():
            kept.append(m)
            continue
        if not hit.all():
            used, again = np.unique(t[~hit], return_inverse=True)
            kept.append(replace(m, positions=m.positions[used], normals=m.normals[used], uvs=m.uvs[used],
                                triangles=again.reshape(-1, 3)))
        source += [k] * int(hit.sum())
        tri_xy.append(xy[t[hit]])
        tri_h.append(m.positions[t[hit], 1].astype(float))
        tri_n.append(m.normals[t[hit]].astype(float))
        tri_uv.append(m.uvs[t[hit]].astype(float))
    if not source:
        return meshes, []
    source = np.array(source)
    tri_xy, tri_h, tri_n, tri_uv = (np.concatenate(a) for a in (tri_xy, tri_h, tri_n, tri_uv))

    old = shapely.polygons(tri_xy[:, [0, 1, 2, 0]])
    lines = list(shapely.boundary(old)) + [g.boundary for g in (*mine, zone) if not g.is_empty]
    folded = [(g, p.folds) for g, p in zip(mine, patches) if getattr(p, "folds", None) and not g.is_empty]
    lines += _grid_lines(zone.difference(shapely.union_all([g for g, _ in folded])) if folded else zone)
    for g, folds in folded:
        lines += [x for x in shapely.intersection([local(f) for f in folds], g) if not x.is_empty]
    # The two largest sums of a race track's build, side by side.
    with ThreadPoolExecutor(1) as pool:
        whole_of_old = pool.submit(shapely.union_all, old, grid_size=SNAP_M)
        # A patch's outline may run on over the road or past the terrain's edge: the pieces there are in no old triangle.
        noded = shapely.union_all(shapely.get_parts(np.array(lines, dtype=object)), grid_size=SNAP_M)
        taken = whole_of_old.result()
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    faces = faces[shapely.area(faces) > MIN_AREA_M2]
    corners, face_of = _triangles(faces)
    inside = _middles(faces, corners, face_of)
    # Which old triangle each piece is of, and which patch's.
    tree = shapely.STRtree(old)
    of = np.full(len(faces), -1)
    a, b = tree.query(inside, predicate="intersects")
    of[a] = b
    owner = np.full(len(faces), -1)
    pieces = shapely.STRtree(inside)
    for k, g in enumerate(mine):
        if not g.is_empty:
            owner[pieces.query(g, predicate="contains")] = k

    ours = of[face_of] >= 0
    corners, face_of = corners[ours], face_of[ours]
    # An old corner is itself again, not its place on the noding's grid: the triangles beside it still have it.
    olds = tri_xy.reshape(-1, 2)
    far, at = cKDTree(olds).query(corners.reshape(-1, 2), distance_upper_bound=1.5 * SNAP_M)
    flat = corners.reshape(-1, 2).copy()
    near = np.isfinite(far)
    flat[near] = olds[at[near]]
    nodes, node = unique_rows(np.rint(flat * 1e5).astype(np.int64), return_inverse=True)
    nodes, node = nodes / 1e5, node.reshape(-1, 3)

    # Everything a piece's corner had in the old ground, from the old triangle it was in.
    p = nodes[node]
    t = tri_xy[of[face_of]]
    d = np.linalg.det(np.stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]], axis=2))
    rel = p - t[:, :1]
    w1 = (rel[..., 0] * (t[:, 2, 1] - t[:, 0, 1])[:, None] - rel[..., 1] * (t[:, 2, 0] - t[:, 0, 0])[:, None]) / d[:, None]
    w2 = (rel[..., 1] * (t[:, 1, 0] - t[:, 0, 0])[:, None] - rel[..., 0] * (t[:, 1, 1] - t[:, 0, 1])[:, None]) / d[:, None]
    weight = np.stack([1 - w1 - w2, w1, w2], axis=2)  # (pieces, corner, old corner)
    was = np.zeros(len(nodes))
    was[node.ravel()] = np.einsum("ijk,ik->ij", weight, tri_h[of[face_of]]).ravel()
    normal = np.zeros((len(nodes), 3))
    normal[node.reshape(-1)] = np.einsum("ijk,ikl->ijl", weight, tri_n[of[face_of]]).reshape(-1, 3)
    uv = np.einsum("ijk,ikl->ijl", weight, tri_uv[of[face_of]])

    # Heights: the patches', joined to the road's edge, and the ground's round them.
    pts = shapely.points(nodes)
    outline = taken.boundary
    for g in (road, whole, outline):  # asked about every corner: many times faster on a large paddock
        shapely.prepare(g)
    from_road = _nearest_on(road)
    by_whole = shapely.dwithin(whole, pts, EASE_M)
    # Asked only where it's used: round the patches, and on the road's edge.
    to_road = np.full(len(nodes), 1e9)
    if not road.is_empty:
        asked = np.flatnonzero(by_whole | shapely.dwithin(road, pts, ROAD_NEAR_M))
        to_road[asked] = from_road(pts[asked])[0]

    def built(xy):
        return np.asarray(ground(xy[:, 0] + frame.e0, xy[:, 1] + frame.n0), dtype=float) - frame.h0

    def surface(k, which, xy):
        """Patch k's height (`which`: "height" or "drive_height") at `xy`, joined to the road's edge."""
        h = np.asarray(getattr(patches[k], which)(xy[:, 0] + frame.e0, xy[:, 1] + frame.n0), dtype=float) - frame.h0
        if mine[k].distance(road) < ROAD_NEAR_M:
            q = shapely.points(xy)
            join = np.flatnonzero(shapely.dwithin(road, q, JOIN_M))
            if len(join):
                away = from_road(q[join])[0]
                on = shapely.get_coordinates(in_parts(lambda some: shapely.shortest_line(some, road), q[join]))[1::2]
                edge = built(on)
                own = np.asarray(getattr(patches[k], which)(on[:, 0] + frame.e0, on[:, 1] + frame.n0), float) - frame.h0
                step = np.where(np.isfinite(edge) & np.isfinite(own), edge - own, 0.0)
                h[join] += step * (1 - _smooth(away / JOIN_M))
        return h

    top = was.copy()
    whose = np.full(len(nodes), -1)
    near_by = shapely.STRtree(pts)
    for k, g in enumerate(mine):  # a corner on two patches' outlines is the later one's
        if not g.is_empty:
            whose[near_by.query(g, predicate="dwithin", distance=2 * SNAP_M)] = k
    for k in np.unique(whose[whose >= 0]):
        on = np.flatnonzero(whose == k)
        h = surface(k, "height", nodes[on])
        top[on] = np.where(np.isfinite(h), h, was[on])
    round_ = np.flatnonzero((whose < 0) & by_whole)
    if len(round_):
        from_edge, edge = _nearest_on(whole)(pts[round_])
        step = np.zeros(len(edge))
        near_k = _nearest_of(mine, edge)
        for k in np.unique(near_k):
            sel = near_k == k
            step[sel] = surface(k, "height", edge[sel]) - built(edge[sel])
        share = to_road[round_] / np.maximum(to_road[round_] + from_edge, 1e-9)
        top[round_] += np.where(np.isfinite(step), step, 0.0) * share * (1 - _smooth(from_edge / EASE_M))
    # The road's edge, and the outer edge of what was taken up, stay put.
    rim = shapely.dwithin(outline, pts, 2 * SNAP_M) & (whose < 0)
    still = (to_road < ROAD_NEAR_M) | (rim & ~shapely.dwithin(zone, pts, SNAP_M))
    top[still] = was[still]

    def positions(h):
        return np.column_stack([nodes[:, 0], h, Z_SIGN * nodes[:, 1]])

    moved = np.abs(top - was) > 1e-4
    lit = _normals(positions(top), node)
    # Shading changes only where the ground did.
    touched = np.zeros(len(nodes), bool)
    touched[node[moved[node].any(axis=1)].ravel()] = True
    outer = shapely.dwithin(outline, pts, 2 * SNAP_M)
    touched &= ~outer
    normal = np.where(touched[:, None], lit, normal)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)

    piece_owner, piece_source = owner[face_of], source[of[face_of]]
    for k in np.unique(piece_source[piece_owner < 0]):
        m, sel = meshes[k], (piece_owner < 0) & (piece_source == k)
        kept += _parts(f"{m.name}_C", m.material, positions(top), node[sel], uv[sel], normal, like=m)
    made = []
    for k, patch in enumerate(patches):
        sel = piece_owner == k
        if not sel.any():
            continue
        flat_uv = _texture(patch, nodes[node[sel]], frame)
        under = patch.drive_height is not None
        made += _parts(f"PATCH_{k:02d}" if under or not patch.key else f"1{patch.key}_P{k:02d}", patch.material,
                       positions(top), node[sel], flat_uv, normal)
        if under:
            drive = top.copy()
            own = np.unique(node[sel])
            low = surface(k, "drive_height", nodes[own])
            deep = shapely.distance(mine[k].boundary, pts[own])
            low = np.where(np.isfinite(low) & (deep > 2 * SNAP_M), np.minimum(low, top[own]), top[own])
            drive[own] = low
            made += [replace(x, renderable=False, cast_shadows=False) for x in
                     _parts(f"1{patch.key}_P{k:02d}", patch.material, positions(drive), node[sel], flat_uv, normal)]
    return kept, made


def _stretches(shapes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every straight stretch of the shapes' outlines, and which shape each is of."""
    rings, shape_of = shapely.get_parts(shapely.boundary(shapes), return_index=True)
    xy, of = shapely.get_coordinates(rings, return_index=True)
    on = np.flatnonzero(of[1:] == of[:-1])
    return shapely.linestrings(np.stack([xy[on], xy[on + 1]], axis=1)), shape_of[of[on]]


def _nearest_of(shapes: list[shapely.Geometry], xy: np.ndarray) -> np.ndarray:
    """Which of the shapes is nearest each place: the first of several as near, or that it's in."""
    points, shapes = shapely.points(xy), np.array(shapes, dtype=object)
    out = np.full(len(xy), len(shapes))
    at, which = shapely.STRtree(shapes).query(points, predicate="intersects")
    np.minimum.at(out, at, which)
    rest = np.flatnonzero(out == len(shapes))
    stretches, of = _stretches(shapes)
    at, which = shapely.STRtree(stretches).query_nearest(points[rest])
    np.minimum.at(out, rest[at], of[which])
    return out


def _nearest_on(area: shapely.Geometry) -> Callable:
    """points -> (how far each is from `area`, the nearest place on it), as `shapely.distance` and `shortest_line` give
    but quick for a long outline and many points: only the outline's nearest stretch is measured."""
    stretches, _ = _stretches(np.array([area], dtype=object))
    tree = shapely.STRtree(stretches)
    shapely.prepare(area)

    def ask(points):
        (_, k), d = tree.query_nearest(points, return_distance=True, all_matches=False)  # one for each point
        return np.column_stack([k, d])

    def nearest(points):
        far, at = np.zeros(len(points)), shapely.get_coordinates(points)
        outside = np.flatnonzero(~shapely.intersects(area, points))
        if len(outside):
            k, d = in_parts(ask, points[outside]).T
            far[outside] = d
            at[outside] = shapely.get_coordinates(shapely.shortest_line(points[outside], stretches[k.astype(int)]))[1::2]
        return far, at

    return nearest


def _normals(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    from mapcreator.core.mesh import _vertex_normals

    return _vertex_normals(pos, tri)


def _texture(patch, corners: np.ndarray, frame: LocalFrame) -> np.ndarray:
    """Texture coordinates for a patch's pieces, corner by corner: along its centreline where it's a road, u across it
    from its left edge and v along; else laid flat."""
    if patch.centreline is None:
        return corners / patch.repeat_m
    line = shapely.LineString(np.asarray(patch.centreline, dtype=float) - [frame.e0, frame.n0])
    along = Along(shapely.get_coordinates(line))(corners.reshape(-1, 2))
    a = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(along - 0.25, 0.0)))
    b = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(along + 0.25, line.length)))
    way, rel = b - a, corners.reshape(-1, 2) - a
    left = (way[:, 0] * rel[:, 1] - way[:, 1] * rel[:, 0]) / np.maximum(np.hypot(*way.T), 1e-9)
    half = np.asarray(patch.half_width if patch.half_width is not None else patch.repeat_m / 2, dtype=float)
    if half.ndim:
        half = np.interp(along, np.linspace(0, line.length, len(half)), half)
    return np.column_stack([0.5 - left / (2 * half), along / patch.repeat_m]).reshape(corners.shape)


def _parts(name: str, material: str, pos: np.ndarray, tri: np.ndarray, uv: np.ndarray, normal: np.ndarray,
           like: Mesh | None = None) -> list[Mesh]:
    """Meshes of `tri` (into `pos`), with a texture coordinate per corner, each under the vertex limit."""
    out = []
    room = MAX_VERTICES // 3
    for i in range(0, len(tri), room):
        t, u = tri[i:i + room], uv[i:i + room]
        t2 = orient_up(pos, t)
        flip = (t2 != t).any(axis=1)
        u = np.where(flip[:, None, None], u[:, [0, 2, 1]], u)
        key = np.column_stack([t2.ravel(), np.round(u.reshape(-1, 2) * 1e4).astype(np.int64)])
        _, first, again = unique_rows(key, return_index=True, return_inverse=True)
        at = t2.ravel()[first]
        m = Mesh(name + (f"_{i // room}" if len(tri) > room else ""), material, pos[at].astype(np.float32),
                 normal[at].astype(np.float32), u.reshape(-1, 2)[first].astype(np.float32), again.reshape(-1, 3))
        if like is not None:
            m = replace(m, renderable=like.renderable, lod_out_m=like.lod_out_m, cast_shadows=like.cast_shadows)
        out.append(m)
    return out
