"""The terrain corridor: how far it reaches, how coarse it gets, and that it covers the ground without holes."""

import numpy as np
import pytest
import shapely
from scipy.spatial import Delaunay, cKDTree

from mapcreator.core import centreline as cl
from mapcreator.core import mesh
from mapcreator.core import section as sec
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import mesh_stage, profile_stage
from mapcreator.pipeline.mesh_stage import frame_for


def hills(e, n):
    """Rolling ground, so a gap or a fold in the surface would show as a missing or doubled area."""
    e, n = np.asarray(e, float), np.asarray(n, float)
    return 100.0 + 15.0 * np.sin(e / 90.0) * np.cos(n / 120.0)


def _terrain(corridor_m: float):
    t = np.linspace(0, 1200, 80)
    line = cl.smooth(np.column_stack([500000 + t, 5250000 + 30 * np.sin(t / 200)]))
    z = hills(line.xy[:, 0], line.xy[:, 1])
    half = np.full(len(line.s), 3.2)
    sl, sr = sec.half_slopes(np.zeros(len(line.s)))
    rb = mesh.build_ribbon(line.xy, z, line.heading, line.curvature, half, half, sl, sr, hills)
    frame = frame_for(line.xy, z)
    meshes = mesh.terrain_meshes(rb, corridor_m, hills, frame)
    corridor, footprint = mesh.terrain_region(rb, corridor_m)
    return line, frame, meshes, corridor.difference(footprint)


def _triangles(meshes, frame) -> np.ndarray:
    """Every terrain triangle in plan, region coordinates: (n, 3, 2)."""
    out = []
    for m in meshes:
        p = m.positions[m.triangles]
        out.append(np.stack([p[..., 0] + frame.e0, -p[..., 2] + frame.n0], axis=-1))
    return np.vstack(out)


def _plan_area(tris: np.ndarray) -> float:
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    return float(np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])).sum() / 2)


def _uncovered(tris: np.ndarray, region, edge_m: float, step: float = 10.0) -> int:
    """Grid points inside `region` (less a band of `edge_m` at its rim, where the lattice can't follow the
    curved edge) that no triangle covers: holes, or seams between the lattice rings."""
    inner = region.buffer(-edge_m)
    x0, y0, x1, y1 = inner.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    pts = shapely.points(gx.ravel(), gy.ravel())
    pts = pts[shapely.contains(inner, pts)]
    tree = shapely.STRtree(shapely.polygons(np.concatenate([tris, tris[:, :1]], axis=1)))
    hit = np.zeros(len(pts), bool)
    hit[np.unique(tree.query(pts, predicate="intersects")[0])] = True
    return int((~hit).sum())


def test_the_terrain_reaches_the_corridor_edge_with_a_coarse_outer_ring_and_no_holes():
    reach = mesh_stage.TERRAIN_CORRIDOR_M
    line, frame, meshes, region = _terrain(reach)
    pts = np.vstack([m.positions for m in meshes])
    en = np.column_stack([pts[:, 0] + frame.e0, -pts[:, 2] + frame.n0])  # AC x = east, z = -north
    d, _ = cKDTree(line.xy).query(en)
    assert d.max() == pytest.approx(reach, abs=mesh.OUTER_LATTICE_M)  # out to the world's edge, no further
    # Beyond the 16 m ring the lattice is the coarse outer one: few points for a lot of ground.
    outer = (d > mesh.LATTICE[-1][0] + 5) & (d < reach - 5)
    near_spacing = cKDTree(en[outer]).query(en[outer], k=2)[0][:, 1]
    assert np.median(near_spacing) == pytest.approx(mesh.OUTER_LATTICE_M, rel=0.1)
    # One triangulation spans every ring, so the surface covers the corridor, less the road, with no holes or
    # seams where the 16 m and 32 m lattices meet, and no overlaps.
    tris = _triangles(meshes, frame)
    assert _uncovered(tris, region, mesh.OUTER_LATTICE_M) == 0
    assert _plan_area(tris) <= region.area * 1.001
    assert all(len(m.positions) <= mesh.MAX_VERTICES for m in meshes)
    # The ground follows the DEM out there too.
    h = pts[:, 1] + frame.h0
    assert np.abs(h - hills(en[:, 0], en[:, 1])).max() < 0.5


def test_the_dem_is_read_beyond_the_terrain():
    # Terrain points outside the DEM corridor would get no height and be flattened: keep a margin.
    assert profile_stage.CORRIDOR_M >= mesh_stage.TERRAIN_CORRIDOR_M + 50.0


def test_a_narrower_corridor_needs_no_outer_ring():
    line, frame, meshes, region = _terrain(250.0)
    pts = np.vstack([m.positions for m in meshes])
    en = np.column_stack([pts[:, 0] + frame.e0, -pts[:, 2] + frame.n0])
    d, _ = cKDTree(line.xy).query(en)
    assert d.max() <= 250.0 + 1.0
    tris = _triangles(meshes, frame)
    assert _uncovered(tris, region, mesh.LATTICE[-1][1]) == 0 and _plan_area(tris) <= region.area * 1.001


def _triangulate(ring, others, footprint, corridor, hts=None, faces=False):
    """The terrain's two steps over `ring` (the footprint's outline points) and `others` (lattice points): a Delaunay
    triangulation less what lies inside the footprint, then `mesh._constrain`. Returns both, the second with `faces` as
    well (the steps where outlines cross) or without."""
    pts = np.vstack([ring, others])
    hts = np.arange(len(pts), dtype=float) if hts is None else hts
    tri = Delaunay(pts).simplices
    cen = pts[tri].mean(axis=1)
    keep = shapely.contains_xy(corridor, cen[:, 0], cen[:, 1]) & ~shapely.contains_xy(footprint, cen[:, 0], cen[:, 1])
    return pts, tri[keep], mesh._constrain(pts, hts, tri, keep, corridor, footprint)[:4 if faces else 3]


def test_a_point_near_a_long_outline_edge_no_longer_leaves_a_hole_beside_it():
    # A 10 m outline edge with a lattice point 1 m off its middle: no circle through the edge's ends is empty, so it
    # isn't a Delaunay edge, and the triangles reaching across it to the footprint's far side were dropped.
    ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [0.0, 4.0]])
    footprint = shapely.Polygon(ring)
    others = np.array([[5.0, -1.0], [-20.0, -20.0], [30.0, -20.0], [30.0, 24.0], [-20.0, 24.0]])
    corridor = shapely.box(-20.0, -20.0, 30.0, 24.0)
    region = corridor.difference(footprint)
    pts, plain, (pts2, hts2, tri) = _triangulate(ring, others, footprint, corridor)
    assert _plan_area(pts[plain]) < region.area - 1.0  # the hole beside the edge
    assert _plan_area(pts2[tri]) == pytest.approx(region.area)  # covered exactly: no hole, nothing over the footprint
    assert len(pts2) == len(pts) and np.array_equal(hts2, np.arange(len(pts), dtype=float))  # no new points
    edges = {frozenset(e) for t in tri.tolist() for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    assert all(frozenset((k, (k + 1) % 4)) in edges for k in range(4))  # every outline edge kept


def _covered(pts, tri, region, footprint):
    """The terrain covers `region` (no hole), and lies over `footprint` by no more than a sliver (the overlap)."""
    polys = shapely.polygons(pts[tri])
    cover = shapely.union_all(polys)
    assert region.difference(cover).area < 1e-9
    return cover.intersection(footprint).area


def test_where_two_pieces_outlines_cross_the_terrain_stands_just_inside_both():
    # Two overlapping squares: where their edges cross, the footprint's outline has a corner that's neither's vertex.
    # A terrain point there would meet both edges in a T-junction, which rounding to 32-bit floats opens into a crack,
    # so the terrain's point stands CROSSING_INSET_M inside both edges instead, at the mean of their heights there.
    a = np.array([[0.0, 0.0], [6.0, 0.0], [6.0, 6.0], [0.0, 6.0]])
    b = a + [4.0, 3.0]
    ring = np.vstack([a, b])
    footprint = shapely.union(shapely.Polygon(a), shapely.Polygon(b))
    corridor = shapely.box(-20.0, -20.0, 30.0, 30.0)
    others = np.array([[-20.0, -20.0], [30.0, -20.0], [30.0, 30.0], [-20.0, 30.0]])
    pts, plain, (pts2, hts2, tri) = _triangulate(ring, others, footprint, corridor)
    over = _covered(pts2, tri, corridor.difference(footprint), footprint)
    assert 0 < over < 0.2  # slivers 2 cm wide at the most, along the edges either side of each crossing
    new, new_h = pts2[len(pts):], hts2[len(pts):]
    inset = mesh.CROSSING_INSET_M
    order = np.argsort(new[:, 0])
    assert np.allclose(new[order], [[4 + inset, 6 - inset], [6 - inset, 3 + inset]])
    # (6, 3) is half way along a's edge from point 1 (height 1) to point 2 (height 2), and a third of the way along b's
    # from point 4 (height 4) to point 5 (height 5).
    assert new_h[order][1] == pytest.approx((1.5 + 4 + 1 / 3) / 2)


def test_a_step_where_two_pieces_outlines_cross_is_closed_with_faces():
    """A footpath's corner over its neighbour's skirt, 0.3 m lower: the terrain meets both at the crossing half way up,
    and the sky showed through the gaps, which narrow to nothing at each edge's next point (drawn views, Dec 2026)."""
    a = np.array([[0.0, 0.0], [6.0, 0.0], [6.0, 6.0], [0.0, 6.0]])
    b = a + [4.0, 3.0]
    ring = np.vstack([a, b])
    footprint = shapely.union(shapely.Polygon(a), shapely.Polygon(b))
    corridor = shapely.box(-20.0, -20.0, 30.0, 30.0)
    others = np.array([[-20.0, -20.0], [30.0, -20.0], [30.0, 30.0], [-20.0, 30.0]])

    def faces(step):
        hts = np.r_[np.full(4, 10.0), np.full(4, 10.0 + step), np.full(4, 10.0)]
        *_, (pts2, hts2, _, found) = _triangulate(ring, others, footprint, corridor, hts=hts, faces=True)
        return pts2[len(ring) + 4:], hts2[len(ring) + 4:], found

    new, new_h, found = faces(0.3)
    assert len(found) == 8 and np.allclose(new_h, 10.15)  # two crossings, a face to each piece's edge, and two under b's
    for own, across, on in found.reshape(2, 4, 3, 3)[:, :2].reshape(-1, 3, 3):
        k = np.argmin(np.hypot(*(new - own[:2]).T))
        assert np.allclose(own, [*new[k], new_h[k]])  # from the terrain's own point
        assert np.hypot(*(across - own)[:2]) < 2 * mesh.CROSSING_INSET_M  # up or down to the piece's edge there
        assert abs(across[2] - own[2]) == pytest.approx(0.15)
        piece = a if across[2] < own[2] else b
        assert np.hypot(*(piece - on[:2]).T).min() == 0 and on[2] == across[2]  # and along it to its next point
        assert not shapely.contains_xy(footprint, *on[:2])  # the way the terrain goes
    for hung in found.reshape(2, 4, 3, 3)[:, 2:].reshape(2, 6, 3):  # from the crossing to b's corner, 0.3 m deep
        assert np.hypot(*(hung[:, :2] - b[0]).T).min() == 0
        assert np.ptp(hung[:, 2]) == pytest.approx(0.3) and hung[:, 2].max() == pytest.approx(10.3)
    assert not len(faces(0.01)[2])  # none for a step nobody could see
    drawn, = mesh._step_mesh(found, LocalFrame(0.0, 0.0, 0.0), 8.0)
    drawn.validate()
    assert not drawn.name[0].isdigit() and len(drawn.triangles) == 16  # for the eye only, seen from both sides
    # Those hung from a footpath's edge, or ending on it, are drawn in its paving.
    corner = LocalFrame(0.0, 0.0, 0.0).to_ac(*b.T, np.full(4, 10.3))
    path = mesh._mesh("1FOOTWAY_000A", "footpath_asphalt", corner, np.array([[0, 1, 2], [0, 2, 3]]), corner[:, [0, 2]])
    dressed = [path, drawn]
    mesh.dress_steps(dressed)
    assert [(m.name, m.material, len(m.triangles)) for m in dressed[1:]] == [
        ("GROUND_STEPS_ASPHALT", "footpath_asphalt", 12), ("GROUND_STEPS", "terrain", 4)]
    for m in dressed[1:]:
        m.validate()
    assert mesh._step_mesh(found[:0], LocalFrame(0.0, 0.0, 0.0), 8.0) == []


def corner(radius, width_m, columns):
    """A strip `width_m` wide round the inside of a right-angled corner: its lines of points, from the kerb inwards."""
    turn = np.radians(np.linspace(0.0, 90.0, 10))
    kerb, inwards = radius * np.column_stack([np.sin(turn), 1.0 - np.cos(turn)]), np.column_stack([-np.sin(turn), np.cos(turn)])
    return [kerb + inwards * w for w in np.linspace(0.0, width_m, columns)]


def test_a_strip_round_a_gentle_corner_takes_the_ground_inside_its_outline():
    lines = corner(8.0, 3.0, 3)
    assert np.array_equal(mesh.strip_patch(lines), np.vstack([lines[0], lines[-1][::-1]]))


@pytest.mark.parametrize("columns", [2, 4])
def test_a_strip_round_a_corner_tighter_than_its_width_takes_all_the_ground_its_triangles_cover(columns):
    """Its outline crosses itself, and part of it was left to the terrain, which stood over the kerb."""
    lines = corner(1.0, 3.0, columns)
    kerb = shapely.LineString(lines[0]).buffer(0.3).intersection(shapely.Polygon([*lines[0], (0.0, 1.0)]))
    assert kerb.area > 0.3
    assert shapely.Polygon(np.vstack([lines[0], lines[-1][::-1]])).buffer(0).intersection(kerb).area < 0.9 * kerb.area
    took = mesh.strip_patch(lines)
    assert took.is_valid and took.intersection(kerb).area == pytest.approx(kerb.area, rel=1e-6)
    points = np.stack(lines, axis=1).reshape(-1, 2)
    drawn = shapely.union_all(shapely.polygons(points[mesh._grid_triangles(len(lines[0]), columns)]))
    assert took.symmetric_difference(drawn).area < 1e-6


def test_a_hair_between_two_pieces_edges_is_no_hole_for_the_terrain_and_a_real_hole_is():
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    hair, hole = [(1.0, 1.0), (2.0, 1.0), (1.5, 1.0 + 1e-7)], [(5.0, 5.0), (6.0, 5.0), (6.0, 6.0)]
    got = mesh._no_hairs(shapely.Polygon(square, [hair, hole]))
    assert got.equals(shapely.Polygon(square, [hole]))
    assert mesh._no_hairs(shapely.Polygon(square, [hair])).equals(shapely.Polygon(square))
    apart = shapely.Polygon([(20.0, 0.0), (21.0, 0.0), (21.0, 1.0)])
    both = mesh._no_hairs(shapely.MultiPolygon([shapely.Polygon(square, [hair]), apart]))
    assert both.equals(shapely.MultiPolygon([shapely.Polygon(square), apart]))


def test_a_corner_poking_a_centimetre_into_another_piece_is_the_terrain_s_point_there():
    # b's left corner pokes 1 cm across a's right edge, so its edges cross a's at (6, 2.99) and (6, 3.01), a centimetre
    # from the corner: the terrain takes the corner itself, a point b's mesh has, and adds none.
    a = np.array([[0.0, 0.0], [6.0, 0.0], [6.0, 6.0], [0.0, 6.0]])
    b = np.array([[5.99, 3.0], [8.0, 1.0], [10.0, 3.0], [8.0, 5.0]])
    ring = np.vstack([a, b])
    footprint = shapely.union(shapely.Polygon(a), shapely.Polygon(b))
    corridor = shapely.box(-20.0, -20.0, 30.0, 30.0)
    others = np.array([[-20.0, -20.0], [30.0, -20.0], [30.0, 30.0], [-20.0, 30.0]])
    pts, plain, (pts2, _, tri) = _triangulate(ring, others, footprint, corridor)
    assert len(pts2) == len(pts)  # no new point
    assert 4 in np.unique(tri)  # b's corner
    assert _covered(pts2, tri, corridor.difference(footprint), footprint) < 0.1


def test_terrain_no_outline_edge_crosses_is_left_as_delaunay_made_it():
    ring = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
    footprint = shapely.Polygon(ring)
    corridor = shapely.box(-20.0, -20.0, 24.0, 24.0)
    others = np.array([[-20.0, -20.0], [24.0, -20.0], [24.0, 24.0], [-20.0, 24.0]])
    pts, plain, (pts2, _, tri) = _triangulate(ring, others, footprint, corridor)
    assert len(pts2) == len(pts) and np.array_equal(tri, plain)


def test_should_geos_fail_the_terrain_is_left_as_delaunay_made_it(monkeypatch):
    def fail(geometry):
        raise shapely.errors.GEOSException("TopologyException")

    monkeypatch.setattr(shapely, "constrained_delaunay_triangles", fail)
    ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [0.0, 4.0]])
    others = np.array([[5.0, -1.0], [-20.0, -20.0], [30.0, -20.0], [30.0, 24.0], [-20.0, 24.0]])
    corridor = shapely.box(-20.0, -20.0, 30.0, 24.0)
    pts, plain, (pts2, _, tri) = _triangulate(ring, others, shapely.Polygon(ring), corridor)
    assert len(pts2) == len(pts) and np.array_equal(tri, plain)


def test_the_ground_s_normals_are_shared_where_a_flat_strip_meets_a_steep_bank():
    """In game (New Town, Dec 2026) a low sun drew a hard edge where the strip behind a footpath met a bank."""
    from mapcreator.core.scene import Mesh

    def quad(name, pts):
        pos = np.array(pts, np.float32)
        return mesh._mesh(name, "terrain", pos, np.array([[0, 1, 2], [1, 3, 2]]), pos[:, [0, 2]])

    strip = quad("1GRASS_K000", [(0, 0, 0), (0, 0, 9), (2, 0, 0), (2, 0, 9)])
    bank = quad("1GRASS_T000", [(2, 0, 0), (2, 0, 9), (5, -3, 0), (5, -3, 9)])
    road = quad("1ROAD_000", [(-3, 0, 0), (-3, 0, 9), (0, 0, 0), (0, 0, 9)])
    before = road.normals.copy()
    assert isinstance(strip, Mesh) and mesh.share_ground_normals([strip, bank, road]) == 4
    assert np.allclose(strip.normals[2:], bank.normals[:2])
    assert np.allclose(strip.normals[2:, 1], np.cos(np.radians(22.5)), atol=1e-4)
    assert np.allclose(road.normals, before)


def _beside_a_footpath(dem, **kw):
    """A straight road east, 7 m wide at 10 m, with a kerbed footpath 4 m wide on its left."""
    n = 201
    xy = np.column_stack([np.arange(n, dtype=float), np.zeros(n)])
    half, flat = np.full(n, 3.5), np.zeros(n)
    path = (np.full(n, 4.0), np.full(n, 0.2))
    return mesh.build_ribbon(xy, np.full(n, 10.0), flat, flat, half, half, flat, flat, dem, path_l=path, **kw)


def test_a_footpath_s_bank_runs_out_past_the_skirt_and_keeps_the_ground_s_own_shape():
    """The footpath's height over the ground faded out over the skirt's 4 m or so made two thirds of the steep ground
    behind footpaths (New Town and Summerleas Road, Dec 2026)."""
    def dem(e, n):  # 0.7 m under the footpath's back edge, falling 1 in 10 away from the road
        return 9.5 - 0.1 * np.maximum(np.asarray(n, float) - 7.5, 0.0) + 0.0 * np.asarray(e, float)

    short, rb = _beside_a_footpath(dem), _beside_a_footpath(dem, run_out=True)
    assert short.banks == [] and short.run_out(dem) is dem
    edge = rb.left_cols.start
    i = 100
    assert np.allclose(rb.e, short.e) and np.allclose(rb.n, short.n)
    back = rb.left_cols.stop - 2
    assert rb.h[i, back] == short.h[i, back] == pytest.approx(10.2)
    ground = rb.run_out(dem)
    far = 7.5 + mesh.BANK_RUN * 0.7
    # One even fade from the back edge, over the skirt and on: the DEM's own fall and 1 in 12 more.
    y = np.linspace(rb.n[i, edge], far, 20)
    assert np.allclose(ground(np.full(20, 100.0), y), dem(0.0, y) + 0.7 * (1 - (y - 7.5) / (far - 7.5)), atol=1e-6)
    assert rb.h[i, edge] == pytest.approx(float(ground(np.array([100.0]), rb.n[i:i + 1, edge])[0]))
    assert np.allclose(ground(np.full(3, 100.0), np.array([far, far + 5, -30.0])),
                       dem(0.0, np.array([far, far + 5, -30.0])))
    # Held short by something beside the road, it fades within the skirt as before.
    cap = np.full(len(rb.e), 9.0)
    held = _beside_a_footpath(dem, run_out=True, skirt_cap_l=cap)
    assert held.h[i, edge] == pytest.approx(float(dem(0.0, held.n[i, edge])))
    # Ground above the footpath (a cutting) isn't touched past the skirt.
    assert _beside_a_footpath(lambda e, n: np.full(np.shape(e), 11.0), run_out=True).banks == []


def test_a_circuit_s_bank_runs_out_the_same_either_side_of_its_join():
    a = np.linspace(0.0, 2 * np.pi, 629)
    xy = 100.0 * np.column_stack([np.cos(a), np.sin(a)])
    half, flat = np.full(len(a), 3.5), np.zeros(len(a))
    path = (np.full(len(a), 4.0), np.full(len(a), 0.2))
    # Room beside it to run out everywhere but near one station just past the join.
    cap = np.full(len(a), np.inf)
    cap[3] = 9.0
    rb = mesh.build_ribbon(xy, np.full(len(a), 10.0), a + np.pi / 2, np.full(len(a), 0.01), half, half, flat, flat,
                           lambda e, n: np.full(np.shape(e), 9.4), path_r=path, skirt_cap_r=cap, run_out=True,
                           closed=True)
    (_, lift, far), = rb.banks
    assert far[0] == far[-1] and lift[0] == pytest.approx(lift[-1])
    assert far.max() > 1.0 and np.abs(np.diff(far)).max() <= mesh.BANK_TAPER * 1.2  # held short on both sides of it


def test_a_footpath_s_edge_over_lower_ground_has_a_face_under_it():
    """At a sharp corner one road's footpath runs on over the next road's, a step lower: the sky showed through."""
    def piece(name, material, x0, x1, y, z1=9.0):
        pos = np.array([(x0, y, 0.0), (x0, y, z1), (x1, y, 0.0), (x1, y, z1)], np.float32)
        return mesh._mesh(name, material, pos, np.array([[0, 1, 2], [1, 3, 2]]), pos[:, [0, 2]])

    path = piece("1FOOTWAY_000A", "footpath_asphalt", 0.0, 2.0, 10.0)
    behind = piece("1GRASS_K000", "terrain", 2.0, 5.0, 10.0)  # shares the path's back edge
    lower = piece("1FOOTWAY_001A", "footpath_asphalt", -3.0, 1.0, 9.8)  # the next road's, from under the path's front
    hem, = mesh.ground_hems([path, behind, lower])
    hem.validate()
    assert hem.name == "GROUND_HEMS_ASPHALT" and hem.material == "footpath_asphalt"
    assert len(hem.triangles) == 4  # one edge, two triangles, both ways round
    assert np.allclose(hem.positions[:, 0], 0.0) and np.allclose(np.ptp(hem.positions, axis=0), [0.0, 0.22, 9.0])
    for y in (9.99, 8.0):  # a step too small to see, and ground far under a deck
        assert mesh.ground_hems([path, behind, piece("1GRASS_T000", "terrain", -3.0, 1.0, y)]) == []
    assert mesh.ground_hems([behind]) == []
    # So has the grass's over a side street's ground, drawn as a pale line across it...
    road = piece("1ROAD_000", "road", -6.0, -3.0, 9.8)
    hem, = mesh.ground_hems([road, piece("1GRASS_T000", "terrain", 0.0, 2.0, 10.0), piece("1GRASS_K000", "terrain_street", -3.0, 1.0, 9.8)])
    assert hem.material == "terrain" and len(hem.triangles) == 4
    # ...but not out in the paddocks, where nobody drives by it.
    assert mesh.ground_hems([road, piece("1GRASS_T000", "terrain", 50.0, 52.0, 10.0), piece("1GRASS_K000", "terrain", 47.0, 51.0, 9.8)]) == []


def test_an_upright_bank_between_two_levels_of_a_road_has_its_face(monkeypatch):
    """Two legs of a hairpin road against each other: the bank between them is a line in plan, and the sky showed there."""
    def piece(name, x0, x1, y, material="terrain"):
        pos = np.array([(x0, y, 0.0), (x0, y, 9.0), (x1, y, 0.0), (x1, y, 9.0)], np.float32)
        return mesh._mesh(name, material, pos, np.array([[0, 1, 2], [1, 3, 2]]), pos[:, [0, 2]])

    # The upper road's verge is wide, so the bank is well off its edge; and such a road is often gravel.
    road, upper = piece("1GRAVEL_000", 14.0, 18.0, 10.0, "gravel"), piece("1GRASS_T000", 0.0, 2.0, 10.0)
    hem, = mesh.ground_hems([road, upper, piece("1GRASS_T001", -3.0, 0.01, 4.0)])
    hem.validate()
    assert hem.material == "terrain" and len(hem.triangles) == 4
    assert np.allclose(hem.positions[:, 0], 0.0) and np.allclose(np.ptp(hem.positions, axis=0), [0.0, 6.02, 9.0])
    # Rock, where the track has some: grass doesn't stand on a wall.
    batter = piece("1GRASS_T002C", 30.0, 34.0, 10.0, "terrain_cut")
    hem, = mesh.ground_hems([road, upper, batter, piece("1GRASS_T001", -3.0, 0.01, 4.0)], cut="terrain_cut")
    assert hem.material == "terrain_cut" and len(hem.triangles) == 4
    assert np.allclose(hem.normals, [-1.0, 0.0, 0.0])  # lit as the wall it is
    # The same however few of the ground's triangles are looked through at a time.
    monkeypatch.setattr(mesh, "HEM_TRIANGLES", 1)
    again, = mesh.ground_hems([road, upper, batter, piece("1GRASS_T001", -3.0, 0.01, 4.0)], cut="terrain_cut")
    assert np.array_equal(again.positions, hem.positions) and np.array_equal(again.normals, hem.normals)
    # Not where the lower ground runs on under it, nor over a road or at a tunnel's mouth, nor off a cliff.
    for lower in (piece("1GRASS_T001", -3.0, 1.0, 4.0), piece("1ROAD_001", -3.0, 0.01, 4.0, "road"),
                  piece("1GRASS_TU00", -3.0, 0.01, 4.0), piece("1GRASS_T001", -3.0, 0.01, -8.0)):
        assert mesh.ground_hems([road, upper, lower]) == []


def test_ground_that_folds_over_itself_shows_its_other_side_too():
    """A verge that doubles back a few centimetres as it steps up, at a side road's mouth: every triangle faces up, and
    the one between the two layers shows the road its back."""
    pos = np.array([(0.0, 9.0, 0.0), (0.0, 9.0, 3.0), (2.0, 9.0, 0.0), (2.0, 9.0, 3.0),  # up to 2.0...
                    (1.9, 9.2, 0.0), (1.9, 9.2, 3.0), (4.0, 9.2, 0.0), (4.0, 9.2, 3.0)], np.float32)  # ...on from 1.9
    tri = np.array([[0, 1, 2], [1, 3, 2], [2, 4, 3], [3, 4, 5], [4, 5, 6], [5, 7, 6]])
    a, b = (pos[tri[:, k]] - pos[tri[:, 0]] for k in (1, 2))
    tri[a[:, 2] * b[:, 0] < a[:, 0] * b[:, 2]] = tri[a[:, 2] * b[:, 0] < a[:, 0] * b[:, 2]][:, ::-1]  # all face up
    road = mesh._mesh("1ROAD_000", "road", pos[:4] - np.float32([2.0, 0.0, 0.0]), tri[:2], pos[:4, [0, 2]])
    hem, = mesh.ground_hems([road, mesh._mesh("1GRASS_J000", "grass", pos, tri, pos[:, [0, 2]])])
    hem.validate()
    corners = hem.positions[hem.triangles]
    down = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 1] < 0
    middle = np.ptp(corners[:, :, 0], axis=1) < 0.11
    assert (middle & down).sum() == 2 and hem.material == "grass"
