"""Pit lanes, gravel traps and links cut into the ground (`core.ground_patches`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import ground_patches, race
from mapcreator.core.mesh import _grid_triangles, _mesh
from mapcreator.core.scene import LocalFrame

E0, N0, H0 = 5000.0, 9000.0, 10.0
FRAME = LocalFrame(E0, N0, H0)
N, STEP = 31, 4.0  # a 120 m square of ground


def _ground(e, n):
    return np.sin((np.asarray(e, float) - E0) / 20.0) + H0


def _terrain():
    x, y = np.meshgrid(np.arange(N) * STEP, np.arange(N) * STEP, indexing="ij")
    pos = np.column_stack([x.ravel(), (_ground(x + E0, y) - H0).ravel(), -y.ravel()])
    return _mesh("1GRASS_T000", "terrain", pos, _grid_triangles(N, N), pos[:, [0, 2]] / 8)


def _area(meshes):
    t = np.concatenate([m.positions.astype(float)[np.asarray(m.triangles)] for m in meshes])
    return float(np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 1]).sum() / 2)


def _open_edges(meshes):
    """Edges only one triangle has, corners matched to the millimetre, as ((x, z), (x, z))."""
    count = {}
    for m in meshes:
        at = [tuple(p) for p in np.round(m.positions.astype(float)[:, [0, 2]], 3).tolist()]
        for a, b, c in np.asarray(m.triangles).tolist():
            for i, j in ((a, b), (b, c), (c, a)):
                key = tuple(sorted((at[i], at[j])))
                count[key] = count.get(key, 0) + 1
    return [k for k, v in count.items() if v == 1]


def _patch(outline, height, **kw):
    return race.Patch("a", outline, lambda e, n: np.zeros(np.shape(e)) + height, "SAND", "sand", **kw)


OUTLINE = shapely.Polygon([(5030.3, 9020.7), (5061.0, 9025.0), (5055.0, 9070.2), (5033.0, 9060.0)])


def test_the_ground_is_shared_out_with_no_hole_or_overlap():
    kept, made = ground_patches.cut([_terrain()], [_patch(OUTLINE, 10.8)], FRAME, _ground, shapely.Polygon())
    side = (N - 1) * STEP
    assert _area(kept + made) == pytest.approx(side**2, abs=0.05)
    assert _area(made) == pytest.approx(OUTLINE.area, abs=0.05)
    # Nothing is open but the ground's own outer edge.
    for a, b in _open_edges(kept + made):
        assert any(abs(a[k] - v) < 0.01 and abs(b[k] - v) < 0.01 for k, v in ((0, 0.0), (0, side), (1, 0.0), (1, -side)))
    assert all("SAND" in m.name for m in made)


def test_a_patch_has_its_own_height_and_the_ground_eases_to_it():
    kept, made = ground_patches.cut([_terrain()], [_patch(OUTLINE, 10.8)], FRAME, _ground, shapely.Polygon())
    top = np.concatenate([m.positions[:, 1] for m in made])
    assert np.allclose(top, 0.8, atol=1e-3)
    pos = np.concatenate([m.positions.astype(float) for m in kept])
    gap = shapely.distance(shapely.points(pos[:, 0] + E0, N0 - pos[:, 2]), OUTLINE)
    far = gap > ground_patches.EASE_M
    # Away from it the ground is as it was, on its own triangles.
    assert np.allclose(pos[far, 1], _ground(pos[far, 0] + E0, 0) - H0, atol=0.02)
    assert np.allclose(pos[gap < 0.001, 1], 0.8, atol=1e-3)


def test_a_drive_height_gives_a_seen_top_and_an_unseen_surface_that_meet_at_the_outline():
    patch = _patch(OUTLINE, 10.8, drive_height=lambda e, n: np.zeros(np.shape(e)) + 10.7)
    _, made = ground_patches.cut([_terrain()], [patch], FRAME, _ground, shapely.Polygon())
    seen = [m for m in made if m.name.startswith("PATCH_")]
    driven = [m for m in made if m.name.startswith("1SAND_")]
    assert seen and driven and len(seen) + len(driven) == len(made)
    assert all(m.renderable for m in seen) and not any(m.renderable for m in driven)
    pos = np.concatenate([m.positions.astype(float) for m in driven])
    edge = shapely.distance(shapely.points(pos[:, 0] + E0, N0 - pos[:, 2]), OUTLINE.exterior) < 0.001
    assert edge.any() and np.allclose(pos[edge, 1], 0.8, atol=1e-3)
    assert np.allclose(pos[~edge, 1], 0.7, atol=1e-3)


def test_the_road_is_never_cut_and_its_edge_never_moves():
    road = shapely.box(E0 + 20, N0, E0 + 40, N0 + 120)
    kept, made = ground_patches.cut([_terrain()], [_patch(OUTLINE, 10.8)], FRAME, _ground, road)
    assert _area(made) == pytest.approx(OUTLINE.difference(road).area, abs=0.05)
    pos = np.concatenate([m.positions.astype(float) for m in kept + made])
    on_edge = np.abs(pos[:, 0] - 40.0) < 0.001
    assert np.allclose(pos[on_edge, 1], _ground(E0 + 40, 0) - H0, atol=0.02)


def test_the_later_patch_has_a_place_in_two():
    later = race.Patch("b", shapely.box(5050, 9030, 5080, 9050), lambda e, n: np.zeros(np.shape(e)) + 10.8, "RUNOFF",
                       "tarmac")
    _, made = ground_patches.cut([_terrain()], [_patch(OUTLINE, 10.8), later], FRAME, _ground, shapely.Polygon())
    assert _area([m for m in made if "RUNOFF" in m.name]) == pytest.approx(600.0, abs=0.05)
    assert _area([m for m in made if "SAND" in m.name]) == pytest.approx(OUTLINE.difference(later.outline).area, abs=0.05)


def test_the_nearest_place_on_an_outline_is_shapelys_own():
    ring = shapely.Point(0, 0).buffer(20).difference(shapely.Point(0, 0).buffer(12))
    area = ring.union(shapely.Point(60, 5).buffer(9))
    pts = shapely.points(np.random.default_rng(3).uniform(-40, 90, (400, 2)))
    far, at = ground_patches._nearest_on(area)(pts)
    assert np.allclose(far, shapely.distance(area, pts))
    assert np.allclose(at, shapely.get_coordinates(shapely.shortest_line(pts, area))[1::2])


def test_a_patch_with_folds_is_shaped_along_them_and_not_the_grid():
    rows = [shapely.LineString([(5030 + k, 9010), (5030 + k, 9080)]) for k in range(1, 30, 3)]
    kept, made = ground_patches.cut([_terrain()], [_patch(OUTLINE, 10.8, folds=rows)], FRAME, _ground, shapely.Polygon())
    side = (N - 1) * STEP
    assert _area(kept + made) == pytest.approx(side**2, abs=0.05)
    x = np.concatenate([m.positions[:, 0] for m in made])
    inner = x[(x > 32) & (x < 54)]
    assert {31.0, 34.0, 37.0} & set(np.round(inner + 0.0, 3).tolist())
    for a, b in _open_edges(kept + made):
        assert any(abs(a[k] - v) < 0.01 and abs(b[k] - v) < 0.01 for k, v in ((0, 0.0), (0, side), (1, 0.0), (1, -side)))


def test_quick_answers_are_the_slow_ones():
    rng = np.random.default_rng(2)
    shapes = [shapely.Point(x, y).buffer(r) for x, y, r in rng.uniform((0, 0, 2), (100, 100, 15), (12, 3))]
    shapes += [shapely.box(0, 0, 10, 10), shapely.Polygon(), shapely.box(10, 0, 20, 10)]  # two that share an edge
    at = np.vstack([rng.uniform(-20, 120, (400, 2)), [[10.0, y] for y in range(11)]])
    away = shapely.distance(np.array(shapes)[:, None], shapely.points(at))
    np.testing.assert_array_equal(ground_patches._nearest_of(shapes, at), np.nanargmin(away, axis=0))
    zone = shapely.union_all(shapes[:6])
    shapely.prepare(zone)
    boxes = shapely.box(*(np.vstack([at, [[*zone.bounds[2:]]]]).T), *(np.vstack([at, [[*zone.bounds[2:]]]]).T + 6))
    np.testing.assert_array_equal(ground_patches._overlaps(boxes, zone), shapely.relate_pattern(boxes, zone, "T********"))
    touching = shapely.box(20, 0, 30, 10)
    assert not ground_patches._overlaps(np.array([touching]), shapes[-1]).any()


def test_a_piece_with_a_spike_in_it_is_known_for_the_ground_it_came_from():
    """A piece beside the Nürburgring, as cut: the noding left it a spike thinner than its grid, and the point that said
    which old triangle it was of fell in there, outside them all."""
    old = shapely.Polygon([(-3050.43677, 1807.20654), (-3050.5083, 1806.20056), (-3048.51343, 1806.05737)])
    piece = shapely.Polygon([(-3048.8789, 1806.2757), (-3048.5134, 1806.0574), (-3050.5083, 1806.2006),
                             (-3050.4647, 1806.8144), (-3050.5063, 1806.2271)])
    square = shapely.box(0, 0, 4, 1)
    faces = np.array([square, piece, square])
    inside = ground_patches._middles(faces, *ground_patches._triangles(faces))
    assert not old.contains(shapely.point_on_surface(piece)) and old.contains(inside[1]) and piece.contains(inside[1])
    assert square.contains(inside[0]) and square.contains(inside[2])
