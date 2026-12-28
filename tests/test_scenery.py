import dataclasses
import io
import struct

import numpy as np
import pytest
import shapely
from PIL import Image

from mapcreator.core import scenery, sprites, textures
from mapcreator.core.scene import LocalFrame
from mapcreator.providers.esa.worldcover import tile_name

FRAME = LocalFrame(500_000.0, 5_200_000.0, 0.0)
CENTRE = np.column_stack([np.linspace(500_000, 501_000, 1001), np.full(1001, 5_200_000.0)])


def test_cover_candidates_stay_in_the_region_and_clear_of_the_road():
    line = shapely.LineString(CENTRE)
    region = line.buffer(250).difference(line.buffer(7.2))
    pts = scenery.candidates_from_cover(region, np.random.default_rng(0))
    d = shapely.distance(shapely.points(pts), line)
    assert d.min() >= 7.2 and d.max() <= 250
    # About one candidate per 7 x 7 m.
    assert len(pts) == pytest.approx(region.area / 49, rel=0.1)


def test_thinning_keeps_everything_near_the_road_and_less_far_away():
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(500_100, 500_900, 20000), 5_200_000 + rng.uniform(-250, 250, 20000)])
    trees = scenery.keep_trees(scenery.Trees(pts, np.full(len(pts), 15.0)), CENTRE, 1e6, rng,
                               real_crowns=False)  # a long road: the cap doesn't bind
    d = np.abs(trees.xy[:, 1] - 5_200_000)
    near = np.sum(np.abs(pts[:, 1] - 5_200_000) <= 60)
    assert np.sum(d <= 60) == near
    far_kept = np.sum(d > 150) / np.sum(np.abs(pts[:, 1] - 5_200_000) > 150)
    assert far_kept == pytest.approx(0.25, abs=0.03)


def test_real_crowns_are_all_kept_and_made_up_trees_are_thinned():
    rng = np.random.default_rng(2)
    pts = np.column_stack([rng.uniform(500_100, 500_900, 20000), 5_200_000 + rng.uniform(-250, 250, 20000)])
    trees = scenery.Trees(pts, np.full(len(pts), 15.0))
    real = scenery.keep_trees(trees, CENTRE, 1000.0, rng, real_crowns=True)
    made_up = scenery.keep_trees(trees, CENTRE, 1000.0, rng, real_crowns=False)
    assert len(real) == len(trees)  # a canopy model: no distance bands, no per-km cap
    assert len(made_up) == scenery.MAX_TREES_PER_KM  # tree cover only: thinned, then capped for 1 km


def test_small_crowns_are_kept_only_where_they_can_be_seen():
    road = np.column_stack([np.arange(0.0, 500.0, 4), np.zeros(125)])
    trees = scenery.Trees(np.array([(100.0, 50), (100, 200), (100, 300), (100, 300)]), np.array([2.5, 2.5, 2.5, 6.0]))
    assert scenery.without_far_saplings(trees, road).height.tolist() == [2.5, 2.5, 6.0]


def _edge(xy):
    heading, half = np.zeros(len(CENTRE)), np.full(len(CENTRE), 3.0)
    edge, station = scenery.edge_distance(xy, CENTRE, heading, half, half)
    return edge, station.astype(float)  # CENTRE has a point every metre, so station index = metres


def test_trunks_a_car_can_reach_get_invisible_prisms_of_their_own_width():
    xy = np.array([[500_100, 5_200_008.0],    # 5 m off the left edge
                   [500_200, 5_199_978.0],    # 19 m off the right edge
                   [500_300, 5_200_028.0],    # 25 m off: out of reach
                   [500_400, 5_200_008.0],    # 4 cm across: a sapling a car would flatten
                   [500_500, 5_199_990.0]])   # 7 m off the right edge, in the next 400 m
    radius = np.array([0.4, 0.25, 0.5, 0.02, 0.3])
    ground = np.array([20.0, 21.0, 22.0, 23.0, 24.0])
    edge, station = _edge(xy)
    assert edge == pytest.approx([5, 19, 25, 5, 7])
    meshes = scenery.trunk_colliders(xy, ground, radius, edge, station, FRAME)
    assert [m.name for m in meshes] == ["1WALL_TRUNK_000", "1WALL_TRUNK_001"]
    sides = scenery.TRUNK_SIDES
    kept = {0: [0, 1], 1: [4]}
    for k, m in enumerate(meshes):
        m.validate()
        assert not m.renderable and m.material == "walls"
        assert len(m.positions) == 2 * sides * len(kept[k]) and len(m.triangles) == 2 * sides * len(kept[k])
        e, n, h = FRAME.from_ac(m.positions.astype(float))
        for t, tree in enumerate(kept[k]):
            ring = slice(2 * sides * t, 2 * sides * (t + 1))
            # Corners on the trunk's circle, from 1 m under its ground to 3 m above.
            assert np.hypot(e[ring] - xy[tree, 0], n[ring] - xy[tree, 1]) == pytest.approx(radius[tree], abs=1e-3)
            assert h[ring].min() == pytest.approx(ground[tree] + scenery.TRUNK_COLLIDER[0], abs=1e-3)
            assert h[ring].max() == pytest.approx(ground[tree] + scenery.TRUNK_COLLIDER[1], abs=1e-3)
        # Every face points out of its trunk, and the normals are horizontal.
        p, tri = m.positions.astype(float), m.triangles
        face = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        centre = np.repeat(p.reshape(-1, 2 * sides, 3).mean(axis=1), 2 * sides, axis=0)
        assert ((face * (p[tri].mean(axis=1) - centre[tri[:, 0]])).sum(axis=1) > 0).all()
        assert np.allclose(m.normals[:, 1], 0) and np.allclose(np.linalg.norm(m.normals, axis=1), 1, atol=1e-5)


def test_a_dense_forest_is_split_under_the_vertex_limit():
    rng = np.random.default_rng(4)
    n = 5000  # all in the first 400 m, more than one mesh holds
    xy = np.column_stack([rng.uniform(500_000, 500_399, n), 5_200_000 + rng.choice([-1, 1], n) * rng.uniform(5, 23, n)])
    edge, station = _edge(xy)
    meshes = scenery.trunk_colliders(xy, np.full(n, 20.0), np.full(n, 0.3), edge, station, FRAME)
    assert [m.name for m in meshes] == ["1WALL_TRUNK_000_0", "1WALL_TRUNK_000_1"]
    for m in meshes:
        m.validate()  # raises over 65,535 vertices
    assert sum(len(m.positions) for m in meshes) == 2 * scenery.TRUNK_SIDES * int((edge <= scenery.TRUNK_REACH_M).sum())


def test_no_trees_no_colliders():
    edge, station = _edge(np.zeros((0, 2)))
    assert scenery.trunk_colliders(np.zeros((0, 2)), np.zeros(0), np.zeros(0), edge, station, FRAME) == []


def test_trunks_are_stood_on_the_ground_as_built():
    xy = np.array([[10.0, 5.0], [20.0, 5.0], [30.0, 5.0], [40.0, 5.0]])
    (trunks,) = scenery.trunk_colliders(xy, np.full(4, 20.0), np.full(4, 0.3), np.zeros(4), np.zeros(4), FRAME)
    other = dataclasses.replace(trunks, name="1WALL_POWER_0")
    base = 20.0 - FRAME.h0

    def ground(xz):  # raised 6 m under one, cut 0.2 m under another, none under the last
        return np.where(xz[:, 0] < FRAME.to_ac(15.0, 0.0, 0.0)[0], base + 6.0,
                        np.where(xz[:, 0] < FRAME.to_ac(25.0, 0.0, 0.0)[0], base - 0.2,
                                 np.where(xz[:, 0] < FRAME.to_ac(35.0, 0.0, 0.0)[0], base, np.nan)))

    (got, same), moved = scenery.stand_trunks([trunks, other], ground)
    assert moved == 1 and same is other  # past half a metre; nothing but trunks
    by = (got.positions - trunks.positions).reshape(4, 2 * scenery.TRUNK_SIDES, 3)
    assert np.allclose(by[:, :, [0, 2]], 0) and np.allclose(by[:, :, 1], [[6.0], [-0.2], [0.0], [0.0]], atol=1e-4)
    assert (got.triangles == trunks.triangles).all() and got.positions.dtype == np.float32


def test_buildings_get_walls_and_roofs_and_skip_the_road():
    house = shapely.box(500_300, 5_200_030, 500_312, 5_200_040)  # 12 x 10 m: gable roof
    shed = shapely.Polygon([(500_400, 5_200_050), (500_430, 5_200_050), (500_430, 5_200_060),
                            (500_410, 5_200_060), (500_410, 5_200_080), (500_400, 5_200_080)])  # L-shape: flat roof
    on_road = shapely.box(500_500, 5_199_995, 500_510, 5_200_005)
    line = shapely.LineString(CENTRE)
    keep = scenery.select_buildings([house, shed, on_road], CENTRE, line.buffer(5.0))
    assert len(keep) == 2
    meshes = scenery.building_meshes(keep, lambda x, y: np.full(len(np.atleast_1d(x)), 20.0), FRAME,
                                     np.random.default_rng(3))
    names = {m.name for m in meshes}
    assert "1WALL_BUILDINGS" in names and any(n.startswith("BUILDING_ROOF_") for n in names)
    for m in meshes:
        m.validate()
        assert np.allclose(np.linalg.norm(m.normals, axis=1), 1, atol=1e-5)
    walls = next(m for m in meshes if m.name == "1WALL_BUILDINGS")
    assert walls.positions[:, 1].min() == pytest.approx(20.0 - scenery.SINK_M)
    # Wall faces point away from their building's centre.
    p = walls.positions
    t = walls.triangles
    gn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert (gn * walls.normals[t[:, 0]]).sum(axis=1).min() > 0


def test_dxt5_keeps_alpha():
    dds = textures.to_dds(sprites.leaf_sprays().resize((64, 64)), "DXT5")
    assert dds[84:88] == b"DXT5"
    _h, _w, linear, _d, mips = struct.unpack_from("<5I", dds, 12)
    assert linear == 16 * 16 * 16 and mips == 5
    im = Image.open(io.BytesIO(dds))
    im.load()
    alpha = np.asarray(im.convert("RGBA"))[..., 3]
    assert alpha.min() == 0 and alpha.max() == 255


def test_leaf_cells_tile_the_atlas():
    cells = [sprites.leaf_uv_cell(c) for c in range(sprites.LEAF_GRID ** 2)]
    assert all(0 <= u0 < u1 <= 1 and 0 <= v0 < v1 <= 1 for u0, v0, u1, v1 in cells)
    assert len(set(cells)) == len(cells)


@pytest.mark.parametrize("lon,lat,name", [(147.39, -42.78, "S45E147"), (151.2, -33.9, "S36E150"),
                                          (115.86, -31.95, "S33E114"), (-0.1, 51.5, "N51W003")])
def test_worldcover_tile_names(lon, lat, name):
    assert tile_name(lon, lat) == name


def test_tree_cap_keeps_the_nearest_trees():
    rng = np.random.default_rng(4)
    pts = np.column_stack([rng.uniform(500_000, 501_000, 10000), 5_200_000 + rng.uniform(-250, 250, 10000)])
    capped = scenery.keep_trees(scenery.Trees(pts, np.full(len(pts), 15.0)), CENTRE, 1000.0, rng,
                                real_crowns=False, per_km=2000)
    assert len(capped) == 2000
    d = np.abs(capped.xy[:, 1] - 5_200_000)
    assert np.median(d) < 80  # the far bands gave way, down to the far band's share (test_reach)


def _house_meshes(width: float, depth: float):
    e0, n0 = 500000.0, 5250000.0
    house = shapely.Polygon([(e0 + 50, n0 + 50), (e0 + 50 + width, n0 + 50), (e0 + 50 + width, n0 + 50 + depth),
                             (e0 + 50, n0 + 50 + depth)])
    polys = scenery.select_buildings([house], np.array([[e0, n0], [e0 + 200, n0]]), shapely.Point(e0, n0).buffer(1))
    return scenery.building_meshes(polys, lambda e, n: np.full(np.shape(e), 10.0), LocalFrame(e0, n0, 0.0),
                                   np.random.default_rng(1))


def test_every_wall_and_gable_end_faces_out_of_the_house():
    walls = next(m for m in _house_meshes(12, 8) if m.name.startswith("1WALL"))
    p, t = walls.positions.astype(float), walls.triangles
    centre = p.mean(axis=0)
    tri_centre = p[t].mean(axis=1)
    outward = tri_centre - centre
    outward[:, 1] = 0
    winding = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert ((winding * outward).sum(axis=1) > 0).all()  # front faces seen from outside, gable ends included
    assert ((walls.normals.astype(float)[t[:, 0]] * outward).sum(axis=1) > 0).all()


def test_flat_roof_uvs_are_local_so_float32_keeps_them():
    roofs = [m for m in _house_meshes(30, 25) if m.name.startswith("BUILDING_ROOF")]
    uv = np.concatenate([m.uvs for m in roofs])
    assert np.abs(uv).max() < 100  # metres from the building's corner / 4, not map coordinates
