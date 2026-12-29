"""The streets, driveways and tracks beside the road (`core.streets`): which are drawn, their ground, and how the ground's
triangles are cut along their edges; and OSM's from the index."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

from mapcreator import config
from mapcreator.core import grass, kerbs, mesh, paved, streets, validate
from mapcreator.core.scene import LocalFrame, Mesh
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import index
from mapcreator.providers.osm import streets as osm
from mapcreator.regions import australia

E0, N0 = 500_000.0, 5_800_000.0
FRAME = LocalFrame(E0, N0, 0.0)
ROAD = np.column_stack([E0 + np.arange(0.0, 301.0, 2.0), np.full(151, N0)])


def box(x0, y0, x1, y1):
    return shapely.box(E0 + x0, N0 + y0, E0 + x1, N0 + y1)


def line(*xy):
    return shapely.LineString([(E0 + x, N0 + y) for x, y in xy])


def street(*xy, width=4.0, kind=streets.ROAD, ground=""):
    return streets.Street(line(*xy), width, kind, ground)


def covered(found, kind=streets.SEALED):
    return shapely.union_all(found[kind])


# -- which are drawn, and where ------------------------------------------------------------------------------------------

def test_a_side_street_is_drawn_from_the_road_out_to_the_reach():
    ground = covered(streets.grounds([street((100, 0), (100, 400))], ROAD))
    w, s, e, n = ground.bounds
    assert (w - E0, e - E0) == (98, 102) and s == N0 and n - N0 == pytest.approx(streets.REACH_M, abs=streets.STEP_M)


def test_the_road_itself_isn_t_drawn_but_what_crosses_it_or_runs_beside_it_is():
    own, other_side = street((0, 0.5), (300, 0.5)), street((0, 14), (300, 14))
    crossing = street((150, -80), (150, 80))
    assert covered(streets.grounds([own], ROAD)).is_empty
    assert covered(streets.grounds([other_side], ROAD)).area == pytest.approx(4 * 300, rel=0.02)
    assert covered(streets.grounds([crossing], ROAD)).area == pytest.approx(4 * 160, rel=0.02)


def test_the_road_goes_on_past_both_its_ends():
    ground = covered(streets.grounds([street((-100, 0), (400, 0))], ROAD))
    assert ground.area == pytest.approx(4 * 200, rel=0.05)
    assert ground.intersection(box(5, -10, 295, 10)).is_empty and ground.distance(box(0, -1, 1, 1)) < streets.STEP_M


@pytest.mark.parametrize("kind, ground, roofed, want", [
    (streets.ROAD, "", 0, "sealed"), (streets.ROAD, "bare", 0, "bare"), (streets.TRACK, "", 9, "bare"),
    (streets.TRACK, "sealed", 0, "sealed"), (streets.DRIVEWAY, "", 0, "bare"), (streets.DRIVEWAY, "", 4, "bare"),
    (streets.DRIVEWAY, "", 9, "sealed"), (streets.DRIVEWAY, "bare", 9, "bare"), (streets.SERVICE, "", 0, "bare"),
    (streets.SERVICE, "", 4, "sealed")])
def test_a_ground_nobody_mapped_comes_from_the_kind_of_way_and_the_roofs_about_it(kind, ground, roofed, want):
    """`roofed`: houses of 300 m^2 near it, each 1% of the ground."""
    houses = [box(100 + 25 * (k // 3), 25 * (k % 3), 120 + 25 * (k // 3), 25 * (k % 3) + 15) for k in range(roofed)]
    found = streets.grounds([street((150, 0), (150, 80), kind=kind, ground=ground)], ROAD, houses)
    assert [k for k, v in found.items() if v] == [want]


def test_a_driveway_into_a_sealed_car_park_is_sealed():
    drive = street((150, 0), (150, 30), kind=streets.DRIVEWAY)
    assert streets.grounds([drive], ROAD, sealed=[box(140, 31, 180, 60)])[streets.SEALED]
    assert streets.grounds([drive], ROAD, sealed=[box(140, 40, 180, 60)])[streets.BARE]


def test_no_streets_no_ground():
    assert streets.grounds([], ROAD) == {streets.SEALED: [], streets.BARE: []}
    assert streets.beside(line((0, 900), (300, 900)), cKDTree(ROAD), np.tile([1.0, 0.0], (len(ROAD), 1))) == []


# -- cutting the ground along their edges ----------------------------------------------------------------------------------

def grid(nx, ny, size):
    x, y = np.meshgrid(np.arange(nx + 1) * size, np.arange(ny + 1) * size)
    i = (np.arange(ny)[:, None] * (nx + 1) + np.arange(nx)).ravel()
    tri = np.concatenate([np.column_stack([i, i + 1, i + nx + 1]), np.column_stack([i + 1, i + nx + 2, i + nx + 1])])
    return np.column_stack([E0 + x.ravel(), N0 + y.ravel()]), tri


def areas(xy, tri):
    a, b, c = np.moveaxis(xy[tri], 1, 0)
    return ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / 2


def test_triangles_are_cut_exactly_along_a_shape_s_edge_and_nothing_else_moves():
    xy, tri = grid(20, 20, 5.0)
    shapes = [line((-5, 20), (105, 71)).buffer(1.75), line((40, -5), (33, 105)).buffer(3.0)]
    height = 3.0 + 0.1 * (xy[:, 0] - E0) - 0.05 * (xy[:, 1] - N0)
    got_xy, got, h = mesh.cut_along(xy, tri, shapes, height)
    np.testing.assert_array_equal(got_xy[:len(xy)], xy)
    np.testing.assert_allclose(h, 3.0 + 0.1 * (got_xy[:, 0] - E0) - 0.05 * (got_xy[:, 1] - N0), atol=1e-6)
    size = areas(got_xy, got)
    assert (size > 0).all() and size.sum() == pytest.approx(100 * 100)
    ground = shapely.union_all(shapes).intersection(box(0, 0, 100, 100))
    middle = got_xy[got].mean(axis=1)
    assert size[shapely.contains_xy(ground, *middle.T)].sum() == pytest.approx(ground.area, abs=1.0)
    # Neighbours share the points on their edges, so nothing opens between them: every edge inside belongs to two.
    edges = np.sort(np.concatenate([got[:, [0, 1]], got[:, [1, 2]], got[:, [2, 0]]]), axis=1)
    ends = got_xy[edges] - (E0, N0)
    rim = (np.isclose(ends, 0.0) | np.isclose(ends, 100.0)).all(axis=1).any(axis=1)
    _, times = np.unique(edges[~rim], axis=0, return_counts=True)
    assert (times == 2).mean() > 0.985  # leaving 0.02 m2 slivers uncut it was 0.978, and the gaps showed


def test_cut_a_few_triangles_at_a_time_the_ground_is_the_same(monkeypatch):
    xy, tri = grid(20, 20, 5.0)
    shapes = [line((-5, 20), (105, 71)).buffer(1.75), box(60, 0, 90, 30), line((40, -5), (33, 105)).buffer(3.0)]
    whole = mesh.cut_along(xy, tri, shapes, xy[:, 0])
    monkeypatch.setattr(mesh, "CUT_AT_ONCE", 7)
    for a, b in zip(whole, mesh.cut_along(xy, tri, shapes, xy[:, 0]), strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(whole[1]) > len(tri) + 100


def test_a_shape_that_misses_or_covers_the_triangles_cuts_none():
    xy, tri = grid(4, 4, 5.0)
    for shapes in ([], [box(500, 500, 600, 600)], [box(-10, -10, 90, 90)]):
        out = mesh.cut_along(xy, tri, shapes, xy[:, 0])
        assert len(out) == 3 and out[0] is xy and out[1] is tri


def test_only_triangles_and_points_near_a_shape_are_asked_about_and_none_that_touch_it_is_missed():
    rng = np.random.default_rng(1)
    low = rng.uniform(-200, 5200, (40_000, 2)) * (1, 0.2) + (E0, N0)
    high = low + rng.uniform(0, 30, (40_000, 2))
    shapes = [box(x, y, x + w, y + 9) for x, y, w in ((0, 0, 40), (900, 300, 60), (4700, 800, 9))]
    boxes = shapely.box(*low.T, *high.T)
    touch = shapely.STRtree(shapes).query_nearest(boxes, max_distance=1e-9)[0]
    near = mesh.may_touch(shapes, low, high)
    assert near[touch].all() and 20 < len(touch) < near.sum() < 400
    # Boxes that only meet, a shape's corner itself, a point nowhere, and nothing to ask or to ask about.
    assert mesh.may_touch(shapes, *(np.array([[E0 + x, N0 + y]]) for x, y in ((40, 9), (50, 20)))).all()
    corners = shapely.get_coordinates(shapes)
    assert mesh.may_touch(shapes, corners, corners).all()
    assert not mesh.may_touch(shapes, np.full((2, 2), np.nan), np.full((2, 2), np.nan)).any()
    assert not mesh.may_touch([], low, high).any() and mesh.may_touch(shapes, low[:0], high[:0]).shape == (0,)
    # The same points as shapely finds on them.
    tree, points = shapely.STRtree(shapes), np.vstack([low, corners, [(E0 + 25, N0 + 5)]])
    want = shapely.intersects(shapely.union_all(shapes), shapely.points(points))
    np.testing.assert_array_equal(paved._on(tree, points), want)
    # A street lies over a track that crosses it, and either is a yard.
    yards = paved.Roofs([], bare=shapes, streets=[box(20, 0, 30, 9)])
    street = yards.on_street(points)
    np.testing.assert_array_equal(yards.on_bare(points), want & ~street)
    np.testing.assert_array_equal(yards.on_yard(points), want | street)
    assert (want & street).any()


def verge(name="1GRASS_V003L"):
    xy, tri = grid(30, 1, 2.0)
    pos = FRAME.to_ac(*xy.T, 0 * xy[:, 0]).astype(np.float32)
    up = np.tile(np.float32([0.0, 1.0, 0.0]), (len(xy), 1))
    return Mesh(name, "grass", pos, up, (pos[:, [0, 2]] / 6.0).astype(np.float32), mesh.orient_up(pos, tri))


def test_a_driveway_crosses_the_mown_verge_but_not_a_roundabout_s_island():
    shapes = [line((20, -5), (24, 8)).buffer(1.75)]
    on = paved.Roofs([], streets=shapes).on_street
    grassy, drive = paved.strips([verge()], FRAME, on, grass.STREET, shapes, verges=True)
    assert (drive.name, drive.material, grassy.material) == ("1GRASS_V003LST", "terrain_street", "grass")
    assert validate.is_ground_mesh(drive.name)
    for m in (grassy, drive):
        m.validate()
    e, n, _ = FRAME.from_ac(drive.positions)
    assert abs(areas(np.column_stack([e, n]), drive.triangles)).sum() == pytest.approx(
        shapes[0].intersection(box(0, 0, 60, 2)).area, abs=0.1)
    np.testing.assert_allclose(drive.uvs * grass.BY_KEY[grass.STREET].tile_m, drive.positions[:, [0, 2]], atol=1e-3)
    assert [m.name for m in paved.strips([verge()], FRAME, on, grass.STREET, shapes)] == ["1GRASS_V003L"]
    island = verge("1GRASS_RB12_I")
    assert paved.strips([island], FRAME, on, grass.STREET, shapes, verges=True) == [island]


def test_the_ground_is_asphalt_over_gravel_over_what_the_map_says():
    gmap = grass.GroundMap([(box(-300, -300, 300, 300), grass.PASTURE)])
    yards = paved.Roofs([], [box(0, 20, 40, 40)], [box(20, 20, 100, 40)], [box(30, 0, 34, 80), box(80, 0, 84, 80)])
    gmap.paved, gmap.yards = yards.paved, yards
    xy = np.array([(E0 + x, N0 + y) for x, y in ((32, 30), (25, 30), (60, 30), (82, 30), (82, 60), (60, 60))])
    assert gmap.materials(xy, np.full(6, 30.0)).tolist() == [
        "terrain_street", "terrain_paved", "terrain_gravel", "terrain_street", "terrain_street", "terrain"]
    assert yards.on_yard(xy).tolist() == [True] * 5 + [False]


# -- OSM's -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tags, want", [
    ({"highway": "residential"}, (streets.ROAD, "", None)),
    ({"highway": "unclassified", "surface": "gravel", "width": "4.5"}, (streets.ROAD, "bare", 4.5)),
    ({"highway": "service", "service": "driveway"}, (streets.DRIVEWAY, "", 3.5)),
    ({"highway": "service", "service": "alley"}, (streets.ROAD, "", None)),
    ({"highway": "service", "surface": "asphalt"}, (streets.SERVICE, "sealed", None)),
    ({"highway": "track", "surface": "dirt"}, (streets.TRACK, "bare", None))])
def test_a_way_s_kind_ground_and_width(tags, want):
    got = osm.street(line((0, 0), (10, 0)), tags)
    assert (got.kind, got.ground) == want[:2] and 2.0 < got.width_m < 8.0
    if want[2] is not None:
        assert got.width_m == want[2]


@pytest.mark.parametrize("tags, want", [
    ({}, True), ({"bridge": "yes"}, False), ({"bridge": "no", "layer": "0"}, True), ({"tunnel": "culvert"}, False),
    ({"layer": "-1"}, False), ({"area": "yes"}, False), ({"surface": "grass"}, False), ({"tracktype": "grade5"}, False),
    ({"tracktype": "grade2"}, True)])
def test_only_ways_that_show_on_the_ground_are_drawn(tags, want):
    assert osm.drawn({"highway": "track", **tags}) is want


def _extract(path):
    to_lonlat = Transformer.from_crs(28355, LONLAT_CRS, always_xy=True)
    nodes, body = [], []
    for points, tags in (([(0, 0), (300, 0)], {"highway": "residential"}),
                         ([(150, 0), (150, 60)], {"highway": "service", "service": "driveway", "surface": "gravel"}),
                         ([(200, 0), (200, 60)], {"highway": "track", "tracktype": "grade5"}),
                         ([(250, 0), (250, 60)], {"highway": "footway"})):
        refs = []
        for x, y in points:
            lon, lat = to_lonlat.transform(E0 + x, N0 + y)
            nodes.append(f'<node id="{len(nodes) + 1}" lon="{lon:.7f}" lat="{lat:.7f}"/>')
            refs.append(f'<nd ref="{len(nodes)}"/>')
        body.append(f'<way id="{len(body) + 1}">' + "".join(refs)
                    + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")
    path.write_text('<osm version="0.6">' + "".join(nodes + body) + "</osm>", encoding="utf-8")
    return path


def test_the_region_s_streets_come_from_the_index_and_from_no_public_server(tmp_path):
    out, bbox = tmp_path / "i.sqlite", (E0 - 200, N0 - 200, E0 + 500, N0 + 200)
    index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    settings = replace(config.load(), cache_dir=tmp_path, osm_index=str(out))
    found = australia(55).streets(bbox, settings)
    assert sorted((s.kind, s.ground, round(s.line.length)) for s in found) == [("driveway", "bare", 60), ("road", "", 300)]
    walks = australia(55).paths(bbox, settings)
    assert [(s.kind, s.ground, round(s.line.length)) for s in walks] == [("path", "", 60)]
    assert australia(55).streets(bbox, replace(settings, osm_index="")) == []
    assert australia(55).streets(bbox, replace(settings, osm_index=str(tmp_path / "none.sqlite"))) == []


def test_a_source_that_fails_costs_the_streets_not_the_track():
    class Region:
        @staticmethod
        def streets(bbox, settings):
            raise OSError("down")

    empty = {streets.SEALED: [], streets.BARE: []}
    assert mesh_stage.beside_streets(Region, None, ROAD, []) == empty
    assert mesh_stage.beside_streets(object(), None, ROAD, []) == empty


# -- footpaths and bike paths --------------------------------------------------------------------------------------------

def test_the_ground_beside_a_road_is_nothing_where_it_has_no_width():
    n = len(ROAD)
    town = np.where((np.arange(n) >= 50) & (np.arange(n) <= 60), 8.0, 0.0)  # 20 m of 300, and in to nothing each end
    ground = streets.beside_road(ROAD, np.zeros(n), town, np.zeros(n))
    assert ground.geom_type == "Polygon" and ground.area == pytest.approx(8 * 20 + 8 * 2)
    assert streets.beside_road(ROAD, np.zeros(n), np.zeros(n), np.zeros(n)).is_empty


def path(*xy, width=2.0, ground=""):
    return streets.Street(line(*xy), width, streets.PATH, ground)


def built(verge=2.0):
    """The road, 6 m wide, with its verges."""
    half = np.full(len(ROAD), 3.0 + verge)
    return streets.beside_road(ROAD, np.zeros(len(ROAD)), half, half)


def test_a_path_is_drawn_by_its_own_ground_out_to_the_paths_reach():
    found = streets.paths([path((0, 20), (300, 20)), path((0, -20), (300, -20), ground=streets.SEALED),
                           path((100, 30), (100, 200), ground=streets.BARE), path((0, 90), (300, 90))], ROAD, built())
    assert covered(found, streets.CONCRETE).area == pytest.approx(600)
    assert covered(found, streets.SEALED).area == pytest.approx(600)
    assert covered(found, streets.BARE).bounds[3] - N0 == pytest.approx(streets.PATH_REACH_M)


def test_the_roads_own_verge_and_footpath_keep_their_ground():
    beside, crossing = path((0, 4), (300, 4)), path((150, -40), (150, 40))
    assert not any(streets.paths([beside], ROAD, built()).values())
    ground = covered(streets.paths([beside, crossing], ROAD, built()), streets.CONCRETE)
    assert ground.area == pytest.approx(2 * (80 - 10)) and not ground.intersects(box(149, -4.9, 151, 4.9))


def test_a_scrap_left_beside_the_verge_isn_t_drawn():
    # It weaves out of the verge for 4 m, and then for 30 m.
    weaving = path((0, 4), (99, 4), (100, 6), (103, 6), (104, 4), (199, 4), (200, 8), (230, 8), (231, 4), (300, 4))
    found = streets.paths([weaving], ROAD, built())[streets.CONCRETE]
    assert len(found) == 1 and found[0].bounds[0] - E0 > 190


def test_no_paths_no_ground():
    assert not any(streets.paths([], ROAD).values()) and not any(streets.paths([path((0, 9), (9, 9))], ROAD[:1]).values())


def found_beside(*paths, reach=12.0):
    n = len(ROAD)
    s = ROAD[:, 0] - E0
    return streets.alongside(list(paths), ROAD, np.zeros(n), s, {side: np.full(n, reach) for side in "LR"})


def test_the_footpath_each_side_is_the_nearest_that_runs_along_the_road():
    near, concrete = found_beside(path((0, 9), (300, 9)), path((0, 6), (300, 6), ground=streets.SEALED),
                                  path((0, -7), (300, -7)), path((0, 4), (300, 4), ground=streets.BARE))["L"]
    assert np.allclose(near, 5) and not concrete.any()
    near, concrete = found_beside(path((300, -7), (0, -7)))["R"]
    assert np.allclose(near, 6) and concrete.all()
    # One across the road, one too far from it, and a short piece are no footpath of its own.
    for other in (path((150, -40), (150, 40)), path((0, 20), (300, 20)), path((100, 6), (112, 6))):
        assert np.isnan(found_beside(other)["L"][0]).all()
    assert np.isnan(found_beside()["L"][0]).all()


def test_a_footpath_is_found_on_both_laps_where_a_circuit_s_line_overlaps_itself():
    twice = np.concatenate([ROAD, ROAD])
    n = len(twice)
    found = streets.alongside([path((0, 6), (300, 6))], twice, np.zeros(n), np.arange(n) * 2.0,
                              {side: np.full(n, 12.0) for side in "LR"})
    assert np.allclose(found["L"][0], 5)


def test_a_footpath_goes_on_across_a_side_street_but_not_past_its_end():
    near, _ = found_beside(path((0, 6), (100, 6)), path((114, 6), (200, 6)))["L"]
    s = ROAD[:, 0] - E0
    assert np.isfinite(near[s < 200]).all() and np.isnan(near[s > 200 + streets.PATH_BREAK_M]).all()


def test_a_path_starts_behind_a_street_s_built_footpath():
    n = len(ROAD)
    c = {"xy": ROAD, "heading": np.zeros(n)}
    sec = {"half_left": np.full(n, 3.0), "half_right": np.full(n, 3.0), "kerb_left": np.ones(n), "kerb_right": np.zeros(n),
           "path_left": np.full(n, 3.0), "path_right": np.zeros(n), "paved_left": np.full(n, 1.2), "paved_right": np.zeros(n),
           "concrete_left": np.ones(n, bool), "concrete_right": np.ones(n, bool)}

    class Region:
        @staticmethod
        def paths(bbox, settings):
            return [path((150, -40), (150, 40))]

    ground = covered(mesh_stage.beside_paths(Region, None, c, sec), streets.CONCRETE)
    back = 3 + kerbs.CHANNEL_M + 3 + streets.BEHIND_M
    assert not ground.intersects(box(149, 0, 151, back - 0.01)) and ground.intersects(box(149, 0, 151, back + 0.1))
    assert ground.intersects(box(149, -5.1, 151, 0)) and not ground.intersects(box(149, -4.99, 151, 0))


def test_a_made_up_footpath_is_drawn_behind_its_nature_strip():
    n = len(ROAD)
    on = (np.arange(n) > 20) & (np.arange(n) < 60)
    sec = {"half_left": np.full(n, 3.0), "half_right": np.full(n, 3.0), "kerb_left": np.ones(n), "kerb_right": np.ones(n),
           "path_left": np.full(n, 3.0), "path_right": np.full(n, 2.0), "paved_left": np.zeros(n), "paved_right": np.zeros(n),
           "concrete_left": np.ones(n, bool), "concrete_right": np.zeros(n, bool),
           "walk_left": np.where(on, 1.2, 0.0), "walk_right": np.where(on, 1.2, 0.0)}
    drawn = mesh_stage.beside_paths(object(), None, {"xy": ROAD, "heading": np.zeros(n)}, sec)
    near = 3 + kerbs.CHANNEL_M
    for kind, a, b in ((streets.CONCRETE, near + 3, near + 4.2), (streets.SEALED, -near - 3.2, -near - 2)):
        (shape,) = drawn[kind]
        x0, y0, x1, y1 = shape.bounds
        assert np.allclose((y0 - ROAD[0, 1], y1 - ROAD[0, 1]), (a, b)) and np.allclose((x0, x1), ROAD[[21, 59], 0])


def test_made_up_footpaths_alone_are_paved_where_no_path_is_mapped():
    """A small town in Arnhem Land: a kerbed street, and no footpath on the map. The build failed."""
    n = len(ROAD)
    sec = {"half_left": np.full(n, 3.0), "half_right": np.full(n, 3.0), "kerb_left": np.ones(n), "kerb_right": np.ones(n),
           "path_left": np.full(n, 3.0), "path_right": np.full(n, 2.0), "paved_left": np.zeros(n), "paved_right": np.zeros(n),
           "concrete_left": np.ones(n, bool), "concrete_right": np.ones(n, bool),
           "walk_left": np.full(n, 1.2), "walk_right": np.full(n, 1.2)}
    region = SimpleNamespace(buildings=lambda bbox, settings: [], building_records=None, paths=lambda bbox, settings: [])
    made = mesh_stage.beside_paths(region, None, {"xy": ROAD, "heading": np.zeros(n)}, sec)
    ground = mesh_stage._city_ground(region, None, ROAD, made)
    assert ground is not None and len(ground.forecourts) == 2


def test_a_source_that_fails_costs_the_paths_not_the_track():
    class Region:
        @staticmethod
        def paths(bbox, settings):
            raise OSError("down")

    c = {"xy": ROAD}
    assert mesh_stage.beside_paths(Region, None, c, {}) == {} == mesh_stage.beside_paths(object(), None, c, {})


def test_no_city_centre_behind_a_nature_strip():
    n = len(ROAD)
    c = {"xy": ROAD, "heading": np.zeros(n)}
    strip = ROAD[:, 0] - E0 < 150
    sec = {"half_left": np.full(n, 3.0), "half_right": np.full(n, 3.0), "kerb_left": np.ones(n), "kerb_right": np.ones(n),
           "path_left": np.full(n, 1.5), "path_right": np.full(n, 1.5), "paved_left": np.where(strip, 0.0, 1.5),
           "paved_right": np.full(n, 1.5), "concrete_left": np.ones(n, bool), "concrete_right": np.ones(n, bool)}
    roofs = [box(x, y, x + 18, y + 18) for x in range(0, 300, 20) for y in range(-90, 90, 20) if abs(y + 9) > 12]
    lawns, points = mesh_stage._lawns(c, sec), np.array([(E0 + 69, N0 + 29), (E0 + 229, N0 + 29), (E0 + 69, N0 - 31)])
    assert paved.Roofs(roofs).paved(points).all()
    assert paved.Roofs(roofs, lawns=lawns).paved(points).tolist() == [False, True, True]
    assert paved.Roofs(roofs, [box(60, 20, 80, 40)], lawns=lawns).paved(points).all()  # a petrol station's is paved there
    assert mesh_stage._lawns(c, sec | {"paved_left": np.full(n, 1.5)}) is None and mesh_stage._lawns(c, {}) is None


@pytest.mark.parametrize("tags,want", [
    ({"highway": "footway"}, (1.2, "")),  # not said: concrete, but on a beach
    ({"highway": "footway", "footway": "sidewalk", "surface": "asphalt"}, (1.2, streets.SEALED)),
    ({"highway": "cycleway"}, (2.0, "")),
    ({"highway": "cycleway", "surface": "asphalt", "width": "3"}, (3.0, streets.SEALED)),
    ({"highway": "pedestrian", "surface": "paving_stones"}, (5.0, streets.CONCRETE)),
    ({"highway": "path", "surface": "fine_gravel", "width": "0.3"}, (0.8, streets.BARE)),
    ({"highway": "path", "surface": "concrete", "width": "99"}, (12.0, streets.CONCRETE)),
    ({"highway": "path"}, None),  # a walking track, for all anyone says
    ({"highway": "path", "surface": "ground"}, None),
    ({"highway": "footway", "surface": "grass"}, None),
    ({"highway": "footway", "footway": "crossing"}, None),
    ({"highway": "cycleway", "bridge": "yes"}, None),
    ({"highway": "footway", "covered": "yes"}, None),
    ({"highway": "steps"}, None),
    ({"highway": "bridleway", "surface": "gravel"}, None),
])
def test_a_path_s_ground_and_width_or_that_it_isn_t_drawn(tags, want):
    got = osm.path(line((0, 0), (9, 0)), tags)
    assert got is None if want is None else (got.width_m, got.ground) == want and got.kind == streets.PATH
