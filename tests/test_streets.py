"""The streets, driveways and tracks beside the road (`core.streets`): which are drawn, their ground, and how the ground's
triangles are cut along their edges; and OSM's from the index."""

from dataclasses import replace

import numpy as np
import pytest
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

from mapcreator import config
from mapcreator.core import grass, mesh, paved, streets, validate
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
    assert (times == 2).mean() > 0.97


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
