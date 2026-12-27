"""Car parks (`core.car_parks`, `core.parked_cars`): their ground, their bays and cars, what's kept clear, and OSM's from the
index."""

from dataclasses import replace

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config
from mapcreator.core import car_parks as cp
from mapcreator.core import grass, paved, parked_cars, validate
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import car_parks as osm
from mapcreator.providers.osm import features, index
from mapcreator.regions import australia

E0, N0 = 500_000.0, 5_800_000.0
FRAME = LocalFrame(E0, N0, 0.0)
ROAD = np.array([(E0 - 200.0, N0), (E0 + 300.0, N0)])


def box(x0, y0, x1, y1):
    return shapely.box(E0 + x0, N0 + y0, E0 + x1, N0 + y1)


def line(*xy):
    return shapely.LineString([(E0 + x, N0 + y) for x, y in xy])


def park(shape, ground=cp.SEALED, **more):
    return cp.CarPark(shape, ground=ground, **more)


def rects(planned, width=cp.BAY_W, length=cp.BAY_L):
    return cp._rects(planned.xy, planned.into, width, length)


def flat(e, n):
    return np.full(np.shape(e), 10.0)


def dry(e, n):
    return np.full(np.shape(e), np.nan)


def slope(rise):
    return lambda e, n: 10.0 + rise * (np.asarray(n, float) - N0)


# -- the cars ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("far", [False, True])
@pytest.mark.parametrize("b", range(len(parked_cars.BODIES)))
def test_a_car_stands_on_its_wheels_facing_outwards(b, far):
    p, n, uv, t = parked_cars.model(b, 1, far)
    body = parked_cars.BODIES[b]
    assert abs(p[:, 1].min()) < 0.05 and p[:, 1].max() == pytest.approx(body.roof, abs=0.02)
    assert body.roof < parked_cars.TALLEST_M + 0.1
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0) and 0 <= uv.min() and uv.max() <= 1
    # Each face is wound the way its corners' normals point.
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert ((face * n[t].mean(axis=1)).sum(axis=1) > 0).mean() > 0.97


@pytest.mark.parametrize("far", [False, True])
@pytest.mark.parametrize("b", range(len(parked_cars.BODIES)))
def test_a_car_has_no_hole_over_its_nose(b, far):
    p, _, _, t = parked_cars.model(b, 1, far)
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    assert not (face[:, 1] < -0.3).any()  # a bonnet facing down can't be seen from above


def test_a_far_car_costs_less_and_keeps_its_size():
    for b in range(len(parked_cars.BODIES)):
        near, far = parked_cars.model(b, 0), parked_cars.model(b, 0, True)
        assert len(far[3]) < 0.55 * len(near[3])
        assert np.allclose(np.ptp(near[0], axis=0), np.ptp(far[0], axis=0), atol=0.15)


def test_a_draw_picks_by_the_shares():
    picked = parked_cars.pick(np.linspace(0, 0.9999, 1000), parked_cars.BODY_SHARES)
    assert np.allclose(np.bincount(picked) / 1000, parked_cars.BODY_SHARES, atol=0.01)


# -- the ground --------------------------------------------------------------------------------------------------------

def test_a_car_park_with_no_surface_mapped_is_paved_by_an_aisle_or_a_building():
    away = cp.CarPark(box(0, 20, 40, 40))
    aisled = cp.CarPark(box(0, 20, 40, 40), aisles=(line((0, 30), (40, 30)),))
    assert [p.ground for p in cp.settled([away, aisled], ROAD, [])] == [cp.BARE, cp.SEALED]
    assert cp.settled([away], ROAD, [box(100, 30, 110, 40)])[0].ground == cp.SEALED
    assert cp.settled([away], ROAD, [box(145, 30, 155, 40)])[0].ground == cp.BARE
    assert cp.settled([replace(away, ground=cp.GRASS)], ROAD, [box(50, 30, 60, 40)])[0].ground == cp.GRASS
    assert cp.settled([cp.CarPark(box(0, cp.CARS_REACH_M + 1, 40, cp.CARS_REACH_M + 30))], ROAD, []) == []


def test_the_ground_is_paved_or_bare_where_a_car_park_is():
    gmap = grass.GroundMap([(box(-300, -300, 300, 300), grass.PASTURE)])
    yards = paved.Roofs([], [box(0, 20, 40, 40)], [box(60, 20, 100, 40)])
    gmap.paved, gmap.yards = yards.paved, yards
    xy = np.array([(E0 + 20, N0 + 30), (E0 + 80, N0 + 30), (E0 + 50, N0 + 30)])
    assert gmap.materials(xy, np.full(3, 30.0)).tolist() == ["terrain_paved", "terrain_gravel", "terrain"]
    assert yards.on_yard(xy).tolist() == [True, True, False]


def test_a_source_that_fails_costs_the_car_parks_not_the_track(tmp_path):
    class Region:
        @staticmethod
        def car_parks(bbox, settings):
            raise OSError("down")

    assert mesh_stage.mapped_car_parks(Region, None, ROAD, []) == []
    assert mesh_stage.mapped_car_parks(object(), None, ROAD, []) == []


# -- the bays ----------------------------------------------------------------------------------------------------------

def check(p, planned, blocked=None):
    r = rects(planned)
    assert shapely.contains(p.shape.buffer(cp.EDGE_M + 0.01, join_style="mitre"), r).all()
    small = shapely.buffer(r, -0.2)
    a, b = shapely.STRtree(small).query(small, "intersects")
    assert (a == b).all()
    for way in (*p.aisles, *p.ways):
        assert shapely.distance(way, r).min() >= cp.WAY_HALF_M - 0.2
    if blocked is not None:
        assert not shapely.intersects(blocked, shapely.buffer(r, -0.2)).any()


def test_bays_line_both_sides_of_a_mapped_aisle():
    p = park(box(0, 20, 60, 37), aisles=(line((0, 28.5), (60, 28.5)),))
    planned = cp.plan([p], ROAD)
    check(p, planned)
    assert len(planned) == 2 * int(60 // cp.BAY_W)
    assert set(np.round(planned.into[:, 1]).tolist()) == {-1.0, 1.0} and np.allclose(planned.into[:, 0], 0)
    # In from the aisle: the nose of a car driven in points away from it.
    assert ((planned.xy[:, 1] - (N0 + 28.5)) * planned.into[:, 1] > 0).all()
    assert planned.marked.all()


def test_bays_fill_a_car_park_with_no_aisle_mapped_in_rows():
    p = park(box(0, 20, 70, 20 + 2 * (2 * cp.BAY_L + cp.AISLE_M)))
    planned = cp.plan([p], ROAD)
    check(p, planned)
    assert len(np.unique(np.round(planned.xy[:, 1], 1))) == 4
    # The middle two rows are back to back, and the ends are left to drive round.
    assert planned.xy[:, 0].min() > E0 + 6 and planned.xy[:, 0].max() < E0 + 64


def test_a_narrow_car_park_has_one_row_away_from_the_road():
    planned = cp.plan([park(box(0, 20, 40, 32))], ROAD)
    assert np.allclose(planned.xy[:, 1], N0 + 32 - cp.BAY_L / 2)
    assert len(cp.plan([park(box(0, 20, 40, 24))], ROAD)) == 0  # too narrow for a bay
    assert len(cp.plan([park(box(0, 20, 6, 26))], ROAD)) == 0  # and too small


def test_ways_buildings_and_trees_are_kept_clear():
    p = park(box(0, 20, 60, 37), aisles=(line((0, 28.5), (60, 28.5)),), ways=(line((30, 20), (30, 28.5)),))
    blocked = box(40, 30, 50, 37)
    trunk = np.array([(E0 + 10.0, N0 + 23.0)])
    planned = cp.plan([p], ROAD, blocked, trunk)
    check(p, planned, blocked)
    full = replace(p, ways=())
    assert len(planned) < len(cp.plan([full], ROAD))
    by_tree = shapely.distance(shapely.points(trunk), rects(planned, 1.9)) < cp.TREE_CLEAR_M
    assert by_tree.any() and (planned.car[by_tree] == -1).all()


def test_one_or_two_bays_by_themselves_are_left_out():
    p = park(box(0, 20, 60, 37), aisles=(line((0, 28.5), (60, 28.5)),))
    # Two bays' room at the left end of the top row, cut off from the rest.
    planned = cp.plan([p], ROAD, box(2 * cp.BAY_W + 0.3, 31.7, 20, 40))
    assert not ((planned.xy[:, 1] > N0 + 30) & (planned.xy[:, 0] < E0 + 6)).any()


def test_cars_are_the_same_in_every_build_and_never_over_the_cap(monkeypatch):
    parks = [park(box(0, 20, 60, 60)), park(box(80, 20, 140, 60), ground=cp.BARE)]
    a, b = cp.plan(parks, ROAD), cp.plan(parks[::-1], ROAD)
    key = lambda p: sorted(zip(p.xy.round(2).tolist(), p.car.tolist(), p.colour.tolist()))
    assert key(a) == key(b)
    cars = a.car >= 0
    assert 0 < cars.sum() < len(a)
    unsealed = a.xy[:, 0] > E0 + 70
    assert not a.marked[unsealed].any() and cars[unsealed].all()  # no lines on gravel, so an empty bay there is nothing
    monkeypatch.setattr(cp, "MAX_CARS", 5)
    few = cp.plan(parks, ROAD)
    assert (few.car >= 0).sum() == 5
    assert few.away[few.car >= 0].max() <= np.sort(a.away[cars])[5] + 1e-6


def test_two_car_parks_mapped_over_each_other_park_one_car_in_a_place():
    a, b = park(box(0, 20, 60, 37)), park(box(10, 21, 70, 38))
    check(park(a.shape.union(b.shape)), cp.plan([a, b], ROAD))


def test_a_plan_is_the_same_once_saved(tmp_path):
    planned = cp.plan([park(box(0, 20, 60, 37))], ROAD)
    cp.save(tmp_path / "p.npz", planned)
    again = cp.load(tmp_path / "p.npz")
    assert np.array_equal(again.xy, planned.xy) and np.array_equal(again.car, planned.car)


# -- what's built ------------------------------------------------------------------------------------------------------

def built(planned, ground=flat, water=dry, paved_ground=None):
    meshes, stats = cp.build(planned, FRAME, ground, water, paved_ground or ground)
    for m in meshes:
        m.validate()
        assert m.material == "walls" or m.material in cp.materials()
    return meshes, stats


def named(meshes, prefix):
    return [m for m in meshes if m.name.startswith(prefix)]


@pytest.mark.parametrize("rise", [0.0, 0.1])
def test_cars_stand_on_the_ground_and_lines_lie_on_it(rise):
    planned = cp.plan([park(box(0, 20, 60, 60))], ROAD)
    meshes, stats = built(planned, slope(rise))
    assert stats["cars"] == (planned.car >= 0).sum()
    for prefix, low, high in ((cp.CAR_MESH, -0.12, 1.95), (cp.LINE_MESH, 0.019, 0.021)):
        for m in named(meshes, prefix):
            e, n, h = FRAME.from_ac(m.positions)
            over = h - slope(rise)(e, n)
            assert low <= over.min() and over.max() <= high
            up = np.cross(m.positions[m.triangles[:, 1]] - m.positions[m.triangles[:, 0]],
                          m.positions[m.triangles[:, 2]] - m.positions[m.triangles[:, 0]])
            agree = (up * m.normals[m.triangles].mean(axis=1)).sum(axis=1) > 0
            assert agree.mean() > 0.97  # not inside out
    # One line between two bays: far fewer than two a bay.
    assert len(planned) < stats["lines"] < 1.3 * len(planned)


def test_a_car_s_nose_points_the_way_it_faces():
    one = cp.none()
    one = cp.Bays(np.array([[E0, N0 + 30.0]]), np.array([[0.0, 1.0]]), np.array([3]), np.array([5]), np.array([[1.0, 0.0]]),
                  np.array([30.0]), np.array([False]))
    (m, *_), _ = built(one)
    e, n, h = FRAME.from_ac(m.positions)
    assert np.ptp(e) > 4.5 and np.ptp(n) < 2.2
    assert h[e > E0 + 2.0].max() < h[(e > E0 - 1) & (e < E0)].max()  # a ute's bonnet is ahead of its cab, east
    # And its left is on its left: the model isn't mirrored (right in its own frame is south, facing east).
    p, *_ = parked_cars.model(3, 5)
    right = p[:, 0] > 0.8
    assert (n[right] < N0 + 30).all()


def test_no_car_or_line_off_the_ground_in_water_or_on_a_bank():
    planned = cp.plan([park(box(0, 20, 60, 60))], ROAD)
    half = lambda e, n: np.where(np.asarray(e) < E0 + 30, 10.0, np.nan)
    lake = lambda e, n: np.where(np.asarray(e) < E0 + 30, np.nan, 10.2)
    for meshes, _ in (built(planned, half), built(planned, flat, lake)):
        assert max(m.positions[:, 0].max() for m in meshes) < 33.0
    meshes, stats = built(planned, slope(0.3), paved_ground=dry)
    assert not meshes and stats == {"bays": len(planned), "cars": 0, "solid_cars": 0, "lines": 0}


def test_no_lines_where_the_ground_isn_t_paved():
    meshes, stats = built(cp.plan([park(box(0, 20, 60, 60))], ROAD), paved_ground=dry)
    assert stats["cars"] and not stats["lines"] and not named(meshes, cp.LINE_MESH)


def test_only_cars_near_the_road_are_solid_and_the_validator_s_net_knows_them():
    planned = cp.plan([park(box(0, 20, 60, 110))], ROAD)
    meshes, stats = built(planned)
    assert stats["solid_cars"] == ((planned.car >= 0) & (planned.away <= cp.SOLID_REACH_M)).sum() < stats["cars"]
    solid = named(meshes, cp.COLLIDER_MESH)
    assert solid and not any(m.renderable for m in solid)
    assert any(solid[0].name.startswith(prefix) for _, prefix in validate.NET_COLLIDERS)


# -- OSM's -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tags, ground", [
    ({}, ""), ({"surface": "asphalt"}, "sealed"), ({"surface": "gravel"}, "bare"), ({"surface": "grass"}, "grass"),
    ({"parking": "surface", "surface": "concrete:plates"}, "concrete"), ({"parking": "street_side"}, None),
    ({"parking": "multi-storey"}, None), ({"building": "yes"}, None), ({"layer": "-1"}, None), ({"layer": "0"}, ""),
    ({"location": "underground"}, None), ({"disused": "yes"}, None), ({"covered": "yes"}, None)])
def test_only_open_car_parks_on_the_ground_are_taken(tags, ground):
    assert osm.kind_of({"amenity": "parking", **tags}) == ground


def _extract(path):
    to_lonlat = Transformer.from_crs(28355, LONLAT_CRS, always_xy=True)
    nodes, body = [], []

    def way(points, closed=False, **tags):
        refs = []
        for x, y in points:
            lon, lat = to_lonlat.transform(E0 + x, N0 + y)
            nodes.append(f'<node id="{len(nodes) + 1}" lon="{lon:.7f}" lat="{lat:.7f}"/>')
            refs.append(len(nodes))
        refs += refs[:1] if closed else []
        body.append(f'<way id="{len(body) + 1}">' + "".join(f'<nd ref="{r}"/>' for r in refs)
                    + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")

    way([(0, 20), (60, 20), (60, 37), (0, 37)], True, amenity="parking", surface="asphalt", name="Example")
    way([(100, 20), (160, 20), (160, 37), (100, 37)], True, amenity="parking", parking="underground")
    way([(-20, 28.5), (80, 28.5)], highway="service", service="parking_aisle")
    way([(30, 0), (30, 28.5)], highway="service")
    way([(-100, 0), (300, 0)], highway="residential")
    path.write_text('<osm version="0.6">' + "".join(nodes + body) + "</osm>", encoding="utf-8")
    return path


BBOX = (E0 - 500, N0 - 500, E0 + 500, N0 + 500)


def _settings(tmp_path, osm_index=""):
    return replace(config.load(), cache_dir=tmp_path, osm_index=str(osm_index))


def test_the_region_s_car_parks_come_with_the_ways_through_them(tmp_path):
    out = tmp_path / "i.sqlite"
    assert index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")["car_park"] == 2
    assert "name" not in features.query(out, "car_park", BBOX, 28355)[0].tags
    (found,) = australia(55).car_parks(BBOX, _settings(tmp_path, out))
    assert found.ground == cp.SEALED and found.shape.area == pytest.approx(60 * 17, rel=0.01)
    assert [round(a.length) for a in found.aisles] == [60] and [round(w.length, 1) for w in found.ways] == [8.5]
    assert australia(55).car_parks(BBOX, _settings(tmp_path)) == []


def test_an_index_from_before_the_car_parks_gives_none(tmp_path, monkeypatch):
    out = tmp_path / "i.sqlite"
    with monkeypatch.context() as m:
        m.setattr(features, "KINDS", {k: v for k, v in features.KINDS.items() if k != "car_park"})
        index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    assert australia(55).car_parks(BBOX, _settings(tmp_path, out)) == []
