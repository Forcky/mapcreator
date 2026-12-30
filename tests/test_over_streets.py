"""A building with a street under it (`core.over_streets`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import buildings as B
from mapcreator.core import canopies
from mapcreator.core import over_streets as O
from mapcreator.core.scene import LocalFrame
from mapcreator.core.streets import DRIVEWAY, ROAD, Street
from mapcreator.providers.osm import streets as osm

E0, N0, GROUND = 500_000.0, 5_000_000.0, 100.0


def box(x0, y0, x1, y1):
    return shapely.box(E0 + x0, N0 + y0, E0 + x1, N0 + y1)


def street(*at, width=6.0):
    return Street(shapely.LineString([(E0 + x, N0 + y) for x, y in at]), width, ROAD)


def built(found, keep=None):
    summary = {}
    frame = LocalFrame(E0, N0, GROUND)
    meshes = B.building_meshes(found, lambda e, n: np.full(np.shape(e), GROUND), frame, np.random.default_rng(1), summary=summary, keep=keep)
    return meshes, summary


def faces(meshes, *names):
    """Those meshes' triangles, east, north and height over the ground."""
    out = [np.asarray(m.positions, float)[np.asarray(m.triangles)][..., [0, 2, 1]] * (1, -1, 1) for m in meshes if m.name.startswith(names)]
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def in_the_way(meshes, x, y, low=0.2, high=4.3):
    """Whether a wall or a collider crosses a place at a truck's height."""
    at = shapely.Point(x, y)
    return any(shapely.LineString(t[:, :2]).distance(at) < 0.2 and t[:, 2].min() < high and t[:, 2].max() > low
               for t in faces(meshes, "BUILDING", "1WALL"))


def test_a_footbridge_between_two_offices_hangs_over_the_street():
    offices = [B.Building(box(-30, -20, -6, 20), "commercial"), B.Building(box(6, -20, 30, 20), "commercial")]
    bridge = B.Building(box(-6, -2, 6, 2))
    found = [*offices, bridge]
    assert O.mark(found, [street((0, -80), (0, 80))]) == 1
    assert [b.over is not None for b in found] == [False, False, True]
    meshes, summary = built([bridge])
    assert summary["over_streets"] == 1
    assert not any(in_the_way(meshes, x, y) for x in range(-6, 7) for y in (-2, 2))
    under = faces(meshes, "BUILDING_SOFFIT")
    assert under[:, :, 2].min() == pytest.approx(O.ROOM_M, abs=0.01)
    assert not len(faces(meshes, "1WALL"))  # nothing to run into
    assert faces(meshes, "BUILDING_ROOF")[:, :, 2].min() > O.ROOM_M + 2


def test_a_street_goes_through_a_big_building_and_the_rest_of_it_stands():
    flats = B.Building(box(-30, -8, 30, 8), "apartments", levels=5)
    assert O.mark([flats], [street((0, -80), (0, -8)), street((0, -8), (0, 8)), street((0, 8), (0, 80))]) == 1  # split where it goes in
    assert flats.over.area == pytest.approx((6 + 2 * O.BESIDE_M) * 16, rel=0.01)
    meshes, _ = built([flats])
    assert not any(in_the_way(meshes, x, y) for x in (-3, 0, 3) for y in (-8, 0, 8))
    assert all(in_the_way(meshes, *at) for at in ((-20, -8), (20, 8), (-30, 0), (30, 0), (-4, 0), (4, 0)))  # and beside the way through
    beside = faces(meshes, "BUILDING_WALL")
    normal = np.cross(beside[:, 1] - beside[:, 0], beside[:, 2] - beside[:, 0])
    inner = np.abs(beside[:, :, 0].mean(axis=1) + 4) < 0.01  # the wall on the street's west looks east
    assert inner.any() and (np.abs(normal[inner, 0]) > 0).all()
    whole, _ = built([B.Building(flats.poly, "apartments", levels=5)])
    assert faces(meshes, "BUILDING_ROOF")[:, :, 2].max() == pytest.approx(faces(whole, "BUILDING_ROOF")[:, :, 2].max())


@pytest.mark.parametrize("line", [[(-9, -80), (-9, 80)], [(0, -80), (0, 0)], [(-10.5, 0), (-9.5, 11)]], ids=["its corner", "into it", "across a corner"])
def test_a_street_that_only_touches_a_building_leaves_it_whole(line):
    house = B.Building(box(-10, -10, 10, 10), "house")
    assert O.mark([house], [street(*line)]) == 0 and house.over is None


def test_a_building_the_map_has_off_the_ground_is_as_high_as_it_says():
    b = B.from_osm_tags(box(-6, -2, 6, 2), {"building": "yes", "height": "9", "min_height": "5.5"})
    assert b.over_m == 5.5
    O.mark([b], [])
    meshes, _ = built([b])
    assert faces(meshes, "BUILDING_OVER", "BUILDING_SOFFIT")[:, :, 2].min() == pytest.approx(5.5, abs=0.01)
    assert faces(meshes, "BUILDING_ROOF")[:, :, 2].max() == pytest.approx(9.0, abs=0.1)
    assert not any("shed" in m.material for m in meshes)
    assert B.from_osm_tags(b.poly, {"building": "yes", "building:min_level": "2"}).over_m == pytest.approx(7.2)
    for tags in ({"min_height": "0"}, {"building:min_level": "0"}, {"min_height": "12", "height": "9"}, {"min_height": "1"}):
        assert B.from_osm_tags(b.poly, {"building": "yes"} | tags).over_m is None


def test_one_over_the_road_is_drawn_and_one_beside_it_in_the_way_is_not():
    over, by = B.Building(box(-6, -2, 6, 2), over_m=5.5), B.Building(box(2, 20, 20, 40))
    O.mark([over, by], [])
    road = shapely.LineString([(E0, N0 - 80), (E0, N0 + 80)])
    got = B.select([over, by], shapely.get_coordinates(road), road.buffer(5), 100.0)
    assert len(got) == 1 and got[0].over.equals(got[0].poly)


def test_a_house_on_a_street_is_a_mistake_unless_the_map_says_there_s_a_way_through():
    house = B.Building(box(-6, -4, 6, 5))
    line = street((0, -80), (0, 80)).line
    assert O.mark([house], [Street(line, 6.0, ROAD)]) == 0 and house.over is None
    assert O.mark([house], [Street(line, 6.0, ROAD, covered=True)]) == 1
    assert 60 < house.over.area < 80 and house.kind == "unknown"  # with a way through, and not hung over the street
    assert O.mark([beside := B.Building(house.poly), B.Building(box(6, -10, 20, 10))], [Street(line, 6.0, ROAD)]) == 1
    assert beside.over is beside.poly  # it's on the next building


def test_a_driveway_under_the_flats_is_lower_and_an_open_roof_keeps_its_posts():
    flats, roof = B.Building(box(-10, -8, 10, 8), "apartments"), B.Building(box(-10, 20, 10, 30), "canopy")
    assert O.mark([flats, roof], [Street(street((0, -80), (0, 80)).line, 3.5, DRIVEWAY)]) == 1 and roof.over is None
    meshes, _ = built([flats])
    assert faces(meshes, "BUILDING_OVER")[:, :, 2].min() == pytest.approx(O.DRIVE_ROOM_M, abs=0.01)


def test_no_post_of_an_awning_stands_in_the_road():
    """The shops' awnings on Auckland's Karangahape Road had theirs 0.8 m inside its edge."""
    shop, awning, shelter = B.Building(box(-15, 8, 15, 20), "commercial"), B.Building(box(-15, 3, 15, 8), "canopy"), B.Building(box(40, -2, 46, 2), "canopy")
    main, drive = Street(street((-80, 0), (80, 0)).line, 7.0, ROAD), Street(street((0, -80), (0, 7)).line, 3.5, DRIVEWAY)
    assert O.mark([shop, awning, shelter], [drive]) == 0 and awning.road is None
    O.mark([shop, awning, shelter], [main, drive])
    stood = canopies.posts(awning, shop.poly)
    assert len(stood) and not len(canopies.off_the_road(stood, awning.road, True))
    lone = canopies.posts(shelter, None)
    assert np.array_equal(canopies.off_the_road(lone, shelter.road, False), lone)  # it would hang on nothing
    assert len(canopies.off_the_road(lone, box(38, 0, 48, 9), False)) == len(lone) / 2 > 0


def test_a_way_through_a_building_is_one_of_the_streets(monkeypatch):
    at = [(147.30, -42.88), (147.301, -42.88)]
    ways = [{"type": "way", "id": k, "nodes": [1, 2], "tags": {"highway": "residential"} | tags}
            for k, tags in enumerate(({}, {"tunnel": "building_passage"}, {"tunnel": "yes"}))]
    data = {"elements": [{"type": "node", "id": k + 1, "lon": x, "lat": y} for k, (x, y) in enumerate(at)] + ways}
    monkeypatch.setattr(osm.roads, "for_bbox", lambda *a: data)
    monkeypatch.setattr(osm.roads, "service_ways_for_bbox", lambda *a: {"elements": []})
    assert [w.covered for w in osm.ways(None, (0, 0, 1, 1), 28355)] == [False, True]
