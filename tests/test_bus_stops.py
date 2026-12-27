"""Bus stops (`core.bus_stops`): which mapped stops are the route's, where the post, shelter and bench stand, and what
stops a car."""

import math

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator.core import bus_stops, fences, grass, kerbs, signals, validate
from mapcreator.core.scene import LocalFrame
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import graph

TO_XY = Transformer.from_crs(LONLAT_CRS, 28355, always_xy=True)
LAT = -42.8
M = 1 / 111_100  # a metre of latitude, in degrees


def _found(stops, main=None):
    """`find` on Main Road, east along LAT from 147.300 to 147.320, with North Street leaving it at 147.310. `stops`:
    (metres east of 147.300, metres north of the road's line, tags)."""
    pts = {1: (147.300, LAT), 2: (147.310, LAT), 3: (147.320, LAT), 4: (147.310, LAT + 0.002)}
    data = {"elements": [{"type": "node", "id": i, "lon": x, "lat": y} for i, (x, y) in pts.items()] + [
        {"type": "way", "id": 10, "nodes": [1, 2, 3], "tags": {"highway": "secondary", **(main or {})}},
        {"type": "way", "id": 11, "nodes": [4, 2], "tags": {"highway": "residential"}}]}
    g = graph.build(data, TO_XY)
    route = graph.route(g, np.column_stack(TO_XY.transform([147.3001, 147.3199], [LAT, LAT])))
    per_m = 1 / (111_320 * math.cos(math.radians(LAT)))
    nodes = [{"id": k + 1, "xy": TO_XY.transform(147.300 + x * per_m, LAT + y * M), "tags": tags}
             for k, (x, y, tags) in enumerate(stops)]
    return bus_stops.find(g, route.xy, nodes)


def test_stops_beside_the_route_with_what_is_tagged_at_them():
    found = _found([(400, 6, {"shelter": "yes", "name": "Stop 7"}), (500, -6, {"bench": "yes", "shelter": "no"}),
                    (600, 40, {})])
    assert [(r["node"], r["side"], r["shelter"], r["bench"]) for r in found["stops"]] == [
        (1, "L", True, False), (2, "R", False, True)]
    assert found["stops"][0]["name"] == "Stop 7" and found["stops"][0]["d_m"] == pytest.approx(6.0, abs=0.1)
    assert found["skipped"] == []  # 40 m off isn't this road's at all


def test_stops_that_are_not_clearly_the_routes_are_left_out():
    north_x = 0.010 * 111_320 * math.cos(math.radians(LAT))
    found = _found([(north_x + 4, 15, {}), (400, 0.2, {}), (12, 6, {})])
    assert {r["node"]: r["reason"] for r in found["skipped"]} == {
        1: "beside_another_road", 2: "on_the_road", 3: "route_end"}
    # A one-way road's buses stop on its left.
    found = _found([(400, 6, {}), (500, -6, {})], main={"oneway": "yes"})
    assert [r["node"] for r in found["stops"]] == [1]
    assert found["skipped"] == [{"node": 2, "reason": "right_of_a_one_way_road"}]


# ----- placing and drawing -----

def _road(path=None, length=200):
    s = np.arange(0.0, length + 1.0)
    z = np.zeros_like(s)
    k = None
    if path is not None:
        on = {side: np.full(len(s), v) for side, v in (("L", 1.0), ("R", 0.0))}
        k = kerbs.Kerbs(on, {side: np.full(len(s), path) for side in "LR"}, {side: z.copy() for side in "LR"},
                        {side: np.ones(len(s), bool) for side in "LR"})
    return signals._Road(s, np.column_stack([s, z]), z, z, z + 3.5, z + 3.5, z, z, k)


def _stop(side="L", at=100.0, shelter=True, bench=False):
    return {"node": 1, "side": side, "at_m": at, "shelter": shelter, "bench": bench}


def _build(road, stops, buildings=(), height=lambda e, n: np.zeros(np.shape(e)), **kw):
    planned = bus_stops.plan({"stops": stops}, road, buildings)
    return planned, bus_stops.build(planned, road, LocalFrame(0.0, 0.0, 0.0), height=height, **kw)


def test_a_shelter_stands_back_from_the_post_on_the_side_its_traffic_comes_from():
    _, built = _build(_road(), [_stop("L"), _stop("R")])
    left, right = built.records
    assert (left["e"], left["n"]) == (100.0, 4.5) and right["n"] == -4.5
    back = bus_stops.SHELTER_GAP_M + bus_stops.LENGTH_M / 2
    assert left["shelter"]["station_m"] == pytest.approx(100 - back, abs=1.0)
    assert right["shelter"]["station_m"] == pytest.approx(100 + back, abs=1.0)
    assert left["shelter"]["front_m"] == bus_stops.VERGE_FRONT_M
    assert built.stats["shelters"] == 2


def test_a_post_stands_behind_a_sealed_shoulder():
    road = _road()
    road.clear = {"L": np.full(len(road.s), 1.9), "R": np.zeros(len(road.s))}
    _, built = _build(road, [_stop("L"), _stop("R")])
    left, right = built.records
    assert left["n"] == pytest.approx(3.5 + 1.9) and right["n"] == pytest.approx(-4.5)


def test_a_shelter_fits_the_footpath_or_stands_behind_it():
    wide, _ = bus_stops.front_m(_road(path=6.0), "L", 50)
    assert wide == kerbs.CHANNEL_M + bus_stops.FRONT_MAX_M  # near the kerb, not across a wide footpath
    snug, on_path = bus_stops.front_m(_road(path=2.4), "L", 50)
    assert on_path and snug - kerbs.CHANNEL_M + bus_stops.DEPTH_M == pytest.approx(2.4 - bus_stops.BACK_GAP_M)
    narrow, on_path = bus_stops.front_m(_road(path=1.5), "L", 50)
    assert not on_path and narrow > kerbs.CHANNEL_M + 1.5
    # No kerb on the right.
    assert bus_stops.front_m(_road(path=6.0), "R", 50) == (bus_stops.VERGE_FRONT_M, False)


def test_only_a_tagged_shelter_or_bench_is_drawn():
    _, built = _build(_road(), [_stop(shelter=False)])
    assert built.stats == {"stops": 1, "shelters": 0, "benches": 0, "left_out": {}}
    _, built = _build(_road(), [_stop(shelter=False, bench=True)])
    assert built.stats["benches"] == 1 and "bench" in built.records[0]
    assert bus_stops.build(None, _road(), LocalFrame(0.0, 0.0, 0.0)).meshes == []


def test_a_shelter_never_stands_in_a_building_a_mouth_or_on_a_steep_bank():
    road = _road()
    wall = shapely.box(94.0, 6.0, 99.0, 12.0)  # where it's due: it moves further back
    planned, built = _build(road, [_stop()], [wall])
    at = built.records[0]["shelter"]["station_m"]
    assert at + bus_stops.LENGTH_M / 2 <= 94.0 - bus_stops.BUILDING_CLEAR_M + 1e-6
    planned, built = _build(road, [_stop()], [shapely.box(80.0, 6.0, 110.0, 12.0)])
    assert planned["stops"][0]["spots"] == [] and built.stats["shelters"] == 0
    assert built.records[0]["shelter_left_out"] == "building_in_the_way" and built.stats["stops"] == 1
    # A mouth over the shelter's place but not the post's; and one over both.
    mouth = {"L": (road.s > 80) & (road.s < 99), "R": np.zeros(len(road.s), bool)}
    _, built = _build(road, [_stop()], blocked=mouth)
    assert built.stats["stops"] == 1 and built.records[0]["shelter_left_out"] == "no_clear_place"
    mouth["L"] = (road.s > 80) & (road.s < 120)
    _, built = _build(road, [_stop()], blocked=mouth)
    assert built.records[0]["left_out"] == "no_clear_place" and built.meshes == []
    # A guard rail keeps out the shelter alone, and so does a bank.
    _, built = _build(road, [_stop()], no_shelter={"L": np.ones(len(road.s), bool), "R": mouth["R"]})
    assert built.stats["stops"] == 1 and built.stats["shelters"] == 0
    _, built = _build(road, [_stop()], height=lambda e, n: -0.5 * np.asarray(n, float))
    assert built.records[0]["shelter_left_out"] == "ground_too_steep"


def test_posts_already_standing_are_kept_clear_of():
    road = _road()
    _, built = _build(road, [_stop()], posts=[(100.0, 4.5), (96.0, 6.5)])
    r = built.records[0]
    assert math.hypot(r["e"] - 100.0, r["n"] - 4.5) >= bus_stops.POST_CLEAR_M
    i = road.index(r["shelter"]["station_m"])
    box = shapely.Polygon(bus_stops.rectangle(road, "L", i, r["shelter"]["front_m"]))
    assert box.distance(shapely.Point(96.0, 6.5)) >= bus_stops.CLEAR_M


def test_a_shelters_front_is_open_and_its_walls_are_solid():
    _, built = _build(_road(), [_stop()])
    walls = [m for m in built.meshes if m.name.startswith("1WALL_BUSSTOP_")]
    assert walls and not any(m.renderable for m in walls)
    e, n = np.concatenate([m.positions[:, 0] for m in walls]), -np.concatenate([m.positions[:, 2] for m in walls])
    at = built.records[0]["shelter"]["station_m"]
    front = 3.5 + bus_stops.VERGE_FRONT_M
    inside = (np.abs(e - at) < bus_stops.LENGTH_M / 2 - 0.15) & (n > front - 0.01)
    assert not inside.any()  # corners only at the back's ends and the ends' own faces
    assert n.min() >= 3.5 + bus_stops.POST_OFFSET_M - signals.COLLIDER_W  # nothing over the road
    assert n.max() == pytest.approx(front + bus_stops.DEPTH_M, abs=0.01)
    for m in built.meshes:
        m.validate()
        p = m.positions.astype(float)[m.triangles]
        face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        assert ((face * m.normals.astype(float)[m.triangles].mean(axis=1)).sum(axis=1) >= -1e-9).all()


def test_trees_and_poles_keep_off_every_place_a_shelter_may_take():
    road = _road()
    planned, built = _build(road, [_stop()])
    zone = bus_stops.zone(planned, road)
    assert shapely.contains_xy(zone, 100.0, 4.5)
    for spot in planned["stops"][0]["spots"]:
        assert zone.contains(shapely.Polygon(bus_stops.rectangle(road, "L", road.index(spot["station_m"]),
                                                                 spot["front_m"])))
    assert bus_stops.zone({"stops": []}, road) is None and bus_stops.zone(None, road) is None


def test_the_validator_checks_the_stops_colliders():
    assert ("bus stop post and shelter", "1WALL_BUSSTOP_") in validate.SCENERY_COLLIDERS
    assert "1WALL_BUSSTOP_" in validate.KERB_COLLIDERS


def test_a_paddock_fence_breaks_round_a_shelter_on_the_verge():
    road = _road(length=400)
    _, built = _build(road, [_stop(at=200.0), _stop("R", at=200.0, shelter=False)])
    zone = bus_stops.drawn_zone(built.records, road, fences.SHELTER_CLEAR_M)
    c = {"s": road.s, "xy": road.xy, "heading": np.zeros(len(road.s))}
    sec = {"half_left": road.half["L"], "half_right": road.half["R"]}
    paddocks = [shapely.box(-50, 4, 450, 300), shapely.box(-50, -300, 450, -4)]
    p = fences.plan(c, sec, paddocks, lambda xy: np.full(len(xy), grass.PASTURE, dtype=object), keep_out=zone)
    assert sorted(r.side for r in p.runs) == ["L", "L", "R"]  # the bare stop breaks nothing
    assert all(not shapely.LineString(r.xy).intersects(zone) for r in p.runs)
    assert bus_stops.drawn_zone([], road, 1.0) is None
