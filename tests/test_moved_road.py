import copy

import numpy as np
from pyproj import Transformer

from mapcreator.core import road_bench
from mapcreator.core.centreline import distance_to_polyline
from mapcreator.pipeline import follow_road
from mapcreator.providers.osm import graph, line_fixes, moved_road, roads

EPSG = 28355
TO_XY = Transformer.from_crs(7844, EPSG, always_xy=True)
TO_LONLAT = Transformer.from_crs(EPSG, 7844, always_xy=True)
O = np.array([500_000.0, 5_300_000.0])


def _data(places, ways):
    nodes = []
    for n, p in places.items():
        lon, lat = TO_LONLAT.transform(*(O + p))
        nodes.append({"type": "node", "id": n, "lon": lon, "lat": lat})
    return {"elements": nodes + [{"type": "way", "id": w, "nodes": ids, "tags": {"highway": "tertiary"} | tags}
                                 for w, (ids, tags) in ways.items()]}


PLACES = {1: (0, 0), 2: (200, 0), 3: (400, 0), 4: (600, 0), 5: (200, -30), 6: (200, -400), 7: (400, 25)}
WAYS = {10: ([1, 2, 3], {}), 11: ([4, 3], {}), 12: ([2, 5, 6], {})}


def _xy(data, way):
    at = {e["id"]: (e["lon"], e["lat"]) for e in data["elements"] if e["type"] == "node"}
    ids = next(e["nodes"] for e in data["elements"] if e["type"] == "way" and e["id"] == way)
    return np.column_stack(TO_XY.transform(*np.array([at[n] for n in ids]).T)) - O


def _moved(data, dy=8.0):
    g = graph.build(data, TO_XY)
    route = graph.route(g, O + np.array([[50.0, 0], [550.0, 0]]))
    line = moved_road.node_line(route, data, TO_XY)
    assert line.nodes == [1, 2, 3, 4] and line.ways == [10, 10, 11]
    s = np.arange(0, 601, 4.0)
    at = O + np.column_stack([s, 0 * s])
    move = np.column_stack([0 * s, dy * np.clip((s - 60) / 60, 0, 1)])
    return moved_road.MovedRoad(line, road_bench.Followed(s, at, move), TO_XY, TO_LONLAT)


def test_the_route_moves_and_its_side_road_bends_across():
    data = _data(PLACES, WAYS)
    before = copy.deepcopy(data)
    moved = _moved(data)
    out = moved.on(data)
    assert data == before
    a, b, side = _xy(out, 10), _xy(out, 11), _xy(out, 12)
    assert np.allclose(a[0], (0, 0), atol=0.01) and np.allclose(a[-1], (400, 8), atol=0.01)
    assert (np.diff(a[:, 0]) > 0).all() and (np.diff(b[:, 0]) < 0).all()  # in the way's own order, either way round
    assert np.allclose(side[0], (200, 8), atol=0.01)
    assert 3 < side[1, 1] + 30 < 6  # part of the way
    assert np.allclose(side[2], (200, -400), atol=0.01)
    assert not line_fixes.redrawn({10: next(e["nodes"] for e in out["elements"] if e["id"] == 10)})


def test_every_other_answer_agrees():
    data = _data(PLACES, WAYS)
    moved = _moved(data)
    moved.on(data)
    service = moved.on(_data({3: (400, 0), 7: (400, 25), 9: (300, 300)}, {20: ([3, 7], {"highway": "service"})}))
    assert np.allclose(_xy(service, 20)[0], (400, 8), atol=0.01)
    gates = moved.on({"elements": [e for e in data["elements"] if e.get("id") == 3]})["elements"]
    assert np.allclose(np.array(TO_XY.transform(gates[0]["lon"], gates[0]["lat"])) - O, (400, 8), atol=0.01)
    rail = moved.on(_data({3: (400, 0), 17: (400, 25)}, {30: ([3, 17], {"railway": "rail"})}))
    assert np.allclose(_xy(rail, 30)[1], (400, 25), atol=0.01)


def test_the_same_route_is_found_on_the_moved_road():
    data = _data(PLACES, WAYS)
    moved = _moved(data)
    points = moved.points(O + np.array([[50.0, 0], [550.0, 1.0]]))
    assert np.allclose(points - O, [(50, 0), (550, 9)], atol=0.01)
    route = graph.route(graph.build(moved.on(data), TO_XY), points)
    assert [route.ways[int(w)]["id"] for w in route.seg_way][-1] == 11
    assert distance_to_polyline(moved.followed.xy[20:130], route.xy).max() < 0.3


def test_bridges_rings_corners_and_level_crossings_are_held():
    places = PLACES | {8: (600, 300)}
    data = _data(places, {10: ([1, 2], {"bridge": "yes"}), 13: ([2, 3], {}), 11: ([4, 3], {}), 14: ([4, 8], {})})
    line = moved_road.NodeLine([1, 2, 3, 4, 8], [10, 13, 11, 14], np.array([places[n] for n in (1, 2, 3, 4, 8)], float))
    hold = follow_road._hold(line, data, [{"id": 3, "tags": {"railway": "level_crossing"}}])
    assert hold == [(0.0, 200.0), (600.0, 600.0), (395.0, 405.0)]
    places[-1001] = places[3]
    data = _data(places, {10: ([1, 2, -1001, 4], {})})
    line = moved_road.NodeLine([1, 2, -1001, 4], [10, 10, 10], np.array([places[n] for n in (1, 2, 3, 4)], float))
    assert follow_road._hold(line, data, []) == [(200.0, 400.0), (400.0, 600.0)]  # redrawn already (`line_fixes`)


def test_the_attribution_says_how_much_moved():
    note = roads.selection_note({"overpass_filter": "x", "followed_m": "4508"}, build="test")
    assert "4508 m of the route was moved" in note and "State of Tasmania, CC BY 4.0" in note
