"""The build follows the route preview's path (`Job.guide`), so it drives the road the person saw.

On 21 Dec 2026 a Canberra road the preview passed was refused five times over: routed through the points alone, the
build's own roads took point 2 into a side street and straight back out, where the preview had driven on round it."""

import json

import numpy as np
import pytest

from mapcreator import config
from mapcreator.job import MAX_GUIDE_POINTS, Job, Waypoint
from mapcreator.pipeline import route_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import graph, overpass
from mapcreator.service import routing


@pytest.fixture(autouse=True)
def _no_other_osm(monkeypatch):
    """The route stage's other OSM asks find nothing: no test asks the public Overpass server."""
    monkeypatch.setattr(overpass, "fetch", lambda query, settings, **kw: {"elements": []})


def road_with_a_loop() -> dict:
    """A secondary road east along latitude -42.80 (nodes every 0.002 degrees), and a residential loop leaving it at
    node 4 (147.306), running about 55 m north, east along -42.7995 and back down to node 9 (147.316)."""
    nodes = [{"type": "node", "id": i + 1, "lon": 147.300 + i * 0.002, "lat": -42.80} for i in range(11)]
    main = {"type": "way", "id": 100, "nodes": [n["id"] for n in nodes], "tags": {"highway": "secondary"}}
    corners = [{"type": "node", "id": 60, "lon": 147.306, "lat": -42.7995},
               {"type": "node", "id": 61, "lon": 147.316, "lat": -42.7995}]
    loop = {"type": "way", "id": 102, "nodes": [4, 60, 61, 9],
            "tags": {"highway": "residential", "name": "Loop Circuit"}}
    return {"elements": [*nodes, *corners, main, loop]}


# Point 2 just inside the loop's west end: round the loop is shorter, but residential costs more, so the build's own
# routing goes in and straight back out.
POINTS = [Waypoint(lon=147.301, lat=-42.80), Waypoint(lon=147.30615, lat=-42.7995), Waypoint(lon=147.319, lat=-42.80)]
# The preview's path: on round the loop.
PREVIEW = {"coordinates": [[147.301, -42.80], [147.306, -42.80], [147.306, -42.7995], [147.30615, -42.7995],
                           [147.316, -42.7995], [147.316, -42.80], [147.319, -42.80]], "length_m": 1900.0}


def test_the_guide_is_points_along_the_preview_s_path_leg_by_leg():
    legs = routing.guide(PREVIEW, POINTS)
    assert len(legs) == 2
    # Leg 1: about 470 m from point 1 to point 2, a point every 100 m and 25 m apart round the corner, none within 25 m
    # of either end.
    assert 5 <= len(legs[0]) <= 10
    # Leg 2 runs round the loop: its points lie along -42.7995 and down the far side.
    assert any(abs(p.lat + 42.7995) < 1e-6 and 147.307 < p.lon < 147.316 for p in legs[1])
    assert all(isinstance(p, Waypoint) for leg in legs for p in leg)


def test_a_long_road_s_guide_keeps_within_the_limit():
    lons = np.linspace(147.0, 147.8, 400)  # about 65 km
    preview = {"coordinates": [[float(x), -42.8] for x in lons], "length_m": 65000.0}
    legs = routing.guide(preview, [Waypoint(lon=147.0, lat=-42.8), Waypoint(lon=147.8, lat=-42.8)])
    assert 0 < sum(len(leg) for leg in legs) <= MAX_GUIDE_POINTS


def test_the_build_takes_a_short_link_the_preview_took(tmp_path, monkeypatch):
    """Dec 2026, in the Snowy Mountains: a preview took a short track from one road to the next, round a corner too sharp
    for a car. The build costs a track higher, had no guide point on it, and took the corner."""
    def at(x, y):
        return round(147.3 + x / 81_700, 7), round(-42.8 + y / 111_100, 7)

    places = {1: (0, 0), 2: (300, 0), 3: (360, 0), 4: (300, 30), 5: (-600, 480)}
    data = {"elements": [
        *[{"type": "node", "id": i, "lon": at(*p)[0], "lat": at(*p)[1]} for i, p in places.items()],
        {"type": "way", "id": 100, "nodes": [1, 2, 3], "tags": {"highway": "tertiary", "name": "Bend Road"}},
        {"type": "way", "id": 101, "nodes": [3, 4, 5], "tags": {"highway": "tertiary", "name": "Top Road"}}]}
    link = {"elements": [*data["elements"][:5], {"type": "way", "id": 102, "nodes": [2, 4], "tags": {"highway": "track"}}]}
    monkeypatch.setattr(route_stage.osm_roads, "for_bbox", lambda bbox, settings: data)
    monkeypatch.setattr(route_stage, "tracks_for", lambda *a, **kw: (link, True))
    points = [Waypoint(lon=at(*p)[0], lat=at(*p)[1]) for p in ((40, 0), (-500, 430))]
    line = [at(40, 0), at(300, 0), at(300, 30), at(-500, 430)]
    guide = routing.guide({"coordinates": line, "length_m": 1184.0}, points)
    assert any(abs(p.lon - at(300, 0)[0]) < 1e-6 and 0 < p.lat + 42.8 < 30 / 111_100 for p in guide[0])
    with pytest.raises(route_stage.RouteTurnsBack):
        route_stage.run(Job(track_id="link", waypoints=points), config.load(), WorkDir(tmp_path / "alone"))
    summary = route_stage.run(Job(track_id="link", waypoints=points, guide=guide), config.load(), WorkDir(tmp_path / "w"))
    assert summary["length_m"] == pytest.approx(1184, abs=20)


def test_the_guide_has_points_on_a_link_whose_bends_are_drawn_gently():
    # East 260 m, round to the left through 160 degrees in eight bends 5 m apart, 30 m of link among them, and away.
    line, way = [(0.0, 0.0), (260.0, 0.0)], 0.0
    for turn, length in ((23, 5), (23, 5), (23, 5), (21, 30), (25, 5), (25, 5), (20, 500)):
        way += np.radians(turn)
        line.append((line[-1][0] + length * np.cos(way), line[-1][1] + length * np.sin(way)))
    line = [[147.3 + x / 81_700, -42.8 + y / 111_100] for x, y in line]
    points = [Waypoint(lon=line[k][0], lat=line[k][1]) for k in (0, -1)]
    (leg,) = routing.guide({"coordinates": line, "length_m": 815.0}, points)
    on_link = [p for p in leg if line[4][1] < p.lat < line[5][1]]
    assert on_link and len(leg) < 15


def test_no_guide_where_a_point_is_nowhere_near_the_path():
    far = [POINTS[0], Waypoint(lon=147.306, lat=-42.79), POINTS[2]]
    assert routing.guide(PREVIEW, far) is None


def test_the_build_refuses_the_road_routed_through_the_points_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(route_stage.osm_roads, "for_bbox", lambda bbox, settings: road_with_a_loop())
    with pytest.raises(route_stage.RouteTurnsBack):
        route_stage.run(Job(track_id="loop", waypoints=POINTS), config.load(), WorkDir(tmp_path / "w"))


def test_the_build_follows_the_preview_s_path_and_builds_it(tmp_path, monkeypatch):
    monkeypatch.setattr(route_stage.osm_roads, "for_bbox", lambda bbox, settings: road_with_a_loop())
    job = Job(track_id="loop", waypoints=POINTS, guide=routing.guide(PREVIEW, POINTS))
    work = WorkDir(tmp_path / "w")
    summary = route_stage.run(job, config.load(), work)
    line = json.loads((work.stage(route_stage.STAGE) / "route.geojson").read_text())["features"][0]
    lon = np.array([c[0] for c in line["geometry"]["coordinates"]])
    assert lon.max() > 147.318 and summary["retraced_m"] == 0.0
    # Round the loop's far end, as the preview went.
    assert any(abs(c[0] - 147.316) < 1e-5 and abs(c[1] + 42.7995) < 1e-5 for c in line["geometry"]["coordinates"])


def test_a_guide_the_build_can_t_follow_falls_back_to_the_points(tmp_path, monkeypatch):
    monkeypatch.setattr(route_stage.osm_roads, "for_bbox", lambda bbox, settings: road_with_a_loop())
    # Guide points nowhere near the build's roads are left out: the route is the points' own, refused as before.
    lost = [[Waypoint(lon=147.303, lat=-42.79)], [Waypoint(lon=147.312, lat=-42.79)]]
    with pytest.raises(route_stage.RouteTurnsBack):
        route_stage.run(Job(track_id="loop", waypoints=POINTS, guide=lost), config.load(), WorkDir(tmp_path / "w"))


def test_a_job_s_guide_has_one_list_per_leg():
    with pytest.raises(ValueError, match="one list of points per leg"):
        Job(track_id="loop", waypoints=POINTS, guide=[[]])


def divided_road() -> dict:
    """Main Road's two one-way sides 9 m apart, east along -42.80 and west along -42.79992, joined every
    0.004 degrees."""
    east = [{"type": "node", "id": i + 1, "lon": round(147.300 + i * 0.002, 6), "lat": -42.80} for i in range(11)]
    west = [{"type": "node", "id": i + 21, "lon": round(147.300 + i * 0.002, 6), "lat": -42.79992} for i in range(11)]
    main = {"highway": "secondary", "oneway": "yes", "name": "Main Road"}
    gaps = [{"type": "way", "id": 110 + i, "nodes": [i, i + 20], "tags": {"highway": "residential"}}
            for i in range(1, 12, 2)]
    return {"elements": [
        *east, *west, *gaps, {"type": "way", "id": 100, "nodes": [n["id"] for n in east], "tags": main},
        {"type": "way", "id": 101, "nodes": [n["id"] for n in west][::-1], "tags": main}]}


def test_a_point_on_the_wrong_side_of_the_road_doesn_t_spoil_the_preview_s_path(tmp_path, monkeypatch):
    # The middle point lies on the preview's line as the router has it, but on the other side as the build has it.
    monkeypatch.setattr(route_stage.osm_roads, "for_bbox", lambda bbox, settings: divided_road())
    points = [Waypoint(lon=x, lat=y) for x, y in ((147.301, -42.80), (147.309, -42.79993), (147.319, -42.80))]
    guide = [[Waypoint(lon=x, lat=-42.80) for x in xs]
             for xs in ((147.3025, 147.305, 147.307), (147.311, 147.313, 147.317))]
    with pytest.raises(route_stage.RouteTurnsBack):
        route_stage.run(Job(track_id="side", waypoints=points), config.load(), WorkDir(tmp_path / "alone"))
    job = Job(track_id="side", waypoints=points, guide=guide)
    summary = route_stage.run(job, config.load(), WorkDir(tmp_path / "w"))
    assert summary["retraced_m"] == 0.0 and summary["length_m"] == pytest.approx(0.018 * 81_700, rel=0.02)


def test_a_circuit_s_first_point_on_the_wrong_road_doesn_t_spoil_the_preview_s_path(tmp_path, monkeypatch):
    """Dec 2026, a circuit in the Adelaide Hills: its first point, moved onto the preview's line, was beside another
    road as the build had it, so every try went in and back out there. Here it's just inside a side street."""
    xs, ys = (147.300, 147.306, 147.312), (-42.80, -42.792)
    nodes = {1: (xs[0], ys[0]), 2: (xs[1], ys[0]), 3: (xs[2], ys[0]), 4: (xs[2], ys[1]), 5: (xs[0], ys[1]),
             6: (xs[1], -42.7990)}
    data = {"elements": [
        *[{"type": "node", "id": i, "lon": x, "lat": y} for i, (x, y) in nodes.items()],
        {"type": "way", "id": 100, "nodes": [1, 2, 3, 4, 5, 1], "tags": {"highway": "secondary", "name": "Block Road"}},
        {"type": "way", "id": 101, "nodes": [2, 6], "tags": {"highway": "residential", "name": "Side Street"}}]}
    monkeypatch.setattr(route_stage.osm_roads, "for_bbox", lambda bbox, settings: data)
    first = Waypoint(lon=xs[1], lat=-42.79996)
    points = [first, Waypoint(lon=xs[2], lat=-42.796), Waypoint(lon=xs[0], lat=-42.796), first]
    line = [[xs[1], ys[0]], [xs[2], ys[0]], [xs[2], ys[1]], [xs[0], ys[1]], [xs[0], ys[0]], [xs[1], ys[0]]]
    with pytest.raises(route_stage.RouteTurnsBack):
        route_stage.run(Job(track_id="lap", waypoints=points, circuit=True), config.load(), WorkDir(tmp_path / "alone"))
    job = Job(track_id="lap", waypoints=points, circuit=True,
              guide=routing.guide({"coordinates": line, "length_m": 3750.0}, points))
    work = WorkDir(tmp_path / "w")
    summary = route_stage.run(job, config.load(), work)
    assert summary["retraced_m"] == 0.0 and summary["length_m"] == pytest.approx(3750, rel=0.02)
    # The lap still starts at the first place for a start line beside the person's first point.
    route = json.loads((work.stage(route_stage.STAGE) / "route.geojson").read_text())["features"][0]
    lon, lat = route["geometry"]["coordinates"][0][:2]
    assert abs(lat - ys[0]) < 1e-5 and abs(lon - xs[1]) * 81_700 < 120


def test_a_path_lost_without_its_points_isn_t_replaced_by_a_longer_way(monkeypatch):
    # The second try finds a drivable route three times as long: it isn't the road the person saw.
    xy = np.array([[0.0, 0.0], [1000.0, 0.0]])
    far = np.array([[0.0, 0.0], [0.0, 1000.0], [1000.0, 1000.0], [1000.0, 0.0]])
    calls = []

    def find(data, tracks, routable, to_xy, points, *, guide=None, max_snap_m=None):
        calls.append(guide)
        if len(calls) == 2:
            return (type("R", (), {"xy": far})(), None, {})
        raise route_stage.RouteTurnsBack("turned back", kind="turns_back", xy=(500.0, 0.0))

    monkeypatch.setattr(route_stage, "find_route", find)
    monkeypatch.setattr(route_stage, "refusal", lambda *a: None)
    with pytest.raises(route_stage.RouteTurnsBack):
        route_stage.find_guided_route({}, {}, True, None, xy, [np.array([[400.0, 0.0], [500.0, 0.0]])], 64.0)
    assert len(calls) == 3 and calls[-1] is None  # guided, guided without the point, then the points alone
    assert calls[1][0].tolist() == [[400.0, 0.0]]


def _route(*xy) -> graph.Route:
    xy = np.array(xy, dtype=float)
    return graph.Route(xy=xy, seg_way=np.arange(len(xy) - 1), ways=[{"id": i} for i in range(len(xy))], retraced_m=0.0)


def test_a_route_starts_at_a_corner_it_has_no_room_to_round():
    # A metre up a side street, then a right angle onto the road meant; and the same at the finish.
    trimmed = route_stage.trim_ends(_route((0, 1), (0, 0), (300, 0), (600, 50), (601, 48)))
    assert trimmed.xy.tolist() == [[0, 0], [300, 0], [600, 50]] and trimmed.seg_way.tolist() == [1, 2]


def test_a_route_ends_before_a_hairpin_too_tight_to_drive_just_short_of_its_finish():
    # Four corners of 27 to 55 degrees, 0.5 m apart, 13 m before the finish.
    line, way = [(0.0, 0.0), (300.0, 0.0)], 0.0
    for turn, length in ((27, 0.5), (43, 0.5), (55, 0.5), (33, 13.0)):
        way += np.radians(turn)
        line.append((line[-1][0] + length * np.cos(way), line[-1][1] + length * np.sin(way)))
    assert route_stage.trim_ends(_route(*line)).xy.tolist() == [[0.0, 0.0], [300.0, 0.0]]


@pytest.mark.parametrize("xy", [
    [(0, 14), (0, 0), (300, 0)],  # room for a 12 m bend
    [(0, 1), (0.5, 0), (300, 0)][1:] + [(600, 0)],  # no corner
    [(0, 1), (0, 0), (100, 0)],  # cut, it would be too short for a track
    [(0, 40), (0, 0), (-39, 5), (-300, 5)],  # a corner further in is the route's own
], ids=["room", "straight", "short", "further in"])
def test_other_ends_are_left_alone(xy):
    route = _route(*xy)
    assert route_stage.trim_ends(route) is route
