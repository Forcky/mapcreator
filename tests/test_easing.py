"""A preview that turns back is put right where the person's points allow it (`service.easing`), and only there."""

import json
from dataclasses import replace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mapcreator import config
from mapcreator.job import Job, Waypoint
from mapcreator.pipeline import route_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import overpass
from mapcreator.service import easing, routing
from mapcreator.service.api import ServiceSettings, ShownRoutes, create_app
from mapcreator.service.routing import DevRouter, GraphHopperRouter

LAT0, LON0 = -42.8, 147.3
M_LAT, M_LON = 111_100.0, 81_800.0  # metres per degree there, near enough for a test
OVERPASS = replace(config.load(), osm_index="")


@pytest.fixture(autouse=True)
def _no_other_osm(monkeypatch):
    monkeypatch.setattr(overpass, "fetch", lambda query, settings, **kw: {"elements": []})


def at(x: float, y: float) -> Waypoint:
    """A point `x` m east and `y` m north of the origin."""
    return Waypoint(lon=round(LON0 + x / M_LON, 7), lat=round(LAT0 + y / M_LAT, 7))


def roads(nodes: dict, *ways) -> dict:
    out = []
    for i, (x, y) in nodes.items():
        w = at(x, y)
        out.append({"type": "node", "id": i, "lon": w.lon, "lat": w.lat})
    for i, (refs, tags) in enumerate(ways, start=100):
        out.append({"type": "way", "id": i, "nodes": list(refs), "tags": tags})
    return {"elements": out}


def divided() -> dict:
    """Main Road, two one-way carriageways 9 m apart (east on the south side), joined at both ends and every 800 m."""
    xs = range(0, 4001, 400)
    south = {i + 1: (x, 0) for i, x in enumerate(xs)}
    north = {i + 21: (x, 9) for i, x in enumerate(xs)}
    main = {"highway": "secondary", "oneway": "yes", "name": "Main Road"}
    return roads({**south, **north}, (list(south), main), (list(north)[::-1], main),
                 *[((i, i + 20), {"highway": "residential", "name": f"Cross Street {i}"}) for i in range(1, 12, 2)])


def side_street(length_m: float) -> dict:
    nodes = {i + 1: (x, 0) for i, x in enumerate(range(0, 2001, 200))}
    return roads({**nodes, 50: (1000, length_m)},
                 (list(nodes), {"highway": "secondary", "name": "Main Road"}),
                 ((6, 50), {"highway": "residential", "name": "Side Street"}))


def divided_with_a_short_cut() -> dict:
    """`divided`, and a straight road from its start to beyond its far end, shorter than Main Road."""
    data = divided()
    more = roads({60: (0, -300), 61: (4000, -300)},
                 ((60, 61), {"highway": "residential", "name": "Back Road"}),
                 ((1, 60), {"highway": "residential", "name": "West Street"}),
                 ((11, 61), {"highway": "residential", "name": "East Street"}))
    for e in more["elements"]:
        e["id"] += 1000 if e["type"] == "way" else 0
    return {"elements": data["elements"] + more["elements"]}


def block(side_m: float = 60) -> dict:
    """A town block 1 km square, with a side street into it halfway along its south side."""
    main = {"highway": "secondary"}
    return roads({1: (0, 0), 2: (500, 0), 3: (1000, 0), 4: (1000, 1000), 5: (0, 1000), 6: (500, side_m)},
                 ((1, 2, 3), {**main, "name": "South Street"}), ((3, 4), {**main, "name": "East Street"}),
                 ((4, 5), {**main, "name": "North Street"}), ((5, 1), {**main, "name": "West Street"}),
                 ((2, 6), {"highway": "residential", "name": "Side Street"}))


def dev(data: dict) -> DevRouter:
    return DevRouter(settings=OVERPASS, fetch=lambda q, s: data)


def builds(preview: dict, data: dict, tmp_path, monkeypatch) -> None:
    """The route stage takes the eased points, as a job from the web app."""
    monkeypatch.setattr(route_stage.osm_roads, "for_bbox", lambda bbox, settings: data)
    points = [Waypoint(**w) for w in preview["waypoints"]]
    job = Job(track_id="eased", waypoints=points, guide=routing.guide(preview, points))
    route_stage.run(job, config.load(), WorkDir(tmp_path / "w"))


def test_a_start_on_the_wrong_side_of_a_divided_road_moves_across(tmp_path, monkeypatch):
    # Clicked on the westbound side, going east: the route goes west to the next gap and turns round.
    points = [at(1700, 9), at(3500, 0)]
    router = dev(divided())
    assert "turns_back" in router._route(points, routing.check_region(points))
    preview = router.preview(points)
    assert "turns_back" not in preview and preview["eased"] == [easing.START_MOVED]
    assert preview["length_m"] == pytest.approx(1800, abs=30)
    moved, finish = (Waypoint(**w) for w in preview["waypoints"])
    assert finish == points[1]  # untouched
    assert moved.lat == pytest.approx(at(0, 0).lat, abs=1e-6) and moved.lon == pytest.approx(points[0].lon, abs=5e-5)
    builds(preview, divided(), tmp_path, monkeypatch)


def test_a_finish_on_the_wrong_side_of_a_divided_road_moves_across(tmp_path, monkeypatch):
    points = [at(200, 0), at(2300, 9)]
    preview = dev(divided()).preview(points)
    assert "turns_back" not in preview and preview["eased"] == [easing.FINISH_MOVED]
    assert preview["length_m"] == pytest.approx(2100, abs=30)
    assert preview["waypoints"][0] == points[0].model_dump()
    builds(preview, divided(), tmp_path, monkeypatch)


def test_what_the_router_said_is_kept(monkeypatch):
    router = dev(divided())
    route = router._route
    monkeypatch.setattr(router, "_route", lambda *a, **how: {**route(*a, **how), "eased": [routing.BY_ROAD]})
    assert router.preview([at(1700, 9), at(3500, 0)])["eased"] == [routing.BY_ROAD, easing.START_MOVED]


def test_both_ends_can_be_on_the_wrong_side():
    preview = dev(divided()).preview([at(900, 9), at(3000, 9)])
    # West all the way would be the wrong way: east needs both ends moved.
    assert "turns_back" not in preview and set(preview["eased"]) == {easing.START_MOVED, easing.FINISH_MOVED}
    assert preview["length_m"] == pytest.approx(2100, abs=40)


def test_a_point_just_inside_a_side_street_is_passed(tmp_path, monkeypatch):
    points = [at(100, 0), at(1000, 35), at(1900, 0)]
    preview = dev(side_street(60)).preview(points)
    assert "turns_back" not in preview and preview["eased"] == [easing.passed_message(2)]
    assert preview["waypoints"] == [points[0].model_dump(), points[2].model_dump()]
    builds(preview, side_street(60), tmp_path, monkeypatch)


def test_a_point_in_between_on_the_wrong_side_of_a_divided_road_moves_across(tmp_path, monkeypatch):
    # Leaving the point out isn't enough: the shortest way without it is Back Road. So it moves to the side the route
    # drives.
    data = divided_with_a_short_cut()
    points = [at(0, -150), at(1700, 9), at(3000, -300)]
    router = dev(data)
    assert "turns_back" in router._route(points, routing.check_region(points))
    preview = router.preview(points)
    assert "turns_back" not in preview and preview["eased"] == [easing.moved_message(2)]
    _, moved, finish = (Waypoint(**w) for w in preview["waypoints"])
    assert finish == points[2]
    assert moved.lat == pytest.approx(at(0, 0).lat, abs=1e-6) and moved.lon == pytest.approx(points[1].lon, abs=5e-5)
    builds(preview, data, tmp_path, monkeypatch)


def test_a_circuit_with_a_point_on_the_wrong_side_or_in_a_side_street_is_put_right():
    for clicked, message in ((at(500, 30), easing.moved_message(2)), (at(1000, 500), None)):
        points = [at(0, 300), clicked, at(1000, 600), at(400, 1000), at(0, 300)]
        router = dev(block())
        preview = router.preview(points, circuit=True)
        assert "turns_back" not in preview
        if message is None:
            assert "eased" not in preview
        else:
            assert "turns_back" in router._route(points, routing.check_region(points), circuit=True)
            assert preview["eased"][0] in (message, easing.passed_message(2))
        got = preview.get("waypoints") or [w.model_dump() for w in points]
        assert got[0] == got[-1] and len(got) >= easing.MIN_CIRCUIT_POINTS


def test_a_circuit_s_first_point_moves_at_both_ends():
    points = [at(500, 30), at(1000, 500), at(500, 1000), at(0, 500), at(500, 30)]
    router = dev(block())
    assert "turns_back" in router._route(points, routing.check_region(points), circuit=True)
    preview = router.preview(points, circuit=True)
    assert "turns_back" not in preview and preview["eased"] == [easing.mouth_message(1)]
    got = [Waypoint(**w) for w in preview["waypoints"]]
    assert got[0] == got[-1] and got[1:-1] == points[1:-1]
    Job(track_id="lap", waypoints=got, circuit=True)


def test_a_point_up_a_side_street_moves_back_to_the_corner(tmp_path, monkeypatch):
    points = [at(100, 0), at(1000, 180), at(1900, 0)]
    preview = dev(side_street(300)).preview(points)
    assert "turns_back" not in preview and preview["eased"] == [easing.mouth_message(2)]
    start, moved, finish = (Waypoint(**w) for w in preview["waypoints"])
    assert [start, finish] == [points[0], points[2]]
    assert moved.lat == pytest.approx(at(0, 0).lat, abs=1e-6)
    assert abs(moved.lon - points[1].lon) * M_LON < easing.CLEAR_M + 2 * easing._Line.STEP_M
    builds(preview, side_street(300), tmp_path, monkeypatch)


def test_a_circuit_s_points_up_side_streets_move_back_to_the_corners():
    for first, points in ((False, [at(0, 300), at(500, 170), at(1000, 600), at(400, 1000), at(0, 300)]),
                          (True, [at(500, 170), at(1000, 500), at(500, 1000), at(0, 500), at(500, 170)])):
        preview = dev(block(200)).preview(points, circuit=True)
        assert "turns_back" not in preview and preview["eased"] == [easing.mouth_message(1 if first else 2)]
        got = [Waypoint(**w) for w in preview["waypoints"]]
        assert got[0] == got[-1] and len(got) == len(points)
        assert (got[0] != points[0]) == first


def test_a_point_well_up_a_side_street_is_still_refused():
    # 280 m up it, the person may well have meant to go there: they get the build's own words.
    preview = dev(side_street(300)).preview([at(100, 0), at(1000, 280), at(1900, 0)])
    assert "eased" not in preview and "waypoints" not in preview
    assert "drives 280 m in and back out" in preview["turns_back"]["message"]


def test_a_point_in_a_gap_in_the_median_goes_back_onto_the_road(tmp_path, monkeypatch):
    # As on North Shore Boulevard, Townsville: the route goes in through the gap, up the far side, back through the next
    # gap and on. Without the point the shortest way is East Road, and the nearest other place on the route is the gap
    # itself, 4 m on. A metre in, the point counts as on the road it is beside (`graph.AT_JUNCTION_M`).
    main, cross = {"highway": "secondary", "oneway": "yes", "name": "Main Road"}, {"highway": "service"}
    data = roads({1: (0, 600), 2: (0, 16), 3: (0, 0), 4: (0, -1000), 5: (-16, 0), 6: (-16, 16), 7: (-16, 600),
                  8: (-16, -1000), 9: (500, 600), 10: (500, -1000)},
                 ((1, 2, 3, 4), main), ((8, 5, 6, 7), main), ((3, 5), cross), ((6, 2), cross), ((4, 8), cross),
                 ((1, 9), {"highway": "residential", "name": "North Road"}),
                 ((9, 10), {"highway": "residential", "name": "East Road"}),
                 ((10, 4), {"highway": "residential", "name": "South Road"}))
    beside = dev(data).preview([at(500, 500), at(-1, 0), at(250, -1000)])
    assert not {"eased", "waypoints", "turns_back"} & set(beside)
    points = [at(500, 500), at(-8.5, 0), at(250, -1000)]
    preview = dev(data).preview(points)
    assert "turns_back" not in preview and preview["eased"] == [easing.mouth_message(2)]
    assert preview["length_m"] == beside["length_m"]
    moved = Waypoint(**preview["waypoints"][1])
    assert moved.lon == pytest.approx(at(0, 0).lon, abs=1e-6) and abs(moved.lat - points[1].lat) * M_LAT < 10
    builds(preview, data, tmp_path, monkeypatch)


def test_a_there_and_back_drive_isn_t_cut_short():
    # Out to the end and home again: finishing where the route first passes the finish would leave no route at all.
    there = [at(100, 0), at(1500, 0), at(105, 0)]
    assert "turns_back" in dev(side_street(60)).preview(there)


def test_a_good_route_is_asked_for_once_and_left_alone():
    asked = []
    router = dev(side_street(60))
    route = router._route
    router._route = lambda *a: asked.append(a) or route(*a)
    preview = router.preview([at(100, 0), at(1900, 0)])
    assert len(asked) == 1 and not {"eased", "waypoints", "turns_back"} & set(preview)


# -- GraphHopper: a way round a corner no car can take --------------------------------------------------------------

SHARP = [(0, 0), (1000, 0), (100, 260), (100, 2000)]  # a 164 degree corner between two roads that meet in a V
ROUND = [(0, 0), (1000, 0), (1300, 150), (1300, 2000), (100, 2000)]


def graphhopper(answer) -> tuple[GraphHopperRouter, list]:
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        asked.append(body)
        xy = answer(body)
        if xy is None:
            return httpx.Response(400, json={"message": "no", "hints": [{"details": "x.ConnectionNotFoundException"}]})
        coords = [[at(*p).lon, at(*p).lat] for p in xy]
        length = float(np.hypot(*np.diff(np.array(xy, float), axis=0).T).sum())
        return httpx.Response(200, json={"paths": [{"distance": length, "points": {
            "type": "LineString", "coordinates": coords}}]})

    return GraphHopperRouter("http://router.example.org:8989/",
                             client=httpx.Client(transport=httpx.MockTransport(handler))), asked


def test_a_corner_no_car_can_take_is_gone_round():
    router, asked = graphhopper(lambda body: ROUND if "custom_model" in body else SHARP)
    points = [at(0, 0), at(100, 2000)]
    preview = router.preview(points)
    assert preview["eased"] == [easing.OTHER_WAY] and "turns_back" not in preview
    assert preview["waypoints"] == [p.model_dump() for p in points]
    assert "custom_model" not in asked[0] and "ch.disable" not in asked[0]
    body = asked[-1]
    assert body["ch.disable"] is True
    assert body["custom_model"]["priority"] == [{"if": "in_off0", "multiply_by": "0"}]
    (area,) = body["custom_model"]["areas"]["features"]
    ring = np.array(area["geometry"]["coordinates"][0])
    # On the road the corner turns into, a few metres past it, and clear of the road it leaves.
    x, y = (ring.mean(axis=0) - [LON0, LAT0]) * [M_LON, M_LAT]
    assert 980 < x < 990 and 2 < y < 6


def test_a_way_round_much_longer_than_the_route_isn_t_taken():
    far = [(0, 0), (1000, 0), (6000, 150), (6000, 2000), (100, 2000)]
    router, _ = graphhopper(lambda body: far if "custom_model" in body else SHARP)
    preview = router.preview([at(0, 0), at(100, 2000)])
    assert "eased" not in preview
    assert "at a corner too sharp for a car" in preview["turns_back"]["message"]


def test_turning_round_further_on_isn_t_a_way_round():
    # Kept off one gap in the median, the router turns at the next, 600 m on, and comes back down the other side.
    uturn = [(0, 0), (1000, 0), (1000, 10), (600, 10), (600, 2000)]
    later = [(0, 0), (1600, 0), (1600, 16), (600, 16), (600, 2000)]
    router, asked = graphhopper(lambda body: later if "custom_model" in body else uturn)
    preview = router.preview([at(0, 0), at(600, 2000)])
    assert "custom_model" in asked[-1] and "eased" not in preview
    assert "U-turn" in preview["turns_back"]["message"]


def test_no_way_round_leaves_the_first_answer():
    router, asked = graphhopper(lambda body: None if "custom_model" in body else SHARP)
    assert "turns_back" in router.preview([at(0, 0), at(100, 2000)])
    assert len(asked) <= 1 + easing.MAX_ASKS


def test_a_point_the_route_needs_is_only_left_out_once():
    # Three sharp corners in turn, and a middle point no route without it goes near: one request to find that out.
    def answer(body):
        if len(body["points"]) == 2:
            return [(0, 0), (-2000, 0), (-2000, 2000)]
        n = len(body.get("custom_model", {}).get("priority", []))
        return [SHARP, [(0, 0), (900, 0), (50, 220), (100, 2000)], [(0, 0), (800, 0), (30, 180), (100, 2000)],
                ROUND][n] + [(-2000, 2000)]

    router, asked = graphhopper(answer)
    preview = router.preview([at(0, 0), at(100, 2000), at(-2000, 2000)])
    assert preview["eased"] == [easing.OTHER_WAY] and "turns_back" not in preview
    assert sum(len(body["points"]) == 2 for body in asked) == 1


def test_points_are_only_moved_once_nothing_else_works(monkeypatch):
    """Dec 2026, a route in western Queensland: tries at moving a point used up the requests that the change that works
    needed. So they wait until the rest has failed, and then the last turn's go first."""
    points = [at(0, 0), at(1000, 0), at(2000, 0), at(3000, 0)]
    moved, order = at(1000, 9), []

    def preview(turn: float | None) -> dict:
        out = {"coordinates": [[w.lon, w.lat] for w in (points[0], points[-1])], "length_m": 3000.0}
        if turn is not None:
            out["turns_back"] = {"along_m": turn, "retraced_m": 0.0, "lon": at(turn, 0).lon, "lat": at(turn, 0).lat}
        return out

    def ease(way_round_works: bool) -> dict:
        order.clear()

        def route(sent, avoid):
            if moved in sent:
                order.append("move")
                return preview(None)
            order.append("round" if avoid else len(sent))
            if avoid and way_round_works and len(sent) == 3:
                return preview(None)
            return preview(1000.0 if len(sent) == 4 else 1500.0)

        def moves(shown, now, avoid, to_xy, circuit=False):
            if shown["turns_back"]["along_m"] == 1000.0:  # only the first turn has a place to move to
                yield [now[0], (1, moved), *now[2:]], avoid, easing.moved_message(2)

        monkeypatch.setattr(easing, "_moves", moves)
        return easing.ease(route, points, routing.check_region(points).to_xy(), (ValueError,))

    eased = ease(way_round_works=True)
    assert "turns_back" not in eased and "move" not in order
    eased = ease(way_round_works=False)
    assert "turns_back" not in eased and order[-1] == "move" and order.count("move") == 1
    # What was changed on the way to the dead end isn't told.
    assert eased["eased"] == [easing.moved_message(2)] and len(eased["waypoints"]) == 4


# -- the web app ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("route_guide", [True, False])
def test_a_job_is_built_from_the_eased_points(tmp_path, route_guide):
    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads", ip_salt="salt",
                               worker_token="w" * 40, route_guide=route_guide)
    app = create_app(settings, router=dev(divided()), turnstile=None, storage=None)
    client = TestClient(app, client=("203.0.113.7", 50000))
    points = [at(1700, 9).model_dump(), at(3500, 0).model_dump()]
    shown = client.post("/api/route-preview", json={"waypoints": points}).json()
    assert shown["eased"] == [easing.START_MOVED]
    r = client.post("/api/jobs", json={"job": {"track_id": "eased", "waypoints": points}})
    assert r.status_code == 201
    job = client.post("/api/worker/claim", headers={"Authorization": f"Bearer {'w' * 40}"}).json()["job"]
    line = [dict(zip(("lon", "lat"), c)) for c in (shown["coordinates"][0], shown["coordinates"][-1])]
    assert job["waypoints"] == (line if route_guide else points)  # without a guide, as sent
    assert bool(job.get("guide")) is route_guide


class _Once:
    """A router that gives the preview once; asked again, it takes another road that turns back."""

    def __init__(self, line):
        self.line, self.asked = line, 0

    def preview(self, waypoints):
        self.asked += 1
        out = {"coordinates": [[p.lon, p.lat] for p in self.line], "length_m": 3000.0}
        if self.asked > 1:
            out["turns_back"] = {"message": "The route turns back on itself."}
        return out


def test_a_job_is_guided_along_the_preview_the_person_saw(tmp_path):
    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads", ip_salt="salt",
                               worker_token="w" * 40, route_guide=True)
    router = _Once([at(0, 0), at(1000, 0), at(1000, 1000), at(2000, 1000)])
    app = create_app(settings, router=router, turnstile=None, storage=None)
    client = TestClient(app, client=("203.0.113.7", 50000))
    ends = [at(0, 0).model_dump(), at(2000, 1000).model_dump()]
    client.post("/api/route-preview", json={"waypoints": ends})
    # The page's points, sampled along the line: no second ask.
    job = {"track_id": "seen", "waypoints": [ends[0], at(1000, 0).model_dump(), at(1000, 900).model_dump(), ends[1]]}
    assert client.post("/api/jobs", json={"job": job}).status_code == 201 and router.asked == 1
    claimed = client.post("/api/worker/claim", headers={"Authorization": f"Bearer {'w' * 40}"}).json()["job"]
    assert claimed["waypoints"] == job["waypoints"] and len(claimed["guide"]) == 3 and claimed["guide"][0]
    # Points off the line, or on it in another order, are another road: the router is asked.
    for middle in ([at(1000, 1200)], [at(1000, 900), at(900, 0)]):
        other = {"track_id": "other", "waypoints": [ends[0], *(p.model_dump() for p in middle), ends[1]]}
        before = router.asked
        assert client.post("/api/jobs", json={"job": other}).status_code == 422 and router.asked == before + 1


def test_a_job_starts_on_the_road_the_preview_did(tmp_path, monkeypatch):
    # The start was clicked 8 m from the corner, nearer Side Street: the router began on Main Road, and the build, on
    # the points alone, begins up Side Street.
    points = [at(1006, 8), at(1900, 0)]
    line = [at(1006, 0), at(1900, 0)]
    preview = {"coordinates": [[p.lon, p.lat] for p in line], "length_m": 894.0}
    assert routing.line_ends(preview, points) == line
    middle = at(1500, 0)
    assert routing.line_ends(preview, [points[0], middle, points[1]]) == [line[0], middle, line[1]]
    monkeypatch.setattr(route_stage.osm_roads, "for_bbox", lambda bbox, settings: side_street(60))
    lengths = [route_stage.run(Job(track_id="corner", waypoints=w), config.load(), WorkDir(tmp_path / n))["length_m"]
               for n, w in (("clicked", points), ("line", routing.line_ends(preview, points)))]
    assert lengths[0] > lengths[1] + 10 and lengths[1] == pytest.approx(894, abs=5)


def test_a_shown_route_is_forgotten_after_an_hour():
    now = [0.0]
    shown = ShownRoutes(clock=lambda: now[0])
    points = [at(0, 0), at(1000, 0)]
    preview = {"coordinates": [[p.lon, p.lat] for p in points], "length_m": 1000.0}
    shown.add(points, {**preview, "turns_back": {"message": "no"}})
    assert shown.find(points) is None  # a refused preview is never kept
    shown.add(points, preview)
    assert shown.find(points) == preview
    now[0] = 3601.0
    assert shown.find(points) is None
