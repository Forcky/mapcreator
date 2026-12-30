"""Closed circuits (`core.circuit`): a loop of road built whole, with counted laps, and never one that meets itself."""

import copy
import dataclasses
import json
import re
import shutil
from collections import Counter

import httpx
import numpy as np
import pytest
import shapely
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mapcreator import config, regions
from mapcreator.core import ai_line, circuit, damp, grass, kn5, online, package, pit_boxes, snow, start_line, validate
from mapcreator.core import layout as layouts
from mapcreator.core import centreline as cl
from mapcreator.core.scene import Dummy, LocalFrame
from mapcreator.job import Job, Waypoint
from mapcreator.pipeline import (mesh_stage, profile_stage, route_stage, scenery_stage, section_stage, track_stage,
                                 validate_stage)
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.esa import worldcover
from mapcreator.providers.osm import graph as osm_graph
from mapcreator.providers.osm import roads as osm_roads
from mapcreator.service import db, refusals, routing, worker
from mapcreator.service.api import ServiceSettings, ShownRoutes, create_app

STAGES = (route_stage, profile_stage, section_stage, mesh_stage, scenery_stage, track_stage, validate_stage)
EMPTY = {"elements": []}


def layout_model(track, layout):
    """A layout's KN5s, read as one (`validate`): its own, and the one its track's layouts share."""
    files = re.findall(r"^FILE=(\S+)", (track / f"models_{layout}.ini").read_text(), re.M)
    assert files == [f"{track.name}_{layout}.kn5", f"{track.name}_shared.kn5"]
    return validate._merged([kn5.read(track / f) for f in files])


def ring(n=60, a=600.0, b=420.0):
    """A closed oval, `n` segments."""
    t = np.linspace(0, 2 * np.pi, n + 1)
    xy = np.column_stack([a * np.cos(t), b * np.sin(t)])
    xy[-1] = xy[0]
    return xy


def block(w=420.0, h=300.0, step=30.0):
    """A town block's four straights, a node every `step` metres, from its south-west corner."""
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h], [0, 0]], float)
    out = [corners[:1]]
    for p, q in zip(corners[:-1], corners[1:]):
        k = round(np.hypot(*(q - p)) / step)
        out.append(p + (q - p) * (np.arange(1, k + 1) / k)[:, None])
    return np.vstack(out)


# -- the line ----------------------------------------------------------------------------------------------------------

def test_a_loop_rolled_starts_elsewhere_and_stays_the_same_loop():
    xy, way = block(), np.arange(len(block()) - 1)
    length = cl.cumulative(xy)[-1]
    for at in (0.0, 45.0, 60.0, length - 1.0, length):
        out, ways = circuit.roll(xy, way, at)
        assert circuit.is_closed(out) and len(ways) == len(out) - 1
        assert cl.cumulative(out)[-1] == pytest.approx(length)
        want = [np.interp(at % length, cl.cumulative(xy), xy[:, k]) for k in (0, 1)]
        assert np.allclose(out[0], want)
        middle = (out[:-1] + out[1:]) / 2  # each segment keeps its own way
        for m, w in zip(middle, ways):
            a, b = xy[w], xy[w + 1]
            assert abs(np.hypot(*(m - a)) + np.hypot(*(b - m)) - np.hypot(*(b - a))) < 1e-6


def test_a_loop_meets_itself_at_a_shared_place_or_a_crossing_and_an_oval_never():
    assert circuit.crosses_itself(ring()) == circuit.crosses_itself(block()) == ([], [])
    eight = np.array([[0, 0], [100, 100], [200, 0], [200, 100], [100, 0], [0, 100], [0, 0]], float)
    along, earlier = circuit.crosses_itself(eight)[0][0]
    assert along > earlier
    shared = np.array([[0, 0], [100, 0], [200, 50], [200, -50], [100, 0], [50, -80], [0, 0]], float)
    along, earlier = circuit.crosses_itself(shared)[0][0]
    assert earlier == pytest.approx(100.0) and along > 200


def test_the_seam_is_the_nearest_plain_straight_clear_of_what_it_must_avoid():
    xy = block()
    at = circuit.seam(xy, 0.0, [], np.zeros(0))
    assert min(abs(at - c) for c in (0, 420, 720, 1140, 1440)) >= circuit.SEAM_CORNER_M
    moved = circuit.seam(xy, 0.0, [(at - 100, at + 100)], np.zeros(0))
    assert abs(moved - at) > 100
    assert circuit.seam(xy, 0.0, [(0.0, 1440.0)], np.zeros(0)) is None


def test_a_loop_never_starts_on_road_it_drives_twice():
    # From the end of a side road 200 m long, round the block and back up it: the side road is its longest segment.
    xy = np.vstack([[[210, -200]], [[210, 0]], block()[8:], block()[1:8], [[210, 0]], [[210, -200]]])
    side = 200.0
    length = cl.cumulative(xy)[-1]
    assert circuit.driven_twice(xy, np.array([100.0, length - 100.0, 700.0])).tolist() == [True, True, False]
    for at_m in (circuit.longest_segment_middle(xy), circuit.seam(xy, 0.0, [], np.zeros(0))):
        assert side <= at_m <= length - side


def test_smoothing_a_loop_closes_it_without_a_kink_and_leaves_an_open_line_alone():
    line = cl.smooth(ring(), closed=True)
    assert np.array_equal(line.xy[0], line.xy[-1]) and line.curvature[0] == line.curvature[-1]
    assert abs(line.heading[-1] - line.heading[0]) == pytest.approx(2 * np.pi)
    assert np.allclose(np.hypot(*np.diff(line.xy, axis=0).T), line.s[1] - line.s[0], rtol=2e-3)
    steps = np.diff(np.concatenate([line.heading, line.heading[1:4] + line.heading[-1] - line.heading[0]]))
    assert np.abs(steps[-6:]).max() < 0.02
    open_line = ring()[:40]
    a, b = cl.smooth(open_line), cl.smooth(open_line, closed=False)
    assert np.array_equal(a.xy, b.xy)


# -- the job -----------------------------------------------------------------------------------------------------------

LOOP = [{"lon": 147.30, "lat": -42.80}, {"lon": 147.31, "lat": -42.80}, {"lon": 147.31, "lat": -42.81},
        {"lon": 147.30, "lat": -42.80}]


def test_a_circuit_s_points_go_round_a_loop():
    assert Job(track_id="loop", waypoints=LOOP, circuit=True).circuit
    with pytest.raises(ValidationError, match="first again"):
        Job(track_id="loop", waypoints=LOOP[:3], circuit=True)
    with pytest.raises(ValidationError, match="at least 3 different"):
        Job(track_id="loop", waypoints=[LOOP[0], LOOP[1], LOOP[0]], circuit=True)


def test_only_a_circuit_s_stored_job_and_hash_know_of_circuits():
    plain, loop = (Job(track_id="loop", waypoints=LOOP, circuit=c) for c in (False, True))
    assert "circuit" not in db.job_dict(plain) and db.job_dict(loop)["circuit"] is True
    assert db.route_hash(plain) != db.route_hash(loop)


# -- made-up roads, in Tasmania's metres -------------------------------------------------------------------------------

E0, N0 = 520000.0, 5260000.0
TASMANIA = regions.region_for(147.25, -42.81)
TO_LONLAT = TASMANIA.to_lonlat()


def osm(*roads):
    """OSM data for lines of (x, y, tags), nodes at the same place shared."""
    ids, nodes, ways = {}, [], []
    for w, (xy, tags) in enumerate(roads, start=1):
        refs = []
        for x, y in np.asarray(xy, float):
            key = (round(x, 3), round(y, 3))
            if key not in ids:
                ids[key] = len(ids) + 1
                lon, lat = TO_LONLAT.transform(E0 + x, N0 + y)
                nodes.append({"type": "node", "id": ids[key], "lon": lon, "lat": lat})
            refs.append(ids[key])
        ways.append({"type": "way", "id": w, "nodes": refs, "tags": tags})
    return {"elements": nodes + ways}


def at(x, y):
    lon, lat = TO_LONLAT.transform(E0 + x, N0 + y)
    return {"lon": round(lon, 7), "lat": round(lat, 7)}


STREET = {"highway": "residential", "name": "Block Street", "maxspeed": "50", "surface": "asphalt"}
SIDE = {"highway": "unclassified", "name": "Side Road"}


def town():
    """The block, drawn as two ways, with a side road off its south side."""
    xy = block()
    return osm((xy[:25], STREET), (xy[24:], STREET), ([(210, 0), (210, -60), (210, -150)], SIDE))


ROUND_THE_BLOCK = [at(100, 1), at(419, 150), at(200, 299), at(1, 150), at(100, 1)]


def find(data, points, circuit_=True):
    region = regions.job_region([Waypoint(**p) for p in points])
    xy = np.column_stack(region.to_xy().transform([p["lon"] for p in points], [p["lat"] for p in points]))
    return route_stage.find_guided_route(data, EMPTY, False, region.to_xy(), xy, None, 64.0, circuit=circuit_)


def test_the_route_goes_round_and_starts_at_a_plain_straight_near_the_first_point():
    route, _, _ = find(town(), ROUND_THE_BLOCK)
    assert circuit.is_closed(route.xy) and cl.cumulative(route.xy)[-1] == pytest.approx(1440, abs=2)
    x, y = route.xy[0] - [E0, N0]
    assert abs(y) < 1 and 20 <= x <= 400 and abs(x - 210) >= route_stage.SEAM_JUNCTION_M
    # The same points as a road with two ends keep their own start.
    road, _, _ = find(town(), ROUND_THE_BLOCK[:4], circuit_=False)
    assert np.hypot(*(road.xy[0] - [E0 + 100, N0])) < 1.5


@pytest.mark.parametrize("points, kind", [
    ([at(100, 0), at(200, 0), at(210, -100), at(100, 0)], "turns_back"),
    ([at(210, -100), at(419, 150), at(200, 299), at(1, 150), at(210, -100)], "side_road"),  # starts in the side road
])
def test_a_loop_that_drives_road_twice_is_refused(points, kind):
    with pytest.raises(osm_graph.RouteError) as e:
        find(town(), points)
    assert e.value.kind == kind
    if kind == "side_road":
        assert str(e.value).startswith("Point 1 is in a side road")  # not point 5, the first sent again


def eight():
    """Two loops joined by one crossroads."""
    left = [(0, 0), (-150, 100), (-300, 100), (-300, -100), (-150, -100), (0, 0)]
    right = [(0, 0), (150, 100), (300, 100), (300, -100), (150, -100), (0, 0)]
    return osm((left, STREET), (right, STREET))


def test_a_loop_that_crosses_its_own_road_is_refused_in_words_the_page_explains():
    points = [at(-300, 0), at(-75, -50), at(75, 50), at(300, 0), at(75, -50), at(-75, 50), at(-300, 0)]
    with pytest.raises(osm_graph.RouteError) as e:
        find(eight(), points)
    assert e.value.kind == "crosses_itself" and refusals.kind_of(str(e.value)) == "crosses_itself"
    assert np.hypot(*(np.asarray(e.value.xy) - [E0, N0])) < 1.0


def test_a_circuit_that_turns_back_is_told_to_add_points():
    message = route_stage.turns_back_message(122.0, 0.0, point=0, road="Main Road", closed=True)
    assert "at point 1 (Main Road) and drives 122 m of road twice" in message and "add a point" in message
    assert "Add a point" in refusals.explain(message, None, {"circuit": True, "waypoints": []})["fix"]


def test_every_refusal_of_a_circuit_has_its_words():
    said = {"circuit_too_short": route_stage.too_short_message(250.0, closed=True),
            "turns_back": route_stage.turns_back_message(122.0, 0.0, point=0, road="Main Road", closed=True),
            "crosses_itself": route_stage.meets_itself_message(), "no_start_straight": route_stage.NO_SEAM_MESSAGE}
    for kind, message in said.items():
        assert refusals.kind_of(message) == kind and kind in refusals.TEXT and kind in refusals.ROUTE_KINDS


# -- the preview -------------------------------------------------------------------------------------------------------

@pytest.fixture
def town_roads(monkeypatch):
    def use(data):
        monkeypatch.setattr(osm_roads, "for_bbox", lambda bbox, settings, **kw: copy.deepcopy(data))
        monkeypatch.setattr(route_stage, "tracks_for", lambda bbox, settings, **kw: (EMPTY, False))
    return use


def points(ps):
    return [Waypoint(**p) for p in ps]


def test_the_development_preview_passes_a_loop_and_its_guide_goes_round_it(town_roads):
    town_roads(town())
    pts = points(ROUND_THE_BLOCK)
    preview = routing.DevRouter(config.load()).preview(pts, circuit=True)
    assert "turns_back" not in preview and "too_short" not in preview and "waypoints" not in preview
    assert preview["length_m"] == pytest.approx(1440, abs=2)
    guide = routing.guide(preview, pts)
    assert len(guide) == 4 and all(guide)
    Job(track_id="loop", waypoints=pts, circuit=True, guide=guide)


@pytest.mark.parametrize("data, pts, words", [
    (town, [at(210, -100), at(419, 150), at(200, 299), at(1, 150), at(210, -100)], "^Point 1 is in a side road"),
    (eight, [at(-300, 0), at(-75, -50), at(75, 50), at(300, 0), at(75, -50), at(-75, 50), at(-300, 0)],
     "crosses its own road"),
])
def test_the_preview_refuses_the_loops_the_build_does_and_marks_the_place(town_roads, data, pts, words):
    town_roads(data())
    # What it says before it moves a point (`easing`), as it would one up a side street.
    preview = routing.DevRouter(config.load())._route(points(pts), TASMANIA, circuit=True)
    back = preview["turns_back"]
    assert re.search(words, back["message"])
    x, y = TASMANIA.to_xy().transform(back["lon"], back["lat"])
    assert np.hypot(x - E0, y - N0) < 260


def graphhopper(xy):
    """A GraphHopper whose one path is `xy`."""
    lon, lat = TO_LONLAT.transform(E0 + xy[:, 0], N0 + xy[:, 1])
    path = {"distance": float(cl.cumulative(xy)[-1]),
            "points": {"coordinates": [[round(a, 6), round(b, 6)] for a, b in zip(lon, lat)]}}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"paths": [path]}))
    return routing.GraphHopperRouter("http://router", client=httpx.Client(transport=transport))


def test_the_router_s_path_is_checked_as_a_loop():
    pts = points(ROUND_THE_BLOCK)
    ok = graphhopper(block()).preview(pts, circuit=True)
    assert "turns_back" not in ok and "too_short" not in ok
    small = graphhopper(block(60, 40, 10)).preview(pts, circuit=True)
    assert small["too_short"]["message"].startswith("The circuit is 200 m round")
    unclosed = graphhopper(block()[:-3]).preview(pts, circuit=True)
    assert unclosed["turns_back"]["message"] == route_stage.NOT_CLOSED_MESSAGE


def test_a_job_s_circuit_follows_the_preview_shown_and_stays_closed():
    pts = points(ROUND_THE_BLOCK)  # the first is a metre off its road
    preview = graphhopper(np.roll(block()[:-1], -10, axis=0)[list(range(len(block()) - 1)) + [0]]).preview(
        pts, circuit=True)
    ends = routing.line_ends(preview, pts)
    assert ends[0] == ends[-1] and [ends[0].lon, ends[0].lat] == preview["coordinates"][0]
    assert ends[1:-1] == pts[1:-1]
    # The same two ends as a road, not a loop, are never given the loop's preview.
    shown = ShownRoutes()
    shown.add(pts, preview, circuit=True)
    assert shown.find(pts, circuit=True) == preview and shown.find(pts) is None


def test_a_loop_is_followed_without_a_guide_point_that_spoils_it(caplog):
    caplog.set_level("INFO")
    region = regions.job_region(points(ROUND_THE_BLOCK))
    to_xy = region.to_xy()

    def xy(ps):
        return np.column_stack(to_xy.transform([p["lon"] for p in ps], [p["lat"] for p in ps]))

    legs = [[at(160, 0), at(210, -40), at(300, 0)], [at(420, 250)], [at(100, 300)], [at(0, 60)]]  # one up Side Road
    route, _, _ = route_stage.find_guided_route(town(), EMPTY, False, to_xy, xy(ROUND_THE_BLOCK),
                                                [xy(leg) for leg in legs], 64.0, circuit=True)
    assert "path can't be followed" in caplog.text and "following the preview's path" in caplog.text
    assert circuit.is_closed(route.xy) and cl.cumulative(route.xy)[-1] == pytest.approx(1440, abs=2)


def test_the_page_offers_circuits_once_a_worker_that_builds_them_asks_for_work(tmp_path):
    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads", ip_salt="salt",
                               worker_token="w" * 40)
    router = graphhopper(block())
    client = TestClient(create_app(settings, router=router, turnstile=None, storage=None),
                        client=("203.0.113.7", 50000))

    def ask(body):
        return client.post("/api/worker/claim", headers={"Authorization": f"Bearer {'w' * 40}"}, json=body)

    def offered():
        return client.get("/api/config").json()["circuits"]

    loop = {"job": {"track_id": "loop", "waypoints": ROUND_THE_BLOCK, "circuit": True}}
    road = {"job": {"track_id": "road", "waypoints": ROUND_THE_BLOCK[:3]}}
    assert not offered() and client.post("/api/jobs", json=loop).status_code == 503
    assert ask({}).status_code == 204 and not offered()  # a worker from before circuits
    sent = []
    http = httpx.Client(transport=httpx.MockTransport(
        lambda r: (sent.append(json.loads(r.content)), httpx.Response(204))[1]))
    assert worker.WorkerApi(http, "http://web", "w" * 40).claim() is None
    assert ask(sent[0]).status_code == 204 and offered()  # as this one asks
    assert client.post("/api/jobs", json=loop).status_code == 201
    assert client.post("/api/jobs", json=road).status_code == 201
    # Put back to the old worker, the circuit waits for one that can build it, and the road behind it doesn't.
    assert ask({}).json()["job"]["track_id"].startswith("mc_road")
    assert ask({}).status_code == 204 and not offered()
    assert ask({"builds": ["circuit", "something newer"]}).json()["job"]["circuit"] is True


# -- the whole build ---------------------------------------------------------------------------------------------------

def height(x, y):
    x, y = np.asarray(x, float) - E0, np.asarray(y, float) - N0
    return 80 + 6 * np.sin(x / 170) + 5 * np.cos(y / 140) + 0.02 * x


class Ground:
    def load_corridor(self, *a, **k):
        pass

    def sample(self, x, y):
        return height(x, y)


class Crowns:
    def load_corridor(self, xy, reach):
        self.xy = np.asarray(xy)

    def crowns(self):
        rng = np.random.default_rng(1)
        lo, hi = self.xy.min(axis=0) - 100, self.xy.max(axis=0) + 100
        return lo + rng.random((1500, 2)) * (hi - lo), 6 + 10 * rng.random(1500)


REAL_REGION = regions.job_region


def ground_classes(centre_xy, reach_m, settings, elevation=None):
    """Bands of forest, woodland, bare ground and pasture across the block, as varied as the State's map has it there."""
    x, y = np.asarray(centre_xy).mean(axis=0)
    edges = (x - 5000, x - 150, x, x + 150, x + 5000)
    return grass.GroundMap([(shapely.box(a, y - 5000, b, y + 5000), kind) for a, b, kind in
                            zip(edges, edges[1:], (grass.FOREST, grass.WOODLAND, grass.BARE, grass.PASTURE))])


def made_up_region(waypoints):
    """Tasmania without its map servers: nothing here depends on whether one of them answers."""
    off = {f: None for f in ("buildings", "building_records", "power", "parcels", "kerb_lines", "street_trees",
                             "kerb_use", "speed_limits", "structures", "vegetation", "farms", "waterways", "landmarks",
                             "level_crossings", "snow_line")}
    return dataclasses.replace(REAL_REGION(waypoints), elevation=lambda s: Ground(), canopy=lambda s: Crowns(),
                               grass=ground_classes, **off)


def no_land_cover(*a, **k):
    raise OSError("no land cover in this test")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The block, built from its points to its checked track, on made-up hills."""
    with pytest.MonkeyPatch.context() as m:
        for stage in STAGES:
            if hasattr(stage, "job_region"):
                m.setattr(stage, "job_region", made_up_region)
        m.setattr(osm_roads, "for_bbox", lambda *a, **k: town())
        for name in ("railways_and_paths_for_bbox", "service_ways_for_bbox", "road_nodes_for_bbox",
                     "track_nodes_for_bbox", "street_details_for_bbox"):
            m.setattr(osm_roads, name, lambda *a, **k: EMPTY)
        m.setattr(osm_roads, "tracks_for_bbox", lambda *a, **k: (EMPTY, False))
        m.setattr(worldcover, "WorldCover", no_land_cover)
        work = WorkDir(tmp_path_factory.mktemp("circuit"))
        job = Job(track_id="block", waypoints=ROUND_THE_BLOCK, circuit=True)
        settings = dataclasses.replace(config.load(), meta_canopy=False)
        results = {stage.__name__.rpartition(".")[2]: stage.run(job, settings, work) for stage in STAGES}
    return work, results


def test_a_circuit_builds_and_passes_the_track_s_own_checks(built):
    work, results = built
    assert results["validate_stage"]["ok"]
    layouts = results["track_stage"]["layouts"]
    assert {v["name"] for v in layouts.values()} == {"Block Street (clockwise)", "Block Street (anticlockwise)"}
    assert all(v["stage_boards"] == 0 for v in layouts.values())
    ui = work.read_json(track_stage.STAGE, "block/ui/forward/ui_track.json")
    assert "circuit" in ui["tags"] and "point to point" not in ui["tags"] and "rally" not in ui["tags"]
    planned = work.read_json(track_stage.STAGE, track_stage.CAMERAS)["layouts"]
    for layout, views in planned.items():
        text = (work.root / track_stage.STAGE / "block" / layout / "data" / "cameras.ini").read_text(encoding="ascii")
        assert views and f"CAMERA_COUNT={len(views) + 1}" in text  # the one over the start line comes twice
    ring_ = work.read_json(track_stage.STAGE, "block/centreline.geojson")
    line = ring_["features"][0]["geometry"]["coordinates"]
    assert line[0] == line[-1]
    track = work.root / track_stage.STAGE / "block"
    guide = work.read_json(track_stage.STAGE, "block/road_guide.json")  # what the on-screen app reads
    assert guide["closed"] and {name for _, name, _ in guide["roads"]} == {"Block Street"}
    assert guide["line"][0][:3] == guide["line"][-1][:3] and set(guide["finish_m"]) == {"forward", "back"}
    assert "road_guide.json" in (track / "ATTRIBUTION.txt").read_text(encoding="utf-8")
    text = (track / online.FILE).read_text(encoding="utf-8")
    for key, v in layouts.items():  # what a server needs is there, under the names it's told to look for
        assert f"{v['name']}: {v['grid']}" in text
        assert all((track / f).is_file() and f in text for f in online.files(key))


@pytest.mark.parametrize("layout", ["forward", "reverse"])
def test_a_circuit_has_lap_gates_a_painted_line_and_an_ai_line_that_goes_round(built, layout):
    work, _ = built
    track = work.root / track_stage.STAGE / "block"
    model = layout_model(track, layout)
    names = {n["name"] for n in model["nodes"]}
    assert {f"AC_TIME_{k}_{side}" for k in range(3) for side in "LR"} <= names
    assert not any(n.startswith("AC_AB_") for n in names) and start_line.MESH in names
    line = ai_line.read(track / layout / "ai" / "fast_lane.ai")
    assert 0.1 < np.hypot(*(line.pos[0] - line.pos[-1])[[0, 2]]) <= validate.LAP_GAP_M
    dummies = {n["name"]: n["matrix"][3, :3] for n in model["nodes"] if n["class"] == 1 and "matrix" in n}
    gate = (dummies["AC_TIME_0_L"] + dummies["AC_TIME_0_R"]) / 2
    assert np.hypot(*(line.pos[0] - gate)[[0, 2]]) < 5
    paint = next(n for n in model["nodes"] if n["name"] == start_line.MESH)
    assert np.hypot(*(paint["vertices"]["pos"].mean(axis=0) - gate)[[0, 2]]) < 1.0
    assert not start_line.MESH[0].isdigit()  # drawn only: never a surface


@pytest.mark.parametrize("layout", ["forward", "reverse"])
def test_a_circuit_s_pit_boxes_stand_off_the_road_and_its_grid_is_whole(built, layout):
    """The game leaves a stuck car in its box: on the grid, it stopped every lap after (in game, 23 Dec 2026)."""
    work, results = built
    model = layout_model(work.root / track_stage.STAGE / "block", layout)
    at = {n["name"]: n["matrix"][3, :3] for n in model["nodes"] if n["class"] == 1 and "matrix" in n}
    pits = np.array([p for n, p in at.items() if n.startswith("AC_PIT_")])
    grid = [p for n, p in at.items() if n.startswith("AC_START_")]
    assert len(pits) == len(grid) == results["track_stage"]["layouts"][layout]["grid"] > 8
    c = np.load(work.root / profile_stage.STAGE / "centreline.npz")
    sec = np.load(work.root / section_stage.STAGE / "section.npz")
    road = mesh_stage.frame_for(c["xy"], c["z"]).to_ac(c["xy"][:, 0], c["xy"][:, 1], c["z"])[:, [0, 2]]
    away = np.hypot(*(pits[:, None, [0, 2]] - road[None]).transpose(2, 0, 1))
    assert (away - np.maximum(sec["half_left"], sec["half_right"])[None]).min() >= 1.7
    apart = np.hypot(*(pits[:, None, [0, 2]] - pits[None, :, [0, 2]]).transpose(2, 0, 1))
    assert apart[~np.eye(len(pits), dtype=bool)].min() >= pit_boxes.APART_M
    line = ai_line.read(work.root / track_stage.STAGE / "block" / layout / "ai" / "fast_lane.ai")
    i, left = pit_boxes.beside(line, pits[:, [0, 2]])
    assert (np.sign(left) * pit_boxes.bends(line)[i] >= 0.99 * pit_boxes.BENDS_MIN).all()  # or the AI stays in them
    lap = line.lap  # and no box just ahead of another is nearer the road, in its way out
    ahead = (line.length[i][None] - line.length[i][:, None] + lap / 2) % lap - lap / 2
    out = np.abs(left)
    same = np.sign(left)[None] == np.sign(left)[:, None]
    assert not (same & (ahead > 0) & (ahead < 14) & (out[None] < out[:, None] - 1.5)).any()
    trunks = np.concatenate([n["vertices"]["pos"] for n in model["nodes"] if n["name"].startswith("1WALL")])
    assert np.hypot(*(pits[:, None, [0, 2]] - trunks[None, :, [0, 2]]).transpose(2, 0, 1)).min() >= 3.0


@pytest.mark.parametrize("layout", ["forward", "reverse"])
def test_a_car_left_in_a_pit_box_does_not_roll_out_of_it(built, layout):
    """With no brake on, a car rolled out of a box on 9% and over the road (in game, 23 Dec 2026)."""
    work, _ = built
    model = layout_model(work.root / track_stage.STAGE / "block", layout)
    ground = validate._Cover(np.concatenate([
        n["vertices"]["pos"].astype(float)[n["indices"].reshape(-1, 3)] for n in model["nodes"]
        if n["class"] == 2 and validate.is_ground_mesh(n["name"])]))
    boxes = [n["matrix"] for n in model["nodes"] if n["class"] == 1 and n["name"].startswith("AC_PIT_")]
    at, ahead = (np.array([m[k, [0, 2]] for m in boxes]) for k in (3, 2))
    rise = ground.top(at + 2.0 * ahead) - ground.top(at - 2.0 * ahead)
    assert np.abs(rise / 4.0).max() <= 0.03


def test_a_line_s_bend_is_read_from_its_points():
    a = -2 * np.pi * np.arange(100) / 100  # clockwise as AC's x and z have it: anticlockwise, seen from above
    pos = np.column_stack([80 * np.cos(a), np.zeros(100), 80 * np.sin(a)])
    line = ai_line.AiLine(pos=pos, length=np.arange(100.0), extra=np.zeros((100, ai_line.EXTRA_FIELDS)))
    assert np.allclose(pit_boxes.bends(line), 2 * np.pi / 100, atol=1e-5)
    line.pos = pos[::-1]
    assert np.allclose(pit_boxes.bends(line), -2 * np.pi / 100, atol=1e-5)


def rounded_block(before, radius=18.0, side=160.0):
    """Both ways round a square block with round corners, its seam `before` metres past one of them."""
    corner = np.pi / 2 * radius
    lap = 4 * (side + corner)
    s = np.linspace(0.0, lap, round(lap) + 1)
    k = np.where((s + before - side) % (side + corner) < corner, 1.0 / radius, 0.0)
    k = np.where((s + before) % (side + corner) < side, 0.0, k)
    step = s[1]
    heading = np.concatenate([[0.0], np.cumsum((k[1:] + k[:-1]) / 2 * step)])
    heading *= 2 * np.pi / heading[-1]
    mid = (heading[1:] + heading[:-1]) / 2
    xy = np.vstack([[0.0, 0.0], np.cumsum(step * np.column_stack([np.cos(mid), np.sin(mid)]), axis=0)])
    xy -= s[:, None] / lap * xy[-1]
    xy[-1] = xy[0]
    flat, half = np.zeros(len(s)), np.full(len(s), 3.5)
    return [layouts.RoadModel.from_arrays(s, xy, flat, heading, k, flat, half, half, flat, flat, reverse)
            for reverse in (False, True)]


def test_a_loop_s_start_line_stands_on_a_straight_not_in_a_corner():
    """50 m on from the seam was the middle of an 18 m corner, the other way round (a visitor's loop, 30 Dec 2026)."""
    on, back = rounded_block(before=35.0)
    assert on.start_m == layouts.GATE_FROM_END_M  # 125 m of straight ahead
    past = 35.0 + np.pi / 2 * 18.0  # the corner's end, that way round
    assert back.start_m == pytest.approx(past + layouts.LAP_START_GRID_M, abs=3.0)  # 160 m of straight, 90 to brake in
    assert abs(np.interp(back.start_m - layouts.LAP_START_GRID_M + 2.0, back.d, back.curvature)) < 1 / 30
    assert [d for d, _ in layouts.grid(back)][:2] == [back.start_m - 8.0, back.start_m - 16.0]
    on, _ = rounded_block(before=35.0, radius=40.0)
    assert on.start_m == layouts.GATE_FROM_END_M  # a gentler bend is left alone
    assert layouts.lap_start(rounded_block(before=0.0, radius=18.0, side=5.0)[0]) == layouts.GATE_FROM_END_M  # all bends


def test_no_car_has_to_brake_across_a_loop_s_start_line():
    """AC's AI doesn't look past its line's end: before the corner, all six cars came to it at 181 km/h and ran off."""
    corner = np.pi / 2 * 18.0
    for before in (540.0, 595.0):  # 60 and 5 m short of a corner, after a long straight
        on, _ = rounded_block(before=before, side=600.0)
        assert on.start_m == pytest.approx(600.0 - before + corner + layouts.LAP_START_FULL_GRID_M, abs=3.0)  # after it
        assert len(layouts.grid(on)) == layouts.CARS_MAX
    on, _ = rounded_block(before=450.0, side=600.0)  # 150 m short: a quick car brakes from 200 m
    assert on.start_m == pytest.approx(on.length - 70.0, abs=6.0)
    assert rounded_block(before=100.0, side=600.0)[0].start_m == layouts.GATE_FROM_END_M  # 450 m to brake in
    # with no room for the grid's front on any straight, the line at least is out of the corners
    on, _ = rounded_block(before=10.0, side=45.0)
    assert np.abs(np.interp([on.start_m - 8.0, on.start_m, on.start_m + 8.0], on.d, on.curvature)).max() < 1 / 30


@pytest.mark.parametrize("reverse", [0, 1])
def test_a_start_line_in_a_bend_isn_t_a_kink_in_the_ai_line(reverse):
    road = rounded_block(before=35.0, radius=12.0)[reverse]
    frame = LocalFrame(0.0, 0.0, 0.0)

    def failed(line):
        rep = validate.Report()
        validate.lap_checks(rep, "t", line, {})
        return rep.failed

    middle = (160.0 - 35.0 if not reverse else 35.0) + 9.0  # of the first corner
    in_bend = ai_line.build(road, frame, start=middle, racing=False)
    turn = np.degrees(pit_boxes.bends(in_bend))
    assert np.abs(turn[[0, -1]]).max() > validate.LAP_TURN_DEG and failed(in_bend) == []
    straight = ai_line.build(road, frame, start=0.0)
    assert failed(straight) == []
    for line in (in_bend, straight):  # a join that's really out: a point 1.5 m to the side of where the lap runs
        ahead = line.pos[1] - line.pos[-1]
        aside = np.array([-ahead[2], 0.0, ahead[0]]) / np.hypot(ahead[0], ahead[2])
        for off in (1.5, -1.5):
            pos = line.pos.copy()
            pos[0] += off * aside
            assert failed(dataclasses.replace(line, pos=pos))


def test_the_ai_line_begins_before_a_fixed_start_line_that_cars_have_to_brake_across():
    """AC's AI doesn't look past its line's end (a visitor's loop, 30 Dec 2026), and a race track's start line can't move."""
    frame = LocalFrame(0.0, 0.0, 0.0)
    for reverse in (False, True):
        road = rounded_block(before=540.0 if not reverse else 60.0, side=600.0)[reverse]
        corner = 60.0  # from the seam to the first one, after 540 m of straight; the start line is 20 m before it
        at = road.at(corner - 20.0)
        gate = {f"AC_TIME_0_{side}": {"matrix": np.vstack([np.eye(4)[:3], [*frame.to_ac(
                    at["e"] - off * np.sin(at["heading"]), at["n"] + off * np.cos(at["heading"]), 0.0), 1.0]])}
                for side, off in (("L", 5.0), ("R", -5.0))}
        blind = ai_line.build(road, frame, start=corner - 20.0)
        lead = ai_line.lap_lead(blind)
        assert 110 < lead < 250  # those cars braked over 73 to 115 m
        line = ai_line.build_lap(road, frame, corner - 20.0)
        assert abs(line.station[0] % road.length - (road.length + corner - 20.0 - lead)) < 5.0 and ai_line.lap_lead(line) == 0.0
        for a_line, ok in ((line, True), (blind, False), (ai_line.build(road, frame, start=road.length - 700.0), False)):
            rep = validate.Report()
            validate.lap_checks(rep, "t", a_line, gate)
            assert (not rep.failed) == ok
        far = ai_line.build_lap(road, frame, road.length - 300.0)  # 360 m short of the corner
        assert abs(far.station[0] - (road.length - 300.0)) < 1.0
        move = far.pos[20] - np.mean([d["matrix"][3, :3] for d in gate.values()], axis=0)
        gate = {name: {"matrix": d["matrix"] + np.vstack([np.zeros((3, 4)), [*move, 0.0]])} for name, d in gate.items()}
        rep = validate.Report()
        validate.lap_checks(rep, "t", far, gate)
        assert rep.failed  # begins 100 m before a start line that needs no such thing


def test_with_no_room_beside_the_road_the_grid_spots_stay_the_pit_boxes():
    dummies = [Dummy(f"AC_{k}_{i}", [0, 0, 0], [1, 0, 0]) for i in range(5) for k in ("PIT", "START")]
    assert pit_boxes.instead_of_grid(dummies, dummies[:1]) == dummies
    boxes = [Dummy(f"AC_PIT_{i}", [9, 0, 0], [1, 0, 0]) for i in range(3)]
    names = sorted(d.name for d in pit_boxes.instead_of_grid(dummies, boxes))
    assert names == [f"AC_{k}_{i}" for k in ("PIT", "START") for i in range(3)]
    many = [Dummy(f"AC_{k}_{i}", [0, 0, 0], [1, 0, 0]) for i in range(24) for k in ("PIT", "START")]
    assert pit_boxes.instead_of_grid(many, []) == many[:2 * layouts.GRID_MAX]  # on the road, no more than before
    # Boxes behind a barrier fill the field, after those with a way out: on the road, so that a car in practice has one.
    for clear, kept in ((boxes, 3), ([], layouts.GRID_MAX)):
        got = {d.name: d.position[0] for d in pit_boxes.instead_of_grid(many, clear, [Dummy("AC_PIT_9", [7, 0, 0], [1, 0, 0])] * 30)}
        assert sorted(got) == sorted(d.name for d in many)
        assert [got[f"AC_PIT_{k}"] == 7 for k in range(24)] == [k >= kept for k in range(24)]


def test_the_road_and_the_ground_meet_at_the_join_without_a_step_or_a_hole(built):
    work, _ = built
    c = np.load(work.root / profile_stage.STAGE / "centreline.npz")
    sec = np.load(work.root / section_stage.STAGE / "section.npz")
    for name in ("xy", "z", "grade", "curvature"):
        assert np.array_equal(c[name][0], c[name][-1]), name
    for name in ("half_left", "half_right", "slope_left", "slope_right"):
        assert np.array_equal(sec[name][0], sec[name][-1]), name
    grade = np.diff(c["z"])
    assert abs(grade[0] - grade[-1]) < 0.002
    model = layout_model(work.root / track_stage.STAGE / "block", "forward")
    tri = np.concatenate([n["vertices"]["pos"].astype(float)[np.asarray(n["indices"]).reshape(-1, 3)]
                          for n in model["nodes"] if n["class"] == 2 and n["name"][:1].isdigit()
                          and "WALL" not in n["name"]])
    frame = mesh_stage.frame_for(c["xy"], c["z"])
    middle = frame.to_ac(*c["xy"][0], 0.0)[[0, 2]]
    q = middle + np.stack(np.meshgrid(np.arange(-20, 20, 0.37), np.arange(-20, 20, 0.37)), axis=-1).reshape(-1, 2)
    flat = tri[:, :, [0, 2]]
    near = ((flat.min(axis=1) < middle + 21) & (flat.max(axis=1) > middle - 21)).all(axis=1)
    covered = np.zeros(len(q), bool)
    for a, b, d in flat[near]:
        m = np.column_stack([b - a, d - a])
        if abs(np.linalg.det(m)) > 1e-9:
            u, v = np.linalg.solve(m, (q - a).T)
            covered |= (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
    assert covered.all()


def test_the_menu_gives_a_mainland_track_its_state(built, tmp_path, monkeypatch):
    """The mainland is one region with no state of its own: its tracks said "australia" twice and had no city."""
    work, _ = built
    monkeypatch.setattr(track_stage, "job_region",
                        lambda w: dataclasses.replace(made_up_region(w), name="australia", state=""))
    root = tmp_path / "mainland"
    shutil.copytree(work.root, root)
    track_stage.run(Job(track_id="block", waypoints=ROUND_THE_BLOCK, circuit=True),
                    dataclasses.replace(config.load(), meta_canopy=False), WorkDir(root))
    for made in (root, work.root):
        pages = list((made / track_stage.STAGE / "block" / "ui").rglob("ui_track.json"))
        assert pages
        for page in pages:
            ui = json.loads(page.read_text(encoding="utf-8"))
            assert (ui["country"], ui["city"]) == ("Australia", "Tasmania")
            assert [ui["tags"].count(t) for t in ("australia", "tasmania")] == [1, 1]


def test_a_road_with_damp_stretches_gets_damp_and_dry_layouts_that_share_their_scenery(built, tmp_path, monkeypatch):
    work, _ = built
    for stage in (track_stage, validate_stage):
        monkeypatch.setattr(stage, "job_region", made_up_region)
    root = tmp_path / "damp"
    shutil.copytree(work.root, root)
    own = WorkDir(root)
    s = np.load(root / profile_stage.STAGE / "centreline.npz")["s"]
    snap = damp.snap_m(float(s[-1]), closed=True)
    doc = {"runs": [[3 * snap, 11 * snap]], "snap_m": snap, "damp_m": 8 * snap, "note": []}
    (root / scenery_stage.STAGE / scenery_stage.DAMP).write_text(json.dumps(doc), encoding="utf-8")
    shutil.rmtree(root / track_stage.STAGE)
    job = Job(track_id="block", waypoints=ROUND_THE_BLOCK, circuit=True)
    settings = dataclasses.replace(config.load(), meta_canopy=False)
    summary = track_stage.run(job, settings, own)
    assert validate_stage.run(job, settings, own)["ok"]
    track = root / track_stage.STAGE / "block"
    assert list(summary["layouts"]) == ["forward", "forward_dry", "reverse", "reverse_dry"]
    assert summary["layouts"]["forward_dry"]["name"] == "Block Street (anticlockwise, dry)"
    shared = kn5.read(track / "block_shared.kn5")
    assert all(n["class"] == 2 for n in shared["nodes"][1:])  # no dummies: each layout has its own
    old = layout_model(work.root / track_stage.STAGE / "block", "forward")
    faces = {}
    for lay in summary["layouts"]:
        files = re.findall(r"^FILE=(\S+)", (track / f"models_{lay}.ini").read_text(), re.M)
        wet = lay in ("forward", "reverse")
        # The damp road, or the dry one, is one KN5 for both ways round.
        assert files == [f"block_{lay}.kn5", f"block_road_{'damp' if wet else 'dry'}.kn5", "block_shared.kn5"]
        mine, surface = (kn5.read(track / f) for f in files[:2])
        assert not any("ROAD" in n["name"] for n in mine["nodes"]) and all(n["class"] == 2 for n in surface["nodes"][1:])
        keys = package.surface_keys((track / lay / "data" / "surfaces.ini").read_text())
        assert bool(keys & set(damp.KEYS)) is wet
        assert any(m["name"].endswith("_damp") for m in surface["materials"]) is wet
        faces[lay] = sum(len(n["indices"]) for d in (mine, surface, shared) for n in d["nodes"] if n["class"] == 2)
    # The same road and scenery, however it's split, as a build without any damp has.
    assert faces["forward"] == faces["forward_dry"] == sum(len(n["indices"]) for n in old["nodes"] if n["class"] == 2)
    # The dry road drives as it did before there was any damp; the damp one's AI is slower.
    before = work.root / track_stage.STAGE / "block" / "forward" / "data"
    for f in ("ai_hints.ini", "surfaces.ini"):
        assert (track / "forward_dry" / "data" / f).read_bytes() == (before / f).read_bytes()
    assert (track / "forward" / "data" / "ai_hints.ini").read_bytes() != (before / "ai_hints.ini").read_bytes()
    ui = {lay: own.read_json(track_stage.STAGE, f"block/ui/{lay}/ui_track.json") for lay in summary["layouts"]}
    assert [lay for lay, u in ui.items() if "priority" in u] == ["forward"]
    assert "damp and slippery" in ui["forward"]["description"] and "dry throughout" in ui["forward_dry"]["description"]


def test_the_scenery_is_in_the_shared_kn5_alone(built):
    work, _ = built
    track = work.root / track_stage.STAGE / "block"
    size = {p.stem.removeprefix("block_"): p.stat().st_size for p in track.glob("*.kn5")}
    assert set(size) == {"forward", "reverse", "shared"}
    assert size["forward"] + size["reverse"] < 0.2 * size["shared"]
    names = {k: {n["name"] for n in kn5.read(track / f"block_{k}.kn5")["nodes"][1:]} for k in size}
    assert not names["shared"] & (names["forward"] | names["reverse"])
    assert any(n.startswith("1ROAD") for n in names["shared"])


def test_no_layout_s_kn5_is_left_without_a_mesh():
    assert track_stage._never_empty(["a", "b"], {1: ["c"], 2: ["d"]}) == (["a", "b"], {1: ["c"], 2: ["d"]})
    assert track_stage._never_empty(["a", "b"], {1: [], 2: ["d"]}) == (["a"], {1: ["b"], 2: ["d", "b"]})


def test_snow_on_the_hills_changes_no_ground_a_car_can_touch(built, tmp_path, monkeypatch):
    """The same block with a snow line at its own height: what's drawn can turn white, and what's driven is the same."""
    work, _ = built
    own = WorkDir(tmp_path / "snowy")
    shutil.copytree(work.root, own.root, ignore=shutil.ignore_patterns(track_stage.STAGE))
    ground = json.loads((work.root / mesh_stage.STAGE / "scene.json").read_text())["frame"]["h0"]
    line = snow.Line((None,) * 5 + (ground + 60, ground, ground) + (None,) * 4, 143.0)
    monkeypatch.setattr(track_stage, "job_region",
                        lambda waypoints: dataclasses.replace(made_up_region(waypoints), snow_line=lambda xy: line))
    job, settings = Job(track_id="block", waypoints=ROUND_THE_BLOCK, circuit=True), config.load()
    summary = track_stage.run(job, dataclasses.replace(settings, meta_canopy=False), own)
    assert summary["snow_from_m"] == ground
    assert validate_stage.run(job, settings, own)["ok"]
    before, after = (w.root / track_stage.STAGE / "block" for w in (work, own))
    assert not (before / "extension" / snow.SCRIPT_FILE).exists() and not (before / "extension" / snow.FOLDER).exists()

    def solid(track):
        found = Counter()
        for n in layout_model(track, "forward")["nodes"]:
            if n["class"] == 2 and n["name"][:1].isdigit():
                key = re.match("1[A-Z]+", n["name"])[0]
                found.update((key, t.tobytes()) for t in n["vertices"]["pos"][n["indices"]].reshape(-1, 9))
        return found

    assert solid(before) == solid(after)
    materials = {m["name"] for m in layout_model(after, "forward")["materials"]}
    script = (after / "extension" / snow.SCRIPT_FILE).read_text()
    assert {m for m in materials if snow.base(m) != m} == set(re.findall(r"\['(\w+)'\]", script))
    sections = dict(validate.ini_sections((after / "extension" / "ext_config.ini").read_text()))
    assert "grass_snow" in sections["GRASS_FX"]["GRASS_MATERIALS"] and sections["SCRIPT_..."]["SCRIPT"] == snow.SCRIPT_FILE
    notes = (after / "ATTRIBUTION.txt").read_text(encoding="utf-8")
    assert snow.NOTE in notes and snow.NOTE not in (before / "ATTRIBUTION.txt").read_text(encoding="utf-8")
    for name in ("ai/fast_lane.ai", "data/surfaces.ini", "data/ai_hints.ini"):
        assert (after / "forward" / name).read_bytes() == (before / "forward" / name).read_bytes()
