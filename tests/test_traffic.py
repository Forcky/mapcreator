"""Two-way traffic (`core.traffic`): lanes that keep left, speeds a driver would use, and a layout of its own."""

import dataclasses
import io
import json
import re
import zipfile

import numpy as np
import pytest
import shapely
from test_circuit import EMPTY, STAGES, at, made_up_region, no_land_cover, osm

from mapcreator import config
from mapcreator.core import ai_line, kn5, package, traffic, traffic_cars, traffic_mode, validate
from mapcreator.core.layout import SPAWN_BEFORE_GATE_M, RoadModel
from mapcreator.core.scene import LocalFrame
from mapcreator.job import Job
from mapcreator.pipeline import track_stage, traffic_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.esa import worldcover
from mapcreator.providers.osm import roads as osm_roads

FRAME = LocalFrame(500000.0, 5250000.0, 100.0)


def road(length=2000.0, half=3.2, curvature=None, grade=0.0, half_right=None):
    """A road starting out east, a station every metre, with a crown falling 2.5% to either side."""
    d = np.arange(0.0, length + 1)
    k = np.zeros(len(d)) if curvature is None else np.asarray(curvature(d), float)
    heading = np.concatenate([[0.0], np.cumsum((k[1:] + k[:-1]) / 2)])
    e = FRAME.e0 + np.concatenate([[0.0], np.cumsum(np.cos((heading[1:] + heading[:-1]) / 2))])
    n = FRAME.n0 + np.concatenate([[0.0], np.cumsum(np.sin((heading[1:] + heading[:-1]) / 2))])
    left = np.broadcast_to(np.asarray(half, float), d.shape).copy()
    right = left.copy() if half_right is None else np.full(len(d), float(half_right))
    fall = np.full(len(d), 0.025)
    return RoadModel(d, e, n, 100.0 + grade * d, heading, left, right, fall, fall, k, np.full(len(d), grade))


def lanes(r, limit=100.0, both=True, stretches=()):
    limits = np.full(len(r.d), limit)
    return traffic.lanes(r, FRAME, limits, limits, np.broadcast_to(both, r.d.shape), stretches)


def side(r, lane):
    """How far left of the centreline each of a lane's points is, seen along the layout, and how far along it is."""
    e, n, _ = FRAME.from_ac(lane.pos)
    line = shapely.LineString(np.column_stack([r.e, r.n]))
    along = np.array([line.project(shapely.Point(p)) for p in zip(e, n)])
    h = np.interp(along, r.d, r.heading)
    dx, dy = e - np.interp(along, r.d, r.e), n - np.interp(along, r.d, r.n)
    return -np.sin(h) * dx + np.cos(h) * dy, along


# -- where they drive --------------------------------------------------------------------------------------------------

def test_both_directions_keep_left_on_the_road():
    r = road(curvature=lambda d: 0.01 * np.sin(d / 150))
    ours, theirs = lanes(r)
    assert not ours.oncoming and theirs.oncoming
    left, along = side(r, ours)
    assert np.allclose(left, 1.6, atol=0.05) and np.all(np.diff(along) > 0)
    left, along = side(r, theirs)
    assert np.allclose(left, -1.6, atol=0.05) and np.all(np.diff(along) < 0)
    # On the road's surface, down its crown's fall from the middle.
    assert np.allclose(ours.pos[:, 1], -0.025 * 1.6, atol=0.01)


def test_the_player_s_lane_starts_ahead_of_them_and_no_lane_reaches_the_end_walls():
    r = road()
    ours, theirs = lanes(r)
    assert side(r, ours)[1][0] == pytest.approx(r.start_m + traffic.CLEAR_AHEAD_M)
    assert side(r, ours)[1][-1] == pytest.approx(r.length - traffic.END_M)
    assert side(r, theirs)[1][[0, -1]] == pytest.approx([r.length - traffic.END_M, traffic.END_M])


def test_a_wide_road_s_shoulders_and_parking_are_left_alone():
    ours, theirs = lanes(road(half=6.0))
    assert ours.offset == pytest.approx(1.8) and theirs.offset == pytest.approx(1.8)


def test_three_lanes_have_the_traffic_in_the_leftmost_going_its_way():
    r = road(half=5.4)
    both_ways = {"from_m": 600.0, "to_m": 1400.0, "lanes": [[1, []], [1, []], [-1, []]]}
    ours, theirs = lanes(r, stretches=[both_ways])
    left, along = side(r, ours)
    assert np.allclose(left[(along > 650) & (along < 1350)], 3.6, atol=0.02)
    assert np.allclose(left[along < 550], 1.8, atol=0.02)
    left, along = side(r, theirs)
    assert np.allclose(left[(along > 650) & (along < 1350)], -3.6, atol=0.02)
    # Eased from one to the other, as a driver would: under half a metre in ten.
    assert np.abs(np.diff(ours.offset) / np.diff(ours.d)).max() < 0.1


def test_nobody_comes_the_wrong_way_along_a_one_way_road():
    r = road(3000.0)
    both = (r.d < 1000) | (r.d > 1500)
    _, *theirs = lanes(r, both=both)
    assert [t.name for t in theirs] == ["Oncoming 1", "Oncoming 2"]
    for t, (a, b) in zip(theirs, [(1501, 2995), (5, 999)]):
        along = side(r, t)[1]
        assert along.min() >= a - 1e-6 and along.max() <= b + 1e-6
    # Its two lanes are both ours, and we keep left on it; a narrow one is driven down the middle.
    assert traffic.offsets(r, np.zeros(len(r.d), bool)) == pytest.approx(1.6)
    assert traffic.offsets(road(half=2.0), np.zeros(2001, bool)) == pytest.approx(0.0)


@pytest.mark.parametrize("tags, want", [
    ({}, True), ({"oneway": "no"}, True), ({"oneway": "yes"}, False), ({"oneway": "-1"}, False),
    ({"junction": "roundabout"}, False), ({"highway": "motorway"}, False), ({"highway": "tertiary"}, True)])
def test_a_way_s_tags_say_whether_it_carries_traffic_both_ways(tags, want):
    assert traffic.two_way(tags) is want


def test_a_road_that_can_t_have_it_is_refused_with_the_reason():
    with pytest.raises(traffic.NoTraffic, match="too narrow"):
        lanes(road(half=2.0))
    with pytest.raises(traffic.NoTraffic, match="both ways"):
        lanes(road(), both=False)
    with pytest.raises(traffic.NoTraffic, match="not circuits"):
        lanes(dataclasses.replace(road(), closed=True))
    half = np.full(2001, 3.2)
    half[1000:1020] = 2.0  # one narrow bridge is no reason
    ours, _ = lanes(road(half=half))
    assert ours.wander.min() < 0.5 and ours.wander.max() == 1.0


# -- how fast ----------------------------------------------------------------------------------------------------------

def test_they_keep_to_the_limit_and_slow_for_a_bend_before_it():
    bend = road(curvature=lambda d: np.where((d > 1000) & (d < 1060), 1 / 40, 0.0))
    v = traffic.speeds(bend, np.full(2001, 80.0))
    assert v[:800].max() == v[:800].min() == 90 and v[1200:].min() == 90  # CSP's drivers go 0.6 to 1.0 of this
    inside = v[1005:1055]
    assert inside.min() == inside.max() == 50  # sqrt(3.6 x 40) m/s, and a fifth on top for what CSP takes off
    ahead = v[:1001] / 3.6
    assert np.all(np.diff(v[800:1001]) <= 0)
    first = int(np.argmax(ahead < 90 / 3.6 - 0.1))
    assert (ahead[first - 1] ** 2 - (50 / 3.6) ** 2) / (2 * (1000 - first)) <= 1.15 * traffic.BRAKE
    assert set(np.unique(v) % traffic.SPEED_STEP_KMH) == {0}


def test_a_road_with_no_known_limit_and_a_moment_between_two_bends():
    twisty = road(curvature=lambda d: np.where((d > 500) & (d < 900) & (np.abs(d - 700) > 8), 1 / 30, 0.0))
    v = traffic.speeds(twisty, np.full(2001, np.nan))
    assert v[0] == 90 and traffic.DEFAULT_LIMIT_KMH == 80
    assert v[510:890].max() == v[600]


def test_every_area_holds_one_direction_s_lane_and_no_other():
    r = road(curvature=lambda d: 0.02 * np.sin(d / 60), grade=0.08)
    found = lanes(r, 80.0)
    top = max(ln.speed.max() for ln in found)
    made = traffic.areas(found, top)
    assert {a["params"]["speedLimit"] for a in made} == {int(s) for ln in found for s in ln.speed[:-1] if s < top}
    for a in made:
        assert a["params"]["customSpeedLimit"] and a["params"]["allowLaneChanges"] is False
        for shape in a["shapes"]:
            p = np.array(shape)
            assert np.ptp(p[:, 1]) <= traffic.SHAPE_RISE_M + 0.5  # its window is 10 m each way
            area = shapely.Polygon(p[:, [0, 2]])
            assert area.is_valid
            held = [shapely.contains_xy(area, ln.pos[:, 0], ln.pos[:, 2]) for ln in found]
            assert held[0].any() != held[1].any() or not (held[0].any() or held[1].any())
    # Between them they cover every slower stretch, midway between its points too.
    for ln in found:
        slow = ln.speed[:-1] < top
        middle = (ln.pos[:-1] + ln.pos[1:]) / 2
        for speed in np.unique(ln.speed[:-1][slow]):
            areas = [shapely.Polygon(np.array(s)[:, [0, 2]]) for a in made if a["params"]["speedLimit"] == speed
                     for s in a["shapes"]]
            here = middle[ln.speed[:-1] == speed]
            assert shapely.contains_xy(shapely.unary_union(areas).buffer(1e-6), here[:, 0], here[:, 2]).all()


# -- the files ---------------------------------------------------------------------------------------------------------

def test_traffic_json_has_the_lanes_and_never_lets_a_car_pull_out():
    r = road(curvature=lambda d: 0.01 * np.sin(d / 150))
    found = lanes(r, 80.0)
    data = json.loads(traffic.traffic_json(found))
    assert set(data) == {"lanes", "intersections", "areas", "rules"} and data["intersections"] == []
    assert [ln["id"] for ln in data["lanes"]] == [1, 2]
    for ln, made in zip(data["lanes"], found):
        assert ln["loop"] is False and ln["params"] == {"allowUTurns": False, "allowLaneChanges": False}
        assert np.allclose(ln["points"], made.pos, atol=0.006)
        assert np.linalg.norm(np.diff(ln["points"], axis=0), axis=1).min() > 1.0  # the game drops nearer ones
        assert data["rules"]["laneRoles"][ln["role"] - 1] == {"name": "Main", "priority": 0, "speedLimit": 90}


def test_surfaces_ini_opens_physics_to_new_modes_alone():
    plain = package.surfaces_ini(gravel=True)
    text = traffic.surfaces_ini(plain)
    old, new = validate.ini_sections(plain), validate.ini_sections(text)
    assert new[-1] == ("_SCRIPTING_PHYSICS", {"ALLOW_NEW_MODE_SCRIPTS": "1"})
    assert new[0] == ("SURFACE_0", {**old[0][1], "WAV_PITCH": "extended-0"}) and new[1:-1] == old[1:]
    assert "\n" not in text.replace("\r\n", "")
    with pytest.raises(ValueError):
        traffic.surfaces_ini("[SURFACE_0]\r\nKEY=ROAD\r\n")


def test_a_dummy_moves_and_nothing_else_does(tmp_path):
    names = ["AC_PIT_0", "AC_PIT_01", "AC_START_0"]
    dummies = [kn5.Kn5Dummy(n, kn5.dummy_matrix((i, 2.0, 3.0), (0.6, 0.0, 0.8))) for i, n in enumerate(names)]
    tri = np.eye(3)
    mesh = kn5.Kn5Mesh("1ROAD", 0, tri, tri, tri[:, :2], np.array([[0, 1, 2]]))
    kn5.write(tmp_path / "a.kn5", root="t", textures={}, materials=[kn5.Kn5Material("m")], meshes=[mesh],
              dummies=dummies)
    before = (tmp_path / "a.kn5").read_bytes()
    after = traffic.move_dummies(before, {"AC_PIT_0": np.array([7.0, 8.0, 9.0])})
    assert len(after) == len(before) and sum(a != b for a, b in zip(before, after)) <= 12
    (tmp_path / "b.kn5").write_bytes(after)
    at_ = {n["name"]: np.reshape(n["matrix"], (4, 4)) for n in kn5.read(tmp_path / "b.kn5")["nodes"] if n["class"] == 1}
    assert at_["AC_PIT_0"][3, :3].tolist() == [7.0, 8.0, 9.0]
    assert np.allclose(at_["AC_PIT_0"][:3], dummies[0].matrix[:3], atol=1e-6)
    assert np.allclose(at_["AC_PIT_01"], dummies[1].matrix, atol=1e-6)
    with pytest.raises(ValueError, match="AC_PIT_7"):
        traffic.move_dummies(before, {"AC_PIT_7": np.zeros(3)})


def test_the_server_s_package_has_a_line_for_each_lane(tmp_path):
    r = road(curvature=lambda d: np.where((d > 900) & (d < 1000), 1 / 50, 0.0))
    found = lanes(r, 80.0)
    with zipfile.ZipFile(io.BytesIO(traffic.aip(found, "my_road", "1.0"))) as z:
        assert z.namelist() == ["fast_lane.ai", "fast_lane2.ai", "config.yml"]
        assert z.read("config.yml").decode().splitlines() == ["Track: my_road", "Author: mapcreator", "Version: 1.0"]
        z.extractall(tmp_path)
    built = ai_line.build(r, FRAME, racing=False)
    ref = built.extra[np.argmin(np.abs(built.station - 950))]
    for name, lane, turn in (("fast_lane.ai", found[0], 1.0), ("fast_lane2.ai", found[1], -1.0)):
        line = ai_line.read(tmp_path / name)
        assert np.allclose(line.pos[:, [0, 2]], lane.pos[:, [0, 2]], atol=1e-3)
        mid = np.argmin(np.abs(side(r, lane)[1] - 950))
        assert line.extra[mid, 4] == pytest.approx(50 - turn * 1.6, abs=1.0)  # inside or outside the bend
        assert line.extra[mid, 8] == turn * np.sign(ref[8])
        assert line.length[-1] == pytest.approx(lane.length, rel=1e-3)


def test_the_aip_is_the_same_bytes_every_time():
    found = lanes(road())
    assert traffic.aip(found, "t", "1") == traffic.aip(found, "t", "1")


# -- a track with it ---------------------------------------------------------------------------------------------------

ROAD = [(x, 40 * np.sin(x / 120)) for x in range(0, 1501, 25)]
TAGS = {"highway": "tertiary", "name": "Hill Road", "surface": "asphalt", "lanes": "2", "maxspeed": "80"}


@pytest.fixture(scope="module")
def track(tmp_path_factory):
    """A made-up country road, built and checked, and then given its traffic layout."""
    with pytest.MonkeyPatch.context() as m:
        for stage in (*STAGES, traffic_stage):
            if hasattr(stage, "job_region"):
                m.setattr(stage, "job_region", made_up_region)
        m.setattr(osm_roads, "for_bbox", lambda *a, **k: osm((ROAD, TAGS)))
        for name in ("railways_and_paths_for_bbox", "service_ways_for_bbox", "road_nodes_for_bbox",
                     "track_nodes_for_bbox", "street_details_for_bbox"):
            m.setattr(osm_roads, name, lambda *a, **k: EMPTY)
        m.setattr(osm_roads, "tracks_for_bbox", lambda *a, **k: (EMPTY, False))
        m.setattr(worldcover, "WorldCover", no_land_cover)
        work = WorkDir(tmp_path_factory.mktemp("traffic"))
        job = Job(track_id="hill", waypoints=[at(*ROAD[0]), at(*ROAD[-1])])
        settings = dataclasses.replace(config.load(), meta_canopy=False)
        for stage in STAGES:
            stage.run(job, settings, work)
        ordinary = {p.relative_to(work.root): p.read_bytes()
                    for p in (work.root / track_stage.STAGE).rglob("*") if p.is_file()}
        made = traffic_stage.run(job, settings, work)
    return work, ordinary, made


def test_the_ordinary_track_and_its_layouts_stay_the_same(track):
    work, ordinary, _ = track
    built = {p.relative_to(work.root): p.read_bytes()
             for p in (work.root / track_stage.STAGE).rglob("*") if p.is_file()}
    assert built == ordinary and not any(traffic.LAYOUT in str(p) for p in built)
    copy = work.root / traffic_stage.STAGE / "hill"
    for p, data in ordinary.items():
        if p.parts[1] == "hill":
            assert (copy / p.relative_to(p.parts[0] + "/hill")).read_bytes() == data
    assert "extended-0" not in (copy / "forward/data/surfaces.ini").read_text()


def test_the_traffic_layout_passes_the_track_s_own_checks(track):
    work, _, made = track
    copy = work.root / traffic_stage.STAGE / "hill"
    report = validate.track_folder(copy)
    assert not report.failed
    assert sorted(p.stem for p in copy.glob("models_*.ini")) == ["models_forward", "models_reverse", "models_traffic"]
    ui = json.loads((copy / "ui/traffic/ui_track.json").read_text())
    assert {traffic.TAG, traffic.OWN_TAG} <= set(ui["tags"]) and ui["name"].endswith("with traffic") and "priority" not in ui
    assert traffic.TAG not in (copy / "ui/forward/ui_track.json").read_text()
    assert [ln["name"] for ln in made["lanes"]] == ["With the player", "Oncoming 1"]
    with zipfile.ZipFile(made["zip"]) as z:
        assert {"hill/traffic/data/traffic.json", "hill/traffic/ai/fast_lane.aip", "hill/hill_traffic.kn5",
                "hill/hill_shared.kn5"} <= set(z.namelist())


def test_the_cars_and_the_mode_come_in_a_zip_of_their_own_for_csp_s_folder(track):
    with zipfile.ZipFile(track[2]["game_zip"]) as z:
        names = z.namelist()
        told = [json.loads(z.read(n)) for n in names if n.endswith(".json")]
    folder = traffic_cars.DATA + "/"
    mode = {n for n in names if n.startswith(traffic_mode.FOLDER + "/")}
    assert mode == set(traffic_mode.files())
    assert all(n.startswith(folder + traffic_cars.PREFIX) for n in names if n not in mode)  # easy to take out again
    assert len(told) == track[2]["cars"] == 28
    assert {folder + t[k] for t in told for k in ("main", "lod", "collider")} <= set(names)


def test_the_player_starts_in_the_left_lane_and_the_cars_drive_on_the_road(track):
    work, _, _ = track
    copy = work.root / traffic_stage.STAGE / "hill"
    files = re.findall(r"^FILE=(\S+)", (copy / "models_traffic.ini").read_text(), re.M)
    assert files == ["hill_traffic.kn5", "hill_shared.kn5"]
    surface = validate.RoadSurface(kn5.read(copy / files[1])["nodes"])
    data = json.loads((copy / "traffic/data/traffic.json").read_text())
    for ln in data["lanes"]:
        for x, y, z in ln["points"]:
            assert surface.height(x, z) == pytest.approx(y, abs=0.05)
    places = [{n["name"]: np.reshape(n["matrix"], (4, 4)) for n in kn5.read(copy / f)["nodes"] if n["class"] == 1}
              for f in ("hill_forward.kn5", "hill_traffic.kn5")]
    for name in places[0]:
        a, b = (p[name] for p in places)
        if name in traffic.SPAWNS:
            moved = b[3, :3] - a[3, :3]
            facing, up = a[2, :3], np.array([0.0, 1.0, 0.0])
            assert np.dot(np.cross(up, facing), moved) == pytest.approx(1.5, abs=0.2)  # to the driver's left
            assert np.array_equal(a[:3], b[:3])
        else:
            assert np.array_equal(a, b)
    assert SPAWN_BEFORE_GATE_M == traffic.SPAWNS["AC_PIT_0"]


def test_a_build_never_makes_one():
    from mapcreator.cli.main import STAGES as BUILD
    assert traffic_stage.run not in BUILD.values()
