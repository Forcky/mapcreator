"""Several joined roads picked on the build page: the preview of a road that joins others (`service.joined`), where lines
meet (`core.road_joints`), and what the job carries from the page to the build."""

from pathlib import Path

import numpy as np
import pytest
import shapely
from fastapi.testclient import TestClient

from mapcreator.core import road_joints
from mapcreator.job import Waypoint
from mapcreator.regions import job_region
from mapcreator.service import joined, reports
from mapcreator.service.api import create_app
from mapcreator.service.settings import ServiceSettings

STATIC = Path(joined.__file__).parent / "static"
TOKEN = "w" * 40
AUTH = {"Authorization": f"Bearer {TOKEN}"}
AT = Waypoint(lon=147.33, lat=-42.80)
REGION = job_region([AT])
ORIGIN = np.array(REGION.to_xy().transform(AT.lon, AT.lat))


def lonlat(*xy):
    """Points given in metres east and north of AT."""
    lon, lat = REGION.to_lonlat().transform(*(ORIGIN + np.asarray(xy, float).reshape(-1, 2)).T)
    return [[float(a), float(b)] for a, b in zip(lon, lat)]


def points(*xy):
    return [Waypoint(lon=lon, lat=lat) for lon, lat in lonlat(*xy)]


def metres(places):
    a = np.array([(p["lon"], p["lat"]) if isinstance(p, dict) else p for p in places], float)
    return np.column_stack(REGION.to_xy().transform(a[:, 0], a[:, 1])) - ORIGIN


class Streets:
    """A router that knows a few straight streets: the way between two points along them, by the places they meet."""

    def __init__(self, *streets, **extra):
        self.lines = [shapely.LineString(s) for s in streets]
        self.extra, self.asked = extra, []

    def path(self, a, b):
        off = np.array([[line.distance(shapely.Point(p)) for p in (a, b)] for line in self.lines])
        i, j = off.argmin(axis=0)
        if off.max(axis=1).min() < 10:  # one street takes in both
            i = j = off.max(axis=1).argmin()
        ends = [self.lines[k].interpolate(self.lines[k].project(shapely.Point(p))).coords[0] for k, p in ((i, a), (j, b))]
        return [ends[0], ends[1]] if i == j else [ends[0], self.lines[i].intersection(self.lines[j]).coords[0], ends[1]]

    def preview(self, waypoints, circuit=False):
        self.asked.append(waypoints)
        stops = metres([(w.lon, w.lat) for w in waypoints])
        xy = [self.path(stops[0], stops[1])[0]]
        for a, b in zip(stops, stops[1:]):
            xy += self.path(a, b)[1:]
        length = shapely.LineString(xy).length
        out = {"coordinates": lonlat(*xy), "length_m": length, **self.extra}
        return out if length > 100 else {**out, "too_short": {"message": "Too short."}}


MAIN = [(-1000, 0), (1000, 0)]
SIDE = [(0, 0), (0, 900)]


def main_road(router):
    return router.preview(points((-900, 0), (900, 0)))


# -- where lines meet ----------------------------------------------------------------------------------------------------

def test_a_line_that_starts_along_another_road_leaves_it_at_the_junction():
    main, side = np.array(MAIN, float), np.array(SIDE, float)
    assert road_joints.leaves(np.array([(-300, 0), (0, 0), (0, 900.0)]), [main]) == pytest.approx(300, abs=2)
    assert road_joints.leaves(side, [main]) == pytest.approx(0, abs=2)
    assert road_joints.leaves(np.array([(-300, 0), (300, 0.0)]), [main]) == pytest.approx(600)  # it never does


def test_roads_may_meet_only_where_one_is_joined():
    main = np.array(MAIN, float)
    assert road_joints.meets(np.array(SIDE, float), {"start"}, [main]) is None
    k, spot, end = road_joints.meets(np.array([(0, -400), (0, 900.0)]), set(), [main])  # over it, part way along
    assert k == 0 and end is None and np.hypot(*spot) < 5
    k, spot, end = road_joints.meets(np.array([(0, 900), (0, 0.0)]), {"start"}, [main])  # its other end is on it
    assert end == "finish"


# -- the preview ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("drawn, ends", [
    ([(-300, 4), (0, 800)], ["start"]),  # from along the first road
    ([(0, 35), (0, 800)], ["start"]),  # from a little way up the side street
    ([(0, 800), (250, -6)], ["finish"]),  # to somewhere along it
])
def test_a_road_drawn_from_anywhere_along_another_is_cut_to_the_junction(drawn, ends):
    router = Streets(MAIN, SIDE)
    out = joined.preview(router.preview, points(*drawn), [main_road(router)])
    assert [(j["end"], j["road"]) for j in out["joins"]] == [(end, 0) for end in ends]
    line = metres(out["coordinates"])
    assert np.hypot(*line[0 if ends == ["start"] else -1]) < 1.0  # at the junction
    assert out["length_m"] == pytest.approx(800, abs=2)
    assert np.allclose(metres(out["waypoints"])[[0, -1]], line[[0, -1]], atol=0.2)  # what the job starts and ends with


def test_a_road_between_two_others_joins_both():
    router = Streets(MAIN, SIDE, [(0, 600), (700, 0)])
    roads = [main_road(router), joined.preview(router.preview, points((0, 5), (0, 850)), [main_road(router)])]
    out = joined.preview(router.preview, points((0, 600), (700, 0)), roads)
    assert [(j["end"], j["road"]) for j in out["joins"]] == [("start", 1), ("finish", 0)]


@pytest.mark.parametrize("streets, drawn, says", [
    ([MAIN, [(0, 300), (0, 900)]], [(0, 310), (0, 890)], "doesn't start or finish on a road you've already drawn"),
    ([MAIN], [(-300, 0), (300, 0)], "runs along the ones you've already drawn all the way"),
    ([MAIN, [(890, 0), (890, 700)]], [(890, 0), (890, 690)], "right at its end"),
    ([MAIN, [(0, 0), (600, 60)]], [(0, 0), (600, 60)], "too shallow an angle"),
])
def test_a_road_that_cant_join_says_why(streets, drawn, says):
    router = Streets(*streets)
    out = joined.preview(router.preview, points(*drawn), [main_road(router)])
    assert says in out["not_joined"]["message"] and "joins" not in out


def test_a_road_that_crosses_another_away_from_the_junction_is_told_where():
    router = Streets(MAIN)
    def loops_back(waypoints):  # up the side street, round, and back over the first road
        xy = [(0, 0), (0, 300), (400, 300), (400, -300)]
        return {"coordinates": lonlat(*xy), "length_m": 1300.0}
    out = joined.preview(loops_back, points((0, 0), (400, -300)), [main_road(router)])
    assert "crosses or runs along road 1" in out["not_joined"]["message"]
    assert np.hypot(*(metres([(out["not_joined"]["lon"], out["not_joined"]["lat"])])[0] - (400, 0))) < 301  # nearest point


@pytest.mark.parametrize("extra, says", [
    ({"rings": [[890.0, 910.0]]}, "at a roundabout"),  # the junction is 900 m along the first road
    ({"ends": ["track", "residential"]}, "along a track, a driveway or a service road"),
])
def test_what_the_build_cant_draw_yet_is_said_before_its_queued(extra, says):
    router = Streets(MAIN, SIDE)
    first = main_road(router)
    if "rings" in extra:
        first |= extra
    else:
        router.extra = extra
    out = joined.preview(router.preview, points((0, 0), (0, 800)), [first])
    assert says in out["not_joined"]["message"]


def test_a_road_too_short_once_cut_is_refused_as_any_other():
    router = Streets(MAIN, SIDE)
    out = joined.preview(router.preview, points((-300, 0), (0, 80)), [main_road(router)])
    assert out["too_short"]["message"] == "Too short." and "joins" not in out


@pytest.mark.parametrize("far, to, says", [  # the far street crosses the side street this far up, or doesn't
    (None, 150, "Where it joins road 1, about 35 m of it becomes part of the junction, and at least 130 m has to be left for "
                "its start and finish lines. Make it 170 m or longer."),
    (None, 160, None),
    (175, 175, "About 35 m at each end becomes part of the junction there, and at least 130 m has to be left for its start "
               "and finish lines. Make it 200 m or longer."),
    (185, 185, None),
])
def test_a_road_with_no_room_between_its_junctions_is_refused_on_the_page(far, to, says):
    # The page went by the whole road, and the build, which cuts it to its junctions, then refused what was left.
    router = Streets(MAIN, SIDE, *([[(-1000, far), (1000, far)]] if far else []))
    before = [main_road(router)] + ([router.preview(points((-900, far), (900, far)))] if far else [])
    out = joined.preview(router.preview, points((0, 0), (0, to)), before)
    if says is None:
        assert "not_joined" not in out and len(out["joins"]) == len(before)
    else:
        assert out["not_joined"] == {"message": f"This road is {to} m long. {says}"} and "joins" not in out


# -- the web app ---------------------------------------------------------------------------------------------------------

def as_json(places):
    return [w.model_dump() for w in places]


FIRST, SECOND = as_json(points((-900, 0), (900, 0))), as_json(points((0, 0), (0, 800)))
TWO = {"track_id": "two", "layouts": "forward", "waypoints": FIRST, "joined": [{"waypoints": SECOND}]}


@pytest.fixture
def make(tmp_path):
    def build(builds=("joined",), **settings):
        router = Streets(MAIN, SIDE)
        app = create_app(ServiceSettings(db_path=tmp_path / "jobs.sqlite3", ip_salt="s", worker_token=TOKEN,
                                         reports_token="r" * 40, **settings), router=router)
        client = TestClient(app, client=("203.0.113.7", 50000))
        client.router, client.store = router, app.state.store
        client.post("/api/worker/claim", headers=AUTH, json={"builds": list(builds)})
        return client
    return build


def claim(client, *builds):
    r = client.post("/api/worker/claim", headers=AUTH, json={"builds": list(builds)})
    return r.json()["job"] if r.status_code == 200 else None


def test_joined_roads_are_offered_and_taken_only_with_a_builder_for_them(make):
    old = make(builds=())
    assert old.get("/api/config").json()["joined_roads"] is None
    refused = old.post("/api/jobs", json={"job": TWO})
    assert refused.status_code == 503 and "Joined roads can't be built right now" in refused.json()["detail"]
    assert claim(old, "joined") is None  # and the web app now knows there's one
    assert old.get("/api/config").json()["joined_roads"] == {"max_roads": 6, "max_length_km": 40.0}
    assert old.post("/api/jobs", json={"job": TWO}).status_code == 201


def test_a_builder_from_before_never_gets_one_and_a_single_road_says_nothing_of_it(make):
    client = make()
    assert client.post("/api/jobs", json={"job": TWO}).status_code == 201
    assert client.post("/api/jobs", json={"job": {"track_id": "one", "waypoints": FIRST}}).status_code == 201
    single = claim(client)
    assert "_one_" in single["track_id"] and "joined" not in single
    assert claim(client) is None
    assert claim(client, "joined")["joined"] == [{"waypoints": SECOND, "guide": None}]


def test_the_preview_goes_by_the_roads_drawn_before(make):
    client = make()
    along = as_json(points((-200, 3), (0, 800)))
    out = client.post("/api/route-preview", json={"waypoints": along, "joins": [FIRST]}).json()
    assert out["joins"][0]["road"] == 0 and out["length_m"] == pytest.approx(800, abs=2)
    alone = client.post("/api/route-preview", json={"waypoints": along}).json()
    assert "joins" not in alone and "not_joined" not in alone
    assert client.post("/api/route-preview", json={"waypoints": [*FIRST, FIRST[0]], "circuit": True,
                                                   "joins": [SECOND]}).status_code == 422
    assert client.post("/api/route-preview", json={"waypoints": along, "joins": [FIRST] * 6}).status_code == 422
    far = [FIRST[0], {"lon": 146.0, "lat": -41.5}]
    refused = client.post("/api/route-preview", json={"waypoints": along, "joins": [far]})
    assert refused.status_code == 422 and "too far apart" in refused.json()["detail"]


def test_each_road_gets_its_path_and_the_limit_is_for_them_all(make, monkeypatch):
    client = make(route_guide=True)
    sent = {**TWO, "joined": [{"waypoints": SECOND, "guide": [as_json(points((5, 5)))]}]}  # not ours: it's found again
    assert client.post("/api/jobs", json={"job": sent}).status_code == 201
    job = claim(client, "joined")
    for road, xy in ((job, MAIN), (job["joined"][0], SIDE)):
        assert len(road["guide"]) == 1 and len(road["guide"][0]) > 5
        assert shapely.MultiPoint(metres(road["guide"][0])).distance(shapely.LineString(xy)) < 0.2
    monkeypatch.setattr("mapcreator.service.api.MAX_JOINED_KM", 2.0)
    long = client.post("/api/jobs", json={"job": {**TWO, "width": "plus_15"}})
    assert long.status_code == 422 and "The roads are 2.6 km long together; the limit is 2 km." in long.json()["detail"]


def test_the_same_roads_are_the_same_track_however_their_paths_were_found(make):
    from mapcreator.job import Job
    from mapcreator.service.db import route_hash

    job = Job.model_validate(TWO)
    guided = Job.model_validate({**TWO, "joined": [{"waypoints": SECOND, "guide": [as_json(points((0, 400)))]}]})
    assert route_hash(job) == route_hash(guided)
    assert route_hash(job) != route_hash(Job.model_validate({**TWO, "joined": None}))


def test_a_finished_tracks_roads_can_all_be_drawn_and_reported_on(make):
    client = make()
    job_id = client.post("/api/jobs", json={"job": TWO}).json()["id"]
    lease = client.post("/api/worker/claim", headers=AUTH, json={"builds": ["joined"]}).json()
    client.store.complete(job_id, lease["worker_id"], {"key": f"{job_id}/t.zip", "summary": {"title": "Two roads"}})
    road = client.get(f"/api/jobs/{job_id}").json()["road"]
    assert road["line"] == [[p["lon"], p["lat"]] for p in FIRST]
    assert road["joined"] == [[[p["lon"], p["lat"]] for p in SECOND]]
    assert reports.place_on_road(TWO, *lonlat((10, 500))[0]) == (True, None)  # on the second road
    assert reports.place_on_road(TWO, *lonlat((0, 5000))[0]) == (False, None)


# -- the page ------------------------------------------------------------------------------------------------------------

def test_the_page_offers_another_road_only_where_one_can_be_added():
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    body = script[script.index("function updateRoads("):]
    body = body[:body.index("\n  }\n")]
    for need in ("!limit", "state.race", "el.circuit.checked", "!state.routeUsable", "limit.max_roads"):
        assert need in body, need
    assert "el.circuitChoice.hidden = !state.config.circuits || many" in body  # a circuit is a track of its own
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "el.roadsAppNote.hidden = Boolean(job.summary && job.summary.roads > 1)" in script  # no names there yet
    assert '<div id="join" hidden>' in html and html.index("joined.js") < html.index("app.js")
    assert "innerHTML" not in (STATIC / "joined.js").read_text(encoding="utf-8")


def _function(script, name):
    body = script[script.index(f"function {name}("):]
    return body[:body.index("\n  }\n")]


def test_opening_a_link_to_joined_roads_leaves_it_in_the_address():
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    share = _function(script, "updateShare")
    assert share.index("if (state.loadingRoads)") < share.index("return;") < share.index("setHash(")
    load = _function(script, "loadRoads")
    assert load.index("state.loadingRoads = loading") < load.index("setRoute([], false)")  # which clears the points
    assert "setHash(" not in load and "setHash(roadsHash(roads))" in _function(script, "removeRoad")
    assert "joined.all().length > 0" in share  # with no other road begun, too


def test_the_total_counts_the_road_being_drawn():
    assert "joined.total(state.routeUsable ? state.routeM : null)" in (STATIC / "app.js").read_text(encoding="utf-8")
    assert "roads.length + (drawingM === null ? 0 : 1)" in (STATIC / "joined.js").read_text(encoding="utf-8")


def test_the_about_page_says_what_ai_cars_and_timing_do_on_joined_roads():
    html = (STATIC / "about.html").read_text(encoding="utf-8")
    assert 'id="joined-roads"' in html
