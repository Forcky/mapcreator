"""The page's account of a failed build (`service.refusals`): what went wrong, how to fix it, and where."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mapcreator.pipeline import route_stage
from mapcreator.pipeline.joins import JoinError
from mapcreator.pipeline.validate_stage import GateBlocked, TightBend, bend_by_end, gate_blocked_by_bend
from mapcreator.providers.osm import graph as osm_graph
from mapcreator.service import refusals
from mapcreator.service.api import _clean_error, create_app
from mapcreator.service.settings import ServiceSettings
from mapcreator.service.worker import INTERNAL_ERROR, failure_detail, public_error

RouteError = osm_graph.RouteError
JOB = {"track_id": "t", "waypoints": [{"lon": 147.30, "lat": -42.80}, {"lon": 147.31, "lat": -42.81},
                                      {"lon": 147.32, "lat": -42.82}]}


def _stored(exc: Exception) -> str:
    """A failure's message as the store keeps it."""
    return _clean_error(public_error(exc))


def _graph_refusal(tags: dict, reason: str) -> RouteError:
    return RouteError(osm_graph.refusal_message(2, tags, reason),
                      kind=osm_graph.REFUSAL_KINDS.get(reason, "track_unroutable"), point=2)


CASES = [
    (JoinError("Road 2 (Lenah Street) doesn't start or finish at a junction of a road before it", kind="no_join"), "no_join"),
    (JoinError("The roads are in different map zones", kind="no_join"), "no_join"),
    (JoinError("Road 3 crosses or runs along Road 1 (Main Road) away from where they join", kind="crosses_joined"),
     "crosses_joined"),
    (JoinError("Road 2 (Lenah Street) can't join Road 1 (Main Road) at Lenah Street: it's at a roundabout"), "join_blocked"),
    (JoinError("Road 2's finish is on Road 1 (Main Road), but there's no junction there that can join them"), "join_blocked"),
    (JoinError("Road 2 (Lenah Street) is too short: it's 152 m long, the junctions it's joined at take 59 m of that, and at "
               "least 130 m has to be left for its start and finish lines. Make it 190 m or longer", kind="joined_too_short"),
     "joined_too_short"),
    (JoinError("The roads are 41.2 km long together; the limit is 40 km", kind="joined_too_long"), "joined_too_long"),
    (route_stage.RouteTooShort(route_stage.too_short_message(27.6)), "too_short"),
    (route_stage.RouteTooLong("The route is 71.3 km; the limit is 64 km."), "too_long"),
    (route_stage.RouteTurnsBack(route_stage.turns_back_message(4721.4, 5677.1)), "turns_back"),
    (route_stage.RouteTurnsBack(route_stage.turns_back_message(812.0, 1200.0, point=1, road="Main Road")),
     "turns_back"),
    (route_stage.RouteTurnsBack(route_stage.turns_back_message(64.7, 3298.6, point=1, road="Side Street",
                                                              side_street=True)), "side_road"),
    (route_stage.RouteTurnsBack(route_stage.u_turn_message(950.0)), "u_turn"),
    (route_stage.RouteTurnsBack(route_stage.alongside_message(1400.0, 900.0)), "alongside"),
    (RouteError("no drivable roads in the area"), "no_roads"),
    (RouteError("waypoint 2 is 210 m from the nearest drivable road"), "far_from_road"),
    (RouteError("no drivable connection from waypoint 1 to 2"), "no_connection"),
    (_graph_refusal({"highway": "service", "access": "private", "name": "Long Drive"}, "private"), "private_road"),
    (_graph_refusal({"highway": "track", "motor_vehicle": "no"}, "private"), "private_road"),
    (_graph_refusal({"highway": "track", "tracktype": "grade5", "name": "Ridge Track"}, "grade"), "rough_track"),
    (_graph_refusal({"highway": "track", "4wd_only": "yes"}, "4wd"), "four_wd_track"),
    (_graph_refusal({"highway": "track"}, "no_grades"), "track_unroutable"),
    (_graph_refusal({"highway": "service", "service": "driveway", "name": "Long Drive"}, "service"), "service_road"),
    (_graph_refusal({"highway": "service", "service": "emergency_access"}, "service"), "service_road"),
    (TightBend(3.8, 100.0, 147.3, -42.8, True), "tight_bend"),
    (TightBend(1.2, 100.0, 147.3, -42.8, False), "tight_bend"),
    (GateBlocked("start", 3.9, 100.0, 147.3, -42.8), "gate_blocked"),
    (GateBlocked("both", 3.9, 100.0, 147.3, -42.8), "gate_blocked"),
]


@pytest.mark.parametrize("exc, kind", CASES)
def test_each_failure_is_told_by_its_words_and_gets_a_title_and_a_fix(exc, kind):
    message = _stored(exc)
    assert refusals.kind_of(message) == kind, message
    title, fix = refusals.TEXT[kind]
    assert title and fix and not title.endswith(".") and fix.endswith(".")


def test_other_failures_arent_route_refusals():
    for message in (INTERNAL_ERROR, "The job was not valid.", "", None, "boom",
                    "Worker crashed while the route is 3 km; the limit is 64 km."):
        assert refusals.kind_of(message) not in refusals.ROUTE_KINDS
    assert refusals.kind_of(INTERNAL_ERROR) is None


def test_the_worker_sends_the_kind_and_where():
    e = route_stage.RouteTurnsBack("x", kind="side_road", point=1, xy=(10.0, 20.0), along_m=812.04)
    e.lon, e.lat = 147.3123456, -42.8
    assert failure_detail(e) == ("route", {"kind": "side_road", "point": 1, "lon": 147.312346, "lat": -42.8,
                                           "along_m": 812.0})
    assert failure_detail(RouteError("no drivable roads in the area", kind="no_roads")) == \
        ("route", {"kind": "no_roads"})
    assert failure_detail(RouteError("an old one")) == (None, None)
    assert failure_detail(GateBlocked("finish", 3.9, 4900.0, 147.3, -42.8))[1]["point_end"] == "finish"
    assert failure_detail(TightBend(3.8, 100.0, 147.3, -42.8, True))[0] == "tight_bend"


def test_a_refusal_is_located_at_its_spot_or_its_point():
    class Shift:
        def transform(self, x, y):
            return x + 1, y + 2

    wps = [osm_graph_waypoint(147.0, -42.0), osm_graph_waypoint(147.1, -42.1)]
    spot = route_stage.locate(RouteError("x", xy=(3.0, 4.0), point=0), Shift(), wps)
    assert (spot.lon, spot.lat) == (4.0, 6.0)
    point = route_stage.locate(RouteError("x", point=1), Shift(), wps)
    assert (point.lon, point.lat) == (147.1, -42.1)
    neither = route_stage.locate(RouteError("x"), Shift(), wps)
    assert neither.lon is None


def osm_graph_waypoint(lon, lat):
    from mapcreator.job import Waypoint
    return Waypoint(lon=lon, lat=lat)


def _route(xy) -> osm_graph.Route:
    xy = np.asarray(xy, float)
    return osm_graph.Route(xy=xy, seg_way=np.zeros(len(xy) - 1, int), ways=[{"id": 1, "tags": {"name": "Main Road"}}],
                           retraced_m=0.0)


def test_route_stage_refusals_carry_their_kind_and_spot():
    # Out along a road and straight back from the person's second point.
    points = np.array([[0.0, 0.0], [400.0, 0.0], [100.0, 0.0]])
    e = route_stage.refusal(_route(points), points, 64.0)
    assert e.kind == "turns_back" and e.point == 1 and e.xy == (400.0, 0.0) and e.along_m == 400.0
    short = route_stage.refusal(_route([[0.0, 0.0], [50.0, 0.0]]), np.array([[0.0, 0.0], [50.0, 0.0]]), 64.0)
    assert short.kind == "too_short" and short.xy is None
    long = route_stage.refusal(_route([[0.0, 0.0], [5000.0, 0.0]]), np.array([[0.0, 0.0], [5000.0, 0.0]]), 2.0)
    assert long.kind == "too_long"


def test_explain_with_a_workers_detail():
    failure = {"code": "route", "kind": "service_road", "point": 1, "lon": 147.31, "lat": -42.81}
    message = _stored(CASES[-6][0])  # a driveway, at the job's point 3
    out = refusals.explain(message, failure, JOB)
    assert out["kind"] == "service_road" and out["title"].startswith("A point is on a driveway")
    assert (out["lon"], out["lat"]) == (147.31, -42.81)
    # The job's numbers needn't be the person's: the page marks the point instead.
    assert "Point 3" not in out["message"] and out["message"].startswith("The marked point is on a driveway")


def test_explain_without_a_detail_reads_the_point_from_the_words():
    out = refusals.explain("Waypoint 2 is 210 m from the nearest drivable road.", None, JOB)
    assert out["kind"] == "far_from_road" and (out["lon"], out["lat"]) == (147.31, -42.81)
    out = refusals.explain("No drivable connection from waypoint 2 to 3.", None, JOB)
    assert out["kind"] == "no_connection" and (out["lon"], out["lat"]) == (147.32, -42.82)
    assert out["message"] == "No drivable connection between the marked point and the one before it."
    # A refusal with no point or spot keeps its words, and nothing is marked.
    too_long = refusals.explain("The route is 71.3 km; the limit is 64 km.", None, JOB)
    assert too_long["kind"] == "too_long" and "lon" not in too_long
    assert too_long["message"] == "The route is 71.3 km; the limit is 64 km."


def test_explain_tight_bends_and_gates_and_our_own_failures():
    bend = {"code": "tight_bend", "radius_m": 3.8, "along_m": 120.0, "lon": 147.3, "lat": -42.8, "overridable": True}
    out = refusals.explain("This route has a bend tighter than any real hairpin: ...", bend, JOB)
    assert out["kind"] == "tight_bend" and "generate it anyway" in out["fix"] and out["km"] == 0.1
    floor = refusals.explain("This route turns almost on the spot ...", {**bend, "overridable": False}, JOB)
    assert floor["title"] == "The route turns almost on the spot" and "anyway" not in floor["fix"]
    again = refusals.explain("This route has a bend ...", bend, {**JOB, "allow_tight_bends": True})
    assert "already generated anyway" in again["fix"]
    gate = refusals.explain("The route doubles back ...", {"code": "route", "kind": "gate_blocked",
                                                            "point_end": "finish", "lon": 147.3, "lat": -42.8}, JOB)
    assert gate["title"] == "A hairpin is too close to the finish" and "finish point" in gate["fix"]
    ours = refusals.explain(INTERNAL_ERROR, None, JOB, internal_error=INTERNAL_ERROR)
    assert ours["kind"] == "internal" and "isn't a problem with your road" in ours["fix"]
    assert refusals.explain("The build stopped responding and was abandoned.", None, JOB) == {"kind": None}


def test_a_hairpin_beside_a_gate_is_the_routes_problem_not_ours():
    # The failures of a 3.9 m hairpin 0.1 km from the start (prod, 21 Dec 2026).
    fwd = "forward: AC_AB_START gate spans the road (9.5 m, ends beyond both edges): right end on the road"
    rev = "reverse: AC_AB_START gate spans the road (9.4 m, ends beyond both edges): left end on the road"
    rev_finish = "reverse: AC_AB_FINISH gate spans the road (9.4 m, ends beyond both edges): left end on the road"
    bends = ["a bend"]
    assert gate_blocked_by_bend([fwd], bends) == "start"
    assert gate_blocked_by_bend([rev_finish], bends) == "start"  # the reverse layout finishes at the route's start
    assert gate_blocked_by_bend([rev], bends) == "finish"
    assert gate_blocked_by_bend([fwd, rev], bends) == "both"
    # Without a hairpin, or with any other failure, it's ours.
    assert gate_blocked_by_bend([fwd], []) is None
    assert gate_blocked_by_bend([fwd, "reverse: AI line 0.20-0.40 m above the road"], bends) is None
    middle = "forward: AC_AB_START gate spans the road (9.5 m, ends beyond both edges): middle off the road"
    assert gate_blocked_by_bend([middle], bends) is None


# -- through the API ----------------------------------------------------------------------------------------------

TOKEN = "w" * 40
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class _Router:
    def preview(self, waypoints):
        return {"coordinates": [[w.lon, w.lat] for w in waypoints], "length_m": 1000.0}


class _Storage:
    def url(self, key):
        return f"https://downloads.example.org/{key}"

    def delete(self, key):
        pass


@pytest.fixture
def client(tmp_path):
    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads",
                               ip_salt="test-salt", worker_token=TOKEN)
    return TestClient(create_app(settings, router=_Router(), turnstile=None, storage=_Storage()),
                      client=("203.0.113.7", 50000))


def _failed(client, **body) -> dict:
    job_id = client.post("/api/jobs", json={"job": JOB}).json()["id"]
    lease = client.post("/api/worker/claim", headers=AUTH).json()
    r = client.post(f"/api/worker/jobs/{job_id}/fail", headers=AUTH, json={"worker_id": lease["worker_id"], **body})
    return {"fail": r, "status": client.get(f"/api/jobs/{job_id}").json()}


def test_a_refusal_reaches_the_page_with_its_fix_and_spot(client):
    error = _stored(CASES[4][0])  # point 2 in a side street
    out = _failed(client, error=error, code="route",
                  detail={"kind": "side_road", "point": 1, "lon": 147.311, "lat": -42.809, "along_m": 3298.6})
    assert out["fail"].status_code == 200
    problem = out["status"]["problem"]
    assert problem["kind"] == "side_road" and problem["title"] == "A point is in a side street"
    assert (problem["lon"], problem["lat"], problem["km"]) == (147.311, -42.809, 3.3)
    assert out["status"]["error"] == error  # the build's words, as before
    assert out["status"]["can_override"] is False


@pytest.mark.parametrize("body", [
    {"code": "route", "detail": {"kind": "rm -rf"}},
    {"code": "route", "detail": {"kind": "side_road", "lon": 400}},
    {"code": "route", "detail": {"radius_m": 3.8, "along_m": 1, "lon": 1, "lat": 1, "overridable": True}},
    {"code": "tight_bend", "detail": {"kind": "side_road"}},
    {"code": "route", "detail": {"kind": "side_road", "extra": 1}},
])
def test_a_route_failure_must_be_one_we_know(client, body):
    assert _failed(client, error="x", **body)["fail"].status_code == 422


def test_a_blocked_gate_is_put_down_to_a_bend_only_at_its_own_end():
    assert bend_by_end("start", 100.0, 7800.0) and bend_by_end("finish", 7700.0, 7800.0)
    assert not bend_by_end("start", 7771.0, 7800.0) and not bend_by_end("finish", 100.0, 7800.0)
    assert bend_by_end("both", 7771.0, 7800.0) and not bend_by_end("both", 4000.0, 7800.0)
