import json
import math
import re
from dataclasses import replace

import httpx
import numpy as np
import pytest

from mapcreator import config
from mapcreator.job import Waypoint
from mapcreator.service import routing
from mapcreator.service.routing import (DevRouter, GraphHopperRouter, NoRoute, OutOfArea, RouterUnavailable,
                                        check_region)

HOBART = [Waypoint(lon=147.301, lat=-42.8001), Waypoint(lon=147.319, lat=-42.7999)]
MELBOURNE = Waypoint(lon=144.96, lat=-37.81)
AUCKLAND = Waypoint(lon=174.76, lat=-36.85)
NOUMEA = Waypoint(lon=166.45, lat=-22.27)  # outside every region
# Roads from (a fake) Overpass, whatever the local configuration says.
OVERPASS = replace(config.load(), osm_index="")


def straight_road() -> dict:
    """A secondary road running east along latitude -42.80, nodes every 0.002 degrees."""
    nodes = [{"type": "node", "id": i + 1, "lon": 147.300 + i * 0.002, "lat": -42.80} for i in range(11)]
    way = {"type": "way", "id": 100, "nodes": [n["id"] for n in nodes], "tags": {"highway": "secondary"}}
    return {"elements": [*nodes, way]}


def test_check_region_names_the_supported_regions():
    assert check_region(HOBART).key == "tas"
    assert check_region([MELBOURNE]).key == "au55"  # the national fallback
    with pytest.raises(OutOfArea, match="Point 2 .*Tasmania, Australia"):
        check_region([HOBART[0], NOUMEA])
    with pytest.raises(OutOfArea, match="same region"):
        check_region([HOBART[0], AUCKLAND])
    with pytest.raises(OutOfArea, match="same region"):
        check_region([HOBART[0], MELBOURNE])


def test_dev_router_routes_on_the_osm_graph():
    queries = []

    def fake_fetch(query, settings):
        queries.append(query)
        return straight_road()

    preview = DevRouter(settings=OVERPASS, fetch=fake_fetch).preview(HOBART)
    # The roads, then the service roads and tracks: tracks are routed on (`test_forestry_tracks.py`).
    assert len(queries) == 2 and "highway" in queries[0] and "service|track" in queries[1]
    start, end = preview["coordinates"][0], preview["coordinates"][-1]
    assert start == pytest.approx([147.301, -42.80], abs=1e-5)
    assert end == pytest.approx([147.319, -42.80], abs=1e-5)
    expected = 0.018 * 111_320 * math.cos(math.radians(42.8))
    assert preview["length_m"] == pytest.approx(expected, rel=0.01)


def test_dev_router_errors_are_plain_language():
    far = [HOBART[0], Waypoint(lon=147.31, lat=-42.79)]  # about 1.1 km north of the road
    with pytest.raises(NoRoute, match="^Waypoint 2 is .* m from the nearest drivable road.$"):
        DevRouter(settings=OVERPASS, fetch=lambda q, s: straight_road()).preview(far)

    def offline(query, settings):
        raise httpx.ConnectError("offline")

    with pytest.raises(RouterUnavailable):
        DevRouter(settings=OVERPASS, fetch=offline).preview(HOBART)
    with pytest.raises(NoRoute, match="too far apart"):
        DevRouter(settings=OVERPASS, fetch=offline).preview([HOBART[0], Waypoint(lon=148.3, lat=-41.5)])


def gh(handler) -> GraphHopperRouter:
    return GraphHopperRouter("http://router.example.org:8989/", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_graphhopper_request_and_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"paths": [{
            "distance": 1234.56,
            "points": {"type": "LineString", "coordinates": [[147.301, -42.8, 12.0], [147.31, -42.8, 15.0],
                                                             [147.319, -42.8, 11.0]]},
        }]})

    preview = gh(handler).preview(HOBART)
    assert seen["url"] == "http://router.example.org:8989/route"
    assert seen["body"]["points"] == [[147.301, -42.8001], [147.319, -42.7999]]
    assert seen["body"]["profile"] == "car" and seen["body"]["points_encoded"] is False
    assert preview == {"coordinates": [[147.301, -42.8], [147.31, -42.8], [147.319, -42.8]], "length_m": 1234.6}


def _by_ferry(round_by_road: httpx.Response, asked: list):
    """A router whose shortest way crosses on a ferry, and what it answers when told to keep off ferries."""
    line = [[147.301, -42.8], [147.31, -42.8], [147.319, -42.8]]
    over = {"paths": [{"distance": 1500.0, "points": {"coordinates": line},
                       "details": {"road_environment": [[0, 1, "road"], [1, 2, "ferry"]],
                                   "street_name": [[0, 1, "Quay Road"], [1, 2, "Moggill Ferry"]]}}]}

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content))
        return round_by_road if "custom_model" in asked[-1] else httpx.Response(200, json=over)

    return handler


def test_a_route_over_a_ferry_goes_round_by_road():
    """The router's car takes ferries and no build does: it used to preview, then fail on the worker."""
    asked = []
    road = [[147.301, -42.8], [147.31, -42.81], [147.319, -42.8]]
    preview = gh(_by_ferry(httpx.Response(200, json={"paths": [{"distance": 9000.0, "points": {"coordinates": road}}]}),
                           asked)).preview(HOBART)
    assert preview["coordinates"] == road and preview["eased"] == [routing.BY_ROAD]
    assert len(asked) == 2 and asked[1]["points"] == asked[0]["points"] and asked[1]["ch.disable"] is True
    assert asked[1]["custom_model"] == {"priority": [{"if": "road_environment == FERRY", "multiply_by": "0"}]}
    assert asked[1]["snap_preventions"] == ["ferry"]


def test_a_route_only_a_ferry_makes_says_so():
    none = {"message": "x", "hints": [{"details": "com.graphhopper.util.exceptions.ConnectionNotFoundException"}]}
    with pytest.raises(NoRoute, match=r"crosses on a ferry \(Moggill Ferry\), and a track can't"):
        gh(_by_ferry(httpx.Response(400, json=none), [])).preview(HOBART)


@pytest.mark.parametrize("details, index, kind, text", [
    ("com.graphhopper.util.exceptions.PointOutOfBoundsException", 1, OutOfArea, "Point 2 is outside"),
    ("com.graphhopper.util.exceptions.PointNotFoundException", 0, NoRoute, "Point 1 isn't near a road"),
    ("com.graphhopper.util.exceptions.ConnectionNotFoundException", None, NoRoute, "No drivable route"),
    ("java.lang.IllegalArgumentException", None, NoRoute, "couldn't find a route"),
])
def test_graphhopper_errors_map_to_clean_exceptions(details, index, kind, text):
    hint = {"message": "internal detail", "details": details}
    if index is not None:
        hint["point_index"] = index

    def handler(request):
        return httpx.Response(400, json={"message": "internal detail", "hints": [hint]})

    with pytest.raises(kind, match=text) as err:
        gh(handler).preview(HOBART)
    assert "internal detail" not in str(err.value)


def test_graphhopper_outages_are_unavailable():
    def down(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(RouterUnavailable):
        gh(down).preview(HOBART)
    with pytest.raises(RouterUnavailable):
        gh(lambda r: httpx.Response(502, text="bad gateway")).preview(HOBART)
    with pytest.raises(RouterUnavailable):
        gh(lambda r: httpx.Response(200, json={"paths": []})).preview(HOBART)


def test_out_of_area_is_rejected_before_any_request():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500)

    with pytest.raises(OutOfArea):
        gh(handler).preview([HOBART[0], MELBOURNE])
    with pytest.raises(OutOfArea):
        DevRouter(settings=OVERPASS, fetch=lambda q, s: calls.append(q)).preview([MELBOURNE, HOBART[0]])
    assert calls == []


# -- the service's log of previews that fail ---------------------------------------------------------------------

def _router(handler) -> GraphHopperRouter:
    return GraphHopperRouter("http://router.example.org:8989/", client=httpx.Client(transport=httpx.MockTransport(handler)))


def _preview_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.name == "mapcreator.service.routing" and r.levelname == "WARNING"]


def _raise(error):
    def handler(request: httpx.Request) -> httpx.Response:
        raise error(request)
    return handler


@pytest.mark.parametrize("handler, kind, reason", [
    (lambda req: httpx.Response(503, text="busy"), RouterUnavailable, "router answered HTTP 503"),
    (_raise(lambda req: httpx.ReadTimeout("slow", request=req)), RouterUnavailable, "router: timed out"),
    (_raise(lambda req: httpx.ConnectError("refused", request=req)), RouterUnavailable,
     "router: no answer (ConnectError)"),
    (lambda req: httpx.Response(400, json={"message": "Cannot find point 1: -42.8001,147.301", "hints": [
        {"details": "com.graphhopper.util.exceptions.PointNotFoundException", "point_index": 0}]}),
     NoRoute, "router answered HTTP 400, PointNotFoundException"),
    (lambda req: httpx.Response(200, text="not json"), RouterUnavailable, "router's answer unreadable"),
], ids=["5xx", "timeout", "no connection", "router error", "unreadable"])
def test_a_failed_preview_is_logged_without_the_points(caplog, handler, kind, reason):
    with caplog.at_level("WARNING", logger="mapcreator.service.routing"), pytest.raises(kind):
        _router(handler).preview(HOBART)
    [line] = _preview_warnings(caplog)
    assert line.startswith(f"route preview failed: {kind.__name__} ({reason}")
    assert "; 2 points, 1.5 km point to point" in line
    # Nothing that could place the person: no coordinates (the router's own message carries them), no URL.
    assert not any(c in line for c in ("147.", "42.", "router.example.org"))


def test_a_preview_that_works_isnt_logged(caplog):
    coords = [[147.301, -42.8], [147.319, -42.8]]
    with caplog.at_level("DEBUG", logger="mapcreator.service.routing"):
        _router(lambda req: httpx.Response(200, json={"paths": [{"distance": 1470.0, "points": {
            "type": "LineString", "coordinates": coords}}]})).preview(HOBART)
    assert [r for r in caplog.records if r.name == "mapcreator.service.routing"] == []


def test_dev_router_failures_are_logged_too(caplog):
    def offline(query, settings):
        raise httpx.ConnectError("offline")

    with caplog.at_level("WARNING", logger="mapcreator.service.routing"), pytest.raises(RouterUnavailable):
        DevRouter(settings=OVERPASS, fetch=offline).preview(HOBART)
    [line] = _preview_warnings(caplog)
    assert line.startswith("route preview failed: RouterUnavailable (map data: no answer (ConnectError))")


def test_a_point_out_of_area_is_not_a_router_failure(caplog):
    with caplog.at_level("WARNING", logger="mapcreator.service.routing"), pytest.raises(OutOfArea):
        _router(lambda req: httpx.Response(200)).preview([HOBART[0], NOUMEA])
    assert _preview_warnings(caplog) == []


# -- the service's log of routes the preview refuses -------------------------------------------------------------

def _preview_info(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.name == "mapcreator.service.routing" and r.levelname == "INFO"]


def _answer(coords, distance):
    return lambda req: httpx.Response(200, json={"paths": [{"distance": distance, "points": {
        "type": "LineString", "coordinates": coords}}]})


@pytest.mark.parametrize("coords, distance, kind, line", [
    ([[147.301, -42.8], [147.3012, -42.8]], 16.3, "too_short",
     "route preview refused: too_short; 2 points, 0.02 km route"),
    ([[147.301, -42.8], [147.31, -42.8], [147.319, -42.8], [147.31, -42.8], [147.305, -42.8]], 2500.0, "turns_back",
     "route preview refused: turns_back; 2 points, 2.50 km route"),
], ids=["too short", "turns back"])
def test_a_refused_preview_is_logged_at_info_without_the_points(caplog, coords, distance, kind, line):
    with caplog.at_level("DEBUG", logger="mapcreator.service.routing"):
        preview = _router(_answer(coords, distance)).preview(HOBART)
    assert kind in preview
    assert _preview_info(caplog) == [line]
    assert _preview_warnings(caplog) == []


def test_a_point_out_of_area_is_logged_at_info_without_the_points(caplog):
    with caplog.at_level("DEBUG", logger="mapcreator.service.routing"), pytest.raises(OutOfArea):
        _router(lambda req: httpx.Response(200)).preview([HOBART[0], NOUMEA])
    [line] = _preview_info(caplog)
    assert re.fullmatch(r"route preview refused: out_of_area; 2 points, \d+\.\d km point to point", line)
    assert not any(c in line for c in ("147.", "42.", "166.", "22."))
    with caplog.at_level("DEBUG", logger="mapcreator.service.routing"), pytest.raises(OutOfArea):
        DevRouter(settings=OVERPASS, fetch=lambda q, s: straight_road()).preview([MELBOURNE, HOBART[0]])
    assert _preview_info(caplog)[-1].startswith("route preview refused: out_of_area; 2 points, ")


def test_roundabouts_are_measured_once_and_only_on_a_route_that_can_be_built(monkeypatch):
    """Dec 2026, Queenstown: a preview took 159 s, smoothing an 810 km way round once for each of its 8 roundabouts."""
    from mapcreator.core import centreline
    smoothed = []
    monkeypatch.setattr(centreline, "smooth", lambda xy, smooth=centreline.smooth: smoothed.append(1) or smooth(xy))

    def preview(xy, rings=((300.0, 330.0), (900.0, 930.0))):
        xy = np.array(xy, dtype=float)
        lon, lat = 147.3 + xy[:, 0] / 81_700, -42.8 + xy[:, 1] / 111_100
        return routing._preview(lon, lat, float(np.hypot(*np.diff(xy, axis=0).T).sum()), xy,
                                [{"from_m": a, "to_m": b, "radius_m": 8.0} for a, b in rings])

    good = preview([(0, 0), (2000, 0)])
    assert len(good["roundabouts"]) == 2 and len(smoothed) == 1
    back = preview([(0, 0), (2000, 0), (1000, 0)])
    far = preview([(0, 0), (800_000, 0)])
    assert "turns_back" in back and "turns_back" not in far and len(smoothed) == 1
    assert "roundabouts" not in back and "roundabouts" not in far
