"""A route too short for a track's start and finish gates is refused as the person's to fix, in the build and in the
preview, not left to fail in the layouts with an internal error."""

import re
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mapcreator import config
from mapcreator.core import layout
from mapcreator.job import Job, Waypoint
from mapcreator.pipeline import profile_stage, route_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import graph, overpass
from mapcreator.service import worker
from mapcreator.service.api import create_app
from mapcreator.service.routing import DevRouter
from mapcreator.service.settings import ServiceSettings

OVERPASS = replace(config.load(), osm_index="")  # roads from the fake Overpass below, whatever the local config
# The live job's two points (10 Dec 2026), 28 m apart along one street in Hobart.
TOO_CLOSE = [Waypoint(lon=147.28732, lat=-42.966459), Waypoint(lon=147.287412, lat=-42.966707)]
# What the person is told about them: the street drawn here runs them 28.6 m apart, the live route 28 m.
REFUSED = re.compile(r"The route is 2[89] m long; a track needs at least 130 m of road for its start and finish "
                     r"gates\. Move the points further apart\.")
# The first point, and one 15 steps on along the same street (`street`): about 140 m.
FAR_ENOUGH = [TOO_CLOSE[0], Waypoint(lon=147.28732 + 5 * (147.287412 - 147.28732),
                                     lat=-42.966459 + 5 * (-42.966707 + 42.966459))]


@pytest.fixture(autouse=True)
def _no_other_osm(monkeypatch):
    """The route stage's other OSM asks (road nodes, driveways, railways and paths) find nothing: no test asks the
    public Overpass server (`tests/conftest.py`)."""
    monkeypatch.setattr(overpass, "fetch", lambda query, settings, **kw: {"elements": []})


def street() -> dict:
    """A residential street through both of the live job's points and on 200 m past them, nodes every 10 m or so."""
    (a, b) = TOO_CLOSE
    dlon, dlat = (b.lon - a.lon) / 3, (b.lat - a.lat) / 3  # about 9 m a step
    nodes = [{"type": "node", "id": i + 1, "lon": a.lon + (i - 3) * dlon, "lat": a.lat + (i - 3) * dlat}
             for i in range(30)]
    way = {"type": "way", "id": 100, "nodes": [n["id"] for n in nodes], "tags": {"highway": "residential"}}
    return {"elements": [*nodes, way]}


def test_the_shortest_route_leaves_room_for_the_gates():
    assert layout.MIN_LENGTH_M == 2 * layout.GATE_FROM_END_M + 20
    assert route_stage.MIN_LENGTH_M > layout.MIN_LENGTH_M  # a little over, for what smoothing takes off the corners


def test_the_message_says_how_long_it_is_and_what_it_needs():
    assert route_stage.too_short_message(27.6) == (
        "The route is 28 m long; a track needs at least 130 m of road for its start and finish gates. Move the points "
        "further apart.")


def test_the_route_stage_refuses_a_route_too_short_for_the_gates(tmp_path, monkeypatch):
    monkeypatch.setattr(route_stage.osm_roads, "for_bbox", lambda bbox, settings: street())
    job = Job(track_id="too_short", waypoints=TOO_CLOSE)
    with pytest.raises(route_stage.RouteTooShort) as caught:
        route_stage.run(job, OVERPASS, WorkDir(tmp_path / "work"))
    exc = caught.value
    assert isinstance(exc, graph.RouteError)
    assert REFUSED.fullmatch(str(exc))
    assert worker.public_error(exc) == str(exc)  # shown as is, not as an internal error


def test_the_route_stage_takes_a_route_long_enough(tmp_path, monkeypatch):
    monkeypatch.setattr(route_stage.osm_roads, "for_bbox", lambda bbox, settings: street())
    out = route_stage.run(Job(track_id="long_enough", waypoints=FAR_ENOUGH), OVERPASS, WorkDir(tmp_path / "work"))
    assert out["length_m"] >= route_stage.MIN_LENGTH_M


def test_the_profile_stage_refuses_a_route_that_smoothing_leaves_too_short(tmp_path):
    # 160 m of tight zigzag as mapped, under 120 m once its bends are smoothed.
    xy = np.column_stack([526000.0 + np.arange(21) * 4.0, 5251000.0 + np.arange(21) % 2 * 6.9])
    assert np.hypot(*np.diff(xy, axis=0).T).sum() > route_stage.MIN_LENGTH_M
    work = WorkDir(tmp_path / "work")
    np.savez(work.stage(route_stage.STAGE) / "route.npz", xy=xy, seg_run=np.zeros(20, int))
    work.write_json(route_stage.STAGE, "runs.json", [{"way_id": 1, "tags": {"highway": "residential"}}])
    with pytest.raises(route_stage.RouteTooShort) as caught:
        profile_stage.run(Job(track_id="zigzag", waypoints=FAR_ENOUGH), OVERPASS, work)
    assert str(caught.value).endswith("needs at least 130 m of road for its start and finish gates. Move the points "
                                      "further apart.") and caught.value.kind == "too_short"
    assert worker.public_error(caught.value) == str(caught.value)


def test_the_preview_says_it_is_too_short():
    router = DevRouter(settings=OVERPASS, fetch=lambda q, s: street())
    preview = router.preview(TOO_CLOSE)
    assert preview["length_m"] == pytest.approx(28.0, abs=1.0)
    assert REFUSED.fullmatch(preview["too_short"]["message"])
    assert "turns_back" not in preview
    assert "too_short" not in router.preview(FAR_ENOUGH)


def test_the_page_gets_the_too_short_message(tmp_path):
    class Router:
        def preview(self, waypoints):
            return {"coordinates": [[w.lon, w.lat] for w in waypoints], "length_m": 28.0,
                    "too_short": {"message": route_stage.too_short_message(28.0)}}

    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads", ip_salt="s")
    client = TestClient(create_app(settings, router=Router()), client=("203.0.113.7", 50000))
    r = client.post("/api/route-preview", json={"waypoints": [w.model_dump() for w in TOO_CLOSE]})
    assert r.status_code == 200
    assert r.json()["too_short"] == {"message": route_stage.too_short_message(28.0)}
