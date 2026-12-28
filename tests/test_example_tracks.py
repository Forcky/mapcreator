"""The ready-made tracks: the weekly rebuild, the page, and what happens when a build fails."""

import html
import re
from pathlib import Path
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from mapcreator.job import load_job
from mapcreator.providers.venues import catalogue
from mapcreator.service import example_tracks, road_of_the_week
from mapcreator.service.api import create_app
from mapcreator.service.db import JobStore, job_dict, route_hash
from mapcreator.service.example_tracks import EXAMPLES, REBUILD_S, RETRY_S
from mapcreator.service.settings import ServiceSettings

ROOT = Path(__file__).parents[1]
STATIC = Path(example_tracks.__file__).parent / "static"
TOKEN = "w" * 40
AUTH = {"Authorization": f"Bearer {TOKEN}"}
EVERYTHING = ["circuit", "spectators"]
HOUR = 3600.0


class Service:
    """The app with a clock the test moves, and the worker's side of it."""

    def __init__(self, tmp_path, **settings):
        self.app = create_app(ServiceSettings(
            db_path=tmp_path / "jobs.sqlite3", ip_salt="s", worker_token=TOKEN, storage="public",
            download_base="https://downloads.example.org", **{"example_tracks": True, **settings}), router=object())
        self.http = TestClient(self.app)
        self.store: JobStore = self.app.state.store
        self.now = 1_800_000_000.0
        self.store.clock = lambda: self.now

    def claim(self, builds=EVERYTHING):
        r = self.http.post("/api/worker/claim", json={"builds": builds}, headers=AUTH)
        return r.json() if r.status_code == 200 else None

    def finish(self, lease, **summary):
        result = {"key": f"{lease['id']}/{lease['job']['track_id']}.zip", "summary": summary}
        assert self.http.post(f"/api/worker/jobs/{lease['id']}/complete", headers=AUTH,
                              json={"worker_id": lease["worker_id"], "result": result}).status_code == 200

    def fail(self, lease):
        assert self.http.post(f"/api/worker/jobs/{lease['id']}/fail", headers=AUTH,
                              json={"worker_id": lease["worker_id"], "error": "It broke."}).status_code == 200

    def build_all(self):
        leases = []
        while (lease := self.claim()) is not None:
            self.finish(lease, length_m=1979.0, zip_mb=20.3)
            leases.append(lease)
        return leases

    def page(self) -> str:
        r = self.http.get("/tracks.html")
        assert r.status_code == 200
        return r.text


@pytest.fixture
def service(tmp_path, monkeypatch):
    """With no road of the week due, except in the test that asks for it."""
    monkeypatch.setattr(road_of_the_week, "jobs", lambda good, now: {})
    return Service(tmp_path)


def test_each_example_is_the_job_in_the_examples_folder_and_has_its_picture():
    assert len({e.name for e in EXAMPLES}) == len(EXAMPLES)
    for e in EXAMPLES:
        published = load_job(ROOT / "examples" / f"{e.name}.json")
        assert published.track_id == e.name and route_hash(published) == route_hash(e.job()), e.name
        assert e.job().track_id == f"mc_{e.name}_{route_hash(published)[:8]}"  # the name fits, uncut
        path = STATIC / "examples" / f"{e.name}.jpg"
        with Image.open(path) as im:
            assert im.size == (1280, 720) and not im.getexif(), e.name
        assert path.stat().st_size < 250_000, e.name
    assert {p.stem for p in (STATIC / "examples").iterdir()} == {e.name for e in EXAMPLES}


def test_a_race_track_offered_by_name_has_the_same_points_and_links_to_it(service):
    offered = {t.key: t for t in catalogue.TRACKS}
    service.build_all()
    for e in (e for e in EXAMPLES if e.picker):
        assert e.job().waypoints == offered[e.picker].waypoints
        assert f'href="./#track={e.picker}"' in service.page()


def test_an_idle_worker_builds_each_example_once_and_again_after_a_week(service):
    first = service.build_all()
    assert [x["job"] for x in first] == [job_dict(e.job()) for e in EXAMPLES]
    service.now += REBUILD_S - HOUR
    assert service.claim() is None
    service.now += 2 * HOUR
    again = service.build_all()
    assert [x["job"]["track_id"] for x in again] == [x["job"]["track_id"] for x in first]  # the same id: an update
    assert not {x["id"] for x in again} & {x["id"] for x in first}


def test_a_failed_rebuild_keeps_the_last_good_download_and_is_tried_again_the_next_day(service, caplog):
    first = service.build_all()[0]
    service.now += REBUILD_S + 1
    lease = service.claim()
    assert lease["job"] == first["job"]
    service.fail(lease)
    assert any(r.levelname == "ERROR" and EXAMPLES[0].name in r.message for r in caplog.records)
    assert first["id"] in service.page() and lease["id"] not in service.page()
    service.build_all()  # the others, which are due too
    service.now += RETRY_S - HOUR
    assert service.claim() is None
    service.now += 2 * HOUR
    retry = service.claim()
    assert retry["job"] == first["job"]
    service.finish(retry)
    assert retry["id"] in service.page() and first["id"] not in service.page()


def test_people_come_first(service):
    asked = service.http.post("/api/jobs", json={"job": {"track_id": "mine", "waypoints": [
        {"lon": 147.33, "lat": -42.81}, {"lon": 147.42, "lat": -42.74}]}}).json()
    assert service.claim()["id"] == asked["id"]
    # One example at a time, even with a second worker asking.
    assert service.claim()["job"]["track_id"].startswith(f"mc_{EXAMPLES[0].name}_")
    assert service.claim() is None


def test_a_worker_is_only_given_examples_it_can_build(service):
    assert all(e.job().circuit for e in EXAMPLES if e.name in ("baskerville", "symmons_plains"))
    lease = service.claim(builds=[])
    assert lease is None or not lease["job"].get("circuit")


def test_a_changed_job_is_built_without_waiting_for_the_week(service):
    service.build_all()
    e = EXAMPLES[0]
    changed = e.job().model_copy(update={"spectators": not e.job().spectators})
    lease = service.store.queue_due_example({e.name: changed}, rebuild_s=REBUILD_S, retry_s=RETRY_S, builds=EVERYTHING)
    assert lease is not None and lease.route_hash == route_hash(changed)


def test_a_download_past_retention_is_not_linked(service):
    lease = service.build_all()[0]
    service.now += 31 * 86400
    service.claim()  # any worker request runs retention
    page = service.page()
    assert lease["id"] not in page and "waiting to be built" in page
    assert service.store.example_name(lease["id"]) is None


def test_the_page_links_each_track_and_escapes_what_the_build_reports(service):
    assert service.page().count("waiting to be built") == len(EXAMPLES)
    lease = service.claim()
    service.finish(lease, title="Symmons", length_m=2383.0, zip_mb=32.2, layouts=[
        {"name": "Symmons: Car <b>circuit</b>", "length_m": 2383.0}, {"name": "Bus stop", "length_m": 2404.0}])
    page = service.page()
    url = f"https://downloads.example.org/{lease['id']}/{lease['job']['track_id']}.zip?v={int(service.now)}"
    hrefs = [html.unescape(h) for h in re.findall(r'href="([^"]+)"', page)]
    assert url in hrefs
    install = next(h for h in hrefs if h.startswith("acmanager://"))
    assert unquote(install) == f"acmanager://install?url={url}"
    assert "<b>" not in page and "Car &lt;b&gt;circuit&lt;/b&gt;, 2.38 km; Bus stop, 2.40 km" in page
    assert "32 MB" in page and "15 January 2027" in page


def test_the_page_runs_no_script_and_its_files_exist(service):
    r = service.http.get("/tracks.html")
    assert r.headers["cache-control"] == "no-cache" and "Content-Security-Policy" in r.headers
    assert not re.search(r"<script\b|<style\b|\sstyle\s*=|\son[a-z]+\s*=", r.text, re.I)
    for ref in re.findall(r'(?:src|href)="([^"#]+)"', r.text):
        if not re.match(r"[a-z]+:", ref):
            assert service.http.get("/" + ref.removeprefix("./")).status_code == 200, ref


def test_an_idle_worker_builds_the_road_of_the_week_first_and_the_page_shows_it(tmp_path):
    service = Service(tmp_path)
    service.now = road_of_the_week.FIRST.timestamp() + 100 * road_of_the_week.WEEK_S
    road, *_ = road_of_the_week.candidates(100)
    lease = service.claim()
    assert lease["job"] == job_dict(road_of_the_week.job(road))
    assert "road-of-the-week" not in service.page()
    service.finish(lease, length_m=1979.0, zip_mb=20.3)
    top, _, rest = service.page().partition("example-list")
    assert f"<h2>{html.escape(road.title)}</h2>" in top and lease["id"] in top and lease["id"] not in rest
    assert [x["job"] for x in service.build_all()] == [job_dict(e.job()) for e in EXAMPLES]  # then the ready-made ones
    service.now += road_of_the_week.WEEK_S
    assert service.claim()["job"]["track_id"] == road_of_the_week.job(road_of_the_week.candidates(101)[0]).track_id


def test_it_is_all_off_unless_switched_on(tmp_path):
    off = Service(tmp_path, example_tracks=False)
    assert off.claim() is None and off.http.get("/tracks.html").status_code == 404
    assert "tracks.html" not in off.http.get("/sitemap.xml").text
    assert off.http.get("/api/config").json()["example_tracks"] is False
    on = Service(tmp_path)
    assert "/tracks.html</loc>" in on.http.get("/sitemap.xml").text
    assert on.http.get("/api/config").json()["example_tracks"] is True
    assert ServiceSettings.from_env({"MAPCREATOR_EXAMPLE_TRACKS": "true"}).example_tracks
    assert not ServiceSettings.from_env({}).example_tracks


