"""Faults people report on finished tracks: what's taken, from whom, who may read them, and how long they're kept."""

import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mapcreator.service import reports
from mapcreator.service.api import create_app
from mapcreator.service.db import JobStore
from mapcreator.service.routing import NoRoute
from mapcreator.service.settings import ServiceSettings

STATIC = Path(reports.__file__).parent / "static"
WORKER = "w" * 40
KEY = "r" * 40
HOUR = 3600.0
DAY = 86400.0
POINTS = [{"lon": 147.33, "lat": -42.81}, {"lon": 147.36, "lat": -42.79}]
# A path between them that bows out to the east, as `routing.guide` makes one.
GUIDE = [[{"lon": 147.345, "lat": -42.81}, {"lon": 147.36, "lat": -42.80}]]
ON_ROAD = {"lon": 147.345, "lat": -42.8101}


class FakeTurnstile:
    def __init__(self):
        self.asked = 0

    def verify(self, token: str) -> bool:
        self.asked += 1
        return token == "good"


class NoRouter:
    def preview(self, waypoints, circuit=False):
        raise NoRoute("no")


class Service:
    """The app with a clock the test moves, a finished track on it, and visitors at any address."""

    def __init__(self, tmp_path, turnstile=None, **settings):
        self.db = tmp_path / "jobs.sqlite3"
        self.app = create_app(ServiceSettings(
            db_path=self.db, ip_salt="s", storage="public", download_base="https://downloads.example.org",
            **{"worker_token": WORKER, "reports_token": KEY, **settings}), router=NoRouter(), turnstile=turnstile)
        self.store: JobStore = self.app.state.store
        self.now = 1_800_000_000.0
        self.store.clock = lambda: self.now

    def visitor(self, ip="203.0.113.7") -> TestClient:
        return TestClient(self.app, client=(ip, 50000))

    def claim(self):
        r = self.visitor().post("/api/worker/claim", headers={"Authorization": f"Bearer {WORKER}"})
        return r.json() if r.status_code == 200 else None

    def track(self, finish=True, **job) -> str:
        from mapcreator.job import Job
        record = self.store.create(Job.model_validate({"track_id": "t", "waypoints": POINTS, **job}), ip_hash="x")
        if finish:
            lease = self.claim()
            self.store.complete(record.id, lease["worker_id"], {
                "key": f"{record.id}/t.zip", "summary": {"title": "Example Road", "build": "abc1234"}})
        return record.id

    def report(self, job_id, ip="203.0.113.7", kind="ground_hole", **body):
        return self.visitor(ip).post(f"/api/jobs/{job_id}/reports", json={"kind": kind, **ON_ROAD, **body})

    def listed(self, done=False) -> dict:
        r = self.visitor().get("/api/reports" + ("?done=true" if done else ""), headers={"Authorization": f"Bearer {KEY}"})
        assert r.status_code == 200, r.text
        return r.json()

    def mark(self, report_id, done=True):
        return self.visitor().post(f"/api/reports/{report_id}", json={"done": done},
                                   headers={"Authorization": f"Bearer {KEY}"})

    def rows(self) -> list[dict]:
        con = sqlite3.connect(self.db)
        con.row_factory = sqlite3.Row
        out = [dict(r) for r in con.execute("SELECT * FROM reports ORDER BY id")]
        con.close()
        return out


@pytest.fixture
def service(tmp_path):
    return Service(tmp_path)


# -- sending one ---------------------------------------------------------------------

def test_a_fault_is_a_spot_and_a_choice_and_reaches_the_list(service):
    job_id = service.track(guide=GUIDE)
    r = service.report(job_id)
    assert r.status_code == 201 and r.json() == {"status": "received"}
    data = service.listed()
    assert (data["new"], data["open"], data["kinds"]) == (1, 1, [{"what": "Hole or gap in the ground", "count": 1}])
    [got] = data["reports"]
    assert got["what"] == "Hole or gap in the ground" and (got["lon"], got["lat"]) == (147.345, -42.8101)
    assert got["job_id"] == job_id and got["road"] == "Example Road" and got["build"] == "abc1234"
    assert got["along_m"] == pytest.approx(1224, abs=5) and got["created_at"].endswith("Z") and got["closed_at"] is None


@pytest.mark.parametrize("body", [
    {"kind": "something typed"}, {"kind": ""}, {"comment": "it's broken"}, {"lon": 200}, {"lat": None}, {"lat": "NaN"},
    {"turnstile_token": "x" * 3000},
])
def test_nothing_typed_is_taken(service, body):
    r = service.report(service.track(), **body)
    assert r.status_code == 422 and r.json()["detail"].startswith("The request wasn't valid.")
    assert "broken" not in r.text and service.rows() == []


def test_only_a_finished_track_can_be_reported(service):
    waiting = service.track(finish=False)
    for job_id in (waiting, "A" * 22, "short"):
        assert service.report(job_id).status_code == 404
    assert service.rows() == []


def test_a_spot_far_from_the_road_is_refused(service):
    r = service.report(service.track(guide=GUIDE), lon=147.40, lat=-42.80)
    assert r.status_code == 422 and "too far from this track's road" in r.json()["detail"]
    assert service.rows() == []


def test_a_road_without_a_path_takes_a_spot_off_the_straight_line():
    """A ready-made track's job has a few points a long way apart, and the road wanders between them."""
    job = {"waypoints": POINTS}  # 3.3 km apart
    assert reports.place_on_road(job, 147.36, -42.805) == (True, None)  # 1.2 km off the line: how far along isn't known
    assert reports.place_on_road(job, 147.50, -42.80) == (False, None)
    near, along = reports.place_on_road({"waypoints": POINTS, "guide": GUIDE}, 147.36, -42.79)
    assert near and along == pytest.approx(1224 + 1656 + 1112, rel=0.01)  # the finish, along both bends of the path


def test_distances_agree_with_the_ellipsoid():
    from pyproj import Geod
    want = Geod(ellps="WGS84").inv(147.33, -42.81, 147.36, -42.79)[2]
    assert reports.metres_between(147.33, -42.81, 147.36, -42.79) == pytest.approx(want, rel=0.005)


def test_the_anti_robot_check_is_asked_last(tmp_path):
    check = FakeTurnstile()
    service = Service(tmp_path, turnstile=check, turnstile_secret="s", turnstile_site_key="k")
    job_id = service.track()
    assert service.report(job_id, lon=150.0).status_code == 422 and check.asked == 0  # its token isn't spent
    assert service.report(job_id).status_code == 403 and service.rows() == []
    assert service.report(job_id, turnstile_token="good").status_code == 201


def test_pressing_send_twice_stores_one(service):
    job_id = service.track()
    for lat in (-42.8101, -42.81005):  # 6 m apart
        assert service.report(job_id, lat=lat).status_code == 201
    assert len(service.rows()) == 1
    service.report(job_id, kind="bump")  # another fault, another place and another person each count
    service.report(job_id, lat=-42.8110)
    service.report(job_id, ip="203.0.113.8")
    assert len(service.rows()) == 4


def test_each_visitor_and_everyone_together_have_a_daily_limit(service, monkeypatch):
    monkeypatch.setattr(reports, "PER_CLIENT_PER_DAY", 3)
    monkeypatch.setattr(reports, "PER_DAY", 5)
    job_id = service.track()
    kinds = list(reports.KINDS)
    assert [service.report(job_id, kind=k).status_code for k in kinds[:4]] == [201, 201, 201, 429]
    assert [service.report(job_id, ip="203.0.113.8", kind=k).status_code for k in kinds[:3]] == [201, 201, 503]
    service.now += DAY + 1
    assert service.report(job_id, kind=kinds[4]).status_code == 201


# -- who may read them ---------------------------------------------------------------

@pytest.mark.parametrize("headers, status", [
    ({}, 401), ({"Authorization": "Bearer wrong"}, 403), ({"Authorization": f"Bearer {WORKER}"}, 403),
    ({"Authorization": f"Basic {KEY}"}, 401),
])
def test_the_list_opens_only_with_its_own_key(service, headers, status):
    service.report(service.track())
    c = service.visitor()
    assert c.get("/api/reports", headers=headers).status_code == status
    assert c.post("/api/reports/1", json={"done": True}, headers=headers).status_code == status
    assert service.rows()[0]["closed_at"] is None
    # Nor does the list's key open the worker's side.
    assert c.post("/api/worker/claim", headers={"Authorization": f"Bearer {KEY}"}).status_code == 403


def test_the_list_says_nothing_about_who_sent_them(service):
    service.report(service.track())
    [row] = service.rows()
    assert len(row["ip_hash"]) == 32 and "203.0.113.7" not in str(row)
    assert set(service.listed()["reports"][0]) == {"id", "kind", "what", "lon", "lat", "along_m", "build", "created_at",
                                                   "closed_at", "job_id", "road", "ready_made"}
    assert row["ip_hash"] not in str(service.listed())


def test_a_report_is_marked_done_and_put_back(service):
    job_id = service.track()
    service.report(job_id)
    service.now += HOUR
    service.report(job_id, kind="bump")
    first, second = (r["id"] for r in service.rows())
    assert [r["id"] for r in service.listed()["reports"]] == [second, first]  # newest first
    assert service.mark(first).status_code == 200
    assert [r["id"] for r in service.listed()["reports"]] == [second] and service.listed()["open"] == 1
    assert [r["id"] for r in service.listed(done=True)["reports"]] == [first]
    assert service.mark(first, done=False).status_code == 200 and service.listed()["open"] == 2
    for unknown in (99, 2**70, "x"):
        assert service.mark(unknown).status_code in (404, 422)


# -- how long they're kept -------------------------------------------------------------

def test_a_report_outlives_its_track_for_90_days_and_its_senders_hash_for_two(service):
    service.report(service.track(guide=GUIDE))
    service.now += 2 * DAY + HOUR
    service.claim()  # any traffic runs retention
    assert service.rows()[0]["ip_hash"] == ""
    service.now += 29 * DAY
    service.claim()
    [got] = service.listed()["reports"]
    assert got["job_id"] is None and got["road"] is None and got["along_m"] and got["what"]
    assert service.rows()[0]["job_id"] == ""
    service.now += 60 * DAY
    service.claim()
    assert service.rows() == []


def test_the_log_gets_one_line_a_week_without_places(service, caplog):
    caplog.set_level("INFO", logger="mapcreator.service.api")

    def lines():
        return [r.message for r in caplog.records if r.message.startswith("fault reports:")]

    service.claim()
    assert lines() == ["fault reports: 0 in the last 7 days, 0 waiting in all"]
    job_id = service.track()
    service.report(job_id)
    service.report(job_id, kind="bump")
    service.report(job_id, kind="bump", lat=-42.8115)
    for _ in range(7 * 24 - 1):
        service.now += HOUR
        service.claim()
    assert len(lines()) == 1
    service.now += HOUR
    service.claim()
    assert lines()[1:] == ["fault reports: 3 in the last 7 days, 3 waiting in all. New: Bump or step in the road (2), "
                           "Hole or gap in the ground (1)"]
    assert all(r.levelname == "INFO" for r in caplog.records if "fault reports" in r.message)  # not an alert


# -- a database from before, and going back ----------------------------------------------

def test_a_database_from_before_reports_gains_them_and_the_code_before_still_reads_it(tmp_path):
    path = tmp_path / "jobs.sqlite3"
    service = Service(tmp_path)
    kept = service.track()
    con = sqlite3.connect(path)
    con.executescript("DROP TABLE reports")  # as the live one is
    con.close()
    again = Service(tmp_path)
    assert again.store.get(kept).status == "done" and again.report(kept).status_code == 201
    # What the code before did with the database touches none of the new table, and works with it there.
    con = sqlite3.connect(path)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    triggers = con.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger'").fetchone()[0]
    foreign = con.execute("PRAGMA foreign_key_list(reports)").fetchall()
    con.close()
    assert {"jobs", "meta", "examples", "reports"} <= tables and triggers == 0 and foreign == []


# -- switched off, and the pages -----------------------------------------------------------

def test_it_is_all_off_without_the_key(tmp_path, caplog):
    caplog.set_level("INFO")
    off = Service(tmp_path, reports_token=None)
    c, job_id = off.visitor(), off.track()
    assert c.get("/api/config").json()["report_kinds"] is None
    assert c.get(f"/api/jobs/{job_id}").json()["road"] is None
    assert off.report(job_id).status_code == 404 and off.rows() == []
    assert c.get("/reports.html").status_code == 404
    for headers in ({}, {"Authorization": f"Bearer {KEY}"}, {"Authorization": "Bearer None"}):
        assert c.get("/api/reports", headers=headers).status_code == 404
    assert not any("fault reports" in r.message for r in caplog.records)


def test_the_settings_want_a_long_key_of_its_own():
    assert ServiceSettings.from_env({}).reports_token is None
    settings = ServiceSettings.from_env({"MAPCREATOR_REPORTS_TOKEN": KEY})
    assert settings.reports_token == KEY and KEY not in repr(settings)
    with pytest.raises(ValueError, match="at least 32"):
        ServiceSettings.from_env({"MAPCREATOR_REPORTS_TOKEN": "short"})
    with pytest.raises(ValueError, match="must not be the worker's"):
        ServiceSettings.from_env({"MAPCREATOR_REPORTS_TOKEN": KEY, "MAPCREATOR_WORKER_TOKEN": KEY})


def test_a_finished_track_carries_its_road_for_the_page_to_draw(service):
    c = service.visitor()
    road = c.get(f"/api/jobs/{service.track(guide=GUIDE)}").json()["road"]
    assert road["waypoints"] == POINTS and road["circuit"] is False
    assert road["line"] == [[147.33, -42.81], [147.345, -42.81], [147.36, -42.80], [147.36, -42.79]]
    assert c.get(f"/api/jobs/{service.track(finish=False)}").json()["road"] is None
    kinds = c.get("/api/config").json()["report_kinds"]
    assert [k["key"] for k in kinds] == list(reports.KINDS) and all(k["what"] for k in kinds)


def test_the_list_page_is_empty_until_its_script_has_the_key(service):
    service.report(service.track())
    page = service.visitor().get("/reports.html")
    assert page.status_code == 200 and page.headers["X-Robots-Tag"] == "noindex"
    assert "Hole" not in page.text and "Example Road" not in page.text and KEY not in page.text
    assert re.search(r'src="reports\.js\?v=[0-9a-f]{10}"', page.text)
    assert "unsafe-inline" not in page.headers["Content-Security-Policy"]
    assert "reports" not in service.visitor().get("/sitemap.xml").text


@pytest.mark.parametrize("page, script", [("index.html", "report.js"), ("reports.html", "reports.js")])
def test_the_scripts_find_their_elements_and_parse_nothing_as_html(page, script):
    html = (STATIC / page).read_text(encoding="utf-8")
    js = (STATIC / script).read_text(encoding="utf-8")
    ids = set(re.findall(r'\$\("([a-z0-9-]+)"\)', js))
    assert len(ids) > 8 and [i for i in sorted(ids) if f'id="{i}"' not in html] == []
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function",
                  "document.cookie"):
        assert risky not in js, risky
    assert not re.search(r"<style\b|\sstyle\s*=|\son[a-z]+\s*=", html, re.I)
    for ref in re.findall(r'(?:src|href)="([^"#]+)"', html):
        assert re.match(r"[a-z]+:|\./$", ref) or (STATIC / ref).is_file(), ref


def test_the_about_page_says_what_a_report_keeps_and_for_how_long():
    about = (STATIC / "about.html").read_text(encoding="utf-8")
    assert 'id="privacy"' in about and 'href="about.html#privacy"' in (STATIC / "index.html").read_text(encoding="utf-8")
    said = about[about.index("A fault you report on a track:"):]
    said = said[:said.index("</li>")]
    assert f"deleted after {reports.KEEP_S / DAY:.0f} days" in said and "two days" in said


def test_a_click_on_the_map_while_reporting_never_moves_the_drawn_road():
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    click = app[app.index('map.on("click", (event) => {'):]
    click = click[:click.index("addPoint(event.lngLat)")]
    assert click.index("if (report.click(event.lngLat)) return;") < click.index("if (state.race)")


def test_ready_made_tracks_link_to_the_page_that_takes_reports(tmp_path):
    for key, linked in ((KEY, True), (None, False)):
        folder = tmp_path / str(linked)
        folder.mkdir()
        service = Service(folder, reports_token=key, example_tracks=True)
        lease = service.claim()
        service.store.complete(lease["id"], lease["worker_id"], {"key": f"{lease['id']}/t.zip", "summary": {}})
        page = service.visitor().get("/tracks.html").text
        assert (f'href="./#job={lease["id"]}" aria-label="Report a fault on ' in page) is linked
        if linked:
            assert service.report(lease["id"], **lease["job"]["waypoints"][0]).status_code == 201
            assert service.listed()["reports"][0]["ready_made"] is True
