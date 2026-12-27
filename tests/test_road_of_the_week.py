"""The road of the week: which road is up, what is built when, what happens when a build fails, and the list itself."""

import re
from datetime import datetime, timedelta
from html import unescape

import pytest

from mapcreator.job import straight_line_m
from mapcreator.service import example_tracks, road_of_the_week as weekly
from mapcreator.service.db import JobStore, route_hash
from mapcreator.service.example_tracks import EXAMPLES, REBUILD_S, RETRY_S
from mapcreator.service.road_of_the_week import AEST, DAY_S, EARLY_S, FIRST, MARK, WEEK_S, WeeklyRoad
from mapcreator.service.weekly_roads import ROADS

HOUR = 3600.0
MONDAY = FIRST.timestamp()


class Site:
    """The job store with a clock the test moves, asked for the week's road as the web app asks it."""

    def __init__(self, tmp_path):
        self.store = JobStore(tmp_path / "jobs.sqlite3")
        self.now = MONDAY
        self.store.clock = lambda: self.now

    def offer(self) -> str | None:
        """What an idle worker is given: a build's name."""
        jobs = weekly.jobs(self.store.good_examples(), self.now)
        job = self.store.queue_due_example(jobs, rebuild_s=REBUILD_S, retry_s=RETRY_S, builds=())
        if job is None:
            return None
        self.lease = self.store.claim_next()
        assert self.lease.id == job.id
        return self.store.example_name(job.id)

    def build(self) -> str | None:
        name = self.offer()
        if name is not None:
            result = {"key": f"{self.lease.id}/x.zip", "summary": {"length_m": 12_345.0, "zip_mb": 21.0}}
            assert self.store.complete(self.lease.id, self.lease.worker_id, result)
        return name

    def fail(self) -> str | None:
        name = self.offer()
        if name is not None:
            assert self.store.fail(self.lease.id, self.lease.worker_id, "It broke.")
        return name

    def page(self, **options) -> str:
        return example_tracks.render(f"{MARK}\n<main>{example_tracks.MARK}</main>", self.store.good_examples(),
                                     lambda r: f"https://downloads.example.org/{r.id}.zip", self.now, **options)

    def up(self) -> str | None:
        """The road at the top of the page."""
        found = re.search(r'id="road-of-the-week".*?<h2>(.*?)</h2>', self.page(), re.S)
        return unescape(found[1]) if found else None


@pytest.fixture
def site(tmp_path):
    return Site(tmp_path)


def titles(week):
    return [road.title for road in weekly.candidates(week)]


def test_weeks_begin_on_monday_in_eastern_australia():
    assert FIRST.weekday() == 0 and FIRST.utcoffset() == timedelta(hours=10)
    assert weekly.week_of(MONDAY - 1) == -1 and weekly.week_of(MONDAY) == 0
    assert weekly.week_of(datetime(2027, 1, 10, 23, 59, tzinfo=AEST).timestamp()) == 1
    assert weekly.monday(1).isoformat() == "2027-01-04"


def test_a_new_road_is_ready_before_its_monday_and_goes_up_on_it(site):
    assert weekly.jobs({}, MONDAY - EARLY_S - 1) == {} and site.up() is None
    first = site.build()
    assert first == f"2026-12-28 {ROADS[0].key}" and site.up() == ROADS[0].title
    assert site.build() is None  # the week has its road
    site.now = MONDAY + WEEK_S - EARLY_S - 1
    assert site.build() is None
    site.now += 2
    assert site.build() == f"2027-01-04 {ROADS[1].key}"
    assert site.up() == ROADS[0].title and ROADS[1].title not in site.page()  # built, and not shown yet
    site.now = MONDAY + WEEK_S
    assert site.up() == ROADS[1].title and site.build() is None
    assert "Road of the week, 4 January 2027" in site.page()


def test_a_failed_build_is_tried_again_and_then_replaced_before_monday(site):
    site.build()
    site.now = MONDAY + WEEK_S - EARLY_S
    assert site.fail().endswith(ROADS[1].key)
    assert site.offer() is None  # not at once, and no spare yet
    site.now += RETRY_S
    assert site.fail().endswith(ROADS[1].key)
    site.now = MONDAY + WEEK_S - DAY_S  # the last day: the spares have their turn
    spares = [road.key for road in weekly.candidates(1)][1:]
    assert site.fail().endswith(spares[0]) and site.build().endswith(spares[1])
    site.now = MONDAY + WEEK_S
    assert site.up() == titles(1)[2] and site.build() is None


def test_last_weeks_road_stays_up_until_a_build_succeeds(site):
    site.build()
    site.now = MONDAY + WEEK_S + HOUR
    assert len({site.fail(), site.fail(), site.fail()}) == 3 and site.fail() is None
    assert site.up() == ROADS[0].title and "28 December 2026" in site.page()
    site.now += RETRY_S
    assert site.build().endswith(ROADS[1].key) and site.up() == ROADS[1].title


def test_the_page_lists_the_roads_before_it(site):
    for week in range(6):
        site.now = MONDAY + week * WEEK_S
        assert site.build() == weekly.name(week, ROADS[week])
    page = site.page()
    earlier = re.search(r"Earlier roads you can still download: (.*?)\.</p>", page)[1]
    assert re.findall(r">([^<]+)</a>", earlier) == [ROADS[k].title for k in (4, 3, 2)]
    assert ROADS[1].title not in page
    assert 'href="acmanager://install?url=https%3A%2F%2Fdownloads.example.org%2F' in page
    assert "12.3 km" in page and "21 MB" in page


def test_a_fault_can_be_reported_where_reports_are_taken(site):
    site.build()
    assert "./#job=" not in site.page()
    assert f'<a href="./#job={site.lease.id}" aria-label="Report a fault on {ROADS[0].title}">' in site.page(reports=True)


def test_a_road_taken_off_the_list_is_replaced(site, monkeypatch):
    site.build()
    monkeypatch.setattr(weekly, "ROADS", ROADS[1:])
    assert site.up() is None
    assert site.build().endswith(ROADS[1].key) and site.up() == ROADS[1].title


def test_a_road_added_at_the_end_changes_no_week_of_the_first_round():
    more = (*ROADS, ROADS[0])
    assert all(weekly.candidates(k, more)[0] is weekly.candidates(k)[0] for k in range(len(ROADS)))
    assert weekly.candidates(len(ROADS))[0] is ROADS[0]  # and then round again


def test_people_and_the_ready_made_tracks_are_not_shut_out(site):
    both = {**weekly.jobs({}, site.now), **{e.name: e.job() for e in EXAMPLES}}

    def offer():
        return site.store.queue_due_example(both, rebuild_s=REBUILD_S, retry_s=RETRY_S, builds=("circuit", "spectators"))

    first = offer()
    assert site.store.example_name(first.id) == weekly.name(0, ROADS[0])
    assert offer() is None  # one at a time
    assert "road-of-the-week" not in site.page()


def test_the_list():
    assert len({r.key for r in ROADS}) == len({r.title for r in ROADS}) == len(ROADS) >= 52  # a year without a repeat
    taken = {e.name for e in EXAMPLES} | {e.title for e in EXAMPLES}
    for road in ROADS:
        job = weekly.job(road)
        assert job.track_id == f"mc_{road.key}_{route_hash(job)[:8]}", road.key  # the name fits, uncut
        assert road.key not in taken and road.title not in taken, road.key
        assert 5 <= road.km <= 20 and road.bends / road.km > 1 and 0 <= road.low_m < road.high_m < 2300, road.key
        assert straight_line_m(job.waypoints) < road.km * 1000 + 200, road.key


def test_each_roads_drawing_follows_its_points():
    for road in ROADS:
        line = road.line_m()
        long = sum(((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5 for (ax, ay), (bx, by) in zip(line, line[1:]))
        assert long == pytest.approx(road.km * 1000, rel=0.08), road.key
        lon0, lat0 = (int(v) / 10_000 for v in road.line.split()[:2])
        assert abs(lon0 - road.points[0][0]) < 0.003 and abs(lat0 - road.points[0][1]) < 0.003, road.key


def test_neighbouring_weeks_are_in_different_states():
    states = [road.place.rsplit(", ", 1)[1] for road in ROADS]
    assert not [k for k in range(len(ROADS)) if states[k] == states[k - 1]]
    assert len(set(states)) == 7


def test_the_drawing_and_text_are_safe_to_put_in_the_page(site, monkeypatch):
    odd = WeeklyRoad(key="odd", title='A "road" & <b>more</b>', place="Here & there, Victoria", km=10.0, bends=20,
                     low_m=0, high_m=1200, points=((146.0, -37.0), (146.1, -37.0)), line="1460000 -370000 500 90 500 -90")
    monkeypatch.setattr(weekly, "ROADS", (odd,))
    assert site.build().endswith("odd")
    page = site.page()
    assert "<b>" not in page and "A &quot;road&quot; &amp; &lt;b&gt;more&lt;/b&gt;" in page
    assert "20 bends in 10 km, between 0 m and 1,200 m above sea level." in page
    assert re.search(r'<path d="M90 \d+L640 \d+L1190 \d+"/>', page) and not re.search(r"\sstyle\s*=", page)
