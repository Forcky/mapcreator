import threading

import pytest

from mapcreator.job import Job
from mapcreator.service.db import STALE_ERROR, JobStore, route_hash
from mapcreator.service.settings import ServiceSettings

WP = [{"lon": 147.33, "lat": -42.81}, {"lon": 147.42, "lat": -42.74}]


def job(track_id: str = "t", lon: float = 147.33) -> Job:
    return Job.model_validate({"track_id": track_id, "waypoints": [{"lon": lon, "lat": -42.81}, WP[1]]})


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(tmp_path, clock) -> JobStore:
    return JobStore(tmp_path / "jobs.sqlite3", clock=clock)


def test_settings_from_env_parses_and_validates(tmp_path):
    s = ServiceSettings.from_env({
        "MAPCREATOR_DB": str(tmp_path / "x.sqlite3"),
        "MAPCREATOR_ROUTER": "GraphHopper",
        "MAPCREATOR_GRAPHHOPPER_URL": "http://router.example.org:8989",
        "MAPCREATOR_JOBS_PER_IP_PER_DAY": "3",
        "MAPCREATOR_TRUSTED_PROXIES": "203.0.113.1, 2001:db8::/64",
        "MAPCREATOR_CLIENT_IP_HEADER": "X-Forwarded-For",
        "MAPCREATOR_WORKER_TOKEN": "",  # empty means unset
        "MAPCREATOR_ROUTE_GUIDE": "True",
    })
    assert s.route_guide is True
    assert s.router == "graphhopper"
    assert s.jobs_per_ip_per_day == 3
    assert s.trusted_proxies == ("203.0.113.1", "2001:db8::/64")
    assert s.worker_token is None
    assert s.max_queued_jobs == 50 and s.previews_per_ip_per_minute == 30
    assert s.serves_downloads


@pytest.mark.parametrize("env", [
    {"MAPCREATOR_ROUTER": "osrm"},
    {"MAPCREATOR_ROUTER": "graphhopper"},  # needs a URL
    {"MAPCREATOR_WORKER_TOKEN": "short"},
    {"MAPCREATOR_JOBS_PER_IP_PER_DAY": "lots"},
    {"MAPCREATOR_MAX_QUEUED_JOBS": "0"},
    {"MAPCREATOR_TRUSTED_PROXIES": "not-an-address"},
    {"MAPCREATOR_CLIENT_IP_HEADER": "X-Bad\r\nHeader"},
    {"MAPCREATOR_TURNSTILE_SECRET": "secret-without-a-site-key"},
    {"MAPCREATOR_DOWNLOAD_BASE": "/api/files"},
    {"MAPCREATOR_DOWNLOAD_BASE": "ftp://files.example.org"},
    {"MAPCREATOR_PUBLIC_URL": "mapcreator.example.org"},
    {"MAPCREATOR_DB": "out/dl/jobs.sqlite3", "MAPCREATOR_STORAGE_DIR": "out/dl"},
])
def test_settings_reject_bad_values(env):
    with pytest.raises(ValueError):
        ServiceSettings.from_env(env)


def test_route_hash_ignores_the_name_only():
    assert route_hash(job("a")) == route_hash(job("b"))
    assert route_hash(job("a")) != route_hash(job("a", lon=147.34))
    wider = Job.model_validate({**job("a").model_dump(), "width": "plus_15"})
    assert route_hash(wider) != route_hash(job("a"))


def test_hashes_and_stored_jobs_are_unchanged_by_later_fields(store):
    import hashlib
    import json

    j = job("a")
    # The formula every hash was made with before allow_tight_bends, junctions, kerbs, signals, spectators,
    # circuits, the guide, following the road and the 64 km limit.
    old = json.dumps({**j.model_dump(mode="json", exclude={"track_id", "allow_tight_bends", "junctions", "kerbs",
                                                           "signals", "spectators", "circuit", "guide", "follow_road",
                                                            "speed_humps", "lighter_trees", "joined", "beamng", "season"}),
                      "max_length_km": 30.0}, sort_keys=True, separators=(",", ":"))
    assert route_hash(j) == hashlib.sha256(old.encode()).hexdigest()
    longer = Job.model_validate({**j.model_dump(), "max_length_km": 75})
    assert route_hash(longer) == route_hash(j)  # a limit, not part of the road
    guided = Job.model_validate({**j.model_dump(), "guide": [[{"lon": 147.331, "lat": -42.81}]]})
    assert route_hash(guided) == route_hash(j)  # how the road is found, not which road
    assert "guide" not in store.create(j, ip_hash="ip").job  # nor stored for a worker that predates it
    anyway = Job.model_validate({**j.model_dump(), "allow_tight_bends": True})
    assert route_hash(anyway) != route_hash(j)
    # A worker that predates the flag (its Job forbids unknown fields) still gets jobs it can read.
    assert "allow_tight_bends" not in store.create(j, ip_hash="ip").job
    assert store.create(anyway, ip_hash="ip").job["allow_tight_bends"] is True
    # Built without side-road junctions: a different track. Closed (the default) is today's track id.
    bare = Job.model_validate({**j.model_dump(), "junctions": "none"})
    assert route_hash(bare) != route_hash(j)
    assert "junctions" not in store.create(j, ip_hash="ip").job
    assert store.create(bare, ip_hash="ip").job["junctions"] == "none"
    # Built without kerbs: a different track. Auto (the default) is today's track id.
    plain = Job.model_validate({**j.model_dump(), "kerbs": "none"})
    assert route_hash(plain) != route_hash(j)
    assert "kerbs" not in store.create(j, ip_hash="ip").job
    assert store.create(plain, ip_hash="ip").job["kerbs"] == "none"
    # Moved onto the road in the height model: a different track. As mapped (the default) is today's track id.
    moved = Job.model_validate({**j.model_dump(), "follow_road": True})
    assert route_hash(moved) != route_hash(j)
    assert "follow_road" not in store.create(j, ip_hash="ip").job
    assert store.create(moved, ip_hash="ip").job["follow_road"] is True
    # Cycling lights: a different track. Flashing (the default) is today's track id.
    cycling = Job.model_validate({**j.model_dump(), "signals": "cycling"})
    assert route_hash(cycling) != route_hash(j)
    assert "signals" not in store.create(j, ip_hash="ip").job
    assert store.create(cycling, ip_hash="ip").job["signals"] == "cycling"


def test_a_failure_code_is_kept_and_cleared_on_requeue(store):
    rec = store.create(job(), ip_hash="ip1")
    lease = store.claim_next()
    bend = {"code": "tight_bend", "radius_m": 3.2, "along_m": 442.0, "lon": 147.4, "lat": -42.7, "overridable": True}
    assert store.fail(rec.id, lease.worker_id, "Too tight.", bend)
    assert store.get(rec.id).failure == bend
    assert store.requeue(rec.id) and store.get(rec.id).failure is None


def test_create_and_get(store):
    rec = store.create(job(), ip_hash="ip1")
    assert rec.status == "queued" and rec.attempts == 0 and rec.worker_id is None
    assert len(rec.id) >= 16
    assert store.get(rec.id).job["track_id"] == "t"
    assert store.get("missing") is None


def test_claim_takes_the_oldest_and_issues_a_fresh_worker_id(store, clock):
    first = store.create(job(lon=147.30), ip_hash="ip")
    clock.t += 1
    second = store.create(job(lon=147.31), ip_hash="ip")
    assert store.queue_position(store.get(second.id)) == 2
    a = store.claim_next()
    b = store.claim_next()
    assert (a.id, b.id) == (first.id, second.id)
    assert a.status == "running" and a.attempts == 1 and a.worker_id and a.worker_id != b.worker_id
    assert store.claim_next() is None
    assert store.queue_position(a) is None


def test_claims_are_atomic_across_threads(store):
    ids = {store.create(job(lon=147.30 + i / 1000), ip_hash="ip").id for i in range(20)}
    claimed: list[str] = []
    lock = threading.Lock()

    def worker():
        while (rec := store.claim_next()) is not None:
            with lock:
                claimed.append(rec.id)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(claimed) == sorted(ids)


def test_only_the_current_worker_may_report(store, clock):
    store.create(job(), ip_hash="ip")
    rec = store.claim_next()
    assert not store.heartbeat(rec.id, "someone-else")
    clock.t += 30
    assert store.heartbeat(rec.id, rec.worker_id)
    assert store.get(rec.id).heartbeat_at == clock.t
    assert not store.complete(rec.id, "someone-else", {"key": "x"})
    assert store.complete(rec.id, rec.worker_id, {"key": "k", "summary": {"title": "T"}})
    done = store.get(rec.id)
    assert done.status == "done" and done.result["key"] == "k" and done.finished_at == clock.t
    # Finished jobs can't be failed or heartbeated afterwards.
    assert not store.fail(rec.id, rec.worker_id, "late")
    assert not store.heartbeat(rec.id, rec.worker_id)


def test_fail_records_the_error(store):
    store.create(job(), ip_hash="ip")
    rec = store.claim_next()
    assert store.fail(rec.id, rec.worker_id, "no road here")
    failed = store.get(rec.id)
    assert failed.status == "failed" and failed.error == "no road here"


def test_stale_jobs_are_requeued_then_failed(store, clock):
    store.create(job(), ip_hash="ip")
    first = store.claim_next()
    clock.t += 5 * 60
    assert store.requeue_stale(10 * 60) == (0, 0)  # not stale yet
    clock.t += 6 * 60
    assert store.requeue_stale(10 * 60) == (1, 0)
    requeued = store.get(first.id)
    assert requeued.status == "queued" and requeued.worker_id is None
    # The old worker has lost the job.
    assert not store.complete(first.id, first.worker_id, {"key": "x"})

    second = store.claim_next()
    assert second.id == first.id and second.attempts == 2
    clock.t += 11 * 60
    assert store.requeue_stale(10 * 60) == (0, 1)
    gone = store.get(first.id)
    assert gone.status == "failed" and gone.error == STALE_ERROR


def test_counts_and_route_lookups(store, clock):
    a = store.create(job("a"), ip_hash="ip1")
    clock.t += 3600
    store.create(job("b", lon=147.34), ip_hash="ip1")
    store.create(job("c", lon=147.35), ip_hash="ip2")
    assert store.count_queued() == 3
    assert store.count_recent_for_ip("ip1") == 2
    clock.t += 23.5 * 3600  # the first job is now more than a day old
    assert store.count_recent_for_ip("ip1") == 1

    h = route_hash(job("anything"))
    assert store.find_active_by_route_hash(h).id == a.id
    assert store.find_done_by_route_hash(h) is None
    rec = store.claim_next()
    assert rec.id == a.id
    store.complete(rec.id, rec.worker_id, {"key": "k"})
    assert store.find_done_by_route_hash(h).id == a.id
    assert store.find_active_by_route_hash(h) is None


def test_heartbeats_carry_the_stage_and_a_new_claim_clears_it(store, clock):
    store.create(job(), ip_hash="h")
    first = store.claim_next()
    assert store.heartbeat(first.id, first.worker_id, "mesh") and store.get(first.id).stage == "mesh"
    assert store.heartbeat(first.id, first.worker_id) and store.get(first.id).stage == "mesh"  # unchanged
    clock.t += 3600
    assert store.requeue_stale(60) == (1, 0) and store.get(first.id).stage is None
    second = store.claim_next()
    assert second.stage is None and not store.heartbeat(first.id, first.worker_id, "track")


def test_workers_are_remembered_when_they_call(store, clock):
    assert store.worker_last_seen() is None
    store.worker_seen()
    clock.t += 10
    assert store.worker_last_seen() == clock.t - 10
    store.worker_seen()
    assert store.worker_last_seen() == clock.t


def test_a_database_from_before_stage_reporting_is_upgraded_in_place(tmp_path, clock):
    import sqlite3

    path = tmp_path / "old.sqlite3"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL, job_json TEXT NOT NULL,
            route_hash TEXT NOT NULL, ip_hash TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, worker_id TEXT,
            created_at REAL NOT NULL, started_at REAL, heartbeat_at REAL, finished_at REAL, result_json TEXT,
            error TEXT);
    """)
    con.execute("INSERT INTO jobs (id, status, job_json, route_hash, ip_hash, created_at) "
                "VALUES ('old-job-0123456789', 'queued', ?, 'r', 'h', 1)", (job().model_dump_json(),))
    con.commit()
    con.close()
    store = JobStore(path, clock=clock)
    record = store.claim_next()
    assert record.id == "old-job-0123456789" and record.stage is None
    assert store.heartbeat(record.id, record.worker_id, "route") and store.get(record.id).stage == "route"
    JobStore(path, clock=clock)  # opening it again changes nothing


def test_simultaneous_submissions_cannot_pass_the_limits(tmp_path):
    store = JobStore(tmp_path / "race.sqlite3")

    def race(make_job, per_ip: int) -> list[str]:
        outcomes, barrier = [], threading.Barrier(20)

        def go(i: int) -> None:
            barrier.wait()
            outcomes.append(store.submit(make_job(i), ip_hash="one", max_queued=50, per_ip_per_day=per_ip)[0])

        threads = [threading.Thread(target=go, args=(i,)) for i in range(20)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        return outcomes

    # Twenty different roads at once from one client allowed one a day: exactly one gets in.
    first = race(lambda i: job(f"t{i}", lon=147.33 + i / 10000), per_ip=1)
    assert first.count("created") == 1 and first.count("ip_limit") == 19
    # The same road twenty times at once: one job, and everyone else joins it.
    second = race(lambda i: job(f"s{i}", lon=147.35), per_ip=100)
    assert second.count("created") == 1 and second.count("existing") == 19


def test_typical_build_time_is_the_median_of_recent_builds(store, clock):
    assert store.typical_build_s() is None
    for i, minutes in enumerate((2, 3, 10)):
        store.create(job(f"b{i}", lon=147.33 + i / 1000), ip_hash="h")
        claimed = store.claim_next()
        clock.t += minutes * 60
        store.complete(claimed.id, claimed.worker_id, {"key": f"{claimed.id}/x.zip"})
    assert store.typical_build_s() == 180.0


# -- refused routes and the daily limit ---------------------------------------------------------------------------

def _refusals() -> list[str]:
    """Every refusal of the route as drawn that a build raises, in the words the store keeps: `worker.public_error`'s,
    then the web app's `_clean_error`."""
    from mapcreator.pipeline import route_stage
    from mapcreator.providers.osm import graph as osm_graph
    from mapcreator.service.api import _clean_error
    from mapcreator.service.worker import public_error

    RouteError = osm_graph.RouteError
    raised = [
        route_stage.RouteTooShort(route_stage.too_short_message(27.6)),
        route_stage.RouteTooShort(route_stage.too_short_message(129.4)),
        route_stage.RouteTooLong("The route is 71.3 km; the limit is 64 km."),
        route_stage.RouteTurnsBack(route_stage.turns_back_message(4721.4, 5677.1)),
        route_stage.RouteTurnsBack(route_stage.turns_back_message(0.0, 80.0)),
        route_stage.RouteTurnsBack(route_stage.turns_back_message(64.7, 3298.6, point=4, road="Side Street",
                                                                  side_street=True)),
        route_stage.RouteTurnsBack(route_stage.turns_back_message(5.0, 3298.6, point=4, side_street=True)),
        route_stage.RouteTurnsBack(route_stage.turns_back_message(812.0, 1200.0, point=1, road="Main Road")),
        route_stage.RouteTurnsBack(route_stage.u_turn_message(950.0)),
        route_stage.RouteTurnsBack(route_stage.alongside_message(1400.0, 900.0)),
        RouteError("no drivable roads in the area"),
        RouteError("waypoint 2 is 210 m from the nearest drivable road"),
        RouteError("no drivable connection from waypoint 1 to 2"),
    ]
    tags = [({"highway": "service", "access": "private", "name": "Long Drive"}, "private"),
            ({"highway": "track", "motor_vehicle": "no"}, "private"),
            ({"highway": "track", "tracktype": "grade5", "name": "Ridge Track"}, "grade"),
            ({"highway": "track", "4wd_only": "yes"}, "4wd"),
            ({"highway": "track"}, "tracks off"),
            ({"highway": "service", "service": "driveway", "name": "Long Drive"}, "service"),
            ({"highway": "service", "service": "emergency_access"}, "service")]
    raised += [RouteError(osm_graph.refusal_message(2, t, reason)) for t, reason in tags]
    return [_clean_error(public_error(e)) for e in raised]


def test_every_route_refusal_is_told_apart_from_other_failures():
    from mapcreator.service.db import is_route_refusal
    from mapcreator.service.worker import INTERNAL_ERROR

    for message in _refusals():
        assert is_route_refusal(message), message
    for message in (INTERNAL_ERROR, STALE_ERROR, "The job was not valid.", None, "", "boom",
                    "There's no elevation data along this road, so it can't be built.",
                    "(147.3000, -42.8000) is outside the supported area: Australia.",
                    "All waypoints must be in the same region.",
                    "Point 2 is outside the supported area. Supported regions: Tasmania, Australia.",
                    "Worker crashed while the route is 3 km; the limit is 64 km.",
                    "Cancelled by the operator: the route turns back on itself."):
        assert not is_route_refusal(message), message


def _submit(store, n: int, per_ip: int = 2) -> str:
    return store.submit(job(f"t{n}", lon=147.30 + n * 0.001), ip_hash="ip", max_queued=50, per_ip_per_day=per_ip)[0]


def _fail_next(store, error: str) -> None:
    rec = store.claim_next()
    assert store.fail(rec.id, rec.worker_id, error)


def test_no_failed_job_counts_towards_the_daily_limit(store):
    from mapcreator.service.worker import INTERNAL_ERROR

    assert _submit(store, 1) == "created"
    _fail_next(store, _refusals()[0])  # the road as drawn
    assert _submit(store, 2) == "created"
    _fail_next(store, INTERNAL_ERROR)  # our own failure (21 Dec 2026: these used to count)
    assert store.count_recent_for_ip("ip") == 0
    assert _submit(store, 3) == "created" and _submit(store, 4) == "created"  # queued: these count
    assert store.count_recent_for_ip("ip") == 2
    assert _submit(store, 5) == "ip_limit"


def test_a_build_that_stopped_responding_doesnt_count_either(store, clock):
    assert _submit(store, 1, per_ip=1) == "created"
    for _ in range(2):
        store.claim_next()
        clock.t += 3600
        store.requeue_stale(60)
    assert store.list_jobs()[0].error == STALE_ERROR
    assert _submit(store, 2, per_ip=1) == "created"


def test_failures_alone_are_held_to_the_backstop(store):
    from mapcreator.service.db import REFUSALS_BACKSTOP
    from mapcreator.service.worker import INTERNAL_ERROR

    for n in range(REFUSALS_BACKSTOP * 2):
        assert _submit(store, n) == "created"
        _fail_next(store, _refusals()[3] if n % 2 else INTERNAL_ERROR)
    assert store.count_recent_for_ip("ip") == 0
    assert _submit(store, 99) == "ip_limit"


def test_the_same_road_sent_again_soon_after_a_refusal_gets_that_refusal_back(store, clock):
    from mapcreator.service.db import REFUSAL_REUSE_S

    refusal = _refusals()[3]
    assert _submit(store, 1) == "created"
    _fail_next(store, refusal)
    first = store.list_jobs()[0]
    outcome, again = store.submit(job("t1", lon=147.30 + 0.001), ip_hash="other", max_queued=50, per_ip_per_day=2)
    assert outcome == "existing" and again.id == first.id and again.error == refusal
    assert store.claim_next() is None  # no new build for the worker
    clock.t += REFUSAL_REUSE_S + 1  # long enough for new road data or a fix: built again
    assert _submit(store, 1) == "created"


def test_a_failed_build_of_the_same_road_is_built_again(store):
    from mapcreator.service.worker import INTERNAL_ERROR

    assert _submit(store, 1) == "created"
    _fail_next(store, INTERNAL_ERROR)  # our failure, not the road's: try again
    assert _submit(store, 1) == "created"
