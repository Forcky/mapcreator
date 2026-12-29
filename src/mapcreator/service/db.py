"""SQLite job store: the queue between the public web front end and the build workers.

One small table, because the queue is small: tens of jobs, built one or two
at a time by workers that poll over HTTPS. SQLite in WAL mode lets the web
process answer status polls while a claim is being written, and every change
that must be atomic (claiming, requeueing) runs inside `BEGIN IMMEDIATE`, so
two workers can never take the same job.

The worker also reports which build stage it's on with each heartbeat, and
any authenticated worker request records when a worker was last heard from,
so the page can say whether jobs are being built at all.

Each claim gets a fresh random `worker_id`. A worker must present it to
heartbeat, complete or fail the job, so a worker that went quiet and had its
job handed to someone else can't overwrite the new attempt's result.

A job that failed doesn't count towards the per-client daily limit, whether
the build refused the route as it was drawn (`is_route_refusal`; the page lets
people build when its preview can't check the route, and promises that) or the
build failed on our side: only tracks built, or being built, count.

A second table holds the faults people report on finished tracks (`reports`).
Code from before it leaves it alone, so going back a release loses nothing.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import time
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from mapcreator.job import Job
from mapcreator.service import refusals, reports

STATUSES = ("queued", "running", "done", "failed")
# A job is tried this many times before a silent worker gets it marked failed.
MAX_ATTEMPTS = 2
STALE_ERROR = "The build stopped responding and was abandoned."
# Failed jobs don't count towards the per-client daily limit (21 Dec 2026: before, the build's own failures did, and
# a person who'd had five of ours was turned away), but each still takes a worker. So that a script can't send them
# without end, a client with this many times the limit in jobs in the last day, failed ones included, is held to the
# limit too.
REFUSALS_BACKSTOP = 5  # 50 jobs a day at the default limit of 10 (raised from 2 on 21 Dec 2026)
# The same road sent again this soon after the build refused it as drawn (`is_route_refusal`) gets that refusal back
# at once, as the existing job, instead of a new build that would refuse it again: on 21 Dec 2026 one road was sent
# five times in three minutes, each refused with the same words. After this long it's built again, so a change to the
# road data or the code can be tried.
REFUSAL_REUSE_S = 3600.0

# The route stage's refusals of the route as it was drawn are told apart by their fixed words (`refusals.kind_of`):
# the store keeps only a failed job's message, and the web app doesn't import the pipeline, so tests check the
# patterns against the real messages. They decide which failed job is handed back to the same road sent again
# (REFUSAL_REUSE_S); no failed job counts towards the daily limit. A refusal whose words change, or a new one not
# listed there, is simply built again.


def is_route_refusal(error: str | None) -> bool:
    """Whether a failed job's message is the build refusing the route as drawn (`_ROUTE_REFUSALS`)."""
    return refusals.kind_of(error) in refusals.ROUTE_KINDS


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
    job_json TEXT NOT NULL,
    route_hash TEXT NOT NULL,
    ip_hash TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    worker_id TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    heartbeat_at REAL,
    finished_at REAL,
    result_json TEXT,
    error TEXT,
    stage TEXT,
    failure_json TEXT
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS examples (
    job_id TEXT PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY,
    job_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    lon REAL NOT NULL,
    lat REAL NOT NULL,
    along_m REAL,
    build TEXT NOT NULL,
    ip_hash TEXT NOT NULL,
    created_at REAL NOT NULL,
    closed_at REAL
);
CREATE INDEX IF NOT EXISTS reports_created ON reports (created_at);
CREATE INDEX IF NOT EXISTS jobs_status_created ON jobs (status, created_at);
CREATE INDEX IF NOT EXISTS jobs_route_hash ON jobs (route_hash, status);
CREATE INDEX IF NOT EXISTS jobs_ip_created ON jobs (ip_hash, created_at);
"""


def _built_by(row: sqlite3.Row, build: str) -> bool:
    try:
        result = json.loads(row["result_json"] or "{}")
    except ValueError:
        return False
    return isinstance(result, dict) and (result.get("summary") or {}).get("build") == build


def _recent_for_ip(con: sqlite3.Connection, ip_hash: str, since: float) -> tuple[int, int]:
    """(jobs that count towards the daily limit, all jobs) this client has submitted since `since`: every job but a
    failed one counts."""
    rows = con.execute("SELECT status FROM jobs WHERE ip_hash = ? AND created_at >= ?", (ip_hash, since)).fetchall()
    failed = sum(1 for r in rows if r["status"] == "failed")
    return len(rows) - failed, len(rows)


def new_job_id() -> str:
    """A random job id that never starts with "-": one in 64 of token_urlsafe's would, and a command line
    then reads the id as an option (mapcreator-admin show -abc... fails)."""
    while True:
        job_id = secrets.token_urlsafe(16)
        if not job_id.startswith("-"):
            return job_id


# Job fields added later, left out of hashes and stored jobs while they hold their default. Hashes of
# earlier jobs then stay the same (a rebuild keeps its track id), and a worker that predates a field
# (its Job forbids unknown fields) can still build every job that doesn't use it.
LATER_FIELDS = {"allow_tight_bends": False, "junctions": "closed", "kerbs": "auto", "signals": "flashing",
                "spectators": False, "circuit": False, "guide": None, "follow_road": False,
                 "speed_humps": False, "lighter_trees": False, "joined": None, "beamng": False, "season": "summer"}
# Job fields only some workers build, by the name each worker gives them (`worker.BUILDS`): where the answer of the last
# worker to ask is kept (the `meta` table).
WORKER_BUILDS = {"circuit": "circuits", "spectators": "spectators", "speed_humps": "speed_humps",
                 "lighter_trees": "lighter_trees", "joined": "joined_roads", "beamng": "beamng"}
# A job's length limit decides whether the road builds, not what it builds, so it isn't part of the road's
# identity. Hashes carry the 30 km every job had before the limit was raised, so earlier ids stay the same.
HASHED_MAX_LENGTH_KM = 30.0


def job_dict(job: Job) -> dict:
    d = job.model_dump(mode="json")
    for name, default in LATER_FIELDS.items():
        if d.get(name) == default:
            d.pop(name, None)
    return d


def job_json(job: Job) -> str:
    return json.dumps(job_dict(job))


def route_hash(job: Job) -> str:
    """Identity of the road a job builds: the canonical job without its name.

    Two people asking for the same road with the same options get the same
    track, so the second request can reuse the first one's build. Asking for
    a tight bend to be built anyway is a different option, so a different track.
    """
    d = job_dict(job)
    d.pop("track_id", None)
    # The preview's path the build follows (`Job.guide`) is how the road is found, not which road was asked for.
    for road in (d, *d.get("joined", ())):
        road.pop("guide", None)
    d["max_length_km"] = HASHED_MAX_LENGTH_KM
    canonical = json.dumps(d, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def track_hash(job: Job) -> str:
    """The hash a track's id carries: `route_hash`, but the same with lighter trees as without. They're the same road and
    collisions in the same KN5s, so they go by one name, and a server takes players with either."""
    return route_hash(job.model_copy(update={"lighter_trees": False}))


@dataclass(frozen=True)
class JobRecord:
    id: str
    status: str
    job: dict
    route_hash: str
    ip_hash: str
    attempts: int
    worker_id: str | None
    created_at: float
    started_at: float | None
    heartbeat_at: float | None
    finished_at: float | None
    result: dict | None
    error: str | None
    stage: str | None = None
    failure: dict | None = None  # code and detail of a failure the page can act on (a tight bend)

    @classmethod
    def _from_row(cls, row: sqlite3.Row) -> JobRecord:
        return cls(
            id=row["id"], status=row["status"], job=json.loads(row["job_json"]), route_hash=row["route_hash"],
            ip_hash=row["ip_hash"], attempts=row["attempts"], worker_id=row["worker_id"],
            created_at=row["created_at"], started_at=row["started_at"], heartbeat_at=row["heartbeat_at"],
            finished_at=row["finished_at"],
            result=json.loads(row["result_json"]) if row["result_json"] else None, error=row["error"],
            stage=row["stage"],
            failure=json.loads(row["failure_json"]) if row["failure_json"] else None,
        )


class JobStore:
    def __init__(self, path: Path, *, clock: Callable[[], float] = time.time, busy_timeout_s: float = 5.0):
        self.path = Path(path)
        self.clock = clock
        self.busy_timeout_s = busy_timeout_s
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute("PRAGMA journal_mode = WAL")
            con.executescript(SCHEMA)
            # Databases from before stage reporting and failure codes. ADD COLUMN is cheap and keeps every row.
            have = {r["name"] for r in con.execute("PRAGMA table_info(jobs)")}
            for column in ("stage", "failure_json"):
                if column in have:
                    continue
                try:
                    con.execute(f"ALTER TABLE jobs ADD COLUMN {column} TEXT")
                except sqlite3.OperationalError as e:
                    if "duplicate column" not in str(e):
                        raise  # another process added it between our check and the ALTER: fine

    # A connection per call: cheap for SQLite, and safe from FastAPI's thread pool.
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=self.busy_timeout_s, isolation_level=None)
        try:
            con.row_factory = sqlite3.Row
            con.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_s * 1000)}")
            con.execute("PRAGMA synchronous = NORMAL")
            yield con
        finally:
            con.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                yield con
            except BaseException:
                con.execute("ROLLBACK")
                raise
            con.execute("COMMIT")

    def _one(self, sql: str, params: tuple = ()) -> JobRecord | None:
        with self._connect() as con:
            row = con.execute(sql, params).fetchone()
        return JobRecord._from_row(row) if row else None

    def create(self, job: Job, *, ip_hash: str) -> JobRecord:
        job_id = new_job_id()
        with self._connect() as con:
            con.execute(
                "INSERT INTO jobs (id, status, job_json, route_hash, ip_hash, created_at) "
                "VALUES (?, 'queued', ?, ?, ?, ?)",
                (job_id, job_json(job), route_hash(job), ip_hash, self.clock()),
            )
        return self.get(job_id)

    def submit(self, job: Job, *, ip_hash: str, max_queued: int, per_ip_per_day: int,
               build: str | None = None) -> tuple[str, JobRecord | None]:
        """Admit a public job, atomically, so simultaneous submissions can't slip past the limits.

        Returns ("existing", the job already done or under way for the same road, or one the build refused as drawn
        in the last `REFUSAL_REUSE_S`), ("queue_full", None), ("ip_limit", None) or ("created", the new job), checked
        in that order. A job that failed, for any reason, doesn't count towards `per_ip_per_day`, up to
        `REFUSALS_BACKSTOP` times that many jobs in all.

        With `build` (the web app's `buildinfo.version()`), a finished job counts as existing only if that same
        code built it. One built by older code is left alone and the road is built again as a new job, so a fix
        reaches the next person who asks.
        """
        same = route_hash(job)
        with self._transaction() as con:
            row = None
            for done in con.execute("SELECT * FROM jobs WHERE route_hash = ? AND status = 'done' "
                                    "ORDER BY finished_at DESC", (same,)):
                if build is None or _built_by(done, build):
                    row = done
                    break
            row = row or con.execute("SELECT * FROM jobs WHERE route_hash = ? AND status IN ('queued', 'running') "
                                     "ORDER BY created_at LIMIT 1", (same,)).fetchone()
            now = self.clock()
            if row is None:
                for failed in con.execute("SELECT * FROM jobs WHERE route_hash = ? AND status = 'failed' "
                                          "AND finished_at >= ? ORDER BY finished_at DESC",
                                          (same, now - REFUSAL_REUSE_S)):
                    if is_route_refusal(failed["error"]):
                        row = failed
                    break  # only the latest: a later failure of another kind means the refusal no longer stands
            if row is not None:
                return "existing", JobRecord._from_row(row)
            if con.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued'").fetchone()[0] >= max_queued:
                return "queue_full", None
            counted, total = _recent_for_ip(con, ip_hash, now - 86400.0)
            if counted >= per_ip_per_day or total >= REFUSALS_BACKSTOP * per_ip_per_day:
                return "ip_limit", None
            job_id = new_job_id()
            con.execute("INSERT INTO jobs (id, status, job_json, route_hash, ip_hash, created_at) "
                        "VALUES (?, 'queued', ?, ?, ?, ?)", (job_id, job_json(job), same, ip_hash, now))
            created = con.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return "created", JobRecord._from_row(created)

    def get(self, job_id: str) -> JobRecord | None:
        return self._one("SELECT * FROM jobs WHERE id = ?", (job_id,))

    def claim_next(self, *, builds: Collection[str] = tuple(WORKER_BUILDS)) -> JobRecord | None:
        """Hand the oldest queued job to a worker, under a new `worker_id`. `builds`: which of
        `WORKER_BUILDS` this worker builds; jobs asking for the others stay in the queue."""
        only = "".join(f"AND COALESCE(json_extract(job_json, '$.{name}'), 0) = 0 "
                       for name in WORKER_BUILDS if name not in builds)
        with self._transaction() as con:
            row = con.execute(
                f"SELECT id FROM jobs WHERE status = 'queued' {only}ORDER BY created_at, rowid LIMIT 1").fetchone()
            if row is None:
                return None
            now = self.clock()
            con.execute(
                "UPDATE jobs SET status = 'running', worker_id = ?, attempts = attempts + 1, started_at = ?, "
                "heartbeat_at = ?, stage = NULL WHERE id = ?",
                (secrets.token_urlsafe(16), now, now, row["id"]),
            )
            claimed = con.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()
        return JobRecord._from_row(claimed)

    def _update_running(self, job_id: str, worker_id: str, sets: str, params: tuple) -> bool:
        with self._connect() as con:
            cur = con.execute(
                f"UPDATE jobs SET {sets} WHERE id = ? AND status = 'running' AND worker_id = ?",
                (*params, job_id, worker_id),
            )
        return cur.rowcount == 1

    def heartbeat(self, job_id: str, worker_id: str, stage: str | None = None) -> bool:
        """False when this worker no longer holds the job (it was requeued, or finished)."""
        if stage is None:
            return self._update_running(job_id, worker_id, "heartbeat_at = ?", (self.clock(),))
        return self._update_running(job_id, worker_id, "heartbeat_at = ?, stage = ?", (self.clock(), stage))

    def complete(self, job_id: str, worker_id: str, result: dict) -> bool:
        now = self.clock()
        return self._update_running(job_id, worker_id,
                                    "status = 'done', heartbeat_at = ?, finished_at = ?, result_json = ?, stage = NULL",
                                    (now, now, json.dumps(result)))

    def fail(self, job_id: str, worker_id: str, error: str, failure: dict | None = None) -> bool:
        now = self.clock()
        return self._update_running(
            job_id, worker_id,
            "status = 'failed', heartbeat_at = ?, finished_at = ?, error = ?, stage = NULL, failure_json = ?",
            (now, now, error, json.dumps(failure) if failure else None))

    def requeue_stale(self, stale_after_s: float, *, max_attempts: int = MAX_ATTEMPTS) -> tuple[int, int]:
        """Take running jobs back from workers that stopped heartbeating.

        A job goes back in the queue if it has attempts left, and is failed
        otherwise, so a road that reliably kills workers can't take them all
        down one after another. Returns (requeued, failed).
        """
        now = self.clock()
        cutoff = now - stale_after_s
        with self._transaction() as con:
            failed = con.execute(
                "UPDATE jobs SET status = 'failed', worker_id = NULL, finished_at = ?, error = ?, stage = NULL "
                "WHERE status = 'running' AND heartbeat_at < ? AND attempts >= ?",
                (now, STALE_ERROR, cutoff, max_attempts),
            ).rowcount
            requeued = con.execute(
                "UPDATE jobs SET status = 'queued', worker_id = NULL, started_at = NULL, heartbeat_at = NULL, "
                "stage = NULL "
                "WHERE status = 'running' AND heartbeat_at < ?",
                (cutoff,),
            ).rowcount
        return requeued, failed

    def prune(self, keep_s: float, ip_hash_s: float) -> list[dict]:
        """Forget old work. Returns the results of deleted jobs so their downloads can go too.

        Finished jobs (done or failed) older than `keep_s` are deleted. Every
        job's client-IP hash is blanked once it's older than `ip_hash_s`: it's
        only kept for the daily per-IP limit, so it shouldn't outlive that. The
        same goes for the reports' hashes. A report loses its link to a job
        that's gone, and goes itself after `reports.KEEP_S`.
        """
        now = self.clock()
        with self._transaction() as con:
            old = con.execute(
                "SELECT result_json FROM jobs WHERE status IN ('done', 'failed') AND finished_at < ?",
                (now - keep_s,),
            ).fetchall()
            con.execute("DELETE FROM jobs WHERE status IN ('done', 'failed') AND finished_at < ?", (now - keep_s,))
            con.execute("DELETE FROM examples WHERE job_id NOT IN (SELECT id FROM jobs)")
            con.execute("UPDATE jobs SET ip_hash = '' WHERE ip_hash != '' AND created_at < ?", (now - ip_hash_s,))
            con.execute("DELETE FROM reports WHERE created_at < ?", (now - reports.KEEP_S,))
            con.execute("UPDATE reports SET ip_hash = '' WHERE ip_hash != '' AND created_at < ?", (now - ip_hash_s,))
            con.execute("UPDATE reports SET job_id = '' WHERE job_id != '' AND job_id NOT IN (SELECT id FROM jobs)")
        return [json.loads(r["result_json"]) for r in old if r["result_json"]]

    # ----- the ready-made tracks (`example_tracks`) -----

    def queue_due_example(self, jobs: Mapping[str, Job], *, rebuild_s: float, retry_s: float,
                          builds: Collection[str]) -> JobRecord | None:
        """Queue the ready-made track most in need of a build, if nobody is waiting for one of their own.

        `jobs`: each track's job, by name. One is due when it has no good build of that job from the last `rebuild_s`
        and wasn't tried in the last `retry_s`. One at a time, so a person who asks meanwhile waits for one at most.
        `builds`: what the worker asking can build, as for `claim_next`."""
        now = self.clock()
        with self._transaction() as con:
            if con.execute("SELECT 1 FROM jobs WHERE status = 'queued' LIMIT 1").fetchone():
                return None
            due = []
            for name, job in jobs.items():
                if any(getattr(job, need) and need not in builds for need in WORKER_BUILDS):
                    continue
                rows = con.execute(
                    "SELECT j.status, j.created_at, j.finished_at FROM examples e JOIN jobs j ON j.id = e.job_id "
                    "WHERE e.name = ? AND j.route_hash = ?", (name, route_hash(job))).fetchall()
                if any(r["status"] == "running" for r in rows):
                    return None
                good = max((r["finished_at"] for r in rows if r["status"] == "done"), default=0.0)
                tried = max((r["created_at"] for r in rows), default=0.0)
                if now - good >= rebuild_s and now - tried >= retry_s:
                    due.append((good, tried, name))
            if not due:
                return None
            name = min(due, key=lambda d: d[:2])[2]  # the list's own order between equals
            job_id = new_job_id()
            con.execute("INSERT INTO jobs (id, status, job_json, route_hash, ip_hash, created_at) "
                        "VALUES (?, 'queued', ?, ?, '', ?)", (job_id, job_json(jobs[name]), route_hash(jobs[name]), now))
            con.execute("INSERT INTO examples (job_id, name) VALUES (?, ?)", (job_id, name))
        return self.get(job_id)

    def good_examples(self) -> dict[str, JobRecord]:
        """Each ready-made track's newest build that succeeded."""
        with self._connect() as con:
            rows = con.execute("SELECT e.name AS example, j.* FROM examples e JOIN jobs j ON j.id = e.job_id "
                               "WHERE j.status = 'done' ORDER BY j.finished_at").fetchall()
        return {r["example"]: JobRecord._from_row(r) for r in rows}

    def example_name(self, job_id: str) -> str | None:
        with self._connect() as con:
            row = con.execute("SELECT name FROM examples WHERE job_id = ?", (job_id,)).fetchone()
        return row["name"] if row else None

    # ----- faults people report (`reports`) -----

    def add_report(self, record: JobRecord, *, kind: str, lon: float, lat: float, along_m: float | None,
                   ip_hash: str) -> str:
        """Store a fault on a finished track, atomically, so simultaneous ones can't slip past the limits.

        Returns "created", "existing" (this visitor has just reported the same thing there), "ip_limit" (they've sent
        `reports.PER_CLIENT_PER_DAY` in a day) or "full" (everyone together has sent `reports.PER_DAY`)."""
        now = self.clock()
        build = str(((record.result or {}).get("summary") or {}).get("build") or "")[:64]
        with self._transaction() as con:
            today = con.execute("SELECT job_id, kind, lon, lat, ip_hash FROM reports WHERE created_at >= ?",
                                (now - 86400.0,)).fetchall()
            mine = [r for r in today if r["ip_hash"] == ip_hash]
            if any(r["job_id"] == record.id and r["kind"] == kind
                   and reports.metres_between(r["lon"], r["lat"], lon, lat) <= reports.SAME_SPOT_M for r in mine):
                return "existing"
            if len(mine) >= reports.PER_CLIENT_PER_DAY:
                return "ip_limit"
            if len(today) >= reports.PER_DAY:
                return "full"
            con.execute("INSERT INTO reports (job_id, kind, lon, lat, along_m, build, ip_hash, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (record.id, kind, round(lon, 6), round(lat, 6), along_m, build, ip_hash, now))
        return "created"

    def list_reports(self, *, closed: bool = False, limit: int = reports.LISTED) -> list[dict]:
        """Newest first: the ones still to look at, or the ones marked done. No client data. The road's title and
        whether it's a ready-made track come from the job, while there is one."""
        with self._connect() as con:
            rows = con.execute(
                "SELECT r.*, j.result_json, j.status, e.name AS example FROM reports r "
                "LEFT JOIN jobs j ON j.id = r.job_id LEFT JOIN examples e ON e.job_id = r.job_id "
                f"WHERE r.closed_at IS {'NOT ' if closed else ''}NULL ORDER BY r.created_at DESC, r.id DESC LIMIT ?",
                (limit,)).fetchall()
        out = []
        for r in rows:
            summary = (json.loads(r["result_json"]) if r["result_json"] else {}).get("summary") or {}
            out.append({"id": r["id"], "kind": r["kind"], "lon": r["lon"], "lat": r["lat"], "along_m": r["along_m"],
                        "build": r["build"], "created_at": r["created_at"], "closed_at": r["closed_at"],
                        "job_id": r["job_id"] if r["status"] == "done" else None, "road": summary.get("title"),
                        "ready_made": r["example"] is not None})
        return out

    def close_report(self, report_id: int, closed: bool) -> bool:
        """Mark a report as done, or put it back. False if there's no such report."""
        with self._connect() as con:
            cur = con.execute("UPDATE reports SET closed_at = ? WHERE id = ?",
                              (self.clock() if closed else None, report_id))
        return cur.rowcount == 1

    def report_counts(self) -> dict:
        """How many reports came in the last week, of which kinds (the most first), and how many are still to look at."""
        with self._connect() as con:
            rows = con.execute("SELECT kind, COUNT(*) AS n FROM reports WHERE created_at >= ? GROUP BY kind "
                               "ORDER BY n DESC, kind", (self.clock() - reports.WEEK_S,)).fetchall()
            waiting = con.execute("SELECT COUNT(*) FROM reports WHERE closed_at IS NULL").fetchone()[0]
        return {"new": sum(r["n"] for r in rows), "open": waiting, "kinds": {r["kind"]: r["n"] for r in rows}}

    def report_week_due(self) -> bool:
        """Whether it's a week since this last said so (or it never has): time for the weekly line in the log."""
        now = self.clock()
        with self._transaction() as con:
            row = con.execute("SELECT value FROM meta WHERE key = 'reports_week'").fetchone()
            last = row["value"] if row else None
            if last is not None and now - last < reports.WEEK_S:
                return False
            # From the last one, not from now, so the line keeps its day of the week.
            at = last + reports.WEEK_S if last is not None and now - last < 2 * reports.WEEK_S else now
            con.execute("INSERT INTO meta (key, value) VALUES ('reports_week', ?) "
                        "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (at,))
        return True

    # ----- operator commands (mapcreator-admin) -----

    def list_jobs(self, status: str | None = None, limit: int = 50) -> list[JobRecord]:
        """Newest first."""
        if status is not None and status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        where, params = ("WHERE status = ?", (status,)) if status else ("", ())
        with self._connect() as con:
            rows = con.execute(f"SELECT * FROM jobs {where} ORDER BY created_at DESC, rowid DESC LIMIT ?",
                               (*params, limit)).fetchall()
        return [JobRecord._from_row(r) for r in rows]

    def counts(self) -> dict[str, int]:
        with self._connect() as con:
            rows = con.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
        return {s: 0 for s in STATUSES} | {r["status"]: r["n"] for r in rows}

    def requeue(self, job_id: str, *, done_too: bool = False) -> bool:
        """Put a failed or running job back in the queue with its attempts reset. A running job's worker
        loses it (its next heartbeat gets 409).

        With `done_too`, a finished job is built again in place, for a fix that changes what the build makes:
        the same id and download address. Its result stays until the new build replaces it, so if the rebuild
        fails, retention still knows which download to delete.
        """
        statuses = ("failed", "running", "done") if done_too else ("failed", "running")
        with self._connect() as con:
            cur = con.execute(
                "UPDATE jobs SET status = 'queued', worker_id = NULL, attempts = 0, started_at = NULL, "
                "heartbeat_at = NULL, finished_at = NULL, error = NULL, stage = NULL, failure_json = NULL "
                f"WHERE id = ? AND status IN ({', '.join('?' * len(statuses))})", (job_id, *statuses))
        return cur.rowcount == 1

    def cancel(self, job_id: str, reason: str) -> bool:
        """Fail a queued or running job by hand, with a reason the page shows."""
        with self._connect() as con:
            cur = con.execute(
                "UPDATE jobs SET status = 'failed', worker_id = NULL, finished_at = ?, error = ?, stage = NULL "
                "WHERE id = ? AND status IN ('queued', 'running')", (self.clock(), reason, job_id))
        return cur.rowcount == 1

    def delete(self, job_id: str) -> dict | None:
        """Forget a job. Returns its result (so its download can be removed), or None if there was no job."""
        with self._transaction() as con:
            row = con.execute("SELECT result_json FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            con.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        return json.loads(row["result_json"]) if row["result_json"] else {}

    def worker_seen(self) -> None:
        """Record that a worker just made an authenticated request."""
        with self._connect() as con:
            con.execute("INSERT INTO meta (key, value) VALUES ('worker_seen', ?) "
                        "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (self.clock(),))

    def set_builds(self, builds: Collection[str]) -> None:
        """Record which of `WORKER_BUILDS` the worker that last asked for a job builds."""
        with self._connect() as con:
            con.executemany("INSERT INTO meta (key, value) VALUES (?, ?) "
                            "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                            [(key, float(name in builds)) for name, key in WORKER_BUILDS.items()])

    def builds(self, name: str) -> bool:
        """Whether the worker that last asked for a job builds `name` (one of `WORKER_BUILDS`)."""
        with self._connect() as con:
            row = con.execute("SELECT value FROM meta WHERE key = ?", (WORKER_BUILDS[name],)).fetchone()
        return bool(row and row["value"])

    def worker_last_seen(self) -> float | None:
        with self._connect() as con:
            row = con.execute("SELECT value FROM meta WHERE key = 'worker_seen'").fetchone()
        return row["value"] if row else None

    def typical_build_s(self, recent: int = 20) -> float | None:
        """Median build time of the most recent finished builds, or None before there are any."""
        with self._connect() as con:
            rows = con.execute(
                "SELECT finished_at - started_at AS took FROM jobs WHERE status = 'done' AND started_at IS NOT NULL "
                "ORDER BY finished_at DESC LIMIT ?", (recent,)).fetchall()
        took = sorted(r["took"] for r in rows if r["took"] is not None and r["took"] >= 0)
        return took[len(took) // 2] if took else None

    def count_queued(self) -> int:
        with self._connect() as con:
            return con.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued'").fetchone()[0]

    def queue_position(self, record: JobRecord) -> int | None:
        """1 for the next job a worker will take; None if the job isn't queued."""
        if record.status != "queued":
            return None
        with self._connect() as con:
            ahead = con.execute(
                "SELECT COUNT(*) FROM jobs WHERE status = 'queued' AND created_at < ?", (record.created_at,)
            ).fetchone()[0]
        return ahead + 1

    def count_recent_for_ip(self, ip_hash: str, *, window_s: float = 86400.0) -> int:
        """The client's jobs in the window that count towards the daily limit: failed ones don't."""
        with self._connect() as con:
            return _recent_for_ip(con, ip_hash, self.clock() - window_s)[0]

    def find_done_by_route_hash(self, route_hash: str) -> JobRecord | None:
        return self._one(
            "SELECT * FROM jobs WHERE route_hash = ? AND status = 'done' ORDER BY finished_at DESC LIMIT 1",
            (route_hash,),
        )

    def find_active_by_route_hash(self, route_hash: str) -> JobRecord | None:
        """A queued or running job for the same road, so a repeat request joins it."""
        return self._one(
            "SELECT * FROM jobs WHERE route_hash = ? AND status IN ('queued', 'running') "
            "ORDER BY created_at LIMIT 1",
            (route_hash,),
        )
