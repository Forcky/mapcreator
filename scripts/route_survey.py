"""How many plausible roads build, and why the rest don't: a sample of routes across Australia, built as production
builds them.

For development only: it needs a national OSM index (`providers/osm/index.py`) and, to route previews as production
does, a local GraphHopper (`deploy/graphhopper`). It asks the public data services for elevation and the like as any
build does, so keep the sample modest.

    python scripts/route_survey.py sample survey.jsonl --per-area 6 --seed 1
    python scripts/route_survey.py run survey.jsonl results.jsonl --router http://127.0.0.1:8989 --route-only
    python scripts/route_survey.py run survey.jsonl results.jsonl --router http://127.0.0.1:8989 --jobs 4
    python scripts/route_survey.py report results.jsonl

With `--check`, each finished track is also looked over for faults the validator passes (`scripts/check_track.py`), and
`report` ranks those by how many tracks have each.

A router built from an extract cut round the places needs `prepare.min_network_size: 5` in its configuration: far from
town the roads of a cut are a small network of their own, which GraphHopper leaves out as if no road were there.

A sampled route is what a person clicks: points on roads in one of `AREAS`, each a few metres off the road's line, in
five styles: both ends on one named road, from one road to another, with points in between, round a loop to a finish
near the start, and a circuit (`Job.circuit`). Points that shape a route stand on through roads, as a person puts them
there to say which way to go: one in a dead-end street only asks for a way back out of it. They go somewhere near the
way from one end to the other, or round a rough circle for a loop. Which roads join them is never looked at. It's
drawn at random from a seed and never looked at first, so the sample can't be chosen to suit the builder. `run` then
does what the page and the web app do: preview it, refuse what the preview refuses (that person never gets to press
Build), send the previewed line's points as waypoints (`job_waypoints`, the page's `jobWaypoints`) with the preview's
path as the guide, and build in a process of its own. Each outcome is one line of JSON; a run carries on where the
last one stopped.

Outcomes: `built`, `preview_refused`, `refused` (the build's own words to the person: a route or tight-bend refusal),
`failed` (an internal error), `timeout`. A refusal after a good preview, and any `failed`, is what this is looking for.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# (name, state, setting, west, south, east, north)
AREAS = [
    ("Hobart", "tas", "city", 147.27, -42.92, 147.38, -42.83),
    ("Launceston", "tas", "city", 147.10, -41.48, 147.20, -41.40),
    ("Huon Valley", "tas", "rural", 146.90, -43.15, 147.15, -42.95),
    ("Derwent Valley", "tas", "rural", 146.80, -42.80, 147.10, -42.62),
    ("Tasman Peninsula", "tas", "coastal", 147.75, -43.18, 147.95, -42.98),
    ("Queenstown", "tas", "mountain", 145.45, -42.15, 145.75, -42.00),
    ("Oldina and Wynyard", "tas", "forestry", 145.55, -41.12, 145.80, -40.95),
    ("North-east Tasmania", "tas", "forestry", 147.70, -41.35, 148.00, -41.15),
    ("Inner Melbourne", "vic", "city", 144.92, -37.85, 145.02, -37.77),
    ("Melbourne's west", "vic", "suburb", 144.70, -37.82, 144.85, -37.70),
    ("Dandenong Ranges", "vic", "mountain", 145.30, -37.92, 145.50, -37.78),
    ("Great Ocean Road", "vic", "coastal", 143.65, -38.80, 144.05, -38.48),
    ("Great Alpine Road", "vic", "mountain", 146.85, -37.10, 147.30, -36.70),
    ("Ballarat", "vic", "town", 143.78, -37.62, 143.92, -37.52),
    ("Gippsland forests", "vic", "forestry", 146.00, -38.00, 146.35, -37.75),
    ("Hume Freeway", "vic", "motorway", 144.92, -37.55, 145.10, -37.30),
    ("Inner Sydney", "nsw", "city", 151.15, -33.93, 151.28, -33.84),
    ("Western Sydney", "nsw", "suburb", 150.85, -33.85, 151.02, -33.72),
    ("Blue Mountains", "nsw", "mountain", 150.25, -33.78, 150.62, -33.55),
    ("Illawarra", "nsw", "coastal", 150.80, -34.50, 150.98, -34.25),
    ("Snowy Mountains", "nsw", "mountain", 148.30, -36.45, 148.65, -36.20),
    ("Bathurst", "nsw", "town", 149.50, -33.47, 149.62, -33.39),
    ("Coffs hinterland", "nsw", "forestry", 152.85, -30.40, 153.12, -30.18),
    ("Pacific Motorway", "nsw", "motorway", 151.30, -33.45, 151.60, -33.10),
    ("Canberra", "act", "city", 149.05, -35.40, 149.20, -35.23),
    ("Brindabella", "act", "mountain", 148.75, -35.45, 149.00, -35.25),
    ("Inner Brisbane", "qld", "city", 152.98, -27.52, 153.08, -27.42),
    ("Gold Coast hinterland", "qld", "mountain", 153.10, -28.25, 153.35, -28.00),
    ("Sunshine Coast", "qld", "coastal", 152.95, -26.80, 153.13, -26.55),
    ("Toowoomba", "qld", "town", 151.88, -27.62, 152.02, -27.50),
    ("Cairns", "qld", "coastal", 145.60, -17.02, 145.80, -16.80),
    ("Western Queensland", "qld", "outback", 148.60, -26.70, 149.00, -26.45),
    ("Adelaide", "sa", "city", 138.56, -34.97, 138.68, -34.88),
    ("Adelaide Hills", "sa", "mountain", 138.65, -35.05, 138.90, -34.85),
    ("Flinders Ranges", "sa", "outback", 138.40, -31.70, 138.80, -31.30),
    ("Mount Gambier", "sa", "town", 140.70, -37.90, 140.85, -37.78),
    ("Perth", "wa", "city", 115.80, -32.00, 115.92, -31.90),
    ("Perth Hills", "wa", "mountain", 116.00, -32.10, 116.20, -31.88),
    ("Margaret River", "wa", "rural", 115.00, -34.05, 115.20, -33.80),
    ("Bunbury", "wa", "town", 115.60, -33.40, 115.75, -33.28),
    ("Darwin", "nt", "city", 130.83, -12.48, 130.95, -12.36),
    ("Alice Springs", "nt", "outback", 133.75, -23.85, 134.00, -23.60),
]
# The road classes a person is likely to start on, by setting.
MAIN = {"motorway", "trunk", "primary", "secondary", "tertiary"}
MINOR = {"unclassified", "residential"}
CLASSES = {"motorway": {"motorway", "trunk", "primary"}, "city": MAIN | MINOR, "suburb": MAIN | MINOR,
           "town": MAIN | MINOR, "forestry": MAIN | MINOR | {"track"}}
STYLES = (("one_road", 0.4), ("a_to_b", 0.25), ("points", 0.15), ("loop", 0.1), ("circuit", 0.1))
MIN_APART_M, MAX_APART_M = 400.0, 25_000.0
DETOUR = 1.4  # a point in between makes the way no longer than this, as the crow flies
LOOP_RADIUS_M = (300.0, 4000.0)  # of the rough circle a loop's points stand round
LOOP_OFF = 0.35  # and how far off it a point may be, as a share of the radius
LOOP_CLOSE_M = 80.0  # a loop's finish is this near its start
CLICK_M = 6.0  # how far a click lands from the road's line, one standard deviation
SHAPE_SPACING_M = 1000.0  # app.js SHAPE_SPACING_M
LOOP_SPACING_M = 250.0  # app.js LOOP_SPACING_M
MAX_WAYPOINTS = 25
MAX_LENGTH_M = 64_000.0  # `Job.max_length_km`, the page's limit
LOCK_STALE_S = 90 * 60


def metres(a, b) -> float:
    k = math.pi / 180
    return 6_371_000 * math.hypot((b[0] - a[0]) * k * math.cos((a[1] + b[1]) / 2 * k), (b[1] - a[1]) * k)


def _click(rng: random.Random, p) -> list[float]:
    dy = rng.gauss(0, CLICK_M) / 111_195
    dx = rng.gauss(0, CLICK_M) / (111_195 * math.cos(math.radians(p[1])))
    return [round(p[0] + dx, 6), round(p[1] + dy, 6)]


def _between(rng: random.Random, through: list, first, last, count: int) -> list | None:
    """`count` points on through roads between two ends, in order, none far out of the way; None where that fails."""
    straight = metres(first, last)
    found = []
    for _ in range(50 * count):
        p = rng.choice(rng.choice(through))
        if metres(first, p) + metres(p, last) <= DETOUR * straight:
            found.append(p)
            if len(found) == count:
                return sorted(found, key=lambda p: metres(first, p) - metres(p, last))
    return None


def _round(rng: random.Random, through: list, nodes: np.ndarray, count: int) -> list | None:
    """`count` points on through roads round a rough circle, in order, either way round; None where one has no road.
    `nodes`: all of `through`'s points."""
    lon, lat = rng.choice(rng.choice(through))
    low, high = LOOP_RADIUS_M
    radius = low * (high / low) ** rng.random()  # as many small loops as big ones
    k = 111_195 * math.cos(math.radians(lat))
    start, way = rng.uniform(0, 2 * math.pi), rng.choice((-1, 1))
    lon += radius * math.cos(start) / k  # the road picked is on the circle, not its middle
    lat += radius * math.sin(start) / 111_195
    out = []
    for i in range(count):
        a = start + math.pi + way * 2 * math.pi * i / count
        want = np.array([lon + radius * math.cos(a) / k, lat + radius * math.sin(a) / 111_195])
        gap = np.hypot(*((nodes - want) * [k, 111_195]).T)
        p = tuple(nodes[int(np.argmin(gap))].tolist())
        if gap.min() > LOOP_OFF * radius or p in out:
            return None
        out.append(p)
    return out


def sample_area(area, data: dict, count: int, rng: random.Random, only: str | None = None) -> list[dict]:
    """`count` routes in one area, from its roads (Overpass-style JSON)."""
    name, state, setting, w, s, e, n = area
    nodes = {x["id"]: (x["lon"], x["lat"]) for x in data["elements"] if x["type"] == "node"}
    wanted = CLASSES.get(setting, MAIN | MINOR)
    ways, through, by_name = [], [], defaultdict(list)  # `through`: those a point in between stands on
    for x in data["elements"]:
        tags = x.get("tags") or {}
        if x["type"] != "way" or tags.get("highway") not in wanted or tags.get("access") in ("no", "private"):
            continue
        pts = [nodes[i] for i in x["nodes"] if i in nodes and w <= nodes[i][0] <= e and s <= nodes[i][1] <= n]
        if len(pts) < 2:
            continue
        ways.append(pts)
        if tags["highway"] in MAIN:
            through.append(pts)
        if tags.get("name"):
            by_name[tags["name"]].extend(pts)
    through_nodes = np.array([p for pts in through for p in pts]).reshape(-1, 2)
    names = sorted(k for k, pts in by_name.items() if len(pts) >= 4)
    out: list[dict] = []
    tries = 0
    while ways and len(out) < count and tries < count * 200:
        tries += 1
        style = only or rng.choices([k for k, _ in STYLES], [v for _, v in STYLES])[0]
        if style == "one_road":
            if not names:
                continue
            pts = by_name[rng.choice(names)]
            points = [rng.choice(pts), rng.choice(pts)]
        else:
            if style == "a_to_b":
                points = [rng.choice(rng.choice(ways)) for _ in range(2)]
            elif not through:
                continue
            elif style == "points":  # its ends anywhere, and what's between them in order along the way
                first, last = (rng.choice(rng.choice(ways)) for _ in range(2))
                between = _between(rng, through, first, last, rng.randint(1, 3))
                if between is None:
                    continue
                points = [first, *between, last]
            else:
                points = _round(rng, through, through_nodes, rng.randint(3, 6))
                if points is None:
                    continue
            if style == "circuit":
                points.append(points[0])
            if style == "loop":  # back to a point on the start's road or one near it
                near = [p for way in ways for p in way if 0 < metres(p, points[0]) < LOOP_CLOSE_M]
                if not near:
                    continue
                points.append(rng.choice(near))
        legs = [metres(a, b) for a, b in zip(points, points[1:])]
        # A loop's last point is beside its first on purpose.
        shortest = min(legs[:-1] if style == "loop" else legs)
        if shortest < MIN_APART_M / len(legs) or not MIN_APART_M <= sum(legs) <= MAX_APART_M:
            continue
        clicks = [_click(rng, p) for p in points]
        if style == "circuit":
            clicks[-1] = clicks[0]  # the page sends its first point again
        out.append({"id": f"{name.lower().replace(' ', '_')[:20]}_{len(out):02d}".replace("'", ""), "area": name,
                    "state": state, "setting": setting, "style": style, "points": clicks})
    return out


def job_waypoints(points: list, line: list, circuit: bool = False) -> list:
    """The page's `jobWaypoints` (service/static/app.js): the ends, and points along the previewed line."""
    cum = [0.0]
    for a, b in zip(line, line[1:]):
        cum.append(cum[-1] + metres(a, b))
    count = min(MAX_WAYPOINTS - 2, int(cum[-1] // (LOOP_SPACING_M if circuit else SHAPE_SPACING_M)))
    if count < (2 if circuit else 1) or len(line) < 2:
        return points
    out, j = [points[0]], 1
    for k in range(1, count + 1):
        target = cum[-1] * k / (count + 1)
        while j < len(line) - 1 and cum[j] < target:
            j += 1
        f = (target - cum[j - 1]) / ((cum[j] - cum[j - 1]) or 1.0)
        a, b = line[j - 1], line[j]
        out.append([round(a[0] + (b[0] - a[0]) * f, 6), round(a[1] + (b[1] - a[1]) * f, 6)])
    return out + [points[-1]]


def prepare(rec: dict, router) -> tuple[dict | None, dict]:
    """The job the web app would queue for a sampled route, or None and why the page wouldn't send it."""
    from pydantic import ValidationError

    from mapcreator.job import Job, Waypoint
    from mapcreator.service import routing

    def wps(points):
        return [Waypoint(lon=p[0], lat=p[1]) for p in points]

    circuit = rec["style"] == "circuit"

    def ask(points):
        try:
            preview = router.preview(wps(points), circuit=circuit)
        except routing.RouterUnavailable:
            raise
        except (routing.RoutingError, routing.OutOfArea) as e:
            return None, {"outcome": "preview_refused", "kind": type(e).__name__, "message": str(e)}
        for kind in ("too_short", "turns_back"):
            if kind in preview:
                return None, {"outcome": "preview_refused", "kind": kind, "message": preview[kind]["message"]}
        info = {"preview_m": preview["length_m"]}
        if preview["length_m"] > MAX_LENGTH_M:  # the page says so and holds Build
            return None, {"outcome": "preview_refused", "kind": "too_long", "message": f"{preview['length_m']:.0f} m"}
        if "eased" in preview:
            info["eased"] = preview["eased"]
        return preview, info

    def through(preview, points):
        return [[w["lon"], w["lat"]] for w in preview["waypoints"]] if "waypoints" in preview else points

    preview, info = ask(rec["points"])
    if preview is None:
        return None, info
    points = job_waypoints(through(preview, rec["points"]), preview["coordinates"], circuit)
    # The web app guides the build along the preview it showed (`api.ShownRoutes`), or previews the job's own waypoints
    # again where they aren't on it, and refuses the job there if that turns back.
    again = preview
    if points != through(preview, rec["points"]) and not routing.on_preview(preview, wps(points)):
        again, info2 = ask(points)
        if again is None:
            return None, {**info, **info2, "outcome": "submit_refused"}
        points = through(again, points)
    points = [[w.lon, w.lat] for w in routing.line_ends(again, wps(points))]
    try:
        job = Job(track_id=re.sub(r"[^a-z0-9_]", "_", f"survey_{rec['id']}")[:32], waypoints=wps(points),
                  guide=routing.guide(again, wps(points)), circuit=circuit)
    except ValidationError as e:
        return None, {**info, "outcome": "submit_refused", "kind": "invalid_job", "message": str(e.errors()[0]["msg"])}
    return json.loads(job.model_dump_json()), info


def build_one(job_file: Path, result_file: Path, route_only: bool, checked: bool = False) -> None:
    """One build, in this process: what the worker would report, written to `result_file`."""
    import logging

    from mapcreator.job import load_job
    from mapcreator.service import worker

    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    stage, began = ["start"], []

    def on_stage(name):
        stage[0] = name
        began.append((name, time.monotonic()))

    job = load_job(job_file)
    try:
        if route_only:
            from dataclasses import replace

            from mapcreator import config
            from mapcreator.pipeline import route_stage
            from mapcreator.pipeline.workdir import WorkDir

            stage[0] = "route"
            settings = replace(config.load(), work_dir=job_file.parent)
            length = route_stage.run(job, settings, WorkDir.for_job(job_file.parent, job))["length_m"]
        else:
            out = worker.run_pipeline(job, job_file.parent, on_stage)
            length = out.summary["length_m"]
        result = {"outcome": "built", "length_m": length}
        if checked and not route_only:
            import check_track  # beside this script

            stage[0] = "check"
            began.append(("check", time.monotonic()))
            try:
                result["faults"] = check_track.check(next(job_file.parent.glob("*/05_track")).parent)
            except Exception as e:  # noqa: BLE001 - extra data: the track is built all the same
                result["faults"] = {"check failed": [f"{type(e).__name__}: {str(e)[:300]}"]}
    except Exception as e:  # noqa: BLE001 - every failure is what this is here to count
        code, detail = worker.failure_detail(e)
        shown = worker.public_error(e) != worker.INTERNAL_ERROR
        result = {"outcome": "refused" if shown else "failed", "stage": stage[0],
                  "kind": (detail or {}).get("kind") or code or type(e).__name__, "message": str(e)[:2000],
                  "detail": detail, "traceback": None if shown else traceback.format_exc()[-3000:]}
    began.append(("end", time.monotonic()))
    result["stage_s"] = {n: round(b[1] - t, 1) for (n, t), b in zip(began, began[1:])}
    result_file.write_text(json.dumps(result), encoding="utf-8")


def _locked(path: Path | None) -> bool:
    """Whether someone else holds the machine (`--pause-while`): the file is there and not stale."""
    try:
        return path is not None and time.time() - path.stat().st_mtime < LOCK_STALE_S
    except OSError:
        return False


def _number(path: Path | None) -> float | None:
    """The number in a file that may be changed during a run; None without one."""
    try:
        return None if path is None else float(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _wait(cmd: list[str], log, timeout_s: float, **how) -> tuple[int, float]:
    """Run a build: (exit code, seconds it ran). Time spent suspended for someone else's work doesn't count."""
    child, ran, last = subprocess.Popen(cmd, stdout=log, stderr=log, **how), 0.0, time.monotonic()
    while True:
        try:
            code = child.wait(1.0)
        except subprocess.TimeoutExpired:
            code = None
        now = time.monotonic()
        ran += now - last if now - last < 10 else 0.0
        last = now
        if code is not None:
            return code, ran
        if ran > timeout_s:
            child.kill()
            child.wait()
            raise subprocess.TimeoutExpired(cmd, timeout_s)


def _keep(tmp: Path, rec: dict, keep: Path) -> None:
    """Copy what a build found out about its road to `keep`/<route id>: the route, the profile, and every stage's own
    reports (the gates' places and validation's figures are in those)."""
    route = next(iter(tmp.glob("*/01_route")), None)
    if route is None:
        return
    root, to = route.parent, keep / rec["id"]
    for name in ("01_route", "02_profile"):
        if (root / name).exists():
            shutil.copytree(root / name, to / name, dirs_exist_ok=True)
    for f in root.glob("0*_*/*.json"):
        if f.stat().st_size < 5_000_000 and f.parent.name not in ("01_route", "02_profile"):
            (to / f.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, to / f.parent.name / f.name)


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def run(args) -> None:
    from mapcreator.service import routing

    router = routing.GraphHopperRouter(args.router) if args.router else routing.DevRouter()
    if not args.router:
        print("no --router: previews come from the build's own graph, so they can't disagree with it", file=sys.stderr)
    done = {r["id"] for r in _read(args.results)}
    todo = [r for r in _read(args.sample) if r["id"] not in done and (not args.only or r["id"] in args.only)]
    write = threading.Lock()
    low = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {}

    gate, running = threading.Lock(), [0]

    def may_start() -> bool:
        with gate:
            stop, most = _number(args.stop_file), _number(args.jobs_file)
            if _locked(args.pause_while) or (stop and time.time() > stop) or (most and running[0] >= most):
                return False
            running[0] += 1
            return True

    def one(rec: dict) -> None:
        while not may_start():
            stop = _number(args.stop_file)
            if stop and time.time() > stop:
                return  # left for the next run
            time.sleep(3)
        try:
            build(rec)
        finally:
            with gate:
                running[0] -= 1

    def build(rec: dict) -> None:
        t0 = time.monotonic()
        job, info = prepare(rec, router)
        if job is not None:
            tmp = Path(tempfile.mkdtemp(prefix="survey-", dir=args.scratch))
            try:
                (tmp / "job.json").write_text(json.dumps(job), encoding="utf-8")
                cmd = [sys.executable, __file__, "build-one", str(tmp / "job.json"), str(tmp / "result.json")]
                cmd += [flag for flag, on in (("--route-only", args.route_only), ("--check", args.check)) if on]
                with (tmp / "log.txt").open("w", encoding="utf-8") as log:
                    code, ran = _wait(cmd, log, args.timeout, **low)
                info["ran_s"] = round(ran, 1)
                info |= (json.loads((tmp / "result.json").read_text(encoding="utf-8"))
                         if (tmp / "result.json").exists() else {"outcome": "failed", "kind": f"exit {code}"})
                lines = (tmp / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines()
                info["warnings"] = [x[:400] for x in lines if x.startswith(("WARNING", "ERROR"))][:40]
                info["route_log"] = [x[:600] for x in lines if "route:" in x][:20]
                if info["outcome"] != "built":
                    info["log_tail"] = [x[:600] for x in lines[-40:]]
            except subprocess.TimeoutExpired:
                info["outcome"] = "timeout"
            finally:
                if args.keep:
                    try:
                        _keep(tmp, rec, args.keep)
                    except Exception as e:  # noqa: BLE001 - extra data: never lose a result to it
                        print(f"{rec['id']}: profile not kept: {type(e).__name__} {e}", flush=True)
                shutil.rmtree(tmp, ignore_errors=True)
        info["seconds"] = round(time.monotonic() - t0, 1)
        with write, args.results.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**rec, **info, "job": job}) + "\n")
        print(f"{rec['id']}: {info['outcome']} {info.get('kind', '')} {info['seconds']:.0f} s", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(one, todo))


def report(args) -> None:
    rows = _read(args.results)
    sent = [r for r in rows if r["outcome"] != "preview_refused"]
    built = sum(r["outcome"] == "built" for r in sent)
    print(f"{len(rows)} routes; {len(rows) - len(sent)} refused by the preview; "
          f"{built} of {len(sent)} sent to build were built")
    for key in ("state", "setting", "style"):
        total, good = Counter(r[key] for r in sent), Counter(r[key] for r in sent if r["outcome"] == "built")
        print(f"  by {key}: " + ", ".join(f"{k} {good[k]}/{total[k]}" for k in sorted(total)))
    groups = defaultdict(list)
    for r in rows:
        if r["outcome"] != "built":
            groups[r["outcome"], r.get("kind") or ""].append(r)
    for (outcome, kind), rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print(f"\n{len(rs):4d}  {outcome}: {kind}")
        for r in rs[: args.examples]:
            print(f"        {r['id']} ({r['style']}): {(r.get('message') or '')[:220]}")
    checked = {r["id"]: r["faults"] for r in rows if "faults" in r}
    if checked:
        import check_track

        print(f"\nFaults in {len(checked)} tracks, by how many have each (the worst: how bad @ metres along)")
        for fault, tracks in check_track.ranked(checked):
            worst = ", ".join(f"{t} {bad:g} @{at:g}" for t, bad, at in tracks[: args.examples])
            print(f"{len(tracks):4d}  {fault}: {worst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("out", type=Path)
    p.add_argument("--per-area", type=int, default=6)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--style", choices=[k for k, _ in STYLES], help="only routes of this style")
    p = sub.add_parser("run")
    p.add_argument("sample", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--router", help="GraphHopper's address; without it the build's own graph previews")
    p.add_argument("--route-only", action="store_true", help="stop after the route stage: quick, for a big sample")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--only", nargs="*", help="just these route ids")
    p.add_argument("--scratch", type=Path, help="where builds work (they're removed after)")
    p.add_argument("--pause-while", type=Path, help="start no build while this file exists (and is under 90 min old)")
    p.add_argument("--jobs-file", type=Path, help="a file with how many builds may run at once, read before each")
    p.add_argument("--stop-file", type=Path, help="a file with a time (epoch seconds) after which no build starts")
    p.add_argument("--keep", type=Path, help="copy each build's route, profile and reports to this folder")
    p.add_argument("--check", action="store_true", help="look each finished track over for faults (check_track.py)")
    p = sub.add_parser("build-one")
    p.add_argument("job", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--route-only", action="store_true")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("results", type=Path)
    p.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()
    if args.cmd == "sample":
        from mapcreator import config
        from mapcreator.providers.osm import index

        source = config.load().osm_index
        if not source:
            ap.error("set osm_index (MAPCREATOR_OSM_INDEX) to a national index first")
        with args.out.open("w", encoding="utf-8") as f:
            for area in AREAS:
                data = index.query(source, area[3:])
                if area[2] == "forestry":
                    data = {"elements": data["elements"] + index.tracks(source, area[3:])[0]["elements"]}
                # Its own seed, so adding an area leaves the others' routes as they were.
                rows = sample_area(area, data, args.per_area, random.Random(f"{args.seed}:{area[0]}"), args.style)
                f.writelines(json.dumps(r) + "\n" for r in rows)
                print(f"{area[0]}: {len(rows)}")
    elif args.cmd == "run":
        run(args)
    elif args.cmd == "build-one":
        build_one(args.job, args.result, args.route_only, args.check)
    else:
        report(args)


if __name__ == "__main__":
    main()
