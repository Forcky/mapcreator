"""What the on-screen app tells a driver about the road: its name and number, its speed limit, its school zones and its
fixed speed cameras (docs/ac-format.md, "Road names on screen").

The track carries it as one small file, `road_guide.json`. The game reads nothing of it, and neither does a server that
compares its players' files: only the app does (`app/MapCreatorRoads`), which a player installs once if they want it.

- **Names and numbers** are the route's own ways'. A short stretch with no name (a roundabout, a slip lane) is still the
  road before it, and one of a few metres inside a road, where it crosses another's carriageways, is that road.
- **Limits** are the ones the speed signs beside the road are made from (`core.speed_zones`), each way.
- **Cameras** are those the map puts on or beside this road (`cameras`): within NEAR_M of its middle, and either no nearer
  another road or nearest a road of the same name, which is this one's other carriageway. Each holds for the traffic both ways. The map gives 42 in 100 of Australia's a direction, but of 362 whose
  watched way is mapped as well (14 Dec 2026), 78 in 100 point along the traffic and 21 against it, so a direction doesn't
  say which way is watched. A warning too many was chosen over one missed.
- **Split times** (`splits`) are places between a run's start gate and its finish, each way, where the app takes the time and
  sets it against the driver's best run. Nothing stands there. The game has none of its own on a road with two ends.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely

from mapcreator.core import combined, school_zones
from mapcreator.core.distance_signs import NUMBER

FILE = "road_guide.json"  # in the track
FORMAT_VERSION = 1
BRITISH = re.compile(r"[AB]\d{4}|A\d{1,3}\(M\)")  # a longer number than a green sign of ours has room for, or a motorway's

HOLD_M = 150.0  # a stretch with neither name nor number, up to this long, is still the road before it
SLIVER_M = 40.0  # a stretch this short inside a road is that road
NEAR_M = 20.0  # a camera this near the road's middle is on it: 99 in 100 of Australia's are within 13 m of a road, but one
# beside six lanes stands 15 m from their middle
SLACK_M = 2.0  # two roads this alike in how near they are to a camera are as near
SAME_M = 60.0  # cameras this near each other, at one intersection, are one
STRAY_M = 0.5  # how far the line given may stray from the road's middle
LONGEST_M = 200.0  # and how far apart its points may be: heights change between them
SPLIT_EVERY_M = 3000.0  # about how far apart the split times are: some two minutes' driving on a hilly road
SPLIT_PARTS = 4, 12  # the parts they cut a run into: quarters on all but a long road, and no more than a driver can follow
SPLIT_LEAST_M = 300.0  # and no part shorter than this


@dataclass(frozen=True)
class Camera:
    """A fixed speed camera: where it is, in the region's CRS, and the limit it's mapped with (km/h). `road_m`: how far off
    the nearest road is. `roads`: the names (`named`) of that road and any other within SLACK_M as near."""

    xy: tuple[float, float]
    limit: int | None = None
    road_m: float = 0.0
    roads: tuple[tuple[str, str], ...] = ()


def named(tags: dict) -> tuple[str, str]:
    """A way's name and its number ("" for one it hasn't)."""
    numbers = (part.strip().upper() for part in re.split("[;/,]", str(tags.get("ref") or "")))
    return str(tags.get("name") or "").split(";")[0].strip(), next((n for n in numbers if NUMBER.fullmatch(n) or BRITISH.fullmatch(n)), "")


def _stretches(values: Sequence, s: np.ndarray) -> list[list]:
    """[from, to, value] of each stretch of stations with one value, up to where the next begins."""
    cuts = [0, *(i for i in range(1, len(values)) if values[i] != values[i - 1]), len(values)]
    return [[float(s[a]), float(s[min(b, len(s) - 1)]), values[a]] for a, b in zip(cuts, cuts[1:])]


def _joined(stretches: list[list]) -> list[list]:
    out: list[list] = []
    for a, b, v in stretches:
        if out and out[-1][2] == v:
            out[-1][1] = b
        else:
            out.append([a, b, v])
    return out


def roads(runs: Sequence[dict], run, s) -> list[list]:
    """[from, name, number] of each road along the route. `run`: which of `runs` (the route's ways, with their tags) each
    station is on."""
    s = np.asarray(s, float)
    of = [named(r.get("tags") or {}) for r in runs]
    parts = _joined(_stretches([of[k] for k in np.asarray(run, int)], s))
    for k, (a, b, v) in enumerate(parts):
        before, after = parts[k - 1][2] if k else None, parts[k + 1][2] if k + 1 < len(parts) else None
        if not any(v) and b - a <= HOLD_M:
            parts[k][2] = before or after or v
        elif before is not None and before == after and b - a < SLIVER_M:
            parts[k][2] = before
    return [[a, *v] for a, _, v in _joined(parts)]


def limits(forward, back, s) -> list[list]:
    """[from, the limit for the traffic going as the stations run, for the other] of each stretch, 0 where it isn't known."""
    s = np.asarray(s, float)
    known = [np.asarray(v, float) for v in (forward, back)]
    return [[float(s[a]), *(int(v[a]) if np.isfinite(v[a]) else 0 for v in known)] for a, _ in combined.runs(*known)]


def schools(runs: Sequence[dict], run, s) -> list[list]:
    """[from, to, limit, hours] of each school zone (`core.school_zones`)."""
    return [[float(s[a]), float(s[b]), z.limit, ", ".join(z.lines)] for a, b, z in school_zones.zones(runs, run, s)]


def cameras(found: Sequence[Camera], runs: Sequence[dict], run, xy, s) -> list[list]:
    """[at, limit (0 where it isn't mapped)] of each camera on the route. `runs` and `run`: as in `roads`."""
    xy, s = np.asarray(xy, float)[:, :2], np.asarray(s, float)
    line, along = shapely.LineString(xy), np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    at = []
    for c in found:
        p = shapely.Point(c.xy)
        off, m = line.distance(p), line.project(p)
        name, number = named(runs[int(run[int(np.abs(along - m).argmin())])].get("tags") or {})
        same = any(n == name if name else n == name and k == number != "" for n, k in c.roads)
        if off <= NEAR_M and (same or off <= c.road_m + SLACK_M):
            at.append((float(np.interp(m, along, s)), c.limit))
    groups: list[list] = []
    for m, limit in sorted(at, key=lambda c: c[0]):
        if groups and m - groups[-1][-1][0] <= SAME_M:
            groups[-1].append((m, limit))
        else:
            groups.append([(m, limit)])
    return [[float(np.mean([m for m, _ in g])), next((v for _, v in g if v), 0)] for g in groups]


def line(points: np.ndarray, s) -> list[list]:
    """[x, y, z, station] along the road's middle (`points`, in the game's axes), as few as keep within STRAY_M of it."""
    points, s = np.asarray(points, float), np.asarray(s, float)
    keep = {0, len(s) - 1}
    todo = [(0, len(s) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        t = ((s[a + 1:b] - s[a]) / (s[b] - s[a]))[:, None]
        off = np.linalg.norm(points[a + 1:b] - (points[a] + t * (points[b] - points[a])), axis=1)
        k = int(np.argmax(off)) + a + 1
        if off[k - a - 1] <= STRAY_M:
            if s[b] - s[a] <= LONGEST_M:
                continue
            k = (a + b) // 2
        keep.add(k)
        todo += [(a, k), (k, b)]
    return [[*(round(float(v), 1) for v in points[i]), round(float(s[i]), 1)] for i in sorted(keep)]


def splits(start: float, finish: float) -> list[float]:
    """The stations of the split times on a run from the start gate to the finish, in the order they're driven: evenly
    spaced, so a run each way has them in much the same places."""
    long, (least, most) = abs(finish - start), SPLIT_PARTS
    parts = min(max(round(long / SPLIT_EVERY_M), least), most, max(int(long / SPLIT_LEAST_M), 1))
    return [start + (finish - start) * k / parts for k in range(1, parts)]


def document(plan: dict, points: np.ndarray, s, *, closed: bool, finish: dict[int, float],
             start: dict[int, float] | None = None) -> dict:
    """The file: the mesh stage's `plan` (`roads`, `limits`, `schools` and `cameras`, in metres of stations, and the `credits`)
    with the road's line to find a car on. `finish`: the station of the finish gate for a run going as the stations do (1) and
    for the other way (-1), of those the track has; on a circuit (`closed`), of the line where a lap ends. `start`: and of
    the start gate, on a road with two ends, whose split times then go in."""
    ways, start = ((1, "forward"), (-1, "back")), start or {}
    return {"version": FORMAT_VERSION, "license": combined.LICENCE,
            "license_url": "https://opendatacommons.org/licenses/odbl/1-0/", "credits": plan["credits"],
            "closed": closed, "length_m": round(float(s[-1]), 1),
            "finish_m": {k: round(float(finish[d]), 1) for d, k in ways if d in finish},
            **({} if closed or not start else {
                "start_m": {k: round(float(start[d]), 1) for d, k in ways if d in start},
                "splits_m": {k: [round(m, 1) for m in splits(start[d], finish[d])] for d, k in ways if d in start}}),
            **{k: [[round(v, 1) if isinstance(v, float) else v for v in row] for row in plan[k]]
               for k in ("roads", "limits", "schools", "cameras")},
            "line": line(points, s)}


def write(path: Path, doc: dict) -> None:
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
