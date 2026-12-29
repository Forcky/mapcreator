"""A rally stage in BeamNG.drive, with notes that the game's own co-driver reads out: one of its "rally stage" missions.

The game measures a bend itself, from the line down the middle of the road (`line`) between the two points a note has: which way
it goes, how tight it is from 1 to 6, how long it is, and how far it is to the next. What it needs from us is where every bend
starts and ends (`bends`), and what the line doesn't say: a hairpin, a bend that tightens or opens, a crest, a bridge, the end
of the asphalt (`notes`). The voices are the game's own.

The files aren't documented; what's in them comes from reading the game's own stages (version 0.41, December 2026).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from mapcreator.core.beamng import formats, timed_runs

KIND = "rallyStage"
START, STOP = "SS_start_line", "SS_stop_control"  # the names the game looks for
STEP_M = 1.0  # the road is looked at every so many metres
NODE_M = 10.0  # and the game's line has a point every so many, with a curve through them

# Bends. The game calls one by the circle through its start, its middle and its end: up to these diameters (m) it's a 1, a 2...
CALLED_M = 35.0, 65.0, 116.0, 190.0, 260.0
SMOOTH_M = 6.0
GENTLE_M = 350.0  # a radius over this isn't a bend...
SHARE, LEFT_OUT = 0.4, 0.15  # ...one starts and ends where it's this much of its tightest, with no more than this of its turn left out at either end
TURN_DEG = 11.0  # nor is anything that turns less than this in all
GAP_M = 12.0  # two the same way this near each other are one...
EASES, TWICE, EASES_AT_ALL = 0.5, 2.0, 0.85  # ...and one that eases on the way to this much of how tight it is on both sides is two:
# half, or only just where one side is twice as tight as the other, as one number can't stand for both
WINDOW_M = 24.0  # how tight it is at a place is looked at over this length
HAIRPIN_DEG, HAIRPIN_M = 125.0, (22.0, 50.0, 75.0)  # turns this far, in a circle no larger: a tight one, a plain one, an open one
SQUARE_DEG, SQUARE_M = (75.0, 110.0), 30.0
CARE_AFTER_M, CARE = 200.0, 2  # a warning before a bend this tight, after a straight of this length
# Crests, by how much the road's slope changes over one and how sudden it is (a circle's radius, m).
CREST_DROP, CREST_M, BIG_CREST_M = 0.05, 700.0, 250.0
AFTER_M, LAST_M = 200.0, 15.0  # the stop control stands this far past the finish, and the road goes on this far past it
STOP_M = 10.0, 2.0  # its note runs from the one to the other before it: past it, the game looks for the road in vain, 60 times a second
BEFORE_M = 25.0  # and the line starts this far before the start, where there's road
MARK_M = 15.0
LEAST_M = 1500.0  # no stage is made of a road shorter than this
SPACE_M = 5.0  # between two notes


@dataclass
class Bend:
    a: float  # where it starts and ends along the stage (m)
    b: float
    turn: float  # degrees, over 0 to the left
    across: float  # the diameter of the circle the game sees
    words: dict = field(default_factory=dict)  # what the note says of it beyond that


@dataclass
class Road:
    """The road the way it's driven, a row every `STEP_M`."""
    s: np.ndarray  # metres from the start: less than 0 before it
    at: np.ndarray  # (n, 3)
    heading: np.ndarray
    unsealed: np.ndarray
    bridge: np.ndarray
    tunnel: np.ndarray


def road(s, at, unsealed, bridge, tunnel, a: float, b: float, before: float = 0.0) -> Road:
    """The road's middle (rows `at` at the stations `s`) from `a` to `b`, which is less than `a` where it's driven back, and
    `before` metres of what comes before it."""
    onward = 1 if b > a else -1
    n = max(2, int((abs(b - a) + before) / STEP_M) + 1)
    where = np.linspace(a - onward * before, b, n)
    at = np.column_stack([np.interp(where, s, at[:, k]) for k in range(3)])
    at[:, :2] = gaussian_filter1d(at[:, :2], SMOOTH_M / 2 / STEP_M, axis=0, mode="nearest")
    step = np.gradient(at[:, :2], axis=0)
    kind = [np.interp(where, s, np.asarray(k, float)) > 0.5 for k in (unsealed, bridge, tunnel)]
    return Road((where - a) * onward, at, np.unwrap(np.arctan2(step[:, 1], step[:, 0])), *kind)


def circle(p, q, r) -> float:
    """The diameter of the circle through three points on the ground, as the game has it for a bend."""
    p, q, r = (np.asarray(v, float)[:2] for v in (p, q, r))
    a, b, c = np.linalg.norm(q - r), np.linalg.norm(p - r), np.linalg.norm(p - q)
    area = abs((q - p)[0] * (r - p)[1] - (q - p)[1] * (r - p)[0])
    return float(a * b * c / area) if area > 1e-9 else np.inf


def called(across: float) -> int:
    """The number the co-driver gives a bend: 1 is the tightest, 6 the fastest."""
    return int(np.searchsorted(CALLED_M, across)) + 1


def _across(way: Road, a: float, b: float) -> float:
    p = [[np.interp(v, way.s, way.at[:, k]) for k in (0, 1)] for v in (a, (a + b) / 2, b)]
    return circle(*p)


def _bend(way: Road, k: np.ndarray, i: int, j: int) -> Bend | None:
    """The bend between two rows of a road that bends one way all along there (`k`: how much), or None if it's hardly one."""
    tight = np.flatnonzero(k[i:j + 1] >= SHARE * k[i:j + 1].max()) + i
    turned = np.abs(way.heading[i:j + 1] - way.heading[i])
    first, last = i + np.searchsorted(turned, np.array([LEFT_OUT, 1 - LEFT_OUT]) * turned[-1])
    i, j = min(tight[0], first), max(tight[-1], last)
    a, b = float(way.s[i]), float(way.s[j])
    if np.degrees(turned[-1]) < TURN_DEG or b - a < 2 * STEP_M:
        return None
    return Bend(a, b, float(np.degrees(way.heading[j] - way.heading[i])), _across(way, a, b))


def _is_hairpin(bend: Bend) -> bool:
    return abs(bend.turn) >= HAIRPIN_DEG and bend.across <= HAIRPIN_M[2]


def _parts(way: Road, k: np.ndarray, i: int, j: int) -> list[Bend]:
    """The bends of such a stretch: it's cut wherever it eases between two, but a hairpin is always one."""
    whole = _bend(way, k, i, j)
    if whole is None or _is_hairpin(whole):
        return [whole] if whole else []
    before, after = np.maximum.accumulate(k[i:j + 1]), np.maximum.accumulate(k[i:j + 1][::-1])[::-1]
    turned = np.degrees(np.abs(way.heading[i:j + 1] - way.heading[i]))
    less, more = np.minimum(before, after), np.maximum(before, after)
    eased = k[i:j + 1] / less / np.where(more >= TWICE * less, EASES_AT_ALL, EASES)
    eased[(turned < TURN_DEG) | (turned[-1] - turned < TURN_DEG)] = np.inf
    at = i + int(np.argmin(eased))
    return [*_parts(way, k, i, at), *_parts(way, k, at, j)] if eased.min() < 1 else [whole]


def bends(way: Road) -> list[Bend]:
    """Every bend of the road, in the order it's driven."""
    k = gaussian_filter1d(np.gradient(way.heading, way.s), SMOOTH_M / STEP_M, mode="nearest")
    out = []
    for sign in (1, -1):
        on = k * sign > 1 / GENTLE_M
        edges = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
        runs = [list(r) for r in zip(edges[::2], edges[1::2] - 1)]
        for r in list(runs):  # one the same way, with hardly a pause
            i = runs.index(r)
            if i and (r[0] - runs[i - 1][1]) * STEP_M < GAP_M and (k[runs[i - 1][1]:r[0] + 1] * sign > 0).all():
                runs[i - 1][1] = r[1]
                runs.remove(r)
        out += [bend for r in runs for bend in _parts(way, k * sign, *r)]
    return sorted(out, key=lambda x: x.a)


def _describe(way: Road, bend: Bend) -> dict:
    """What the note says of a bend that the game doesn't measure."""
    turn, words = abs(bend.turn), {}
    if _is_hairpin(bend):
        return {"descriptor": ("tightHairpin", "hairpin", "openHairpin")[int(np.searchsorted(HAIRPIN_M[:2], bend.across))]}
    if SQUARE_DEG[0] <= turn <= SQUARE_DEG[1] and bend.across <= SQUARE_M:
        return {"descriptor": "square"}
    if bend.b - bend.a > 1.5 * WINDOW_M:  # long enough to change on the way
        at = np.arange(bend.a, bend.b - WINDOW_M + STEP_M, STEP_M)
        tight = [_across(way, v, v + WINDOW_M) for v in at]
        i, whole = int(np.argmin(tight)), called(bend.across)
        if called(tight[i]) <= whole - 1 and tight[i] < 0.75 * bend.across:
            along = (at[i] + WINDOW_M / 2 - bend.a) / (bend.b - bend.a)
            words["shape"] = "tightens" if along > 0.6 else "opens" if along < 0.4 else "tightensAndOpens"
    return words


def crests(way: Road) -> list[tuple[float, bool]]:
    """Where the road goes over the top of something a driver can't see past, and whether that's sudden."""
    z = gaussian_filter1d(way.at[:, 2], SMOOTH_M / STEP_M, mode="nearest")
    slope = np.gradient(z, way.s)
    sharp = gaussian_filter1d(-np.gradient(slope, way.s), SMOOTH_M / STEP_M, mode="nearest")
    on = sharp > 1 / CREST_M
    edges = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
    out = []
    for i, j in zip(edges[::2], edges[1::2] - 1):
        if slope[i] - slope[j] >= CREST_DROP and slope[i] > 0.01:
            top = i + int(np.argmax(sharp[i:j + 1]))
            out.append((float(way.s[top]), bool(sharp[top] > 1 / BIG_CREST_M)))
    return out


def _starts(on: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(on.astype(int)) == 1) + 1


@dataclass
class Note:
    a: float
    b: float
    items: dict  # the six things a note may say, by their place in it
    slow: bool = False  # a bend so slow that the next note waits until halfway round


def notes(way: Road, finish_m: float) -> list[Note]:
    """What the co-driver reads out: every bend, and what stands between them."""
    out, found, last = [], bends(way), 0.0
    tops, changes = crests(way), []
    changes += [(float(way.s[i]), "ontoGravel") for i in _starts(way.unsealed)] + [(float(way.s[i]), "ontoTarmac") for i in _starts(~way.unsealed)]
    changes += [(float(way.s[i]), "overBridge") for i in _starts(way.bridge)] + [(float(way.s[i]), "throughTunnel") for i in _starts(way.tunnel)]
    for b in found:
        say: dict = {"4": {"type": "corner", **_describe(way, b)}}
        over = [t for t in tops if b.a - 5 <= t[0] <= b.b]
        if over and "descriptor" not in say["4"]:
            say["4"]["shape"] = {"tightens": "tightensOverCrest", "opens": "opensOverCrest"}.get(say["4"].get("shape", ""), "overCrest")
        tops = [t for t in tops if t not in over]
        inside = [c for c in changes if b.a - 5 <= c[0] <= b.b]
        for slot, (_, word) in zip("56", inside):
            say[slot] = {"type": word}
        changes = [c for c in changes if c not in inside]
        if called(b.across) <= CARE and b.a - last > CARE_AFTER_M:
            say["1"] = {"type": "caution", "level": 1}
        out.append(Note(b.a, b.b, say, slow="airpin" in say["4"].get("descriptor", "")))
        last = b.b
    out += [Note(at - 4, at + 4, {"2": {"type": "bigCrest" if big else "crest"}}) for at, big in tops]
    out += [Note(at - 4, at + 4, {"2": {"type": word}}) for at, word in changes]
    out = [n for n in out if n.b < finish_m - 10 or n.a > finish_m + 10 and "4" in n.items]
    out += [Note(finish_m - 4, finish_m + 4, {"2": {"type": "finish"}})]
    kept: list[Note] = []
    for n in sorted(out, key=lambda n: n.a):  # none before the last one's end
        n.a = max(n.a, 1.0, kept[-1].b + STEP_M if kept else 0.0)
        if n.b - n.a >= SPACE_M:
            kept.append(n)
    return kept


# -- the files ---------------------------------------------------------------------------------

LINE_FILE, NOTES_FILE = "rally/drivelineSpline.json", "rally/notebooks/structured.notebook.json"
FILES = (*timed_runs.FILES, LINE_FILE, NOTES_FILE)
OFF_LINE_M = 3.0  # a note's points lie this near the line, as the game's own do
NOTE_RADIUS_M = 8.0  # as in all of the game's own
AT_ONCE, IN_TIME = 15, 1  # when a note is read: the first right away, the others in time for the speed


def line(way: Road, name: str, finish_m: float) -> dict:
    """The line down the middle of the road that the game measures the bends from."""
    n = max(2, round((way.s[-1] - way.s[0]) / NODE_M) + 1)
    at, run = np.linspace(way.s[0], way.s[-1], n), (way.s >= 0) & (way.s <= finish_m)
    gravel = round(100 * float(way.unsealed[run].mean()), 1)
    return {"version": 1, "name": name, "isLoop": False, "nodes": [formats.rounded(p) for p in _points(way, at)],
            "widths": [10] * n, "nmls": [[0, 0, 1]] * n,
            "properties": {"useRaycast": True, "vertRayRaise": 2, "speedLimitKph": 100, "liaisonAllocatedTimeMins": 5},
            "stats": {"raceDistanceKms": round(finish_m / 1000, 3),
                      "surfacePercentages": {k: v for k, v in (("tarmac", round(100 - gravel, 1)), ("gravel", gravel)) if v}}}


def _points(way: Road, at) -> np.ndarray:
    return np.column_stack([np.interp(at, way.s, way.at[:, k]) for k in range(3)])


def notebook(way: Road, said: Sequence[Note], when: int) -> dict:
    """The co-driver's notes."""
    out, number = [], 1
    for k, n in enumerate(said):
        points = []
        for kind, at in (("cornerStart", n.a), ("cornerEnd", n.b)):
            heading = np.interp(at, way.s, way.heading)
            points.append({"oldId": number + len(points) + 1, "name": kind, "waypointType": kind, "pos": formats.rounded(_points(way, [at])[0]),
                           "normal": formats.rounded((np.cos(heading), np.sin(heading), 0), 5), "radius": NOTE_RADIUS_M})
        out.append({"oldId": number, "name": f"Note {k + 1}", "pacenoteWaypoints": points,
                    "structured": {"schemaVersion": 3, "items": {str(i): n.items.get(str(i), {}) for i in range(1, 7)}},
                    "triggerType": IN_TIME if k else AT_ONCE, "slowCorner": n.slow, "isolate": False, "metadata": {}})
        number += 3
    return {"name": "Primary", "description": "", "authors": "mapcreator", "version": "4", "audioMode": 4, "metadata": {},
            "created_at": when, "updated_at": when, "pacenotes": out}


def stage(way: Road, gates: Sequence[timed_runs.Gate], finish_m: float, level: str, key: str, name: str, words: str, seconds: float,
          when: int) -> dict[str, dict]:
    """A stage's files. Its clock runs from the first of `gates` to the last, `finish_m` on, and its cars stop `AFTER_M` later.
    `seconds`: how long a fast driver takes. `when` it was made, in seconds since 1970."""
    def facing(at: float) -> np.ndarray:
        heading = float(np.interp(at, way.s, way.heading))
        return np.array([np.cos(heading), np.sin(heading)])

    race, stop_m = timed_runs.race(gates, name, when=when), finish_m + AFTER_M
    # Only the two places the game asks for by name: a rescued car comes back beside the road, not at a gate.
    race["startPositions"] = [race["startPositions"][0] | {"name": START},
                              race["startPositions"][1] | {"name": STOP, "group": "start", "pos": formats.rounded(_points(way, [stop_m])[0]),
                                                           "rot": timed_runs.turn(facing(stop_m))}]
    for node in race["pathnodes"]:
        node["recovery"] = -1
    medals = {f"{m}{k}": v for m, over in timed_runs.MEDALS for k, v in (("Time", round(seconds * over, 1)), ("TimeTotal", round(seconds * over, 1)),
                                                                          ("TimePenalty", 0))}
    data = {"baselineTime": round(seconds, 1), **medals, "justFinishPenalty": 30, "mapPreviewMode": "navgraph", "startScreenText": words,
            "endScreenText": "", "outroTitleText": "missions.missions.rally.endScreen.stageTitle"}
    # Its mark on the map stands a little way down the road, clear of the timed run's.
    mark = timed_runs.Gate("Mark", *(_points(way, [MARK_M])[0], facing(MARK_M)), 0.0, _points(way, [MARK_M])[0])
    said = [*(n for n in notes(way, finish_m) if n.b < stop_m - STOP_M[0] - SPACE_M), Note(stop_m - STOP_M[0], stop_m - STOP_M[1], {"2": {"type": "toStop"}})]
    return {"info.json": timed_runs.mission(level, KIND, key, name, words, mark, data, timed_runs.STARS, when), "race.race.json": race, LINE_FILE: line(way, name, finish_m),
            NOTES_FILE: notebook(way, sorted(said, key=lambda n: n.a), when)}


def problems(folder: Path, level: str) -> list[str]:
    """What the game couldn't make of a level's rally stages (`folder` holds one folder for each), in plain words."""
    found = []
    for run in sorted(folder.glob(f"{KIND}/*")):
        found += [f"the rally stage {run.name} has no {n}" for n in FILES if not (run / n).is_file()]
        if not all((run / n).is_file() for n in FILES):
            continue
        about, race, spline, book = (json.loads((run / n).read_text(encoding="utf-8")) for n in ("info.json", "race.race.json", LINE_FILE, NOTES_FILE))
        by, nodes = f"rally stage {about['name']}", np.array(spline["nodes"], float)
        places = {p["name"]: np.array(p["pos"]) for p in race["startPositions"]}
        if not {START, STOP} <= set(places):
            found.append(f"{by} has no {START} or no {STOP}")
            continue
        if about["startTrigger"]["level"] != level:
            found.append(f"{by} is for the level {about['startTrigger']['level']}")
        # How far along the line everything is: the game takes the nearest piece of it.
        fine = np.linspace(0, len(nodes) - 1, 10 * len(nodes))
        path = np.column_stack([np.interp(fine, np.arange(len(nodes)), nodes[:, k]) for k in range(3)])
        points = [w for n in book["pacenotes"] for w in n["pacenoteWaypoints"]]
        near = cKDTree(path).query([w["pos"] for w in points])
        if near[0].max() > OFF_LINE_M:
            found.append(f"{by} has a note {near[0].max():.0f} m off the road")
        if (np.diff(near[1]) < 0).any():
            found.append(f"{by} has notes out of order")
        finish = np.array(next(n["pos"] for n in race["pathnodes"] if n["oldId"] == race["endNode"]))
        order = [int(np.linalg.norm(path - p, axis=1).argmin()) for p in (places[START], finish, places[STOP])]
        if not order[0] < order[1] < order[2] < len(path) - 1:
            found.append(f"{by} doesn't go from its start past its finish to its stop")
    return found
