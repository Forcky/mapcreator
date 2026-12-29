"""A timed run in BeamNG.drive, one of the game's own "time trial" missions: gates to drive through, split times, and three
times to beat.

A mission is a folder of its own beside the level, `gameplay/missions/<level>/timeTrial/<name>/`. The game's documentation
says where, and not what's in the files; that comes from reading the game's own missions (version 0.41, December 2026).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mapcreator.core.beamng import formats

KIND = "timeTrial"
FILES = ("info.json", "race.race.json", "preview.jpg", "thumbnail.jpg")
MEDALS = (("gold", 1.15), ("silver", 1.35), ("bronze", 1.7))  # each against the time of a fast driver who makes no mistake (our choice)
ROOM_M = 1.5  # a gate's radius over half the width of the road
BEHIND_M = 1.0  # a car waits this far before the first gate, as in most of the game's own


@dataclass
class Gate:
    name: str
    at: np.ndarray  # the middle of the road there
    along: np.ndarray  # the way it's driven, along the ground
    half: float  # half the road's width
    wait: np.ndarray  # where a car stands to start from this gate, or to go on from it after a rescue


def turn(along) -> list[float]:
    """The rotation a mission gives a car that faces `along`: a turn about the vertical, as a quaternion."""
    a = np.arctan2(along[0], along[1]) / 2
    return [0, 0, *formats.rounded((np.sin(a), np.cos(a)), 6)]


def race(gates: Sequence[Gate], name: str, laps: int = 0, when: int = 0) -> dict:
    """`race.race.json`: from the first gate through the others to the last, or with `laps` round to the first again. `when` it was
    made, in seconds since 1970: the game shows it, and lists the newest first."""
    closed, n = laps > 0, len(gates)
    first, node, piece = 1, 1 + n, 1 + 2 * n  # every item has a number of its own in the file: the places to stand, gates, stretches
    places = [{"oldId": first + i, "name": "Start" if i == 0 else f"After {g.name}", "group": "start" if i == 0 else "recovery",
               "pos": formats.rounded(g.wait), "rot": turn(g.along)} for i, g in enumerate(gates)]
    nodes = [{"oldId": node + i, "name": g.name, "pos": formats.rounded(g.at), "normal": formats.rounded((*g.along[:2], 0), 5),
              "radius": round(g.half + ROOM_M, 2), "mode": "manual", "navRadiusScale": 1, "sidePadding": [1, 1],
              "recovery": first + i, "reverseRecovery": -1, "useAsSplit": True, "visible": True,
              "customFields": {"names": {}, "tags": {}, "types": {}, "values": {}}} for i, g in enumerate(gates)]
    ways = [(i, (i + 1) % n) for i in range(n if closed else n - 1)]
    return {"name": name, "description": "", "authors": "mapcreator", "date": when, "difficulty": 20, "defaultLaps": max(laps, 1),
            "classification": {"closed": closed, "reversible": False, "allowRollingStart": False, "branching": False},
            "startNode": node, "endNode": -1 if closed else node + n - 1, "defaultStartPosition": first, "reverseStartPosition": -1,
            "rollingStartPosition": -1, "rollingReverseStartPosition": -1, "startPositions": places, "pathnodes": nodes,
            "segments": [{"oldId": piece + k, "name": f"Stretch {k + 1}", "from": node + a, "to": node + b, "mode": "waypoint", "capsules": {}}
                         for k, (a, b) in enumerate(ways)],
            "prefabs": {}, "forwardPrefabs": {}, "reversePrefabs": {}, "pacenotes": {}, "hideMission": False, "simplifyAiPath": False}


def mission(level: str, kind: str, folder: str, name: str, words: str, mark: Gate, data: dict, stars: dict[str, bool], when: int) -> dict:
    """`info.json` of any mission of ours. `mark`: where it starts from on the map; `data`: what its own `kind` needs; `stars`: what
    a player can earn, the easiest first."""
    return {
        "name": name, "description": words, "missionType": kind, "author": "mapcreator", "date": when, "devMission": False,
        "grouping": {"id": "", "label": ""}, "retryBehaviour": "infiniteRetries",
        "startCondition": {"type": "automatic"}, "visibleCondition": {"type": "always"},
        "startTrigger": {"type": "coordinates", "level": level, "pos": formats.rounded(mark.wait), "rot": turn(mark.along), "radius": 4},
        "additionalAttributes": {}, "customAdditionalAttributes": {},
        "layers": [{"dir": f"/gameplay/missions/{level}/{kind}/{folder}/", "fixed": True, "isMissionFolderDir": True, "isMissionTypeDir": False},
                   {"dir": f"/gameplay/missionTypes/{kind}/", "fixed": True, "isMissionFolderDir": False, "isMissionTypeDir": True}],
        "careerSetup": {"defaultStarKeys": list(stars), "starsActive": stars,
                        "showInFreeroam": True, "showInCareer": False, "skill": "(none)", "starRewards": {}, "starOutroTexts": {}},
        "setupModules": {"environment": {"enabled": False}, "traffic": {"enabled": False},
                         "vehicles": {"enabled": True, "includePlayerVehicle": True, "prioritizePlayerVehicle": True, "vehicles": {},
                                      "playerVehicleDiffs": {}}},
        "missionTypeData": data}


STARS = {f"{medal}Time": True for medal, _ in reversed(MEDALS)}


def info(level: str, folder: str, name: str, words: str, start: Gate, seconds: float, laps: int = 0, when: int = 0) -> dict:
    """`info.json`. `seconds`: how long a fast driver takes over the run, or over one lap."""
    whole, each = seconds * max(laps, 1), {}
    for medal, over in MEDALS:
        time = round(whole * over, 1)
        each |= {f"{medal}Time": time, f"{medal}Time2": time, f"{medal}Time3": time, f"{medal}TimePenalty": 0, f"{medal}TimeTotal": time,
                 **{f"{medal}{k}Laps": round(seconds * k * over, 1) for k in (1, 2, 3)}, f"{medal}DynamicLapTimeBase": 0,
                 f"{medal}DynamicLapTimePerLap": round(seconds * over, 1)}
    run = {"closed": laps > 0, "reversible": False, "allowRollingStart": False, "defaultLaps": max(laps, 1), "canChangeLapAmount": laps > 0,
           "allowRecover": True, "recoverLimit": -1, "recoverPenalty": 5, "allowFlip": True, "flipLimit": -1, "flipPenalty": 5,
           "mapPreviewMode": "navgraph", "startScreenText": words, **each, "justFinishPenalty": 30, "dynamicRewardsExponentForLaps": 1,
           **{f"lapTime{k}": round(seconds * MEDALS[1][1], 1) for k in range(1, 6)}}
    return mission(level, KIND, folder, name, words, start, run, STARS, when)


def off_road(at, roads: Sequence) -> float:
    """How far a place is from the nearest of the `roads`, each given by its points, along the ground."""
    ends = [(r[:-1], r[1:]) for r in (np.asarray(r, float)[:, :2] for r in roads) if len(r) > 1]
    if not ends:
        return np.inf
    a, b = (np.concatenate(e) for e in zip(*ends))
    p = np.asarray(at, float)[:2]
    along = np.clip(((p - a) * (b - a)).sum(axis=1) / np.maximum(((b - a) ** 2).sum(axis=1), 1e-9), 0, 1)
    return float(np.linalg.norm(a + along[:, None] * (b - a) - p, axis=1).min())


def unlike(made: dict, name: str) -> list[str]:
    """What's wrong within a `race.race.json`: numbers used twice or pointing nowhere, gates at the same place, or a place to stand
    past its gate."""
    found, items = [], [o for k in ("startPositions", "pathnodes", "segments") for o in made[k]]
    numbers = {o["oldId"] for o in items}
    if len(numbers) != len(items):
        found.append(f"{name}: two things have the same number")
    points = [made["startNode"], made["defaultStartPosition"], *([] if made["endNode"] == -1 else [made["endNode"]])]
    points += [s[k] for s in made["segments"] for k in ("from", "to")] + [n["recovery"] for n in made["pathnodes"] if n["recovery"] != -1]
    found += [f"{name}: nothing has the number {k}" for k in sorted(set(points) - numbers)]
    node = {n["oldId"]: n for n in made["pathnodes"]}
    pairs = [(node[s["from"]], node[s["to"]]) for s in made["segments"] if {s["from"], s["to"]} <= set(node)]
    found += [f"{name}: {a['name']} and {b['name']} are at the same place" for a, b in pairs if np.hypot(*np.subtract(a["pos"], b["pos"])[:2]) < 10]
    place = {p["oldId"]: p for p in made["startPositions"]}
    for n in made["pathnodes"]:
        if (p := place.get(n["recovery"])) and np.dot(np.subtract(n["pos"], p["pos"])[:2], n["normal"][:2]) < (0.5 if p["group"] == "start" else -10):
            found.append(f"{name}: {p['name']} stands past {n['name']}")
    return found


def problems(folder: Path, level: str, starts: Sequence) -> list[str]:
    """What's wrong with the timed runs of a level (`folder` holds one folder for each), in plain words: files missing, a race that
    doesn't hang together, or a run that starts far from any of the level's `starts`."""
    found = []
    for run in sorted(folder.glob(f"{KIND}/*")):
        found += [f"the timed run {run.name} has no {n}" for n in FILES if not (run / n).is_file()]
        if not all((run / n).is_file() for n in FILES[:2]):
            continue
        about, made = (json.loads((run / n).read_text(encoding="utf-8")) for n in FILES[:2])
        name = about["name"]
        found += unlike(made, name)
        if about["startTrigger"]["level"] != level:
            found.append(f"{name} is for the level {about['startTrigger']['level']}")
        if min(np.linalg.norm(np.subtract(s, about["startTrigger"]["pos"])) for s in starts) > 200:
            found.append(f"{name} starts over 200 m from anywhere the level does")
    return found
