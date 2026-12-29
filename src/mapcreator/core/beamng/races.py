"""A race against the computer's cars in BeamNG.drive, one of the game's own "AI race" missions: gates to drive through, a grid,
and three stars for a place among the first.

The computer's cars are copies of the player's own, so nothing has to say which. They drive by the level's roads (its
`DecalRoad`s), the shortest way from one gate to the next, so the gates stand near enough together that it's the race's own road.

The files aren't documented; what's in them comes from reading the game's own races (version 0.41, December 2026).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from mapcreator.core.beamng import formats, timed_runs

KIND = "aiRace"
GATE_EVERY_M, MOST_GATES = 180.0, 60  # as far apart as the game's own mostly are, but for a long road
CARS, MOST_CARS = 3, 9  # against how many, if the player doesn't say, and the most they may ask for
# How fast they take a bend, how well they use the road's width, and by how much each car differs. The middle of the game's own
# is 0.9, 1 and 1. On a road 6.4 m wide no car finished with those, as a skill of 1 is a line right along the edge; with these all did.
AGGRESSION, SKILL, DIFFER = 0.7, 0.6, 0.5
STARS = {"finishBronze": True, "finishSilver": True, "finishGold": True}  # third, second and first
GRID = "Racer Start"  # with a number: the game fills the grid by it, and puts the player last
OFF_ROAD_M = 40.0  # a gate further than this from a road leaves the computer's cars without a way


def files(gates: Sequence[timed_runs.Gate], grid: Sequence[tuple[np.ndarray, np.ndarray]], mark: timed_runs.Gate, level: str, key: str,
          name: str, words: str, seconds: float, laps: int, when: int) -> dict[str, dict]:
    """A race's files. `grid`: where each car stands, the first in front, and the way it faces. `mark`: where the race's mark is on
    the map. `seconds`: how long a fast driver takes, over a lap where there are `laps`."""
    race = timed_runs.race(gates, name, laps, when)
    number = max(o["oldId"] for k in ("startPositions", "pathnodes", "segments") for o in race[k]) + 1
    race["startPositions"][0]["name"] = "Player Start"
    race["startPositions"] += [{"oldId": number + i, "name": f"{GRID} {i + 1}", "group": "start", "pos": formats.rounded(at),
                                "rot": timed_runs.turn(faces)} for i, (at, faces) in enumerate(grid)]
    most = min(len(grid) - 1, MOST_CARS)
    data = {"raceFile": f"/gameplay/missions/{level}/{KIND}/{key}/race.race.json", "lapCount": max(laps, 1), "mapPreviewMode": "navgraph",
            "startText": words, "useGroundmarkers": False, "racerCount": min(CARS, most), "minRacerCount": 1, "maxRacerCount": most,
            "racerAggression": AGGRESSION, "racerSkill": SKILL, "racerRandomnessScale": DIFFER, "racerAwareness": True, "racerRubberbandMode": False,
            "racerRough": False, "smartStartPlace": True, "playerStartIndex": 0, "vehicleGroupActive": False, "shuffleGroup": False,
            "vehicleGroupByClassActive": False, "vehiclePerformanceOffset": 5, "goalLaps": max(laps, 1),
            "goalTime": round(seconds * max(laps, 1) * timed_runs.MEDALS[1][1]), "goalCollisionsLimit": 1, "goalCollisionsTarget": 5,
            "goalRecoveries": 0, "damageFailActive": False, "allowFlip": True, "flipLimit": -1, "allowRecover": True, "recoverLimit": -1,
            "prefabActive": False, "camPathActive": False,
            # Not used by a race that damage doesn't end and that picks its cars from no list, but the game warns where they aren't there.
            "damageLimit": 10000, "stoppedLimit": 0, "damageFailText": "missions.aiRace.general.damageFail", "vehicleGroupByClass": "disabled",
            "vehicleFilters": {"allowAuxiliaryVehicles": False, "allowLoadedTrailers": False, "baseFilter": {}, "manualAdditions": {},
                               "manualRemovals": {}, "maxVehicles": 0, "popAttribute": "Population", "probabilitySettings": {}}}
    return {"info.json": timed_runs.mission(level, KIND, key, name, words, mark, data, STARS, when), "race.race.json": race}


def problems(folder: Path, level: str, roads: Sequence[np.ndarray]) -> list[str]:
    """What's wrong with a level's races (`folder` holds one folder for each), in plain words. `roads`: the points of each of the
    level's roads, for the computer's cars."""
    found = []
    ends = [(r[:-1], r[1:]) for r in (np.asarray(r, float)[:, :2] for r in roads) if len(r) > 1]
    a, b = (np.concatenate(e) for e in zip(*ends)) if ends else (np.zeros((0, 2)), np.zeros((0, 2)))
    for run in sorted(folder.glob(f"{KIND}/*")):
        missing = [n for n in timed_runs.FILES if not (run / n).is_file()]
        found += [f"the race {run.name} has no {n}" for n in missing]
        if missing:
            continue
        about, race = (json.loads((run / n).read_text(encoding="utf-8")) for n in timed_runs.FILES[:2])
        name, data = about["name"], about["missionTypeData"]
        found += timed_runs.unlike(race, name)
        if about["startTrigger"]["level"] != level or data["raceFile"].split("/")[3:4] != [level]:
            found.append(f"{name} is for another level")
        places = [np.array(p["pos"]) for p in race["startPositions"] if p["name"].startswith(GRID)]
        if len(places) < data["maxRacerCount"] + 1:
            found.append(f"{name} has {len(places)} places for {data['maxRacerCount']} cars and the player")
        close = [np.linalg.norm(p - q) for i, p in enumerate(places) for q in places[:i]]
        if close and min(close) < 3:
            found.append(f"{name} has two cars {min(close):.1f} m from each other")
        for node in race["pathnodes"]:
            p = np.array(node["pos"][:2])
            along = np.clip(((p - a) * (b - a)).sum(axis=1) / np.maximum(((b - a) ** 2).sum(axis=1), 1e-9), 0, 1)
            if not len(a) or np.linalg.norm(a + along[:, None] * (b - a) - p, axis=1).min() > OFF_ROAD_M:
                found.append(f"{name}: no road leads to {node['name']}")
    return found
