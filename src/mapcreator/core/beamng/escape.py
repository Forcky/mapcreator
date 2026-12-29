"""A police chase in BeamNG.drive, one of the game's own "evade" missions: from one end of a road to the other with the police
behind, who win by holding the player's car still.

The player drives their own car, and the police the game's own, which it picks when no list says which. They need nothing of a
level but its roads: they chase by them, close them ahead of the player, and come back on them when they've fallen behind.

The files aren't documented; what's in them comes from reading the game's own twelve (version 0.41, December 2026). The end
screen compares what a player did with every goal there is, so each is written, whether a star is given for it or not.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from mapcreator.core.beamng import formats, timed_runs

KIND, PLACES = "evade", "start.race.json"
FILES = ("info.json", PLACES, "preview.jpg", "thumbnail.jpg")
LEAST_M = 2000.0  # a shorter road is over before the police have caught up
POLICE, FIRST_M, APART_M = 3, 14.0, 11.0  # how many, how far behind the player the first stands, and how far apart they do
AHEAD_M = 50.0  # the player stands this far down the road, with room for them behind
MEDALS = (("Gold", 1.3), ("Silver", 1.6), ("Bronze", 2.1))  # against the time of a fast driver with nobody behind (our choice)
# What a player can earn. The first three are the ones the game shows before it's played.
STARS = {"complete": True, "timeSilver": True, "timeGold": True, "perfectEscape": True, "lowDamage": True}
SMALLEST_M, LARGEST_M = 4.0, 11.0  # the circle to stop in at the end, its radius, as the game's own have
OFF_ROAD_M = 10.0  # the police chase by the level's roads
WORDS = "missions.evade.general."  # the game's own words, in the player's language


def stands(who: str, at: timed_runs.Gate) -> dict:
    """Where a mission puts a car down itself: its front is its own -y, unlike one on a race's grid."""
    return {f"{who}TransformPos": formats.rounded(at.wait), f"{who}TransformRot": timed_runs.turn(-np.asarray(at.along, float)),
            f"{who}TransformScl": [1, 1, 1]}


def circle(end: timed_runs.Gate) -> float:
    """The radius of the circle at the end of a chase, across its road."""
    return round(float(np.clip(end.half + 2, SMALLEST_M, LARGEST_M)), 1)


def files(player: timed_runs.Gate, police: Sequence[timed_runs.Gate], end: timed_runs.Gate, mark: timed_runs.Gate, gates: Sequence[timed_runs.Gate],
          level: str, key: str, name: str, words: str, seconds: float, when: int) -> dict[str, dict]:
    """A chase's files. The `player` and the `police` wait at theirs, the first of them the nearest; `end` is where the player has
    got away; `gates` are the road's first and last. `mark`: where it starts from on the map. `seconds`: how long a fast driver takes."""
    race = timed_runs.race(gates, name, 0, when)
    number = max(o["oldId"] for k in ("startPositions", "pathnodes", "segments") for o in race[k]) + 1
    race["startPositions"] += [{"oldId": number + i, "name": f"Police Start {i + 1}", "group": "start", "pos": formats.rounded(p.wait),
                                "rot": timed_runs.turn(p.along)} for i, p in enumerate(police)]
    data = {**{f"time{medal}": round(seconds * over, 1) for medal, over in MEDALS}, "longTime": 240, "goalOffenses": 3, "goalScore": 3000,
            "goalRoadblocks": 3, "goalCollisions": 3, "goalPoliceWrecks": 3,
            **stands("player", player), "startPositionsActive": True,
            "vehicleGroupActive": False, "spawnAmount": len(police), "spawnShuffle": False, "pursuitMode": 3, "respawnRate": 1.5,
            "evadeRespawnRate": 0.1, "roadblockChance": 0.5, "arrestLimit": 5, "evadeLimit": 30,
            "hideoutActive": True, "hideoutPos": formats.rounded(end.at), "hideoutRot": timed_runs.turn(end.along),
            "hideoutScl": circle(end), "hideoutEvadeRadius": 0, "hideoutPostEvade": False,
            "useGroundmarkers": True, "propsActive": False, "propAmount": 0, "propModel": "sawhorse", "propConfig": "lights",
            "propConfigPath": "vehicles/sawhorse/lights.pc", "prefabActive": False, "camPathActive": False,
            "damageLimitActive": False, "damageLimit": 20000, "startText": words, "arrestFailText": WORDS + "arrestFail",
            "damageFailText": WORDS + "damageFail", "hideoutFailText": WORDS + "destinationPolice", "dropOffText": WORDS + "destinationEscape"}
    about = timed_runs.mission(level, KIND, key, name, words, mark, data, STARS, when)
    about["careerSetup"]["defaultStarKeys"] = list(STARS)[:3]
    return {"info.json": about, PLACES: race}


def problems(folder: Path, level: str, roads: Sequence[np.ndarray]) -> list[str]:
    """What's wrong with a level's chases (`folder` holds one folder for each), in plain words. `roads`: the points of each of the
    level's roads."""
    found = []
    for run in sorted(folder.glob(f"{KIND}/*")):
        missing = [n for n in FILES if not (run / n).is_file()]
        found += [f"the chase {run.name} has no {n}" for n in missing]
        if missing:
            continue
        about, race = (json.loads((run / n).read_text(encoding="utf-8")) for n in FILES[:2])
        name, data = about["name"], about["missionTypeData"]
        found += timed_runs.unlike(race, name)
        if about["startTrigger"]["level"] != level:
            found.append(f"{name} is for another level")
        police = [np.array(p["pos"]) for p in race["startPositions"] if p["name"].startswith("Police Start")]
        if len(police) != data["spawnAmount"]:
            found.append(f"{name} has {len(police)} places for {data['spawnAmount']} police cars")
        cars = [np.array(data["playerTransformPos"]), *police]
        close = min((float(np.linalg.norm(p - q)) for i, p in enumerate(cars) for q in cars[:i]), default=99.0)
        if close < 6:
            found.append(f"{name} has two cars {close:.1f} m from each other")
        for what, at in (("starts", cars[0]), ("ends", data["hideoutPos"])):
            if timed_runs.off_road(at, roads) > OFF_ROAD_M:
                found.append(f"{name} {what} away from any road")
        x, y, z, w = data["playerTransformRot"]
        front = -np.array([2 * z * w, 1 - 2 * z * z])  # which way its own -y points, turned clockwise from north
        if police and front @ (cars[0] - cars[1])[:2] < 0:
            found.append(f"{name}: the player faces the police")
    return found
