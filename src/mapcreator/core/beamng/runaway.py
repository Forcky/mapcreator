"""A runaway to stop in BeamNG.drive, one of the game's own "chase" missions: the player is the police, and a car ahead of them
makes for the other end of the road.

The player wins when both cars are all but standing, near each other, for ARREST_S seconds. The runaway has to be blocked, spun or
hit: it stops by itself once it's damaged past GIVES_UP, which one firm push does. It gets away at the other end, or when the player has
fallen LOST_M behind. The game drives it, by the level's roads.

The files aren't documented; what's in them comes from reading the game's own 26 (version 0.41, December 2026). The end screen
compares the player's time and distance with every goal there is, so each is written.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from mapcreator.core.beamng import escape, formats, timed_runs

KIND = "chase"
FILES = ("info.json", "preview.jpg", "thumbnail.jpg")
LEAST_M = 3000.0  # on a shorter road it's away before the player has caught up
AHEAD_M = 120.0  # it stands this far down the road: the game's own are 58 to 698 m ahead, half of them under 160, and from 60 m it was caught in half a minute
ARREST_S, ARREST_M = 5, 20
LOST_M = 400  # the game's own are 220 to 500 m, mostly 250, with a runaway that starts nearer
# The damage it stops at by itself, as nearly all of the game's own do: a sum over a car's parts that jumps about. In the game a push at 20 km/h
# gave 7,500, one at 30 gave 22,000, and a graze along a guard rail 54 million, so no limit lets a graze pass and still counts a hit.
GIVES_UP = 10000
MEDALS = (("Gold", 0.45), ("Silver", 0.65), ("Bronze", 0.9))  # of the time a fast driver takes to the other end (our choice)
LONGEST_S = 400.0  # and on a long road of this: nobody needs all of it to catch a car so near
STARS = {"complete": True, "timeSilver": True, "timeGold": True, "perfectArrest": True, "lowDamage": True}


def _car(model: str, config: str) -> dict[str, str]:
    return {"model": model, "config": config, "configPath": f"vehicles/{model}/{config}.pc"}


# The game's own cars, by whether cars keep right: only its Covet and BX are made with the wheel on the right too. An ordinary car
# runs away, and the first of the police cars is the one a player gets if they don't choose; their own is the last.
RUNAWAYS = {False: _car("covet", "type_L_M"), True: _car("midsize", "LX_V6_A")}
POLICE = {False: [_car("bx", "police_A"), _car("covet", "police")],
          True: [_car("sunburst2", "police"), _car("legran", "police"), _car("fullsize", "police")]}
AGGRESSION = 0.7  # how hard it's driven: the game's own are 0.45 to 1.15
WORDS = "missions.chase.general."  # the game's own words, in the player's language


def info(player: timed_runs.Gate, runaway: timed_runs.Gate, end: timed_runs.Gate, mark: timed_runs.Gate, level: str, key: str, name: str,
         words: str, seconds: float, when: int, keep_right: bool = False) -> dict:
    """`info.json`. The `player` and the `runaway` wait at theirs, and `end` is where it has got away. `mark`: where it starts from
    on the map. `seconds`: how long a fast driver takes from one end to the other. `keep_right`: which side cars drive on."""
    car = RUNAWAYS[keep_right]
    data = {**{f"time{medal}": round(min(seconds, LONGEST_S) * over, 1) for medal, over in MEDALS}, "minTimeWindow": 50, "maxTimeWindow": 60,
            "distanceGold": 10, "distanceSilver": 20, "distanceBronze": 30, "startText": words,
            **escape.stands("player", player), **escape.stands("suspect", runaway),
            "suspectModel": car["model"], "suspectConfig": car["config"], "suspectConfigPath": car["configPath"], "suspectPaintName": "",
            "useAiParameters": True, "aiAggression": AGGRESSION, "racePathActive": False, "scriptAIActive": False,
            "arrestDuration": ARREST_S, "arrestRadius": ARREST_M,
            "distanceLimitActive": True, "distanceLimit": LOST_M, "distanceCheck": 0,
            "delayedFleeActive": False, "fleeDelay": 0,  # and the place that would set it off, which the game looks for all the same
            "fleeTriggerPos": [0, 0, 0], "fleeTriggerRot": [0, 0, 0, 1], "fleeTriggerScl": 10,
            "hideoutActive": True, "hideoutFailActive": True, "hideoutFleeDelay": 0, "hideoutPos": formats.rounded(end.at),
            "hideoutRot": timed_runs.turn(end.along), "hideoutScl": escape.circle(end),
            "timeLimitActive": False, "timeLimit": 600, "collisionFailActive": False,
            "suspectDamageLimitActive": True, "suspectDamageFailActive": False, "suspectDamageLimit": GIVES_UP,
            "damageLimitActive": False, "damageLimit": 20000, "useGroundmarkers": False, "lightbarMode": 2, "prefabActive": False, "camPathActive": False,
            **{f"{k}Text": WORDS + k for k in ("timeFail", "distanceWarn", "distanceFail", "damageFail", "hideoutFail", "suspectDamageFail", "collisionFail")}}
    about = timed_runs.mission(level, KIND, key, name, words, mark, data, STARS, when)
    about["careerSetup"]["defaultStarKeys"] = list(STARS)[:3]
    about["setupModules"]["vehicles"] |= {"prioritizePlayerVehicle": False, "vehicles": POLICE[keep_right]}
    return about


def problems(folder: Path, level: str, roads: Sequence[np.ndarray]) -> list[str]:
    """What's wrong with a level's runaways (`folder` holds one folder for each), in plain words. `roads`: the points of each of
    the level's roads."""
    found = []
    for run in sorted(folder.glob(f"{KIND}/*")):
        missing = [n for n in FILES if not (run / n).is_file()]
        found += [f"the runaway {run.name} has no {n}" for n in missing]
        if missing:
            continue
        about = json.loads((run / FILES[0]).read_text(encoding="utf-8"))
        name, data = about["name"], about["missionTypeData"]
        if about["startTrigger"]["level"] != level:
            found.append(f"{name} is for another level")
        player, runaway, end = (np.array(data[k]) for k in ("playerTransformPos", "suspectTransformPos", "hideoutPos"))
        for what, at in (("starts", player), ("has its runaway", runaway), ("ends", end)):
            if timed_runs.off_road(at, roads) > escape.OFF_ROAD_M:
                found.append(f"{name} {what} away from any road")
        if not 2 * ARREST_M < np.linalg.norm(player - runaway) < LOST_M - 50:
            found.append(f"{name}: the runaway starts {np.linalg.norm(player - runaway):.0f} m from the player")
    return found
