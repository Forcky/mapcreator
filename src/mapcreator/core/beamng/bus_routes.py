"""Bus routes in a BeamNG.drive level: a bus of the game's, and the road's own stops to call at, by their real names.

A route is an entry in `buslines/<name>.buslines.json` that lists its stops in order; a stop is a trigger as long as a bus in the
lane beside the kerb, in the group `busstops`. A bus has called once it has stood still inside it with its doors open.

Format: documentation.beamng.com, "Bus Lines", read December 2026. The stops' fields, and that no route shows in the menu without a
template in `scenarios/bus/`, come from reading the game's own levels (version 0.41).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mapcreator.core.beamng import formats

GROUP = "busstops"  # the game looks for the stops here
FILE, TEMPLATE, PICTURE = "buslines/routes.buslines.json", "scenarios/bus/routes.json", "buslines/routes.jpg"
LEAST, MOST = 3, 12  # stops on a route
APART_M = 150.0  # a stop nearer than this to the one before is passed by
END_M = 45.0  # and one this near an end of the road, where there's no room for a bus to start or to stop
BOX = 6.0, 22.0, 8.0  # what a bus of 12 m has to stand in: across, along and up
BEHIND_M = 7.0  # the middle of it is this far before the sign, which its front door stops at
KERB_M = 1.7  # and this far from the edge of the road
UP_M = 0.4  # it's put down from this high: the game doesn't fit it to the ground
START_M = 40.0  # a bus begins this far before its first stop, where the road goes back that far
COLOURS = ("#2f7d32", "#1565c0", "#c62828", "#6a1b9a", "#ef6c00", "#00838f")


@dataclass
class Stop:
    name: str
    at: np.ndarray  # the middle of where a bus stands, on the road
    along: np.ndarray  # the way it goes


@dataclass
class Line:
    """A route one way along a road."""
    road: str  # the road's name
    number: int  # the same for both ways
    back: bool
    stops: list[Stop]
    start: np.ndarray  # where the bus is at first
    faces: np.ndarray


def picked(places: Sequence[float]) -> list[int]:
    """Which of the stops at `places` (m along a road, in the order they're passed) a route calls at. None if they're too few."""
    kept: list[int] = []
    for i, s in enumerate(places):
        if not kept or abs(s - places[kept[-1]]) >= APART_M:
            kept.append(i)
    if len(kept) > MOST:
        kept = [kept[i] for i in np.linspace(0, len(kept) - 1, MOST).round().astype(int)]
    return kept if len(kept) >= LEAST else []


def _called(line: Line, k: int) -> str:
    return f"bus_{line.number}{'b' if line.back else 'a'}_stop_{k + 1}"


def stops(lines: Sequence[Line]) -> list[dict]:
    """The objects of every line's stops."""
    return [{"class": "BeamNGTrigger", "name": _called(line, k), "position": formats.rounded(s.at + (0, 0, BOX[2] / 2 - 1)),
             "rotationMatrix": formats.turned(np.degrees(np.arctan2(s.along[1], s.along[0])) - 90), "scale": list(BOX), "type": "busstop",
             "stopName": s.name, "luaFunction": "onBeamNGTrigger", "triggerMode": "Contains", "triggerTestType": "Bounding box", "ticking": True}
            for line in lines for k, s in enumerate(line.stops)]


def routes(lines: Sequence[Line]) -> dict:
    """`routes.buslines.json`."""
    def place(p) -> dict:
        return dict(zip("xyz", formats.rounded(p)))

    return {"version": 1, "routes": [
        {"routeID": str(line.number), "variance": "b" if line.back else "a", "name": f"{line.road} to {ends(line)}", "direction": ends(line),
         "routeColor": COLOURS[(line.number - 1) % len(COLOURS)], "vehicle": {"model": "citybus", "config": "city"},
         "tasklist": [_called(line, k) for k in range(len(line.stops))],
         "spawnLocation": {"pos": place(line.start + (0, 0, UP_M)), "rotAngAxisF": {"x": 0, "y": 0, "z": 1, "w": angle(line.faces)}},
         "missionStartTriggerPos": place(line.start), "navhelp": {}, "previews": [Path(PICTURE).name]} for line in lines]}


def ends(line: Line) -> str:
    """Where it goes, as a bus shows it: its last stop, without which bay of it that is."""
    return re.sub(r", (Stand|Stop|Bay|Platform) \w+$", "", line.stops[-1].name)


def angle(faces) -> float:
    """The turn about the vertical that has a bus face that way, in degrees: none is south, and 90 west."""
    return round(float(np.degrees(np.arctan2(-faces[0], -faces[1]))) % 360, 3)


def template() -> list[dict]:
    """`scenarios/bus/routes.json`: what every route is driven in. The game puts the route's own name and number in it."""
    return [{"name": "Bus route", "description": "", "authors": "mapcreator", "introType": "none", "difficulty": "22", "date": 0,
             "restrictToCampaign": True, "uilayout": "busRouteScenario", "radiusMultiplierAI": 2, "extensions": ["busdriver"],
             "vehicles": {"scenario_player0": {"playerUsable": True, "startFocus": True}, "*": {"playerUsable": False}},
             "busdriver": {"routeID": "1", "variance": "a"}, "statistics": {"disableEndUI": True}}]


def problems(root: Path, objects: Sequence[dict]) -> list[str]:
    """What's wrong with a level's bus routes, in plain words."""
    path, there = root / FILE, {o["name"]: o for o in objects if o.get("type") == "busstop"}
    found = [f"the bus stop {n} isn't in the group {GROUP}" for n, o in there.items() if o.get("__parent") != GROUP]
    if not path.exists():
        return [*found, *(["there are bus stops and no route"] if there else [])]
    if not (root / TEMPLATE).is_file():
        found.append(f"the bus routes have no {TEMPLATE}, so the game shows none")
    used = set()
    for route in json.loads(path.read_text(encoding="utf-8"))["routes"]:
        called = f"bus route {route['routeID']}{route['variance']}"
        used |= set(route["tasklist"])
        found += [f"{called} has no stop {n}" for n in route["tasklist"] if n not in there]
        if len(route["tasklist"]) < LEAST:
            found.append(f"{called} has {len(route['tasklist'])} stops")
        found += [f"{called} has no picture {p}" for p in route["previews"] if not (path.parent / p).is_file()]
    return found + [f"no bus calls at {n}" for n in sorted(set(there) - used)]
