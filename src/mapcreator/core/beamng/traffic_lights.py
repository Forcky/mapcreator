"""Traffic lights that work, for a BeamNG.drive level: `signals.json`, which the game's traffic obeys, and
`signalControllerDefinitions.json`, for the pedestrians' lights.

Each junction runs in two phases, as an ordinary track's cycling lights do (`core.signals.cycle_state`): the road's own traffic,
then everything that crosses it, each with the pedestrians who walk beside it. In the game's words:
- a **controller** is one set of lights and how long each shows: a junction has one a group for cars and one for walkers;
- a **sequence** is the junction: it runs its controllers' phases one after the other;
- an **instance** is a place where a controller's lights are obeyed: one a way into the junction, at its stop line. The lamps are
  objects whose `signalInstance` is an instance's name.

Format: documentation.beamng.com, "Traffic Signals (signals.json)", read December 2026.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from mapcreator.core import signals

FILE, DEFINITIONS_FILE = "signals.json", "signalControllerDefinitions.json"
GROUPS = ("A", "B")
# The game's own kind of traffic light and the names of its three states.
CARS, CAR_STATES = "lightsBasic", ("greenTrafficLight", "yellowTrafficLight", "redTrafficLight")
# Ours for walkers, whom the game has none of: no car obeys an `action` of "none".
WALKERS = "mapcreatorWalkers"
WALKER_STATES = {
    "mapcreatorWalk": {"name": "Walk", "action": "none", "duration": signals.PED_WALK_S, "lights": ["black", "green"]},
    "mapcreatorDontStart": {"name": "Don't start to cross", "action": "none", "duration": signals.PED_CLEAR_S, "lights": ["red", "black"],
                            "flashingLights": [["red", "black"], ["black", "black"]], "flashingInterval": 0.5},
    "mapcreatorDontWalk": {"name": "Don't walk", "action": "none", "duration": signals.CYCLE_AMBER_S + signals.CYCLE_ALL_RED_S,
                           "lights": ["red", "black"]}}
# The lenses of a set, in the order a state lists its lights, and the colour of each when it's lit. The game only says which are
# on: the word for a colour in a state's list counts for nothing, but for "black".
LENSES = {CARS: ("RED", "AMBER", "GREEN"), WALKERS: ("PED_RED", "PED_GREEN")}
LIT = {"RED": (255, 25, 10), "AMBER": (255, 140, 10), "GREEN": (20, 255, 150), "PED_RED": (255, 25, 10), "PED_GREEN": (20, 255, 150)}
BANDS, BAND_PX = 4, 64  # a set's pictures have a band for each lens, from the top, and what's left is black


@dataclass
class WayIn:
    """One way into a junction, for cars."""
    group: str  # its phase, "A" or "B"
    stop: np.ndarray  # the middle of its stop line, on the side that traffic uses
    along: np.ndarray  # the way that traffic drives (2D)
    side: bool = False  # it comes from another road than the track's own


@dataclass
class Junction:
    number: int  # from 0
    at: np.ndarray
    slot: int  # when its cycle starts (`signals.cycle_slot`)
    ways_in: list[WayIn] = field(default_factory=list)
    # The lenses there are at it, by phase group and colour ("A", "PED_RED"): triangles' corners, each x, y, z and its place in
    # the lens's own picture, u and v.
    lenses: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)


def pictures(kind: str) -> tuple[Image.Image, Image.Image]:
    """A set's colours when lit, and its palette: which of its lights each band is. A car's lens is all one colour, and a
    walker's has the figure its post has by day (`core.signals`)."""
    colours, palette = (Image.new("RGB", (BANDS * BAND_PX, BANDS * BAND_PX)) for _ in range(2))
    for k, lens in enumerate(LENSES[kind]):
        band = (0, k * BAND_PX, BANDS * BAND_PX - 1, (k + 1) * BAND_PX - 1)
        ImageDraw.Draw(palette).rectangle(band, fill=tuple(255 * (i == k) for i in range(3)))
        if kind == CARS:
            ImageDraw.Draw(colours).rectangle(band, fill=LIT[lens])
        else:
            cell = Image.new("RGB", (BAND_PX, BAND_PX))
            signals._figure(ImageDraw.Draw(cell), (8, 4, BAND_PX - 8, BAND_PX - 4), lens == "PED_GREEN", LIT[lens])
            colours.paste(cell, (0, k * BAND_PX))
    return colours, palette


def uv(kind: str, lens: str, own: np.ndarray) -> np.ndarray:
    """Where the corners of a lens take their colour from: all from the middle of its band, or a walker's from `own`, their
    places in its picture."""
    k = LENSES[kind].index(lens)
    if kind == CARS:
        return np.broadcast_to([0.5, (k + 0.5) / BANDS], own.shape)
    return (own + [0, k]) / BANDS


def controller(junction: Junction, group: str, kind: str) -> str:
    return f"{'cars' if kind == CARS else 'walkers'}_{junction.number}_{group}"


def instance(junction: Junction, group: str, kind: str) -> str:
    """The name of the instance that lights a group's lamps: a car's first way in, or the walkers' own."""
    return controller(junction, group, kind) + ("_0" if kind == CARS else "")


def _rounded(v) -> list[float]:
    return [round(float(x), 3) for x in v]


def files(junctions: Sequence[Junction]) -> tuple[dict, dict]:
    """`signals.json` and `signalControllerDefinitions.json`. Numbers start at 1 and none is used twice. Of the lights on one
    piece of road a car obeys the first listed, so the walkers' come after all the cars'."""
    number, walkers_last = iter(range(1, 10**9)), []
    out = {"instances": [], "controllers": [], "sequences": []}
    for j in junctions:
        sequence, phases = next(number), []
        for group in GROUPS:
            in_phase = []
            for kind, states in ((CARS, [{"state": s, "duration": d} for s, d in zip(CAR_STATES, (
                    signals.CYCLE_GREEN_S, signals.CYCLE_AMBER_S, signals.CYCLE_ALL_RED_S), strict=True)]),
                    (WALKERS, [{"state": k, "duration": s["duration"]} for k, s in WALKER_STATES.items()])):
                ways = [(w.stop, w.along) for w in j.ways_in if w.group == group] if kind == CARS else [(j.at, np.array([1.0, 0.0]))]
                lit = any((group, colour) in j.lenses for colour in LENSES[kind])
                if not lit and not (kind == CARS and ways):
                    continue
                name, i = controller(j, group, kind), next(number)
                out["controllers"].append({"id": i, "name": name, "type": kind, "isSimple": False, "defaultIndex": len(states), "states": states})
                (out["instances"] if kind == CARS else walkers_last).extend(
                    {"id": next(number), "name": f"{name}_{k}" if kind == CARS else name, "pos": _rounded(at), "dir": _rounded([*along, 0]),
                     "group": f"junction_{j.number}", "controllerId": i, "sequenceId": sequence, "startDisabled": False}
                    for k, (at, along) in enumerate(ways))
                in_phase.append(i)
            if in_phase:
                phases.append({"controllerIds": in_phase})
        if phases:
            out["sequences"].append({"id": sequence, "name": f"junction_{j.number}", "phases": phases, "startDisabled": False,
                                     "startTime": j.slot * signals.CYCLE_SLOT_S - (signals.CYCLE_S if j.slot else 0), "ignoreTimer": False})
    out["instances"] += walkers_last
    walkers = {"states": WALKER_STATES, "types": {WALKERS: {"name": "Pedestrian lights", "states": list(WALKER_STATES), "defaultIndex": 3,
                                                            "isSimple": False}}}
    return out, walkers


def problems(signals_json: dict, objects: Sequence[dict]) -> list[str]:
    """What's wrong with a level's traffic lights, in plain words: a number or a name used twice or pointing nowhere, a
    controller in no phase, or a lamp that names no instance."""
    found = []
    signals_json = {"instances": [], "controllers": [], "sequences": []} | signals_json  # a level without any has no file
    every = [o for k in ("instances", "controllers", "sequences") for o in signals_json[k]]
    if len({o["id"] for o in every}) != len(every):
        found.append("two traffic lights have the same number")
    names = [o["name"] for o in signals_json["instances"]]
    if len(set(names)) != len(names):
        found.append("two traffic lights have the same name")
    controllers, sequences = ({o["id"] for o in signals_json[k]} for k in ("controllers", "sequences"))
    found += [f"{o['name']} has no lights" for o in signals_json["instances"] if o["controllerId"] not in controllers or o["sequenceId"] not in sequences]
    phased = [i for s in signals_json["sequences"] for p in s["phases"] for i in p["controllerIds"]]
    if sorted(phased) != sorted(controllers):
        found.append("a traffic light is in no phase, or in two")
    found += [f"{o['name']} is lit by no traffic light" for o in objects if o.get("signalInstance") and o["signalInstance"] not in names]
    return found
