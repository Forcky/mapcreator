"""What a player finds while driving round a BeamNG.drive level: speed cameras that flash, petrol pumps that fill the tank, and
bays for the game's own parked cars.

- A **speed camera** is a trigger across the road, some way before the camera, that knows the limit and the way it looks, and a
  light that flashes. The game tells the driver how fast they went.
- A **petrol pump** is a box on the ground that a car stops in and a point on the map, both named by the station's entry in
  `facilities/facilities.facilities.json`.
- A **bay** is a place in `city.sites.json`, beside the streets' names (`street_names`). The game moves a few parked cars from bay
  to bay as the player drives.

None of it is documented, but for the bays. The rest comes from reading the game's own levels (version 0.41, December 2026).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mapcreator.core.beamng import formats, timed_runs

STATIONS_FILE = "facilities/facilities.facilities.json"
BEFORE_M = 27.0  # a camera's trigger lies this far before it, as the game's own do
TRIGGER = 9.0, 8.0  # its length along the road and its height
CLEAR_M = 0.5  # its light is this far in front of it, or the camera's own box would stand in the way
# Half the size of the box a car stops in: to either side of a pump, along its island, and up. As far along as to the sides:
# where it served a car and where it didn't, the game seems to turn the box the other way from a shape.
PUMP_REACH = 2.4, 2.4, 1.0
BAY = 2.6, 5.5, 3.0  # a bay's width, length and height. Over 3 by 8 m the game leaves it out
FIRST_BAY = 5001  # each has a number of its own, clear of the zones' in the same file
MOST_BAYS = 1000


@dataclass
class Camera:
    at: np.ndarray  # the road's middle beside it
    head: np.ndarray  # the camera itself, on its pole
    trigger: np.ndarray  # the road's middle where cars that it looks at are measured
    along: np.ndarray  # the way they drive there
    width: float  # how much of the road the trigger covers
    limit: float  # km/h


def cameras(found: Sequence[Camera]) -> list[dict]:
    """The objects of each way a camera looks."""
    out = []
    for i, c in enumerate(found):
        name = f"speed_camera_{i + 1}"
        to_car = (c.trigger - c.head) * (1, 1, 0) / np.linalg.norm((c.trigger - c.head)[:2])
        out += [{"class": "BeamNGTrigger", "name": name, "position": formats.rounded(c.trigger + (0, 0, TRIGGER[1] / 2 - 1)),
                 "rotationMatrix": _looking(c.along), "scale": formats.rounded((c.width, *TRIGGER)), "luaFunction": "onBeamNGTrigger",
                 "speedTrapType": "speed", "speedLimit": f"{c.limit / 3.6:.4f}", "speedTrapLightName": f"{name}_flash"},
                {"class": "SpotLight", "name": f"{name}_flash", "position": formats.rounded(c.head + CLEAR_M * to_car),
                 "rotationMatrix": _looking(to_car),
                 "isEnabled": False, "brightness": 2.5, "intensity": 12500, "range": 60, "outerAngle": 60, "color": [0.7, 0.95, 1, 1],
                 "flareType": "BNG_Sunflare_3", "flareScale": 10}]
    return out


def _looking(along) -> list[float]:
    """The `rotationMatrix` of what has its own +y along `along`, level."""
    return formats.turned(np.degrees(np.arctan2(along[1], along[0])) - 90)


def stations(found: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]]) -> tuple[list[dict], dict]:
    """The objects of petrol stations' pumps, and the file that lists them. `found`: each station's pumps, as where one stands on
    the ground and the way its island runs."""
    objects, listed = [], []
    for i, pumps in enumerate(found):
        names = []
        for k, (at, along) in enumerate(pumps):
            area, icon = (f"petrol_station_{i + 1}_pump_{k + 1}{what}" for what in ("", "_mark"))
            names.append([area, icon])
            objects += [{"class": "BeamNGGameplayArea", "name": area, "position": formats.rounded(at + (0, 0, PUMP_REACH[2] / 2)),
                         "rotationMatrix": _looking(along), "scale": list(PUMP_REACH)},
                        {"class": "BeamNGPointOfInterest", "name": icon, "position": formats.rounded(at + (0, 0, 1.8))}]
        # Any car may fill up: a station that says what it sells turns the others away.
        listed.append({"id": f"petrol_station_{i + 1}", "name": "Petrol station", "description": "", "preview": "preview.png", "pumps": names})
    return objects, {"gasStations": listed}


def bays(at: np.ndarray, into: np.ndarray) -> list[dict]:
    """Places for the game's own parked cars: their middles on the ground, and the way into each."""
    keep = np.unique(np.linspace(0, len(at) - 1, min(len(at), MOST_BAYS)).round().astype(int)) if len(at) else []
    return [{"name": f"Bay {FIRST_BAY + n}", "oldId": FIRST_BAY + n, "color": [1, 1, 1], "pos": formats.rounded(at[i]),
             "rot": timed_runs.turn(into[i]), "scl": list(BAY), "isMultiSpot": False, "spotAmount": 1, "spotOffset": 0,
             "spotDirection": "Left", "spotRotation": 0, "customFields": {"names": [], "types": {}, "values": {}, "tags": []}}
            for n, i in enumerate(keep)]


def problems(root: Path, objects: Sequence[dict]) -> list[str]:
    """What's wrong with a level's cameras and petrol stations, in plain words."""
    of = {o["name"]: o["class"] for o in objects}
    found = [f"{o['name']} flashes no light" for o in objects if o["class"] == "BeamNGTrigger" and of.get(o["speedTrapLightName"]) != "SpotLight"]
    found += [f"{o['name']} has no limit" for o in objects if o["class"] == "BeamNGTrigger" and float(o["speedLimit"]) <= 0]
    path = root / STATIONS_FILE
    for station in json.loads(path.read_text(encoding="utf-8"))["gasStations"] if path.exists() else ():
        found += [f"{station['id']} has no {name}" for pump in station["pumps"] for name, kind in
                  zip(pump, ("BeamNGGameplayArea", "BeamNGPointOfInterest"), strict=True) if of.get(name) != kind]
    return found
