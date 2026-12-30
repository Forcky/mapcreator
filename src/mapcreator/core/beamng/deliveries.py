"""A load to take along the road in BeamNG.drive, one of the game's own "delivery" missions: a truck and its trailer stand
coupled at one end, and the load has to reach the other, or a petrol station on the way.

It's there once every piece of the load has been within a ball round the place for a second, however bent it is. The vehicles are the game's
own, named in a list of their own beside the mission, and nothing of the game's is in it.

The files aren't documented; what's in them comes from reading the game's own 39 (version 0.41, December 2026).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mapcreator.core.beamng import formats, timed_runs

KIND, VEHICLES = "delivery", "vehicles.prefab.json"
FILES = ("info.json", VEHICLES, "preview.jpg", "thumbnail.jpg")
LEAST_M = 2000.0  # a shorter road is over before the truck is up to speed
MEDALS = (("gold", 1.15), ("silver", 1.4), ("bronze", 1.8))  # against the time of a driver who loses none (our choice)
WITHIN_M = 8.0  # the load is there this near to its place, at least: the game's own are 1.9 to 30 m
COUNTS_S, LOAD_PART = 1.0, 0.75  # but it has to be there for so long, all of it, and it's no more than so much of the rig's length
OFF_ROAD_M = 5.0
GRAVITY = 9.81
ROLLS = 0.012  # what a heavy vehicle's tyres and the wind take, as a slope (an estimate)
BRAKES = 1.5  # how hard it slows for a bend (m/s²)
EVERY_M = 5.0


@dataclass(frozen=True)
class Rig:
    """Two of the game's vehicles, one behind the other."""
    says: str
    model: str
    config: str
    trailer: str
    load: str
    offset: tuple[float, float, float]  # where the trailer stands from the truck: to the left, back and up (read in the game, coupled)
    stands: float  # how high the truck's own place is over the ground, or a hand more: lower, it falls through
    long_m: float
    watts: float  # for each kilogram of all of it, at the wheels (an estimate)
    leans: float  # how hard it can be driven round a bend (m/s²)
    fastest: float  # m/s
    turns_m: float = 0.0  # the tightest bend in the middle of the road that it gets round, the steepest climb it can start on, and the
    climbs: float = 1.0  # narrowest road it has room on (estimates)
    needs_m: float = 0.0
    swings: tuple[float, float] = (0.0, 0.0)  # or it swings out round a tighter one: the radius of the road's outer edge it takes, and how
    # wide a path it sweeps. For a lorry of 16.5 m the circles of 12.5 and 5.3 m that the EU has every one turn within, and a metre to spare


GOODS = (Rig("a box trailer full of goods", "us_semi", "t83_sleeper", "dryvan", "48ft_19200kg", (-0.86, 9.42, 0.48), 0.8, 19.8, 8, 2.2, 25, 25, 0.07, 6.5, (20, 11)),
         Rig("two containers", "percheron", "xl450_4x2_fifthwheel_M", "eu_trailers", "flatbed3a_container_20ftx2", (-0.71, 3.83, 0.20), 0.75, 16.5, 12.5, 2.8, 25, 16, 0.1,
             5.5, (13.5, 8.2)),
         Rig("a small trailer", "legran", "se_v6_towing_A", "tsfb", "unloaded", (0.0, 6.30, 0.14), 0.25, 9.7, 40, 4.0, 28))
FUEL = Rig("a tanker full of fuel", "us_semi", "t83_longhaul", "tanker", "petroleum_3", (-0.20, 7.96, 0.47), 0.75, 20.0, 6.5, 1.8, 25, 25, 0.06, 6.5, (20, 11))
STEEP_OVER_M = 100.0
NOBODY_COMES_M = 2.6  # a one-way road has no room to spare for a lorry the other way, and needs none


def rig_for(s: np.ndarray, xy: np.ndarray, z: np.ndarray, wide: np.ndarray, one_way: np.ndarray, fuel: bool) -> Rig | None:
    """The heaviest rig that gets along a road as it's driven, `wide` from edge to edge and `one_way` or not at each place: the tanker or
    none, if `fuel` is wanted."""
    at = np.linspace(s[0], s[-1], max(int((s[-1] - s[0]) / EVERY_M), 2) + 1)
    bends, broad = radii(s, xy, at), np.interp(at, s, wide)
    over = min(STEEP_OVER_M, s[-1] - s[0])
    steepest = float((np.interp(at + over, s, z) - np.interp(at, s, z)).max() / over)
    narrowest = float(np.percentile(wide + NOBODY_COMES_M * one_way, 2))  # but for a single bridge

    def gets_round(r: Rig) -> bool:
        return bool(((bends >= r.turns_m) | (bends + broad / 2 >= r.swings[0]) & (broad >= r.swings[1])).all())

    return next((r for r in ((FUEL,) if fuel else GOODS) if steepest <= r.climbs and narrowest >= r.needs_m and gets_round(r)), None)


def seconds(s: np.ndarray, xy: np.ndarray, z: np.ndarray, rig: Rig) -> float:
    """How long a rig takes along a road, given the way it's driven: no faster than its bends, its climbs and its engine let it."""
    at = np.linspace(s[0], s[-1], max(int((s[-1] - s[0]) / EVERY_M), 2) + 1)
    step = at[1] - at[0]
    fast = np.minimum(np.sqrt(rig.leans * radii(s, xy, at)), rig.fastest)
    slope = np.gradient(np.interp(at, s, z), step) + ROLLS
    fast[0] = 1.0
    for i in range(1, len(at)):
        v = fast[i - 1]
        pull = min(rig.watts / max(v, 1.0), 1.5) - GRAVITY * slope[i]
        fast[i] = min(fast[i], np.sqrt(max(v**2 + 2 * pull * step, 1.0)))
    for i in range(len(at) - 2, -1, -1):
        fast[i] = min(fast[i], np.sqrt(fast[i + 1] ** 2 + 2 * BRAKES * step))
    return float((step * 2 / (fast[1:] + fast[:-1])).sum())


def within(s: np.ndarray, xy: np.ndarray, rig: Rig) -> float:
    """How near to the end of a road a load is there, for one that's taken past it as fast as the road lets it."""
    fast = min(float(np.sqrt(rig.leans * radii(s, xy, s[-1:])[0])), rig.fastest)
    return max(WITHIN_M, (fast * COUNTS_S + rig.long_m * LOAD_PART) / 2)


def radii(s: np.ndarray, xy: np.ndarray, at: np.ndarray, over_m: float = 10.0) -> np.ndarray:
    """How tight the road's bends are at some places along it: of the circle through each and the road `over_m` to either side."""
    at = np.clip(at, s[0] + over_m, s[-1] - over_m)  # an end is as bent as what comes before it
    a, b, c = (np.column_stack([np.interp(at + off, s, xy[:, k]) for k in (0, 1)]) for off in (-over_m, 0, over_m))
    ab, bc, ca = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)
    area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2
    return np.minimum(ab * bc * ca / np.maximum(4 * area, 1e-6), 1e5)


def turned(along) -> np.ndarray:
    """The axes of a vehicle that faces `along`, up a hill or down one, a row each: its front is its own -y."""
    ahead = np.asarray(along, float) / np.linalg.norm(along)
    side = np.cross((0, 0, 1), ahead)
    side /= np.linalg.norm(side)
    return np.array([side, -ahead, np.cross(side, -ahead)])


def vehicles(rig: Rig, at: np.ndarray, along: np.ndarray, mirrored: bool = False) -> list[dict]:
    """`vehicles.prefab.json`: the truck and its trailer, the truck on the ground at `at`. `mirrored`: in a level that's turned over
    when it's written, where the trailer stands as far to the truck's other side until then."""
    axes = turned(along)
    truck = np.asarray(at, float) + (0, 0, rig.stands)
    trailer = truck + np.array([-rig.offset[0] if mirrored else rig.offset[0], *rig.offset[1:]]) @ axes
    return [{"class": "SimGroup", "name": "vehicles", "persistentId": "", "groupPosition": "0.000000 0.000000 0.000000"},
            *({"class": "BeamNGVehicle", "internalName": role, "__parent": "vehicles", "position": formats.rounded(place),
               "rotationMatrix": formats.rounded(axes, 6), "jbeam": model, "partConfig": f"vehicles/{model}/{config}.pc", "dataBlock": "default_vehicle"}
              for role, model, config, place in (("player", rig.model, rig.config, truck), ("trailerandcargo", rig.trailer, rig.load, trailer)))]


def start(s: np.ndarray, xy: np.ndarray, z: np.ndarray, long_m: float, within_m: float = 400.0) -> int:
    """Where along a road a rig `long_m` long can stand coupled, as the way it's driven: the first place with road enough behind it
    that's straight and even, or the straightest near the start."""
    best, least = 0, np.inf
    for i in np.flatnonzero((s >= s[0] + long_m + 5) & (s <= min(s[0] + long_m + within_m, (s[0] + s[-1]) / 2)))[::3]:
        behind = np.flatnonzero((s >= s[i] - long_m) & (s <= s[i]))
        a, b = behind[0], i
        way = (xy[b] - xy[a]) / max(np.linalg.norm(xy[b] - xy[a]), 1e-6)
        off = np.abs((xy[behind] - xy[a]) @ np.array([-way[1], way[0]])).max()
        up = np.abs(z[behind] - np.interp(s[behind], s[[a, b]], z[[a, b]])).max()
        out = max(off / 0.3, up / 0.05)
        if out < least:
            best, least = int(i), out
        if out <= 1:
            break
    return best


STARS = {"justFinish": True, "justFinishTime": True, "justFinishTimeSpare": True}  # there, there within `silverTime`, and within `goldTime`


def info(level: str, key: str, name: str, words: str, mark: timed_runs.Gate, end: np.ndarray, within_m: float, takes_s: float, when: int) -> dict:
    """`info.json`. `mark`: where it starts from on the map. The load is there within `within_m` of `end`. `takes_s`: how long a driver
    takes who loses no time."""
    data = {"targetPos": formats.rounded(end), "targetRot": [0, 0, 0, 1], "targetScl": round(within_m, 1), "introMessage": words,
            **{f"{medal}Time": round(takes_s * over) for medal, over in MEDALS}, **{f"{score}Score": 1 for score in ("gold", "silver", "bronze", "exact")},
            "timeLimitActive": False, "availableTime": round(takes_s * 4), "showTimer": True,  # a limit that isn't there would be one of nothing
            "graceTimeActive": False, "graceTime": 5, "minSpeed": 0, "autoCouple": True,
            "showRoute": True, "showDistance": True, "showRouteToTrailer": True, "routeDrivabilityCutoff": 0,
            "presetRouteActive": False, "visibleWaypoints": False}
    about = timed_runs.mission(level, KIND, key, name, words, mark, data, STARS, when)
    about["setupModules"]["vehicles"] = {"enabled": False}  # they're in a list of their own
    return about


def problems(folder: Path, level: str, roads: Sequence[np.ndarray]) -> list[str]:
    """What's wrong with a level's deliveries (`folder` holds one folder for each), in plain words. `roads`: the points of each of
    the level's roads."""
    found = []
    for run in sorted(folder.glob(f"{KIND}/*")):
        missing = [n for n in FILES if not (run / n).is_file()]
        found += [f"the delivery {run.name} has no {n}" for n in missing]
        if missing:
            continue
        about = json.loads((run / FILES[0]).read_text(encoding="utf-8"))
        name, data = about["name"], about["missionTypeData"]
        rig = [json.loads(line) for line in (run / VEHICLES).read_text(encoding="utf-8").splitlines()]
        stand = {o["internalName"]: o["position"] for o in rig if o["class"] == "BeamNGVehicle"}
        if about["startTrigger"]["level"] != level:
            found.append(f"{name} is for another level")
        if "player" not in stand or not any("cargo" in who for who in stand):  # without a load it never ends
            found.append(f"{name} has no truck or no load")
        ends = [*((f"has its {who}", at) for who, at in stand.items()), ("ends", data["targetPos"])]
        found += [f"{name} {what} away from any road" for what, at in ends if timed_runs.off_road(at, roads) > OFF_ROAD_M]
        if data["targetScl"] < 2 or min((np.linalg.norm(np.subtract(at, data["targetPos"])) for at in stand.values()), default=0) < LEAST_M / 4:
            found.append(f"{name} is over where it starts")
    return found
