"""Other cars on the road, keeping left in both directions: the lane lines and settings a track needs for them.

A trial (Dec 2026), in a layout of its own that no ordinary build has: see docs/traffic.md for what it asks of a player,
offline and online, and for the choices behind it.

**Offline** the cars are driven by Custom Shaders Patch's traffic, in a mode of our own (`core.traffic_mode`) or in CSP's
"Traffic" mode. A layout is offered there once its `ui_track.json` has their tags (OWN_TAG, TAG), its
`data/traffic.json` says where the lanes run (`traffic_json`) and its `surfaces.ini` lets new modes use physics
(`surfaces_ini`). That last change is why the layout is separate: CSP's extended physics crash the game without CSP,
and a server compares players' `surfaces.ini` with its own.

**Online** the cars are the server's. AssettoServer reads the lanes from `ai/fast_lane.aip` (`aip`); players' files are
as they were.

**Where the cars drive** (`lane`). On a two-way road, half way between the middle and the left edge, and never further
than half a lane from the middle, so wide shoulders and parking are left alone. With three marked lanes or more
(`core.lane_marks`), in the leftmost one going their way. Along a one-way road or a roundabout, in the direction it runs
only: the oncoming lane stops there and starts again after it (`oncoming`).

**How fast** (`speeds`). CSP gives each driver between 0.6 and 1.0 of the speed written here. So that's OVER times the
road's limit, or what keeps the fastest driver at LATERAL m/s2 in the bend, braking for it at BRAKE m/s2. CSP also slows
each a little as they turn, which is allowed for (`TURN_M`). By itself it would take a 40 m bend at nearly the limit, so
every lower speed is written as an area over that direction's lane alone (`areas`).

The file's form was read from CSP's published traffic tool (THIRD_PARTY_NOTICES.md, "Format references"), which this
shares no code with.
"""

from __future__ import annotations

import io
import json
import re
import struct
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import grey_opening, uniform_filter1d

from mapcreator.core import ai_line, package
from mapcreator.core.lane_marks import MAX_LANE_M
from mapcreator.core.layout import HOTLAP_BEFORE_GATE_M, SPAWN_BEFORE_GATE_M, SPAWN_HEIGHT_M, RoadModel
from mapcreator.core.scene import LocalFrame

LAYOUT = "traffic"
TAG = "traffic-planner-ready"  # CSP's own Traffic mode lists tracks with this one...
OWN_TAG = "two-way-traffic"  # ...and ours (`core.traffic_mode`) those with this one
TRAFFIC_JSON = "traffic.json"
AIP = "fast_lane.aip"

WITH, ONCOMING = "With the player", "Oncoming"  # the lanes' names; our mode tells them apart by these

POINT_M = 5.0  # between a lane's points; the game puts its own every 3 m along a smooth curve through them
END_M = 5.0  # a lane stops this far from the road's end, short of its end wall
CLEAR_AHEAD_M = 10.0  # the player's own lane starts this far past the start gate, so no car comes from behind them
MIN_LANE_M = 300.0  # a shorter piece of lane isn't worth having: no car starts within 60 m of a lane's end

CAR_HALF_M = 0.95  # half a car's width, with its mirrors
WANDER_M = 0.5  # CSP moves each car up to this far to either side of its lane, times an area's `spreadMult`
WANDER_STEP = 0.25
EASE_M = 40.0  # a change of lane position is spread over this
ONE_LANE_M = 5.5  # a one-way road narrower than this is one lane, driven down its middle
# Two cars pass with 0.3 m to spare where each half of the road is this wide. A road narrower than that for more than
# NARROW_SHARE of its length isn't one for two-way traffic.
NARROW_HALF_M = 2 * CAR_HALF_M + 0.6
NARROW_SHARE = 0.05

DEFAULT_LIMIT_KMH = 80.0  # as the roadside furniture's, where nothing says
UNSEALED_LIMIT_KMH = 60.0
OVER = 1.15  # so the average driver is a little under the limit, not a fifth under it, and the slowest at 0.7 of it
LATERAL = 3.6  # m/s2, the fastest driver's in a bend; the average driver's is about 2.3 (estimates)
TURN_M = 8.0  # CSP divides a car's speed by 1 + this over the radius it's turning at
BRAKE = 2.0  # m/s2, slowing for a bend (estimate)
SPEED_STEP_KMH = 5
SPEED_LEAST_KMH = 20
SPEED_HOLD_M = 30.0  # a faster stretch between two slower ones, shorter than this, isn't one

SHAPE_M = 60.0  # an area's shapes are cut at this length...
SHAPE_RISE_M = 8.0  # ...and at this much climb: a shape only holds what is within 10 m of its first point's height
SHAPE_HALF_M = 1.1  # to either side of the lane, so it never holds the other direction's

# Where the player starts, by session: metres before the start gate. The rest of the grid stays where it was.
SPAWNS = {"AC_PIT_0": SPAWN_BEFORE_GATE_M, "AC_START_0": SPAWN_BEFORE_GATE_M, "AC_HOTLAP_START_0": HOTLAP_BEFORE_GATE_M}

# The kinds of lane the game's own editor starts with; ours are MAIN, with the road's limit.
ROLES = (("Parking", -8, 40), ("Secondary", -4, 60), ("Main", 0, 80), ("Highway", 4, 90))
MAIN = 3


class NoTraffic(ValueError):
    """This road can't have two-way traffic. The message says why, for the person who asked for it."""


@dataclass
class Lane:
    """One line of traffic, in the order it's driven."""
    name: str
    oncoming: bool
    d: np.ndarray  # metres along the road, in this lane's own direction
    offset: np.ndarray  # metres left of the centreline, seen by its drivers
    pos: np.ndarray  # (n, 3), AC axes, on the road
    speed: np.ndarray  # km/h, the limit the cars are given (`speeds`)
    wander: np.ndarray  # 0..1: how much of WANDER_M there's room for

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.pos[:, [0, 2]], axis=0).T).sum())


def reversed_road(road: RoadModel) -> RoadModel:
    """The same road as the traffic coming the other way sees it."""
    return RoadModel.from_arrays(road.d, np.column_stack([road.e, road.n]), road.z, road.heading, road.curvature,
                                 road.grade, road.half_left, road.half_right, road.slope_left, road.slope_right,
                                 reverse=True)


def reversed_stretches(stretches: Sequence[dict], length: float) -> list[dict]:
    """`lane_marks.plan`'s stretches, seen from the other end."""
    return [{"from_m": length - st["to_m"], "to_m": length - st["from_m"],
             "lanes": [(-d, turns) for d, turns in reversed(st["lanes"])]} for st in reversed(stretches)]


def two_way(tags: Mapping) -> bool:
    """Whether a way carries traffic both ways, by its OpenStreetMap tags."""
    return (str(tags.get("oneway") or "no") not in ("yes", "true", "1", "-1", "reversible")
            and tags.get("junction") not in ("roundabout", "circular")
            and tags.get("highway") not in ("motorway", "motorway_link"))


def offsets(road: RoadModel, both: np.ndarray, stretches: Sequence[dict] = ()) -> np.ndarray:
    """How far left of the centreline the cars going `road`'s way drive, at each station. `both`: where the road is
    two-way; `stretches`: those with three marked lanes or more, lanes from the left."""
    left, right = np.asarray(road.half_left, float), np.asarray(road.half_right, float)
    width, middle = left + right, (left - right) / 2
    alone = np.where(width < ONE_LANE_M, middle, middle + np.minimum(width / 2, MAX_LANE_M) / 2)
    out = np.where(both, np.minimum(left, MAX_LANE_M) / 2, alone)
    for st in stretches:
        ours = [k for k, (d, _) in enumerate(st["lanes"]) if d > 0]
        if ours:
            here = (road.d >= st["from_m"]) & (road.d <= st["to_m"])
            n = len(st["lanes"])
            lane = np.minimum(width / n, MAX_LANE_M)
            out[here] = (middle + (n / 2 - ours[0] - 0.5) * lane)[here]
    size = max(round(EASE_M / 2 / float(road.d[1] - road.d[0])), 1)
    return uniform_filter1d(uniform_filter1d(out, size, mode="nearest"), size, mode="nearest")


def speeds(road: RoadModel, limit: np.ndarray) -> np.ndarray:
    """The limit to give the cars at each station, km/h, in whole steps of SPEED_STEP_KMH. `limit`: the road's, NaN
    where it isn't known."""
    limit = np.where(np.isfinite(limit), limit, DEFAULT_LIMIT_KMH)
    bend = np.maximum(np.abs(road.curvature), 1e-6)
    v = np.minimum(np.sqrt(LATERAL / bend) * (1.0 + TURN_M * bend), OVER * limit / 3.6).tolist()
    step = np.diff(road.d).tolist()
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], (v[i + 1] ** 2 + 2 * BRAKE * step[i]) ** 0.5)
    steps = np.floor(np.array(v) * 3.6 / SPEED_STEP_KMH + 1e-6) * SPEED_STEP_KMH
    size = max(round(SPEED_HOLD_M / float(road.d[1] - road.d[0])), 1)
    # Padded, so a short run at either end of the road is a short run too.
    held = grey_opening(np.pad(steps, size, mode="edge"), size)[size:-size]
    return np.maximum(held, SPEED_LEAST_KMH)


def lane(road: RoadModel, frame: LocalFrame, a: float, b: float, limit: np.ndarray, both: np.ndarray,
         stretches: Sequence[dict] = (), *, name: str, oncoming: bool = False) -> Lane:
    """The lane of the cars going `road`'s way from `a` to `b` metres along it."""
    offset, speed = offsets(road, both, stretches), speeds(road, limit)
    d = np.linspace(a, b, max(round((b - a) / POINT_M), 1) + 1)

    def at(values):
        return np.interp(d, road.d, values)

    off, heading = at(offset), at(np.unwrap(road.heading))
    fall = np.where(off >= 0, at(road.slope_left), at(road.slope_right))
    pos = frame.to_ac(at(road.e) - np.sin(heading) * off, at(road.n) + np.cos(heading) * off,
                      at(road.z) - fall * np.abs(off))
    room = np.minimum(at(road.half_left) - off, np.where(at(both.astype(float)) > 0.5, off, at(road.half_right) + off))
    wander = np.clip((room - CAR_HALF_M) / WANDER_M, 0.0, 1.0)
    nearest = np.clip(np.searchsorted(road.d, d - 1e-9), 0, len(road.d) - 1)
    return Lane(name, oncoming, d, off, pos, speed[nearest], np.floor(wander / WANDER_STEP + 1e-6) * WANDER_STEP)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """The first and last index of each run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, int), [0]])))
    return [(int(a), int(b) - 1) for a, b in edges.reshape(-1, 2)]


def lanes(road: RoadModel, frame: LocalFrame, limit: np.ndarray, limit_oncoming: np.ndarray, both: np.ndarray,
          stretches: Sequence[dict] = ()) -> list[Lane]:
    """The traffic on a layout's `road`: one lane along with the player, and the oncoming ones, one for each stretch of
    two-way road. The limits, `both` (where the road is two-way) and `stretches` are by the layout's own stations.

    Raises `NoTraffic` for a road too narrow for two cars to pass, or with no two-way stretch long enough."""
    if road.closed:
        raise NoTraffic("two-way traffic is for roads with two ends, not circuits")
    both = np.asarray(both, bool)
    narrow = both & (np.minimum(road.half_left, road.half_right) < NARROW_HALF_M)
    if narrow.sum() > NARROW_SHARE * len(narrow):
        raise NoTraffic(f"{100 * narrow.mean():.0f}% of this road is under {2 * NARROW_HALF_M:.1f} m wide, too narrow "
                        "for two cars to pass")
    first, last = road.start_m + CLEAR_AHEAD_M, road.length - END_M
    out = [lane(road, frame, first, last, limit, both, stretches, name=WITH)]
    back = reversed_road(road)
    args = (np.asarray(limit_oncoming, float)[::-1], both[::-1], reversed_stretches(stretches, road.length))
    pieces = [(max(float(back.d[a]), END_M), min(float(back.d[b]), road.length - END_M)) for a, b in _runs(both[::-1])]
    pieces = [(a, b) for a, b in pieces if b - a >= MIN_LANE_M]
    if not pieces:
        raise NoTraffic(f"no stretch of this road carries traffic both ways for {MIN_LANE_M:.0f} m")
    for k, (a, b) in enumerate(pieces, 1):
        out.append(lane(back, frame, a, b, *args, name=f"{ONCOMING} {k}", oncoming=True))
    return out


def areas(found: Sequence[Lane], limit_kmh: float) -> list[dict]:
    """The areas that hold the cars to `Lane.speed` and `Lane.wander`: one for each pair of them, with a strip over the
    lane for each stretch it covers. None where that's `limit_kmh`, the lanes' own, and the whole WANDER_M."""
    shapes: dict[tuple[int, float], list] = {}
    for ln in found:
        left = np.gradient(ln.pos[:, [0, 2]], axis=0)
        left = np.column_stack([left[:, 1], -left[:, 0]]) / np.maximum(np.hypot(*left.T), 1e-9)[:, None]
        n, a = len(ln.d), 0
        while a < n - 1:
            key, b = (int(ln.speed[a]), float(ln.wander[a])), a + 1
            while (b < n - 1 and (int(ln.speed[b]), float(ln.wander[b])) == key and ln.d[b + 1] - ln.d[a] <= SHAPE_M
                   and abs(ln.pos[b + 1, 1] - ln.pos[a, 1]) <= SHAPE_RISE_M):
                b += 1
            if key[0] < limit_kmh or key[1] < 1.0:
                edge = [np.column_stack([ln.pos[a:b + 1, 0] + side * SHAPE_HALF_M * left[a:b + 1, 0],
                                         ln.pos[a:b + 1, 1],
                                         ln.pos[a:b + 1, 2] + side * SHAPE_HALF_M * left[a:b + 1, 1]])
                        for side in (1, -1)]
                shapes.setdefault(key, []).append(np.vstack([edge[0], edge[1][::-1]]).round(2).tolist())
            a = b
    return [{"name": f"{speed} km/h", "id": k, "shapes": s,
             "params": {"customSpeedLimit": True, "speedLimit": speed, "spreadMult": wander,
                        "allowLaneChanges": False, "allowUTurns": False}}
            for k, ((speed, wander), s) in enumerate(sorted(shapes.items()), 1)]


def traffic_json(found: Sequence[Lane]) -> str:
    """`data/traffic.json`. No lane may be changed or turned round in: a car held up would pull out into the oncoming
    lane, which the game allows unless it's told not to."""
    limit = int(max(ln.speed.max() for ln in found))
    data = {
        "lanes": [{"name": ln.name, "id": k, "loop": False, "role": MAIN, "priorityOffset": 0,
                   "points": ln.pos.round(2).tolist(), "params": {"allowUTurns": False, "allowLaneChanges": False}}
                  for k, ln in enumerate(found, 1)],
        "intersections": [],
        "areas": areas(found, limit),
        "rules": {"laneRoles": [{"name": name, "priority": priority, "speedLimit": limit if k == MAIN else speed}
                                for k, (name, priority, speed) in enumerate(ROLES, 1)]},
    }
    return json.dumps(data, separators=(",", ":"))


def surfaces_ini(text: str) -> str:
    """A layout's `surfaces.ini`, letting CSP's new modes use physics. Tools and track scripts stay shut out."""
    out, n = re.subn(r"(\[SURFACE_0\][^\[]*?\bWAV_PITCH=)[^\r\n]*", r"\1extended-0", text, count=1)
    if n != 1:
        raise ValueError("no WAV_PITCH in SURFACE_0")
    return out.rstrip() + package.CRLF * 2 + package.ini([("_SCRIPTING_PHYSICS", {"ALLOW_NEW_MODE_SCRIPTS": "1"})])


def ui_track_json(text: str) -> str:
    """The layout's `ui_track.json` from the ordinary layout's."""
    ui = json.loads(text)
    ui["name"] += " with traffic"
    ui["tags"] = [*ui.get("tags", []), TAG, OWN_TAG]
    ui["description"] = ("Other cars on the road, keeping left in both directions. In Content Manager, pick the "
                         "Country traffic mode and this layout. Offline only. " + ui["description"])
    ui.pop("priority", None)
    return json.dumps(ui, indent=2)


def spawns(road: RoadModel, frame: LocalFrame, both: np.ndarray,
           stretches: Sequence[dict] = ()) -> dict[str, np.ndarray]:
    """The player's own places (SPAWNS), in their lane and clear of what comes the other way, by dummy name, in AC
    axes. An ordinary layout has them on the centreline."""
    offset = offsets(road, np.asarray(both, bool), stretches)
    out = {}
    for name, before_m in SPAWNS.items():
        d = road.start_m - before_m
        p, off = road.at(d), float(np.interp(d, road.d, offset))
        fall = p["slope_left"] if off >= 0 else p["slope_right"]
        out[name] = frame.to_ac(p["e"] - np.sin(p["heading"]) * off, p["n"] + np.cos(p["heading"]) * off,
                                p["z"] - fall * abs(off) + SPAWN_HEIGHT_M)
    return out


def move_dummies(kn5: bytes, places: Mapping[str, np.ndarray]) -> bytes:
    """A KN5 with these dummies moved, each keeping the way it faces. (`core.kn5`: a dummy is its class, name, number of
    children and whether it's active, then its 4x4 matrix, whose last row is where it stands.)"""
    out = bytearray(kn5)
    for name, pos in places.items():
        head = struct.pack("<ii", 1, len(name)) + name.encode("ascii") + struct.pack("<iB", 0, 1)
        at = out.find(head)
        if at < 0 or out.find(head, at + 1) >= 0:
            raise ValueError(f"expected one dummy named {name}")
        struct.pack_into("<3f", out, at + len(head) + 48, *(float(x) for x in pos))
    return bytes(out)


def aip(found: Sequence[Lane], track_id: str, version: str) -> bytes:
    """`ai/fast_lane.aip` for AssettoServer: a zip with an AI line for each lane, and whose track it is. The server
    works out its cars' speeds itself, from the radius in these lines, up to its own `MaxSpeedKph`."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z, tempfile.TemporaryDirectory() as tmp:
        for k, ln in enumerate(found):
            name = "fast_lane.ai" if k == 0 else f"fast_lane{k + 1}.ai"
            ai_line.write(Path(tmp) / name, _spline(ln))
            z.writestr(zipfile.ZipInfo(name), (Path(tmp) / name).read_bytes(), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("config.yml"), f"Track: {track_id}\nAuthor: mapcreator\nVersion: {version}\n")
    return out.getvalue()


def _spline(ln: Lane) -> ai_line.AiLine:
    """A lane as an AI line."""
    pos = ln.pos + [0.0, ai_line.LIFT_M, 0.0]
    step = np.linalg.norm(np.diff(ln.pos, axis=0), axis=1)
    forward = np.gradient(ln.pos, axis=0)
    forward /= np.linalg.norm(forward, axis=1)[:, None]
    # In AC's axes (x east, z south) a heading grows to the right.
    heading = np.unwrap(np.arctan2(forward[:, 2], forward[:, 0]))
    turn = np.gradient(heading, np.concatenate([[0.0], np.cumsum(step)]))
    extra = np.zeros((len(pos), ai_line.EXTRA_FIELDS))
    extra[:, 0] = ln.speed / 3.6
    extra[:, 4] = np.clip(1.0 / np.maximum(np.abs(turn), 1e-3), 1.0, 1000.0)
    extra[:, 5], extra[:, 6] = MAX_LANE_M / 2, MAX_LANE_M / 2
    extra[:, 8] = np.where(turn > 0, -1.0, 1.0)  # + to the left, as `ai_line.build` has it
    extra[:, 10] = 1.0
    extra[:, 12] = np.append(step, step[-1])
    extra[:, 13:16] = forward
    extra[:, 17] = forward[:, 1]
    return ai_line.AiLine(pos=pos, length=np.concatenate([[0.0], np.cumsum(step)]), extra=extra)
