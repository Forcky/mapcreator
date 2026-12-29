"""Several joined roads in one track (`mapcreator network net.json`).

Each road is built by the ordinary stages, in a folder of its own, as if it were a track; what's different is where one
ends on another (`pipeline.joins`). The other road's side-road stub is the junction there, left open, and the road that
ends on it takes over from the stub's last row, at its height, slope and width. The roads are given in order, and one
can only join those before it. Then the finished tracks are put together into one (`pipeline.network_track`).

    <work dir>/<track_id>/roads/<road>/   a work folder for each road, as a single road's
    <work dir>/<track_id>/05_track/       the joined track and its zip

A road's job has nothing about the others in it: `find_joints` sees that it begins or ends at a junction of one before it.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mapcreator.config import Settings
from mapcreator.core import centreline as cl
from mapcreator.core.scene import LocalFrame
from mapcreator.job import Job, Layouts
from mapcreator.pipeline import (joins, mesh_stage, profile_stage, route_stage, scenery_stage, section_stage, track_stage,
                                 validate_stage)
from mapcreator.pipeline.joins import JoinError, Joins
from mapcreator.pipeline.runner import run_stages
from mapcreator.pipeline.workdir import WorkDir

log = logging.getLogger(__name__)

# Once every joint is settled, the rest of each road's build.
BUILD = {"mesh": mesh_stage.run, "scenery": scenery_stage.run, "track": track_stage.run, "validate": validate_stage.run}
MAX_ROADS = 8
ROAD_KEY_MAX = 11  # a road's key is its layout's too, which can have 15 characters, `_dry` included
AT_JUNCTION_M = 1.0  # a road that ends this near another's junction ends at it
SAME_ARM_M = 40.0  # which of a junction's side roads it is: the one that runs with it this far
SAME_ARM_OFF_M = 3.0
ALONG_M = 50.0  # between the points along all the roads that what's judged on the whole network goes by


class Network(BaseModel):
    """The roads of one track, in the order they're built; each but the first joins one before it."""
    model_config = ConfigDict(extra="forbid")

    track_id: str = Field(pattern=r"^[a-z0-9_]{1,32}$")
    roads: list[Job] = Field(min_length=2, max_length=MAX_ROADS)

    @model_validator(mode="after")
    def _roads_fit(self) -> Network:
        keys = [r.track_id for r in self.roads]
        if len(set(keys)) != len(keys):
            raise ValueError("each road needs a track_id of its own")
        if any(len(k) > ROAD_KEY_MAX for k in keys):
            raise ValueError(f"a road's track_id has at most {ROAD_KEY_MAX} characters")
        if any(r.circuit for r in self.roads):
            raise ValueError("a circuit can't be one of a network's roads")
        if any(r.follow_road for r in self.roads):  # its line then leaves the one the others' stubs follow
            raise ValueError("follow_road isn't for a network's roads")
        return self

    def road_jobs(self) -> list[Job]:
        """The roads' jobs as they're built: one way each. The layouts are each road's own (`network_track`)."""
        return [r.model_copy(update={"layouts": Layouts.FORWARD}) for r in self.roads]


def load_network(path: Path) -> Network:
    return Network.model_validate_json(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Joint:
    """Where one road ends on another: the road and which end of it, and the other road and its side road there."""
    road: int
    end: str  # "start" or "finish"
    other: int
    arm: joins.Arm
    name: str | None = None


@dataclass
class Road:
    job: Job
    work: WorkDir
    joints: list[Joint] = field(default_factory=list)  # its own ends'


def roads_of(network: Network, settings: Settings) -> list[Road]:
    root = settings.work_dir / network.track_id / "roads"
    return [Road(j, WorkDir(root / j.track_id)) for j in network.road_jobs()]


def ends_on(xy: np.ndarray, junctions: list[dict]) -> dict | None:
    """The junction (junctions.json of another road) that a road whose line is `xy` starts from, by the side road it
    runs along, or None where it starts elsewhere."""
    s = cl.cumulative(xy)
    at = np.linspace(0.0, min(SAME_ARM_M, float(s[-1])), 9)
    mine = np.column_stack([np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])])
    best = None
    for j in junctions:
        if math.dist(j["xy"], xy[0]) > AT_JUNCTION_M:
            continue
        line = np.asarray(j["line"], float)
        t = cl.cumulative(line)
        its = np.column_stack([np.interp(at, t, line[:, 0]), np.interp(at, t, line[:, 1])])
        off = float(np.hypot(*(its - mine).T).max())
        if off <= SAME_ARM_OFF_M and (best is None or off < best[0]):
            best = off, j
    return best[1] if best is not None else None


def find_joints(lines: list[np.ndarray], junctions: list[list[dict]]) -> list[Joint]:
    """Every joint of the network: each road's ends against the junctions of the roads before it."""
    out = []
    for k, xy in enumerate(lines):
        mine = []
        for end, line in (("start", xy), ("finish", xy[::-1])):
            for other in range(k):
                j = ends_on(line, junctions[other])
                if j is not None:
                    mine.append(Joint(k, end, other, joins.arm(j), j.get("name")))
                    break
        if k and not mine:
            raise JoinError(f"road {k + 1} doesn't start or end at a junction of a road before it")
        out += mine
    return out


def _stub_at(road: Road, arm: joins.Arm, stage: str) -> dict | None:
    """The stub a road has at one of its open side roads, as the section or the mesh stage left it."""
    ids = {j["id"] for j in route_stage.junctions(road.work, road.job) if joins.arm(j) == arm}
    path = road.work.root / stage / section_stage.STUBS
    if not path.exists():
        return None
    return next((s for s in road.work.read_json(stage, section_stage.STUBS)["stubs"] if s["junction"] in ids), None)


def plan_roads(roads: list[Road], settings: Settings,
               told: Callable[[str], None] = lambda text: None) -> list[Joint]:
    """Each road's route, profile and cross-section, with every joint's row settled: the road joined first, then the
    road that starts from its stub. Leaves each road's joins.json as the later stages need it."""
    for r in roads:
        r.work.root.mkdir(parents=True, exist_ok=True)
        (r.work.root / joins.FILE).unlink(missing_ok=True)
        route_stage.run(r.job, settings, r.work)
        told(f"{r.job.track_id}: route")
    lines = [r.work.arrays(route_stage.STAGE, "route.npz")["xy"] for r in roads]
    found = find_joints(lines, [route_stage.junctions(r.work, r.job) for r in roads])
    if len({int(r.work.arrays(route_stage.STAGE, "route.npz")["epsg"]) for r in roads}) > 1:
        raise JoinError("the roads are in different map zones")
    both = np.vstack(lines)
    mid = (both.min(axis=0) + both.max(axis=0)) / 2
    reach = {j: 0 for j in found}  # which of joins.JOIN_M each joint's stub is drawn to
    for k, r in enumerate(roads):
        r.joints = [j for j in found if j.road == k]
        ends = {}
        for j in r.joints:
            row = joins.end_row(_stub_at(roads[j.other], j.arm, section_stage.STAGE))
            ends[j.end] = row if j.end == "start" else row.turned()
        opened = [j for j in found if j.other == k]
        while True:
            Joins(tuple(j.arm for j in opened), ends.get("start"), ends.get("finish"), None, (),
                  tuple(joins.JOIN_M[reach[j]] for j in opened)).write(r.work)
            if ends:
                route_stage.run(r.job, settings, r.work)
            profile_stage.run(r.job, settings, r.work)
            section_stage.run(r.job, settings, r.work)
            missing = [j for j in opened if _stub_at(r, j.arm, section_stage.STAGE) is None]
            if not missing:
                break
            for j in missing:
                reach[j] += 1
                if reach[j] == len(joins.JOIN_M):
                    raise JoinError(f"{j.name or 'a side road'}'s junction on {r.job.track_id} can't be drawn: "
                                    f"{_why(r, j.arm)}")
        told(f"{r.job.track_id}: planned, " + (", ".join(f"{j.end} on {roads[j.other].job.track_id}"
                                                         for j in r.joints) or "its own ends"))
    low = min(float(np.nanmin(r.work.arrays(profile_stage.STAGE, "centreline.npz")["z"])) for r in roads)
    frame = LocalFrame(float(round(mid[0])), float(round(mid[1])), float(math.floor(low)))
    along = tuple((round(float(x), 1), round(float(y), 1)) for line in lines
                  for x, y in cl.resample(line, ALONG_M)[0])
    for r in roads:
        replace(joins.load(r.work), frame=frame, along=along).write(r.work)
    return found


def run(network: Network, settings: Settings, told: Callable[[str], None] = lambda text: None) -> dict:
    """The whole network, from its roads' routes to the joined track, checked as a single road's is."""
    from mapcreator.pipeline import network_track

    roads = roads_of(network, settings)
    found = plan_roads(roads, settings, told)
    for r in roads:
        run_stages(BUILD, list(BUILD), r.job, settings, r.work,
                   on_result=lambda name, result, seconds, r=r: told(f"{r.job.track_id}: {name}, {seconds:.0f} s"))
    check_built(roads, found)
    out = settings.work_dir / network.track_id / network_track.STAGE
    result = network_track.join(network, roads, out)
    told("joined")
    return result | {"checks": network_track.check(network, roads, out)}


def _why(road: Road, arm: joins.Arm) -> str:
    ids = {j["id"] for j in route_stage.junctions(road.work, road.job) if joins.arm(j) == arm}
    path = road.work.root / section_stage.STAGE / section_stage.STUBS
    skipped = json.loads(path.read_text(encoding="utf-8"))["skipped"] if path.exists() else []
    return next((s["reason"] for s in skipped if s["junction"] in ids), "no junction there")


def check_built(roads: list[Road], found: list[Joint]) -> None:
    """After the mesh stage: every joint's stub was drawn, and none was left out by its checks."""
    for j in found:
        if _stub_at(roads[j.other], j.arm, mesh_stage.STAGE) is None:
            raise JoinError(f"{j.name or 'a side road'}'s junction on {roads[j.other].job.track_id} failed its checks")
