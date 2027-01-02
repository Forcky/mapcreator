"""Several joined roads in one track (`mapcreator network net.json`).

Each road is built by the ordinary stages, in a folder of its own, as if it were a track; what's different is where one
ends on another (`pipeline.joins`). The other road's side-road stub is the junction there, left open, and the road that
ends on it takes over from the stub's last row, at its height, slope and width. The roads are given in order, and one
can only join those before it. Then the finished tracks are put together into one (`pipeline.network_track`).

    <work dir>/<track_id>/roads/<road>/   a work folder for each road, as a single road's
    <work dir>/<track_id>/05_track/       the joined track and its zip

A road's job has nothing about the others in it: `find_joints` sees that it begins or ends at a junction of one before it.
Its end needn't be on the junction to the metre. One drawn from somewhere along an earlier road, or from a little way up
the side road, is moved to the junction (`joined_job`).
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import shapely
from pydantic import BaseModel, ConfigDict, Field, model_validator
from shapely import ops

from mapcreator.config import Settings
from mapcreator.core import centreline as cl
from mapcreator.core import road_joints
from mapcreator.core.road_joints import NEAR_END_M, ON_ROAD_M
from mapcreator.core.scene import LocalFrame
from mapcreator.job import Job, Layouts, Waypoint
from mapcreator.pipeline import (joins, mesh_stage, profile_stage, route_stage, scenery_stage, section_stage, track_stage,
                                 validate_stage)
from mapcreator.pipeline.joins import JoinError, Joins
from mapcreator.pipeline.runner import run_stages
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.regions import job_region

log = logging.getLogger(__name__)

# Once every joint is settled, the rest of each road's build.
BUILD = {"mesh": mesh_stage.run, "scenery": scenery_stage.run, "track": track_stage.run, "validate": validate_stage.run}
MAX_ROADS = 8
ROAD_KEY_MAX = 11  # a road's key is its layout's too, which can have 15 characters, `_dry` included
AT_JUNCTION_M = 1.0  # a road that ends this near another's junction ends at it
SAME_ARM_M = 40.0  # which of a junction's side roads it is: the one that runs with it this far
SAME_ARM_OFF_M = 3.0
KEEP_M = 10.0  # the points this much further on are kept when an end is moved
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


def of_job(job: Job) -> Network:
    """A job's own road and those joined to it (`Job.joined`), each with the job's options."""
    roads = [(job.waypoints, job.guide), *((r.waypoints, r.guide) for r in job.joined or ())]
    return Network(track_id=job.track_id, roads=[
        job.model_copy(update={"track_id": f"road_{k}", "waypoints": waypoints, "guide": guide, "joined": None})
        for k, (waypoints, guide) in enumerate(roads, 1)])


# Why a side road can't be the junction (the reasons `core.stubs` and `core.junctions` leave one out for), in words.
WHY = {"overlaps": "another side road is too close to it", "joins": "another side road is too close to it",
       "paired": "it's one half of a divided road", "near_route": "it runs too close beside the road it leaves",
       "road_end": "it's too close to the road's start or finish", "route_end": "it's too close to the road's start or finish",
       "timing_gate": "it's where the timing line has to go", "roundabout": "it's at a roundabout",
       "shallow": "it leaves at too shallow an angle", "ramp": "it's a slip lane", "parallel": "it's a slip lane",
       "grade_separated": "it's at a bridge or a tunnel"}
TOO_TIGHT = "its corner is too tight to draw"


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
    xy: tuple[float, float] | None = None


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


def find_joints(lines: list[np.ndarray], junctions: list[list[dict]], names: list[str] | None = None) -> list[Joint]:
    """Every joint of the network: each road's ends against the junctions of the roads before it."""
    names = names or [f"road {k + 1}" for k in range(len(lines))]
    out = []
    for k, xy in enumerate(lines):
        mine = []
        for end, line in (("start", xy), ("finish", xy[::-1])):
            for other in range(k):
                j = ends_on(line, junctions[other])
                if j is not None:
                    mine.append(Joint(k, end, other, joins.arm(j), j.get("name"), tuple(j["xy"])))
                    break
        if k and not mine:
            raise JoinError(f"{names[k]} doesn't start or finish at a junction of a road before it", kind="no_join",
                            xy=tuple(xy[0]))
        out += mine
    return out


def begins_at(xy: np.ndarray, lines: list[np.ndarray], junctions: list[dict]) -> tuple[dict, float] | None:
    """The junction of an earlier road that a road whose line is `xy` is meant to start from, and how far along it that
    is: where it leaves the earlier roads (`lines`), if it runs along them first; or one within NEAR_END_M, ahead of its
    start, or behind it (less than 0) down the side road it starts on. None where there's none."""
    line, roads = shapely.LineString(xy), shapely.MultiLineString(lines)
    best = None
    for j in junctions:
        here = shapely.Point(j["xy"])
        if line.distance(here) <= ON_ROAD_M:
            at = line.project(here)
            before = ops.substring(line, 0.0, at)
            if at >= line.length - 1.0 or before.difference(roads.buffer(ON_ROAD_M)).length > NEAR_END_M:
                continue
            rest = np.vstack([j["xy"], np.asarray(ops.substring(line, at, line.length).coords)[1:]])
        else:
            arm, start = shapely.LineString(j["line"]), shapely.Point(xy[0])
            at = -arm.project(start)
            if arm.distance(start) > ON_ROAD_M or at < -NEAR_END_M:
                continue
            rest = np.vstack([np.asarray(ops.substring(arm, 0.0, -at).coords)[:-1], xy])
        if ends_on(rest, [j]) is not None and (best is None or at > best[1]):
            best = j, at
    return best


def _starting_at(job: Job, xy: np.ndarray, place: Waypoint, at: float, to_xy) -> Job:
    """`job`, whose road is `xy`, starting at `place`, `at` metres along it: without the points before that."""
    line = shapely.LineString(xy)

    def beyond(p: Waypoint) -> bool:
        return line.project(shapely.Point(to_xy.transform(p.lon, p.lat))) > at + KEEP_M

    last = len(job.waypoints) - 1
    k = next((i for i in range(1, last) if beyond(job.waypoints[i])), last)
    changed: dict = {"waypoints": [place, *job.waypoints[k:]]}
    if job.guide is not None:
        changed["guide"] = [[p for leg in job.guide[:k] for p in leg if beyond(p)], *job.guide[k:]]
    return job.model_copy(update=changed)


def _turned(job: Job) -> Job:
    guide = None if job.guide is None else [leg[::-1] for leg in job.guide[::-1]]
    return job.model_copy(update={"waypoints": job.waypoints[::-1], "guide": guide})


def joined_job(job: Job, xy: np.ndarray, lines: list[np.ndarray], junctions: list[dict]) -> Job:
    """`job`, whose road is `xy`, with each of its ends that's meant for a junction of an earlier road (`begins_at`) on
    it. The same job where they already are."""
    region = job_region(job.waypoints)
    to_xy, to_lonlat = region.to_xy(), region.to_lonlat()
    moved = job
    for _ in range(2):  # its start, then, turned round, its finish
        found = begins_at(xy, lines, junctions)
        if found is not None and math.dist(found[0]["xy"], xy[0]) > AT_JUNCTION_M:
            lon, lat = to_lonlat.transform(*found[0]["xy"])
            moved = _starting_at(moved, xy, Waypoint(lon=round(lon, 7), lat=round(lat, 7)), found[1], to_xy)
        moved, xy = _turned(moved), xy[::-1]
    return job if moved == job else moved


def check_apart(lines: list[np.ndarray], found: list[Joint], names: list[str]) -> None:
    """Raise unless each road keeps off those before it but where they join (`road_joints.meets`)."""
    for k, xy in enumerate(lines):
        met = road_joints.meets(xy, {j.end for j in found if j.road == k}, lines[:k])
        if met is None:
            continue
        other, spot, end = met
        if end is not None:
            raise JoinError(f"{names[k]}'s {end} is on {names[other]}, but there's no junction there that can join them",
                            xy=spot)
        raise JoinError(f"{names[k]} crosses or runs along {names[other]} away from where they join",
                        kind="crosses_joined", xy=spot)


def _stub_at(road: Road, arm: joins.Arm, stage: str) -> dict | None:
    """The stub a road has at one of its open side roads, as the section or the mesh stage left it."""
    ids = {j["id"] for j in route_stage.junctions(road.work, road.job) if joins.arm(j) == arm}
    path = road.work.root / stage / section_stage.STUBS
    if not path.exists():
        return None
    return next((s for s in road.work.read_json(stage, section_stage.STUBS)["stubs"] if s["junction"] in ids), None)


def _called(road: Road, number: int) -> str:
    """A road in a message for the person who drew it: "Road 2 (Strickland Avenue)"."""
    names: dict[str, float] = {}
    for run in road.work.read_json(route_stage.STAGE, "runs.json"):
        if name := run["tags"].get("name"):
            names[name] = names.get(name, 0.0) + run["to_m"] - run["from_m"]
    return f"Road {number}" + (f" ({max(names, key=names.get)})" if names else "")


def _too_short(name: str, xy: np.ndarray, error: route_stage.RouteTooShort, ends: int) -> JoinError:
    """Why one of the roads is too short, by its name, where `error` says only how long what was left of it is. `xy` is
    its line from junction to junction and `ends` how many of its ends are joined, whose corners take their part of it."""
    need, left = route_stage.MIN_LENGTH_M, error.length_m or 0.0
    whole = float(cl.cumulative(xy)[-1])
    lines = f"at least {need:.0f} m has to be left for its start and finish lines"
    why = (f"it's {whole:.0f} m long, the junction{'s' if ends > 1 else ''} it's joined at take{'' if ends > 1 else 's'} "
           f"{whole - left:.0f} m of that, and {lines}" if ends else
           f"it's {left:.0f} m long, and a track needs at least {need:.0f} m of road for its start and finish lines")
    middle = shapely.LineString(xy).interpolate(0.5, normalized=True)
    return JoinError(f"{name} is too short: {why}. Make it {joins.long_enough(whole - left + need)} or longer",
                     kind="joined_too_short", xy=(middle.x, middle.y))


def plan_roads(roads: list[Road], settings: Settings, told: Callable[[str], None] = lambda text: None,
               max_length_km: float | None = None) -> list[Joint]:
    """Each road's route, profile and cross-section, with every joint's row settled: the road joined first, then the
    road that starts from its stub. Leaves each road's joins.json as the later stages need it. `max_length_km` is for
    all of them together."""
    try:
        return _plan_roads(roads, settings, told, max_length_km)
    except JoinError as e:
        raise route_stage.locate(e, job_region(roads[0].job.waypoints).to_lonlat(), ())  # so the page can mark where


def _plan_roads(roads: list[Road], settings: Settings, told: Callable[[str], None],
                max_length_km: float | None) -> list[Joint]:
    lines, junctions, names = [], [], []
    for r in roads:
        r.work.root.mkdir(parents=True, exist_ok=True)
        (r.work.root / joins.FILE).unlink(missing_ok=True)
        if job_region(r.job.waypoints).epsg != job_region(roads[0].job.waypoints).epsg:
            raise JoinError("The roads are in different map zones", kind="no_join")
        route_stage.run(r.job, settings, r.work)
        xy = r.work.arrays(route_stage.STAGE, "route.npz")["xy"]
        if lines:
            job = joined_job(r.job, xy, lines, [j for js in junctions for j in js])
            if job is not r.job:
                r.job = job
                route_stage.run(job, settings, r.work)
                xy = r.work.arrays(route_stage.STAGE, "route.npz")["xy"]
        lines.append(xy)
        junctions.append(route_stage.junctions(r.work, r.job))
        names.append(_called(r, len(names) + 1))
        told(f"{r.job.track_id}: route")
    found = find_joints(lines, junctions, names)
    check_apart(lines, found, names)
    length_km = sum(float(cl.cumulative(xy)[-1]) for xy in lines) / 1000
    if max_length_km is not None and length_km > max_length_km:
        raise JoinError(f"The roads are {length_km:.1f} km long together; the limit is {max_length_km:g} km",
                        kind="joined_too_long")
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
            try:
                if ends:
                    route_stage.run(r.job, settings, r.work)
                profile_stage.run(r.job, settings, r.work)
            except route_stage.RouteTooShort as e:
                raise _too_short(names[k], lines[k], e, len(ends)) from e
            section_stage.run(r.job, settings, r.work)
            missing = [j for j in opened if _stub_at(r, j.arm, section_stage.STAGE) is None]
            if not missing:
                break
            for j in missing:
                reach[j] += 1
                if reach[j] == len(joins.JOIN_M):
                    raise JoinError(f"{names[j.road]} can't join {names[k]} at {j.name or 'the marked spot'}: "
                                    f"{_why(r, j.arm)}", xy=j.xy)
        told(f"{r.job.track_id}: planned, " + (", ".join(f"{j.end} on {roads[j.other].job.track_id}"
                                                         for j in r.joints) or "its own ends"))
    low = min(float(np.nanmin(r.work.arrays(profile_stage.STAGE, "centreline.npz")["z"])) for r in roads)
    frame = LocalFrame(float(round(mid[0])), float(round(mid[1])), float(math.floor(low)))
    along = tuple((round(float(x), 1), round(float(y), 1)) for line in lines
                  for x, y in cl.resample(line, ALONG_M)[0])
    for r in roads:
        replace(joins.load(r.work), frame=frame, along=along).write(r.work)
    return found


def run(network: Network, settings: Settings, told: Callable[[str], None] = lambda text: None, *,
        on_stage: Callable[[str], None] = lambda name: None, max_length_km: float | None = None) -> dict:
    """The whole network, from its roads' routes to the joined track, checked as a single road's is. `on_stage` is told
    of each stage by a single road's names, each once: all the roads' routes, then all their meshes and scenery."""
    from mapcreator.pipeline import network_track

    roads = roads_of(network, settings)
    on_stage("route")
    found = plan_roads(roads, settings, told, max_length_km)
    on_stage("mesh")
    tight = None
    for k, r in enumerate(roads, 1):
        done = run_stages(BUILD, list(BUILD), r.job, settings, r.work,
                          on_result=lambda name, result, seconds, r=r: told(f"{r.job.track_id}: {name}, {seconds:.0f} s"))
        if tight is None and done["validate"].get("tight_bend"):
            tight = {**done["validate"]["tight_bend"], "road": k}
    check_built(roads, found)
    on_stage("track")
    out = settings.work_dir / network.track_id / network_track.STAGE
    result = network_track.join(network, roads, out)
    told("joined")
    on_stage("validate")
    result |= {"region": job_region(roads[0].job.waypoints).key, "roads": len(roads)}
    if tight is not None:
        result["tight_bend"] = tight
    result["checks"] = network_track.check(network, roads, out)
    first = roads[0].job
    if first.beamng:
        from mapcreator.pipeline import beamng_level

        # The joined track has a layout a road, one way. The game's level can have both ways of each, from the same meshes.
        for r in roads:
            track_stage.run(r.job.model_copy(update={"layouts": Layouts.BOTH}), settings, r.work)
        result["beamng"] = beamng_level.run(first.model_copy(update={"track_id": network.track_id}), settings,
                                            WorkDir(settings.work_dir / network.track_id), roads)
    return result


def _why(road: Road, arm: joins.Arm) -> str:
    ids = {j["id"] for j in route_stage.junctions(road.work, road.job) if joins.arm(j) == arm}
    path = road.work.root / section_stage.STAGE / section_stage.STUBS
    skipped = json.loads(path.read_text(encoding="utf-8"))["skipped"] if path.exists() else []
    reason = next((s["reason"] for s in skipped if s["junction"] in ids), None)
    return "there's no junction there" if reason is None else WHY.get(reason, TOO_TIGHT)


def check_built(roads: list[Road], found: list[Joint]) -> None:
    """After the mesh stage: every joint's stub was drawn, and none was left out by its checks."""
    for j in found:
        if _stub_at(roads[j.other], j.arm, mesh_stage.STAGE) is None:
            raise route_stage.locate(
                JoinError(f"{_called(roads[j.road], j.road + 1)} can't join {_called(roads[j.other], j.other + 1)}: "
                          f"{TOO_TIGHT}", xy=j.xy), job_region(roads[0].job.waypoints).to_lonlat(), ())
