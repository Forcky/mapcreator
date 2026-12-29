"""The build job: the only input the pipeline accepts, from the CLI or the hosted queue.

Deliberately numbers, enums and booleans only. Nothing here may become a URL,
a path or a shell argument, so a job from the public can't steer the worker
anywhere except to a stretch of road.
"""

from __future__ import annotations

import json
import math
import re
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_WAYPOINTS = 25
# A waypoint further than this from any drivable road is refused when the route is built.
MAX_SNAP_M = 150.0
# A job's guide (`Job.guide`): at most this many points in all.
MAX_GUIDE_POINTS = 600
# With fewer points than this the way back from the last to the first is the way out again.
MIN_CIRCUIT_POINTS = 3
# Several joined roads in one track (`Job.joined`): at most this many, and this far in all.
MAX_JOINED_ROADS = 6
MAX_JOINED_KM = 40.0
EARTH_RADIUS_M = 6_371_008.8


class WidthOption(StrEnum):
    AS_MAPPED = "as_mapped"
    PLUS_15 = "plus_15"
    PLUS_30 = "plus_30"

    @property
    def factor(self) -> float:
        return {"as_mapped": 1.0, "plus_15": 1.15, "plus_30": 1.30}[self.value]


class Layouts(StrEnum):
    FORWARD = "forward"
    REVERSE = "reverse"
    BOTH = "both"


class Junctions(StrEnum):
    """What becomes of the side roads that meet the route."""
    CLOSED = "closed"  # found, and kept clear of roadside objects (the closures to come build on them)
    NONE = "none"  # left out: the road is built as it was before junctions were found


class Kerbs(StrEnum):
    """Kerbs and footpaths on town roads (`core.kerbs`)."""
    AUTO = "auto"  # where the town-road rule finds a town: kerbs, footpaths and the road kerb to kerb
    NONE = "none"  # none anywhere: every road is built as it was before kerbs, for a comparison build


class Signals(StrEnum):
    """What the traffic signals show (`core.signals`)."""
    FLASHING = "flashing"  # out of normal service, as on a closed road: every amber flashing at 1 Hz
    CYCLING = "cycling"  # in service: each junction's two phase groups take turns (a track script); AI cars run reds


class Waypoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=90)


def straight_line_m(waypoints: list[Waypoint]) -> float:
    """Great-circle length of the waypoint sequence: no road through them in order can be shorter,
    give or take the distance each one moves to snap onto a road."""
    total = 0.0
    for a, b in zip(waypoints, waypoints[1:]):
        p1, p2 = math.radians(a.lat), math.radians(b.lat)
        dp, dl = p2 - p1, math.radians(b.lon - a.lon)
        h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        total += 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))
    return total


def check_circuit(waypoints: list[Waypoint]) -> None:
    """Raise ValueError unless a circuit's waypoints go round a loop and end where they began."""
    if waypoints[0] != waypoints[-1]:
        raise ValueError("a circuit's last waypoint is its first again")
    if len({(w.lon, w.lat) for w in waypoints}) < MIN_CIRCUIT_POINTS:
        raise ValueError(f"a circuit needs at least {MIN_CIRCUIT_POINTS} different points round the loop")


class Season(StrEnum):
    SUMMER, AUTUMN, WINTER, SPRING = "summer", "autumn", "winter", "spring"


def check_guide(waypoints: list[Waypoint], guide: list[list[Waypoint]] | None) -> None:
    """Raise ValueError unless a guide goes with its road's waypoints."""
    if guide is not None:
        if len(guide) != len(waypoints) - 1:
            raise ValueError("a guide has one list of points per leg")
        if sum(len(leg) for leg in guide) > MAX_GUIDE_POINTS:
            raise ValueError(f"a guide has at most {MAX_GUIDE_POINTS} points")


def check_distinct(waypoints: list[Waypoint]) -> list[Waypoint]:
    for a, b in zip(waypoints, waypoints[1:]):
        if (a.lon, a.lat) == (b.lon, b.lat):
            raise ValueError("consecutive waypoints must differ")
    return waypoints


class JoinedRoad(BaseModel):
    """Another road of the same track (`Job.joined`), with the job's options."""
    model_config = ConfigDict(extra="forbid")

    waypoints: list[Waypoint] = Field(min_length=2, max_length=MAX_WAYPOINTS)
    guide: list[list[Waypoint]] | None = None  # as a job's

    @model_validator(mode="after")
    def _fits(self) -> JoinedRoad:
        check_distinct(self.waypoints)
        check_guide(self.waypoints, self.guide)
        return self


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Folder and KN5 name in AC: lowercase a-z, 0-9 and underscore, at most 32 characters.
    track_id: str = Field(pattern=r"^[a-z0-9_]{1,32}$")
    waypoints: list[Waypoint] = Field(min_length=2, max_length=MAX_WAYPOINTS)
    width: WidthOption = WidthOption.AS_MAPPED
    layouts: Layouts = Layouts.BOTH
    # The public limit. Targa Tasmania's longest stage, Mt Arrowsmith, is 53 km; this is 20% more.
    max_length_km: float = Field(default=64.0, gt=0, le=75)
    # Build even with a bend tighter than validation's 5 m (down to its 2.5 m floor): for a road that really
    # is that tight, after the person who drew it has been told where the bend is.
    allow_tight_bends: bool = False
    # Side-road junctions (`core.junctions`): "none" builds without them, as before, for a comparison build.
    junctions: Junctions = Junctions.CLOSED
    # Kerbs and footpaths on town roads (`core.kerbs`): "none" builds every road as before them.
    kerbs: Kerbs = Kerbs.AUTO
    # Traffic signals (`core.signals`): flashing amber (a closed road), or "cycling" through green, amber and red.
    signals: Signals = Signals.FLASHING
    # Made-up spectators, only where asked for: groups beside a rally stage (`core.spectators`), or a crowd on a race
    # track's banks and stands (`core.race.crowd`). A circuit on public roads gets none.
    spectators: bool = False
    # The speed humps, raised tables and speed cushions mapped on the road (`core.speed_humps`), only where asked for: AI
    # cars take them far too fast. A race track has none.
    speed_humps: bool = False
    # Lighter trees, for VR and older PCs: fewer away from the road (`treefx.thinned`). Only the tree list differs: the road
    # and everything a car can hit are the same, so are lap times, and a server takes players with either.
    lighter_trees: bool = False
    # A map for BeamNG.drive (`pipeline.beamng_level`) in place of the Assetto Corsa track. That track is built and checked
    # first all the same: the map is made from it.
    beamng: bool = False
    # The season that map is drawn in (`core.beamng.seasons`): that game has none of its own. A track's grass, leaves and snow
    # follow the date set in the game instead, so it takes no season.
    season: Season = Season.SUMMER
    # A closed circuit (`core.circuit`): the waypoints go round a loop and end where they began (the last is the first
    # again), and the track has counted laps instead of a start and a finish.
    circuit: bool = False
    # Move the road onto the one the height model shows, where OSM's line is plainly off it (`core.road_bench`).
    # Only on heights of 2 m or finer, and off unless asked for. Not for a circuit.
    follow_road: bool = False
    # The route preview's path between each point and the next (one list per leg, each in order), as points along it
    # (`service.routing.guide`): the build routes through them where its own roads allow, so it drives the road the
    # person saw rather than finding its own way (`route_stage.find_guided_route`). Only the web app sets it; a job
    # without one is routed through its waypoints alone, as before.
    guide: list[list[Waypoint]] | None = None
    # More roads in the same track, in the order they're built (`pipeline.network`): each starts or finishes, or both, at
    # a junction of a road before it, the first of which is this job's own. Each road is a layout of its own, driven one
    # way, so `layouts` is "forward".
    joined: list[JoinedRoad] | None = Field(default=None, min_length=1, max_length=MAX_JOINED_ROADS - 1)

    @field_validator("waypoints")
    @classmethod
    def _distinct(cls, wps: list[Waypoint]) -> list[Waypoint]:
        return check_distinct(wps)

    @model_validator(mode="after")
    def _circuit_closes(self) -> Job:
        if self.circuit:
            check_circuit(self.waypoints)
        return self

    @model_validator(mode="after")
    def _season_for_beamng(self) -> Job:
        if self.season != Season.SUMMER and not self.beamng:
            raise ValueError("only a map for BeamNG.drive has a season")
        return self

    @model_validator(mode="after")
    def _guide_fits(self) -> Job:
        check_guide(self.waypoints, self.guide)
        return self

    @model_validator(mode="after")
    def _roads_can_join(self) -> Job:
        if self.joined is None:
            return self
        if self.circuit or self.follow_road:
            raise ValueError("a circuit, or a road moved onto the height model's, can't have others joined to it")
        if self.beamng:
            raise ValueError("a map for BeamNG.drive has one road: it can't have others joined to it")
        if self.layouts != Layouts.FORWARD:
            raise ValueError("joined roads are each driven one way: layouts is forward")
        roads = [self.waypoints, *(r.waypoints for r in self.joined)]
        slack_m = 2 * MAX_SNAP_M * sum(len(w) - 1 for w in roads)
        if sum(map(straight_line_m, roads)) > MAX_JOINED_KM * 1000 + slack_m:
            raise ValueError(f"the points are too far apart for joined roads of at most {MAX_JOINED_KM:g} km in all")
        return self

    @model_validator(mode="after")
    def _within_reach(self) -> Job:
        # Refused here, before any build loads the roads in the waypoints' box: points hundreds of km apart
        # would otherwise pull a whole region's roads into memory only to fail the length check after.
        slack_m = 2 * MAX_SNAP_M * (len(self.waypoints) - 1)
        if straight_line_m(self.waypoints) > self.max_length_km * 1000 + slack_m:
            raise ValueError(f"the points are too far apart for a road of at most {self.max_length_km:g} km")
        return self


PUBLIC_PREFIX = "mc_"


def public_track_id(slug: str, route_hash: str) -> str:
    """The id a hosted build ships under: `mc_<slug>_<hash8>`, at most 32 characters.

    The track folder name is global inside a player's AC install, so two people
    naming their roads "grasstree_hill" must not overwrite each other. Rebuilding
    the same road with the same options must keep its id, so Content Manager
    treats the new zip as an update. The route hash gives both.
    """
    base = re.sub(r"[^a-z0-9_]", "", slug.removeprefix(PUBLIC_PREFIX))[:20].strip("_") or "road"
    return f"{PUBLIC_PREFIX}{base}_{route_hash[:8]}"


# The page's name for a road nobody named (`fallbackId` in app.js), and `public_track_id`'s.
_NAMELESS = re.compile(r"track_[a-z0-9]{6}|road")


def name_from_id(track_id: str) -> str:
    """What to call a road with no name on the map: the name its track was given, or that it has none. A hosted build's
    id has a prefix and a hash round it (`public_track_id`), which belong to the folder and not in the game's menu."""
    base = re.sub(rf"^{PUBLIC_PREFIX}(.+)_[0-9a-f]{{8}}$", r"\1", track_id)
    return "Unnamed road" if _NAMELESS.fullmatch(base) else base.replace("_", " ").title()


def load_job(path: Path) -> Job:
    return Job.model_validate(json.loads(path.read_text(encoding="utf-8")))
