"""Route previews for the map page: where would a car go between these points?

The browser wants a quick answer while someone drags markers about, so this
is separate from the build's own routing (`pipeline/route_stage.py`), which
runs later on the worker and is the one that counts. Four implementations:

- `DevRouter` reuses the build's OSM graph, reading roads from the local OSM
  index when `osm_index` is set, else from an Overpass server. Fine for trying
  the service on one machine; too slow for a public map, and with Overpass,
  too heavy on a shared public server.
- `GraphHopperRouter` asks a self-hosted GraphHopper with a `car` profile.
- `CircuitRouter` answers for racing circuits from a small index of them, and hands every other route to
  another router.
- `CatalogueRouter` answers for the race tracks the page offers by name, from laps routed ahead of time, and hands
  every other route to another router.

Region checks happen before either router is asked anything, so a point in
an unsupported state costs nothing. A preview that drives road twice says
where it turns back (`turns_back`), in the words the build would refuse it
with, so the page can stop it before anyone submits; but first `easing` tries to put it right within the person's
points, and says what it changed (`eased`, `waypoints`). GraphHopper's car also crosses on ferries, which no build
does: such a preview is asked for again by road, and refused where no road goes round. A preview through a small
roundabout says so (`roundabouts`, `core.roundabouts.preview_notes`): the
route's path round a ring of 10.3 m radius or less may bend tighter than the
5 m a build accepts. GraphHopper names the stretches on a roundabout as a path
detail; the ring's radius is fitted to the route's points round it. A preview on
a track or a forestry, permit or farm road says so, stretch by stretch, and that
how gates and fords are drawn (`tracks`; the forestry tracks research, phase 1);
and so does one on a soft track, built as loose dirt (phase 2).
A point the router had to move further than a build would (`MAX_SNAP_M`) is
refused, as the build would refuse it. Every exception here carries a message
that is safe to show the person using the map. A preview that fails is logged
as a WARNING, and one that refuses the route (`too_short`, `turns_back`, out
of the area) at INFO: how many points over how far, never the points.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NotRequired, Protocol, TypedDict

import httpx
import numpy as np
import shapely

from mapcreator import config
from mapcreator.core import circuit as circuit_core
from mapcreator.core import junctions as junctions_core
from mapcreator.core import roundabouts
from mapcreator.core import tunnels
from mapcreator.core.centreline import cumulative
from mapcreator.job import MAX_GUIDE_POINTS, MAX_SNAP_M, Waypoint
from mapcreator.pipeline import race_track, route_stage
from mapcreator.providers import venues
from mapcreator.providers.osm import graph as osm_graph
from mapcreator.providers.osm import index as osm_index
from mapcreator.providers.osm import overpass
from mapcreator.providers.osm import roads as osm_roads
from mapcreator.providers.venues import catalogue
from mapcreator.regions import REGIONS, OutOfArea, Region, job_region, region_for
from mapcreator.service import easing

log = logging.getLogger(__name__)

__all__ = ["CatalogueRouter", "CircuitRouter", "DevRouter", "GraphHopperRouter", "NoRoute", "OutOfArea", "RoutePreview", "Router", "RouterUnavailable",
           "RoutingError", "check_region", "guide", "line_ends", "on_preview", "supported_regions"]

# A job's guide (`guide`, `Job.guide`): a point along the preview's path every GUIDE_STEP_M (further apart on a long
# road, to keep within MAX_GUIDE_POINTS), none within GUIDE_END_M of a leg's ends, where the person's own points are.
GUIDE_STEP_M = 100.0
GUIDE_END_M = 25.0
# And one in the middle of each piece of the path between two corners this sharp that has none: a short link from one road
# to the next is easily between two points, and the build then takes another way round it (Dec 2026, in the Snowy
# Mountains: 35 m of track that saves a corner no car can take, which the build costs higher than the preview does).
GUIDE_CORNER_DEG = 30.0
GUIDE_LINK_MIN_M = 10.0
# The bend at a link's end may be drawn as several gentle ones: where the path turns this much in all between two points,
# there's a point every GUIDE_BEND_STEP_M.
GUIDE_BEND_DEG = 60.0
GUIDE_BEND_STEP_M = 25.0
# A circuit's path ends where it began: the router put the same point on the same road twice.
CLOSES_WITHIN_M = 1.0
# No job takes a longer route than this (`Job.max_length_km`'s own limit): it gets no notes on its roundabouts.
MAX_LENGTH_M = 75_000.0


class RoutingError(Exception):
    """A routing problem whose message can be shown to the user as is. `reason` says what went wrong for the
    service's log (a status code or an exception's type, never the router's own words, which can carry the points'
    coordinates)."""

    def __init__(self, message: str = "", *, reason: str | None = None):
        super().__init__(message)
        self.reason = reason


class NoRoute(RoutingError):
    pass


class RouterUnavailable(RoutingError):
    pass


class TurnBack(TypedDict):
    lon: float  # where the route first goes back over its own road
    lat: float
    along_m: float
    retraced_m: float  # road driven twice (0 for a reversal on the spot)
    message: str  # the build's own words (`route_stage.RouteTurnsBack`)


class TooShort(TypedDict):
    message: str  # the build's own words (`route_stage.RouteTooShort`)


class RoundaboutNote(TypedDict):
    lon: float  # the roundabout, midway round the route's arc of it
    lat: float
    along_m: float
    radius_m: float | None  # the ring's radius, where known
    tightest_m: float | None  # the route's tightest bend round it, as validation would judge it
    message: str


class TunnelNote(TypedDict):
    lon: float  # the tunnel's middle
    lat: float
    along_m: float
    length_m: float
    message: str


class TrackNote(TypedDict):
    lon: float  # the stretch's middle (the first stretch's start, for the gates and fords note)
    lat: float
    along_m: float
    length_m: float
    kind: str  # "forestry", "permit", "agricultural", "track"; "soft" (a soft track, built as dirt); or "gates": the
    # note on how gates and fords are drawn
    message: str


class RaceTrackNote(TypedDict):
    layouts: list[str]  # the names of its layouts the way it's raced, where it has more than one
    one_way: bool  # OSM says which way it's raced; else that's the order of the points
    message: str


class Join(TypedDict):
    end: str  # of this road: "start" or "finish"
    road: int  # which of the roads drawn before it that's on (0-based)
    lon: float
    lat: float


class NotJoined(TypedDict):
    message: str
    lon: NotRequired[float]  # where, if it's at one spot
    lat: NotRequired[float]


class RoutePreview(TypedDict):
    coordinates: list[list[float]]  # [[lon, lat], ...]
    length_m: float
    name: NotRequired[str]  # the road most of it is on
    too_short: NotRequired[TooShort]  # only when the route is too short for a track, which no build accepts
    turns_back: NotRequired[TurnBack]  # only when the route drives road twice, which no build accepts
    roundabouts: NotRequired[list[RoundaboutNote]]  # only for a small roundabout, or one the build may find too tight
    tunnels: NotRequired[list[TunnelNote]]  # only where the route goes through a tunnel
    race_track: NotRequired[RaceTrackNote]  # only for a circuit driven mostly on raceways, where the router knows them
    tracks: NotRequired[list[TrackNote]]  # only where it uses a track or a forestry, permit or farm road
    # Only where the points as placed gave a route that turns back, and a small change to them didn't (`easing`), or one
    # over a ferry, and there's a way round by road:
    eased: NotRequired[list[str]]  # what changed, for the person
    waypoints: NotRequired[list[dict]]  # the points the route goes through, to build from in place of theirs
    # Only for a road that joins others drawn before it (`joined.preview`): where it does, or why it doesn't.
    # `rings`: the stretches on a roundabout, in metres along it; `ends`: the class of road it starts and finishes on
    # (OSM's `highway`). For `joined`, which can't join two roads at either of these everywhere.
    rings: NotRequired[list[list[float]]]
    ends: NotRequired[list[str | None]]
    joins: NotRequired[list[Join]]
    not_joined: NotRequired[NotJoined]


class Router(Protocol):
    """`circuit`: the waypoints go round a loop, the last being the first again (`Job.circuit`)."""

    def preview(self, waypoints: Sequence[Waypoint], *, circuit: bool = False) -> RoutePreview: ...


def supported_regions() -> str:
    return ", ".join(r.name for r in REGIONS)


def check_region(waypoints: Sequence[Waypoint]) -> Region:
    """The one region every point is in; `OutOfArea` names the first point that isn't."""
    if not waypoints:
        raise OutOfArea("No points given.")
    for i, w in enumerate(waypoints, start=1):
        try:
            region_for(w.lon, w.lat)
        except OutOfArea:
            raise OutOfArea(f"Point {i} is outside the supported area. Supported regions: "
                            f"{supported_regions()}.") from None
    try:
        return job_region(waypoints)  # the same choice the pipeline makes
    except OutOfArea:
        raise OutOfArea("All points must be in the same region.") from None


def _preview(lon: Sequence[float], lat: Sequence[float], length_m: float, xy: np.ndarray,
             rings: Sequence[dict] = (), names: Sequence[str | None] | None = None,
             tunnels: Sequence[tuple[float, float]] = (), points_xy: np.ndarray | None = None,
             access: Sequence[dict] = (), fords: int = 0, soft: Sequence[dict] = (), *,
             circuit: bool = False, classes: Sequence[str | None] | None = None,
             levels: np.ndarray | None = None) -> RoutePreview:
    """The preview for the page; `xy` is the same line in the region's metres, to measure any road driven twice.
    `rings`: the roundabouts it drives, as `roundabouts.preview_notes` takes them (`from_m`, `to_m` along `xy`,
    `radius_m`). `names`: the road each segment of `xy` is on, where the router says (`route_stage.u_turn`).
    `tunnels`: the stretches through a tunnel (from, to, in metres along `xy`). `points_xy`: the person's points in
    the same metres, so a turn back at one of them names it (`route_stage.turn_back_place`). `access`: the stretches
    on a track or a forestry, permit or farm road (`route_stage.access_spans`); `fords`: how many fords it goes
    through, where the router knows; `soft`: the stretches on a soft track built as dirt (`route_stage.soft_kind`).
    `circuit`: the route goes round a loop, refused as the build refuses one (`_refuse_circuit`). `classes`: the class
    of road each segment is on. `levels`: which of them pass over others, where a circuit may (`race_track.levels`)."""
    out = _checked(lon, lat, length_m, xy, rings, names, tunnels, points_xy, access, fords, soft, circuit, levels)
    if rings and not circuit:
        out["rings"] = [[round(float(r["from_m"]), 1), round(float(r["to_m"]), 1)] for r in rings]
    if classes and not circuit:
        out["ends"] = [classes[0], classes[-1]]
    if names and (name := _main_name(names, xy)):
        out["name"] = name
    # Last, and only for a route the page can build: smoothing the line to measure them is by far the slowest part, and
    # easing asks for several routes, some of them hundreds of kilometres round (159 s for one preview, Dec 2026).
    if rings and not out.keys() & {"too_short", "turns_back"} and length_m <= MAX_LENGTH_M:
        s = cumulative(xy)
        notes = [{"lon": round(float(np.interp(note["along_m"], s, lon)), 6),
                  "lat": round(float(np.interp(note["along_m"], s, lat)), 6), **note}
                 for note in roundabouts.preview_notes(xy, list(rings))]
        if notes:
            out["roundabouts"] = notes
    return out


def _main_name(names: Sequence[str | None], xy: np.ndarray) -> str | None:
    """The name most of the line has."""
    of: dict[str, float] = {}
    for name, m in zip(names, np.hypot(*np.diff(xy, axis=0).T), strict=True):
        if name:
            of[name] = of.get(name, 0.0) + float(m)
    return max(of, key=of.get) if of else None


def _checked(lon: Sequence[float], lat: Sequence[float], length_m: float, xy: np.ndarray, rings: Sequence[dict],
             names: Sequence[str | None] | None, tunnels: Sequence[tuple[float, float]], points_xy: np.ndarray | None,
             access: Sequence[dict], fords: int, soft: Sequence[dict], circuit: bool,
             levels: np.ndarray | None) -> RoutePreview:
    """`_preview` without the notes on roundabouts: the line, its other notes, and why no build accepts it."""
    out: RoutePreview = {"coordinates": [[round(float(a), 6), round(float(b), 6)] for a, b in zip(lon, lat)],
                         "length_m": round(float(length_m), 1)}
    if tunnels:
        s = cumulative(xy)
        out["tunnels"] = [{"lon": round(float(np.interp((a + b) / 2, s, lon)), 6),
                           "lat": round(float(np.interp((a + b) / 2, s, lat)), 6),
                           "along_m": round(a, 1), "length_m": round(b - a, 1), "message": tunnel_message(a, b - a)}
                          for a, b in _merged(tunnels)]
    if access or fords or soft:
        out["tracks"] = track_notes(lon, lat, xy, access, fords, soft)
    if circuit:
        _refuse_circuit(out, lon, lat, length_m, xy, [(r["from_m"], r["to_m"]) for r in rings], names, points_xy, levels)
        return out
    # Too short for the start and finish gates: refused before anything else, as the build's route stage does.
    if length_m < route_stage.MIN_LENGTH_M:
        out["too_short"] = {"message": route_stage.too_short_message(float(length_m))}
        return out
    found = route_stage.turn_back(xy, route_stage.PREVIEW_MARGIN_DEG)
    if found is not None:
        back, retraced_m = found
        along_m = float(cumulative(xy)[back])
        out["turns_back"] = {"lon": round(float(lon[back]), 6), "lat": round(float(lat[back]), 6),
                             "along_m": round(along_m, 1), "retraced_m": round(retraced_m, 1),
                             "message": route_stage.turns_back_message(
                                 retraced_m, along_m,
                                 **route_stage.turn_back_place(xy, back, retraced_m, points_xy, names))}
        return out
    # A U-turn through a divided road's median: refused the same way, though no road is driven twice.
    u = route_stage.u_turn(xy, [(r["from_m"], r["to_m"]) for r in rings], names)
    if u is not None:
        along_m = float(cumulative(xy)[u])
        out["turns_back"] = {"lon": round(float(lon[u]), 6), "lat": round(float(lat[u]), 6),
                             "along_m": round(along_m, 1), "retraced_m": 0.0,
                             "message": route_stage.u_turn_message(along_m)}
        return out
    # Back up the other side of a divided road, beside the way it came: refused the same way.
    beside = route_stage.alongside(xy)
    if beside is not None:
        k, earlier_m = beside
        along_m = float(cumulative(xy)[k])
        out["turns_back"] = {"lon": round(float(lon[k]), 6), "lat": round(float(lat[k]), 6),
                             "along_m": round(along_m, 1), "retraced_m": 0.0,
                             "message": route_stage.alongside_message(along_m, earlier_m)}
    return out


def _refuse_circuit(out: RoutePreview, lon: Sequence[float], lat: Sequence[float], length_m: float, xy: np.ndarray,
                    rings: Sequence[tuple[float, float]], names: Sequence[str | None] | None,
                    points_xy: np.ndarray | None, levels: np.ndarray | None) -> None:
    """Add to a circuit's preview why no build accepts it, if none does: the route stage's checks of a loop, in its
    order (`route_stage.refusal`). They read the loop started in the middle of its longest segment, so that a turn back
    at the person's first point, where the line starts and ends, is seen like any other; distances are still given from
    that point."""
    if length_m < route_stage.MIN_CIRCUIT_M:
        out["too_short"] = {"message": route_stage.too_short_message(float(length_m), closed=True)}
        return
    s = cumulative(xy)
    total = float(s[-1])
    points_xy = points_xy[:-1] if points_xy is not None else None  # the last is the first again

    def refuse(along_m: float, message: str, retraced_m: float = 0.0) -> None:
        out["turns_back"] = {"lon": round(float(np.interp(along_m, s, lon)), 6),
                             "lat": round(float(np.interp(along_m, s, lat)), 6),
                             "along_m": round(along_m, 1), "retraced_m": round(retraced_m, 1), "message": message}

    if not circuit_core.is_closed(xy, CLOSES_WITHIN_M):
        refuse(0.0, route_stage.NOT_CLOSED_MESSAGE)
        return
    closed = np.vstack([xy[:-1], xy[:1]])
    at = circuit_core.longest_segment_middle(closed)
    line, segment = circuit_core.roll(closed, np.arange(len(closed) - 1), at)
    ls = cumulative(line)
    names = [names[int(k)] for k in segment] if names is not None else None

    def back_at(m: float) -> float:
        return (float(m) + at) % total

    found = route_stage.turn_back(line, route_stage.PREVIEW_MARGIN_DEG)
    if found is not None:
        back, retraced_m = found
        along_m = back_at(ls[back])
        refuse(along_m, route_stage.turns_back_message(
            retraced_m, along_m, **route_stage.turn_back_place(line, back, retraced_m, points_xy, names), closed=True),
            retraced_m)
        return
    spans = []
    for a, b in rings:
        a, b = (a - at) % total, (b - at) % total
        spans += [(a, b)] if a <= b else [(a, total), (0.0, b)]
    u = route_stage.u_turn(line, spans, names)
    if u is not None:
        refuse(back_at(ls[u]), route_stage.u_turn_message(back_at(ls[u])))
        return
    meets, over = circuit_core.crosses_itself(line, levels[segment] if levels is not None else None)
    if meets:
        refuse(back_at(meets[0][0]), route_stage.meets_itself_message())
        return
    beside = route_stage.alongside(line, closed=True, over=over)
    if beside is not None:
        along_m = back_at(ls[beside[0]])
        refuse(along_m, route_stage.alongside_message(along_m, back_at(beside[1])))
        return
    # The build also keeps the start line off side roads, which only its own road data has.
    if circuit_core.seam(line, 0.0, [], np.zeros(0)) is None:
        refuse(0.0, route_stage.NO_SEAM_MESSAGE)


def tunnel_message(along_m: float, length_m: float) -> str:
    """The preview's note about a tunnel on the route."""
    return (f"The route goes through a tunnel {route_stage._distance(along_m)} along ({route_stage._distance(length_m)} "
            f"long). It's built as a covered concrete tunnel with lights, unless it's under {tunnels.MIN_LENGTH_M:g} m "
            f"long, within {tunnels.END_CLEAR_M:g} m of either end of the route or within {tunnels.MOUTH_CLEAR_M:g} m "
            "of a junction: then it's an open cutting with no roof.")


def race_track_message(name: str | None, layouts: Sequence[str], *, climb: bool = False) -> str:
    """The preview's note about a race track and the layouts the build makes of it, or about a hillclimb."""
    what = (f"{name} is" if name else "It's") + (" built as a hillclimb" if climb else " built as a race track")
    if len(layouts) < 2:
        return what + "."
    return f"{what} with {len(layouts)} layouts to pick from in the game: {', '.join(layouts[:-1])} and {layouts[-1]}."


def track_notes(lon: Sequence[float], lat: Sequence[float], xy: np.ndarray, access: Sequence[dict],
                fords: int = 0, soft: Sequence[dict] = ()) -> list[TrackNote]:
    """The preview's notes about the route's stretches on tracks and forestry, permit and farm roads, one each
    (`route_stage.access_message`), then on soft tracks built as dirt (`route_stage.soft_message`), then how gates and
    fords are drawn (`route_stage.gates_message`)."""
    s = cumulative(xy)

    def at(m: float) -> tuple[float, float]:
        return round(float(np.interp(m, s, lon)), 6), round(float(np.interp(m, s, lat)), 6)

    notes: list[TrackNote] = []
    for sp in access:
        a, b = float(sp["from_m"]), float(sp["to_m"])
        x, y = at((a + b) / 2)
        notes.append({"lon": x, "lat": y, "along_m": round(a, 1), "length_m": round(b - a, 1), "kind": sp["kind"],
                      "message": route_stage.access_message(sp["kind"], a, b - a, sp.get("name"))})
    for sp in soft:
        a, b = float(sp["from_m"]), float(sp["to_m"])
        x, y = at((a + b) / 2)
        notes.append({"lon": x, "lat": y, "along_m": round(a, 1), "length_m": round(b - a, 1), "kind": "soft",
                      "message": route_stage.soft_message(sp["kind"], a, b - a, sp.get("name"))})
    starts = [float(spans[0]["from_m"]) for spans in (access, soft) if spans]
    first = min(starts) if starts else 0.0
    x, y = at(first)
    notes.append({"lon": x, "lat": y, "along_m": round(first, 1), "length_m": 0.0, "kind": "gates",
                  "message": route_stage.gates_message(fords)})
    return notes


def _merged(spans: Sequence[tuple[float, float]], gap_m: float = 5.0) -> list[tuple[float, float]]:
    """Stretches less than `gap_m` apart joined into one: a tunnel drawn as several ways is one tunnel."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] < gap_m:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


class DevRouter:
    """The build's own OSM routing, over the local OSM index or Overpass. For local development only."""

    # Every road in the points' bounding box is read and built into a graph, so keep the box modest.
    MAX_SPAN_DEG = 0.75
    MARGIN_DEG = 0.02

    def __init__(self, settings: config.Settings | None = None, *,
                 fetch: Callable[[str, config.Settings], dict] = overpass.fetch):
        self._settings = settings
        self._fetch = fetch  # used only when roads come from Overpass

    def preview(self, waypoints: Sequence[Waypoint], *, circuit: bool = False) -> RoutePreview:
        region = _region_logged(waypoints)
        return _logged(waypoints, lambda: _eased(waypoints, region, self._route, circuit))

    def _route(self, waypoints: Sequence[Waypoint], region: Region,
               avoid: Sequence[tuple[float, float]] = (), *, circuit: bool = False) -> RoutePreview:
        if avoid:
            raise NoRoute("No other way round.", reason="the dev router can't keep off a road")
        lons = [w.lon for w in waypoints]
        lats = [w.lat for w in waypoints]
        if max(lons) - min(lons) > self.MAX_SPAN_DEG or max(lats) - min(lats) > self.MAX_SPAN_DEG:
            raise NoRoute("The points are too far apart for a preview.", reason="points too far apart")
        m = self.MARGIN_DEG
        bbox = (min(lons) - m, min(lats) - m, max(lons) + m, max(lats) + m)
        settings = self._settings or config.load()
        try:
            data = osm_roads.for_bbox(bbox, settings, fetch=self._fetch)
        except httpx.HTTPError as e:
            raise RouterUnavailable("The map data service didn't answer. Try again in a minute.",
                                    reason=f"map data: {_failure(e)}") from e
        except osm_roads.INDEX_ERRORS as e:
            raise RouterUnavailable("The map data isn't available right now. Try again later.",
                                    reason=f"map data: {type(e).__name__}") from e
        to_xy = region.to_xy()
        wx, wy = to_xy.transform(lons, lats)
        tracks, routable = route_stage.tracks_for(bbox, settings, fetch=self._fetch)
        if circuit:
            data = race_track.as_raceways(data, np.column_stack([wx, wy]), to_xy, tracks)
        else:
            data = race_track.with_lanes(data, tracks, np.column_stack([wx, wy]), to_xy)
        try:
            route, graph, _ = route_stage.find_route(data, tracks, routable, to_xy, np.column_stack([wx, wy]))
        except osm_graph.RouteError as e:
            raise NoRoute(_sentence(str(e)), reason="no route in the OSM graph") from e
        lon, lat = region.to_lonlat().transform(route.xy[:, 0], route.xy[:, 1])
        # The roundabouts it drives, as the build's route stage records them (`core.junctions`).
        rings = [{"from_m": r["route_from_m"], "to_m": r["route_to_m"], "radius_m": r["radius_m"]}
                 for r in junctions_core.find(graph, route.xy)["roundabouts"] if r["on_route"]]
        out = _preview(lon, lat, cumulative(route.xy)[-1], route.xy, rings, route_stage.segment_names(route),
                       route_stage.tunnel_spans(route), np.column_stack([wx, wy]),
                       route_stage.route_access_spans(route), route_stage.ford_count(route),
                       route_stage.route_soft_spans(route), circuit=circuit,
                       classes=[route.ways[w]["tags"].get("highway") for w in route.seg_way],
                       levels=race_track.levels(route) if circuit else None)
        if circuit and not out.keys() & {"too_short", "turns_back"}:
            found = race_track.layouts_on(route_stage.started(route, graph, to_xy, tracks)[0], tracks, to_xy)
            if found is not None:
                out["race_track"] = {"layouts": found["layouts"], "one_way": found["one_way"],
                                     "message": race_track_message(found["name"], found["layouts"])}
        elif not circuit and not out.keys() & {"too_short", "turns_back"}:
            way = race_track.circuit_way(route)
            if way is not None:  # a race track with two ends: a hillclimb, a drag strip
                name = (venues.load(way).get("name") or {}).get("value")
                out["race_track"] = {"layouts": [], "one_way": True, "message": race_track_message(name, (), climb=way in venues.HILLCLIMBS)}
        return out


class CircuitRouter:
    """Racing circuits by the build's own router, over a small index of raceways alone; every other route by `roads`.

    GraphHopper can't preview a circuit: its car knows no `highway=raceway`, and an import drops any piece of road joined
    to fewer than 200 others (`prepare.min_network_size`), which a circuit behind private gates is. So where every point
    is on a raceway (`ON_M`), `DevRouter` reads this index: Australia's raceways, a few megabytes at most
    (docs/deploy.md). An index that can't be read leaves the previews as they were without one."""

    ON_M = 15.0  # as far as a point on a wide circuit may be from OSM's line down the middle of it

    def __init__(self, roads: Router, index_path: str | Path):
        self._roads, self._index = roads, str(index_path)
        self._circuits = DevRouter(dataclasses.replace(config.load(), osm_index=self._index))

    def preview(self, waypoints: Sequence[Waypoint], *, circuit: bool = False) -> RoutePreview:
        router = self._circuits if self._on_raceways(waypoints) else self._roads
        return router.preview(waypoints, circuit=circuit)

    def _on_raceways(self, waypoints: Sequence[Waypoint]) -> bool:
        lons, lats = [w.lon for w in waypoints], [w.lat for w in waypoints]
        if max(lons) - min(lons) > DevRouter.MAX_SPAN_DEG or max(lats) - min(lats) > DevRouter.MAX_SPAN_DEG:
            return False
        m = 0.001  # past ON_M
        try:
            data, _ = osm_index.tracks(self._index, (min(lons) - m, min(lats) - m, max(lons) + m, max(lats) + m))
        except osm_roads.INDEX_ERRORS as e:
            log.warning("route preview: the raceway index can't be read: %s", type(e).__name__)
            return False
        at = {e["id"]: (e["lon"], e["lat"]) for e in data["elements"] if e["type"] == "node"}
        # Metres near enough over a circuit: degrees, scaled at the points' own latitude.
        scale = 111_195.0 * np.array([np.cos(np.radians(np.mean(lats))), 1.0])
        lines = [shapely.LineString(np.array([at[n] for n in e["nodes"]]) * scale) for e in data["elements"]
                 if e["type"] == "way" and e["tags"].get("highway") == overpass.RACEWAY]
        if not lines:
            return False
        near = shapely.distance(shapely.union_all(lines), shapely.points(np.column_stack([lons, lats]) * scale))
        return bool((near <= self.ON_M).all())


class CatalogueRouter:
    """The race tracks and hillclimbs the page offers by name (`providers.venues.catalogue`), routed ahead of time;
    every other route by `roads`. So they can be shown and built with no raceway index, and without asking a router."""

    def __init__(self, roads: Router):
        self._roads = roads
        self._laps = {(tuple(t.waypoints), not t.climb): t.preview for t in catalogue.TRACKS}

    def preview(self, waypoints: Sequence[Waypoint], *, circuit: bool = False) -> RoutePreview:
        lap = self._laps.get((tuple(waypoints), circuit))
        if lap is not None:
            return dict(lap)
        return self._roads.preview(waypoints, circuit=True) if circuit else self._roads.preview(waypoints)


BY_ROAD = "The route goes round by road, because a track can't cross on a ferry."

# GraphHopper names the reason for a 400 in hints[].details (Java exception class names).
_GH_REASONS = {
    "PointOutOfBoundsException": (OutOfArea, "{which} is outside the area the router covers."),
    "PointNotFoundException": (NoRoute, "{which} isn't near a road a car can use."),
    "ConnectionNotFoundException": (NoRoute, "No drivable route connects these points."),
}


class GraphHopperRouter:
    """A self-hosted GraphHopper (https://github.com/graphhopper/graphhopper) with a `car` profile."""

    # The path detail naming the stretches on a roundabout. GraphHopper 11 built from deploy/graphhopper/config.yml
    # answers with it (checked over a Tasmania extract). A router that says it has no such detail is asked again
    # without it, and then not again: its previews have no roundabout notes.
    ROUNDABOUT_DETAIL = "roundabout"
    # The road each stretch is on, for a U-turn's check that the route left the road and came back onto it (checked
    # on the same GraphHopper 11; GraphHopper keeps street names in every graph).
    STREET_DETAIL = "street_name"
    # Bridge, tunnel, ferry, ford or road, for the preview's tunnel note and its count of fords.
    ENVIRONMENT_DETAIL = "road_environment"
    # The road's class and who may use it (the encoded values `road_class` and `road_access`), for the notes on tracks
    # and forestry and farm roads. GraphHopper reads `permit` as `private`, so a permit road never gets this far.
    CLASS_DETAIL = "road_class"
    ACCESS_DETAIL = "road_access"
    # A track's grade and the road's surface (the encoded values `track_type` and `surface`), for the note on soft
    # tracks, which the build draws as dirt unless their surface says gravel or a seal (`route_stage.soft_kind`).
    TRACK_TYPE_DETAIL = "track_type"
    SURFACE_DETAIL = "surface"

    def __init__(self, base_url: str, *, client: httpx.Client | None = None, timeout_s: float = 10.0,
                 profile: str = "car"):
        self._url = base_url.rstrip("/") + "/route"
        self._client = client or httpx.Client(timeout=timeout_s, follow_redirects=False)
        self._profile = profile
        # The details asked for. One the router says it lacks is dropped (only that one), and not asked for again.
        self._details = [self.ROUNDABOUT_DETAIL, self.STREET_DETAIL, self.ENVIRONMENT_DETAIL, self.CLASS_DETAIL,
                         self.ACCESS_DETAIL, self.TRACK_TYPE_DETAIL, self.SURFACE_DETAIL]

    def preview(self, waypoints: Sequence[Waypoint], *, circuit: bool = False) -> RoutePreview:
        region = _region_logged(waypoints)
        return _logged(waypoints, lambda: _eased(waypoints, region, self._route, circuit))

    def _route(self, waypoints: Sequence[Waypoint], region: Region,
               avoid: Sequence[tuple[float, float]] = (), *, circuit: bool = False) -> RoutePreview:
        r = self._ask(waypoints, avoid)
        ferry = self._ferry(r)
        if ferry:  # the router's car takes one, and no build does
            r = self._ask(waypoints, avoid, ferries=False)
            if "ConnectionNotFoundException" in r.text:
                raise NoRoute(f"The only way between these points crosses on {ferry}, and a track can't. Put every "
                              "point on the same side of the water.", reason="only a ferry connects the points")
        if r.status_code == 200:
            preview = self._parse(r, region, waypoints, circuit)
            return {**preview, "eased": [BY_ROAD]} if ferry else preview
        if 400 <= r.status_code < 500:
            raise self._error(r)
        raise RouterUnavailable("The route preview service is having trouble. Try again in a minute.",
                                reason=f"router answered HTTP {r.status_code}")

    def _ask(self, waypoints: Sequence[Waypoint], avoid: Sequence[tuple[float, float]] = (), *,
             ferries: bool = True) -> httpx.Response:
        body = {
            "points": [[w.lon, w.lat] for w in waypoints],  # GraphHopper's POST body takes [lon, lat]
            "profile": self._profile,
            "points_encoded": False,
            "instructions": False,
            "calc_points": True,
            # Every point of the road's line, as the build has it: by default points under half a metre off it are
            # dropped, which can turn a corner too sharp to build into one that passes here.
            "way_point_max_distance": 0,
            **(self._keep_off(avoid, ferries) if avoid or not ferries else {}),
        }
        try:
            r = self._client.post(self._url, json={**body, "details": self._details} if self._details else body)
            while self._details and r.status_code == 400 and self._lacks_detail(r):
                missing = self._missing_details(r) & set(self._details)
                self._details = [d for d in self._details if d not in missing] if missing else []
                r = self._client.post(self._url, json={**body, "details": self._details} if self._details else body)
        except httpx.HTTPError as e:
            raise RouterUnavailable("The route preview service didn't answer. Try again in a minute.",
                                    reason=f"router: {_failure(e)}") from e
        return r

    @staticmethod
    def _keep_off(spots: Sequence[tuple[float, float]], ferries: bool = True) -> dict:
        """The request's extra fields for a route that uses none of the roads at `spots` (lon, lat), and without
        `ferries` no ferry, nor a point put on one. GraphHopper shuts
        every edge that touches an area, so a square a metre or so across shuts one road from junction to junction. It
        needs the slower search without contraction hierarchies."""
        d = 1e-5
        areas = [{"type": "Feature", "id": f"off{i}", "properties": {}, "geometry": {
            "type": "Polygon", "coordinates": [[[x - d, y - d], [x + d, y - d], [x + d, y + d], [x - d, y + d],
                                                [x - d, y - d]]]}} for i, (x, y) in enumerate(spots)]
        shut = [f"in_off{i}" for i in range(len(spots))] + ([] if ferries else ["road_environment == FERRY"])
        return {"ch.disable": True, **({} if ferries else {"snap_preventions": ["ferry"]}), "custom_model": {
            "priority": [{"if": where, "multiply_by": "0"} for where in shut],
            **({"areas": {"type": "FeatureCollection", "features": areas}} if areas else {})}}

    @staticmethod
    def _ferry(r: httpx.Response) -> str | None:
        """The first ferry an answer's path crosses on, for the person ("a ferry (Moggill Ferry)"), or None."""
        try:
            path = r.json()["paths"][0] if r.status_code == 200 else {}
            segments = len(path["points"]["coordinates"]) - 1 if path else 0
        except (ValueError, KeyError, IndexError, TypeError):
            return None  # `_parse` says what's wrong with it
        env = GraphHopperRouter._spans_of(path, GraphHopperRouter.ENVIRONMENT_DETAIL, segments) or []
        at = next((k for k, v in enumerate(env) if str(v).lower() == "ferry"), None)
        if at is None:
            return None
        name = (GraphHopperRouter._names(path, segments) or [None] * segments)[at]
        return f"a ferry ({name})" if name else "a ferry"

    @staticmethod
    def _lacks_detail(r: httpx.Response) -> bool:
        """Whether a 400 says the graph has no such path detail (GraphHopper: "Cannot find the path details")."""
        try:
            return "path details" in str(r.json().get("message", "")).lower()
        except ValueError:
            return False

    @staticmethod
    def _missing_details(r: httpx.Response) -> set[str]:
        """The details a "Cannot find the path details: [a, b]" answer names; none if it names none."""
        m = re.search(r"\[([^\]]*)\]", str(r.json().get("message", "")))
        return {d.strip() for d in m.group(1).split(",") if d.strip()} if m else set()

    @staticmethod
    def _parse(r: httpx.Response, region: Region, waypoints: Sequence[Waypoint] = (),
               circuit: bool = False) -> RoutePreview:
        try:
            path = r.json()["paths"][0]
            coords = path["points"]["coordinates"]
            length = float(path["distance"])
            lon = [float(c[0]) for c in coords]
            lat = [float(c[1]) for c in coords]  # a third value, if present, is elevation
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise RouterUnavailable("The route preview service sent an answer we couldn't read.",
                                    reason=f"router's answer unreadable ({type(e).__name__})") from e
        if len(lon) < 2:
            raise NoRoute("No drivable route connects these points.", reason="router's path has under 2 points")
        to_xy = region.to_xy()
        x, y = to_xy.transform(lon, lat)
        xy = np.column_stack([x, y])
        points_xy = (np.column_stack(to_xy.transform([w.lon for w in waypoints], [w.lat for w in waypoints]))
                     if waypoints else None)
        if points_xy is not None:
            GraphHopperRouter._check_snaps(path, points_xy, to_xy)
        names = GraphHopperRouter._names(path, len(xy) - 1)
        return _preview(lon, lat, length, xy, GraphHopperRouter._rings(path, xy), names,
                        GraphHopperRouter._tunnels(path, xy), points_xy,
                        GraphHopperRouter._access(path, xy, names), GraphHopperRouter._fords(path, xy),
                        GraphHopperRouter._soft(path, xy, names), circuit=circuit,
                        classes=GraphHopperRouter._classes(path, len(xy) - 1))

    @staticmethod
    def _check_snaps(path: dict, points_xy: np.ndarray, to_xy) -> None:
        """Refuse a point GraphHopper moved further onto a road than a build would (`MAX_SNAP_M`). It snaps a
        point to the nearest road its car may use however far that is, so a point on a private road or a soft track,
        which neither router uses, would otherwise preview from a road the build won't reach. From the path's
        `snapped_waypoints`, one per point; without them nothing is checked."""
        try:
            snapped = path["snapped_waypoints"]["coordinates"]
            if len(snapped) != len(points_xy):
                return
            sx, sy = to_xy.transform([float(c[0]) for c in snapped], [float(c[1]) for c in snapped])
        except (KeyError, TypeError, ValueError, IndexError):
            return
        moved = np.hypot(np.asarray(sx) - points_xy[:, 0], np.asarray(sy) - points_xy[:, 1])
        for i, m in enumerate(moved):
            if m > MAX_SNAP_M:
                raise NoRoute(f"Point {i + 1} is {m:.0f} m from the nearest road or track a car can use, and a build "
                              f"only takes points within {MAX_SNAP_M:.0f} m of one. Private roads and tracks, "
                              "driveways and car parks can't be built: move the point onto a public road or track.",
                              reason="a point snapped too far")

    @staticmethod
    def _spans_of(path: dict, detail: str, segments: int) -> list | None:
        """A path detail's value for each segment of the path, from its [from point, to point, value] spans,
        or None without it."""
        details = path.get("details")
        spans = details.get(detail) if isinstance(details, dict) else None
        if not isinstance(spans, list):
            return None
        out: list = [None] * segments
        try:
            for a, b, value in spans:
                for k in range(max(int(a), 0), min(int(b), segments)):
                    out[k] = value
        except (TypeError, ValueError):
            return None
        return out

    @staticmethod
    def _access(path: dict, xy: np.ndarray, names: list[str | None] | None) -> list[dict]:
        """The stretches on a track or a forestry or farm road (`route_stage.access_spans`), from the
        `road_class` and `road_access` details, read as the build reads the ways' tags (`route_stage.access_kind`)."""
        n = len(xy) - 1
        classes = GraphHopperRouter._spans_of(path, GraphHopperRouter.CLASS_DETAIL, n) or [None] * n
        access = GraphHopperRouter._spans_of(path, GraphHopperRouter.ACCESS_DETAIL, n) or [None] * n
        kinds = []
        for c, a in zip(classes, access):
            tags = {"highway": str(c).lower()} if c is not None else {}
            if a is not None and str(a).lower() != "yes":
                tags["access"] = str(a).lower()
            kinds.append(route_stage.access_kind(tags))
        return route_stage.access_spans(cumulative(xy), kinds, names)

    @staticmethod
    def _soft(path: dict, xy: np.ndarray, names: list[str | None] | None) -> list[dict]:
        """The stretches on a soft track built as dirt (`route_stage.soft_kind`), from the `road_class`, `track_type`
        and `surface` details, read as the build reads the ways' tags. Without `surface` a soft track is taken to be
        untagged, so dirt; without `track_type`, none."""
        n = len(xy) - 1
        classes = GraphHopperRouter._spans_of(path, GraphHopperRouter.CLASS_DETAIL, n) or [None] * n
        grades = GraphHopperRouter._spans_of(path, GraphHopperRouter.TRACK_TYPE_DETAIL, n) or [None] * n
        surfaces = GraphHopperRouter._spans_of(path, GraphHopperRouter.SURFACE_DETAIL, n) or [None] * n
        kinds = []
        for c, g, s in zip(classes, grades, surfaces):
            tags = {"highway": str(c).lower()} if c is not None else {}
            if g is not None:
                tags["tracktype"] = str(g).lower()
            if s is not None:
                tags["surface"] = str(s).lower()
            kinds.append(route_stage.soft_kind(tags))
        return route_stage.access_spans(cumulative(xy), kinds, names)

    @staticmethod
    def _fords(path: dict, xy: np.ndarray) -> int:
        """How many fords the path goes through, from the `road_environment` detail."""
        env = GraphHopperRouter._spans_of(path, GraphHopperRouter.ENVIRONMENT_DETAIL, len(xy) - 1)
        if env is None:
            return 0
        return len(route_stage._spans(cumulative(xy), [str(v).lower() == "ford" for v in env]))

    @staticmethod
    def _tunnels(path: dict, xy: np.ndarray) -> list[tuple[float, float]]:
        """The stretches through a tunnel, from the `road_environment` detail ([from point, to point, value])."""
        details = path.get("details")
        spans = details.get(GraphHopperRouter.ENVIRONMENT_DETAIL) if isinstance(details, dict) else None
        if not isinstance(spans, list):
            return []
        s = cumulative(xy)
        out = []
        try:
            for a, b, value in spans:
                a, b = int(a), int(b)
                if value == "tunnel" and 0 <= a < b < len(xy):
                    out.append((float(s[a]), float(s[b])))
        except (TypeError, ValueError):
            return []
        return out

    @staticmethod
    def _names(path: dict, segments: int) -> list[str | None] | None:
        """The road each segment of the path is on, from its `street_name` detail ([from point, to point, name]), or
        None without the detail (a U-turn is then judged on its shape alone)."""
        details = path.get("details")
        spans = details.get(GraphHopperRouter.STREET_DETAIL) if isinstance(details, dict) else None
        if not isinstance(spans, list):
            return None
        names: list[str | None] = [None] * segments
        try:
            for a, b, name in spans:
                for k in range(max(int(a), 0), min(int(b), segments)):
                    names[k] = str(name) if name is not None else None
        except (TypeError, ValueError):
            return None
        return names

    @staticmethod
    def _classes(path: dict, segments: int) -> list[str | None] | None:
        """The class of road each segment is on (OSM's `highway`), or None where the router doesn't say."""
        spans = GraphHopperRouter._spans_of(path, GraphHopperRouter.CLASS_DETAIL, segments)
        return None if spans is None else [None if v is None else str(v).lower() for v in spans]

    @staticmethod
    def _rings(path: dict, xy: np.ndarray) -> list[dict]:
        """The roundabouts the path drives, from its `roundabout` detail ([from point, to point, on a roundabout]):
        where along it, and the ring's radius fitted to the path's points round it (None with too few points)."""
        try:
            spans = [(int(a), int(b)) for a, b, on in path.get("details", {}).get(GraphHopperRouter.ROUNDABOUT_DETAIL, [])
                     if on is True]
        except (TypeError, ValueError):
            return []
        s = cumulative(xy)
        out = []
        for a, b in spans:
            if not 0 <= a < b < len(xy):
                continue
            out.append({"from_m": float(s[a]), "to_m": float(s[b]),
                        "radius_m": roundabouts.fit_radius(xy[a:b + 1])})
        return out

    @staticmethod
    def _error(r: httpx.Response) -> RoutingError:
        try:
            hints = r.json().get("hints") or []
        except ValueError:
            hints = []
        for hint in hints:
            details = str(hint.get("details", "")) if isinstance(hint, dict) else ""
            for name, (kind, text) in _GH_REASONS.items():
                if details.endswith(name):
                    index = hint.get("point_index")
                    which = f"Point {index + 1}" if isinstance(index, int) else "One of the points"
                    error = kind(text.format(which=which))  # OutOfArea isn't a RoutingError: no reason=
                    error.reason = f"router answered HTTP {r.status_code}, {name}"
                    return error
        return NoRoute("The router couldn't find a route between these points.",
                       reason=f"router answered HTTP {r.status_code}")


def guide(preview: RoutePreview, waypoints: Sequence[Waypoint]) -> list[list[Waypoint]] | None:
    """The preview's path as a job's guide (`Job.guide`): per leg, from each of the person's points to the next, points
    along it every GUIDE_STEP_M and on each short link (GUIDE_CORNER_DEG), for the build to route through so it drives the road the preview showed. Each point
    is placed on the path in order, nearest where it lies (the router moved it onto a road); None where one lies
    further than MAX_SNAP_M from the path after the last, which no preview the page accepted does."""
    coords = preview.get("coordinates") or []
    if len(coords) < 2 or len(waypoints) < 2:
        return None
    region = job_region(list(waypoints))
    to_xy = region.to_xy()
    lon = np.array([c[0] for c in coords], dtype=float)
    lat = np.array([c[1] for c in coords], dtype=float)
    xy = np.column_stack(to_xy.transform(lon, lat))
    s = cumulative(xy)
    a, d = xy[:-1], np.diff(xy, axis=0)
    len2 = np.maximum((d * d).sum(axis=1), 1e-12)
    along, after = [], 0.0
    loop = len(waypoints) > 2 and waypoints[0] == waypoints[-1]  # a circuit: its one first point is at both ends
    for i, w in enumerate(waypoints):
        p = np.array(to_xy.transform(w.lon, w.lat), dtype=float)
        t = np.clip(((p - a) * d).sum(axis=1) / len2, 0.0, 1.0)
        at = s[:-1] + t * np.sqrt(len2)
        if loop and i in (0, len(waypoints) - 1):
            end = 0 if i == 0 else -1
            if np.hypot(*(xy[end] - p)) > MAX_SNAP_M:
                return None
            after = float(s[end])
            along.append(after)
            continue
        dist = np.where(at >= after - 1e-6, np.hypot(*(a + d * t[:, None] - p).T), np.inf)
        k = int(np.argmin(dist))
        if not np.isfinite(dist[k]) or dist[k] > MAX_SNAP_M:
            return None
        after = float(at[k])
        along.append(after)
    step = max(GUIDE_STEP_M, float(s[-1]) / MAX_GUIDE_POINTS * 1.05)
    places = [np.arange(a0 + GUIDE_END_M, a1 - GUIDE_END_M, step) for a0, a1 in zip(along, along[1:])]
    # The pieces between two corners that have no point yet, for as long as there are points to spare.
    spare = MAX_GUIDE_POINTS - sum(len(at) for at in places)
    seg = np.flatnonzero(np.diff(s) > 1e-6)
    h = np.arctan2(d[seg, 1], d[seg, 0])
    turn_at, turn = s[seg[1:]], np.abs(np.angle(np.exp(1j * np.diff(h))))
    turned = np.concatenate([[0.0], np.cumsum(turn)])
    corners = turn_at[turn >= np.radians(GUIDE_CORNER_DEG)]
    pieces = np.column_stack([corners[:-1], corners[1:]])[np.diff(corners) >= GUIDE_LINK_MIN_M]
    legs = []
    for a0, a1, at in zip(along, along[1:], places):
        middles = [(p + q) / 2 for p, q in pieces if not ((at >= p) & (at <= q)).any()
                   and a0 + GUIDE_END_M <= (p + q) / 2 <= a1 - GUIDE_END_M][:spare]
        spare -= len(middles)
        at = np.sort(np.concatenate([at, middles]))
        stops = np.concatenate([[a0], at, [a1]])
        bends = np.diff(turned[np.searchsorted(turn_at, stops)]) >= np.radians(GUIDE_BEND_DEG)
        more = [m for p, q in zip(stops[:-1][bends], stops[1:][bends])
                for m in np.linspace(p, q, max(int(np.ceil((q - p) / GUIDE_BEND_STEP_M)), 1) + 1)[1:-1]
                if a0 + GUIDE_END_M <= m <= a1 - GUIDE_END_M][:spare]
        spare -= len(more)
        at = np.sort(np.concatenate([at, more]))
        legs.append([Waypoint(lon=round(float(x), 7), lat=round(float(y), 7))
                     for x, y in zip(np.interp(at, s, lon), np.interp(at, s, lat))])
    return legs


def line_ends(preview: RoutePreview, waypoints: Sequence[Waypoint]) -> list[Waypoint]:
    """A job's points with the start and finish where the preview's line has them. The person's own can be nearer
    another road: beside a junction, across a divided road, or where the router had to keep off the nearest
    (`GraphHopperRouter._keep_off`). The build, which takes the nearest, would then begin or end on that one and turn
    round to join the line. A circuit's one first point stays the same at both ends."""
    ends = [Waypoint(lon=float(c[0]), lat=float(c[1])) for c in (preview["coordinates"][0], preview["coordinates"][-1])]
    if waypoints[0] == waypoints[-1]:
        ends[1] = ends[0]
    return [ends[0], *waypoints[1:-1], ends[1]]


def on_preview(preview: RoutePreview, waypoints: Sequence[Waypoint], within_m: float = 2.0) -> bool:
    """Whether the points after the start and before the finish all lie on the preview's line, in order: a job the
    page made from that preview (`jobWaypoints` in app.js), rather than another road between the same two ends."""
    to_xy = job_region(list(waypoints)).to_xy()
    c = np.array(preview["coordinates"], dtype=float)
    xy = np.column_stack(to_xy.transform(c[:, 0], c[:, 1]))
    s = cumulative(xy)
    a, d = xy[:-1], np.diff(xy, axis=0)
    len2 = np.maximum((d * d).sum(axis=1), 1e-12)
    after = 0.0
    for w in waypoints[1:-1]:
        p = np.array(to_xy.transform(w.lon, w.lat), dtype=float)
        t = np.clip(((p - a) * d).sum(axis=1) / len2, 0.0, 1.0)
        at = s[:-1] + t * np.sqrt(len2)
        near = np.flatnonzero((np.hypot(*(a + d * t[:, None] - p).T) <= within_m) & (at >= after - within_m))
        if not len(near):
            return False
        after = float(at[near[0]])
    return True


def _eased(waypoints: Sequence[Waypoint], region: Region, route: Callable[..., RoutePreview],
           circuit: bool = False) -> RoutePreview:
    """A router's preview, with a route that turns back put right where the points allow it (`easing`)."""
    how = {"circuit": True} if circuit else {}
    return easing.ease(lambda points, avoid: route(points, region, avoid, **how), waypoints, region.to_xy(),
                       (RoutingError, OutOfArea), circuit=circuit)


def _logged(waypoints: Sequence[Waypoint], route: Callable[[], RoutePreview]) -> RoutePreview:
    """`route()`, with a WARNING in the service's log when it fails: what went wrong, how long it took, and how
    many points over how far. A route the preview refuses (`too_short`, `turns_back`) is logged at INFO, with how
    many points and how long the route is. Never the points themselves, which can place a person; a preview that
    works isn't logged at all."""
    started = time.monotonic()
    try:
        preview = route()
    except (RoutingError, OutOfArea) as e:  # OutOfArea here is the router's: the region check came first
        log.warning("route preview failed: %s (%s) after %.1f s; %d points, %.1f km point to point",
                    type(e).__name__, getattr(e, "reason", None) or "no reason given",
                    time.monotonic() - started, len(waypoints), _point_to_point_m(waypoints) / 1000)
        raise
    for kind in ("too_short", "turns_back"):
        if kind in preview:
            log.info("route preview refused: %s; %d points, %.2f km route", kind, len(waypoints),
                     preview["length_m"] / 1000)
            break
    return preview


def _region_logged(waypoints: Sequence[Waypoint]) -> Region:
    """`check_region`, with an INFO line in the service's log when it refuses the points: how many, and how far
    apart. Never the points themselves."""
    try:
        return check_region(waypoints)
    except OutOfArea:
        log.info("route preview refused: out_of_area; %d points, %.1f km point to point", len(waypoints),
                 _point_to_point_m(waypoints) / 1000)
        raise


def _failure(e: Exception) -> str:
    """An HTTP client failure for the log, by kind: no URL, which can carry the points."""
    return "timed out" if isinstance(e, httpx.TimeoutException) else f"no answer ({type(e).__name__})"


def _point_to_point_m(waypoints: Sequence[Waypoint]) -> float:
    """The straight-line distance from each point to the next, added up (metres, on a sphere)."""
    if len(waypoints) < 2:
        return 0.0
    lon = np.radians([w.lon for w in waypoints])
    lat = np.radians([w.lat for w in waypoints])
    a = (np.sin(np.diff(lat) / 2) ** 2
         + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(np.diff(lon) / 2) ** 2)
    return float((2 * 6_371_008.8 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))).sum())


def _sentence(text: str) -> str:
    text = text.strip()
    return (text[:1].upper() + text[1:] + ("" if text.endswith(".") else ".")) if text else text
