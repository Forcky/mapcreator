"""Stage 1: snap the job's waypoints to OSM and write the routed polyline with its tags.

Roads come from the local OSM index when `osm_index` is set (production), else from Overpass
(development); see `providers/osm/roads.py`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import asdict

import httpx
import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator.config import Settings
from mapcreator.core import bridge_records, stone_arches
from mapcreator.core import centreline
from mapcreator.core import circuit as circuit_core
from mapcreator.core import combined
from mapcreator.core import crossings as crossings_core
from mapcreator.core import farm_gates
from mapcreator.core import gates as gates_core
from mapcreator.core import junctions as junctions_core
from mapcreator.core import layout as layout_core
from mapcreator.core import police_car, pram_ramps
from mapcreator.core import rail_and_paths, railways
from mapcreator.core import section as section_core
from mapcreator.core import ramps as ramps_core
from mapcreator.core import signals as signals_core
from mapcreator.core import lane_marks, motorway_signs, motorways
from mapcreator.core import bus_stops as bus_core
from mapcreator.core import signs as signs_core
from mapcreator.core import school_zones, speed_humps
from mapcreator.core import usual_roads
from mapcreator.core.centreline import cumulative
from mapcreator.job import Job, Junctions
from mapcreator.pipeline import follow_road, joins, race_track
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers import venues
from mapcreator.providers.base import OSM, OSM_LINES
from mapcreator.providers.osm import graph as osm_graph
from mapcreator.providers.osm import index as osm_index
from mapcreator.providers.osm import line_fixes
from mapcreator.providers.osm import roads as osm_roads
from mapcreator.providers.osm.overpass import RACEWAY
from mapcreator.regions import job_region

log = logging.getLogger(__name__)

STAGE = "01_route"
# How the roads were selected from OpenStreetMap (`osm_roads.selection`), for the track's ATTRIBUTION.txt.
OSM_SELECTION = "osm_selection.json"
# The side-road junctions and roundabouts along the route (`core.junctions`; the format is in docs/ac-format.md).
JUNCTIONS = "junctions.json"
# The roads crossing over or under the route without meeting it (`core.crossings`; the format is in docs/ac-format.md).
CROSSINGS = "crossings.json"
# The railways and paths crossing over or under the route (`core.rail_and_paths`; the format is in docs/ac-format.md).
CROSSING_LINES = "crossing_lines.json"
# The ramps leaving or joining the route at a slip angle (`core.ramps`; the format is in docs/ac-format.md).
RAMPS = "ramps.json"
# The driveways, service roads, tracks and private roads leaving the route, whose mouths are kept clear
# (`core.junctions.find_driveways`; the format is in docs/ac-format.md).
DRIVEWAYS = "driveways.json"
# The traffic signal sites along the route, from OSM's tagged road nodes (`core.signals`; the format is in
# docs/ac-format.md).
SIGNALS = "signals.json"
# The regulatory signs (GIVE WAY and STOP where OSM tags them, ONE WAY and NO ENTRY from `oneway`, pedestrian crossing
# signs) and zebra crossings along the route (`core.signs`; the format is in docs/ac-format.md).
SIGNS = "signs.json"
MOTORWAY_EXITS = "motorway_exits.json"  # `core.motorway_signs.find`
# The mapped bus stops beside the route (`core.bus_stops`).
BUS_STOPS = "bus_stops.json"
# The pedestrian crossings mapped on the route, where pram ramps go (`core.pram_ramps`; the format is in
# docs/ac-format.md).
PEDESTRIAN_CROSSINGS = "pedestrian_crossings.json"
# The speed humps, raised tables and speed cushions mapped on the route (`core.speed_humps`; the format is in
# docs/ac-format.md).
SPEED_HUMPS = "speed_humps.json"
# A road authority's bridge records matched to OSM's bridges, and where OSM's clearances and theirs disagree
# (`core.bridge_records`): written only where the build reads records (`structures` in the settings).
BRIDGE_RECORDS = "bridge_records.json"
# The sources this stage used beyond OSM, for the track's ATTRIBUTION.txt (the bridge records', where one matched).
ATTRIBUTIONS = "attributions.json"
# How much road lies within NEAR_M of the route (`roads_near_km`), and whether the stages that take the most memory run one
# after the other (`pipeline.runner`): above CITY_KM, or on a road longer than its region's `in_turn_km`. 51 km of
# Manchester's M60 has 384 km near it, 25 km of Glasgow's M8 260 and 8 km across Dartmoor 11. Glasgow's took 3.5 GB with the
# two side by side.
ROADS_NEAR = "roads_near.json"
NEAR_M = 300.0
CITY_KM = 300.0
RECORDS_MARGIN_M = 200.0  # the bridge records are read in the route's box with this much more round it


class RouteTooLong(osm_graph.RouteError):
    """A user-facing error: the route between the waypoints is longer than the job allows."""


class RouteTooShort(osm_graph.RouteError):
    """A user-facing error: the route between the waypoints is too short for a layout's start and finish gates."""
    length_m: float | None = None  # how long it is (`too_short`)


class RouteTurnsBack(osm_graph.RouteError):
    """A user-facing error: the route goes back over road it has already driven, usually because a point landed on
    a side road or past a junction. A track can't use the same road twice, and its AI line can't turn on the spot."""


RETRACE_LIMIT_M = 1.0  # every route built before this check measured 0 m
# The shortest route the build takes: room for the start and finish gates (`core.layout.MIN_LENGTH_M`), and a little
# more, as smoothing the centreline takes a few metres off a route's corners. (10 Dec 2026: a 28 m route got as far as
# the layouts, and failed there with an internal error.)
MIN_LENGTH_M = layout_core.MIN_LENGTH_M + 10.0


# And the shortest circuit: both directions' grids and three timing gates, each on its own piece of road.
MIN_CIRCUIT_M = 300.0


def too_short_message(length_m: float, *, closed: bool = False) -> str:
    """What to tell the person about a route shorter than `MIN_LENGTH_M` (or a circuit than `MIN_CIRCUIT_M`), in the
    build's words and the preview's."""
    if closed:
        return (f"The circuit is {_distance(length_m)} round; a lap needs at least {_distance(MIN_CIRCUIT_M)} of road. "
                "Move the points further apart.")
    return (f"The route is {_distance(length_m)} long; a track needs at least {_distance(MIN_LENGTH_M)} of road "
            "for its start and finish gates. Move the points further apart.")


def too_short(length_m: float, *, closed: bool = False) -> RouteTooShort:
    """The refusal of a route this long (`too_short_message`)."""
    error = RouteTooShort(too_short_message(length_m, closed=closed), kind="circuit_too_short" if closed else "too_short")
    error.length_m = length_m
    return error


# The preview refuses a corner this much short of the build's limit: its line is rounded on the way from the router, and
# a corner it measured at 149.7 degrees was over 150 in the build (Alpine Crescent into Dalmonte Grove, Dec 2026).
PREVIEW_MARGIN_DEG = 1.5


def turn_back(xy: np.ndarray, margin_deg: float = 0.0) -> tuple[int, float] | None:
    """Where the route first goes back the way it came: the index of the point, and how much road it drives twice
    (metres). Either a segment runs over road already driven (`centreline.retraced`), or a single node turns harder
    than `centreline.REVERSAL_DEG`, as where two points on one stretch of road send it out and back. No route built
    before this check had either: its sharpest single-node turn was a junction in Richmond, 108 degrees.
    `margin_deg`: refuse a single node this much sooner (the preview's, `PREVIEW_MARGIN_DEG`)."""
    xy = np.asarray(xy, dtype=float)
    retraced_m, first = centreline.retraced(xy)
    found = [first] if first is not None and retraced_m > RETRACE_LIMIT_M else []
    seg = np.diff(xy, axis=0)
    keep = np.flatnonzero(np.hypot(*seg.T) > 1e-6)
    if len(keep) >= 2:
        h = np.arctan2(seg[keep, 1], seg[keep, 0])
        turn = np.degrees(np.abs(np.angle(np.exp(1j * np.diff(h)))))
        found += [int(i) for i in keep[1:][turn > centreline.REVERSAL_DEG - margin_deg]]  # the node the turn is at
    return (min(found), retraced_m) if found else None


def u_turn(xy: np.ndarray, rings: Sequence[tuple[float, float]] = (),
           names: Sequence[str | None] | None = None) -> int | None:
    """Where the route first makes a U-turn out of corners close together: more than `centreline.REVERSAL_DEG`
    within `centreline.REVERSAL_SPAN_M` (`NAMED_REVERSAL_SPAN_M` with `names`). A point on
    the far side of a divided road does it, sending the route through a gap in the median and back down the other
    carriageway. Each corner is an ordinary turn, and no road is driven twice, so `turn_back` doesn't see it
    (12 Nov 2026: a 10 m gap, rounded to a 2.3 m bend that folded the road over itself). The index is the node where the U-turn starts.

    `rings`: the stretches on a roundabout (from, to, in metres along `xy`), which are left to validation. The path
    round a small ring can turn as hard, and a build can still go round it on request.

    `names`: the name of the road each segment of `xy` is on, where known. A U-turn then has to leave the road and
    come back onto it: the same road before the first corner and after the last, and another between, as through the
    median onto the other carriageway, or into a side street and straight back out. A hairpin on one road, and a turn
    off one road into a tight loop on another (a court's turning circle), are left to validation. (Tasmania, Nov
    2026: 38 roads have a hairpin drawn this tight, and 26 of them pass validation or can be built on request; no
    path through any of 391 roundabouts was refused.)"""
    xy = np.asarray(xy, dtype=float)
    seg = np.diff(xy, axis=0)
    keep = np.flatnonzero(np.hypot(*seg.T) > 1e-6)
    if len(keep) < 2:
        return None
    h = np.arctan2(seg[keep, 1], seg[keep, 0])
    turn = np.degrees(np.angle(np.exp(1j * np.diff(h))))  # signed, at the nodes keep[1:]
    node = keep[1:]
    at = cumulative(xy)[node]
    on_ring = np.zeros(len(node), dtype=bool)
    for a, b in rings:
        on_ring |= (at >= a - 1.0) & (at <= b + 1.0)
    span = centreline.REVERSAL_SPAN_M if names is None else centreline.NAMED_REVERSAL_SPAN_M
    for i in range(len(turn)):
        end = int(np.searchsorted(at, at[i] + span, side="right"))
        if on_ring[i:end].any():
            continue
        for j in i + np.flatnonzero(np.abs(np.cumsum(turn[i:end])) > centreline.REVERSAL_DEG):
            if names is None or _comes_back(names, int(keep[i]), int(keep[j + 1])):
                return int(node[i])
    return None


def _comes_back(names: Sequence[str | None], before: int, after: int) -> bool:
    """Whether the route leaves the road segment `before` is on and comes back onto it by segment `after`."""
    road = names[before] or ""
    return (names[after] or "") == road and any((names[k] or "") != road for k in range(before + 1, after))


def ring_spans(route: osm_graph.Route) -> list[tuple[float, float]]:
    """The stretches of a routed line on a roundabout's ways, in metres along it, for `u_turn`."""
    return _spans(cumulative(route.xy), [route.ways[w]["tags"].get("junction") in junctions_core.RING
                                         for w in route.seg_way])


def tunnel_spans(route: osm_graph.Route) -> list[tuple[float, float]]:
    """The stretches of a routed line through a tunnel (any `tunnel` tag but `no`), in metres along it, for the
    preview's note (`core.tunnels` builds each as a covered box, or says why it's left an open cutting)."""
    return _spans(cumulative(route.xy), [route.ways[w]["tags"].get("tunnel") not in (None, "no")
                                         for w in route.seg_way])


def _spans(s: np.ndarray, flags: Sequence[bool]) -> list[tuple[float, float]]:
    """The runs of flagged segments, as (from, to) in metres along a line whose stations are `s`."""
    out, k = [], 0
    while k < len(flags):
        if flags[k]:
            e = k
            while e + 1 < len(flags) and flags[e + 1]:
                e += 1
            out.append((float(s[k]), float(s[e + 1])))
            k = e + 1
        else:
            k += 1
    return out


def segment_names(route: osm_graph.Route) -> list[str | None]:
    """The name of the road each segment of a routed line is on, for `u_turn`."""
    return [route.ways[w]["tags"].get("name") for w in route.seg_way]


# ----- forestry roads and tracks (the forestry tracks research, phase 1) -----

# Access values a route may use that still deserve a note: the road is someone's to close (Q3).
RESTRICTED_ACCESS = ("forestry", "permit", "agricultural")
# The line the track's description and ATTRIBUTION.txt carry when its route uses a track or one of those roads (Q8).
ACCESS_LINE = ("Includes forestry roads and tracks, built as closed roads. The real roads may be closed, gated or "
               "private: don't drive them without permission.")


def access_kind(tags: dict) -> str | None:
    """What the preview notes about a road or track the route uses: "forestry", "permit" or "agricultural" when the
    first access key a car obeys says so (`graph.access_value`), else "track" for any `highway=track`; None for an
    ordinary road. A forestry road closed to other motor vehicles (`graph.forestry_closed`) is "forestry" too."""
    if osm_graph.forestry_closed(tags):
        return "forestry"
    found = osm_graph.access_value(tags)
    values = [v.strip() for v in found[1].split(";")] if found else []
    for kind in RESTRICTED_ACCESS:
        if kind in values:
            return kind
    return "track" if tags.get("highway") == "track" else None


def access_spans(s: np.ndarray, kinds: Sequence[str | None],
                 names: Sequence[str | None] | None = None) -> list[dict]:
    """The stretches of a line whose segments have one `access_kind`, in order: `{"kind", "from_m", "to_m", "name"}`,
    the name the stretch's longest part has (or None). `s` is the line's stations, one more than `kinds`."""
    out: list[dict] = []
    k = 0
    while k < len(kinds):
        kind = kinds[k]
        e = k
        while e + 1 < len(kinds) and kinds[e + 1] == kind:
            e += 1
        if kind is not None:
            by_name: dict[str, float] = {}
            for j in range(k, e + 1):
                name = names[j] if names is not None else None
                if name:
                    by_name[name] = by_name.get(name, 0.0) + float(s[j + 1] - s[j])
            out.append({"kind": kind, "from_m": float(s[k]), "to_m": float(s[e + 1]),
                        "name": max(by_name, key=by_name.get) if by_name else None})
        k = e + 1
    return out


def route_access_spans(route: osm_graph.Route) -> list[dict]:
    """`access_spans` of a routed line, from its ways' tags."""
    return access_spans(cumulative(route.xy), [access_kind(route.ways[w]["tags"]) for w in route.seg_way],
                        segment_names(route))


def track_metres(route: osm_graph.Route) -> float:
    """Metres of the route on `highway=track`."""
    seg = np.hypot(*np.diff(route.xy, axis=0).T)
    return float(sum(m for m, w in zip(seg, route.seg_way) if route.ways[int(w)]["tags"].get("highway") == "track"))


def ford_count(route: osm_graph.Route) -> int:
    """How many fords the route drives through, as ways tagged `ford` (or `highway=ford`). A ford mapped on a node of
    the road, as most are, isn't in the data the build routes on, so it isn't counted."""
    flags = [gates_core.is_ford_way(route.ways[w]["tags"]) for w in route.seg_way]
    return len(_spans(cumulative(route.xy), flags))


def access_message(kind: str, from_m: float, length_m: float, name: str | None = None) -> str:
    """The preview's note about a stretch of the route on a track or a forestry, permit or farm road (Q3 and §2c)."""
    of = f"{_distance(length_m)} of this route{f' ({name})' if name else ''}"
    where = f"The first {of}" if from_m < 1.0 else f"From {_distance(from_m)}, {of}"
    if kind == "forestry":
        return (f"{where} is a forestry road (access=forestry). In the game it's a closed road. The real road is "
                "managed for logging and can be closed or gated: don't drive it without the manager's permission.")
    if kind == "permit":
        return (f"{where} needs a permit (access=permit). In the game it's a closed road. The real road can be closed "
                "or gated: don't drive it without permission.")
    if kind == "agricultural":
        return (f"{where} is a farm road (access=agricultural). In the game it's a closed road. The real road is for "
                "farm vehicles and may be gated or private: don't drive it without the owner's permission.")
    return (f"{where} is a track. Tracks like this are often on forestry or private land, with gates. In the game it's "
            "a closed road; the real one may not be open to the public.")


def soft_kind(tags: dict) -> str | None:
    """The grade of a soft track the build draws as dirt (`section.track_surface`): "grade4" or "grade5" for a track so
    graded whose `surface` doesn't say gravel or a seal; None for anything else. The preview notes it (phase 2)."""
    grade = str(tags.get("tracktype") or "").strip().lower()
    if tags.get("highway") != "track" or grade not in section_core.SOFT_GRADES:
        return None
    return grade if (section_core.surface_class(tags) or section_core.DIRT) == section_core.DIRT else None


def route_soft_spans(route: osm_graph.Route) -> list[dict]:
    """The stretches of a routed line on a soft track drawn as dirt (`soft_kind`), as `access_spans` gives them."""
    return access_spans(cumulative(route.xy), [soft_kind(route.ways[w]["tags"]) for w in route.seg_way],
                        segment_names(route))


def soft_message(grade: str, from_m: float, length_m: float, name: str | None = None) -> str:
    """The preview's note about a stretch of the route on a soft track (`soft_kind`), as the forestry tracks research
    words it: "From 2.0 km, 0.8 km is a soft track (grade 4). In the game it's loose dirt."."""
    of = f"{_distance(length_m)}{f' ({name})' if name else ''}"
    where = f"The first {of}" if from_m < 1.0 else f"From {_distance(from_m)}, {of}"
    return f"{where} is a soft track (grade {grade.removeprefix('grade')}). In the game it's loose dirt."


def gates_message(fords: int = 0) -> str:
    """The preview's note about the gates and fords on a track (Q7), counting the fords where the router knows them:
    the build draws gates open and fords as a shallow wet dip (`core.gates`)."""
    counted = f"The route goes through {fords} ford{'s' if fords != 1 else ''}. " if fords else ""
    return (f"{counted}Gates and cattle grids mapped on the route are drawn open, and fords as a shallow dip with water "
            "in it (dry in the outback).")


def uses_restricted_roads(runs: list[dict]) -> bool:
    """Whether a route's runs (runs.json) use a track or a forestry, permit or farm road: then the track's description
    and ATTRIBUTION.txt carry `ACCESS_LINE`."""
    return any(access_kind(r.get("tags") or {}) is not None for r in runs)


def tracks_for(bbox: tuple[float, float, float, float], settings: Settings, *, fetch=None) -> tuple[dict, bool]:
    """The tracks and public service roads a route may be found on in `bbox` (`osm_roads.tracks_for_bbox`) and whether
    the tracks carry their grades. None to be had (an index from before layout 4, or Overpass not answering): none, and
    the route keeps to roads."""
    try:
        return osm_roads.tracks_for_bbox(bbox, settings, **({"fetch": fetch} if fetch is not None else {}))
    except osm_roads.INDEX_ERRORS:
        log.warning("tracks not routed: the OSM index was built before tracks were kept")
    except httpx.HTTPError:
        log.warning("tracks not routed: the Overpass server didn't answer")
    return {"elements": []}, False


def with_ways(data: dict, extra: dict, ids: set[int] | None = None) -> dict:
    """`data` (Overpass-style JSON) with the ways of `extra` (those in `ids`, or all) and the nodes they use added.
    A way `data` has already stays as it is there."""
    known = {e["id"] for e in data["elements"] if e["type"] == "way"}
    ways = [e for e in extra.get("elements", [])
            if e["type"] == "way" and e["id"] not in known and (ids is None or e["id"] in ids)]
    if not ways:
        return data
    have = {e["id"] for e in data["elements"] if e["type"] == "node"}
    used = {n for w in ways for n in w["nodes"]} - have
    nodes = [e for e in extra["elements"] if e["type"] == "node" and e["id"] in used]
    old_nodes = [e for e in data["elements"] if e["type"] == "node"]
    old_ways = [e for e in data["elements"] if e["type"] != "node"]
    return {**data, "elements": old_nodes + nodes + old_ways + ways}


# A guide point (`Job.guide`) is followed only where it lies this close to a road the build may use, and that road is
# clearly the one under it: every other way at least GUIDE_MARGIN_M further off. Elsewhere (a junction's middle, a
# road the build's data lacks or refuses, a divided road's other side close by) it's left out, and the route finds
# its own way past.
GUIDE_SNAP_M = 5.0
GUIDE_MARGIN_M = 1.5


def guide_points(g: osm_graph.RoadGraph, points_xy: np.ndarray) -> np.ndarray:
    """The guide points (`Job.guide`, one leg's, in the region's metres) the build follows on `g`: those plainly on one
    road a route may use (GUIDE_SNAP_M, GUIDE_MARGIN_M), in order."""
    pts = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    if not len(pts) or not len(g.seg_a):
        return pts[:0]
    ok = osm_graph.usable(g)
    a, b = g.xy[g.seg_a], g.xy[g.seg_b]
    d = b - a
    len2 = np.maximum((d * d).sum(axis=1), 1e-12)
    keep = []
    for p in pts:
        t = np.clip(((p - a) * d).sum(axis=1) / len2, 0.0, 1.0)
        dist = np.hypot(*(a + d * t[:, None] - p).T)
        best = np.where(ok, dist, np.inf)
        k = int(np.argmin(best))
        if best[k] > GUIDE_SNAP_M:
            continue
        other = dist[g.seg_way != g.seg_way[k]]
        if len(other) and float(other.min()) < best[k] + GUIDE_MARGIN_M:
            continue
        keep.append(p)
    return np.array(keep).reshape(-1, 2)


# A corner this near the route's start or finish, with too little road beyond it to round it to END_CORNER_M, ends the
# route instead (`trim_ends`). Validation refuses a bend under 5 m; the margin is for smoothing.
END_TRIM_M = 15.0
END_CORNER_M = 6.0
# Nodes this close together make one corner there: a hairpin drawn as four of them 0.5 m apart, say.
END_CORNER_SPAN_M = 3.0


def trim_ends(route: osm_graph.Route) -> osm_graph.Route:
    """The route without a stub of road at its start or finish that it turns off at once: a point placed a metre round
    the corner from the road meant. The corner can't be rounded in the road there is before it (Dec 2026: a 90 degree
    corner 1 m from the start came out as a 4.8 m bend, refused at the very end of the build), so the route starts at
    it. So does a hairpin drawn far tighter than that, as four mild corners half a metre apart, 13 m before a finish on a
    forest track (Dec 2026, near Coffs Harbour). Never so much that the route is too short, and never a circuit, which has no ends."""
    if circuit_core.is_closed(route.xy, 0.01):
        return route
    xy, seg_way = route.xy, route.seg_way
    for _ in range(2):  # the start, then, turned round, the finish
        while len(xy) > 2:
            s = cumulative(xy)
            d = np.diff(xy, axis=0)
            h = np.arctan2(d[:, 1], d[:, 0])
            turn = np.angle(np.exp(1j * np.diff(h)))  # at xy[1:-1]
            at = s[1:-1]
            # Each corner with those just past it: how far it turns in all, and its last node.
            total = np.concatenate([[0.0], np.cumsum(turn)])
            last = np.searchsorted(at, at + END_CORNER_SPAN_M, side="right") - 1
            turn = np.abs(total[last + 1] - total[:-1])
            room = at * centreline.END_SHARE / np.maximum(np.tan(np.minimum(turn, np.radians(179.0)) / 2), 1e-9)
            cut = np.flatnonzero((at <= END_TRIM_M) & (turn >= np.radians(centreline.CORNER_MIN_DEG))
                                 & (room < END_CORNER_M))
            if not len(cut):
                break
            node = int(last[cut[-1]]) + 1
            if s[-1] - s[node] < MIN_LENGTH_M:
                break
            xy, seg_way = xy[node:], seg_way[node:]
        xy, seg_way = xy[::-1], seg_way[::-1]
    if len(xy) == len(route.xy):
        return route
    log.info("route: %.1f m cut off its ends, before a corner with no room to round it",
             cumulative(route.xy)[-1] - cumulative(xy)[-1])
    return osm_graph.Route(xy=xy, seg_way=seg_way, ways=route.ways, retraced_m=centreline.retraced(xy)[0])


def find_route(data: dict, tracks: dict, routable: bool, to_xy, waypoints_xy: np.ndarray, *,
               max_snap_m: float | None = None,
               guide: list[np.ndarray] | None = None) -> tuple[osm_graph.Route, osm_graph.RoadGraph, dict]:
    """Route through the waypoints on the roads in `data` and the `tracks` (with the public service roads; tracks
    refused by name unless `routable`), then read it against the roads and only the tracks and service roads it uses:
    the route, that graph and that data. The rest of the build works on those, so a track or service road leaving the
    route is a driveway's mouth (`find_driveways`), never a junction. `guide`: per leg, the points along the preview's
    path (`Job.guide`, in the region's metres) to route through too, where they're plainly on a road (`guide_points`)."""
    full = osm_graph.build(with_ways(data, tracks), to_xy, tracks=routable)
    kw = {"max_snap_m": max_snap_m} if max_snap_m is not None else {}
    points = np.asarray(waypoints_xy, dtype=float)
    if guide is not None:
        legs = [guide_points(full, leg) for leg in guide]
        points = np.vstack([points[:1]] + [np.vstack([leg, points[i + 1:i + 2]]) for i, leg in enumerate(legs)])
    try:
        route = osm_graph.route(full, points, **kw)
    except osm_graph.RouteError as e:
        if guide is not None and e.point is not None:  # an index into `points`, guide points and all
            e.xy = points[e.point]
        raise
    route = trim_ends(route)
    used = {route.ways[int(w)]["id"] for w in route.seg_way
            if route.ways[int(w)]["tags"].get("highway") in ("track", "service", RACEWAY)}
    data = with_ways(data, tracks, used) if used else data
    g = osm_graph.build(data, to_xy)
    return route.on(g), g, data


# A guided route the build refuses is tried again without the guide's points this near the spot, further out each time:
# a point on the wrong side of a divided road turns the route round at the next gap in the median, a few hundred metres
# away (`find_guided_route`). What's found then has to pass this near every guide point, and be at most this much
# longer than the path (`_strays`).
GUIDE_DROP_M = (60.0, 150.0, 300.0, 600.0)
GUIDE_NEAR_M = 50.0
GUIDE_LONGER, GUIDE_LONGER_M = 1.1, 200.0


def _guide_path(points_xy: np.ndarray, guide: list[np.ndarray]) -> np.ndarray:
    """The preview's path as the job gives it: the person's points with each leg's guide points between them."""
    return np.vstack([points_xy[:1]] + [np.vstack([np.reshape(leg, (-1, 2)), points_xy[i + 1:i + 2]])
                                        for i, leg in enumerate(guide)])


def _strays(xy: np.ndarray, points_xy: np.ndarray, guide: list[np.ndarray]) -> bool:
    """Whether a route isn't the preview's path (GUIDE_NEAR_M, GUIDE_LONGER; a point as the person placed it may be as
    far off it as any build takes, `MAX_SNAP_M`)."""
    leg_points = np.vstack([np.reshape(leg, (-1, 2)) for leg in guide])
    for pts, near_m in ((leg_points, GUIDE_NEAR_M), (points_xy, osm_graph.MAX_SNAP_M)):
        if len(pts) and np.hypot(*(_nearest_on_line(pts, xy) - pts).T).max() > near_m:
            return True
    seen = cumulative(_guide_path(points_xy, guide))[-1]
    return bool(cumulative(xy)[-1] > seen * GUIDE_LONGER + GUIDE_LONGER_M)


def refusal(route: osm_graph.Route, points_xy: np.ndarray, max_length_km: float, *,
            closed: bool = False) -> osm_graph.RouteError | None:
    """Why the build refuses a route as drawn, in the words it tells the person, or None where it doesn't: too long,
    too short, turning back on itself (`points_xy`, the person's points, name the place), a U-turn or back alongside
    itself. `closed`: a circuit, which can't meet or cross itself either."""
    s = cumulative(route.xy)
    length = float(s[-1])
    if length > max_length_km * 1000:
        return RouteTooLong(f"The route is {length / 1000:.1f} km; the limit is {max_length_km:g} km.", kind="too_long")
    if length < (MIN_CIRCUIT_M if closed else MIN_LENGTH_M):
        return too_short(length, closed=closed)
    back = turn_back(route.xy)
    if back is not None:
        # A circuit's last point is its first again: name it as the first.
        place = turn_back_place(route.xy, back[0], back[1], points_xy[:-1] if closed else points_xy,
                                segment_names(route))
        return RouteTurnsBack(turns_back_message(back[1], float(s[back[0]]), **place, closed=closed),
                              kind="side_road" if place.get("side_street") else "turns_back",
                              point=place.get("point"), xy=route.xy[back[0]], along_m=float(s[back[0]]))
    u = u_turn(route.xy, ring_spans(route), segment_names(route))
    if u is not None:
        return RouteTurnsBack(u_turn_message(float(s[u])), kind="u_turn", xy=route.xy[u], along_m=float(s[u]))
    over = []
    if closed:
        meets, over = circuit_core.crosses_itself(route.xy, race_track.levels(route))
        if meets:
            met = meets[0]
            at = [float(np.interp(met[0], s, route.xy[:, k])) for k in (0, 1)]
            return RouteTurnsBack(meets_itself_message(), kind="crosses_itself", xy=(at[0], at[1]), along_m=met[0])
    beside = alongside(route.xy, closed=closed, over=over)
    if beside is not None:
        return RouteTurnsBack(alongside_message(float(s[beside[0]]), beside[1]), kind="alongside",
                              xy=route.xy[beside[0]], along_m=float(s[beside[0]]))
    return None


def locate(error: osm_graph.RouteError, to_lonlat, waypoints: Sequence) -> osm_graph.RouteError:
    """`error` with `lon`/`lat` set for the web page to mark: its spot (`xy`, the region's metres, through
    `to_lonlat`), or else the waypoint it names (`point`, 0-based, into the job's `waypoints`)."""
    if error.xy is not None:
        lon, lat = to_lonlat.transform(error.xy[0], error.xy[1])
        error.lon, error.lat = float(lon), float(lat)
    elif error.point is not None and 0 <= error.point < len(waypoints):
        error.lon, error.lat = float(waypoints[error.point].lon), float(waypoints[error.point].lat)
    return error


def find_guided_route(data: dict, tracks: dict, routable: bool, to_xy, points_xy: np.ndarray,
                      guide: list[np.ndarray] | None, max_length_km: float, *,
                      circuit: bool = False) -> tuple[osm_graph.Route, osm_graph.RoadGraph, dict]:
    """The route the build drives: along the preview's path (`guide`) where that gives one the build accepts, so the
    road built is the road the person saw; else, or without a guide, through the person's points alone, as before,
    raising why that's refused (`refusal`). On 21 Dec 2026 a Canberra road the preview passed was refused five times
    over: routed through the points alone, the build's own roads took point 2 into a side street and back out.

    `circuit`: the points go round a loop, and the route comes back started and finished at its seam (`at_seam`).

    One point on the preview's path can spoil it: beside a junction or on a divided road, the build's roads can put it
    on the wrong one, so the route turns back there. The path is then followed again without the points near that
    spot, further out each time (`GUIDE_DROP_M`), the person's middle points among them, which lie on the path or beside
    it; the start and finish stay. The route found must still be the path (`_strays`).

    A circuit has no ends to stay: where the spot is near its first point, which is also its last, that's left out like
    any other. The lap is then followed round from the path's point furthest from there, and started again at the place
    nearest the person's first point."""
    points_xy = np.asarray(points_xy, dtype=float)
    legs, ends, first_out = guide, points_xy, False
    soft = _guide_path(points_xy, guide)[1:-1] if guide else np.zeros((0, 2))
    for drop_m in GUIDE_DROP_M if guide else ():
        try:
            found = find_route(data, tracks, routable, to_xy, ends, guide=legs)
            if first_out:
                found = (_started_near(found[0], points_xy[0]), *found[1:])
            found, why = _judged(found, points_xy, max_length_km, circuit, to_xy, tracks)
        except osm_graph.RouteError as e:
            why = e
        if why is None and legs is not guide and _strays(found[0].xy, points_xy, guide):
            log.info("route: without the points near a turn, the preview's path is lost")
            break
        if why is None:
            log.info("route: following the preview's path (%d guide points)", sum(len(leg) for leg in legs))
            return found
        log.info("route: the preview's path can't be followed (%s)", why)
        if why.xy is None or not len(soft):
            break
        soft = soft[np.hypot(*(soft - why.xy).T) > drop_m]
        first_out = first_out or (circuit and float(np.hypot(*(points_xy[0] - why.xy))) <= drop_m)
        if first_out and len(soft):
            k = int(np.argmax(np.hypot(*(soft - points_xy[0]).T)))
            legs, ends = [np.vstack([soft[k + 1:], soft[:k]])], soft[[k, k]]
        else:
            legs, ends, first_out = [soft], points_xy[[0, -1]], False
    if guide:
        log.info("route: routing through the points alone")
    found, why = _judged(find_route(data, tracks, routable, to_xy, points_xy), points_xy, max_length_km, circuit,
                         to_xy, tracks)
    if why is not None:
        raise why
    return found


def _started_near(route: osm_graph.Route, p: np.ndarray) -> osm_graph.Route:
    """A closed route started again at its place nearest `p`; any other as it is."""
    if not circuit_core.is_closed(route.xy, 0.01):
        return route
    s = cumulative(route.xy)
    near = _nearest_on_line(np.reshape(p, (1, 2)), route.xy)[0]
    a, b = route.xy[:-1], route.xy[1:]
    # The segment it's on: there the way to it from both ends is no longer than the segment.
    k = int(np.argmin(np.hypot(*(a - near).T) + np.hypot(*(b - near).T) - np.diff(s)))
    xy, seg_way = circuit_core.roll(route.xy, route.seg_way, float(s[k] + np.hypot(*(near - a[k]))))
    return osm_graph.Route(xy=xy, seg_way=seg_way, ways=route.ways, retraced_m=route.retraced_m)


def _judged(found: tuple[osm_graph.Route, osm_graph.RoadGraph, dict], points_xy: np.ndarray, max_length_km: float,
            circuit: bool, to_xy=None, tracks: dict | None = None,
            ) -> tuple[tuple[osm_graph.Route, osm_graph.RoadGraph, dict], osm_graph.RouteError | None]:
    """What `find_route` found and why the build refuses it, if it does (`refusal`). A circuit's route comes back
    started at its seam (`started`), or with a reason of its own where it has nowhere for one."""
    route, g, data = found
    if not circuit:
        return found, refusal(route, points_xy, max_length_km)
    route, has_seam = started(route, g, to_xy, tracks)
    why = refusal(route, points_xy, max_length_km, closed=True)
    if why is None and not has_seam:
        why = osm_graph.RouteError(NO_SEAM_MESSAGE, kind="no_start_straight", point=0)
    return (route, g, data), why


def started(route: osm_graph.Route, g: osm_graph.RoadGraph, to_xy,
            tracks: dict | None = None) -> tuple[osm_graph.Route, bool]:
    """A circuit's route started where the build starts it, and whether it has somewhere to: at its seam (`at_seam`), or
    for a race track whose start line is known (`race_track.start_line_at`) where that puts it, whatever is beside it, turned the way it's
    raced. Any other race track starts at the seam beside its pit lane, if `tracks` has one: that's where its start line
    is, whatever part of it the person's first point is on."""
    if not circuit_core.is_closed(route.xy, 0.01):
        return at_seam(route, g)
    route = race_track.raced_way(route, to_xy)
    line_at = race_track.start_line_at(route, to_xy)
    if line_at is None:
        pits = race_track.pit_straight(route, tracks, to_xy) if tracks is not None else None
        return at_seam(route, g, *pits) if pits is not None else at_seam(route, g)
    length = float(cumulative(route.xy)[-1])
    xy, seg_way = circuit_core.roll(route.xy, route.seg_way, race_track.seam_for(line_at, length))
    return osm_graph.Route(xy=xy, seg_way=seg_way, ways=route.ways, retraced_m=route.retraced_m), True


# Clearances round what a circuit's seam keeps off (`at_seam`), in metres each side. A side road's stub, its flares and
# the ground round them reach about 20 m from the middle of its mouth.
SEAM_JUNCTION_M = 30.0
SEAM_STRUCTURE_M = 40.0  # a bridge or a tunnel of the route's own, a roundabout, or a road crossing over or under

NO_SEAM_MESSAGE = ("There's nowhere on this circuit for a start line: it needs about 50 m of straight road with no side "
                   "road, corner or bridge. Make the loop bigger, or take it along a straighter road.")


NOT_CLOSED_MESSAGE = ("The circuit doesn't come back to where it starts: no road leads from its last point to its first "
                      "on the same side. Move the first point.")


def meets_itself_message() -> str:
    """What to tell the person about a circuit that meets or crosses itself, in the build's words and the preview's."""
    return ("The circuit meets or crosses its own road. A lap can only use each place once, and can't pass over or "
            "under itself: move the points so the loop doesn't cross.")


def at_seam(route: osm_graph.Route, g: osm_graph.RoadGraph, near_m: float = 0.0,
            joins: Sequence[float] = ()) -> tuple[osm_graph.Route, bool]:
    """A closed route started again at its seam (`circuit.seam`): the plain straight nearest the person's first point,
    where the route starts now, or `near_m` along it; `joins`: where a pit lane leaves and joins it. Where it has none, it starts in the middle of its longest segment, where the route's
    checks read it whole, and the second value is False."""
    s = cumulative(route.xy)
    length = float(s[-1])
    if length <= 0 or not circuit_core.is_closed(route.xy, 0.01):
        return route, False
    ends = np.bincount(np.concatenate([g.seg_a, g.seg_b]), minlength=len(g.xy))
    d, node = cKDTree(g.xy).query(route.xy[:-1])
    mouths = np.append(s[:-1][(d < 0.01) & (ends[node] >= 3)], joins)
    ways = [route.ways[int(w)]["tags"] for w in route.seg_way]
    structures = _spans(s, [crossings_core.is_bridge(t) or crossings_core.is_tunnel(t)
                            or t.get("junction") in junctions_core.RING for t in ways])
    crossed = [float(c["at_m"]) for c in crossings_core.find(g, route.xy, route.seg_way)["crossings"]]
    avoid = [(m - SEAM_JUNCTION_M, m + SEAM_JUNCTION_M) for m in mouths]
    avoid += [(a - SEAM_STRUCTURE_M, b + SEAM_STRUCTURE_M) for a, b in structures + [(m, m) for m in crossed]]
    at = circuit_core.seam(route.xy, near_m, avoid, mouths)
    xy, seg_way = circuit_core.roll(route.xy, route.seg_way,
                                    at if at is not None else circuit_core.longest_segment_middle(route.xy))
    return osm_graph.Route(xy=xy, seg_way=seg_way, ways=route.ways, retraced_m=route.retraced_m), at is not None


# Another part of the route this close (centreline to centreline) is a road over the route's own: two 3.2 m half
# widths overlap below 6.4 m. "Another part" is the junction finder's rule (much further along than straight across),
# so a hairpin's legs, whose along-distance is short, aren't another part.
ALONGSIDE_M = 5.0
ALONGSIDE_STEP_M = 1.0
# And only a real run back: at least this much further along than the part it's beside, for at least this long. A
# sharp V where a link meets a road at a narrow angle is close for a few metres, a short way along: validation's
# tight bend (which can be built on request) judges that. Going round even a small roundabout and back is longer.
ALONGSIDE_GAP_M = 30.0
ALONGSIDE_RUN_M = 10.0
OVER_REACH_M = 15.0  # a road that passes over itself is within ALONGSIDE_M of itself this far from there, at 20 degrees or more


def alongside(xy: np.ndarray, *, closed: bool = False,
              over: Sequence[tuple[float, float]] = ()) -> tuple[int, float] | None:
    """Where the route first comes back alongside itself: another part of it within `ALONGSIDE_M`, as when it goes
    round a roundabout and back up the other carriageway of a divided road beside the way it came (Nov 2026: a
    test route down a one-way split, round the roundabout and back up the other side, 2 m from itself, failed
    validation as an internal error). No road is driven twice and every turn is round the ring, so `turn_back` and
    `u_turn` don't see it. Returns the index of the point (the later of the two parts) and the distance along the
    route of the earlier part, or None. `closed`: a circuit, whose last metres run on into its first. `over`: where it
    passes over itself on a bridge (`circuit.crosses_itself`), which isn't alongside."""
    xy = np.asarray(xy, dtype=float)
    s = cumulative(xy)
    if len(xy) < 2 or s[-1] <= 0:
        return None
    dense_s = np.arange(0.0, s[-1] + 1e-9, ALONGSIDE_STEP_M)
    dense = np.column_stack([np.interp(dense_s, s, xy[:, 0]), np.interp(dense_s, s, xy[:, 1])])
    pairs = cKDTree(dense).query_pairs(ALONGSIDE_M, output_type="ndarray")
    if not len(pairs):
        return None
    d = np.hypot(*(dense[pairs[:, 0]] - dense[pairs[:, 1]]).T)
    gap = circuit_core.gap(dense_s[pairs[:, 1]], dense_s[pairs[:, 0]], float(s[-1]), closed)
    far = pairs[(gap > junctions_core.OTHER_PART_RATIO * d + junctions_core.OTHER_PART_SLACK_M)
                & (gap >= ALONGSIDE_GAP_M)]
    for places in over:
        a, b = (circuit_core.gap(dense_s, m, float(s[-1]), closed) <= OVER_REACH_M for m in places)
        far = far[~((a[far[:, 0]] & b[far[:, 1]]) | (b[far[:, 0]] & a[far[:, 1]]))]
    later = np.unique(far.max(axis=1))
    if len(later) * ALONGSIDE_STEP_M < ALONGSIDE_RUN_M:
        return None
    k = int(later[0])
    earlier = int(far[far.max(axis=1) == k].min())
    return int(np.searchsorted(s, dense_s[k], side="left").clip(0, len(xy) - 1)), float(dense_s[earlier])


def alongside_message(along_m: float, earlier_m: float) -> str:
    """What to tell the person about `alongside`, in the build's words and the preview's."""
    return (f"The route comes back alongside itself {_distance(along_m)} along, beside where it was "
            f"{_distance(earlier_m)} along, usually by going round a roundabout and back up the other side of a "
            "divided road. A track can't run back beside itself: move the point near there, or finish the track "
            "before it turns.")


def u_turn_message(along_m: float) -> str:
    """What to tell the person about a `u_turn`, in the build's words and the preview's."""
    return (f"The route makes a U-turn {_distance(along_m)} along, usually because a point is on the far side of a "
            "divided road. A track can't go back the way it came: move the point near there onto the same side of "
            "the road as the route, or finish the track before it turns.")


def turns_back_message(retraced_m: float, along_m: float, *, point: int | None = None, road: str | None = None,
                       side_street: bool = False, spur_m: float | None = None, closed: bool = False) -> str:
    """What to tell the person, in the build's words and the preview's. `point`, `road`, `side_street` and `spur_m` are
    `turn_back_place`'s: with a point, the message names it (1-based, as the map numbers them), so the person
    knows which one to move. `closed`: a circuit, whose points may all be on the road meant and still too far apart: the
    shortest way between two can be a cut through the middle and back."""
    twice = f" and drives {_distance(retraced_m)} of road twice" if retraced_m > RETRACE_LIMIT_M else ""
    if closed and not side_street:
        at = f"at point {point + 1}{f' ({road})' if road else ''}" if point is not None else f"{_distance(along_m)} along"
        return (f"The circuit turns back on itself {at}{twice}. A track can't go back the way it came: add a point on "
                "each road of the loop, so it can't take a short cut, or move the point near there.")
    if point is None and not twice:
        return (f"The route turns back on itself {_distance(along_m)} along, at a corner too sharp for a car. Move the "
                "point near there so the route goes another way, or finish the track before the corner.")
    if point is None:
        return (f"The route turns back on itself {_distance(along_m)} along{twice}. A track can't go back the way it "
                "came: move the point near there onto the road you mean, or finish the track before it turns.")
    n = point + 1
    if side_street:
        street = f" ({road})" if road else ""
        amount = f" {_distance(retraced_m if spur_m is None else spur_m)}" if retraced_m > RETRACE_LIMIT_M else ""
        return (f"Point {n} is in a side road or track{street}, so the route drives{amount} in and back out. Move it "
                "onto the road you mean, or remove it.")
    on = f" ({road})" if road else ""
    return (f"The route turns back on itself at point {n}{on}{twice}. A track can't go back the way it came: move "
            f"point {n} onto the road you mean, or remove it.")


# A point is where the route turns back when the router put it this close to the turn. The router puts each point
# on the route itself (the build's graph splices it in), so a point in a side street is the turn's very node.
NEAR_POINT_M = 20.0
# A side street's junction is this much further from the turn than the road driven twice, at most.
SIDE_STREET_SLACK_M = 25.0
MOUTH_M = 15.0  # how far either side of its mouth the main road is looked at, for whether the route goes on along it


def turn_back_place(xy: np.ndarray, back: int, retraced_m: float, points_xy: np.ndarray | None = None,
                    names: Sequence[str | None] | None = None) -> dict:
    """Which of the person's points the route turns back at (`turn_back`'s index `back`), for
    `turns_back_message`: `point` (0-based), the `road` it's on, and whether that's a `side_street`, the route
    leaving a road for it, coming straight back and going on along the same road (then `spur_m`, how far in it goes). Empty when no
    point is near the turn.

    `points_xy`: the points as the person placed them, in `xy`'s metres. Each is where the router put it, the
    nearest place on the route, so the nearest place to a point is where the route passes through it.
    `names`: the road each segment of `xy` is on, where known (OSM names, or GraphHopper's `street_name`)."""
    xy = np.asarray(xy, dtype=float)
    if points_xy is None or len(points_xy) == 0 or len(xy) < 2:
        return {}
    turn = xy[back]
    on_route = _nearest_on_line(np.asarray(points_xy, dtype=float), xy)
    gap = np.hypot(*(on_route - turn).T)
    point = int(np.argmin(gap))
    if gap[point] > NEAR_POINT_M:
        return {}
    out: dict = {"point": point}
    if names is None or len(names) != len(xy) - 1:
        return out
    names = [n or None for n in names]  # GraphHopper names an unnamed road ""
    road = names[back - 1] if back > 0 else names[0]
    out["road"], out["side_street"] = road, False
    # Back from the turn to where the route came onto this road, and on to where it leaves it.
    s = cumulative(xy)
    j0 = back - 1
    while j0 >= 0 and names[j0] == road:
        j0 -= 1
    j1 = back
    while j1 < len(names) and names[j1] == road:
        j1 += 1
    window = retraced_m + SIDE_STREET_SLACK_M
    came_on = j0 >= 0 and s[back] - s[j0 + 1] <= window
    went_off = j1 < len(names) and s[j1] - s[back] <= window
    if came_on and went_off and names[j0] == names[j1]:
        # Out of the side street it goes on along the main road; back the way it came, moving the point out of the side
        # street wouldn't help. So: how far apart is it a few metres before its mouth and after it?
        step = min(MOUTH_M, float(s[j0 + 1]), float(s[-1] - s[j1]))
        before, after = (np.array([np.interp(m, s, xy[:, k]) for k in (0, 1)]) for m in (s[j0 + 1] - step, s[j1] + step))
        if np.hypot(*(after - before)) > 0.5 * step:
            out["side_street"] = True
            out["spur_m"] = float(min(s[back] - s[j0 + 1], s[j1] - s[back]))  # this spur, not all the road driven twice
    return out


def _nearest_on_line(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """The nearest place on the polyline `line` to each of `points`."""
    a, b = line[:-1], line[1:]
    ab = b - a
    length2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
    t = np.clip(((points[:, None, :] - a[None]) * ab[None]).sum(axis=2) / length2, 0.0, 1.0)  # (points, segments)
    proj = a[None] + t[..., None] * ab[None]
    best = np.argmin(np.hypot(*(proj - points[:, None, :]).transpose(2, 0, 1)), axis=1)
    return proj[np.arange(len(points)), best]


def _distance(m: float) -> str:
    return f"{m:.0f} m" if m < 1000 else f"{m / 1000:.1f} km"


KEEP_TAGS = ("highway", "ref", "name", "lanes", "width", "surface", "oneway", "maxspeed", "bridge", "tunnel", "layer",
             "narrow", "lane_markings", *usual_roads.TAGS,
             "sport",  # a kart track's width (`core.section`)
             # A raised table mapped as the way over it (`core.speed_humps`).
             "traffic_calming",
             # A school zone's limit and hours (`core.school_zones`).
             school_zones.TAG,
             # Whether a bridge is an old masonry arch one (`core.stone_arches`).
             "bridge:structure", *stone_arches.MATERIAL_TAGS,
             # A track's grade (its width, `core.section`) and who may drive a road or track, for the access notes
             # (`access_kind`) and the track's description (`uses_restricted_roads`).
             "tracktype", "smoothness", "4wd_only", "ford", "motorcar", "motor_vehicle", "vehicle", "access",
             # Where the footpaths are on a kerbed town road, and what they're made of (`core.kerbs`).
             "sidewalk", "sidewalk:both", "sidewalk:left", "sidewalk:right", "sidewalk:surface",
             "sidewalk:both:surface", "sidewalk:left:surface", "sidewalk:right:surface",
             # The lanes mapped one by one, for the painted arrows (`core.lane_marks`).
             *lane_marks.TAGS,
             # Where the mapped line runs in a motorway, and whether it has a hard shoulder (`core.motorways`).
             *motorways.TAGS)


def _bbox(job: Job, margin_deg: float) -> tuple[float, float, float, float]:
    """West, south, east, north around the waypoints, in degrees."""
    lons = [w.lon for w in job.waypoints]
    lats = [w.lat for w in job.waypoints]
    return min(lons) - margin_deg, min(lats) - margin_deg, max(lons) + margin_deg, max(lats) + margin_deg


def runs(route: osm_graph.Route, g: osm_graph.RoadGraph | None = None) -> list[dict]:
    """Consecutive stretches of the route on the same OSM way, with distances and kept tags. With the graph `g`, a run
    whose tags say which side of the way something is on (`sidewalk=left`, `sidewalk:right=...`), or which of its lanes
    run which way (`turn:lanes`, `lanes:forward`), also says whether
    the route drives the way against its drawn direction (`reversed`), so the side can be turned round; and a run on
    one carriageway of a divided road says so (`divided`, `core.signs.divided_carriageway`), for its kerbs' width, and
    gives the other one's lines (`other_carriageway`)."""
    s = cumulative(route.xy)
    out: list[dict] = []
    start = 0
    order = _way_order(g) if g is not None else None
    for i in range(1, len(route.seg_way) + 1):
        if i == len(route.seg_way) or route.seg_way[i] != route.seg_way[start]:
            way = route.ways[int(route.seg_way[start])]
            out.append({
                "from_m": round(float(s[start]), 2),
                "to_m": round(float(s[i]), 2),
                "way_id": way["id"],
                "tags": {k: way["tags"][k] for k in KEEP_TAGS if k in way["tags"]},
            })
            if order is not None and _sided(out[-1]["tags"]):
                out[-1]["reversed"] = _reversed(route, order, start, i)
            if g is not None and signs_core.divided_carriageway(g, route.xy[start:i + 1], way["tags"]):
                out[-1]["divided"] = True  # one carriageway of a divided road: its kerbs' width (`core.kerbs`)
                # And the other one, which signs on the median are told from (`core.posted_signs`).
                out[-1]["other_carriageway"] = signs_core.other_carriageway(g, route.xy[start:i + 1], way["tags"])
            start = i
    return out


def _sided(tags: dict) -> bool:
    """Whether a way's tags name a side of it (left or right of its drawn direction), or a direction along it."""
    return (str(tags.get("sidewalk") or "") in ("left", "right")
            or any(k.startswith(("sidewalk:left", "sidewalk:right")) or k in lane_marks.TAGS for k in tags))


def _way_order(g: osm_graph.RoadGraph) -> dict:
    """Each graph segment's ends, by its way, in the way's own order: {(way, a xy, b xy): True}."""
    a, b = np.round(g.xy[g.seg_a], 3), np.round(g.xy[g.seg_b], 3)
    return {(int(w), *map(float, p), *map(float, q)): True for w, p, q in zip(g.seg_way.tolist(), a, b)}


def _reversed(route: osm_graph.Route, order: dict, i0: int, i1: int) -> bool:
    """Whether the route's segments i0..i1-1 run against their way's drawn direction: a vote over the segments found
    in the graph, in the way's order or the other. A run with none (the first or last, cut short at a waypoint) goes by
    the graph segment its middle lies on."""
    xy = np.round(route.xy, 3)
    vote = 0
    for k in range(i0, i1):
        w = int(route.seg_way[k])
        p, q = tuple(map(float, xy[k])), tuple(map(float, xy[k + 1]))
        vote += (w, *p, *q) in order
        vote -= (w, *q, *p) in order
    if vote == 0:
        k = (i0 + i1 - 1) // 2
        w, p, q = int(route.seg_way[k]), route.xy[k], route.xy[k + 1]
        segs = np.array([key[1:] for key in order if key[0] == w]).reshape(-1, 4)
        if len(segs):
            a, d = segs[:, :2], segs[:, 2:] - segs[:, :2]
            m = (p + q) / 2 - a
            t = np.clip((m * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-9), 0.0, 1.0)
            near = int(np.argmin(np.hypot(*(m - d * t[:, None]).T)))
            vote = float(np.dot(q - p, d[near]))
    return vote < 0


def _find_moved(moved, route: osm_graph.Route, data: dict, tracks: dict, routable: bool, to_xy, points_xy: np.ndarray,
                guide: list[np.ndarray] | None, max_length_km: float):
    """The same route found again on the moved roads, or None where it isn't the same or the build refuses it."""
    try:
        found = find_guided_route(moved.on(data), moved.on(tracks), routable, to_xy, moved.points(points_xy),
                                  [moved.points(leg) for leg in guide] if guide else guide, max_length_km)
    except osm_graph.RouteError as e:
        log.warning("route: refused once its road is moved (%s); the road stays as mapped", e)
        return None
    return found if _way_ids(found[0]) == _way_ids(route) else None


def _way_ids(route: osm_graph.Route) -> list[int]:
    ids = [route.ways[int(w)]["id"] for w in route.seg_way]
    return [w for i, w in enumerate(ids) if i == 0 or ids[i - 1] != w]


def roads_near_km(g: osm_graph.RoadGraph, xy: np.ndarray) -> float:
    """The length of all the roads whose pieces lie within NEAR_M of the route, its own among them: how much town a build
    has to hold in memory."""
    if not len(g.seg_a):
        return 0.0
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    at = np.linspace(0.0, s[-1], int(s[-1] // (NEAR_M / 6)) + 2)
    a, b = np.asarray(g.xy)[g.seg_a], np.asarray(g.xy)[g.seg_b]
    far = cKDTree(np.column_stack([np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])])).query((a + b) / 2)[0]
    return float(np.hypot(*(a - b).T)[far < NEAR_M].sum()) / 1000.0


def takes_turns(roads_km: float, length_m: float, region) -> bool:
    """What `in_turn` says of a route of this length in `region`, with this much road near it."""
    return roads_km > CITY_KM or (region.in_turn_km is not None and length_m > 1000.0 * region.in_turn_km)


def in_turn(work: WorkDir) -> bool:
    """Whether the mesh and scenery stages can't be held in memory together: the route has so many roads near it, or is
    so long for its region."""
    path = work.root / STAGE / ROADS_NEAR
    return path.exists() and work.read_json(STAGE, ROADS_NEAR).get("in_turn", False)


def run(job: Job, settings: Settings, work: WorkDir) -> dict:
    region = job_region(job.waypoints)
    combined.clear(work.stage(STAGE))

    data = region.read(osm_roads.for_bbox(_bbox(job, 0.02), settings))
    tracks, routable = tracks_for(_bbox(job, 0.02), settings)
    tracks = region.read(tracks)
    to_xy = region.to_xy()
    wx, wy = to_xy.transform([w.lon for w in job.waypoints], [w.lat for w in job.waypoints])
    # On the roads and the tracks, along the preview's path where it has one; then the roads and the tracks it uses
    # are what the rest of the build sees.
    if job.circuit:
        data = race_track.as_raceways(data, np.column_stack([wx, wy]), to_xy, tracks)
    else:
        data = race_track.with_lanes(data, tracks, np.column_stack([wx, wy]), to_xy)
    guide = None
    if job.guide:
        guide = [np.column_stack(to_xy.transform([w.lon for w in leg], [w.lat for w in leg])) if leg
                 else np.zeros((0, 2)) for leg in job.guide]
    try:
        route, g, data = find_guided_route(data, tracks, routable, to_xy, np.column_stack([wx, wy]), guide,
                                           job.max_length_km, circuit=job.circuit)
    except osm_graph.RouteError as e:
        raise locate(e, region.to_lonlat(), job.waypoints)  # so the page can mark where
    moved, followed = None, None
    if job.follow_road and not job.circuit and race_track.circuit_way(route) is None:
        tagged = _road_nodes(data, region, settings, _bbox(job, 0.02))[0]
        moved, followed = follow_road.follow(route, data, tracks, tagged, region, settings)
        again = _find_moved(moved, route, data, tracks, routable, to_xy, np.column_stack([wx, wy]), guide,
                            job.max_length_km) if moved is not None else None
        if again is not None:
            route, g, data = again
        elif moved is not None:
            moved, followed = None, {"left": "the route is another one once its road is moved"}
        log.info("route: following the road in the height model: %s", followed)
    joined = joins.load(work)
    if joined is not None:  # one road of a network: from where the others' junctions end (`pipeline.joins`)
        route = joined.trimmed(route)
    length = float(cumulative(route.xy)[-1])

    sharp = sharp_turns(route.xy)
    raceway = race_track.circuit_way(route)
    facts = venues.load(raceway) if raceway is not None else {}
    line, near_it = route, None  # what's built: a race track's keeps between its walls
    if raceway is not None:
        near_it = race_track.beside(route, region, settings)
        if circuit_core.is_closed(route.xy, 0.01):
            line = race_track.between_walls(race_track.rounded(route, facts), facts, near_it[0])
            line = race_track.on_the_bank(line, facts, region, settings)
    lon, lat = region.to_lonlat().transform(line.xy[:, 0], line.xy[:, 1])
    route_runs = runs(line, g)
    route_runs = race_track.tagged(route_runs, facts)
    geojson = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [[round(a, 7), round(b, 7)] for a, b in zip(lon, lat)]},
            "properties": {"track_id": job.track_id, "region": region.key, "length_m": round(length, 1),
                           "retraced_m": round(route.retraced_m, 1), "runs": route_runs},
        }],
    }
    work.write_json(STAGE, "route.geojson", geojson)
    np.savez_compressed(
        work.stage(STAGE) / "route.npz",
        xy=line.xy,
        seg_run=_seg_run_index(line, route_runs),
        epsg=region.epsg,
    )
    work.write_json(STAGE, "runs.json", route_runs)
    on_route = {route.ways[int(w)]["id"] for w in route.seg_way}
    redrawn = line_fixes.redrawn({e["id"]: e["nodes"] for e in data["elements"]
                                  if e["type"] == "way" and e["id"] in on_route})
    work.write_json(STAGE, OSM_SELECTION, osm_roads.selection(settings)
                    | ({"redrawn_ways": " ".join(map(str, redrawn))} if redrawn else {})
                    | ({"followed_m": f"{followed['moved_m']:.0f}"} if moved is not None else {}))
    (work.stage(STAGE) / follow_road.FILE).unlink(missing_ok=True)
    if followed is not None:
        work.write_json(STAGE, follow_road.FILE, followed | (
            {"moved": [asdict(t) for t in moved.followed.stretches]} if moved is not None else {}))
    summary = {"length_m": round(length, 1), "retraced_m": round(route.retraced_m, 1), "ways": len(route_runs),
               "region": region.key, "sharp_turns": sharp} | ({"circuit": True} if job.circuit else {})
    if followed is not None:
        summary["follow_road"] = followed
    spans = route_access_spans(route)
    if spans:  # on tracks or forestry, permit or farm roads: what the preview noted, for the build's log
        summary["access"] = [{**sp, "from_m": round(sp["from_m"], 1), "to_m": round(sp["to_m"], 1)} for sp in spans]
        summary["track_m"] = round(track_metres(route), 1)
    soft = route_soft_spans(route)
    if soft:  # on soft tracks, built as dirt: what the preview noted
        summary["soft"] = [{**sp, "from_m": round(sp["from_m"], 1), "to_m": round(sp["to_m"], 1)} for sp in soft]
        if summary["track_m"] > 0 and not settings.osm_index:  # from Overpass: ATTRIBUTION.txt names the tracks' filter
            work.write_json(STAGE, OSM_SELECTION, {**work.read_json(STAGE, OSM_SELECTION),
                                                   "overpass_service_filter": osm_roads.SERVICE_SELECTION})
    (work.stage(STAGE) / ATTRIBUTIONS).unlink(missing_ok=True)
    (work.stage(STAGE) / BRIDGE_RECORDS).unlink(missing_ok=True)
    (work.stage(STAGE) / MOTORWAY_EXITS).unlink(missing_ok=True)
    summary["roads_near_km"] = round(roads_near_km(g, route.xy), 1)
    work.write_json(STAGE, ROADS_NEAR, {"within_m": NEAR_M, "km": summary["roads_near_km"],
                                       "in_turn": takes_turns(summary["roads_near_km"], length, region)})
    records, records_state = _bridge_records(route, region, settings)
    summary |= _write_crossings(g, route, region, work, records)
    road_nodes = _road_nodes(data, region, settings, _bbox(job, 0.02), moved) if raceway is None else (None, None)
    summary |= _write_crossing_lines(data, g, route, region, settings, work, records, road_nodes[0], moved)
    if road_nodes[0] is not None:  # a railway's crossing isn't a pedestrian's, whatever its `crossing` tag says
        road_nodes = ([n for n in road_nodes[0]
                       if n["tags"].get("railway") not in osm_index.ROAD_NODE_RAILWAY], road_nodes[1])
    (work.stage(STAGE) / race_track.VENUE).unlink(missing_ok=True)
    if raceway is not None:
        # A race track (`core.race`): its footbridges, pit lane, other layouts and access roads are its own items', so
        # none of what a public road has where another meets it is found.
        summary |= race_track.write_venue(raceway, (data, tracks), route, region, settings, work, _take_paths_over(work),
                                          near_it)
        _credit(work, venues.attributions(facts))
    if records_state is not None:
        summary |= _write_bridge_records(records, records_state, route, route_runs, region, work)
    # The tagged nodes on the roads and tracks: the gates, cattle grids and fords on the route (`core.gates`), and with
    # the junctions the signals, signs and crossings.
    if raceway is None:
        summary |= _write_gates(road_nodes, route, region, settings, work)
    else:
        (work.stage(STAGE) / gates_core.FILE).unlink(missing_ok=True)
    if job.speed_humps and raceway is None:
        summary |= _write_speed_humps(road_nodes, route, route_runs, region, settings, work)
    else:
        (work.stage(STAGE) / SPEED_HUMPS).unlink(missing_ok=True)
    if job.junctions == Junctions.CLOSED and raceway is None:
        found = junctions_core.find(g, route.xy, to_lonlat=region.to_lonlat())
        work.write_json(STAGE, JUNCTIONS, {"version": found.pop("version"), "crs": f"EPSG:{region.epsg}", **found})
        summary |= {"junctions": len(found["junctions"]), "roundabouts": len(found["roundabouts"])}
        found_ramps = ramps_core.find(g, route.xy, to_lonlat=region.to_lonlat())
        work.write_json(STAGE, RAMPS, {"version": found_ramps.pop("version"), "crs": f"EPSG:{region.epsg}",
                                       **found_ramps})
        summary |= {"ramps": len(found_ramps["ramps"])}
        summary |= _write_driveways(data, route, region, settings, work, road_nodes[0], moved)
        summary |= _write_signals(road_nodes, g, route, region, work)
        details = _street_details(region, settings, _bbox(job, 0.02))
        if details[0] is not None and not settings.osm_index:  # from Overpass: ATTRIBUTION.txt names their filters
            work.write_json(STAGE, OSM_SELECTION, {**work.read_json(STAGE, OSM_SELECTION),
                                                   "overpass_details_filter": osm_roads.DETAILS_SELECTION})
        summary |= _write_signs(road_nodes, g, route, region, work, found["junctions"], details)
        summary |= _write_motorway_exits(road_nodes, g, route, region, work)
        summary |= _write_bus_stops(g, route, region, work, details)
        summary |= _write_pedestrian_crossings(road_nodes, route, region, work)
    else:
        (work.stage(STAGE) / JUNCTIONS).unlink(missing_ok=True)  # built without them, as before they were found
        (work.stage(STAGE) / RAMPS).unlink(missing_ok=True)
        (work.stage(STAGE) / DRIVEWAYS).unlink(missing_ok=True)
        (work.stage(STAGE) / SIGNALS).unlink(missing_ok=True)
        (work.stage(STAGE) / SIGNS).unlink(missing_ok=True)
        (work.stage(STAGE) / BUS_STOPS).unlink(missing_ok=True)
        (work.stage(STAGE) / PEDESTRIAN_CROSSINGS).unlink(missing_ok=True)
    return summary


def _take_paths_over(work: WorkDir) -> list[dict]:
    """The paths over the route, taken out of crossing_lines.json: a race track's footbridges (`core.race`)."""
    doc = work.read_json(STAGE, CROSSING_LINES)
    over = [c for c in doc["crossings"] if c["relation"] == "over" and c["tags"].get("highway")]
    if over:
        ids = {id(c) for c in over}
        work.write_json(STAGE, CROSSING_LINES, {**doc, "crossings": [c for c in doc["crossings"] if id(c) not in ids]})
    return over


def _credit(work: WorkDir, credits: list) -> None:
    """Add sources to this stage's attributions."""
    if credits:
        have = work.read_json(STAGE, ATTRIBUTIONS) if (work.stage(STAGE) / ATTRIBUTIONS).exists() else []
        work.write_json(STAGE, ATTRIBUTIONS, have + [asdict(a) for a in credits])


def _road_nodes(data: dict, region, settings: Settings,
                bbox: tuple[float, float, float, float], moved=None) -> tuple[list | None, str | None]:
    """The tagged nodes on the roads in the same box the roads came from (the OSM index's `road_nodes`, or the roads
    query's own nodes from Overpass, narrowed from the roads answer already in hand, `data`), each `{"id", "xy",
    "tags"}` in the region's CRS; or None and why not (an OSM index built before they were kept, or Overpass not
    answering)."""
    try:
        if settings.osm_index:
            found_nodes = region.read(osm_roads.road_nodes_for_bbox(bbox, settings))
        else:  # the roads answer in hand, and the tracks' gates and fords from the service query (cached)
            found_nodes = osm_roads.merge_nodes(osm_index.as_indexed_nodes(data),
                                                region.read(osm_roads.track_nodes_for_bbox(bbox, settings)))
    except osm_roads.INDEX_ERRORS:
        return None, "the OSM index was built before traffic signals and other tagged road nodes were kept: rebuild it"
    except httpx.HTTPError:
        return None, "the Overpass server didn't answer"
    elements = (moved.on(found_nodes) if moved is not None else found_nodes)["elements"]
    to_xy = region.to_xy()
    x, y = to_xy.transform([e["lon"] for e in elements], [e["lat"] for e in elements]) if elements else ([], [])
    return [{"id": e["id"], "xy": (float(a), float(b)), "tags": e.get("tags") or {}}
            for e, a, b in zip(elements, x, y)], None


def _street_details(region, settings: Settings,
                    bbox: tuple[float, float, float, float]) -> tuple[dict | None, str | None]:
    """The bus stops beside the roads and the turn bans at their junctions, in the same box and from the same source:
    `{"stops": [{"id", "xy", "tags"}], "bans": [{"id", "via", "from", "to", "tags"}]}`, positions in the region's CRS;
    or None and why not (an OSM index built before they were kept, or Overpass not answering)."""
    try:
        elements = region.read(osm_roads.street_details_for_bbox(bbox, settings))["elements"]
    except osm_roads.INDEX_ERRORS:
        return None, "the OSM index was built before bus stops and turn bans were kept: rebuild it"
    except httpx.HTTPError:
        return None, "the Overpass server didn't answer"
    to_xy = region.to_xy()
    stops, bans = [], []
    for e in elements:
        if e["type"] == "node":
            stops.append({"id": e["id"], "xy": tuple(map(float, to_xy.transform(e["lon"], e["lat"]))),
                          "tags": e["tags"]})
        else:
            ref = {m["role"]: m["ref"] for m in e["members"]}
            bans.append({"id": e["id"], "via": ref["via"], "from": ref["from"], "to": ref["to"], "tags": e["tags"]})
    return {"stops": stops, "bans": bans}, None


def _write_gates(road_nodes: tuple[list | None, str | None], route: osm_graph.Route, region, settings: Settings,
                 work: WorkDir) -> dict:
    """Write gates.json (`core.gates.find`): the gates, cattle grids and fords on the route, from the tagged road nodes
    (`_road_nodes`) and the ways tagged as fords. Without the nodes (an OSM index from before layout 6 keeps none on
    the tracks, and one from before layout 4 none at all) only the fords mapped as a way are found, and the file says
    why. The state's own records near the route (`Region.road_points`) take the place of OSM's where it has more, and
    its source is credited where one is used."""
    nodes, why = road_nodes
    records = []
    if region.road_points is not None:
        try:
            records = region.road_points(route.xy, settings)
        except Exception as e:  # noqa: BLE001 - OSM's own are kept
            log.warning("no state records of gates, cattle grids or fords (%s: %s)", type(e).__name__, e)
    seg_tags = [{**route.ways[int(w)]["tags"], "id": route.ways[int(w)]["id"]} for w in route.seg_way]
    found = gates_core.find(route.xy, seg_tags, nodes or [], records=records, to_lonlat=region.to_lonlat())
    found = {"version": found.pop("version"), "crs": f"EPSG:{region.epsg}",
             **({"unavailable": why} if why is not None else {}), **found}
    work.write_json(STAGE, gates_core.FILE, found)
    used = {r["source"] for k in ("gates", "fords", "floodways") for r in found[k] if "source" in r}
    _credit(work, [region.road_points_attributions[k] for k in sorted(used)])
    if used:  # picked over OSM's for having more of them on the route, so written whether or not OSM's are here too
        combined.write(work.stage(STAGE), "gates_and_fords", [
            combined.Item(shapely.Point(r["xy"]), [region.road_points_attributions[r["source"]] if "source" in r else OSM],
                          {"kind": r["kind"], "at_m": r["at_m"]})
            for k in ("gates", "fords", "floodways") for r in found[k]], region.to_lonlat(), chosen=True)
    kinds = [r["kind"] for r in found["gates"]]
    return {"gates": {"gates": kinds.count("gate"), "cattle_grids": kinds.count("cattle_grid"),
                      "fords": len(found["fords"])}
            | ({"floodways": len(found["floodways"])} if found["floodways"] else {})
            | ({"from_state_records": sum("source" in r for k in ("gates", "fords", "floodways") for r in found[k])}
               if used else {})}


def gates(work: WorkDir) -> dict | None:
    """gates.json as the route stage wrote it, or None for a build from before gates were found."""
    path = work.stage(STAGE) / gates_core.FILE
    return work.read_json(STAGE, gates_core.FILE) if path.exists() else None


def _write_signals(road_nodes: tuple[list | None, str | None], g: osm_graph.RoadGraph, route: osm_graph.Route, region,
                   work: WorkDir) -> dict:
    """Write signals.json (`core.signals.find`): the traffic signal sites along the route, from the tagged road nodes
    (`_road_nodes`). Without them the file lists none and says why, and the build goes on without signals."""
    head = {"version": signals_core.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}"}
    nodes, why = road_nodes
    if why is not None:
        log.warning("no traffic signals: %s", why)
        work.write_json(STAGE, SIGNALS, {**head, "unavailable": why, "sites": [], "skipped": []})
        return {"signals": {"unavailable": why}}
    found = signals_core.find(g, route.xy, nodes, to_lonlat=region.to_lonlat())
    work.write_json(STAGE, SIGNALS, {**head, "version": found.pop("version"), **found})
    kinds = [st["kind"] for st in found["sites"]]
    return {"signals": {"junction": kinds.count("junction"), "mid_block": kinds.count("mid_block"),
                        "skipped": len(found["skipped"])}}


def _write_signs(road_nodes: tuple[list | None, str | None], g: osm_graph.RoadGraph, route: osm_graph.Route, region,
                 work: WorkDir, junctions: list[dict], details: tuple[dict | None, str | None]) -> dict:
    """Write signs.json (`core.signs.find`): the regulatory signs and zebra crossings along the route. ONE WAY and NO
    ENTRY come from the roads' `oneway`, so they're found without the tagged road nodes too; GIVE WAY, STOP and the
    crossings need them, and the turn-ban signs need the mapped bans (`details`, from `_street_details`), and without
    either the file says why."""
    nodes, why = road_nodes
    mapped, why_no_bans = details
    found = signs_core.find(g, route.xy, nodes or [], junctions, bans=mapped["bans"] if mapped else (),
                            to_lonlat=region.to_lonlat())
    head = {"version": found.pop("version"), "crs": f"EPSG:{region.epsg}"}
    work.write_json(STAGE, SIGNS, {**head, **({"unavailable": why} if why is not None else {}),
                                   **({"turn_bans_unavailable": why_no_bans} if why_no_bans else {}), **found})
    kinds = [s["kind"] for s in found["signs"]]
    return {"signs": {k: kinds.count(k) for k in sorted(set(kinds))} | {"zebras": len(found["zebras"]),
                                                                       "skipped": len(found["skipped"])}}


def _write_motorway_exits(road_nodes: tuple[list | None, str | None], g: osm_graph.RoadGraph, route: osm_graph.Route,
                          region, work: WorkDir) -> dict:
    """Write motorway_exits.json (`core.motorway_signs.find`): the exits and service areas of the motorways the route
    drives, in a country whose signs there are drawn. Nothing for a route without one."""
    rules = getattr(getattr(region, "rules", None), "motorway", None)
    if rules is None or not rules.blue_signs:
        return {}
    found = motorway_signs.find(g, route, road_nodes[0] or [], cumulative(route.xy))
    if not found:
        return {}
    work.write_json(STAGE, MOTORWAY_EXITS, {"version": motorway_signs.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}",
                                            "exits": found})
    kinds = [e["kind"] for e in found]
    return {"motorway_exits": {k: kinds.count(k) for k in sorted(set(kinds))}}


def _write_bus_stops(g: osm_graph.RoadGraph, route: osm_graph.Route, region, work: WorkDir,
                     details: tuple[dict | None, str | None]) -> dict:
    """Write bus_stops.json (`core.bus_stops.find`): the mapped bus stops beside the route, from `_street_details`.
    Without them the file lists none and says why."""
    mapped, why = details
    found = bus_core.find(g, route.xy, mapped["stops"] if mapped else (), to_lonlat=region.to_lonlat())
    head = {"version": found.pop("version"), "crs": f"EPSG:{region.epsg}"}
    work.write_json(STAGE, BUS_STOPS, {**head, **({"unavailable": why} if why is not None else {}), **found})
    if why is not None:
        log.warning("no bus stops or turn-ban signs: %s", why)
        return {"bus_stops": {"unavailable": why}}
    return {"bus_stops": {"stops": len(found["stops"]), "shelters": sum(r["shelter"] for r in found["stops"]),
                          "skipped": len(found["skipped"])}}


def _write_pedestrian_crossings(road_nodes: tuple[list | None, str | None], route: osm_graph.Route, region,
                                work: WorkDir) -> dict:
    """Write pedestrian_crossings.json (`core.pram_ramps.find`): the crossing nodes on the route, where pram ramps go.
    Without the tagged road nodes the file lists none and says why."""
    nodes, why = road_nodes
    found = pram_ramps.find(route.xy, nodes or [], to_lonlat=region.to_lonlat())
    head = {"version": found.pop("version"), "crs": f"EPSG:{region.epsg}"}
    work.write_json(STAGE, PEDESTRIAN_CROSSINGS, {**head, **({"unavailable": why} if why is not None else {}), **found})
    return {"pedestrian_crossings": len(found["crossings"])}


def _write_speed_humps(road_nodes: tuple[list | None, str | None], route: osm_graph.Route, route_runs: list[dict],
                       region, settings: Settings, work: WorkDir) -> dict:
    """Write speed_humps.json (`core.speed_humps.find`): the humps, raised tables and cushions mapped on the route, as a
    node or as the way it follows. An OSM index built before the nodes' `traffic_calming` was kept gives the ways' alone,
    and the file says so."""
    nodes, why = road_nodes
    if why is None and settings.osm_index and not osm_index.has_traffic_calming(settings.osm_index):
        why = "the OSM index was built before speed humps were kept: rebuild it"
    found = speed_humps.find(route.xy, nodes or [], [(r["tags"], r["from_m"], r["to_m"]) for r in route_runs],
                             to_lonlat=region.to_lonlat())
    head = {"version": found.pop("version"), "crs": f"EPSG:{region.epsg}"}
    work.write_json(STAGE, SPEED_HUMPS, {**head, **({"unavailable": why} if why is not None else {}), **found})
    return {"speed_humps": len(found["devices"])}


def _write_driveways(data: dict, route: osm_graph.Route, region, settings: Settings, work: WorkDir,
                     road_nodes: list | None = None, moved=None) -> dict:
    """Write driveways.json (`core.junctions.find_driveways`): the driveways, other service roads, tracks and private
    roads leaving the route, whose mouths are kept clear. They're found on a network of their own (the route's ways,
    the private roads touching them and the service roads and tracks), never the one the route was found on. Without
    them (an OSM index built before they were kept, or Overpass not answering) the file lists none and says why, and
    the build goes on as before. `road_nodes`: the tagged nodes on the roads (`_road_nodes`), which give the gates mapped
    on them (`core.farm_gates.on_ways`)."""
    head = {"version": junctions_core.DRIVEWAY_FORMAT_VERSION, "crs": f"EPSG:{region.epsg}"}
    lon, lat = region.to_lonlat().transform(route.xy[:, 0], route.xy[:, 1])
    m = LINES_MARGIN_DEG
    bbox = (float(min(lon)) - m, float(min(lat)) - m, float(max(lon)) + m, float(max(lat)) + m)
    try:
        service = region.read(osm_roads.service_ways_for_bbox(bbox, settings))
        service = moved.on(service) if moved is not None else service
    except osm_roads.INDEX_ERRORS:
        why = "the OSM index was built before driveways, service roads and tracks were kept: rebuild it"
    except httpx.HTTPError:
        why = "the Overpass server didn't answer"
    else:
        why = None
    if why is not None:
        log.warning("driveways' mouths not kept clear: %s", why)
        work.write_json(STAGE, DRIVEWAYS, {**head, "unavailable": why, "driveways": [], "skipped": []})
        return {"driveways": {"unavailable": why}}
    if not settings.osm_index:  # from Overpass: ATTRIBUTION.txt names this filter too (`osm_roads.selection_note`)
        work.write_json(STAGE, OSM_SELECTION, {**work.read_json(STAGE, OSM_SELECTION),
                                               "overpass_service_filter": osm_roads.SERVICE_SELECTION})
    route_ids = {route.ways[int(w)]["id"] for w in route.seg_way}
    road_ways = [e for e in data["elements"] if e["type"] == "way" and e["id"] in route_ids]
    on_route = {n for w in road_ways for n in w["nodes"]}
    # Private roads are in the road data (the router's classes); a real junction they aren't (`junctions_core.find`).
    road_ways += [e for e in data["elements"] if e["type"] == "way" and e["id"] not in route_ids
                  and junctions_core.driveway_kind(e.get("tags") or {}) == "private_road"
                  and on_route.intersection(e["nodes"])]
    # A track the route drives is in the road data already (`find_route`), with all its tags. The rest keep what a
    # layout 4 index kept of them, so a mouth is the same from either layout (`index.DRIVEWAY_TAGS`).
    service_ways = [{**e, "tags": {k: v for k, v in (e.get("tags") or {}).items() if k in osm_index.DRIVEWAY_TAGS}}
                    for e in service["elements"] if e["type"] == "way" and e["id"] not in route_ids]
    used = {n for w in road_ways + service_ways for n in w["nodes"]}
    nodes = {e["id"]: e for e in data["elements"] + service["elements"] if e["type"] == "node" and e["id"] in used}
    net = osm_graph.build({"elements": list(nodes.values()) + road_ways + service_ways}, region.to_xy())
    found = junctions_core.find_driveways(net, route.xy, to_lonlat=region.to_lonlat())
    found["driveways"] = farm_gates.on_ways(found["driveways"], road_nodes or [])
    work.write_json(STAGE, DRIVEWAYS, {**head, "version": found.pop("version"), **found})
    kinds = [d["kind"] for d in found["driveways"]]
    return {"driveways": {k: kinds.count(k) for k in ("driveway", "service", "track", "private_road")}}


def _bridge_records(route: osm_graph.Route, region, settings: Settings):
    """The region's bridge records round the route (`Region.structures`), and their state: (None, None) where the build
    reads none (`structures` not set, or no source for the region), so its files are as they were without them;
    (None, "unavailable") where they can't be read, with a warning; else (the records, "ok")."""
    source = getattr(region, "structures", None)
    if source is None or not settings.structures:
        return None, None
    lo = route.xy.min(axis=0) - RECORDS_MARGIN_M
    hi = route.xy.max(axis=0) + RECORDS_MARGIN_M
    try:
        got = source([(float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))], settings)
    except Exception as e:  # noqa: BLE001 - OSM's maxheight decides instead
        log.warning("bridge records unavailable (%s: %s); clearances from OSM's maxheight alone", type(e).__name__, e)
        return None, "unavailable"
    if got is None:
        return None, None
    return got, "ok"


def _write_bridge_records(records, state: str, route: osm_graph.Route, route_runs: list[dict], region,
                          work: WorkDir) -> dict:
    """Write bridge_records.json (`core.bridge_records`): the records matched to the crossings and to the route's own
    bridges, and each bridge over the route where OSM's clearance and the record's disagree; and credit the sources
    used. Returns the summary's `bridge_records`."""
    head = {"version": bridge_records.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}", "state": state}
    if records is None:
        work.write_json(STAGE, BRIDGE_RECORDS, {**head, "clearances": [], "route_bridges": []})
        return {"bridge_records": {"state": state}}
    found = {"crossings": crossings(work), "crossing_lines": crossing_lines(work)}
    clearances = [item for name, cs in found.items() for item in bridge_records.report(cs, name)]
    own = bridge_records.route_bridges(route_runs, route.xy, records)
    used = {s for cs in found.values() for c in cs for s in (c.get("bridge_record") or {}).get("sources", [])}
    used |= {s for b in own for s in b.get("sources", [])}
    work.write_json(STAGE, BRIDGE_RECORDS, {**head, "in_box": {"structures": len(records.structures),
                                                               "clearances": len(records.clearances)},
                                            "clearances": clearances, "route_bridges": own})
    credits = records.attributions(used)
    if credits:
        work.write_json(STAGE, ATTRIBUTIONS, [asdict(a) for a in credits])
    verdicts = [c["verdict"] for c in clearances]
    return {"bridge_records": {
        "state": state,
        "matched": sum("bridge_record" in c for cs in found.values() for c in cs),
        "route_bridges_matched": sum("structure" in b for b in own),
        **{v: verdicts.count(v) for v in ("agree", "disagree", "record_only", "osm_only")},
        "disagreements": [{k: c[k] for k in ("file", "crossing", "name", "osm_maxheight_m", "record_m",
                                             "difference_m") if k in c}
                          for c in clearances if c["verdict"] == "disagree"],
    }}


def _write_crossings(g: osm_graph.RoadGraph, route: osm_graph.Route, region, work: WorkDir, records=None) -> dict:
    """Write crossings.json (`core.crossings`) whatever the job's junctions option: the profile is built on it. With
    bridge records (`_bridge_records`), each crossing one matches gets them as `bridge_record`."""
    found = crossings_core.find(g, route.xy, route.seg_way, to_lonlat=region.to_lonlat())
    _signed_heights(found["crossings"], g, route)
    if records is not None:
        bridge_records.annotate(found["crossings"], records, route.xy)
    work.write_json(STAGE, CROSSINGS, {"version": found.pop("version"), "crs": f"EPSG:{region.epsg}", **found})
    return {"crossings": {"over": sum(c["relation"] == "over" for c in found["crossings"]),
                          "under": sum(c["relation"] == "under" for c in found["crossings"]),
                          "unresolved": len(found["unresolved"])}}


def _signed_heights(found: list[dict], g: osm_graph.RoadGraph, route: osm_graph.Route) -> None:
    """Add to each crossing the clearances signed under it (`crossings.signed_under`): the route's own `maxheight`
    there (`route.maxheight`), and for another road's bridge over it, those of the other roads under that bridge
    (`maxheight_beside`: the other carriageway's, usually), with those roads themselves (`roads_under`)."""
    tags = {w["id"]: w.get("tags") or {} for w in g.ways}
    route_ids = {route.ways[int(w)]["id"] for w in route.seg_way}
    for c in found:
        mh = tags.get(c["route"]["way_id"], {}).get("maxheight")
        if mh is not None:
            c["route"]["maxheight"] = mh
        if c["relation"] == "over" and c.get("bridge"):
            others = [r for r in rail_and_paths.roads_crossed(np.asarray(c["line"], float), g, route_ways=route_ids)
                      if not r["route"] and r["way_id"] != c["way_id"]]
            beside = [r["tags"]["maxheight"] for r in others if "maxheight" in r["tags"]]
            if beside:
                c["maxheight_beside"] = beside
            if others:  # the other roads under the same bridge, which its piers keep off (`crossing_roads.plan`)
                c["roads_under"] = others


LINES_MARGIN_DEG = 0.0085  # railways and paths are fetched in the route's box with this much more round it (700 m)


def _write_crossing_lines(data: dict, g: osm_graph.RoadGraph, route: osm_graph.Route, region, settings: Settings,
                          work: WorkDir, records=None, tagged: list[dict] | None = None, moved=None) -> dict:
    """Write crossing_lines.json (`core.rail_and_paths`): the railways and paths crossing over or under the route, each
    over it with the whole bridge it's part of, its approaches and the roads that bridge passes over. Without them
    (an OSM index built before they were kept, or Overpass not answering) the file lists none and says why, and the
    build goes on. And railways.json (`_write_railways`), from the same answer and the tagged road nodes (`tagged`)."""
    (work.stage(STAGE) / railways.FILE).unlink(missing_ok=True)
    head = {"version": rail_and_paths.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}"}
    lon, lat = region.to_lonlat().transform(route.xy[:, 0], route.xy[:, 1])
    m = LINES_MARGIN_DEG
    bbox = (float(min(lon)) - m, float(min(lat)) - m, float(max(lon)) + m, float(max(lat)) + m)
    try:
        lines = region.read(osm_roads.railways_and_paths_for_bbox(bbox, settings))
        lines = moved.on(lines) if moved is not None else lines
    except osm_roads.INDEX_ERRORS:
        why = "the OSM index was built before railways and paths were kept: rebuild it"
    except httpx.HTTPError:
        why = "the Overpass server didn't answer"
    else:
        why = None
    if why is not None:
        work.write_json(STAGE, CROSSING_LINES, {**head, "unavailable": why, "crossings": [], "unresolved": []})
        return {"crossing_lines": {"unavailable": why}}
    if not settings.osm_index:  # from Overpass: ATTRIBUTION.txt names these filters too (`osm_roads.selection_note`)
        work.write_json(STAGE, OSM_SELECTION, {**work.read_json(STAGE, OSM_SELECTION),
                                               "overpass_lines_filter": osm_roads.LINES_SELECTION})
    to_xy = region.to_xy()
    route_ids = {route.ways[int(w)]["id"] for w in route.seg_way}
    # The route's own ways with the railways and paths, as one network, so a node they share is a junction there.
    road_ways = [e for e in data["elements"] if e["type"] == "way" and e["id"] in route_ids]
    used = {n for w in road_ways for n in w["nodes"]}
    road_nodes = [e for e in data["elements"] if e["type"] == "node" and e["id"] in used]
    line_ways = [e for e in lines["elements"] if e["type"] == "way"]
    line_nodes = [e for e in lines["elements"] if e["type"] == "node"]
    # Not trams: they lie in the streets, and those that don't are on no bridge this can place.
    bridged = [w for w in line_ways if (w.get("tags") or {}).get("railway") != railways.TRAM]
    net = osm_graph.build({"elements": road_nodes + line_nodes + road_ways + bridged}, to_xy)
    index_of = {w["id"]: i for i, w in enumerate(net.ways)}
    seg_way = np.array([index_of[route.ways[int(w)]["id"]] for w in route.seg_way], dtype=np.int64)
    found = rail_and_paths.find(net, route.xy, seg_way, to_lonlat=region.to_lonlat())
    if line_nodes:
        known = road_nodes + line_nodes  # a line's node on the route may come with the roads alone
        ids = [e["id"] for e in known]
        x, y = to_xy.transform([e["lon"] for e in known], [e["lat"] for e in known])
        where = dict(zip(ids, zip(x, y)))
    else:
        where = {}
    ways = {w["id"]: rail_and_paths.LineWay(w["nodes"], np.array([where[n] for n in w["nodes"]], dtype=float),
                                            w.get("tags") or {})
            for w in line_ways if len(w["nodes"]) >= 2 and all(n in where for n in w["nodes"])}
    route_tags = {w["id"]: w.get("tags") or {} for w in road_ways}
    ends = rail_and_paths.ends_index(ways)
    for c in found["crossings"]:
        if "maxheight" in route_tags.get(c["route"]["way_id"], {}):
            c["route"]["maxheight"] = route_tags[c["route"]["way_id"]]["maxheight"]  # a signed clearance, for the notes
        st = (rail_and_paths.structure(ways, c["way_id"], c["xy"], ends)
              if c["relation"] == "over" and c["way_id"] in ways else {"deck": None})
        c["structure"] = st
        if st.get("deck"):
            c["roads_crossed"] = rail_and_paths.roads_crossed(np.array(st["deck"]), g, route_ways=route_ids)
    if records is not None:
        bridge_records.annotate(found["crossings"], records, route.xy)
    work.write_json(STAGE, CROSSING_LINES, {**head, "version": found.pop("version"), **found})
    summary = {"crossing_lines": {"over": sum(c["relation"] == "over" for c in found["crossings"]),
                                  "under": sum(c["relation"] == "under" for c in found["crossings"]),
                                  "unresolved": len(found["unresolved"])}}
    return summary | _write_railways(ways, data, route, used, found["unresolved"], tagged, bbox, region, settings, work)


def _write_railways(ways: dict, data: dict, route: osm_graph.Route, route_nodes: set[int], unresolved: list[dict],
                    tagged: list[dict] | None, bbox: tuple, region, settings: Settings, work: WorkDir) -> dict:
    """Write railways.json (`core.railways.find`): the railway lines near the route and the level crossings on it, what
    controls each from the state's own record (`Region.level_crossings`) or its OSM node. None near: no file."""
    rail = {wid: w for wid, w in ways.items() if railways.drawn_kind(w.tags) is not None}
    if not rail:
        return {}
    records = []
    if region.level_crossings is not None:
        try:
            records = region.level_crossings(bbox, settings)
        except Exception as e:  # noqa: BLE001 - it says what stands at a crossing, never whether there is one
            log.warning("no record of what controls the level crossings (%s: %s)", type(e).__name__, e)
    to_xy = region.to_xy()
    nodes = [e for e in data["elements"] if e["type"] == "node"]
    x, y = to_xy.transform([e["lon"] for e in nodes], [e["lat"] for e in nodes])
    middle = region.to_lonlat().transform(*route.xy[len(route.xy) // 2])
    doc = railways.find(
        rail, dict(zip((e["id"] for e in nodes), zip(x, y))), route.xy, route_nodes,
        node_tags={n["id"]: n["tags"] for n in tagged or []}, unresolved=unresolved,
        records=[{"xy": to_xy.transform(r["lon"], r["lat"]), "control": r["control"]} for r in records],
        default_gauge=railways.state_gauge(police_car.state_name(region, [middle])))
    if not doc["lines"]:
        return {}
    work.write_json(STAGE, railways.FILE, {"version": doc.pop("version"), "crs": f"EPSG:{region.epsg}", **doc})
    if any("record" in (c["control_from"] or "") for c in doc["crossings"]):
        _credit(work, [region.level_crossings_attribution])
        # Where each crossing is comes from OSM, and what controls it from the record, OSM or both.
        combined.write(work.stage(STAGE), "level_crossings", [
            combined.Item(shapely.Point(x["xy"]),
                          [OSM_LINES] + [region.level_crossings_attribution] * ("record" in (x["control_from"] or "")),
                          {"control": x["control"], "control_from": x["control_from"], "name": x["name"]})
            for x in doc["crossings"]], region.to_lonlat())
    return {"railways": {"lines": len(doc["lines"]), "level_crossings": len(doc["crossings"])}}


def rail_lines(work: WorkDir) -> dict | None:
    """The railway lines and level crossings, as railways.json lists them: None without any."""
    path = work.root / STAGE / railways.FILE
    return work.read_json(STAGE, railways.FILE) if path.exists() else None


def crossing_lines(work: WorkDir) -> list[dict]:
    """The railways and paths crossing over or under the route, as crossing_lines.json lists them: none for a route
    stage run before they were found, or without them."""
    path = work.root / STAGE / CROSSING_LINES
    return work.read_json(STAGE, CROSSING_LINES)["crossings"] if path.exists() else []


def crossings(work: WorkDir) -> list[dict]:
    """The roads crossing over or under the route, as crossings.json lists them: none for a route stage run before
    crossings were found."""
    path = work.root / STAGE / CROSSINGS
    return work.read_json(STAGE, CROSSINGS)["crossings"] if path.exists() else []


def junctions(work: WorkDir, job: Job) -> list[dict]:
    """The side-road junctions the route stage found, as junctions.json lists them: none for a job built without
    them, or a route stage run before they were found."""
    path = work.root / STAGE / JUNCTIONS
    if job.junctions != Junctions.CLOSED or not path.exists():
        return []
    return work.read_json(STAGE, JUNCTIONS)["junctions"]


def driveways(work: WorkDir, job: Job) -> list[dict]:
    """The driveways, service roads, tracks and private roads leaving the route (`core.junctions.find_driveways`),
    as driveways.json lists them: none for a job built without junctions, a route stage run before they were found,
    or one whose OSM data didn't have them. Only their mouths are kept clear: they're never junctions."""
    path = work.root / STAGE / DRIVEWAYS
    if job.junctions != Junctions.CLOSED or not path.exists():
        return []
    return work.read_json(STAGE, DRIVEWAYS)["driveways"]


def signals(work: WorkDir, job: Job) -> list[dict]:
    """The traffic signal sites along the route (`core.signals.find`), as signals.json lists them: none for a job
    built without junctions, a route stage run before signals were found, or one whose OSM data didn't have them."""
    path = work.root / STAGE / SIGNALS
    if job.junctions != Junctions.CLOSED or not path.exists():
        return []
    return work.read_json(STAGE, SIGNALS)["sites"]


def pedestrian_crossings(work: WorkDir, job: Job) -> list[dict]:
    """The crossing nodes on the route (`core.pram_ramps.find`), as pedestrian_crossings.json lists them: none for a
    job built without junctions, or a route stage run before they were found."""
    path = work.root / STAGE / PEDESTRIAN_CROSSINGS
    if job.junctions != Junctions.CLOSED or not path.exists():
        return []
    return work.read_json(STAGE, PEDESTRIAN_CROSSINGS)["crossings"]


def speed_humps_found(work: WorkDir) -> dict:
    """The speed humps, tables and cushions on the route (`core.speed_humps.find`), as speed_humps.json lists them: none
    for a race track, or a route stage run before they were found."""
    path = work.root / STAGE / SPEED_HUMPS
    return work.read_json(STAGE, SPEED_HUMPS) if path.exists() else {"devices": []}


def signs(work: WorkDir, job: Job) -> dict:
    """The regulatory signs and zebra crossings along the route (`core.signs.find`), as signs.json has them: none for
    a job built without junctions, or a route stage run before signs were found."""
    path = work.root / STAGE / SIGNS
    if job.junctions != Junctions.CLOSED or not path.exists():
        return {"signs": [], "zebras": []}
    return work.read_json(STAGE, SIGNS)


def motorway_exits(work: WorkDir) -> list[dict]:
    """The exits and service areas of the motorways the route drives (`core.motorway_signs.find`), where there are any."""
    return work.read_json(STAGE, MOTORWAY_EXITS)["exits"] if (work.root / STAGE / MOTORWAY_EXITS).exists() else []


def bus_stops(work: WorkDir, job: Job) -> dict:
    """The bus stops beside the route (`core.bus_stops.find`), as bus_stops.json has them: none for a job built without
    junctions, or a route stage run before they were found."""
    path = work.root / STAGE / BUS_STOPS
    if job.junctions != Junctions.CLOSED or not path.exists():
        return {"stops": []}
    return work.read_json(STAGE, BUS_STOPS)


def ramps(work: WorkDir, job: Job) -> list[dict]:
    """The slip ramps the route stage found (`core.ramps`), as ramps.json lists them: none for a job built without
    junctions, or a route stage run before ramps were found."""
    path = work.root / STAGE / RAMPS
    if job.junctions != Junctions.CLOSED or not path.exists():
        return []
    return work.read_json(STAGE, RAMPS)["ramps"]


def roundabouts(work: WorkDir, job: Job) -> list[dict]:
    """The roundabouts the route drives, as junctions.json lists them (`core.junctions`): none for a job built without
    junctions, or a route stage run before they were recorded in the order they're driven."""
    path = work.root / STAGE / JUNCTIONS
    if job.junctions != Junctions.CLOSED or not path.exists():
        return []
    return [r for r in work.read_json(STAGE, JUNCTIONS).get("roundabouts", [])
            if r.get("on_route") and "route_ring_index" in r]


def osm_selection(work: WorkDir, settings: Settings) -> dict[str, str]:
    """How this route's roads were selected from OpenStreetMap, as `run` recorded it. A work folder routed before
    that was recorded gets the answer for the current settings."""
    if (work.root / STAGE / OSM_SELECTION).exists():
        return work.read_json(STAGE, OSM_SELECTION)
    return osm_roads.selection(settings)


SHARP_TURN_DEG = 100.0


def sharp_turns(xy: np.ndarray, limit_deg: float = SHARP_TURN_DEG) -> list[dict]:
    """Places where the route turns harder than `limit_deg` at a single node, for the stage's summary.

    A real hairpin is drawn in OSM as many nodes, each turning a little. One node turning 100°+ is a turn
    into a side street at an acute junction (Richmond's Bridge Street into Wellington Street turns 108°),
    which the profile stage rounds to a drivable corner, or, past 150°, usually the route doubling back because a
    waypoint landed on the wrong road. `RouteTurnsBack` refuses that where it drives road twice; validation
    reports any other with its place.
    """
    seg = np.diff(xy, axis=0)
    keep = np.hypot(*seg.T) > 1e-6
    seg = seg[keep]
    if len(seg) < 2:
        return []
    h = np.arctan2(seg[:, 1], seg[:, 0])
    turn = np.degrees(np.abs(np.angle(np.exp(1j * np.diff(h)))))
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*seg.T))])
    return [{"at_m": round(float(cum[i + 1]), 1), "turn_deg": round(float(turn[i]), 1)}
            for i in np.flatnonzero(turn > limit_deg)]


def _seg_run_index(route: osm_graph.Route, route_runs: list[dict]) -> np.ndarray:
    """For each polyline segment, the index of the run it belongs to."""
    out = np.zeros(len(route.seg_way), dtype=np.int64)
    r = 0
    for i in range(1, len(route.seg_way)):
        if route.seg_way[i] != route.seg_way[i - 1]:
            r += 1
        out[i] = r
    assert r == len(route_runs) - 1
    return out
