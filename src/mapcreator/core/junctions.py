"""Side-road junctions and roundabouts on the route, and keeping roadside objects out of the side roads' mouths.

**Which junctions count** (`find`, run by the route stage). A side road leaving the route at one of the route's
nodes is a junction when:
- its way is a class the router may drive (`DRIVABLE`: motorway to living_street, `road` and the links). The road
  data holds nothing else, so driveways, service roads and tracks never are;
- it isn't private: of `motor_vehicle`, `vehicle` and `access`, the most specific one tagged isn't `private` or `no`;
- it's clear of the rest of the route: followed outwards, it stops where it meets another part of the route, and one
  that does so within `MIN_LEG_M` isn't a junction;
- it has no `bridge`, `tunnel` or `layer` other than 0 within its first `GRADE_FREE_M`: a road passing over or
  under isn't a junction.

**A shallow side road** leaves under `MIN_ANGLE_DEG` off the mainline, measured `ANGLE_AT_M` out along it, against
the road ahead or the road behind: a Y junction, a fork. It's a junction too (the maintainer's answer to the
shallow-Y research's Q2, 18 Nov 2026), drawn with a gore where it can be (`core.forks`), except:
- a link (`*_link`): a slip ramp (`ramp`, `core.ramps`);
- within END_CLEAR_M of the route's first or last point (`route_end`): the road carrying straight on past the route's
  end, which its end wall closes;
- one that never parts from the route by NOSE_W_M (both verges and half a metre between the two roads' edges) within
  its leg (`parallel`): there's no room for a nose;
- one leading onto a roundabout the route drives within SHALLOW_LEG_M (`roundabout`): the other carriageway of the
  road the route arrives or leaves by.
Under about 7 degrees a side road's first metres lie along the route; one that isn't the route itself (the segment a
waypoint was spliced into) is a shallow side road all the same.

Each side road is followed out to `LEG_M`, or to where it ends or meets the route: along its own way, then, at the
way's end, onto the straightest way that turns less than `CONTINUE_DEG`. One under SHALLOW_DEG is also followed out to
SHALLOW_LEG_M (`fork`), so a gore, its nose and a closure past it fit (Q3); its 100 m line, which the mouths and
clearances read, is as before. It carries a closure level for the closures to come: limited by its access tags
(`LIMITED_ACCESS`), else major or minor by its class (`closure_level`).

Roundabouts (`junction=roundabout` or `circular`) the route drives or touches are recorded with their ring, in the
order it's driven (its ways' direction), and their exits (`core.roundabouts` draws them). A way leaving the ring where
the route is on it is a side road like any other, at the ring's node; one leaving the rest of the ring is one of the
roundabout's exits, recorded with it. A side road that leads back onto a ring the route drives (the other carriageway
of a road the route arrives or leaves by) isn't a junction (`roundabout`). Followed outwards, a side road stops at the
first ring it meets that the route doesn't drive (`ends`: `roundabout`): that roundabout is beyond its closure.

**Keeping the mouths clear** (`mouths`, `masks`, `zone`; the mesh, scenery and track stages). A junction's mouth is
the stretch of the mainline where the side road's carriageway crosses the band from the road's edge to
`MOUTH_BAND_M` beyond it (where guard rails, guide posts and signs stand), plus `MOUTH_MARGIN_M` either side. No guard
rail, guide post, curve marker or sign stands in it, and no timing gate. Trees, buildings and power-line supports are
kept off the side road for its first `LEG_M` as they are kept off the mainline: the side road's own half width plus
the mainline's clearance for each. Where the side road has a stub (`core.stubs`), its mouth reaches over the stub's
flares too, and the side road is the stub's paved outline (its throat and carriageway) as well as its mapped line.

**Driveways** (`find_driveways`; the maintainer's answer to the junctions research's Q5, 10 Nov 2026). Driveways,
other service roads, tracks and private roads get no stub and no closure, and are never a junction, a crossing or a
road to route on. But their mouths are kept clear as a junction's are: no guard rail, guide post, curve marker or
sign stands in one, and no tree stands on the first `DRIVEWAY_LEG_M` of one, nor within the mainline's clearance
beyond its verge (`scenery.CLEAR_OF_VERGE_M`) of its edge: a driveway has no verge of its own.
Buildings and power-line supports are left where they are: a house or a pole beside a driveway is where it really
is. A driveway's width is `DRIVEWAY_WIDTH_M` unless it's tagged; a service road, track or private road takes its
class default (`section.width_from_tags`, a track as unsealed unless its surface says otherwise). They're written to
`01_route/driveways.json`, apart from the junctions, so nothing that reads junctions (stubs, closures, gates,
validation's junction checks) ever sees one.

The format of `01_route/junctions.json` is in `docs/ac-format.md` ("Junctions"). Coordinates are in the region's
projected CRS, as the route's are.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator.core import section as sec
from mapcreator.core import usual_roads
from mapcreator.core.centreline import cumulative

FORMAT_VERSION = 1

LEG_M = 100.0  # how far each side road is followed: the stubs to come are this long
MIN_ANGLE_DEG = 15.0
ANGLE_AT_M = 15.0  # the side road's direction is from the junction to its point this far out
MIN_LEG_M = 15.0  # a side road that meets the route again within this isn't a junction
GRADE_FREE_M = 30.0  # no bridge, tunnel or layer within this of the junction
CONTINUE_DEG = 60.0  # at a way's end, the side road carries on along a way turning less than this
# A side road whose point comes within this of another part of the route has met it. "Another part": the road
# distance to the nearest route point is much longer than the straight distance (as the mesh's skirts judge it).
ROUTE_CLEAR_M = 10.0
OTHER_PART_RATIO = 1.4
OTHER_PART_SLACK_M = 5.0
# A way leaving a route node whose first metres lie this close along the route is the route itself: the segment a
# waypoint was spliced into, which runs on past the route's start or end.
ON_ROUTE_M = 0.25
ON_ROUTE_PROBE_M = 2.0
# Shallow side roads (module notes; the shallow-Y research's Q2 and Q3).
SHALLOW_DEG = 25.0  # a side road under this off the mainline is followed SHALLOW_LEG_M, for a gore (`core.forks`)
SHALLOW_LEG_M = 150.0
END_CLEAR_M = 20.0  # a shallow side road this near the route's first or last point is the road carrying on past it
NOSE_W_M = 4.5  # the gap between the two roads' edges at a gore's nose: both 2 m verges and 0.5 m (`ramps.NOSE_W_M`)

MOUTH_BAND_M = 3.0  # beyond the mainline's edge: guide posts stand at 0.8 m, guard rails at 1 m, signs at 2 m
MOUTH_BAND_STEP_M = 0.5
MOUTH_MARGIN_M = 5.0  # along the mainline, either side of where the side road's carriageway crosses that band

MAJOR = frozenset({"motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link",
                   "primary_link", "secondary_link", "tertiary_link"})
MINOR = frozenset({"unclassified", "residential", "living_street", "road"})
DRIVABLE = MAJOR | MINOR  # the router's classes (`providers.osm.overpass.DRIVABLE`)
PRIVATE = frozenset({"private", "no"})
LIMITED_ACCESS = frozenset({"permit", "forestry", "agricultural", "destination", "delivery", "customers", "military"})
ACCESS_KEYS = ("motor_vehicle", "vehicle", "access")  # most specific first
RING = frozenset({"roundabout", "circular"})
# The side road's tags kept in junctions.json, for the stubs and closures to come.
KEEP_TAGS = ("highway", "name", "ref", "surface", "lanes", "width", "narrow", "lane_markings", "oneway", "maxspeed",
             "access", "motor_vehicle", "vehicle", "junction", *usual_roads.TAGS)
SIDE_CODE = {"left": "L", "right": "R"}

# Driveways, service roads, tracks and private roads (module notes, "Driveways").
DRIVEWAY_FORMAT_VERSION = 1
SERVICE_CLASSES = frozenset({"service", "track"})  # `providers.osm.overpass.SERVICE`
DRIVEWAY_LEG_M = 30.0  # followed this far: the junctions research measured trunks in a side road's first 30 m
DRIVEWAY_WIDTH_M = 3.5  # an untagged driveway's carriageway (the research's 1.75 m half width)
DRIVEWAY_KEEP_TAGS = ("highway", "service", "name", "surface", "width", "access", "motor_vehicle", "vehicle")


def access_value(tags: dict) -> str | None:
    """The most specific of `motor_vehicle`, `vehicle` and `access` that's tagged, or None."""
    for key in ACCESS_KEYS:
        value = str(tags.get(key) or "").strip().lower()
        if value:
            return value
    return None


def is_private(tags: dict) -> bool:
    return access_value(tags) in PRIVATE


def closure_level(tags: dict) -> str:
    """How the side road would be closed: "limited" (permit, forestry, destination and the like), else "major"
    (trunk to tertiary and their links) or "minor" (the rest)."""
    if access_value(tags) in LIMITED_ACCESS:
        return "limited"
    return "major" if tags.get("highway") in MAJOR else "minor"


def grade_separated(tags: dict) -> bool:
    """A bridge, a tunnel or a layer other than 0: not at the level of the road it meets."""
    for key in ("bridge", "tunnel"):
        if str(tags.get(key) or "no").strip().lower() not in ("no", ""):
            return True
    return str(tags.get("layer") or "0").strip() not in ("0", "")


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _heading(v) -> float:
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _along(line: np.ndarray, metres: float) -> np.ndarray:
    """The point `metres` along a polyline (its end if shorter)."""
    s = cumulative(line)
    m = float(np.clip(metres, 0.0, s[-1]))
    return np.array([np.interp(m, s, line[:, 0]), np.interp(m, s, line[:, 1])])


def _cut(line: np.ndarray, metres: float) -> np.ndarray:
    """A polyline's first `metres`."""
    s = cumulative(line)
    if metres >= s[-1]:
        return line
    k = int(np.searchsorted(s, metres, side="right"))
    return np.vstack([line[:k], _along(line, metres)[None]])


def _segment_distance(p: np.ndarray, line: np.ndarray) -> float:
    a, b = line[:-1], line[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
    return float(np.hypot(*(a + ab * t[:, None] - p).T).min())


@dataclass
class _Leg:
    line: np.ndarray  # from the junction node outwards
    ways: list[int]  # way indices, in order
    entered_m: list[float]  # where along the line each way starts
    nodes: list[int]  # network nodes passed, the junction's first
    node_m: list[float]  # and how far along the line each is
    ends: str  # "length", "dead_end", "branches", "joins", "meets_route" or "roundabout"


class _Network:
    """The road network's adjacency: each node's neighbours, with the way each segment belongs to; and which way a
    one-way segment may be driven."""

    def __init__(self, net):
        self.xy = np.asarray(net.xy, dtype=float)
        self.osm_node = np.asarray(net.osm_node)
        self.ways = net.ways
        self.adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
        self.one_way: dict[frozenset, tuple[int, int]] = {}  # a segment driven one way only: (from, to)
        seg_a, seg_b = np.asarray(net.seg_a).tolist(), np.asarray(net.seg_b).tolist()
        fwd = np.asarray(getattr(net, "seg_fwd", np.ones(len(seg_a), bool))).tolist()
        rev = np.asarray(getattr(net, "seg_rev", np.ones(len(seg_a), bool))).tolist()
        for a, b, w, f, r in zip(seg_a, seg_b, np.asarray(net.seg_way).tolist(), fwd, rev):
            self.adj[a].append((b, w))
            self.adj[b].append((a, w))
            if f != r:
                self.one_way[frozenset((a, b))] = (a, b) if f else (b, a)
        self.ring_nodes = {n for n, nbrs in self.adj.items() if any(self.is_ring(w) for _, w in nbrs)}

    def tags(self, way: int) -> dict:
        return self.ways[way].get("tags") or {}

    def is_ring(self, way: int) -> bool:
        return self.tags(way).get("junction") in RING

    def walk(self, start: int, first: int, way: int, stop: set[int], limit: float,
             rings: set[int] | None = None) -> _Leg:
        """Follow a side road from node `start` through its neighbour `first` (on `way`) for `limit` metres, or to a
        dead end, a branch, a node in `stop` (the route's), or a node in `rings` (a roundabout's)."""
        line = [self.xy[start]]
        ways, entered, nodes, node_m = [way], [0.0], [start], [0.0]
        seen = {way}
        length, prev, cur = 0.0, start, first
        ends = "length"
        while True:
            d = float(np.hypot(*(self.xy[cur] - line[-1])))
            if length + d >= limit:
                f = (limit - length) / max(d, 1e-9)
                line.append(line[-1] + (self.xy[cur] - line[-1]) * f)
                break
            line.append(self.xy[cur])
            length += d
            nodes.append(cur)
            node_m.append(length)
            if cur in stop:
                ends = "meets_route"
                break
            if rings and cur in rings:
                ends = "roundabout"
                break
            same =[n for n, w in self.adj[cur] if w == way and n != prev]
            if same:
                prev, cur = cur, min(same, key=lambda n: self._turn(line, n))
                continue
            options = [(n, w) for n, w in self.adj[cur] if w not in seen and n != prev]
            if not options:
                ends = "dead_end" if len(self.adj[cur]) <= 1 else "joins"
                break
            turn, n, w = min((self._turn(line, n), n, w) for n, w in options)
            if turn > CONTINUE_DEG:
                ends = "branches"
                break
            seen.add(w)
            ways.append(w)
            entered.append(length)
            way, prev, cur = w, cur, n
        return _Leg(np.array(line), ways, entered, nodes, node_m, ends)

    def _turn(self, line: list, n: int) -> float:
        if len(line) < 2:
            return 0.0
        return abs(_wrap(_heading(self.xy[n] - line[-1]) - _heading(line[-1] - line[-2])))


class _Route:
    """The routed polyline: its stations, the network node at each point (-1 where a waypoint was spliced in), and a
    1 m resampling for the distance tests."""

    def __init__(self, xy: np.ndarray, net: _Network):
        self.xy = np.asarray(xy, dtype=float)
        self.s = cumulative(self.xy)
        index: dict[tuple[float, float], list[int]] = defaultdict(list)
        for i, p in enumerate(net.xy.tolist()):
            index[tuple(p)].append(i)
        found = [index.get(tuple(p), []) for p in self.xy.tolist()]
        node = []
        for i, options in enumerate(found):
            # Two nodes at one place (an OSM mapping slip) are told apart by which one the route's next or last
            # point is joined to.
            near = {n for j in (i - 1, i + 1) if 0 <= j < len(found) for n in found[j]}
            joined = [n for n in options if any(m in near for m, _ in net.adj[n])]
            node.append((joined or options or [-1])[0])
        self.node = np.array(node, dtype=np.int64)
        self.nodes = {int(n) for n in self.node if n >= 0}
        real = [(i, int(n)) for i, n in enumerate(self.node) if n >= 0]
        self.pairs = {frozenset((a, b)) for (i0, a), (i1, b) in zip(real, real[1:]) if i1 - i0 <= 2}
        n = max(int(np.ceil(self.s[-1])), 1)
        self.dense_s = np.linspace(0.0, self.s[-1], n + 1)
        self.dense = np.column_stack([np.interp(self.dense_s, self.s, self.xy[:, 0]),
                                      np.interp(self.dense_s, self.s, self.xy[:, 1])])
        self.tree = cKDTree(self.dense)

    def at(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.s[-1]))
        return np.array([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])])

    def piece(self, s0: float, s1: float) -> np.ndarray:
        """The route between two stations, its own vertices included."""
        s0, s1 = max(s0, 0.0), min(s1, float(self.s[-1]))
        inner = self.xy[(self.s > s0) & (self.s < s1)]
        return np.vstack([self.at(s0)[None], inner, self.at(s1)[None]])

    def along_route(self, node_xy: np.ndarray, toward: np.ndarray, at_m: float) -> bool:
        """Whether the segment from the route node at station `at_m` toward `toward` starts along the route."""
        d = toward - node_xy
        length = float(np.hypot(*d))
        if length < 1e-6:
            return True
        probe = node_xy + d * min(ON_ROUTE_PROBE_M, length / 2) / length
        piece = self.piece(at_m - 2 * ON_ROUTE_PROBE_M, at_m + 2 * ON_ROUTE_PROBE_M)
        return len(piece) >= 2 and _segment_distance(probe, piece) < ON_ROUTE_M

    def other_part_m(self, line: np.ndarray, node_xy: np.ndarray, at_m: float) -> float | None:
        """How far along `line` (leaving the route at station `at_m`) it first comes within ROUTE_CLEAR_M of another
        part of the route, or None."""
        s_line = cumulative(line)
        n = max(int(np.ceil(s_line[-1])), 1)
        ss = np.linspace(0.0, s_line[-1], n + 1)
        pts = np.column_stack([np.interp(ss, s_line, line[:, 0]), np.interp(ss, s_line, line[:, 1])])
        for m, near in zip(ss, self.tree.query_ball_point(pts, ROUTE_CLEAR_M)):
            if not near:
                continue
            near = np.asarray(near)
            straight = np.hypot(*(self.dense[near] - node_xy).T)
            if (np.abs(self.dense_s[near] - at_m) > OTHER_PART_RATIO * straight + OTHER_PART_SLACK_M).any():
                return float(m)
        return None


def _leg_record(net: _Network, leg: _Leg, way: int) -> dict:
    tags = net.tags(way)
    surface = sec.surface_class(tags)
    width, source = sec.width_from_tags(tags, unsealed=sec.loose(surface))
    return {
        "way_id": net.ways[way]["id"],
        "way_ids": [net.ways[w]["id"] for w in leg.ways],
        "highway": tags.get("highway"),
        "name": tags.get("name"),
        "closure": closure_level(tags),
        "access": access_value(tags),
        "tags": {k: tags[k] for k in KEEP_TAGS if k in tags},
        "surface_class": surface,
        "width_m": round(float(width), 2),
        "width_source": source,
        "length_m": round(float(cumulative(leg.line)[-1]), 1),
        "ends": leg.ends,
        "line": np.round(leg.line, 2).tolist(),
    }


def _grade_separated_near(net: _Network, leg: _Leg) -> bool:
    return any(grade_separated(net.tags(w)) for w, m in zip(leg.ways, leg.entered_m) if m < GRADE_FREE_M)


def is_link(tags: dict) -> bool:
    """A link (`motorway_link` to `tertiary_link`): a slip ramp under MIN_ANGLE_DEG (`core.ramps`)."""
    hw = str(tags.get("highway") or "")
    return hw.endswith("_link") and hw in DRIVABLE


def is_shallow(j: dict) -> bool:
    """Whether a junction (junctions.json's) leaves under MIN_ANGLE_DEG: a fork, drawn as a gore (`core.forks`)."""
    return float(j.get("off_mainline_deg", 90.0)) < MIN_ANGLE_DEG


def gore_only(j: dict) -> bool:
    """Whether a junction is a shallow side road the route stage found (under MIN_ANGLE_DEG, with its `fork`): it gets
    a gore stub where it can (`core.forks`), never a side road's stub. A roundabout's exit never is."""
    return j.get("fork") is not None and is_shallow(j)


def _spliced(rt: _Route, i: int, to: np.ndarray) -> bool:
    """Whether the segment from route point `i` to `to` is the one a waypoint next to it was spliced into: it passes
    through that waypoint."""
    for j in (i - 1, i + 1):
        if 0 <= j < len(rt.node) and rt.node[j] < 0 \
                and _segment_distance(rt.xy[j], np.vstack([rt.xy[i], to])) < ON_ROUTE_M:
            return True
    return False


def _far_leg(nw: _Network, rt: _Route, node: int, nb: int, way: int, here: np.ndarray, at: float, limit: float,
             elsewhere: set[int]) -> _Leg:
    """A shallow side road followed out to `limit` (SHALLOW_LEG_M) as its 100 m leg is, for its gore."""
    leg = nw.walk(node, nb, way, rt.nodes - {node}, limit, elsewhere)
    clip = rt.other_part_m(leg.line, here, at)
    if clip is not None and clip < cumulative(leg.line)[-1]:
        leg.line, leg.ends = _cut(leg.line, clip), "meets_route"
    return leg


def _route_way(nw: _Network, rt: _Route, i: int, along: str) -> tuple[int | None, str | None]:
    """The route's own way beside a side road at route point `i` (ahead of the node for one running ahead, else
    behind), and which way its traffic flows there: "out" (away from the node), "in", or None (both ways)."""
    step = 1 if along == "ahead" else -1
    node = int(rt.node[i])
    j = i + step
    while 0 <= j < len(rt.node) and rt.node[j] < 0:  # past a spliced waypoint, to the next node
        j += step
    if not 0 <= j < len(rt.node):
        return None, None
    other = int(rt.node[j])
    for nb, way in nw.adj[node]:
        if nb == other:
            one_way = nw.one_way.get(frozenset((node, other)))
            return way, None if one_way is None else ("out" if one_way[0] == node else "in")
    return None, None


def _parallel(nw: _Network, rt: _Route, i: int, leg: _Leg, way: int) -> bool:
    """Whether a shallow side road never parts from the route by NOSE_W_M within its leg: the gap between the two
    roads' edges, their widths as mapped (`section.width_from_tags`), stays under it."""
    tags = nw.tags(way)
    side_half = sec.width_from_tags(tags, unsealed=sec.loose(sec.surface_class(tags)))[0] / 2
    main_half = 0.0
    for along in ("ahead", "behind"):
        w, _ = _route_way(nw, rt, i, along)
        if w is not None:
            t = nw.tags(w)
            main_half = max(main_half, sec.width_from_tags(t, unsealed=sec.loose(sec.surface_class(t)))[0] / 2)
    at = float(rt.s[i])
    reach = float(cumulative(leg.line)[-1]) + 2 * ANGLE_AT_M
    piece = rt.piece(at - reach, at + reach)
    gap = max(_segment_distance(p, piece) for p in leg.line) - main_half - side_half
    return gap < NOSE_W_M


def _fork_record(nw: _Network, rt: _Route, i: int, node: int, nb: int, way: int, far: _Leg, side: str,
                 along: str) -> dict:
    """What a shallow side road's gore needs (`core.forks`): its leg out to SHALLOW_LEG_M; which way it runs beside
    the road (`along`); how traffic uses it (`kind`) and the gore between the two roads: `flow`, the way traffic beside
    the gore runs ("out" from the node or "in"), and `opposing`, whether the gore splits opposing traffic; and the
    route's own way beside it (`main`, as `ramps.json` has it), whose class and speed space the paint.

    Traffic keeps left. On a two-way road the lane beside the gore is the one on the gore's side: on the road's left,
    it runs as the route does (out of the node ahead of it, into it behind); on the side road's inner edge, nearest
    the road, it runs in on a fork to the left ahead (or to the right behind), out otherwise. `kind`: `two_way`; a
    one-way side road running with the traffic beside it, `diverge` (out) or `merge` (in); or one running against it,
    `split` (a divided road's other carriageway where it splits off)."""
    one_way = nw.one_way.get(frozenset((node, nb)))
    left_ahead = (side == "left") == (along == "ahead")
    if one_way is None:
        side_flow = "in" if left_ahead else "out"
    else:
        side_flow = "out" if one_way[0] == node else "in"
    main_way, main_flow = _route_way(nw, rt, i, along)
    if main_flow is None:
        main_flow = "out" if left_ahead else "in"
    if one_way is None:
        kind = "two_way"
    elif side_flow == main_flow:
        kind = "diverge" if side_flow == "out" else "merge"
    else:
        kind = "split"
    main = {}
    if main_way is not None:
        t = nw.tags(main_way)
        main = {"way_id": nw.ways[main_way]["id"], "highway": t.get("highway"), "maxspeed": t.get("maxspeed"),
                "oneway": t.get("oneway"), "lane_markings": t.get("lane_markings")}
    return {"kind": kind, "along": along, "flow": main_flow, "opposing": side_flow != main_flow, "main": main,
            "length_m": round(float(cumulative(far.line)[-1]), 1), "ends": far.ends, "way_ids": [
                nw.ways[w]["id"] for w in far.ways], "line": np.round(far.line, 2).tolist()}


def find(net, route_xy: np.ndarray, *, leg_m: float = LEG_M, to_lonlat=None) -> dict:
    """The junctions and roundabouts along a routed polyline: the content of junctions.json.

    `net` is the road network the route was found on: node coordinates `xy` and ids `osm_node`, segments
    `seg_a`/`seg_b` with their way's index `seg_way`, and `ways` ({"id", "tags"}), as
    `providers.osm.graph.RoadGraph` holds them. `route_xy` is the route's polyline: its points are network nodes,
    except where a waypoint was spliced in. `to_lonlat`, a transformer, adds each junction's longitude and latitude.
    Side roads that leave the route but don't count are listed under "skipped", with the reason.
    """
    nw = _Network(net)
    rt = _Route(route_xy, nw)
    rings = _rings(nw, rt)
    ring_node = {n for ring in rings for n in ring["nodes"]}
    elsewhere = nw.ring_nodes - ring_node  # roundabouts the route doesn't drive: a side road stops at one
    total = float(rt.s[-1])
    found, skipped = [], []
    for i in range(1, len(rt.xy) - 1):  # a side road at the route's very end is closed by its end wall
        node = int(rt.node[i])
        if node < 0:
            continue  # a spliced waypoint
        at = float(rt.s[i])
        here = rt.xy[i]
        u_in = here - rt.at(at - ANGLE_AT_M)
        u_out = rt.at(at + ANGLE_AT_M) - here
        u_in /= max(float(np.hypot(*u_in)), 1e-9)
        u_out /= max(float(np.hypot(*u_out)), 1e-9)
        tangent = u_in + u_out if float(np.hypot(*(u_in + u_out))) > 1e-6 else u_out
        for nb, way in nw.adj[node]:
            if frozenset((node, nb)) in rt.pairs or nw.is_ring(way):
                continue  # the route itself; or a ring's own way, recorded with its roundabout
            tags = nw.tags(way)
            if rt.along_route(here, nw.xy[nb], at) and (_spliced(rt, i, nw.xy[nb]) or is_link(tags)):
                continue  # the route itself, running on past its end; or a slip ramp the route can't see (`core.ramps`)
            leg = nw.walk(node, nb, way, rt.nodes - {node}, leg_m, elsewhere)
            clip = rt.other_part_m(leg.line, here, at)
            if clip is not None and clip < cumulative(leg.line)[-1]:
                leg.line, leg.ends = _cut(leg.line, clip), "meets_route"
            length = float(cumulative(leg.line)[-1])
            direction = _along(leg.line, ANGLE_AT_M) - here
            angle = _wrap(_heading(direction) - _heading(tangent))
            ahead = abs(_wrap(_heading(direction) - _heading(u_out)))
            behind = abs(_wrap(_heading(direction) - _heading(-u_in)))
            off = min(ahead, behind)
            far, onto_ring = None, False
            if off < SHALLOW_DEG and tags.get("highway") in DRIVABLE:
                far = _far_leg(nw, rt, node, nb, way, here, at, max(leg_m, SHALLOW_LEG_M), elsewhere)
                onto_ring = any(n in ring_node for n in far.nodes[1:])
            if tags.get("highway") not in DRIVABLE:
                reason = "class"
            elif is_private(tags):
                reason = "private"
            elif _grade_separated_near(nw, leg):
                reason = "grade_separated"
            elif any(n in ring_node for n in leg.nodes[1:]) or (off < MIN_ANGLE_DEG and onto_ring):
                reason = "roundabout"  # an entry or exit of a roundabout the route drives
            elif off < MIN_ANGLE_DEG and is_link(tags):
                reason = "ramp"  # a slip ramp (`core.ramps`)
            elif off < MIN_ANGLE_DEG and (at < END_CLEAR_M or at > total - END_CLEAR_M):
                reason = "route_end"
            elif off < MIN_ANGLE_DEG and _parallel(nw, rt, i, far, way):
                reason = "parallel"
            elif leg.ends == "meets_route" and length < MIN_LEG_M:
                reason = "meets_route"
            else:
                reason = None
            record = {"node": int(nw.osm_node[node]), "at_m": round(at, 1), "xy": np.round(here, 2).tolist(),
                      "side": "left" if angle > 0 else "right", "angle_deg": round(angle, 1),
                      "off_mainline_deg": round(off, 1)}
            if reason is not None:
                skipped.append({**record, "way_id": nw.ways[way]["id"], "highway": tags.get("highway"),
                                "name": tags.get("name"), "reason": reason})
                continue
            turn = abs(_wrap(_heading(u_out) - _heading(u_in)))
            one_way = nw.one_way.get(frozenset((node, nb)))  # whose traffic only leaves the route by it, or only comes in
            extra = {} if one_way is None else {"flow": "out" if one_way[0] == node else "in"}
            if far is not None and not onto_ring:  # one leading onto a ring the route drives gets no gore
                along = "ahead" if ahead <= behind else "behind"
                extra["fork"] = _fork_record(nw, rt, i, node, nb, way, far, record["side"], along)
            found.append({**record, "route_turn_deg": round(turn, 1), **_leg_record(nw, leg, way), **extra})
    found.sort(key=lambda j: (j["at_m"], j["side"], j["angle_deg"]))
    junctions = [{"id": k, **j} for k, j in enumerate(found)]
    if to_lonlat is not None:
        for j in junctions:
            lon, lat = to_lonlat.transform(*j["xy"])
            j["lonlat"] = [round(float(lon), 7), round(float(lat), 7)]
    return {"version": FORMAT_VERSION,
            "rule": {"leg_m": leg_m, "min_angle_deg": MIN_ANGLE_DEG, "angle_at_m": ANGLE_AT_M, "min_leg_m": MIN_LEG_M,
                     "grade_free_m": GRADE_FREE_M, "classes": sorted(DRIVABLE), "private": sorted(PRIVATE),
                     "limited_access": sorted(LIMITED_ACCESS), "shallow_deg": SHALLOW_DEG,
                     "shallow_leg_m": max(leg_m, SHALLOW_LEG_M), "end_clear_m": END_CLEAR_M, "nose_w_m": NOSE_W_M},
            "junctions": junctions,
            "roundabouts": [_ring_record(nw, rt, ring, k, leg_m, elsewhere) for k, ring in enumerate(rings)],
            "skipped": skipped}


def driveway_kind(tags: dict) -> str | None:
    """What a way leaving the route is when its mouth is kept clear without a stub (module notes, "Driveways"):
    "driveway" (`service=driveway`), "service" (any other `highway=service`), "track", or "private_road" (a class the
    router uses, but private: a real junction it isn't). None for anything else, and for an area (`area=yes`: a
    car park or yard drawn as its outline)."""
    if str(tags.get("area") or "").strip().lower() == "yes":
        return None
    hw = tags.get("highway")
    if hw == "service":
        return "driveway" if tags.get("service") == "driveway" else "service"
    if hw == "track":
        return "track"
    if hw in DRIVABLE and is_private(tags):
        return "private_road"
    return None


def driveway_width(tags: dict) -> tuple[float, str]:
    """A driveway's carriageway width and where it came from: its `width` tag if it has one, else DRIVEWAY_WIDTH_M
    for a driveway; a service road, track or private road its class default (`section.width_from_tags`), a track
    unsealed unless its surface is tagged sealed."""
    surface = sec.surface_class(tags)
    unsealed = surface != sec.SEALED if tags.get("highway") == "track" else sec.loose(surface)
    width, source = sec.width_from_tags(tags, unsealed=unsealed)
    if source not in ("width", "width_clamped") and driveway_kind(tags) == "driveway":
        return DRIVEWAY_WIDTH_M, "driveway"
    return width, source


def find_driveways(net, route_xy: np.ndarray, *, leg_m: float = DRIVEWAY_LEG_M, to_lonlat=None) -> dict:
    """The driveways, other service roads, tracks and private roads leaving a routed polyline (`driveway_kind`): the
    content of driveways.json. Only their mouths are kept clear; nothing else ever reads them.

    `net` is a network holding the route's ways and the ways leaving it, as `find` takes it, but built for this
    alone: it holds service roads and tracks, so the route must never be found on it. Each way is followed out to
    `leg_m` as a junction's side road is (`_Network.walk`), and dropped where it's a bridge, tunnel or other layer in
    its first GRADE_FREE_M, or meets another part of the route within MIN_LEG_M (listed under "skipped").
    """
    nw = _Network(net)
    rt = _Route(route_xy, nw)
    found, skipped = [], []
    for i in range(1, len(rt.xy) - 1):  # at the route's very end, its end wall closes everything
        node = int(rt.node[i])
        if node < 0:
            continue
        at = float(rt.s[i])
        here = rt.xy[i]
        u_in = here - rt.at(at - ANGLE_AT_M)
        u_out = rt.at(at + ANGLE_AT_M) - here
        u_in /= max(float(np.hypot(*u_in)), 1e-9)
        u_out /= max(float(np.hypot(*u_out)), 1e-9)
        tangent = u_in + u_out if float(np.hypot(*(u_in + u_out))) > 1e-6 else u_out
        for nb, way in nw.adj[node]:
            if frozenset((node, nb)) in rt.pairs:
                continue  # the route itself
            tags = nw.tags(way)
            kind = driveway_kind(tags)
            if kind is None:
                continue  # a real side road (`find`), a path, or anything else
            if rt.along_route(here, nw.xy[nb], at) and _spliced(rt, i, nw.xy[nb]):
                continue  # the route itself, running on past a spliced waypoint
            leg = nw.walk(node, nb, way, rt.nodes - {node}, leg_m)
            clip = rt.other_part_m(leg.line, here, at)
            if clip is not None and clip < cumulative(leg.line)[-1]:
                leg.line, leg.ends = _cut(leg.line, clip), "meets_route"
            length = float(cumulative(leg.line)[-1])
            angle = _wrap(_heading(_along(leg.line, ANGLE_AT_M) - here) - _heading(tangent))
            record = {"node": int(nw.osm_node[node]), "at_m": round(at, 1), "xy": np.round(here, 2).tolist(),
                      "side": "left" if angle > 0 else "right", "angle_deg": round(angle, 1), "kind": kind,
                      "way_id": nw.ways[way]["id"], "highway": tags.get("highway"), "name": tags.get("name")}
            if _grade_separated_near(nw, leg):
                reason = "grade_separated"
            elif leg.ends == "meets_route" and length < MIN_LEG_M:
                reason = "meets_route"
            else:
                reason = None
            if reason is not None:
                skipped.append({**record, "reason": reason})
                continue
            width, source = driveway_width(tags)
            found.append({**record, "way_ids": [nw.ways[w]["id"] for w in leg.ways], "access": access_value(tags),
                          "tags": {k: tags[k] for k in DRIVEWAY_KEEP_TAGS if k in tags},
                          "width_m": round(float(width), 2), "width_source": source, "length_m": round(length, 1),
                          "ends": leg.ends, "line": np.round(leg.line, 2).tolist()})
    found.sort(key=lambda d: (d["at_m"], d["side"], d["angle_deg"]))
    driveways = [{"id": k, **d} for k, d in enumerate(found)]
    if to_lonlat is not None:
        for d in driveways:
            lon, lat = to_lonlat.transform(*d["xy"])
            d["lonlat"] = [round(float(lon), 7), round(float(lat), 7)]
    return {"version": DRIVEWAY_FORMAT_VERSION,
            "rule": {"leg_m": leg_m, "classes": sorted(SERVICE_CLASSES), "private": sorted(PRIVATE),
                     "driveway_width_m": DRIVEWAY_WIDTH_M, "grade_free_m": GRADE_FREE_M, "min_leg_m": MIN_LEG_M},
            "driveways": driveways,
            "skipped": skipped}


def _rings(nw: _Network, rt: _Route) -> list[dict]:
    """The roundabouts the route touches: each ring's ways, nodes and segments, its ways grouped where they share
    nodes."""
    rings, done = [], set()
    for n0 in sorted(rt.nodes):
        for _, w0 in nw.adj[n0]:
            if not nw.is_ring(w0) or w0 in done:
                continue
            ways, nodes, segs, todo = set(), set(), set(), [n0]
            while todo:
                n = todo.pop()
                if n in nodes:
                    continue
                nodes.add(n)
                for m, w in nw.adj[n]:
                    if nw.is_ring(w):
                        ways.add(w)
                        segs.add((min(n, m), max(n, m)))
                        todo.append(m)
            done |= ways
            rings.append({"ways": sorted(ways), "nodes": nodes, "segments": sorted(segs)})
    return rings


def _ring_order(ring: dict) -> tuple[list[int], bool]:
    """The ring's nodes in order round it (the first repeated at the end if it closes), and whether it closes."""
    nbrs: dict[int, list[int]] = defaultdict(list)
    for a, b in ring["segments"]:
        nbrs[a].append(b)
        nbrs[b].append(a)
    ends = sorted(n for n, m in nbrs.items() if len(m) == 1)
    first = ends[0] if ends else min(nbrs)
    order, prev, cur = [first], None, first
    while True:
        nxt = [m for m in nbrs[cur] if m != prev and (m not in order or (m == first and len(order) > 2))]
        if not nxt:
            return order, False
        prev, cur = cur, nxt[0]
        if cur == first:
            return order + [first], True
        order.append(cur)


def _driving_order(nw: _Network, order: list[int], closed: bool) -> tuple[list[int], bool]:
    """The ring's nodes in the order it's driven (its one-way segments' direction), and whether it's one-way at
    all. A ring with no one-way segment keeps the order it came in."""
    with_, against = 0, 0
    for a, b in zip(order, order[1:]):
        way = nw.one_way.get(frozenset((a, b)))
        if way is not None:
            with_ += way == (a, b)
            against += way == (b, a)
    if against > with_:
        order = order[::-1]
    return order, with_ + against > 0


def _ring_record(nw: _Network, rt: _Route, ring: dict, k: int, leg_m: float, elsewhere: set[int]) -> dict:
    order, closed = _ring_order(ring)
    order, oneway = _driving_order(nw, order, closed)
    pts = nw.xy[order]
    loop = pts[:-1] if closed else pts
    centre = loop.mean(axis=0)
    rel = loop - centre
    area = 0.5 * float(np.sum(rel[:, 0] * np.roll(rel[:, 1], -1) - np.roll(rel[:, 0], -1) * rel[:, 1]))
    nodes = order[:-1] if closed else order
    index = {n: i for i, n in enumerate(nodes)}
    way_index = {w: i for i, w in enumerate(ring["ways"])}
    segment_way = []
    for a, b in zip(order, order[1:]):
        on_ring = [w for nb, w in nw.adj[a] if nb == b and nw.is_ring(w)]
        segment_way.append(way_index.get(on_ring[0], 0) if on_ring else 0)
    on = [i for i, n in enumerate(rt.node) if n in ring["nodes"]]
    tags = nw.tags(ring["ways"][0])
    exits = []
    for n in nodes:
        for m, w in nw.adj[n]:
            if nw.is_ring(w) or frozenset((n, m)) in rt.pairs:
                continue
            t = nw.tags(w)
            if t.get("highway") not in DRIVABLE or is_private(t):
                continue
            leg = nw.walk(n, m, w, (rt.nodes | ring["nodes"]) - {n}, leg_m, elsewhere)
            if _grade_separated_near(nw, leg):
                continue
            far = leg.ways[-1]
            far_tags = nw.tags(far)
            surface = sec.surface_class(far_tags)
            width, _ = sec.width_from_tags(far_tags, unsealed=sec.loose(surface))
            exits.append({"node": int(nw.osm_node[n]), "xy": np.round(nw.xy[n], 2).tolist(),
                          "ring_index": index[n], "on_route": n in rt.nodes, **_leg_record(nw, leg, w),
                          "far_way": {"way_id": nw.ways[far]["id"], "highway": far_tags.get("highway"),
                                      "tags": {key: far_tags[key] for key in KEEP_TAGS if key in far_tags},
                                      "surface_class": surface, "width_m": round(float(width), 2)}})
    return {
        "id": k,
        "way_ids": [nw.ways[w]["id"] for w in ring["ways"]],
        "highway": tags.get("highway"),
        "name": tags.get("name"),
        "tags": {key: tags[key] for key in KEEP_TAGS if key in tags},
        "ways": [{"way_id": nw.ways[w]["id"], "tags": {key: nw.tags(w)[key] for key in KEEP_TAGS if key in nw.tags(w)}}
                 for w in ring["ways"]],
        "segment_way": segment_way,
        "ring": np.round(pts, 2).tolist(),
        "closed": closed,
        "oneway": oneway,
        "clockwise": bool(area < 0),
        "centre": np.round(centre, 2).tolist(),
        "radius_m": round(float(np.hypot(*(loop - centre).T).mean()), 1),
        "on_route": bool(on),
        "route_from_m": round(float(rt.s[on[0]]), 1) if on else None,
        "route_to_m": round(float(rt.s[on[-1]]), 1) if on else None,
        "route_ring_index": [index[int(rt.node[on[0]])], index[int(rt.node[on[-1]])]] if on else None,
        "exits": exits,
    }


# -- keeping the mouths clear --------------------------------------------------------------------------------------

@dataclass
class Mouth:
    """A junction's mouth on the mainline, and its side road, for the stages that keep them clear."""

    junction: dict  # its record in junctions.json
    side: str  # "L" or "R", of the centreline's direction (the forward layout)
    station_m: float  # the junction on the centreline
    s0: float  # the mouth's stretch along the centreline, margin included
    s1: float
    line: np.ndarray  # the side road from the junction outwards
    half_m: float  # its half width
    outline: shapely.Geometry | None = None  # its stub's paved outline, flares included (`core.stubs`), if it has one

    def corridor(self, beyond_m: float = 0.0) -> shapely.Geometry:
        """The side road's carriageway out to its end, widened by `beyond_m` either side; with a stub, its paved
        outline widened as much too."""
        road = shapely.LineString(self.line).buffer(self.half_m + beyond_m, cap_style="flat")
        if self.outline is None:
            return road
        return shapely.union(road, self.outline.buffer(beyond_m) if beyond_m > 0 else self.outline)


def _station(xy: np.ndarray, s: np.ndarray, p: np.ndarray, near_m: float) -> float:
    """Where point `p` (a junction's node) falls on the centreline: its nearest point, or, where another part of the
    road passes within a metre of as near, the nearest point of the part nearest station `near_m`. The smoothed
    centreline's stations drift from the routed line's (67 m by 53 km on Lyell Highway), so `near_m` only breaks a
    tie."""
    a, b = xy[:-1], xy[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
    d = np.hypot(*(a + ab * t[:, None] - p).T)
    at = s[:-1] + t * np.diff(s)
    near = np.flatnonzero(d <= d.min() + 1.0)
    parts = np.split(near, np.flatnonzero(np.diff(near) > 1) + 1)
    best = [int(part[np.argmin(d[part])]) for part in parts]
    return float(at[min(best, key=lambda k: abs(at[k] - near_m))])


def mouths(junctions: list[dict], s: np.ndarray, xy: np.ndarray, heading: np.ndarray, half_l: np.ndarray,
           half_r: np.ndarray, *, band_m: float = MOUTH_BAND_M, margin_m: float = MOUTH_MARGIN_M,
           stubs: dict[int, dict] | None = None) -> list[Mouth]:
    """Each junction's mouth on the smoothed centreline (stations `s`, points `xy`, headings, half widths): where its
    side road's carriageway crosses the band from the edge to `band_m` beyond it on its side, plus `margin_m` along
    the road either side. The side road's line and width come from junctions.json. `stubs`, by junction id
    (`stubs.by_junction`): a junction with a stub has its mouth reach over the stub's flares as well, and the stub's
    paved outline."""
    s, xy = np.asarray(s, float), np.asarray(xy, float)
    nrm = np.column_stack([-np.sin(heading), np.cos(heading)])
    offsets = np.arange(0.0, band_m + 1e-9, MOUTH_BAND_STEP_M)
    out = []
    for j in junctions:
        line = np.asarray(j["line"], dtype=float)
        half = float(j["width_m"]) / 2
        side = SIDE_CODE[j["side"]]
        sign = 1.0 if side == "L" else -1.0
        edge = np.asarray(half_l if side == "L" else half_r, float)
        at = _station(xy, s, np.asarray(j["xy"], float), float(j["at_m"]))
        reach = float(j["length_m"]) + band_m + 20.0
        idx = np.flatnonzero(np.abs(s - at) <= reach)
        carriageway = shapely.LineString(line).buffer(half, cap_style="flat")
        shapely.prepare(carriageway)
        pts = xy[idx, None, :] + nrm[idx, None, :] * (sign * (edge[idx, None] + offsets[None, :]))[..., None]
        inside = shapely.contains_xy(carriageway, pts[..., 0].ravel(), pts[..., 1].ravel()).reshape(pts.shape[:2])
        hit = idx[inside.any(axis=1)]
        lo, hi = (float(s[hit.min()]), float(s[hit.max()])) if len(hit) else (at - half, at + half)
        stub = stubs.get(j.get("id")) if stubs else None
        outline = None
        if stub is not None:
            lo, hi = min(lo, float(stub["mouth"]["from_m"])), max(hi, float(stub["mouth"]["to_m"]))
            outline = shapely.Polygon(stub["outline"]).buffer(0)
        out.append(Mouth(j, side, at, max(lo - margin_m, float(s[0])), min(hi + margin_m, float(s[-1])), line, half,
                         outline))
    return out


def masks(ms: list[Mouth], s: np.ndarray) -> dict[str, np.ndarray]:
    """Which centreline stations fall in a mouth, on each side ("L", "R")."""
    s = np.asarray(s, float)
    out = {"L": np.zeros(len(s), bool), "R": np.zeros(len(s), bool)}
    for m in ms:
        out[m.side] |= (s >= m.s0) & (s <= m.s1)
    return out


def on_side_roads(ms: list[Mouth], s: np.ndarray, xy: np.ndarray, places: dict[str, np.ndarray],
                  clear_m: float = 0.0) -> dict[str, np.ndarray]:
    """Which stations have something standing on a side road's carriageway, or within `clear_m` of it, on each side.
    `places`, per side: where it stands at each station. A mouth (`masks`) is where the side road crosses the band the
    verge's furniture stands in (MOUTH_BAND_M); this is for what stands further out than that, which a side road
    leaving at a shallow angle reaches metres before its mouth starts, or after it ends."""
    out = {k: np.zeros(len(s), bool) for k in "LR"}
    for m in ms:
        road = side_road(m, s, xy, beyond_m=clear_m)
        shapely.prepare(road)
        out[m.side] |= shapely.contains_xy(road, places[m.side][:, 0], places[m.side][:, 1])
    return out


def side_band(m: Mouth, s: np.ndarray, xy: np.ndarray, width_m: float | None = None,
              beyond_m: float = 0.0) -> shapely.Geometry:
    """The ground on the mouth's side of the centreline near its junction, as far out as its side road reaches, and
    `beyond_m` further along the road at each end."""
    reach = float(cumulative(m.line)[-1]) + 60.0
    idx = np.flatnonzero(np.abs(np.asarray(s) - m.station_m) <= reach)
    if len(idx) < 2:
        idx = np.arange(len(s))
    w = width_m if width_m is not None else reach
    along = np.asarray(xy, float)[idx]
    if beyond_m > 0:
        ends = []
        for end, inner in ((along[0], along[1]), (along[-1], along[-2])):
            step = np.hypot(*(end - inner))
            ends.append(end + (end - inner) * (beyond_m / step if step > 0 else 0.0))
        along = np.vstack([ends[0], along, ends[1]])
    return shapely.LineString(along).buffer(w if m.side == "L" else -w, single_sided=True)


def mouth_area(m: Mouth, s: np.ndarray, xy: np.ndarray, half_l: np.ndarray, half_r: np.ndarray) -> shapely.Geometry:
    """What must stand clear of posts and columns in a mouth, as the validator checks it: the side road's corridor out to
    MOUTH_BAND_M beyond the road's edge."""
    near = np.abs(s - m.station_m) <= m.s1 - m.s0 + 30.0
    edge = float((half_l if m.side == "L" else half_r)[near].max())
    return m.corridor().intersection(side_band(m, s, xy, edge + MOUTH_BAND_M))


def side_road(m: Mouth, s: np.ndarray, xy: np.ndarray, beyond_m: float = 0.0) -> shapely.Geometry:
    """A side road's carriageway widened by `beyond_m` either side, kept to its own side of the mainline; and its
    stub's paved outline widened as much, whole: a stub is on its own side by construction, and on a bending road
    the side band can miss the far end of one that bends too. The `beyond_m` runs past the side road's cut end as well:
    a trunk just past it reached back onto the road, which validation refuses (21 Dec 2026, in production). And past
    the ends of the side band, which near the route's start or finish cut across a side road that leaves at an angle."""
    line = np.asarray(m.line, float)
    step = np.hypot(*(line[-1] - line[-2]))
    if beyond_m > 0 and step > 0:
        line = np.vstack([line, line[-1] + (line[-1] - line[-2]) * (beyond_m / step)])
    road = shapely.LineString(line).buffer(m.half_m + beyond_m, cap_style="flat")
    road = road.intersection(side_band(m, s, xy, beyond_m=beyond_m))
    if m.outline is None:
        return road
    return shapely.union(road, m.outline.buffer(beyond_m) if beyond_m > 0 else m.outline)


def zone(ms: list[Mouth], s: np.ndarray, xy: np.ndarray, beyond_m: float) -> shapely.Geometry | None:
    """The side roads' carriageways widened by `beyond_m` either side, each kept to its own side of the mainline,
    and their stubs (`side_road`): the ground to keep clear of trees, buildings or power-line supports. None with no
    mouths."""
    if not ms:
        return None
    return shapely.unary_union([side_road(m, s, xy, beyond_m) for m in ms])


def layout_intervals(ms: list[Mouth], s: np.ndarray, reverse: bool) -> list[tuple[float, float]]:
    """The mouths as (from, to) metres from a layout's start, in driving order, on either side."""
    s0, total = float(s[0]), float(s[-1] - s[0])
    spans = [(m.s0 - s0, m.s1 - s0) for m in ms]
    if reverse:
        spans = [(total - b, total - a) for a, b in spans]
    return sorted(spans)
