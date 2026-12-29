"""A directed road graph from OSM ways, and routing between waypoints on it.

Each waypoint is projected onto its nearest road segment and spliced into the
graph as a virtual node. That way the route starts and ends exactly where it
was asked to, not at the nearest OSM node, which can be 100+ m away on a
straight rural road.

**What a route may use** (`refusal`; the forestry tracks research's Q3 and Q5, 29 Nov 2026, and its phase 2). The
drivable classes; tracks (`highway=track`) graded 1 to 5 or not graded, unless `4wd_only=yes`; and public service roads
(`highway=service` with no `service=*` subtype, `overpass.public_service`; the maintainer's decision of 11 Dec 2026),
never a driveway, car park aisle, alley or drive-through. Any way whose first access key a car
obeys (`motorcar`, `motor_vehicle`, `vehicle`, `access`, as GraphHopper's car profile reads them) says `private` or
`no` is refused, a road as much as a track: no route runs up someone's farm track or driveway; except `no` on a forestry
road (`forestry_closed`: `access=forestry` with `motor_vehicle=no`, say), which is routed. `forestry`, `permit`,
`agricultural`, `permissive` and `destination` are routed, with a note in the preview (`pipeline.route_stage`). A
refused way stays in the graph, so a point with nothing a route may use within `MAX_SNAP_M`, but a refused way, is
told why, by name (`refusal_message`). Tracks and service roads cost `TRACK_FACTOR` times their length, so a route takes
one only where a point is on it, as the preview's router weights them (a fifth of the priority).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from mapcreator.job import MAX_SNAP_M
from mapcreator.providers.osm.overpass import RACEWAY, public_service

# A snapped waypoint this close to a node is on it.
ON_NODE_M = 1.0
# And one this close to a junction, on a road that meets others there, is at the junction: it's still on the crossing
# road's own seal, so a point that misses a road's middle by a metre or two isn't up the side street that ends there,
# to be driven into and back out of. (A two-lane road's half width, with room for a turning lane.)
AT_JUNCTION_M = 8.0
# A network of roads too big to be a piece cut off from the rest: about GraphHopper's own `prepare.min_network_size`, 200.
NETWORK_NODES = 200

# Mild preference for bigger roads, so a route between sparse waypoints follows
# the main road rather than a parallel residential street of equal length.
CLASS_FACTOR = {
    "motorway": 1.0, "trunk": 1.0, "primary": 1.0, "secondary": 1.0,
    "tertiary": 1.05, "unclassified": 1.1, "road": 1.2,
    "residential": 1.3, "living_street": 2.0,
}
LINK_FACTOR = 1.1
# A track or a service road costs this many times its length: GraphHopper's 0.2 priority for one
# (deploy/graphhopper/mapcreator_car.json).
TRACK_FACTOR = 5.0
CLASS_FACTOR["track"] = TRACK_FACTOR
CLASS_FACTOR["service"] = TRACK_FACTOR
# A raceway likewise: a road route never cuts through a circuit. A pit lane costs more again, or a lap whose points are
# all on the circuit would take the short way past the pits.
CLASS_FACTOR[RACEWAY] = TRACK_FACTOR
PIT_LANE_FACTOR = 4 * TRACK_FACTOR
# And where every point is on a raceway, anything else costs at least that too: the service roads across an infield would
# otherwise make a short cut.
OFF_RACEWAY_FACTOR = PIT_LANE_FACTOR
# `sport` values of a raceway no car races on.
NOT_CARS = frozenset({"horse_racing", "harness_racing", "horse", "equestrian", "greyhound_racing", "dog_racing",
                      "camel_racing", "cycling", "bmx", "running", "athletics", "rc_car", "model_car", "slot_car",
                      "skating", "ice_skating"})

# Who may drive a way: the first of these keys that's tagged decides, as GraphHopper's car profile reads them
# (`OSMRoadAccessParser.toOSMRestrictions(CAR)`).
ACCESS_KEYS = ("motorcar", "motor_vehicle", "vehicle", "access")
REFUSED_ACCESS = frozenset({"private", "no"})
# Track grades a route may use, besides none at all: grade4 and grade5, the soft tracks, since the forestry research's
# phase 2 (they're dirt, `core.section`). Australia's grade6 to grade8 aren't (Tasmania has none).
ROUTABLE_GRADES = frozenset({"grade1", "grade2", "grade3", "grade4", "grade5"})


# What `refusal_message` calls a service road with a subtype.
SERVICE_LABELS = {"driveway": "driveway", "parking_aisle": "car park aisle", "alley": "lane",
                  "drive-through": "drive-through", "emergency_access": "emergency access road"}


class RouteError(ValueError):
    """A route that can't be built as drawn. The message is written for the person who drew it. `kind` names the
    refusal for the web page (`service.refusals`), `point` is the waypoint it's about (0-based), and `xy` the spot in
    the region's metres where there's one better than a point; the route stage adds `lon`/`lat` from either."""

    def __init__(self, message: str, *, kind: str | None = None, point: int | None = None,
                 xy: tuple[float, float] | None = None, along_m: float | None = None):
        super().__init__(message)
        self.kind, self.point, self.along_m = kind, point, along_m
        self.xy = None if xy is None else (float(xy[0]), float(xy[1]))
        self.lon: float | None = None
        self.lat: float | None = None


@dataclass
class RoadGraph:
    xy: np.ndarray  # (n, 2) node coordinates in the region's projected CRS
    osm_node: np.ndarray  # (n,) OSM node ids
    seg_a: np.ndarray  # (m,) node index
    seg_b: np.ndarray  # (m,) node index
    seg_way: np.ndarray  # (m,) index into `ways`
    seg_fwd: np.ndarray  # (m,) bool: a -> b allowed
    seg_rev: np.ndarray  # (m,) bool: b -> a allowed
    ways: list[dict] = field(default_factory=list)  # {"id": osm id, "tags": {...}}
    refused: list[str | None] = field(default_factory=list)  # per way: why a route can't use it (`refusal`), or None


@dataclass
class Route:
    xy: np.ndarray  # (k, 2) polyline
    seg_way: np.ndarray  # (k-1,) way index for each polyline segment
    ways: list[dict]
    retraced_m: float  # length of road driven more than once

    def on(self, g: RoadGraph) -> Route:
        """The same route with its ways indexed into another graph's (`g.ways`), which must hold every way it uses.
        The route stage finds a route on the roads and tracks, then reads it against the roads and only the tracks it
        uses (`pipeline.route_stage`), so a track leaving it is a driveway's mouth, not a junction."""
        index_of = {w["id"]: i for i, w in enumerate(g.ways)}
        seg_way = np.array([index_of[self.ways[int(w)]["id"]] for w in self.seg_way], dtype=np.int64)
        return Route(xy=self.xy, seg_way=seg_way, ways=g.ways, retraced_m=self.retraced_m)


def _direction(tags: dict) -> tuple[bool, bool]:
    oneway = tags.get("oneway", "")
    if oneway in ("yes", "true", "1"):
        return True, False
    if oneway == "-1":
        return False, True
    if oneway == "no":
        return True, True
    if tags.get("junction") in ("roundabout", "circular") or tags.get("highway") == "motorway":
        return True, False
    return True, True


def one_way(tags: dict) -> bool:
    """Whether a way may be driven in one direction only."""
    return not all(_direction(tags))


def access_value(tags: dict) -> tuple[str, str] | None:
    """The first of `ACCESS_KEYS` that's tagged, and its value (lower case), or None."""
    for key in ACCESS_KEYS:
        value = str(tags.get(key) or "").strip().lower()
        if value:
            return key, value
    return None


def forestry_closed(tags: dict) -> bool:
    """A forestry road closed to other motor vehicles: the first access key a car obeys says `no` (and nothing else),
    and one of `ACCESS_KEYS` says `forestry`, as in `access=forestry` with `motor_vehicle=no` (2.6 km of Blackfish Road,
    Rally Tasmania's power stage). The maintainer's decision of 30 Nov 2026: route these as forestry roads, with the
    same note. `private` is still refused, and so is `no` with no forestry tag."""
    found = access_value(tags)
    if found is None or any(v.strip() != "no" for v in found[1].split(";")):
        return False
    return any("forestry" in (v.strip() for v in str(tags.get(k) or "").lower().split(";")) for k in ACCESS_KEYS)


# A pit lane's names in OpenStreetMap: in English everywhere, in German in Germany, Austria and Switzerland, and in French.
PIT_LANE_NAME = re.compile(r"\bpit(s|lane)?\b|\bboxen(gasse|stra(ß|ss)e)\b|\bvoie des stands\b", re.IGNORECASE)


def is_pit_lane(tags: dict) -> bool:
    """Whether a way is a circuit's pit lane, by its name or tags: OpenStreetMap has no settled tag for one."""
    if tags.get("highway") not in (RACEWAY, "service"):
        return False
    return (PIT_LANE_NAME.search(str(tags.get("name") or "")) is not None
            or str(tags.get("raceway") or tags.get("service") or "").lower() in ("pit_lane", "pitlane", "pit"))


def refusal(tags: dict, *, tracks: bool = True) -> str | None:
    """Why a route can't use a way with these tags, or None if it can (module notes):

    - "private": its first access key says `private` or `no` (every part of a value like `private;no`);
    - "service": a service road with a `service=*` subtype (a driveway, a car park's aisle, an alley, a drive-through);
    - "grade": a track graded anything but 1 to 5;
    - "4wd": a track tagged `4wd_only=yes`;
    - "no_grades": a track, when the data doesn't say how firm it is (`tracks` False: an index from before layout 5).

    A forestry road closed to other motor vehicles (`forestry_closed`) isn't refused. Nor is a raceway, whoever may
    enter it: a circuit is private ground by nature, and is built as a circuit. Only one no car races on is, "not_cars".
    """
    if tags.get("highway") == RACEWAY:
        sports = {v.strip().lower() for v in str(tags.get("sport") or "").split(";")} - {""}
        return "not_cars" if (sports and sports <= NOT_CARS) or tags.get("area") == "yes" else None
    found = access_value(tags)
    if (found is not None and all(v.strip() in REFUSED_ACCESS for v in found[1].split(";"))
            and not forestry_closed(tags)):
        return "private"
    if tags.get("highway") == "service":
        return None if public_service(tags) else "service"
    if tags.get("highway") != "track":
        return None
    if not tracks:
        return "no_grades"
    grade = str(tags.get("tracktype") or "").strip().lower()
    if grade and grade not in ROUTABLE_GRADES:
        return "grade"
    if str(tags.get("4wd_only") or "").strip().lower() == "yes":
        return "4wd"
    return None


# `refusal`'s reasons as `RouteError.kind`s; anything else (an index without track grades) is "track_unroutable".
REFUSAL_KINDS = {"private": "private_road", "service": "service_road", "grade": "rough_track", "4wd": "four_wd_track"}


def refusal_message(point: int, tags: dict, reason: str) -> str:
    """What to tell the person when point `point` (0-based) is on a way a route can't use (`refusal`) and nothing a
    route may use is in reach."""
    n = point + 1
    what = {"track": "track", "service": "service road"}.get(tags.get("highway"), "road")
    name = f" ({tags['name']})" if tags.get("name") else ""
    if reason == "private":
        key, value = access_value(tags)
        return (f"Point {n} is on a private {what}{name}, tagged {key}={value}. Private roads and tracks can't be "
                "built: move the point onto a public road or track.")
    if reason == "service":
        value = str(tags.get("service") or "").strip()
        label = SERVICE_LABELS.get(value.lower(), "service road")
        return (f"Point {n} is on a {label}{name}, tagged service={value}. Driveways, car parks and lanes can't be "
                "built: move the point onto a road or track.")
    if reason == "grade":
        return (f"Point {n} is on a track{name} tagged tracktype={tags.get('tracktype')}, which can't be built: tracks "
                "graded 1 to 5 can. Move the point onto a road or a firmer track.")
    if reason == "4wd":
        return (f"Point {n} is on a four-wheel-drive track{name}, tagged 4wd_only=yes. These can't be built yet: move "
                "the point onto a road or another track.")
    if reason == "not_cars":
        return (f"Point {n} is on a course{name} that isn't for cars (sport={tags.get('sport') or 'unknown'}): move "
                "the point onto a road or a motor racing circuit.")
    return (f"Point {n} is on a track{name}, and this server's map data can't route tracks yet (its OpenStreetMap "
            "index needs rebuilding): move the point onto a road.")


def _factor(tags: dict) -> float:
    hw = tags.get("highway", "")
    if hw.endswith("_link"):
        return LINK_FACTOR
    if is_pit_lane(tags):
        return PIT_LANE_FACTOR
    return CLASS_FACTOR.get(hw, 1.5)


def build(osm: dict, to_xy: Transformer, *, tracks: bool = True) -> RoadGraph:
    """The graph of every way in `osm` (Overpass-style JSON), each with why a route can't use it (`refusal`). `tracks`
    False refuses every track: the data doesn't say how firm they are (an OSM index from before layout 5)."""
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in osm["elements"] if e["type"] == "node"}
    ways = [e for e in osm["elements"] if e["type"] == "way"]
    if not ways:
        raise RouteError("no drivable roads in the area", kind="no_roads")

    ids = np.fromiter(nodes.keys(), dtype=np.int64)
    lonlat = np.array(list(nodes.values()), dtype=float)
    x, y = to_xy.transform(lonlat[:, 0], lonlat[:, 1])
    index = {nid: i for i, nid in enumerate(ids.tolist())}

    a, b, w, fwd, rev = [], [], [], [], []
    way_list = []
    for way in ways:
        refs = [index[r] for r in way["nodes"] if r in index]
        if len(refs) < 2:
            continue
        tags = way.get("tags", {})
        f, r = _direction(tags)
        wi = len(way_list)
        way_list.append({"id": way["id"], "tags": tags})
        a.extend(refs[:-1])
        b.extend(refs[1:])
        w.extend([wi] * (len(refs) - 1))
        fwd.extend([f] * (len(refs) - 1))
        rev.extend([r] * (len(refs) - 1))

    return RoadGraph(
        xy=np.column_stack([x, y]),
        osm_node=ids,
        seg_a=np.asarray(a, dtype=np.int64),
        seg_b=np.asarray(b, dtype=np.int64),
        seg_way=np.asarray(w, dtype=np.int64),
        seg_fwd=np.asarray(fwd, dtype=bool),
        seg_rev=np.asarray(rev, dtype=bool),
        ways=way_list,
        refused=[refusal(w["tags"], tracks=tracks) for w in way_list],
    )


def _nearest_segment(g: RoadGraph, p: np.ndarray,
                     among: np.ndarray | None = None) -> tuple[int, float, np.ndarray, float]:
    """Index of the nearest segment (of those `among` marks, one bool per segment), the parameter t along it, the
    projected point, and the distance; -1 and an infinite distance when `among` marks none."""
    pa = g.xy[g.seg_a]
    pb = g.xy[g.seg_b]
    d = pb - pa
    len2 = np.maximum((d * d).sum(axis=1), 1e-12)
    t = np.clip(((p - pa) * d).sum(axis=1) / len2, 0.0, 1.0)
    proj = pa + d * t[:, None]
    dist = np.hypot(*(proj - p).T)
    if among is not None:
        if not among.any():
            return -1, 0.0, p, float("inf")
        dist = np.where(among, dist, np.inf)
    i = int(np.argmin(dist))
    return i, float(t[i]), proj[i], float(dist[i])


def _junctions(g: RoadGraph, ok: np.ndarray) -> np.ndarray:
    """Per node: whether three or more pieces of road a route may use meet there (`ok`, per segment)."""
    ends = np.concatenate([g.seg_a[ok], g.seg_b[ok]])
    return np.bincount(ends, minlength=len(g.xy)) >= 3


def _node_at(g: RoadGraph, k: int, p: np.ndarray, junction: np.ndarray | None) -> int | None:
    """The node a waypoint snapped to `p` on segment `k` stands on, or None: an end of the segment within
    ON_NODE_M, else the nearest junction of the same way within AT_JUNCTION_M. With no `junction` only the first counts,
    as on a racing circuit, whose points give the start line's place."""
    ends = np.array([g.seg_a[k], g.seg_b[k]])
    far = np.hypot(*(g.xy[ends] - p).T)
    if far.min() < ON_NODE_M:
        return int(ends[np.argmin(far)])
    if junction is None or g.ways[g.seg_way[k]]["tags"].get("highway") == RACEWAY:
        return None
    of_way = g.seg_way == g.seg_way[k]
    near = np.unique(np.concatenate([g.seg_a[of_way], g.seg_b[of_way]]))
    near = near[junction[near]]
    if not len(near):
        return None
    far = np.hypot(*(g.xy[near] - p).T)
    return int(near[np.argmin(far)]) if far.min() < AT_JUNCTION_M else None


def usable(g: RoadGraph) -> np.ndarray:
    """Per segment: whether a route may use its way (`RoadGraph.refused`)."""
    if not g.refused:
        return np.ones(len(g.seg_a), dtype=bool)
    ok = np.array([r is None for r in g.refused], dtype=bool)
    return ok[g.seg_way]


def route(g: RoadGraph, waypoints_xy: np.ndarray, *, max_snap_m: float = MAX_SNAP_M) -> Route:
    """Shortest class-weighted route through the waypoints in order, respecting one-way rules, on the ways a route may
    use (`refusal`). A waypoint with none of those within `max_snap_m` raises: by name when a refused way is in reach
    (`refusal_message`), else with the distance to the nearest usable one.

    Where no road joins two of them, one is likely on a piece of street that private or one-way roads cut off from every
    other. The map page's router (GraphHopper) puts no point on such a piece, so the points go where it had them: on the
    nearest road of the one network that joins most of the rest (`_joined`)."""
    points, ok = np.asarray(waypoints_xy, dtype=float), usable(g)
    try:
        return _route(g, points, ok, ok, max_snap_m)
    except RouteError as e:
        if e.kind != "no_connection":
            raise
        joined, at = _joined(g, ok), [_nearest_segment(g, p, ok)[0] for p in points]
        if not joined.any() or joined[at].all() or any(g.ways[g.seg_way[k]]["tags"].get("highway") == RACEWAY for k in at):
            raise  # a racing circuit's points stay on it
        try:
            return _route(g, points, ok, joined, max_snap_m)
        except RouteError:
            raise e from None


def _joined(g: RoadGraph, ok: np.ndarray) -> np.ndarray:
    """Per segment: whether it's in the largest part of the roads a route may use (`ok`) where every place can be driven
    to from every other: none, where even that has fewer than NETWORK_NODES."""
    n = len(g.xy)
    fwd, rev = ok & g.seg_fwd, ok & g.seg_rev
    u = np.concatenate([g.seg_a[fwd], g.seg_b[rev]])
    v = np.concatenate([g.seg_b[fwd], g.seg_a[rev]])
    _, part = connected_components(coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)), directed=True, connection="strong")
    size = np.bincount(part)
    if size.max() < NETWORK_NODES:
        return np.zeros(len(ok), dtype=bool)
    largest = part == size.argmax()
    return ok & largest[g.seg_a] & largest[g.seg_b]


def _route(g: RoadGraph, waypoints_xy: np.ndarray, ok: np.ndarray, near: np.ndarray, max_snap_m: float) -> Route:
    """`route`, on the segments `ok` marks, with each waypoint on the nearest of those `near` marks."""
    n = len(g.xy)
    seg_len = np.hypot(*(g.xy[g.seg_b] - g.xy[g.seg_a]).T)
    factor = np.array([_factor(g.ways[wi]["tags"]) for wi in g.seg_way])
    snapped = [_nearest_segment(g, p, near) for p in waypoints_xy]
    raceway = np.array([g.ways[wi]["tags"].get("highway") == RACEWAY for wi in g.seg_way], dtype=bool)
    if all(raceway[k] and dist <= max_snap_m for k, _, _, dist in snapped):
        factor = np.where(raceway, factor, np.maximum(factor, OFF_RACEWAY_FACTOR))
    cost = seg_len * factor

    src, dst, wt, way_of = [], [], [], []

    def add(u: int, v: int, c: float, wi: int) -> None:
        src.append(u)
        dst.append(v)
        wt.append(max(c, 1e-6))
        way_of.append(wi)

    for k in range(len(g.seg_a)):
        if not ok[k]:
            continue
        u, v, wi = int(g.seg_a[k]), int(g.seg_b[k]), int(g.seg_way[k])
        if g.seg_fwd[k]:
            add(u, v, cost[k], wi)
        if g.seg_rev[k]:
            add(v, u, cost[k], wi)

    # Splice each waypoint in as a virtual node on its nearest segment.
    junction = _junctions(g, ok)
    xy = [g.xy]
    virtual = []
    on_segment: dict[int, list[tuple[float, int]]] = {}
    for j, p in enumerate(waypoints_xy):
        k, t, proj, dist = snapped[j]
        if dist > max_snap_m:
            kr, _, _, dist_r = _nearest_segment(g, p, ~ok)
            if dist_r <= max_snap_m:
                wr = int(g.seg_way[kr])
                raise RouteError(refusal_message(j, g.ways[wr]["tags"], g.refused[wr]),
                                 kind=REFUSAL_KINDS.get(g.refused[wr], "track_unroutable"), point=j)
            if not np.isfinite(dist):
                raise RouteError("no drivable roads in the area", kind="no_roads")
            raise RouteError(f"waypoint {j + 1} is {dist:.0f} m from the nearest drivable road",
                             kind="far_from_road", point=j)
        vi = n + j
        virtual.append(vi)
        # A waypoint that lands on a node is that node, whichever of the segments meeting there was nearest first:
        # join it both ways, or a one-way slip road listed first at a junction would force the route down the slip (or
        # find none at all).
        # The route's own ends stay where they were put: up a side street, it starts or ends there.
        at = _node_at(g, k, proj, junction if 0 < j < len(waypoints_xy) - 1 else None)
        if at is not None:
            xy.append(g.xy[at][None, :])
            add(at, vi, 0.0, int(g.seg_way[k]))
            add(vi, at, 0.0, int(g.seg_way[k]))
            continue
        on_segment.setdefault(k, []).append((t, vi))
        xy.append(proj[None, :])
        u, v, wi = int(g.seg_a[k]), int(g.seg_b[k]), int(g.seg_way[k])
        cu, cv = cost[k] * t, cost[k] * (1 - t)
        if g.seg_fwd[k]:
            add(u, vi, cu, wi)
            add(vi, v, cv, wi)
        if g.seg_rev[k]:
            add(v, vi, cv, wi)
            add(vi, u, cu, wi)
    # Waypoints sharing a segment connect directly, or the route would overshoot and come back.
    for k, members in on_segment.items():
        members.sort()
        wi = int(g.seg_way[k])
        for (t0, v0), (t1, v1) in zip(members, members[1:]):
            c = cost[k] * (t1 - t0)
            if g.seg_fwd[k]:
                add(v0, v1, c, wi)
            if g.seg_rev[k]:
                add(v1, v0, c, wi)

    all_xy = np.vstack(xy)
    size = len(all_xy)
    # Keep the cheapest edge per (u, v) pair and remember which way it belongs to.
    best: dict[tuple[int, int], tuple[float, int]] = {}
    for u, v, c, wi in zip(src, dst, wt, way_of):
        if (u, v) not in best or c < best[(u, v)][0]:
            best[(u, v)] = (c, wi)
    keys = list(best.keys())
    mat = coo_matrix(
        ([best[k][0] for k in keys], ([k[0] for k in keys], [k[1] for k in keys])), shape=(size, size)
    ).tocsr()

    path: list[int] = []
    for leg, (s, t) in enumerate(zip(virtual, virtual[1:])):
        dist, pred = dijkstra(mat, directed=True, indices=s, return_predecessors=True)
        if not np.isfinite(dist[t]):
            raise RouteError(f"no drivable connection from waypoint {leg + 1} to {leg + 2}", kind="no_connection",
                             point=leg + 1)
        leg_nodes = [t]
        while leg_nodes[-1] != s:
            leg_nodes.append(int(pred[leg_nodes[-1]]))
        leg_nodes.reverse()
        path.extend(leg_nodes if not path else leg_nodes[1:])

    seg_way = np.array([best[(u, v)][1] for u, v in zip(path, path[1:])], dtype=np.int64)
    # Drop zero-length hops (a waypoint exactly on a node joins via a 0 m virtual edge).
    pts = all_xy[path]
    nonzero = np.hypot(*np.diff(pts, axis=0).T) > 1e-6
    line = np.vstack([pts[:1], pts[1:][nonzero]])
    seg_way = seg_way[nonzero]

    # Road driven more than once (Street2Sim refuses these; we report it).
    seen: dict[tuple[int, int], int] = {}
    retraced = 0.0
    for u, v in zip(path, path[1:]):
        key = (min(u, v), max(u, v))
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            retraced += float(np.hypot(*(all_xy[v] - all_xy[u])))

    return Route(xy=line, seg_way=seg_way, ways=g.ways, retraced_m=retraced)
