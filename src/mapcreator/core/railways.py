"""Railway lines beside the route, and the level crossings where one meets a road at grade.

A railway over the route on a bridge, or under the route's own bridge, is `core.rail_and_paths`'s. This draws the rest: the
line itself, out to the edge of the ground, and what a road that crosses it has.

**Which lines** (`find`, the route stage; `01_route/railways.json`): OSM's railway ways within the ground's reach whose
rails are there. `railway=disused` has its rails; `railway=abandoned` has lost them, so it's never drawn, nor is a line in a
tunnel. Tram tracks where the data has them. Two ways that meet end to end are one line (`chains`), so its height
runs on between them.

**The line** (`Track`, the mesh stage): a ballast bed with sleepers and two rails at the mapped gauge (`gauge`; else
the state's own, `state_gauge`). The bed follows the ground smoothed along it, never under the ground and never more than
MAX_FILL_M above it. Sleepers are concrete under an electrified standard or broad gauge line, else timber, and a disused
line's are old and grassy, its rails rusted: estimates, as OSM doesn't say. Visual only: a car that leaves the road drives
on the ground under it.

**Where it meets a road** (a node the two share: a level crossing, on the route or a side road's stub): the rails run on
across the road FLUSH_M above its surface, following it, each with the dark gap a wheel's flange runs in. The road itself is
unchanged, so there's no step, the AI line is whole, and nothing catches a wheel. A rail is thinner than a pixel from a
few car lengths off, and broke into flickering dashes as a strip of its own width. So it's painted on a wider strip that is
clear at its sides (`textures.rail_flush`), and fades evenly with distance instead. Beside the road the bed comes
down to the road's height over EASE_M, fills the verge, and runs in under the road's edge (TUCK_M), whatever the angle. A line over or under a road it shares no node with stops short of it. A tram track
lies in the road wherever it runs along one.

**What stands at the route's crossings** (`plan`, `furnish`). The control comes from, in order: the state's own record of
the crossing (`Region.level_crossings`: theLIST's in Tasmania, Transport for NSW's, Main Roads' in WA), then OSM's tags on the crossing's
node (`control_of`). Where it's known:
- **STOP or GIVE WAY**: the sign under a RAILWAY CROSSING crossbuck, on the left of each approach at its holding line,
  HOLD_M (3.5 m) from the nearest rail. Where a source says only that there are no signals, GIVE WAY is drawn, the
  least a public crossing may have, and the record says it's `estimated`.
- **Flashing lights**: a mast with the crossbuck, two red lamps to each side and STOP ON RED SIGNAL, its middle HOLD_M
  from the nearest rail, 2 m from the road's edge (3.5 m over 60 km/h). The lamps are off.
- **Booms**: the same with a half boom, up: there are no trains.
- The holding line across the approach's own half of a sealed road: unbroken at a STOP or a signal (STOP_BACK_M
  before the mast), broken at a GIVE WAY, LINE_M wide.
- A warning sign on each approach, at a distance by its speed limit (`warning_distance`).
- **Not known**: the crossbuck alone, which every public crossing has. A disused line's crossing and a tram's have
  none of these.
Nothing else stands beside the road between the two holding lines (`Plan.masks`): no guide post, guard rail or light.

**Sources for the sizes.** AS 1742.7 isn't free to read, so the figures come from public documents that apply it. ARTC's
ESC-03-01 (level crossing equipment): masts 3.5 m from the nearest rail and 2.0 or 3.5 m from the road's edge, lamps at
2.59 m, 760 mm apart, booms 850-1000 mm up when down, to the middle of the road, with red and white stripes. ARTC's
ESD-03-01: the stop line at least 3 m before the signal. Transport for NSW's sign register: R6-24n's blades, 1350 by
178 mm, and R6-25, 1350 by 900 mm, which gives the blades' angle. VicRoads' supplement to AS 1742.7: lines 600 mm wide,
unbroken at a stop and broken at a give way. Main Roads WA's policy: the warning distances. The rest are estimates.
No standard's artwork is copied: the faces are drawn here from what they say and show.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from mapcreator.core import american_signs, european_signs, signals, signs
from mapcreator.core.centreline import cumulative
from mapcreator.core.scene import MAX_VERTICES, LocalFrame, Material, Mesh

FORMAT_VERSION = 1
FILE = "railways.json"

# -- controls ---------------------------------------------------------------------------------------------------------
STOP, GIVE_WAY, LIGHTS, BOOMS = "stop", "give_way", "lights", "booms"
PASSIVE = "passive"  # no signals, and the source doesn't say which sign
UNKNOWN = "unknown"
ACTIVE = (LIGHTS, BOOMS)
RECORD_M = 40.0  # a state's record this near a crossing is that crossing

# -- which lines ------------------------------------------------------------------------------------------------------
IN_USE = ("rail", "light_rail", "narrow_gauge")
TRAM = "tram"
DISUSED = "disused"
DRAWN = (*IN_USE, TRAM, DISUSED)
REACH_M = 700.0  # `reach.TERRAIN_M`: the ground ends there
JOIN_DEG = 40.0  # two ways that meet end to end at less than this are one line
GROUP_M = 30.0  # crossings this near each other along the route are one (a double line's two tracks)
# By state, or by country outside Australia; else standard gauge.
STATE_GAUGE_M = {"Tasmania": 1.067, "Queensland": 1.067, "Victoria": 1.6, "New Zealand": 1.067}
STANDARD_GAUGE_M = 1.435

# -- the line ---------------------------------------------------------------------------------------------------------
STEP_M = 4.0
FINE_STEP_M = 0.2  # near a road and on it
FINE_REACH_M = 30.0
BED_TOP_M = 3.0
BED_BASE_M = 4.4
BED_LIFT_M = 0.25  # the bed's top above the smoothed ground
BED_MIN_M = 0.03  # and never less than this above the ground under it
UNDER_ROAD_M = 4.0  # a road this far above the ground is a bridge over the line (`rail_and_paths.UNDER_GAP_M`)
MAX_FILL_M = 1.2  # nor more than this above the lowest ground under it
SMOOTH_M = 15.0
ROUND_M = 5.0
MAX_CROSSFALL_M = 1.6  # ground that falls more than this across the bed isn't its own: the line is left out there
RAIL_W = 0.07
RAIL_H = 0.15
RAIL_MIN_M = 0.012  # a rail beside a road stands at least this far out of its bed
BED_NEAR_M = 0.008  # the bed's least height above the ground right beside a road: with RAIL_MIN_M, the rails' FLUSH_M
BED_COLUMNS = 7  # points across the bed's top
TUCK_M = 0.06  # where the bed runs in under a road's edge, it ends this far below its surface
TUCK_GRADE = 0.045  # and goes down to that by this much a metre: the bed's own edge then follows the road's closely
TUCK_MAX_M = 15.0
EASE_M = 25.0  # beside a road the rails ease from its height to the line's own over this
EASE_FLAT_M = 3.0
GENTLE_M = 4.0  # beside a road, a bank the rails must climb is rounded over this either way
GENTLE_WITHIN_M = 30.0
TREE_CLEAR_M = 1.8  # no tree this near the bed: 4 m from the track's middle (estimate)
BESIDE_ROAD_M = 60.0  # a line inside a road's verge is drawn only this near a crossing: elsewhere the map is a little out
FLUSH_M = 0.02  # the rails' tops above the road, as the painted zebras are (`signs.ZEBRA_LIFT_M`)
GROOVE_W = 0.065
FLUSH_W = 0.6  # the strip a rail and its groove are drawn on across a road, clear at both sides
CHUNK_M = 250.0  # a mesh holds what's in a square of this size, so the game draws only what's in view
# A line is worked out at closer stations than it needs. One is dropped where the strip without it stays this near its
# place in plan (a third of that in height): 1 cm by the route, and half a pixel's width further off.
LOOSE_M = (0.01, 0.15)
LOOSE_PER_M = 0.0005  # by the distance from the route
RAILS_M = 250.0  # rails further than this from the route are a quarter of a pixel wide: only their bed is drawn
SLEEPER_M = 0.65
SLEEPERS = 4  # in one repeat of the sleepers' texture

# -- the crossing -----------------------------------------------------------------------------------------------------
HOLD_M = 3.5
STOP_BACK_M = 3.0
LINE_M = 0.6
DASH_M = 0.6  # a give way line's dashes and gaps (estimate)
LINE_LIFT_M = 0.018
MAST_OUT_M = ((60.0, 2.0), (math.inf, 3.5))  # by the speed limit
SIGN_OUT_M = 1.5
MAST_D = 0.14
MAST_TOP_M = 3.95
LAMP_H = 2.59
LAMP_APART_M = 0.76
LAMP_D = 0.305
TARGET_D = 0.61  # the black board behind each lamp (estimate)
BLADE = (1.35, 0.178)
BLADE_DEG = 34.0
BOOM_PIVOT_M = 0.93
BOOM_MAX_M = 6.0
BOOM_W = 0.09
BOOM_STRIPE_M = 0.5
BOOM_LEAN_DEG = 4.0
WARNING_M = ((50.0, 70.0), (60.0, 91.0), (70.0, 115.0), (80.0, 142.0), (90.0, 172.0), (math.inf, 205.0))
DEFAULT_LIMIT = 80.0
MAX_SHIFT_M = 15.0
SEARCH_M = 80.0  # how far up the road a holding line may be from the crossing's middle: a sharp skew's is far
HOLD_CLEAR_M = 10.0
MASK_BEYOND_M = 2.0
END_CLEAR_M = signals.END_CLEAR_M

# -- materials --------------------------------------------------------------------------------------------------------
BED = "ballast"
RAIL = "rail"
RUST = "rail_rust"
FLUSH, FLUSH_OLD = "rail_flush", "rail_flush_old"
SLEEPER_KINDS = {"timber": "track_timber", "concrete": "track_concrete", "old": "track_old"}
MATERIAL, RETRO_MATERIAL, PAINT_MATERIAL = "crossing", "crossing_retro", "crossing_paint"
TEXTURE = "level_crossing"
PREFIX = "XING"
TRACK_PREFIX = "RAILWAY"
GRASS_FREE = (BED, RUST, *SLEEPER_KINDS.values())  # no grass stands up through these
ATTRIBUTION_NOTE = (
    "The railway lines follow OpenStreetMap. Their sleepers, ballast and heights are estimated, and so is where each sign "
    "and signal stands at a level crossing.")
ESTIMATED_NOTE = ("Some level crossings are known only to have no signals: the GIVE WAY signs drawn there are an "
                  "estimate, and the real sign may be a STOP sign.")


# =====================================================================================================================
# What's there: the route stage
# =====================================================================================================================

def state_gauge(state: str) -> float:
    return STATE_GAUGE_M.get(state, STANDARD_GAUGE_M)


def gauge_m(tags: dict, default: float) -> float:
    """The gauge in metres from `gauge` (millimetres; the widest of several, a dual gauge line's outer rails)."""
    out = []
    for part in str(tags.get("gauge") or "").split(";"):
        try:
            out.append(float(part) / 1000.0)
        except ValueError:
            continue
    out = [g for g in out if 0.5 <= g <= 2.0]
    return max(out) if out else default


def _yes(value) -> bool:
    return str(value or "no").strip().lower() not in ("no", "")


def drawn_kind(tags: dict) -> str | None:
    """A way's `railway` value where this draws it, else None: a path along an old line, one whose rails are gone,
    or one in a tunnel."""
    kind = tags.get("railway")
    if kind not in DRAWN or tags.get("highway") or _yes(tags.get("tunnel")) or tags.get("location") == "underground":
        return None
    return kind


def control_of(tags: dict) -> str:
    """What controls a crossing, from its OSM node's tags."""
    barrier = str(tags.get("crossing:barrier") or "").lower()
    if barrier in ("yes", "half", "full", "double_half"):
        return BOOMS
    if _yes(tags.get("crossing:light")):
        return LIGHTS
    sign = signs.sign_kind(tags)
    if sign is not None:
        return sign
    if tags.get("crossing") == "uncontrolled" or barrier == "no" or str(tags.get("crossing:light")).lower() == "no":
        return PASSIVE
    return UNKNOWN


def settle_control(record: str | None, tagged: str) -> tuple[str, str | None, bool]:
    """(control, whose word it is, whether the sign is a guess) from the state's record and OSM's tags. OSM adds what a
    record leaves out: that a crossing with signals has booms, or which sign one without them has."""
    if record is None:
        control, source = tagged, None if tagged == UNKNOWN else "osm"
    elif (record, tagged) in ((LIGHTS, BOOMS), (PASSIVE, STOP), (PASSIVE, GIVE_WAY)):
        control, source = tagged, "record and osm"
    else:
        control, source = record, "record"
    return (GIVE_WAY, source, True) if control == PASSIVE else (control, source, False)


def find(ways: dict, road_nodes: dict[int, tuple[float, float]], route_xy: np.ndarray, route_nodes: Sequence[int], *,
         node_tags: dict[int, dict] | None = None, unresolved: Sequence[dict] = (), records: Sequence[dict] = (),
         default_gauge: float = STANDARD_GAUGE_M, reach_m: float = REACH_M) -> dict:
    """railways.json's content (docs/ac-format.md). `ways`: the railway ways by id (`rail_and_paths.LineWay`).
    `road_nodes`: every road's nodes, by OSM id, with their places; `route_nodes` its ways' own. `unresolved`:
    `crossing_lines.json`'s crossings at the route's own level with no shared node, which are level crossings where a
    state's record says so. `records`: the state's
    crossings, `{"xy", "control"}`."""
    route_xy = np.asarray(route_xy, float)
    route = shapely.LineString(route_xy)
    near = route.simplify(5.0).buffer(reach_m + 5.0)
    node_tags = node_tags or {}
    on_route = set(route_nodes)
    kinds = {wid: k for wid, w in ways.items() if (k := drawn_kind(w.tags)) is not None and len(w.xy) >= 2}
    lines, meets = [], []
    recorded = [(np.asarray(r["xy"], float), r["control"]) for r in records]

    def record_at(p) -> str | None:
        best = min(((float(np.hypot(*(q - p))), c) for q, c in recorded), default=None)
        return best[1] if best is not None and best[0] <= RECORD_M else None

    for chain in chains({wid: ways[wid] for wid in kinds}):
        pieces = []
        for wid, backwards in chain:
            w = ways[wid]
            xy = w.xy[::-1] if backwards else w.xy
            pieces.append({"way_id": int(wid), "railway": kinds[wid], "gauge_m": round(gauge_m(w.tags, default_gauge), 3),
                           "bridge": _yes(w.tags.get("bridge")), "electrified": _yes(w.tags.get("electrified")),
                           "name": w.tags.get("name"), "xy": np.round(xy, 2).tolist()})
        line = shapely.LineString(np.vstack([p["xy"] for p in pieces]))
        if line.length > 0 and near.intersects(line):
            lines.append(pieces)
    drawn = {p["way_id"] for pieces in lines for p in pieces}
    for wid in sorted(drawn):
        w = ways[wid]
        for n, p in zip(w.nodes, w.xy):
            if n in road_nodes and not _yes(w.tags.get("bridge")):
                meets.append({"node": int(n), "way_id": int(wid), "xy": np.round(p, 2).tolist(), 
                              "route": n in on_route and route.distance(shapely.Point(p)) < 1.0})
    for c in unresolved:  # no node shared, neither on a bridge: a crossing if the state lists one there
        if c["way_id"] in drawn and record_at(np.asarray(c["xy"], float)) is not None:
            meets.append({"node": None, "way_id": c["way_id"], "xy": c["xy"], "route": True})
    found = []
    for m in meets:
        if not m["route"] or kinds[m["way_id"]] == TRAM:
            continue
        p = np.asarray(m["xy"], float)
        at = float(route.project(shapely.Point(p)))  # the first time, on a route that comes by twice
        found.append({"at_m": at, "xy": m["xy"], "node": m["node"], "way_id": m["way_id"],
                      "disused": kinds[m["way_id"]] == DISUSED, "name": ways[m["way_id"]].tags.get("name")})
    crossings: list[dict] = []
    for f in sorted(found, key=lambda f: f["at_m"]):
        if crossings and f["at_m"] - crossings[-1]["tracks"][-1]["at_m"] <= GROUP_M:
            crossings[-1]["tracks"].append(f)
        else:
            crossings.append({"tracks": [f]})
    for k, c in enumerate(crossings):
        live = [t for t in c["tracks"] if not t["disused"]]
        of = live or c["tracks"]
        mid = np.mean([t["xy"] for t in of], axis=0)
        tagged = [control_of(node_tags.get(t["node"]) or {}) for t in of]
        order = (BOOMS, LIGHTS, STOP, GIVE_WAY, PASSIVE, UNKNOWN)
        control, source, guess = settle_control(record_at(mid), min(tagged, key=order.index))
        c |= {"id": k, "at_m": round(float(np.mean([t["at_m"] for t in of])), 2), "xy": np.round(mid, 2).tolist(),
              "disused": not live, "in_use": _tracks_across([t["xy"] for t in live]), "control": control, "control_from": source,
              "light_rail": all(kinds[t["way_id"]] == "light_rail" for t in of),
              **({"estimated": True} if guess else {}), "name": next((t["name"] for t in of if t["name"]), None)}
        for t in c["tracks"]:
            t["at_m"] = round(t["at_m"], 2)
    return {"version": FORMAT_VERSION, "lines": lines, "meets": meets, "crossings": crossings}


def _tracks_across(at: Sequence) -> int:
    """How many tracks cross where `at` says ways meet the road: two ways that end at the same place are one."""
    places: list = []
    for p in at:
        if all(math.dist(p, q) > 1.0 for q in places):
            places.append(p)
    return len(places)


def chains(ways: dict) -> list[list[tuple[int, bool]]]:
    """The ways as lines: each a list of (way id, whether it runs backwards) in order, joined where the end of one is the
    end of the next, taking the pair that turns least at a node, and no pair that turns more than JOIN_DEG."""
    ends: dict[int, list[tuple[int, bool]]] = {}  # node -> (way, whether that's its first node)
    for wid in sorted(ways):
        w = ways[wid]
        if w.nodes[0] == w.nodes[-1]:
            continue
        ends.setdefault(w.nodes[0], []).append((wid, True))
        ends.setdefault(w.nodes[-1], []).append((wid, False))
    link: dict[tuple[int, bool], tuple[int, bool]] = {}

    def outward(wid, first):  # leaving the way at that end
        xy = ways[wid].xy
        d = xy[0] - xy[1] if first else xy[-1] - xy[-2]
        return d / max(float(np.hypot(*d)), 1e-9)

    for at in ends.values():
        pairs = sorted((math.degrees(math.acos(float(np.clip(-outward(*a) @ outward(*b), -1.0, 1.0)))), a, b)
                       for i, a in enumerate(at) for b in at[i + 1:] if a[0] != b[0])
        for turn, a, b in pairs:
            if turn <= JOIN_DEG and a not in link and b not in link:
                link[a], link[b] = b, a
    out, used = [], set()
    starts = [(w, True) for w in sorted(ways) if (w, True) not in link]
    starts += [(w, False) for w in sorted(ways) if (w, False) not in link]
    starts += [(w, True) for w in sorted(ways)]  # what's left are rings
    for wid, first in starts:
        if wid in used:
            continue
        chain = []
        while wid not in used:
            used.add(wid)
            chain.append((wid, not first))
            nxt = link.get((wid, not first))
            if nxt is None:
                break
            wid, first = nxt
        out.append(chain)
    return out


# =====================================================================================================================
# The line
# =====================================================================================================================

@dataclass
class Track:
    """One line's stations: its places, how far along, and each station's way (an index into `pieces`)."""

    pieces: list[dict]
    xy: np.ndarray
    s: np.ndarray
    piece: np.ndarray
    meets: np.ndarray  # how far along it meets a road
    off: np.ndarray  # how far each station is from the route
    own: np.ndarray  # on the route's own road or verge

    @property
    def bridge(self) -> np.ndarray:
        return np.array([p["bridge"] for p in self.pieces])[self.piece]

    def is_kind(self, kind: str) -> np.ndarray:
        return np.array([p["railway"] == kind for p in self.pieces])[self.piece]


def tracks(doc: dict, route_xy: np.ndarray, reach_m: float = REACH_M,
           roads: shapely.Geometry | None = None, half: np.ndarray | None = None) -> list[Track]:
    """railways.json's lines as stations: STEP_M apart, FINE_STEP_M where a line meets a road, and none past the ground's
    reach (a line that leaves it and comes back is two). `roads`: the roads that are drawn, in plan. A city's trams meet
    a thousand others within the ground's reach, and a line needs no closer stations where it meets one of those.
    `half`: half the route's width at each of its points, verge and all."""
    nearest = cKDTree(np.asarray(route_xy, float)) if half is not None else None
    if roads is not None:
        shapely.prepare(roads)
    route = shapely.LineString(np.asarray(route_xy, float)).simplify(2.0)
    shapely.prepare(route)
    meets: dict[int, list] = {}
    for m in doc.get("meets", []):
        meets.setdefault(m["way_id"], []).append(m["xy"])
    out = []
    for pieces in doc.get("lines", []):
        xy, owner = [], []
        for k, p in enumerate(pieces):
            pts = np.asarray(p["xy"], float)
            xy.append(pts if k == 0 else pts[1:])
            owner += [k] * (len(pts) if k == 0 else len(pts) - 1)
        xy = np.vstack(xy)
        keep = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 1e-6]
        xy, owner = xy[keep], np.array(owner)[keep]
        if len(xy) < 2:
            continue
        s = cumulative(xy)
        line = shapely.LineString(xy)
        at = sorted({float(line.project(shapely.Point(q))) for p in pieces for q in meets.get(p["way_id"], [])})
        if roads is not None and at:
            at = [a for a, d in zip(at, shapely.dwithin(roads, line.interpolate(at), 1.0)) if d]
        tram = any(p["railway"] == TRAM for p in pieces) and (roads is None or line.intersects(roads))
        fine = [np.arange(max(a - FINE_REACH_M, 0.0), min(a + FINE_REACH_M, s[-1]), FINE_STEP_M) for a in at]
        stations = np.unique(np.round(np.concatenate(
            [s, np.arange(0.0, s[-1], 1.0 if tram else STEP_M), [s[-1]], *fine]), 3))
        stations = stations[np.r_[True, np.diff(stations) > 0.05]]
        pts = np.column_stack([np.interp(stations, s, xy[:, 0]), np.interp(stations, s, xy[:, 1])])
        pts = _rounded(stations, pts)
        which = owner[np.clip(np.searchsorted(s, stations - 1e-6), 0, len(s) - 1)]
        off = shapely.distance(shapely.points(pts), route)
        own = np.zeros(len(pts), bool) if nearest is None else off <= np.asarray(half, float)[nearest.query(pts)[1]]
        for i0, i1 in runs(off <= reach_m):
            if i1 - i0 >= 3:
                sub = stations[i0:i1]
                out.append(Track(pieces, pts[i0:i1], sub, which[i0:i1],
                                 np.array([a for a in at if sub[0] - 1 <= a <= sub[-1] + 1]), off[i0:i1],
                                 own[i0:i1]))
    return out


def _rounded(s: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """A mapped line's corners rounded off as a railway's are, by at most about a metre; its ends stay."""
    if s[-1] - s[0] < 4 * ROUND_M:
        return xy
    out = np.column_stack([_smoothed(s, xy[:, k], ROUND_M) for k in (0, 1)])
    ease = np.clip(np.minimum(s - s[0], s[-1] - s) / (4 * ROUND_M), 0.0, 1.0)[:, None]
    return xy + ease * (out - xy)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, np.asarray(mask, bool).astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def zone(doc: dict | None, beyond_m: float) -> shapely.Geometry | None:
    """The ground the lines lie on, widened by `beyond_m`: no tree or fence stands there."""
    parts = [shapely.LineString(p["xy"]) for pieces in (doc or {}).get("lines", []) for p in pieces if len(p["xy"]) >= 2]
    return shapely.unary_union(parts).buffer(BED_BASE_M / 2 + beyond_m) if parts else None


def _left(xy: np.ndarray) -> np.ndarray:
    t = np.gradient(xy, axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    return np.column_stack([-t[:, 1], t[:, 0]])


def _smoothed(s: np.ndarray, h: np.ndarray, sigma: float) -> np.ndarray:
    """`h` at stations `s` smoothed along the line, on an even metre grid."""
    grid = np.arange(s[0], s[-1] + 1.0, 1.0)
    return np.interp(s, grid, gaussian_filter1d(np.interp(grid, s, h), sigma, mode="nearest"))


def needed(along: np.ndarray, pts: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Which stations of a strip to keep (`pts`: stations, edges, 3; `off`: their distance from the route), so that each
    one dropped lies on the strip between those kept, within LOOSE_M. The furthest out goes back in until all do."""
    keep = np.zeros(len(along), bool)
    keep[[0, -1]] = True
    loose = np.clip(off * LOOSE_PER_M, *LOOSE_M)[:, None, None] * np.array([1.0, 1.0, 1 / 3])
    i = np.arange(len(along))
    while True:
        at = np.flatnonzero(keep)
        k = np.clip(np.searchsorted(at, i, side="right") - 1, 0, len(at) - 2)
        a, b = at[k], at[k + 1]
        w = ((along - along[a]) / (along[b] - along[a]))[:, None, None]
        out = np.linalg.norm((pts - pts[a] - w * (pts[b] - pts[a])) / loose, axis=2).max(axis=1)
        worst = np.maximum.reduceat(out[:-1], at[:-1])
        back = (out > 1.0) & (out == worst[k])
        if not back.any():
            return keep
        keep |= back


class _Strips:
    """Strips along the lines, gathered by material and by place: a rail yard's forty lines are drawn together."""

    def __init__(self):
        self.parts: dict[tuple[str, tuple[int, int]], list] = {}

    def add(self, material: str, pts: np.ndarray, along: np.ndarray, off: np.ndarray, across, uv_along_m: float,
            uv_across_m: float) -> None:
        """A strip through `pts` (stations, edges, 3): (easting, northing, height), its edges left to right as you look
        along it, so it faces up (or out to the side its first edge is on). `off`: the stations' distance from the
        route."""
        if len(pts) < 2:
            return
        keep = needed(along, pts, off)
        pts, along = pts[keep], along[keep]
        k, m = pts.shape[:2]
        x, y = np.floor(pts[[0, -1], 0, :2].mean(axis=0) / CHUNK_M)
        d_along = np.gradient(pts, axis=0)
        d_across = np.gradient(pts, axis=1)
        nrm = np.cross(d_across, d_along)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=2, keepdims=True), 1e-12)
        uv = np.stack(np.broadcast_arrays(np.asarray(across, float)[None, :] / uv_across_m,
                                          along[:, None] / uv_along_m), axis=-1)
        i, j = np.meshgrid(np.arange(k - 1), np.arange(m - 1), indexing="ij")
        a = (i * m + j).ravel()
        tri = np.concatenate([np.column_stack([a, a + 1, a + m + 1]), np.column_stack([a, a + m + 1, a + m])])
        self.parts.setdefault((material, (int(x), int(y))), []).append(
            (pts.reshape(-1, 3), nrm.reshape(-1, 3), uv.reshape(-1, 2), tri))

    def meshes(self, frame: LocalFrame) -> list[Mesh]:
        out = []
        for (material, _), parts in sorted(self.parts.items()):
            batch, held = [], 0
            for p in [*parts, None]:
                if p is None or held + len(p[0]) > MAX_VERTICES:
                    if batch:
                        out.append(self._mesh(f"{TRACK_PREFIX}_{len(out)}", material, batch, frame))
                    batch, held = [], 0
                if p is not None:
                    batch.append(p)
                    held += len(p[0])
        return out

    @staticmethod
    def _mesh(name, material, parts, frame) -> Mesh:
        starts = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
        pos = np.concatenate([p[0] for p in parts])
        nrm = np.concatenate([p[1] for p in parts])
        tri = np.concatenate([p[3] + k for p, k in zip(parts, starts)])
        ac = frame.to_ac(pos[:, 0], pos[:, 1], pos[:, 2])
        n = np.column_stack([nrm[:, 0], nrm[:, 2], signals.Z_SIGN * nrm[:, 1]])
        a, b, c = ac[tri[:, 0]], ac[tri[:, 1]], ac[tri[:, 2]]
        good = (np.cross(b - a, c - a) * n[tri].mean(axis=1)).sum(axis=1) >= 0
        tri = np.where(good[:, None], tri, tri[:, [0, 2, 1]])
        return Mesh(name, material, ac.astype(np.float32), n.astype(np.float32),
                    np.concatenate([p[2] for p in parts]).astype(np.float32), tri.astype(np.int64))


Height = Callable[[np.ndarray, np.ndarray], np.ndarray]


def build_tracks(all_tracks: Sequence[Track], frame: LocalFrame, ground: Height, road: Height,
                 footprint: shapely.Geometry | None, *, taken: shapely.Geometry | None = None,
                 decks: shapely.Geometry | None = None) -> tuple[list[Mesh], dict]:
    """The lines as meshes. `ground` and `road`: the built ground's and road's heights, NaN where there's none.
    `footprint`: the roads' ribbons in plan, verges and all. `taken`: where `core.rail_and_paths` has drawn a line.
    `decks`: the route's own bridges in plan: a line there that isn't on a bridge itself runs under them."""
    strips = _Strips()
    stats = {"lines": 0, "track_m": 0.0, "disused_m": 0.0, "tram_m": 0.0, "flush_m": 0.0}
    if footprint is not None:
        shapely.prepare(footprint)
    if taken is not None:
        shapely.prepare(taken)
    if decks is not None:
        shapely.prepare(decks)
    for t in all_tracks:
        got = _build_track(t, strips, ground, road, footprint, taken, decks)
        if got["track_m"] + got["flush_m"] > 0:
            stats["lines"] += 1
        for key, v in got.items():
            stats[key] += v
    return strips.meshes(frame), {k: round(v, 1) if isinstance(v, float) else v for k, v in stats.items()}


def _beside(s: np.ndarray, meets: Sequence[tuple]) -> np.ndarray:
    """How far each station is from the nearest road met."""
    return np.min([np.maximum(np.maximum(a - s, s - b), 0.0) for a, b, *_ in meets], axis=0) if meets else np.full(
        len(s), np.inf)


def _ease(d: np.ndarray) -> np.ndarray:
    """How far a rail `d` metres from a road has come from its height (0) to the line's own (1)."""
    w = np.clip((d - EASE_FLAT_M) / (EASE_M - EASE_FLAT_M), 0.0, 1.0)
    return w * w * (3 - 2 * w)


def bed_clear(s: np.ndarray, meets: Sequence[tuple]) -> np.ndarray:
    """The bed's least height above the ground under it: BED_MIN_M, coming down to BED_NEAR_M at a road."""
    return BED_NEAR_M + (BED_MIN_M - BED_NEAR_M) * np.clip(_beside(s, meets) / EASE_FLAT_M, 0.0, 1.0)


def _gentle(s: np.ndarray, head: np.ndarray, beside: np.ndarray) -> np.ndarray:
    """`head` without the corners where the rails climb a bank beside a road: nowhere lower than it was, and the same at
    the road's edge. Each point is the mean, over up to GENTLE_M either way, of the highest within that reach."""
    out = head.copy()
    for i0, i1 in runs(beside < GENTLE_WITHIN_M):
        if i1 - i0 < 3:
            continue
        x = np.append(np.arange(s[i0], s[i1 - 1], 0.25), s[i1 - 1])
        h, d = np.interp(x, s, head), np.interp(x, s, beside)
        room = np.minimum(d, GENTLE_WITHIN_M - d)
        apart = np.abs(x[:, None] - x[None, :])
        high = np.where(apart <= np.minimum(room, GENTLE_M)[:, None] + 1e-9, h[None, :], -np.inf).max(axis=1)
        w = apart <= np.minimum(room / 2, GENTLE_M)[:, None] + 1e-9
        out[i0:i1] = np.maximum(np.interp(s[i0:i1], x, (w * high[None, :]).sum(axis=1) / w.sum(axis=1)), head[i0:i1])
    return out


def heights(s: np.ndarray, low: np.ndarray, high: np.ndarray, mid: np.ndarray,
            meets: Sequence[tuple[float, float, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """(the bed's top, the rails' tops) at stations `s` over ground whose lowest, highest and middle heights across the bed
    are given. `meets`: each road met, (from, to, the road's height at each): the rails come to it over EASE_M."""
    least = high + bed_clear(s, meets)
    bed = np.maximum(_smoothed(s, mid, SMOOTH_M) + BED_LIFT_M, least)
    bed = np.minimum(np.maximum(_smoothed(s, bed, 4.0), least), np.maximum(low + MAX_FILL_M, least))
    head = bed + RAIL_H
    for a, b, z0, z1 in meets:
        w = _ease(np.maximum(np.maximum(a - s, s - b), 0.0))
        level = np.where(s < (a + b) / 2, z0, z1) + FLUSH_M
        head = w * head + (1 - w) * level
    head = _gentle(s, np.maximum(head, least + RAIL_MIN_M), _beside(s, meets))
    bed = np.maximum(np.minimum(bed, head - RAIL_H), least)
    return np.minimum(bed, head - RAIL_MIN_M), head


def _build_track(t: Track, strips: _Strips, ground: Height, road: Height, footprint, taken, decks=None) -> dict:
    left = _left(t.xy)
    offs = np.linspace(BED_TOP_M / 2, -BED_TOP_M / 2, BED_COLUMNS)
    mid = BED_COLUMNS // 2
    at = t.xy[:, None, :] + left[:, None, :] * offs[None, :, None]
    g = ground(at[..., 0], at[..., 1])
    road = _level_road(road, ground)
    r = road(at[..., 0], at[..., 1])
    bridge = t.bridge
    paved = np.isfinite(r)
    top = np.where(paved, r, g)
    tram, old = t.is_kind(TRAM), t.is_kind(DISUSED)
    near = np.zeros(len(t.s), bool)
    for m in t.meets:
        near |= np.abs(t.s - m) <= BESIDE_ROAD_M
    on_road = paved[:, mid]
    if decks is not None and tram.any():
        # Racecourse Road's trams in Melbourne (Dec 2026) pass under a freeway whose bridge stood 2 m above the ground
        # there: they were drawn across the freeway.
        tram &= bridge | ~shapely.intersects_xy(decks, t.xy[:, 0], t.xy[:, 1])
    # On a road only where the two meet: the stretch of road the meeting point is on. A tram runs along any.
    flush = np.zeros(len(t.s), bool)
    for i0, i1 in runs(on_road):
        if any(t.s[i0] - 3.0 <= m <= t.s[i1 - 1] + 3.0 for m in t.meets):
            flush[i0:i1] = True
    # Gold Coast Highway's light rail (Dec 2026) runs in the median, and its rails lay along the kerb from one side street
    # to the next: a line that never gets to the route's middle only runs beside it.
    beside_route = np.zeros(len(t.s), bool)
    for i0, i1 in runs(t.own & ~tram):
        beside_route[i0:i1] = t.off[i0:i1].min() >= 1.0
    flush = (flush & near & ~beside_route) | (on_road & tram)
    points = shapely.points(t.xy)
    beside = shapely.intersects(footprint, points) if footprint is not None else np.zeros(len(t.s), bool)
    if footprint is not None:  # the bed's own width clear of a road's ribbon it only runs beside
        ribbon = shapely.dwithin(footprint, points, BED_BASE_M / 2)
    else:
        ribbon = beside
    joined = np.zeros(len(t.s), bool)
    for i0, i1 in runs(ribbon):  # the verge either side of a crossing
        if flush[i0:i1].any():
            joined[i0:i1] = near[i0:i1]
    skip = shapely.intersects(taken, points) if taken is not None else np.zeros(len(t.s), bool)
    spread = np.ptp(np.where(np.isfinite(top), top, 0.0), axis=1)
    known = np.isfinite(top).all(axis=1)
    open_ground = known & ~on_road & (~ribbon | joined) & (spread <= MAX_CROSSFALL_M) & ~skip & ~bridge
    # A small bridge of its own, off every road: level between its ends.
    span = np.zeros(len(t.s), bool)
    for i0, i1 in runs(bridge & ~skip):
        if i0 > 0 and i1 < len(t.s) and open_ground[i0 - 1] and open_ground[i1] and not ribbon[i0:i1].any():
            span[i0:i1] = True
    out = {"track_m": 0.0, "disused_m": 0.0, "tram_m": 0.0, "flush_m": 0.0}
    meets = [(t.s[i0], t.s[i1 - 1], r[i0, mid], r[i1 - 1, mid]) for i0, i1 in runs(flush)]
    # From each side the bed runs in under the road until all its width is there.
    tucked = np.zeros(len(t.s), bool)
    for i0, i1 in runs(flush & ~skip & known):
        for i, step in ((i0, 1), (i1 - 1, -1)):
            if not (0 <= i - step < len(t.s) and open_ground[i - step]):
                continue
            start = t.s[i]
            while i0 <= i < i1 and abs(t.s[i] - start) <= TUCK_MAX_M:
                tucked[i] = True
                if paved[i].all():
                    break
                i += step
    no = skip | beside_route
    for i0, i1 in runs(flush & ~skip):
        out["flush_m"] += float(t.s[i1 - 1] - t.s[i0])
        while i0 > 0 and paved[i0 - 1].any() and not no[i0 - 1]:  # where only a corner of the bed is on the road
            i0 -= 1
        while i1 < len(t.s) and paved[i1].any() and not no[i1]:
            i1 += 1
        _flush(strips, t, slice(i0, i1), left, road, _over(road, ground), tram & on_road)
    drawn = open_ground | span | tucked
    for i0, i1 in runs(drawn):
        if i1 - i0 < 3 or t.s[i1 - 1] - t.s[i0] < 1.0:
            continue
        sl = slice(i0, i1)
        s = t.s[sl]
        gg, pv = top[sl].copy(), paved[sl]
        sp = span[sl]
        if sp.any():  # carried over
            for c in range(BED_COLUMNS):
                gg[sp, c] = np.interp(s[sp], s[~sp], gg[~sp, c])
        # Beside a road the bed follows the road's own fall across it: only its middle sets its height.
        w = np.clip(_beside(s, meets) / EASE_FLAT_M, 0.0, 1.0)
        high = w * gg.max(axis=1) + (1 - w) * gg[:, mid]
        bed, head = heights(s, gg.min(axis=1), high, gg[:, mid], meets)
        bed = np.maximum(bed[:, None], gg + bed_clear(s, meets)[:, None])
        for k in range(BED_COLUMNS):
            for a, b in runs(pv[:, k]):
                ends = ([s[a - 1]] if a > 0 else []) + ([s[b]] if b < len(s) else [])
                inside = np.min([np.abs(s[a:b] - e) for e in ends], axis=0) if ends else np.full(b - a, np.inf)
                bed[a:b, k] = gg[a:b, k] - np.minimum(TUCK_GRADE * inside, TUCK_M)
        step = np.diff(s) * ~tucked[sl][:-1]
        out["track_m"] += float(step.sum())
        out["disused_m"] += float(step[old[sl][:-1]].sum())
        out["tram_m"] += float(step[tram[sl][:-1]].sum())
        _bed_and_rails(strips, t, sl, left, bed, head, _over(road, ground), sp, road, meets, tucked[sl],
                       (tram & on_road)[sl])
    return out


def _level_road(road: Height, ground: Height) -> Height:
    """The road's height, but not where it's the route's own bridge, far above the ground the line is on."""
    def level(e, n):
        r, g = np.asarray(road(e, n), float), np.asarray(ground(e, n), float)
        return np.where(np.isfinite(g) & (r - g >= UNDER_ROAD_M), np.nan, r)

    return level


def _over(road: Height, ground: Height) -> Height:
    def top(e, n):
        r = np.asarray(road(e, n), float)
        return np.where(np.isfinite(r), r, ground(e, n))

    return top


def _chunks(s: np.ndarray, piece: np.ndarray) -> list[tuple[int, int]]:
    """Stretches of one way and at most CHUNK_M, sharing their end stations: (from, to)."""
    key = np.floor(s / CHUNK_M).astype(int) * 10_000 + piece
    cut = np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(s)]
    return [(int(a), int(min(b + 1, len(s)))) for a, b in zip(cut[:-1], cut[1:]) if b > a]


def _rail_offsets(gauge: float) -> list[tuple[float, float, float]]:
    """Each rail's (left edge, right edge, side its groove is on), looking along the line."""
    a = gauge / 2
    return [(a + RAIL_W, a, -1.0), (-a, -a - RAIL_W, 1.0)]


def _bed_and_rails(strips, t, sl, left, bed, head, ground, bridge, road, meets, tucked, street) -> None:
    """The bed (`bed`: its top's height at BED_COLUMNS points across it), and the rails on it (`head`: the line's own
    height) as far as each one's own first station on a road, where `_flush` goes on at the same height."""
    xy, s, piece, lf, away = t.xy[sl], t.s[sl], t.piece[sl], left[sl], t.off[sl]

    def edge(off, h):
        return np.column_stack([xy + lf * off, h])

    half, base = BED_TOP_M / 2, BED_BASE_M / 2
    offs = np.linspace(half, -half, BED_COLUMNS)
    foot = {}
    for side, own in ((1.0, bed[:, 0]), (-1.0, bed[:, -1])):
        p = xy + lf * side * base
        h = np.asarray(ground(p[:, 0], p[:, 1]), float)
        h = np.where(np.isfinite(h), h, own - 0.3)
        # The bed's side runs down into the ground, or on a bridge down the side of its deck.
        foot[side] = np.where(bridge, own - 1.0, np.minimum(h, own) - 0.15)
    out_off = np.where(bridge, half + 0.05, base)[:, None]
    sides = {side: np.column_stack([xy + lf * out_off * side, foot[side]]) for side in (1.0, -1.0)}
    tops = np.stack([edge(o, bed[:, k]) for k, o in enumerate(offs)], axis=1)
    for a, b in _chunks(s, piece):
        if b - a < 2:
            continue
        p = t.pieces[piece[a]]
        kind = "old" if p["railway"] == DISUSED else (
            "concrete" if p["electrified"] and p["gauge_m"] > 1.2 else "timber")
        c = slice(a, b)
        strips.add(SLEEPER_KINDS[kind], tops[c], s[c], away[c], np.linspace(0.0, 1.0, BED_COLUMNS),
                   SLEEPER_M * SLEEPERS, 1.0)
        strips.add(BED, np.stack([sides[1.0], tops[:, 0]], axis=1)[c], s[c], away[c], (0.0, 1.0), 2.0, 2.0)
        strips.add(BED, np.stack([tops[:, -1], sides[-1.0]], axis=1)[c], s[c], away[c], (0.0, 1.0), 2.0, 2.0)
        steel = RUST if p["railway"] == DISUSED else RAIL
        for l_off, r_off, _ in _rail_offsets(p["gauge_m"]):
            middle = (l_off + r_off) / 2
            q = xy + lf * middle
            own = np.asarray(road(q[:, 0], q[:, 1]), float)
            on = np.isfinite(own) | street
            under = _across(bed, middle)
            mine = _own_level(s, head, own, on, meets)
            mine = np.where(on & np.isfinite(own), own + FLUSH_M, np.maximum(mine, under + RAIL_MIN_M))
            lo = np.minimum(under, mine) - 0.02
            for i0, i1 in runs((~on & (away <= RAILS_M))[c]):
                i0, i1 = a + max(i0 - 1, 0), a + min(i1 + 1, b - a)
                if i1 - i0 < 2:
                    continue
                e = slice(i0, i1)
                for material, pair in ((steel, ((l_off, mine), (r_off, mine))), (RUST, ((l_off, lo), (l_off, mine))),
                                       (RUST, ((r_off, mine), (r_off, lo)))):
                    strips.add(material, np.stack([edge(o, h)[e] for o, h in pair], axis=1), s[e], away[e],
                               (0.0, 1.0), 1.0, 1.0)
    # The bed's own ends, but where it runs in under a road.
    for i, back in ((0, False), (len(s) - 1, True)):
        if tucked[i]:
            continue
        face = np.vstack([sides[1.0][i], tops[i], sides[-1.0][i]])
        down = face.copy()
        down[:, 2] = min(foot[1.0][i], foot[-1.0][i]) - 0.05
        across = np.linspace(0.0, 1.0, len(face))
        strips.add(BED, np.stack([face, down] if back else [down, face]), np.array([0.0, 0.5]), away[[i, i]], across,
                   1.0, 1.0)


def _across(bed: np.ndarray, off: float) -> np.ndarray:
    """The bed's height `off` metres left of its middle."""
    x = (BED_TOP_M / 2 - off) / BED_TOP_M * (BED_COLUMNS - 1)
    k = int(np.clip(math.floor(x), 0, BED_COLUMNS - 2))
    return bed[:, k] * (k + 1 - x) + bed[:, k + 1] * (x - k)


def _own_level(s: np.ndarray, head: np.ndarray, own: np.ndarray, on: np.ndarray, meets) -> np.ndarray:
    """One rail's height: the line's, `head`, brought to the road's height where this rail itself comes to its edge."""
    out = head.copy()
    ok = on & np.isfinite(own)
    for i0, i1 in runs(ok):
        for i, beyond, before in ((i0, i0 > 0, True), (i1 - 1, i1 < len(s), False)):
            if not beyond or not meets:
                continue
            a, b, z0, z1 = min(meets, key=lambda m: max(m[0] - s[i], s[i] - m[1], 0.0))
            side = s < s[i] if before else s > s[i]
            d = np.maximum(a - s, 0.0) if before else np.maximum(s - b, 0.0)
            out += side * (1 - _ease(d)) * (own[i] - (z0 if before else z1))
    return out


def _flush(strips, t, sl, left, road, top, street) -> None:
    """The rails across a road, each painted with its groove on a strip just over the surface."""
    xy, s, piece, lf, away = t.xy[sl], t.s[sl], t.piece[sl], left[sl], t.off[sl]
    for a, b in _chunks(s, piece):
        if b - a < 2:
            continue
        p = t.pieces[piece[a]]
        for l_off, r_off, inside in _rail_offsets(p["gauge_m"]):
            middle = (l_off + r_off) / 2
            q = xy[a:b] + lf[a:b] * middle
            on = np.isfinite(np.asarray(road(q[:, 0], q[:, 1]), float)) | street[sl][a:b]
            pts = xy[a:b, None, :] + lf[a:b, None, :] * np.array([middle + FLUSH_W / 2, middle - FLUSH_W / 2])[None, :, None]
            h = np.asarray(top(pts[..., 0], pts[..., 1]), float)
            for i0, i1 in runs(on & np.isfinite(h).all(axis=1)):
                if i1 - i0 >= 2:
                    strips.add(FLUSH_OLD if p["railway"] == DISUSED else FLUSH,
                               np.concatenate([pts[i0:i1], h[i0:i1, :, None] + FLUSH_M], axis=2), s[a:b][i0:i1],
                               away[a:b][i0:i1], (0.0, 1.0) if inside < 0 else (1.0, 0.0), 1.0, 1.0)


# =====================================================================================================================
# The crossings
# =====================================================================================================================

@dataclass
class Approach:
    """What one approach to a crossing has: `ahead` for traffic driving the route's way. Stations on the centreline."""

    ahead: bool
    side: str  # the road's left for that traffic
    line: int  # the holding line's near edge
    post: int | None  # the crossbuck's post or mast
    post_out_m: float
    warning: int | None
    second: int | None = None  # a one-way road's mast on the right, at this station


@dataclass
class Plan:
    crossings: list[dict] = field(default_factory=list)  # railways.json's, each with its `approaches`
    masks: dict[str, np.ndarray] | None = None  # where no other furniture stands, per side
    records: list[dict] = field(default_factory=list)


def furnished(c: dict) -> bool:
    """Whether a crossing has signs or signals: not a disused line's, nor a light rail line's unless a source says what
    controls it (it often crosses at a junction's own signals)."""
    return not c["disused"] and not (c.get("light_rail") and c["control"] == UNKNOWN)


def warning_distance(limit: float) -> float:
    return next(d for top, d in WARNING_M if limit <= top)


def _beyond(limit: float) -> float:
    return next(d for top, d in MAST_OUT_M if limit <= top)


def plan(doc: dict | None, road: signals._Road, limits: np.ndarray, oneway: np.ndarray, *,
         station_of: Callable[[dict], float], blocked: dict | None = None) -> Plan:
    """Where everything stands at the route's crossings. `road`: the centreline's stations; `limits`: the speed limit at each (km/h,
    NaN for none known); `oneway`: 1 where traffic drives only the route's way, -1 only against it, else 0. `blocked`:
    the stations of side roads' mouths and the like, where no post stands."""
    n = len(road.s)
    out = Plan()
    if not doc or not doc.get("crossings"):
        return out
    out.masks = {k: np.zeros(n, bool) for k in "LR"}
    gauges = {p["way_id"]: p["gauge_m"] for pieces in doc["lines"] for p in pieces}
    shapes = {p["way_id"]: shapely.LineString(p["xy"]) for pieces in doc["lines"] for p in pieces}
    for c in doc["crossings"]:
        i0 = road.index(station_of(c))
        ids = [t["way_id"] for t in c["tracks"]]
        rails = shapely.union_all([shapes[w].buffer(gauges[w] / 2, cap_style="flat") for w in set(ids)])
        reach = shapely.box(*(road.xy[i0] - 150.0), *(road.xy[i0] + 150.0))
        rails = shapely.intersection(rails, reach)
        shapely.prepare(rails)
        c = {**c, "approaches": []}
        spans = []
        for ahead in (True, False):
            side = "L" if ahead else "R"
            step = -1 if ahead else 1
            one = int(oneway[i0])
            near = _hold(road, i0, step, side, rails, whole=one != 0)
            if near is None:
                continue
            spans.append(near)
            if not furnished(c) or (one and (one > 0) != ahead):
                continue
            limit = float(limits[i0]) if np.isfinite(limits[i0]) else DEFAULT_LIMIT
            beyond = _beyond(limit) if c["control"] in ACTIVE else SIGN_OUT_M
            post = _post(road, near, step, side, beyond, rails, blocked)
            line = near
            if post is not None and c["control"] in ACTIVE:
                line = _walk(road, post, step, STOP_BACK_M)
                line = min(line, near) if step < 0 else max(line, near)
            second = None
            if one and c["control"] in ACTIVE:
                other = "R" if side == "L" else "L"
                second = _post(road, near, step, other, beyond, rails, blocked)
            warning = None
            want = road.s[i0] + step * warning_distance(limit)
            if road.s[0] + END_CLEAR_M < want < road.s[-1] - END_CLEAR_M:
                warning = _clear(road, road.index(want), step, side, blocked)
            c["approaches"].append(Approach(ahead, side, line, post, beyond, warning, second))
        if spans:
            lo, hi = min([*spans, i0]), max([*spans, i0])
            for a in c["approaches"]:
                lo, hi = min(lo, a.line), max(hi, a.line)
            clear = (road.s >= road.s[lo] - MASK_BEYOND_M) & (road.s <= road.s[hi] + MASK_BEYOND_M)
            for k in "LR":
                out.masks[k] |= clear
        for a in c["approaches"]:
            if a.warning is not None:
                out.masks[a.side] |= np.abs(road.s - road.s[a.warning]) <= 1.5
        out.crossings.append(c)
    return out


def _walk(road, i: int, step: int, metres: float) -> int:
    return road.index(road.s[i] + step * metres)


def _hold(road, i0: int, step: int, side: str, rails, *, whole: bool) -> int | None:
    """The first station up the road from a crossing where every place across an approach is HOLD_M from the nearest
    rail, and stays so for HOLD_CLEAR_M: the approach's own half, or the whole of a one-way road. None within SEARCH_M where the line
    runs along beside the road."""
    sign = 1.0 if side == "L" else -1.0
    idx = np.arange(i0, i0 + step * int(SEARCH_M / max(float(np.median(np.diff(road.s))), 0.1)), step)
    idx = idx[(idx >= 0) & (idx < len(road.s))]
    if len(idx) < 2:
        return None
    lefts = np.array([road.left(int(i)) for i in idx])
    ok = np.ones(len(idx), bool)
    for f in ((-1.0, -0.5, 0.0, 0.5, 1.0) if whole else (0.0, 0.5, 1.0)):
        p = road.xy[idx] + lefts * (sign * f * road.half[side][idx])[:, None]
        ok &= shapely.distance(rails, shapely.points(p)) >= HOLD_M
    stretches = [(a, b) for a, b in runs(ok) if abs(road.s[idx[b - 1]] - road.s[idx[a]]) >= HOLD_CLEAR_M]
    return int(idx[stretches[0][0]]) if stretches else None


def _clear(road, i: int, step: int, side: str, blocked) -> int | None:
    """Station `i`, or the next one up the road by at most MAX_SHIFT_M where a post may stand."""
    s0 = road.s[i]
    while 0 <= i < len(road.s) and abs(road.s[i] - s0) <= MAX_SHIFT_M:
        if blocked is None or not blocked[side][i]:
            return int(i)
        i += step
    return None


def _post(road, near: int, step: int, side: str, beyond: float, rails, blocked) -> int | None:
    """Where a crossing's post stands: at the holding line, or a little up the road from it, itself HOLD_M from a rail."""
    i = near
    sign = 1.0 if side == "L" else -1.0
    while 0 <= i < len(road.s) and abs(road.s[i] - road.s[near]) <= SEARCH_M:
        p = road.xy[i] + road.left(i) * sign * (road.half[side][i] + beyond)
        if shapely.distance(rails, shapely.Point(p)) >= HOLD_M:
            return _clear(road, i, step, side, blocked)
        i += step
    return None


@dataclass
class Built:
    meshes: list[Mesh]
    atlas: signals.Atlas | None
    stats: dict
    records: list[dict] = field(default_factory=list)


def furnish(planned: Plan, road: signals._Road, frame: LocalFrame, road_height: Height, *, sealed: np.ndarray,
            oneway: np.ndarray, look: str = "") -> Built:
    """The signs, signals, booms and holding lines `plan` placed, as meshes, and a record of each crossing. `look`: how the
    country's signs look (`road_rules.RoadRules.signs`)."""
    stats = {"crossings": len(planned.crossings), "by_control": {}, "estimated": 0, "posts": 0, "warnings": 0,
             "holding_lines": 0, "posts_left_out": 0}
    if not planned.crossings:
        return Built([], None, stats)
    tex = atlas(look)
    b = signals._Builder(tex, (MATERIAL, RETRO_MATERIAL, PAINT_MATERIAL))
    records = []
    for c in planned.crossings:
        what = "disused" if c["disused"] else c["control"] if furnished(c) else "light_rail"
        stats["by_control"][what] = stats["by_control"].get(what, 0) + 1
        stats["estimated"] += bool(c.get("estimated") and not c["disused"])
        rec = {k: c[k] for k in ("id", "at_m", "xy", "name", "disused", "in_use", "control", "control_from", "estimated")
               if k in c} | {"approaches": []}
        for a in c["approaches"]:
            travel = road.tangent(a.line) * (1.0 if a.ahead else -1.0)
            r = {"ahead": a.ahead, "line_s": round(float(road.s[a.line]), 1)}
            for i, side in ((a.post, a.side), (a.second, "R" if a.side == "L" else "L")):
                if i is None:
                    if side == a.side:
                        stats["posts_left_out"] += 1
                    continue
                e, n, h = road.place(i, side, a.post_out_m)
                back = -road.tangent(i) * (1.0 if a.ahead else -1.0)
                _assembly(b, (e, n, h), back, c["control"], c["in_use"], look)
                if c["control"] == BOOMS:
                    to_road = road.xy[i] - np.array([e, n])
                    reach = float(np.hypot(*to_road))
                    _boom(b, (e, n, h), back, to_road / reach, min(reach, BOOM_MAX_M))
                b.collider(e, n, h - signals.COLLIDER_BELOW_M, h + signals.COLLIDER_TOP_M, max(MAST_D, 0.1))
                stats["posts"] += 1
                r.setdefault("posts", []).append({"s": round(float(road.s[i]), 1), "e": round(e, 2), "n": round(n, 2)})
            if a.warning is not None:
                e, n, h = road.place(a.warning, a.side, SIGN_OUT_M)
                back = -road.tangent(a.warning) * (1.0 if a.ahead else -1.0)
                _warning(b, (e, n, h), back, c["control"] in ACTIVE, look)
                b.collider(e, n, h - signals.COLLIDER_BELOW_M, h + signals.COLLIDER_TOP_M, signals.COLLIDER_W)
                stats["warnings"] += 1
                r["warning"] = {"s": round(float(road.s[a.warning]), 1), "e": round(e, 2), "n": round(n, 2)}
            if c["control"] != UNKNOWN and sealed[a.line] and _holding_line(
                    b, road, a, travel, road_height, broken=c["control"] == GIVE_WAY, whole=bool(oneway[a.line])):
                stats["holding_lines"] += 1
                r["line"] = "broken" if c["control"] == GIVE_WAY else "unbroken"
            rec["approaches"].append(r)
        records.append(rec)
    out = b.meshes(frame, prefix=PREFIX)
    return Built(out, tex if out else None, stats, records)


UP = np.array([0.0, 0.0, 1.0])


def _plate(b, at, facing, w, h, cell, out, *, material=RETRO_MATERIAL) -> None:
    """A flat sign centred on `at`, `out` metres in front of it, with a plain back."""
    f = np.array([*facing, 0.0])
    r = signals._right(facing)
    b.quad(at + f * (out + 0.008), r, UP, w, h, f, cell, material)
    b.quad(at + f * out, -r, UP, w, h, -f, "back", MATERIAL)


def _crossbuck(b, at, facing, out) -> None:
    f, r = np.array([*facing, 0.0]), signals._right(facing)
    a = math.radians(BLADE_DEG)
    for k, (cell, turn) in enumerate((("railway", a), ("crossing", -a))):
        along = r * math.cos(turn) + UP * math.sin(turn)
        over = -r * math.sin(turn) + UP * math.cos(turn)
        d = out + 0.02 * k
        b.quad(at + f * (d + 0.008), along, over, *BLADE, f, cell, RETRO_MATERIAL)
        b.quad(at + f * d, -along, over, *BLADE, -f, "back", MATERIAL)


def _assembly(b, at, facing, control: str, in_use: int, look: str = "") -> None:
    """A crossing's post with what it carries, facing `facing`, the traffic it's for. Europe's and Québec's have no words on them."""
    if european_signs.is_one(look) or look == american_signs.QUEBEC:
        in_use = 1
    e, n, h = at
    base = np.array([e, n, h])
    active = control in ACTIVE
    d = MAST_D if active else signs.POST_D
    out = d / 2 + 0.01
    if active:
        top, buck = MAST_TOP_M, MAST_TOP_M - 0.42
        r = signals._right(facing)
        lamps = base + UP * LAMP_H
        b.beam(lamps - r * LAMP_APART_M / 2, lamps + r * LAMP_APART_M / 2, 0.06, cell="galv")
        for face in (np.asarray(facing, float), -np.asarray(facing, float)):  # and to the traffic beyond the line
            f, fr = np.array([*face, 0.0]), signals._right(face)
            for side in (-1.0, 1.0):
                c = lamps + fr * side * LAMP_APART_M / 2 + f * (d / 2 + 0.06)
                b.disc(c, fr, UP, TARGET_D / 2, f, "target", MATERIAL, sides=20)
                b.disc(c + f * 0.02, fr, UP, LAMP_D / 2, f, "lens", MATERIAL, sides=16)
        if not look:
            _plate(b, base + UP * 1.85, facing, 0.6, 0.45, "red_signal", out)
    else:
        sign = {STOP: "stop", GIVE_WAY: "give_way"}.get(control)
        faces = signs.faces_of(look)
        tall = faces[sign][2] if sign else 0.0
        buck = signs.SIGN_BOTTOM_M + (tall + 0.1 if sign else 0.6) + (0.4 if in_use > 1 else 0.0) + 0.45
        top = buck + 0.42
        if sign:
            f, r = np.array([*facing, 0.0]), signals._right(facing)
            c = base + UP * (signs.SIGN_BOTTOM_M + tall / 2)
            shape = signs.outline(sign, look)
            b.polygon(c + f * (out + 0.008), r, UP, shape, f, sign, RETRO_MATERIAL)
            b.polygon(c + f * out, -r, UP, shape * np.array([-1.0, 1.0]), -f, "back", MATERIAL)
    b.prism(e, n, h - 0.3, h + top, d)
    _crossbuck(b, base + UP * buck, facing, out)
    if in_use > 1:  # how many tracks
        y = LAMP_H + TARGET_D / 2 + 0.02 if active else buck - 0.62
        _plate(b, base + UP * y, facing, 0.45, 0.3, "tracks" + str(min(in_use, 4)), out + 0.03)


def _boom(b, at, facing, to_road, length: float) -> None:
    """A half boom, up: striped red and white from its pivot on the mast, and the counterweight's arm below."""
    e, n, h = at
    out = np.array([*facing, 0.0]) * (MAST_D / 2 + BOOM_W / 2 + 0.03)
    lean = math.radians(BOOM_LEAN_DEG)
    way = np.array([*(np.asarray(to_road, float) * math.sin(lean)), math.cos(lean)])
    pivot = np.array([e, n, h + BOOM_PIVOT_M]) - out  # behind the mast, clear of its lamps' boards
    pivot = pivot + np.array([*np.asarray(to_road, float), 0.0]) * 0.12
    count = max(int(math.ceil(length / BOOM_STRIPE_M)), 2)
    for k in range(count):
        a, z = length * k / count, length * (k + 1) / count
        b.beam(pivot + way * a, pivot + way * z, BOOM_W, cell="red" if k % 2 == 0 else "white")
    b.beam(pivot, pivot - way * 0.55, 0.12, cell="galv")
    b.box(np.array([e, n, h + BOOM_PIVOT_M]), facing, 0.32, 0.55, 0.28, ("galv", "galv", "galv", "galv", "galv"))


def _warning(b, at, facing, active: bool, look: str = "") -> None:
    e, n, h = at
    half = 0.75 / math.sqrt(2)
    shape = np.array([[0.0, -half], [half, 0.0], [0.0, half], [-half, 0.0]])
    if european_signs.is_one(look):
        half = european_signs.WARNING_M * math.sqrt(3) / 4
        shape = european_signs.warning()
    elif look == american_signs.AMERICAN:
        half = american_signs.RAILROAD_M / 2
        shape = european_signs.disc(2 * half, 2 * half)
    c = np.array([e, n, h + signs.SIGN_BOTTOM_M + half])
    f, r = np.array([*facing, 0.0]), signals._right(facing)
    out = signs.POST_D / 2 + 0.01
    b.prism(e, n, h - 0.3, h + signs.SIGN_BOTTOM_M + 2 * half, signs.POST_D)
    b.polygon(c + f * (out + 0.008), r, UP, shape, f, "ahead_signals" if active else "ahead_tracks", RETRO_MATERIAL)
    b.polygon(c + f * out, -r, UP, shape, -f, "back", MATERIAL)


def _holding_line(b, road, a: Approach, travel, road_height: Height, *, broken: bool, whole: bool) -> bool:
    """The line across an approach at `a.line`, its near edge there and its width back up the road, following the road."""
    i = a.line
    sign = 1.0 if a.side == "L" else -1.0
    left = road.left(i)
    other = "R" if a.side == "L" else "L"
    lo, hi = (-(road.half[other][i] - 0.15) if whole else 0.12), road.half[a.side][i] - 0.15
    if hi - lo < 1.0:
        return False
    if broken:
        count = max(int((hi - lo + DASH_M) // (2 * DASH_M)), 1)
        pad = (hi - lo - (2 * count - 1) * DASH_M) / 2
        spans = [(lo + pad + 2 * DASH_M * k, lo + pad + 2 * DASH_M * k + DASH_M) for k in range(count)]
    else:
        spans = [(lo, hi)]
    pos, nrm, uv, tri = b.part(PAINT_MATERIAL)
    u0, v0, u1, v1 = b.tex.cells["paint"]
    drawn = False
    for x0, x1 in spans:
        xs = np.linspace(x0, x1, max(int(math.ceil((x1 - x0) / 0.3)), 1) + 1)
        ds = np.linspace(0.0, LINE_M, 3)
        dd, xx = np.meshgrid(ds, xs, indexing="ij")
        p = road.xy[i] + left * sign * xx[..., None] - np.asarray(travel) * dd[..., None]
        z = np.asarray(road_height(p[..., 0], p[..., 1]), float)
        if not np.isfinite(z).all() or float(np.abs(z - road.z[i]).max()) > signs.ZEBRA_MAX_DROP_M:
            continue
        k0, m = len(pos), len(xs)
        for r in range(3):
            for k in range(m):
                pos.append(np.array([*p[r, k], z[r, k] + LINE_LIFT_M]))
                nrm.append(UP)
                uv.append((u0 + (u1 - u0) * (0.2 + 0.6 * k / (m - 1)), v0 + (v1 - v0) * (0.2 + 0.3 * r)))
        for r in range(2):
            for k in range(m - 1):
                q = k0 + r * m + k
                tri.extend([(q, q + 1, q + m + 1), (q, q + m + 1, q + m)])
        drawn = True
    return drawn


# =====================================================================================================================
# The faces, and the materials
# =====================================================================================================================

ATLAS_PX = 1024
SCALE = 2
YELLOW = (236, 178, 12)
RED, WHITE, BLACK = signs.RED, signs.WHITE, signs.BLACK
LENS_OFF = (74, 12, 14)
CELLS = {
    "galv": (0, 0, 64, 64), "back": (64, 0, 64, 64), "paint": (128, 0, 64, 64), "red": (192, 0, 64, 64),
    "white": (256, 0, 64, 64), "target": (320, 0, 128, 128), "lens": (448, 0, 128, 128),
    "railway": (0, 128, 768, 101), "crossing": (0, 236, 768, 101),
    "stop": (0, 344, 256, 256), "give_way": (256, 344, 256, 222), "red_signal": (512, 344, 256, 192),
    "tracks2": (768, 128, 192, 128), "tracks3": (768, 256, 192, 128), "tracks4": (768, 384, 192, 128),
    "ahead_signals": (0, 604, 400, 400), "ahead_tracks": (404, 604, 400, 400),
}


def atlas(look: str = "") -> signals.Atlas:
    """Every face in one texture, drawn SCALE times larger and reduced. STOP and GIVE WAY are the road signs' own. `look`:
    as `signs.atlas`'."""
    big = Image.new("RGB", (ATLAS_PX * SCALE, ATLAS_PX * SCALE), (40, 40, 40))
    d = ImageDraw.Draw(big)

    def box(name):
        x, y, w, h = CELLS[name]
        return x * SCALE, y * SCALE, (x + w) * SCALE, (y + h) * SCALE

    for name, colour in (("galv", (156, 160, 158)), ("back", signs.BACK_GREY), ("paint", signs.PAINT_WHITE),
                         ("red", RED), ("white", WHITE), ("lens", LENS_OFF), ("target", BLACK)):
        x0, y0, x1, y1 = box(name)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=colour)
    # A lamp that's off: dark red, a little lighter where the sky catches it.
    x0, y0, x1, y1 = box("lens")
    w = x1 - x0
    d.ellipse([x0 + 0.24 * w, y0 + 0.14 * w, x0 + 0.76 * w, y0 + 0.5 * w], fill=(104, 24, 26))
    # The crossbuck's blades, each word split where they cross.
    european, american = european_signs.is_one(look), look == american_signs.AMERICAN
    no_words = european or american_signs.is_one(look) and not american
    for name, words in (("railway", ("RAIL", "ROAD" if american else "WAY")), ("crossing", ("CROSS", "ING"))):
        x0, y0, x1, y1 = box(name)
        w, h = x1 - x0, y1 - y0
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=RED if no_words else WHITE)
        if no_words:
            d.rectangle([x0 + 0.2 * h, y0 + 0.2 * h, x1 - 0.2 * h, y1 - 0.2 * h], fill=WHITE)
            continue
        signs._text(d, (x0 + 0.05 * w, y0 + 0.14 * h, x0 + 0.39 * w, y1 - 0.14 * h), words[0], BLACK)
        signs._text(d, (x0 + 0.61 * w, y0 + 0.14 * h, x1 - 0.05 * w, y1 - 0.14 * h), words[1], BLACK)
    faces = signs.atlas(look)
    fw, fh = faces.image.size
    for name in ("stop", "give_way"):
        u0, v0, u1, v1 = faces.cells[name]
        x0, y0, x1, y1 = box(name)
        face = faces.image.crop((round(u0 * fw), round(v0 * fh), round(u1 * fw), round(v1 * fh)))
        big.paste(face.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS), (x0, y0))

    def panel(name):
        x0, y0, x1, y1 = box(name)
        m = round(0.02 * (x1 - x0))
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=BLACK)
        d.rectangle([x0 + m, y0 + m, x1 - 1 - m, y1 - 1 - m], fill=WHITE)
        return x0, y0, x1 - x0, y1 - y0

    x0, y0, w, h = panel("red_signal")
    for k, words in enumerate(("STOP ON", "RED SIGNAL")):
        signs._text(d, (x0 + 0.08 * w, y0 + (0.14 + 0.4 * k) * h, x0 + 0.92 * w, y0 + (0.46 + 0.4 * k) * h), words, BLACK)
    for count in (2, 3, 4):
        x0, y0, w, h = panel(f"tracks{count}")
        signs._text(d, (x0 + 0.3 * w, y0 + 0.1 * h, x0 + 0.7 * w, y0 + 0.55 * h), str(count), BLACK)
        signs._text(d, (x0 + 0.1 * w, y0 + 0.62 * h, x0 + 0.9 * w, y0 + 0.88 * h), "TRACKS", BLACK)
    # The warnings: a yellow diamond, black-edged, with two signals or the road crossed by a line.
    for name in ("ahead_signals", "ahead_tracks"):
        x0, y0, x1, y1 = box(name)
        w = x1 - x0
        if european:
            european_signs.ahead_face(d, (x0, y0, x1, y0 + round(w * math.sqrt(3) / 2)), gates=name == "ahead_signals")
            continue
        if american:
            american_signs.railroad_face(d, (x0, y0, x1, y1))
            continue
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, w / 2
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=YELLOW)
        for r, colour in ((0.95, BLACK), (0.90, YELLOW)):
            d.polygon([(cx, cy - r * half), (cx + r * half, cy), (cx, cy + r * half), (cx - r * half, cy)], fill=colour)
        if name == "ahead_signals":
            t = 0.045 * w
            d.rectangle([cx - t / 2, cy - 0.26 * w, cx + t / 2, cy + 0.3 * w], fill=BLACK)
            d.rectangle([cx - 0.15 * w, cy - t / 2, cx + 0.15 * w, cy + t / 2], fill=BLACK)
            for side in (-1, 1):
                x = cx + side * 0.17 * w
                d.ellipse([x - 0.105 * w, cy - 0.105 * w, x + 0.105 * w, cy + 0.105 * w], fill=BLACK)
                d.ellipse([x - 0.07 * w, cy - 0.07 * w, x + 0.07 * w, cy + 0.07 * w], fill=RED)
        else:
            d.rectangle([cx - 0.05 * w, cy - 0.3 * w, cx + 0.05 * w, cy + 0.3 * w], fill=BLACK)
            for side in (-1, 1):
                y = cy + side * 0.05 * w
                d.rectangle([cx - 0.3 * w, y - 0.012 * w, cx + 0.3 * w, y + 0.012 * w], fill=BLACK)
            for k in range(-4, 5):
                if k:
                    x = cx + k * 0.066 * w
                    d.rectangle([x - 0.012 * w, cy - 0.09 * w, x + 0.012 * w, cy + 0.09 * w], fill=BLACK)
    img = big.resize((ATLAS_PX, ATLAS_PX), Image.Resampling.LANCZOS)
    cells = {name: (x / ATLAS_PX, y / ATLAS_PX, (x + w) / ATLAS_PX, (y + h) / ATLAS_PX)
             for name, (x, y, w, h) in CELLS.items()}
    if european:  # a triangle's cell is as tall as it is
        for name in ("ahead_signals", "ahead_tracks"):
            x0, y0, x1, y1 = cells[name]
            cells[name] = (x0, y0, x1, y0 + (y1 - y0) * math.sqrt(3) / 2)
    return signals.Atlas(img, cells, {})


def materials(used: set[str]) -> dict[str, Material]:
    """This module's materials among `used` (the guard rails' steel, `rail`, and the bridges' ballast are the mesh
    stage's own)."""
    dull = {"ksAmbient": 0.36, "ksDiffuse": 0.44, "ksSpecular": 0.01, "ksSpecularEXP": 15.0}
    out = {name: Material(name, texture=name, properties=dict(dull)) for name in (*SLEEPER_KINDS.values(), RUST)}
    out |= {name: Material(name, texture=name, kind="alpha_blend", properties=dict(dull)) for name in (FLUSH, FLUSH_OLD)}
    paint = signs.KN5_PROPERTIES
    out |= {mine: Material(mine, TEXTURE, properties=dict(paint[theirs]), night_diffuse=signs.NIGHT_DIFFUSE.get(theirs))
            for mine, theirs in ((MATERIAL, signs.MATERIAL), (RETRO_MATERIAL, signs.RETRO_MATERIAL),
                                 (PAINT_MATERIAL, signs.PAINT_MATERIAL))}
    return {name: m for name, m in out.items() if name in used}
