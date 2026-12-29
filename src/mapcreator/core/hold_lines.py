"""The lines traffic holds at where it gives way or stops, away from traffic signals (those are `core.signal_lines`).

**Where** (`build`, the mesh stage, on the road as built):
- **At a roundabout the route drives** (`core.roundabouts`): a give way line across the traffic coming in, on each leg:
  the road the route arrives by and the one it leaves by, the other exits, and the side roads off the route's own part
  of the ring. Everyone entering one gives way, so nothing needs tagging. None at a ring with traffic signals.
- **At a GIVE WAY or STOP sign OpenStreetMap maps** (`core.signs`): on a side road, across its mouth; on the route,
  where the sign's node is, kept off the side roads' mouths. Never at an untagged mouth, as with the signs.

The line runs SETBACK_M outside the ring's outer edge, or the edge of the road it's for, across the half of the road the
incoming traffic keeps to, or all of a one-way road, out to EDGE_M from its paving's edge (its flares included, by at
most FLARE_M). A road that comes in at an angle has its line further back, by at most BACK_M, so that none of it is in
the traffic it's for.

**Another country's** give way lines, or its stop lines, may stand at every public side road (`unsigned`), and be of another size, or a row of
triangles: 0.4 to 0.6 m across their feet and 0.6 to 0.7 m tall, their points to the driver who gives way (the Protocol on
Road Markings to the European Agreement supplementing the Convention on Road Signs and Signals, 1973).

**Sizes:** Australia's, by Austroads' AP-R578-18 (Harmonisation of Pavement Markings, 2018), section 2.1.3: a give way line is broken, in
600 mm segments with 600 mm gaps, and at least 300 mm wide. A stop line away from signals is 300 mm wide in every state
that sets it by place (section 4.1.1). Main Roads Western Australia sets both 600 mm back from the line of the kerb.
Queensland's guide has a roundabout's along the edge of its circulating roadway, or up to 5 m back.

**Paint only:** visual, in the lane arrows' material, `signal_lines.SIDE_LIFT_M` over the road, whose height is read at
the paint's own points.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely

from mapcreator.core import junctions, lane_marks, signal_lines
from mapcreator.core.road_rules import GiveWay
from mapcreator.core.scene import LocalFrame, Mesh

FORMAT_VERSION = 1

WIDTH_M = 0.3  # a stop line's; a give way line's own size is its country's (`road_rules.GiveWay`)
SETBACK_M = 0.6
BACK_M = 5.0  # and further back than that by no more than this, where the road comes in at an angle
EDGE_M = signal_lines.EDGE_M  # paint stops this far from the paving's edge
FLARE_M = 3.0  # and no further out than this past the road's own half width
LEAST_M = 1.2  # a line shorter than this isn't painted: two segments don't fit
SIGNALS_M = 25.0  # a ring with signals this near its edge has their stop lines
REACH_M = 45.0  # how far up a leg its line may be
START_M = 6.0  # a leg of the route's is followed out from this far inside the ring, and its road read this far outside
STEP_M = signal_lines.STEP_M
MAX_DROP_M = signal_lines.MAX_DROP_M
MESH_NAME = lane_marks.MESH_PREFIX + "H0"

ONE_WAY = ("yes", "true", "1", "-1")

# What ATTRIBUTION.txt says of a track with them.
ATTRIBUTION_NOTE = ("The give way lines at roundabouts are drawn at every entry, and the give way and stop lines elsewhere "
                    "where OpenStreetMap has the sign. Their exact places are estimated.")


@dataclass
class Leg:
    """A road with a line: its centre `line` from the junction outwards, its `paving`, and the `crossed` ground the line
    stands outside of. `two_way`: traffic comes in on its own half only. `at_m`: paint there along `line` instead."""
    line: np.ndarray
    paving: shapely.Geometry
    crossed: shapely.Geometry | None
    half_m: float
    two_way: bool = True
    stop: bool = False
    at_m: float | None = None
    record: dict = field(default_factory=dict)


@dataclass
class Built:
    meshes: list[Mesh]
    stats: dict
    records: list = field(default_factory=list)


def _dashes(a: float, b: float, give_way: GiveWay = GiveWay()) -> list[tuple[float, float]]:
    """The segments of a give way line from `a` to `b`, centred, with a segment at each end."""
    segment, gap = give_way.segment_m, give_way.gap_m
    n = int((b - a + gap) // (segment + gap))
    start = (a + b - n * segment - (n - 1) * gap) / 2
    return [(start + k * (segment + gap), start + k * (segment + gap) + segment) for k in range(n)]


def _leaves(line: np.ndarray, run: np.ndarray, ground: shapely.Geometry) -> float | None:
    """How far along `line` it leaves `ground` for the last time within REACH_M; None if it never does."""
    d = np.arange(0.0, min(run[-1], REACH_M), 0.1)
    on = shapely.contains_xy(ground, np.interp(d, run, line[:, 0]), np.interp(d, run, line[:, 1]))
    if not on.any():
        return 0.0
    last = int(np.flatnonzero(on)[-1])
    return None if last >= len(d) - 1 else float(d[last]) + 0.1


def _lay(leg: Leg, height, paint: lane_marks.Paint, give_way: GiveWay = GiveWay()) -> float | None:
    """Paints a leg's line; how far along it that is, or None where there's no room."""
    line = np.asarray(leg.line, float)[:, :2]
    line = line[np.concatenate([[True], np.hypot(*np.diff(line, axis=0).T) > 1e-6])]
    if len(line) < 2:
        return None
    run = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])

    def point(m: float) -> np.ndarray:
        return np.array([np.interp(m, run, line[:, 0]), np.interp(m, run, line[:, 1])])

    def across(d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None:
        """The line `d` along the leg: a point on it, along, across (to the left looking out, so traffic coming in is on
        the right), and where it starts and ends across."""
        if not 0.0 <= d <= run[-1] - 1.0:
            return None
        p, u = point(d), point(min(d + 2.0, run[-1])) - point(max(d - 1.0, 0.0))
        u /= max(float(np.hypot(*u)), 1e-9)
        left = np.array([-u[1], u[0]])
        cut = shapely.intersection(leg.paving, shapely.LineString([p - left * 30.0, p + left * 30.0]))
        part = next((g for g in shapely.get_parts(cut) if g.geom_type == "LineString"
                     and shapely.distance(g, shapely.Point(p)) < 0.3), None)
        if part is None:
            return None
        o = (np.asarray(part.coords) - p) @ left
        return (p, u, left, max(float(o.min()), -leg.half_m - FLARE_M) + EDGE_M,
                0.0 if leg.two_way else min(float(o.max()), leg.half_m + FLARE_M) - EDGE_M)

    d, got = leg.at_m, None
    if d is not None:
        got = across(d)
    else:
        out = _leaves(line, run, leg.crossed)
        for back in np.arange(0.0, BACK_M + 0.1, 0.25) if out is not None else ():
            d = out + SETBACK_M + WIDTH_M / 2 + float(back)
            got = across(d)
            if got is None:
                break
            p, u, left, a, b = got  # a road that comes in at an angle has its line back until all of it is outside
            if not shapely.intersects(leg.crossed, shapely.LineString([p + left * a, p + left * b])):
                break
            got = None
    if got is None:
        return None
    p, u, left, a, b = got
    ground = float(np.asarray(height(p[:1], p[1:]), float)[0])
    if b - a < LEAST_M or not math.isfinite(ground):
        return None
    if leg.stop:
        n = paint.grid(p, u, left, WIDTH_M, a, b, height, ground, MAX_DROP_M, STEP_M)
    elif give_way.triangles:  # their feet on the junction's side, where the line would have been
        n = sum(paint.triangle(p + u * (give_way.width_m - WIDTH_M) / 2 + left * (x + y) / 2, u, left, y - x,
                               give_way.width_m, height, ground, MAX_DROP_M) for x, y in _dashes(a, b, give_way))
    else:  # further rows behind the first, away from the junction
        n = sum(paint.grid(p + u * row * (give_way.width_m + give_way.apart_m), u, left, give_way.width_m, x, y, height,
                           ground, MAX_DROP_M, STEP_M)
                for row in range(give_way.rows) for x, y in _dashes(a, b, give_way))
    return round(float(d), 2) if n else None


def build(legs: Sequence[Leg], height, frame: LocalFrame, give_way: GiveWay = GiveWay()) -> Built:
    """The lines of `legs`; `height(e, n)`: the road as built."""
    paint = lane_marks.Paint()
    stats = {"give_way_lines": 0, "stop_lines": 0, "left_out": 0}
    records = []
    for leg in legs:
        at = _lay(leg, height, paint, give_way)
        if at is None:
            stats["left_out"] += 1
            continue
        stats["stop_lines" if leg.stop else "give_way_lines"] += 1
        records.append({**leg.record, "kind": "stop" if leg.stop else "give_way", "d_m": at})
    return Built(paint.meshes(frame, MESH_NAME, signal_lines.SIDE_LIFT_M), stats, records)


# =====================================================================================================================
# The legs
# =====================================================================================================================

def both_ways(tags: dict | None) -> bool:
    return str((tags or {}).get("oneway") or "") not in ONE_WAY


def ring_ground(mapped: dict, drawn: dict) -> shapely.Geometry:
    """The ground inside a ring's outer edge: its mapped line (junctions.json's `ring`), out by half its width."""
    return shapely.Polygon(np.asarray(mapped["ring"], float)[:, :2]).buffer(0).buffer(max(drawn["width_m"]) / 2)


def paving(left, right, s, at_m: float) -> shapely.Geometry:
    """The route's paving within REACH_M of a station, from the edges of each of its rows."""
    near = np.flatnonzero(np.abs(np.asarray(s, float) - at_m) <= REACH_M)
    left, right = np.asarray(left, float)[near, :2], np.asarray(right, float)[near, :2]
    quads = shapely.polygons(np.stack([left[:-1], left[1:], right[1:], right[:-1]], axis=1))
    return shapely.union_all(shapely.buffer(quads, 0.01))


def ring_legs(mapped: dict, drawn: dict, xy, s, half_left, half_right, road, *, two_way, sealed,
              mouths: Sequence = (), signals: Sequence = ()) -> list[Leg]:
    """The legs of the ring `drawn` (roundabouts.json's record, `mapped` being junctions.json's): the route's two, its
    own exits and the side roads of `mouths` (`junctions.Mouth`, with their stubs' outlines) off the route's part of it.
    `road(station)`: the route's paving there (`paving`); `two_way` and `sealed`: by station; `signals`: the traffic
    signals' places."""
    ring = ring_ground(mapped, drawn)
    if len(signals) and (shapely.distance(ring, shapely.points(np.asarray(signals, float))) < SIGNALS_M).any():
        return []
    xy, s = np.asarray(xy, float)[:, :2], np.asarray(s, float)
    outline = shapely.Polygon(drawn["outline"]).buffer(0)
    joins, leaves = (junctions._station(xy, s, np.asarray(mapped["ring"][k], float)[:2], float(at)) for k, at in
                     zip(mapped["route_ring_index"], (drawn["mouth"]["from_m"], drawn["mouth"]["to_m"])))
    inside = min(START_M, (leaves - joins) / 2)
    out = []
    for end, way, at in (("arriving", -1, joins), ("leaving", 1, leaves)):
        i = int(np.argmin(np.abs(s - (at + way * START_M))))
        k = int(np.argmin(np.abs(s - (at - way * inside))))
        rows = np.arange(k, k + way * int(REACH_M), way)
        rows = rows[(rows >= 0) & (rows < len(s))]
        # Where it's one-way, only the road the route arrives by has traffic coming in along it.
        if len(rows) < 3 or not sealed[i] or (way > 0 and not two_way[i]):
            continue
        out.append(Leg(xy[rows], shapely.union(road(at), outline), ring, float(max(half_left[i], half_right[i])),
                       bool(two_way[i]), record={"on": "route", "roundabout": drawn["id"], "leg": end}))
    for sp in drawn.get("splitters") or []:  # the other carriageway of a divided road: traffic comes in along one end's
        if sp["end"] == "leaving":
            a, b = (np.asarray(sp[k], float)[:, :2] for k in ("inner", "outer"))
            t = np.linspace(0.0, 1.0, 40)[:, None]
            line = sum(shapely.get_coordinates(shapely.line_interpolate_point(shapely.LineString(e), t[:, 0],
                                                                              normalized=True)) for e in (a, b)) / 2
            out.append(Leg(line, shapely.union(shapely.Polygon(sp["paved"]).buffer(0), ring), ring,
                           float(sp["width_m"]) / 2, False,
                           record={"on": "other_carriageway", "roundabout": drawn["id"], "leg": "leaving"}))
    of = {j["id"]: j for j in drawn.get("exit_junctions") or []}
    for st in drawn.get("exits") or []:
        j = of.get(st["junction"])
        if j is None or st.get("surface") != "sealed" or not both_ways(j.get("tags")):
            continue  # a one-way exit's direction isn't kept, so it has no line
        out.append(Leg(np.asarray(j["line"], float), shapely.union(shapely.Polygon(st["outline"]).buffer(0), ring), ring,
                       float(st["width_m"]) / 2, record={"on": "exit", "roundabout": drawn["id"], "junction": j["id"]}))
    near = ring.buffer(3.0)
    for m in mouths:
        j = m.junction
        if m.outline is None or j.get("surface_class") != "sealed" or not both_ways(j.get("tags")) \
                or not shapely.contains_xy(near, *np.asarray(j["xy"], float)[:2]):
            continue
        out.append(Leg(np.asarray(m.line, float), shapely.union(m.outline, ring), ring, float(m.half_m),
                       record={"on": "side_road", "roundabout": drawn["id"], "junction": j["id"]}))
    return out


RANK = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "road")


def unsigned(found: Sequence[dict], signs: Sequence[dict], runs: Sequence[dict], run_at, lower_only: bool = False,
             kind: str = "give_way", signals: Sequence = ()) -> list[dict]:
    """A give way (or a stop, by `kind`) at the mouth of each public side road that has no sign mapped, as signs.json would
    have one, but for a road of a higher class than the route's own there: the route joins that one. None where traffic
    only leaves the route by it, nor within SIGNALS_M of the traffic `signals`. `lower_only`: nor for one of the same
    class. `run_at(at_m)`: the route's run there."""
    have = {r.get("junction") for r in signs if r["kind"] in ("give_way", "stop") and r["on"] == "side_road"}
    out = []
    for j in found:
        side, own = (str((t.get("tags") or {}).get("highway") or "").removesuffix("_link")
                     for t in (j, runs[run_at(float(j["at_m"]))]))
        if j.get("flow") == "out" or any(math.dist(j["xy"], at) < SIGNALS_M for at in signals):
            continue
        if j.get("id") not in have and side in RANK and (
                own not in RANK or RANK.index(side) >= RANK.index(own) + int(lower_only)):
            out.append({"kind": kind, "on": "side_road", "junction": j.get("id"), "at_m": j["at_m"], "xy": j.get("xy")})
    return out


def sign_legs(signs: Sequence[dict], mouths: Sequence, xy, s, heading, half_left, half_right, road, *, two_way, sealed,
              taken: Sequence = ()) -> list[Leg]:
    """The legs with a mapped GIVE WAY or STOP sign (signs.json's `signs`), but for the junctions in `taken`."""
    xy, s = np.asarray(xy, float)[:, :2], np.asarray(s, float)
    by_id = {m.junction.get("id"): m for m in mouths if m.outline is not None}
    out, seen = [], set()
    for sign in signs:
        if sign["kind"] not in ("give_way", "stop"):
            continue
        jid, stop = sign.get("junction"), sign["kind"] == "stop"
        if sign["on"] == "side_road":
            m = by_id.get(jid)
            if m is None or jid in seen or jid in taken or m.junction.get("surface_class") != "sealed":
                continue
            seen.add(jid)
            route = road(m.station_m)
            out.append(Leg(np.asarray(m.line, float), shapely.union(m.outline, route), route, float(m.half_m),
                           both_ways(m.junction.get("tags")), stop, record={"on": "side_road", "junction": jid}))
            continue
        mapped = junctions._station(xy, s, np.asarray(sign["xy"], float)[:2], float(sign["at_m"]))
        i = int(np.argmin(np.abs(s - mapped)))
        ahead = math.cos(float(sign["travel"]) - float(heading[i])) > 0
        way = -1 if ahead else 1  # from the junction out to where its traffic comes from
        at = mapped
        for _ in range(4):  # back off every mouth it's in, as far as a sign's node may be from its junction
            hit = next((m for m in mouths if m.s0 - SETBACK_M < at + way * 1e-6 < m.s1 + SETBACK_M), None)
            if hit is None:
                break
            at = hit.s0 - SETBACK_M - WIDTH_M / 2 if way < 0 else hit.s1 + SETBACK_M + WIDTH_M / 2
        i = int(np.argmin(np.abs(s - at)))
        rows = np.arange(i - way * 5, i + way * 10, way)
        if abs(at - mapped) > signal_lines.MAX_OUT_M or rows.min() < 0 or rows.max() >= len(s) \
                or not sealed[i]:
            continue
        out.append(Leg(xy[rows], road(at), None, float(max(half_left[i], half_right[i])), bool(two_way[i]), stop,
                       at_m=float(abs(at - s[rows[0]])), record={"on": "route", "junction": jid, "at_m": round(at, 1)}))
    return out
