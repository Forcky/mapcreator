"""Stop lines and pedestrian crossing lines at the traffic signals (`core.signals`), and the road's own centre line
stopped short of them.

**Where** (`plan`, the mesh stage, before the road is drawn), at each signalised site the route runs through:
- **The crossing lines** on each leg with pedestrian lanterns (`signals.pedestrian_legs`): two broken lines CROSSWALK_M
  apart, round the crossing OpenStreetMap maps on that leg, and never nearer the junction than CLEAR_M from the side
  roads' carriageways. With none mapped there, right at that distance.
- **The stop line** on each leg traffic may drive in along, SETBACK_M before the crossing lines, across the half of the
  road that traffic uses (keeping left), or all of a one-way road. Where the mapped signal node is further back, by up
  to MAPPED_BACK_M, the line is there: OSM's signal nodes are at the stop lines.
- Where the route turns at the junction, a line moves out to where the road runs straight (STRAIGHT_DEG), by at most
  MAX_OUT_M, or isn't painted.
- **On the side roads** with a stub (`core.stubs`), the same, measured from the route's edge.

**Between a site's lines the road has no centre line** (`rows`, which `mesh.ribbon_meshes` takes with the rows of the
lanes mapped one by one): it ran through the junction. Mapped lanes (`core.lane_marks`) now run up to the lines, not
only to the mouth of the junction's corners (`lane_ends`).

**Sizes:** Austroads' AP-R578-18 (Harmonisation of Pavement Markings, 2018): a stop line 450 mm wide at signals, crossing
lines 150 mm wide in 1 m segments with 300 mm gaps. States' older lines differ (stop lines of 300 mm in New South Wales,
Queensland and Tasmania and 600 mm in Victoria). How far apart the crossing lines are and how far before them a stop
line is aren't given there: estimates.

**Paint only:** visual, in the lane arrows' material, LIFT_M over the road.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely

from mapcreator.core import lane_marks, signals
from mapcreator.core.scene import LocalFrame, Mesh

FORMAT_VERSION = 1

STOP_W_M = 0.45
LINE_W_M = 0.15
SEGMENT_M = 1.0
GAP_M = 0.3
CROSSWALK_M = 2.7  # between the crossing lines' middles (estimate)
SETBACK_M = 1.0  # the stop line's near edge, before the crossing's outer line (estimate)
CLEAR_M = 0.5  # the inner crossing line, or a stop line with no crossing, this far from the road it's beside (estimate)
MAPPED_BACK_M = 12.0  # a mapped stop line this much further back than ours is taken
EDGE_M = 0.45  # paint stops this far from the road's edge: a kerbed road's channel
STRAIGHT_DEG = 8.0  # the road turns less than this over STRAIGHT_M where a line is painted
STRAIGHT_M = 6.0
MAX_OUT_M = 15.0
MAX_MOUTH_M = 30.0  # a side road crossing the route's edge over more than this has no kerb line to keep off
SIDE_LIFT_M = 0.02  # on a side road, whose surface is only read at the paint's corners
STEP_M = 0.5  # and how far apart those are
MAX_DROP_M = 0.5  # paint this far off the junction's height, plus the side road's slope, isn't on it (a deck above)
MESH_PREFIX = lane_marks.MESH_PREFIX + "S"

# What ATTRIBUTION.txt says of a track with them.
ATTRIBUTION_NOTE = ("The stop and crossing lines at traffic signals follow OpenStreetMap's signals and crossings. Where one "
                    "isn't mapped, its place is estimated.")


@dataclass
class Built:
    meshes: list[Mesh]
    stats: dict
    records: list = field(default_factory=list)


# =====================================================================================================================
# Where: before the road is drawn
# =====================================================================================================================

def _clear_of(centre: float, half: float, way: int, spans: Sequence[tuple[float, float]]) -> float:
    """`centre` moved along `way` (+1 or -1) until the paint `half` either side is CLEAR_M off every span; left where
    it is when that takes it over MAX_OUT_M."""
    at = centre
    while abs(at - centre) <= MAX_OUT_M:
        hit = [sp for sp in spans if at - half < sp[1] + CLEAR_M - 1e-6 and at + half > sp[0] - CLEAR_M + 1e-6]
        if not hit:
            return at
        at = max(sp[1] for sp in hit) + CLEAR_M + half if way > 0 else min(sp[0] for sp in hit) - CLEAR_M - half
    return centre


def _straight(at: float, way: int, s: np.ndarray, heading: np.ndarray) -> float | None:
    """The first station from `at` along `way` where the road runs straight for STRAIGHT_M further out."""
    turn = np.unwrap(heading)
    for out in np.arange(0.0, MAX_OUT_M + 0.1, 0.5):
        a, b = at + way * out, at + way * (out + STRAIGHT_M)
        if not (s[0] <= a <= s[-1] and s[0] <= b <= s[-1]):
            return None
        if abs(float(np.interp(a, s, turn) - np.interp(b, s, turn))) <= math.radians(STRAIGHT_DEG):
            return a
    return None


def plan(sites: Sequence[dict], s, heading, mouths: Sequence, station_of, *, crossings: Sequence[float] = (),
         unsealed=None) -> list[dict]:
    """The lines on the route at each of `sites` (signals.json), as stations: {"site", "node", "station_m", "before",
    "after"}, an end being {"crosswalk_m" (the middle), "stop_m" (the middle), "end_m"} or None. `mouths`: the side
    roads' bare carriageways on the centreline (`junctions.mouths`, no margin and no stubs); `crossings`: the stations of
    the crossings mapped on the route; `unsealed`: the stations with no paint."""
    s, heading = np.asarray(s, float), np.asarray(heading, float)
    # A road running beside the route, or leaving it at a shallow angle, crosses its edge over a long way: not a corner.
    spans = [(m.s0, m.s1) for m in mouths if m.s1 - m.s0 <= MAX_MOUTH_M]
    out = []
    for site in sites:
        at = station_of(site)
        walked = {id(leg) for leg in signals.pedestrian_legs(site)}
        rec = {"site": site["id"], "node": site["node"], "station_m": round(at, 2), "before": None, "after": None}
        near = [sp for sp in spans if sp[0] - 1.0 <= at <= sp[1] + 1.0]
        for end, way in (("before", -1), ("after", 1)):
            leg = next((x for x in site["legs"] if x.get("route") == end), None)
            mid_block = site["kind"] == "mid_block"
            if leg is None:
                continue
            half = (CROSSWALK_M + LINE_W_M) / 2
            edge = at if mid_block or not near else (min(sp[0] for sp in near) if way < 0 else max(sp[1] for sp in near))
            walk = None
            if mid_block:
                walk = at
            elif id(leg) in walked:
                mapped = [c for c in crossings if 0.5 < way * (c - at) <= signals.LEG_CROSSING_M]
                first = edge + way * (CLEAR_M + half)
                walk = _clear_of(way * max([way * first, *([min(way * c for c in mapped)] if mapped else [])]),
                                 half, way, spans)
                walk = _straight(walk, way, s, heading)
            if walk is not None:
                outer = walk + way * half
                stop = outer + way * (SETBACK_M + STOP_W_M / 2)
            elif id(leg) in walked and not mid_block:
                continue
            else:
                outer = edge
                stop = _straight(_clear_of(edge + way * (CLEAR_M + STOP_W_M / 2), STOP_W_M / 2, way, spans), way, s,
                                 heading)
            if not leg.get("inbound"):
                stop = None
            elif leg.get("stop_m") and stop is not None:
                mapped_stop = way * (at + way * float(leg["stop_m"]))
                if way * stop < mapped_stop <= way * stop + MAPPED_BACK_M:
                    stop = way * mapped_stop
            last = stop + way * STOP_W_M / 2 if stop is not None else outer
            if not s[0] + 1.0 <= last <= s[-1] - 1.0:
                continue
            i = int(np.argmin(np.abs(s - last)))
            if unsealed is not None and bool(np.asarray(unsealed, bool)[i]):
                continue
            rec[end] = {"crosswalk_m": None if walk is None else round(float(walk), 2),
                        "stop_m": None if stop is None else round(float(stop), 2), "end_m": round(float(last), 2)}
        if rec["before"] or rec["after"]:
            out.append(rec)
    return out


def _ends(rec: dict) -> tuple[float, float]:
    """The stretch between a site's outermost lines; up to the junction itself on an end with none."""
    return (rec["before"]["end_m"] if rec["before"] else rec["station_m"],
            rec["after"]["end_m"] if rec["after"] else rec["station_m"])


def rows(planned: Sequence[dict], s) -> np.ndarray:
    """The stations between each site's lines, where the road has no centre line. The road's row outside each line is
    taken too, as the paint only stops between two rows."""
    s = np.asarray(s, float)
    out = np.zeros(len(s), bool)
    for rec in planned:
        a, b = _ends(rec)
        out[max(int(np.searchsorted(s, a, side="right")) - 1, 0):int(np.searchsorted(s, b)) + 1] = True
    return out


def lane_ends(planned: Sequence[dict], s, in_mouth, others) -> np.ndarray:
    """`in_mouth` (where no lane line is painted) with the sites' own ends: blocked between their lines, and open from
    each back to where the junction's corners start, but for the stations in `others`' mouths (another junction's, a
    ramp's, a ring's)."""
    s, out = np.asarray(s, float), np.array(in_mouth, bool)
    for rec in planned:
        a, b = _ends(rec)
        for end, way in ((rec["before"], -1), (rec["after"], 1)):
            if end is None:
                continue
            i = int(np.searchsorted(s, end["end_m"], side="right")) - 1 if way < 0 else int(np.searchsorted(s, end["end_m"]))
            while 0 <= i < len(s) and out[i] and not others[i] and abs(s[i] - rec["station_m"]) <= 2 * MAX_OUT_M + MAPPED_BACK_M:
                out[i] = False
                i += way
        out |= (s > a) & (s < b)
    return out


# =====================================================================================================================
# Painting
# =====================================================================================================================

def _dashes(a: float, b: float) -> list[tuple[float, float]]:
    """The segments of a broken line from `a` to `b`, centred, with a segment at each end."""
    n = int((b - a + GAP_M) // (SEGMENT_M + GAP_M))
    if n < 1:
        return []
    start = (a + b - n * SEGMENT_M - (n - 1) * GAP_M) / 2
    return [(start + k * (SEGMENT_M + GAP_M), start + k * (SEGMENT_M + GAP_M) + SEGMENT_M) for k in range(n)]


def build(planned: Sequence[dict], sites: Sequence[dict], rb, s, frame: LocalFrame, *, mouths: Sequence = (),
          road_height=None, dividers: Sequence = ()) -> Built:
    """The lines of `planned` on the ribbon `rb`, and the side roads' at the same `sites` on their stubs: `mouths` are
    those with one (`junctions.Mouth`, its outline set), `road_height(e, n)` their surface. `dividers`: (from, to,
    offset(stations)) of the line between opposing lanes, where the lanes are mapped one by one; elsewhere it's the
    middle of the road."""
    s = np.asarray(s, float)
    stats = {"sites": 0, "stop_lines": 0, "crosswalks": 0, "side_stop_lines": 0, "side_crosswalks": 0}
    if not planned:
        return Built([], stats)
    surf = lane_marks._Surface(rb, s)
    left, right = surf.off[:, -1], -surf.off[:, 0]
    paint = lane_marks.Paint()
    side_paint = lane_marks.Paint()
    by_id = {site["id"]: site for site in sites}
    records = []

    def bar(at: float, width: float, a: float, b: float):
        lane_marks.lay(surf, shapely.box(at - width / 2, a, at + width / 2, b), lambda t: np.zeros(len(t)), paint.put)

    def middle(at: float) -> float:
        for a, b, offset in dividers:
            if a - MAX_OUT_M <= at <= b + MAX_OUT_M:
                return float(offset(np.array([min(max(at, a), b)]))[0])
        return float(np.interp(at, s, (left - right) / 2))

    for rec in planned:
        site = by_id[rec["site"]]
        done = {**rec, "sides": []}
        for end, way in (("before", -1), ("after", 1)):
            line = rec[end]
            leg = next((x for x in site["legs"] if x.get("route") == end), None)
            if line is None:
                continue
            if line["crosswalk_m"] is not None:
                for at in (line["crosswalk_m"] - CROSSWALK_M / 2, line["crosswalk_m"] + CROSSWALK_M / 2):
                    for a, b in _dashes(EDGE_M - float(np.interp(at, s, right)), float(np.interp(at, s, left)) - EDGE_M):
                        bar(at, LINE_W_M, a, b)
                stats["crosswalks"] += 1
            if line["stop_m"] is not None:
                at = line["stop_m"]
                lo, hi = EDGE_M - float(np.interp(at, s, right)), float(np.interp(at, s, left)) - EDGE_M
                if leg.get("outbound", True):  # two-way: traffic towards the junction keeps left
                    lo, hi = (middle(at), hi) if way < 0 else (lo, middle(at))
                if hi - lo > 1.0:
                    bar(at, STOP_W_M, lo, hi)
                    stats["stop_lines"] += 1
        if site["kind"] == "junction" and road_height is not None:
            for m in mouths:
                got = _side(site, m, surf, road_height, side_paint)
                if got is not None:
                    done["sides"].append({"junction": m.junction.get("id"), **got})
                    stats["side_crosswalks"] += got["crosswalk_m"] is not None
                    stats["side_stop_lines"] += got["stop_m"] is not None
        stats["sites"] += 1
        records.append(done)
    return Built(paint.meshes(frame, f"{MESH_PREFIX}0", lane_marks.LIFT_M)
                 + side_paint.meshes(frame, f"{MESH_PREFIX}1", SIDE_LIFT_M), stats, records)


def _side(site: dict, m, surf, road_height, paint) -> dict | None:
    """A side road's lines, if it's one of the site's legs: on its stub, `d` metres along it from the junction."""
    if int(m.junction["node"]) != int(site["node"]) or m.outline is None:
        return None
    line = np.asarray(m.line, float)
    run = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    if run[-1] < 5.0:
        return None

    def at(d: float) -> tuple[np.ndarray, np.ndarray]:
        p = np.array([np.interp(d, run, line[:, 0]), np.interp(d, run, line[:, 1])])
        q = np.array([np.interp(d + 2.0, run, line[:, 0]), np.interp(d + 2.0, run, line[:, 1])])
        back = np.array([np.interp(d - 2.0, run, line[:, 0]), np.interp(d - 2.0, run, line[:, 1])])
        return p, signals._unit(q - back)

    heading = math.atan2(*at(min(8.0, run[-1] / 2))[1][::-1])
    legs = [x for x in site["legs"] if x.get("route") is None and "heading" in x
            and signals._angle((math.cos(x["heading"]), math.sin(x["heading"])),
                               (math.cos(heading), math.sin(heading))) < signals.LEG_ANGLE_DEG]
    if not legs:
        return None
    # Where it leaves the route's own surface.
    near = np.abs(surf.s - m.station_m) <= 40.0
    edge = shapely.Polygon(np.vstack([surf.p[near, 0, :2], surf.p[near, -1, :2][::-1]])).buffer(0)
    ds = np.arange(0.0, min(run[-1], 30.0), 0.25)
    on = shapely.contains_xy(edge, np.interp(ds, run, line[:, 0]), np.interp(ds, run, line[:, 1]))
    out_at = float(ds[on].max()) + 0.25 if on.any() else 0.0
    ground = float(surf.at([m.station_m], [0.0])[0, 2])
    half = (CROSSWALK_M + LINE_W_M) / 2
    walked = {id(leg) for leg in signals.pedestrian_legs(site)}
    walk = None
    first = out_at + CLEAR_M + half
    if any(id(leg) in walked for leg in legs):
        mapped = [float(leg["crossing_m"]) for leg in legs if leg.get("crossing_m")]
        walk = max(first, min(mapped)) if mapped else first
    outer = walk + half if walk is not None else out_at + CLEAR_M
    stop = None
    if any(leg.get("inbound") for leg in legs):
        stop = outer + (SETBACK_M if walk is not None else 0.0) + STOP_W_M / 2
        for leg in legs:
            if leg.get("inbound") and leg.get("stop_m") and stop < float(leg["stop_m"]) <= stop + MAPPED_BACK_M:
                stop = float(leg["stop_m"])
    if max(walk or 0.0, stop or 0.0) > run[-1] - 3.0:
        return None
    outbound = any(leg.get("outbound", True) for leg in legs)

    def across(d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None:
        """The road across its line `d` along it: the point on the line, along, across (to the left looking out), and
        how far its paving reaches either side."""
        p, u = at(d)
        v = np.array([-u[1], u[0]])
        cut = shapely.intersection(m.outline, shapely.LineString([p - v * 25.0, p + v * 25.0]))
        part = next((g for g in shapely.get_parts(cut) if shapely.distance(g, shapely.Point(p)) < 0.5), None)
        if part is None or part.geom_type != "LineString":
            return None
        o = (np.asarray(part.coords) - p) @ v
        return p, u, v, float(o.min()) + EDGE_M, float(o.max()) - EDGE_M

    def bar(d: float, width: float, pick) -> int:
        got = across(d)
        if got is None:
            return 0
        p, u, v, lo, hi = got
        n = 0
        for a, b in pick(lo, hi):
            n += paint.grid(p, u, v, width, a, b, road_height, ground, MAX_DROP_M + 0.15 * d, STEP_M)
        return n

    painted = {"crosswalk_m": None, "stop_m": None}
    if walk is not None and sum(bar(d, LINE_W_M, _dashes) for d in (walk - CROSSWALK_M / 2, walk + CROSSWALK_M / 2)):
        painted["crosswalk_m"] = round(walk, 2)

    def inbound_half(lo: float, hi: float) -> list[tuple[float, float]]:
        """Traffic towards the junction keeps left, which is the right looking out."""
        hi = 0.0 if outbound else hi
        return [(lo, hi)] if hi - lo > 1.0 else []

    if stop is not None and bar(stop, STOP_W_M, inbound_half):
        painted["stop_m"] = round(stop, 2)
    return painted if painted["crosswalk_m"] is not None or painted["stop_m"] is not None else None
