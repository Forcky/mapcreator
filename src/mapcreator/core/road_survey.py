"""What a road authority's own survey says stands beside the route and how wide its lanes are: safety barriers, sealed
shoulders and lane widths, matched to the route's stations.

**Beside OpenStreetMap, never merged with it.** The route, its ways and their tags stay OSM's alone. A survey is a
database of its own, looked up by place, and each thing taken from it is one the build takes nothing else for from OSM
(`docs/data-sources.md`, "A road survey beside OpenStreetMap"):

- barriers: a route takes them all from its road authorities or all from OSM (`Barrier.traced`), never some of each. OSM's
  are read only where no authority's survey says a thing about the barriers beside the route;
- sealed shoulders: OSM's aren't read, so every one is the survey's or a rule's;
- the width of one lane: OSM has no tag the build reads for it (`section.LANE_WIDTH` is our own table). A road whose
  OSM `width` is tagged keeps it, and the number of lanes is always OSM's or the rule's, never the survey's;
- nothing from a survey goes into `centreline.geojson`, which is OSM's derivative.

**Two forms** (`Survey`), as authorities publish one or the other:

- `Stretch`: a length of road with what was coded for it: a barrier somewhere along it on this side or that, between
  these distances from the road's edge; a lane's width; a sealed shoulder's. Its line may be only its two ends (a
  survey every 100 m), with `length_m` along the road.
- `Barrier`: one barrier's own line, where it really stands. OSM's have this form too, but were drawn by eye over an
  aerial picture, beside a road drawn the same way, so how far each stands from the road is a guess (`beyond_edge`).

**Measured and estimated.** A distance or width is a (least, most) pair: equal where it was measured, a band where it
was coded. Any figure inside a band is ours, an estimate. Where a stretch's barrier starts and ends is an estimate too
(`rails`): the ground's slope decides (`roadside.rail_mask`), or the stretch's own ends.

**Matching** (`project`). Each piece of a stretch (PIECE_M) is matched by its two ends: both within MATCH_M of the
route, and as far apart along it as the piece is long. So a chord across a bend matches as well as a straight, and a
road crossing the route doesn't. A piece with one end on the route (where the route joins the road, or begins)
is followed from that end while it keeps beside the route. The nearest stretch wins a station; one carriageway of a
divided road (`one_way`) matches only a route driven its way.

A survey vehicle's position wanders under tall forest and between steep hills, by up to 150 m, while the distance it
has driven stays right. So where a survey gives each stretch's distance along its road (`road`, `at_m`), the unmatched
ones are placed by that distance from those matched (`_by_distance`), if the route stays within DRIFT_M of where the
survey puts them: between two matched stretches, where the route is as long between them as the road is; and past the
last one, where that holds all the way to the route's end. So a route that turns off the road takes nothing more of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.spatial import cKDTree

HELD_NOTE = ("Over gaps of up to 120 m in the road authority's record, the lanes' width is an estimate from the road either "
             "side.")
ATTRIBUTION_NOTE = (
    "The road authority's survey says which stretches of road have a safety barrier, on which side, of what kind, and "
    "roughly how far from the road; and how wide the lanes and the sealed shoulders are, as ranges. Where in its stretch "
    "each barrier starts and stops, and every exact distance and width inside those ranges, are estimates. The widest "
    "shoulders are drawn narrower than they are.")
MEASURED_NOTE = (
    "The lanes and the sealed shoulders are as wide as the road authority measured them, where it did, but the widest "
    "shoulders are drawn narrower than they are. How many lanes there are is OpenStreetMap's or an estimate.")
MAPPED_NOTE = "The safety barriers a road authority has mapped stand where it maps them; their heights and shapes are typical ones."
TRACED_NOTE = ("The safety barriers OpenStreetMap has beside the road stand where it maps them, at an estimated distance from the "
               "road; their heights and shapes are typical ones. A real barrier it doesn't have may be missing.")

# What a side's barrier can be. "none": surveyed, and none there. "end": a barrier starts or ends somewhere in the
# stretch, with a hazard left open. The rest are kinds of barrier.
NONE, END, RAIL, CONCRETE, WIRE = "none", "end", "rail", "concrete", "wire"
CODES = {NONE: 0, END: 1, RAIL: 2, CONCRETE: 3, WIRE: 4}
KINDS = (RAIL, CONCRETE, WIRE)
UNKNOWN = -1  # not surveyed

MATCH_M = 15.0  # how far a stretch's end may be from the centreline and still be on its road
PIECE_M = 100.0
LENGTH_SLACK = 0.25  # how far a piece's length along the route may be from its own, as a share of it...
LENGTH_SLACK_M = 10.0  # ...and this much more
DRIFT_M = 160.0  # how far off a stretch placed by its distance along its road may be
WHOLE = 0.15  # a stretch matched over its length, give or take this share of it, places the others of its road
CHAIN_SLACK, CHAIN_SLACK_M = 0.05, 20.0  # how near the route's length between two matched stretches is to the road's
BEARING_DEG = 30.0  # a piece matched by one end only runs within this of the route's bearing
SAMPLE_M = 2.0  # a mapped barrier's line is read this often
BARRIER_REACH_M = 15.0  # a mapped barrier further beyond the road's edge isn't this road's
BARRIER_BEARING_DEG = 35.0
BARRIER_GAP_M = 6.0  # samples of one line this close along the route are one barrier
TRACED_REACH_M = 8.0  # one of OSM's: 98 in 100 of those beside Australia's highways are within 7.1 m (Dec 2026)
TRACED_LEAST_M = 8.0  # less of one of OSM's than this beside the route is the end of a side road's
MIDDLE_M = 1.0  # one this near the road's own line, over most of its length, may be down its middle
JUMP = 1.0  # a barrier's distance from the road changes by less than this per metre along it: more is another barrier
END_M = 50.0  # how far a barrier runs into a stretch it ends in, where the ground doesn't say: half of it
FAR_M = 10.0  # a barrier coded as this far out or more isn't drawn: nothing says where it stands
STANDARD_M = 1.0  # beyond the road's edge: `roadside.RAIL_OFFSET_M`
CLOSE_M = 0.8  # one coded within 1 m of the edge
LANE_RUN_M = 30.0  # a measured lane width over less than this is a side road's, or a junction's...
LANE_GAP_M = 120.0  # ...and one missing over up to this is taken from the road either side
PAST_SHOULDER_M = 0.6  # behind a sealed shoulder
MOST_M = 5.0  # and no further out than this unless it was measured there
LEVEL_STEP_M = 0.5
FLARE_M = 10.0  # a barrier comes in to a bridge's parapet by 1 m over this
LEVEL_M = 0.6  # the ground a coded barrier stands on is within this of the road's edge in height
BANK_M = 0.2  # and what's just behind it (BACK_M) no more than this above it: it stands before a bank, not in it
BACK_M = 0.3
EASE_M = 20.0  # a barrier's distance from the road changes over this, not in a step


Band = tuple[float, float]


@dataclass(frozen=True)
class Side:
    """One side of a stretch: its barrier (NONE, END or one of KINDS; None where not surveyed), and in metres beyond the
    road's edge, (least, most), where the barrier stands and how wide the sealed shoulder is (0, 0 for none). `kerb`: whether
    the road's edge has a kerb; None where not surveyed."""
    barrier: str | None = None
    barrier_m: Band | None = None
    shoulder_m: Band | None = None
    kerb: bool | None = None


@dataclass(frozen=True)
class Stretch:
    """A length of road as surveyed. `left` and `right` are as seen going the way `line` is drawn; `one_way`: the line
    is one carriageway of a divided road, drawn the way its traffic goes. `lane_m`: one lane's width."""
    line: shapely.LineString
    left: Side = Side()
    right: Side = Side()
    lane_m: Band | None = None
    one_way: bool = False
    length_m: float | None = None  # along the road, where `line` is only its two ends
    source: str = ""  # whose credit it needs, where a region has more than one
    road: str = ""  # which surveyed road it's a length of, and how far along that road (the same point of every stretch)
    at_m: float | None = None


@dataclass(frozen=True)
class Barrier:
    """One barrier where it really stands: `line` along it, `kind` one of KINDS. `traced`: OSM's, drawn by eye."""
    line: shapely.LineString
    kind: str = RAIL
    source: str = ""
    traced: bool = False


@dataclass
class Survey:
    """The stretches and barriers near a route, in its CRS. `complete`: areas (`{source: polygon}`) where every barrier
    is mapped, so a road there with none beside it has none. `broken`: the sources whose lane widths come as many short
    lines with gaps between them (`_hold_lanes`). `roads`: OSM's roads, any of which between the route and a `traced` barrier
    has that barrier for its own."""
    stretches: list[Stretch] = field(default_factory=list)
    barriers: list[Barrier] = field(default_factory=list)
    complete: dict[str, shapely.Geometry] = field(default_factory=dict)
    broken: set[str] = field(default_factory=set)
    roads: list[shapely.LineString] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.stretches or self.barriers or self.complete)

    def merged(self, other: "Survey") -> "Survey":
        """Both, each stretch and barrier once (two boxes' reads overlap)."""
        return Survey(list(dict.fromkeys(self.stretches + other.stretches)),
                      list(dict.fromkeys(self.barriers + other.barriers)), {**self.complete, **other.complete},
                      self.broken | other.broken, list(dict.fromkeys(self.roads + other.roads)))


@dataclass
class Along:
    """A survey along the route, per station. Per side ("L", "R"): `barrier` (CODES, UNKNOWN), `near`/`far` its band
    beyond the road's edge, `mapped` a mapped barrier's own distance from the centreline, `traced` whether that's
    OSM's, `shoulder` (least, most), `kerb` 1 for a kerb and 0 for none. `lane`: (least, most). NaN where the survey has
    none. `sources`: those whose data the route's stations took, but OSM's."""
    barrier: dict[str, np.ndarray]
    near: dict[str, np.ndarray]
    far: dict[str, np.ndarray]
    mapped: dict[str, np.ndarray]
    shoulder: dict[str, tuple[np.ndarray, np.ndarray]]
    lane: tuple[np.ndarray, np.ndarray]
    sources: set[str] = field(default_factory=set)
    kerb: dict[str, np.ndarray] = field(default_factory=dict)
    held: bool = False  # whether a gap between lane widths was filled (`_hold_lanes`)
    traced: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def empty(cls, n: int) -> "Along":
        def nan():
            return np.full(n, np.nan)

        return cls({k: np.full(n, UNKNOWN, np.int8) for k in "LR"}, {k: nan() for k in "LR"}, {k: nan() for k in "LR"},
                   {k: nan() for k in "LR"}, {k: (nan(), nan()) for k in "LR"}, (nan(), nan()),
                   kerb={k: nan() for k in "LR"}, traced={k: np.zeros(n, bool) for k in "LR"})

    def knows_barriers(self) -> bool:
        """Whether it says of any of the route, on either side, that a barrier is there or isn't."""
        return any((self.barrier[k] != UNKNOWN).any() for k in "LR")

    def arrays(self) -> dict[str, np.ndarray]:
        """For an npz file (`from_arrays` reads it back)."""
        out = {"lane_near": self.lane[0], "lane_far": self.lane[1], "sources": np.array(sorted(self.sources), dtype=str),
               "held": np.array(self.held)}
        for k in "LR":
            out |= {f"barrier_{k}": self.barrier[k], f"near_{k}": self.near[k], f"far_{k}": self.far[k],
                    f"mapped_{k}": self.mapped[k], f"shoulder_near_{k}": self.shoulder[k][0],
                    f"shoulder_far_{k}": self.shoulder[k][1], f"kerb_{k}": self.kerb[k], f"traced_{k}": self.traced[k]}
        return out

    @classmethod
    def from_arrays(cls, a) -> "Along":
        return cls({k: a[f"barrier_{k}"] for k in "LR"}, {k: a[f"near_{k}"] for k in "LR"},
                   {k: a[f"far_{k}"] for k in "LR"}, {k: a[f"mapped_{k}"] for k in "LR"},
                   {k: (a[f"shoulder_near_{k}"], a[f"shoulder_far_{k}"]) for k in "LR"},
                   (a["lane_near"], a["lane_far"]), {str(v) for v in a["sources"]},
                   {k: a[f"kerb_{k}"] for k in "LR"}, bool(a["held"]), {k: a[f"traced_{k}"] for k in "LR"})


def _runs(mask) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask).astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2] - 1))


def _pieces(st: Stretch):
    """(start, end, metres along the road) of each piece of a stretch's line."""
    length = float(st.length_m or st.line.length)
    n = max(int(np.ceil(st.line.length / PIECE_M - 1e-6)), 1)
    at = shapely.get_coordinates(shapely.line_interpolate_point(st.line, np.linspace(0, 1, n + 1), normalized=True))
    return [(at[k], at[k + 1], length / n) for k in range(n)]


def _passes(tree: cKDTree, xy: np.ndarray, p: np.ndarray) -> list[tuple[int, float]]:
    """The route's nearest station to `p` each time it goes by within MATCH_M, and how near."""
    near = np.sort(np.asarray(tree.query_ball_point(p, MATCH_M), dtype=int))
    if not len(near):
        return []
    d = np.hypot(*(xy[near] - p).T)
    return [(int(near[g][np.argmin(d[g])]), float(d[g].min()))
            for g in np.split(np.arange(len(near)), np.flatnonzero(np.diff(near) > 1) + 1)]


def _match(tree, s, xy, heading, a, b, length) -> tuple[int, int, float] | None:
    """The stations a piece from `a` to `b` covers, in its own direction, and how far off it is."""
    at_a, at_b = _passes(tree, xy, a), _passes(tree, xy, b)
    best = None
    for i, da in at_a:
        for j, db in at_b:
            off = abs(abs(s[j] - s[i]) - length)
            if i != j and off <= LENGTH_SLACK * length + LENGTH_SLACK_M and (best is None or off < best[0]):
                best = (off, i, j, (da + db) / 2)
    if best is not None:
        return best[1:]
    if bool(at_a) == bool(at_b):
        return None
    # One end on the route: from there while the route keeps beside the piece.
    from_a = bool(at_a)
    i, d = min(at_a or at_b, key=lambda m: m[1])
    way = (b - a) if from_a else (a - b)
    way = way / max(np.hypot(*way), 1e-9)
    cos = float(way @ (np.cos(heading[i]), np.sin(heading[i])))
    if abs(cos) < np.cos(np.radians(BEARING_DEG)):
        return None
    step = 1 if cos > 0 else -1
    chord = shapely.LineString([a, b])
    j = i
    while 0 <= j + step < len(s) and abs(s[j + step] - s[i]) <= length and \
            chord.distance(shapely.Point(xy[j + step])) <= MATCH_M:
        j += step
    if j == i:
        return None
    return (i, j, d) if from_a else (j, i, d)


def _by_distance(s, xy, stretches: list[Stretch], placed: dict[int, tuple[int, int]]) -> list[tuple]:
    """The unmatched stretches of the roads that others are matched on, by their distance along those roads: each with
    the stations it covers, in its own direction, and how far off it is. `placed`: each wholly matched stretch's
    stations, by its place in `stretches`."""
    roads: dict[tuple, list[int]] = {}
    for n, st in enumerate(stretches):
        if st.road and st.at_m is not None:
            roads.setdefault((st.source, st.road, st.one_way), []).append(n)
    out = []

    def put(n: int, mid: float, forward: bool) -> tuple | None:
        """Stretch `n` with its middle at `mid`, or None where the survey was too far from there."""
        st = stretches[n]
        half = float(st.length_m or st.line.length) / 2 * (1 if forward else -1)
        i, j = np.clip(np.searchsorted(s, (mid - half, mid + half)), 0, len(s) - 1)
        ends = shapely.get_coordinates(st.line)[[0, -1]]
        # Over the route's end, only the stretch's end that is on it can be near it.
        on = [0.0 <= m - s[0] and m <= s[-1] for m in (mid - half, mid + half)]
        off = [float(np.hypot(*(xy[k] - e))) for k, e, here in zip((i, j), ends, on) if here]
        return (st, int(i), int(j), max(off)) if i != j and off and max(off) <= DRIFT_M else None

    for chain in roads.values():
        chain.sort(key=lambda n: stretches[n].at_m)
        at = [stretches[n].at_m for n in chain]
        known = [k for k, n in enumerate(chain) if n in placed]
        if len(known) < 2:
            continue
        mid = {k: float(s[list(placed[chain[k]])].mean()) for k in known}
        forward = {k: placed[chain[k]][1] > placed[chain[k]][0] for k in known}
        for p, q in zip(known, known[1:]):
            road, route = at[q] - at[p], mid[q] - mid[p]
            if forward[p] == forward[q] and abs(abs(route) - road) <= CHAIN_SLACK * road + CHAIN_SLACK_M:
                out += [put(chain[k], mid[p] + route * (at[k] - at[p]) / road, forward[p]) for k in range(p + 1, q)]
        for p, inner, on in ((known[0], known[1], range(known[0] - 1, -1, -1)),
                             (known[-1], known[-2], range(known[-1] + 1, len(chain)))):
            way = 1.0 if (mid[p] > mid[inner]) == (at[p] > at[inner]) else -1.0
            tail = []
            for k in on:
                m = mid[p] + way * (at[k] - at[p])
                got = put(chain[k], m, forward[p])
                if got is None:
                    break
                tail.append(got)
                if min(got[1:3]) == 0 or max(got[1:3]) == len(s) - 1:  # the route's end, so it never left the road
                    out += tail
                    break
    return [v for v in out if v is not None]


def project(s, xy, heading, half_l, half_r, survey: Survey) -> Along:
    """The survey along the route's stations, as the module describes. `half_l`, `half_r`: the road's edges, which a
    mapped barrier has to stand near."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float), np.asarray(heading, float)
    out = Along.empty(len(s))
    if len(s) < 2 or not survey:
        return out
    tree = cKDTree(xy)
    nearest = np.full(len(s), np.inf)
    broken = np.zeros(len(s), bool)

    def take(st: Stretch, i: int, j: int, d: float) -> None:
        if st.one_way and j < i:
            return
        rows = np.arange(min(i, j), max(i, j) + 1)
        rows = rows[d < nearest[rows]]
        if not len(rows):
            return
        nearest[rows] = d
        broken[rows] = st.source in survey.broken
        out.sources.add(st.source)
        out.lane[0][rows], out.lane[1][rows] = st.lane_m or (np.nan, np.nan)
        for k, side in (("L", st.left), ("R", st.right)) if j > i else (("L", st.right), ("R", st.left)):
            out.barrier[k][rows] = CODES.get(side.barrier, UNKNOWN)
            out.near[k][rows], out.far[k][rows] = side.barrier_m or (np.nan, np.nan)
            out.shoulder[k][0][rows], out.shoulder[k][1][rows] = side.shoulder_m or (np.nan, np.nan)
            out.kerb[k][rows] = np.nan if side.kerb is None else float(side.kerb)

    placed = {}
    for n, st in enumerate(survey.stretches):
        got = [_match(tree, s, xy, heading, *piece) for piece in _pieces(st)]
        for match in got:
            if match is not None:
                take(st, *match)
        length = float(st.length_m or st.line.length)
        if all(got) and abs(abs(s[got[-1][1]] - s[got[0][0]]) - length) <= WHOLE * length:
            placed[n] = (got[0][0], got[-1][1])
    for st, i, j, d in _by_distance(s, xy, survey.stretches, placed):
        take(st, i, j, max(d, MATCH_M))  # one matched by where it is comes first
    _hold_lanes(s, out, broken)
    _mapped(s, xy, heading, {"L": np.asarray(half_l, float), "R": np.asarray(half_r, float)}, tree, survey, out)
    return out


def _hold_lanes(s, out: Along, broken: np.ndarray) -> None:
    """The lane widths of a source of many short lines (`broken`: its stations) without the scraps and gaps those leave:
    a width over less than LANE_RUN_M is dropped, then a gap of up to LANE_GAP_M runs evenly from the width
    before it to the one after, or keeps the one there is at the route's end. So the road doesn't jump in and out over
    a few metres. In place."""
    lo, hi = out.lane
    measured = np.isfinite(lo) & broken
    if not measured.any():
        return
    value = np.where(measured, lo, -1.0)
    edges = np.concatenate([[0], np.flatnonzero(np.diff(value)) + 1, [len(value)]])
    for a, b in zip(edges[:-1], edges[1:]):
        if measured[a] and s[b - 1] - s[a] < LANE_RUN_M:
            lo[a:b] = hi[a:b] = np.nan
    known = np.isfinite(lo) & broken
    if not known.any():
        return
    even = np.interp(s, s[known], lo[known])
    for a, b in _runs(np.isnan(lo)):
        before, after = a == 0 or known[a - 1], b == len(s) - 1 or known[b + 1]
        if before and after and s[b] - s[a] <= LANE_GAP_M:
            lo[a:b + 1] = hi[a:b + 1] = even[a:b + 1]
            out.held = True


def _one_way(at: np.ndarray) -> list[slice]:
    """The parts of a line whose stations `at`, in its own order, only rise or only fall."""
    out, start, way = [], 0, 0
    for i in range(1, len(at)):
        step = int(np.sign(at[i] - at[i - 1]))
        if step and way and step != way:
            out.append(slice(start, i))
            start, way = i, 0
        way = step or way
    return [*out, slice(start, len(at))]


def _mapped(s, xy, heading, half, tree, survey: Survey, out: Along) -> None:
    """The barriers mapped where they stand, over whatever a stretch says of the same stations. In place."""
    found = {k: np.zeros(len(s), bool) for k in "LR"}
    roads = shapely.STRtree(survey.roads)
    for bar in survey.barriers:
        reach, least = (TRACED_REACH_M, TRACED_LEAST_M) if bar.traced else (BARRIER_REACH_M, 0.0)
        n = max(int(np.ceil(bar.line.length / SAMPLE_M)), 1)
        pts = shapely.get_coordinates(shapely.line_interpolate_point(bar.line, np.linspace(0, 1, n + 1), normalized=True))
        d, at = tree.query(pts, distance_upper_bound=BARRIER_REACH_M + max(half["L"].max(), half["R"].max()))
        ok = np.isfinite(d)
        if not ok.any():
            continue
        along = np.gradient(pts, axis=0)
        along /= np.maximum(np.hypot(*along.T), 1e-9)[:, None]
        at = np.where(ok, at, 0)
        h = heading[at]
        ok &= np.abs(along[:, 0] * np.cos(h) + along[:, 1] * np.sin(h)) >= np.cos(np.radians(BARRIER_BEARING_DEG))
        rel = pts - xy[at]
        off = -rel[:, 0] * np.sin(h) + rel[:, 1] * np.cos(h)
        # Past either end of the route the nearest station is its last, and the barrier isn't beside it.
        ok &= np.abs(rel[:, 0] * np.cos(h) + rel[:, 1] * np.sin(h)) <= 2 * SAMPLE_M
        if not ok.any():
            continue
        # No barrier crosses the road. Where OSM's line is metres off, one may seem to run inside it, even over its middle:
        # what's inside stays on the side most of the barrier is on.
        on_left = off > 0
        edge = np.where(on_left, half["L"][at], half["R"][at])
        inside = np.abs(off) < edge
        if bar.traced:
            if np.median(np.abs(off[ok])) < MIDDLE_M:
                continue  # which side it's on can't be told, or it parts the two ways of a road OSM has as one line
            ok[ok] &= ~_past_a_road(roads, xy[at][ok], rel[ok], (edge / np.maximum(np.abs(off), 1e-9))[ok])
            if not ok.any():
                continue
        on_left = np.where(inside, np.median(off[ok]) > 0, on_left)
        for k, sign, here in (("L", 1.0, on_left), ("R", -1.0, ~on_left)):
            mine = np.flatnonzero(ok & here & (sign * off - half[k][at] <= reach))
            if len(mine) < 2:
                continue
            # Along the line in one go, as long as it keeps going the same way: one that doubles back on itself, round
            # the end of a median, is two beside each other.
            gaps = np.abs(np.diff(s[at[mine]])) > BARRIER_GAP_M
            for part in np.split(mine, np.flatnonzero(gaps) + 1):
                for g in _one_way(at[part]):
                    stations, dist = at[part][g], sign * off[part][g]
                    if stations[0] > stations[-1]:
                        stations, dist = stations[::-1], dist[::-1]
                    if stations[0] == stations[-1] or s[stations[-1]] - s[stations[0]] < least:
                        continue
                    rows = np.arange(stations[0], stations[-1] + 1)
                    where = np.interp(rows, stations, dist)
                    better = ~found[k][rows] | (where < out.mapped[k][rows])
                    rows, where = rows[better], where[better]
                    out.mapped[k][rows], out.barrier[k][rows], found[k][rows] = where, CODES[bar.kind], True
                    out.traced[k][rows] = bar.traced
                    if not bar.traced:
                        out.sources.add(bar.source)
    points = shapely.points(xy)
    for source, area in survey.complete.items():
        inside = shapely.contains(area, points)
        for k in "LR":
            bare = inside & (out.barrier[k] == UNKNOWN)
            out.barrier[k][bare] = CODES[NONE]
            if bare.any():
                out.sources.add(source)


def _past_a_road(roads: shapely.STRtree, at: np.ndarray, rel: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Which points `rel` off the route's `at` have another road between them and the route's own edge, `edge` of the way
    there: they're that road's, such as a rail beyond the other carriageway."""
    out = np.zeros(len(at), bool)
    way = np.flatnonzero(edge < 1.0)
    if len(way) and len(roads.geometries):
        links = shapely.linestrings(np.stack([at[way] + rel[way] * edge[way, None], at[way] + rel[way]], axis=1))
        out[way[roads.query(links, predicate="intersects")[0]]] = True
    return out


def rails(s, along: Along, by_slope: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Where a barrier stands on each side, which kind (CODES), and a summary in metres. `by_slope`: the ground's own
    rule (`roadside.rail_masks`), which decides alone where nothing was surveyed.

    A mapped barrier stands where it's mapped. A stretch coded with one has it from end to end, but where a run of such
    stretches starts or stops the slope rule places the end: within the run's last PIECE_M if the ground falls away
    there. Into a stretch coded END the barrier carries on as far as the slope rule's does, or half way (END_M). A
    stretch coded NONE has none, however steep it is."""
    s = np.asarray(s, float)
    masks, kinds, stats = {}, {}, {}
    step = float(np.median(np.diff(s))) if len(s) > 1 else 1.0
    reach = max(int(round(PIECE_M / step)), 1)
    for k in "LR":
        code, slope = along.barrier[k], np.asarray(by_slope[k], bool)
        mapped = np.isfinite(along.mapped[k])
        coded = (code >= CODES[RAIL]) & ~mapped & ~(along.near[k] >= FAR_M)
        mask = np.where((code == UNKNOWN) | (code == CODES[END]), slope, False)
        kind = np.where(code >= CODES[RAIL], code, CODES[RAIL]).astype(np.int8)
        for a, b in _runs(coded):
            first = _end(slope, code, mapped, a, b, reach, step, -1)
            last = _end(slope, code, mapped, b, a, reach, step, 1)
            if first > last:  # the two ends' slopes crossed in a short run
                first, last = a, b
            mask[a:b + 1] = False
            mask[first:last + 1] = True
            kind[first:a], kind[b + 1:last + 1] = code[a], code[b]
        mask |= mapped
        # From one mapped barrier to another further out or nearer: each ends there, with nothing drawn between them.
        with np.errstate(invalid="ignore"):
            over = np.flatnonzero(np.abs(np.diff(along.mapped[k])) > JUMP * np.diff(s))
        mask[np.where(along.mapped[k][over] > along.mapped[k][over + 1], over, over + 1)] = False
        for a, b in _runs(mask):
            if (b - a) * step < SAMPLE_M and (mapped[a:b + 1]).all():  # what such a cut leaves over
                mask[a:b + 1] = False
        masks[k], kinds[k] = mask, kind
        on = code >= CODES[RAIL]
        stats[k] = {"mapped_m": round(float(mapped.sum() * step), 1),
                    "coded_m": round(float((mask & on & ~mapped).sum() * step), 1),
                    "by_slope_m": round(float((mask & ~on).sum() * step), 1),
                    "none_there_m": round(float((slope & (code == CODES[NONE])).sum() * step), 1),
                    "surveyed_m": round(float((code != UNKNOWN).sum() * step), 1)}
    return masks, kinds, stats


def _end(slope, code, mapped, at: int, other: int, reach: int, step: float, way: int) -> int:
    """Where a run of coded stretches from `at` to `other` has its barrier's end at `at` (`way`: outwards)."""
    n = len(slope)
    beyond = at + way
    if not 0 <= beyond < n or mapped[beyond]:
        return at
    into_end = code[beyond] == CODES[END]
    if slope[at]:  # the ground's own rail runs over the run's end: on to where that stops, if it wasn't surveyed as none
        j = at
        while 0 <= j + way < n and slope[j + way] and code[j + way] in (UNKNOWN, CODES[END]) and abs(j - at) < reach:
            j += way
        return j
    if into_end:
        j = at
        while 0 <= j + way < n and code[j + way] == CODES[END] and abs(j - at) * step < END_M:
            j += way
        return j
    inwards = np.arange(at, at - way * min(reach, abs(at - other) + 1), -way)
    on = np.flatnonzero(slope[inwards])
    return int(inwards[on[0]]) if len(on) else at


def notes(along: Along) -> list[str]:
    """The lines a track's ATTRIBUTION.txt says about its survey: what of it was surveyed and what is an estimate."""
    lane, most = along.lane
    known = np.isfinite(lane)
    measured = known.any() and np.array_equal(lane[known], most[known])
    coded = (known.any() and not measured) or any(np.isfinite(along.near[k]).any() for k in "LR")
    mapped = any((np.isfinite(along.mapped[k]) & ~along.traced[k]).any() for k in "LR")
    traced = any(along.traced[k].any() for k in "LR")
    return ([ATTRIBUTION_NOTE] * bool(coded) + [MEASURED_NOTE] * bool(measured) + [HELD_NOTE] * along.held
            + [MAPPED_NOTE] * bool(mapped) + [TRACED_NOTE] * bool(traced))


def beyond_edge(s, along: Along, half: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """How far beyond the road's edge each side's barrier stands, per station: a mapped one's own distance, a coded
    one's a figure inside its band (behind the sealed shoulder where the survey has one: an estimate), NaN where the
    survey gives neither. One of OSM's (`traced`) stands at least STANDARD_M out, its distance eased as a coded one's is, but
    not over a cut between two barriers."""
    s = np.asarray(s, float)
    step = float(np.median(np.diff(s))) if len(s) > 1 else 1.0
    out = {}
    for k in "LR":
        near, far = along.near[k], along.far[k]
        shoulder = np.nan_to_num((along.shoulder[k][0] + along.shoulder[k][1]) / 2, nan=0.0)
        guess = np.clip(np.maximum(STANDARD_M, shoulder + PAST_SHOULDER_M), near, np.minimum(far, MOST_M))
        guess = np.where(far <= 1.0, CLOSE_M, guess)
        off = np.where(np.isfinite(along.mapped[k]),
                       np.maximum(along.mapped[k] - half[k], np.where(along.traced[k], STANDARD_M, 0.3)), guess)
        size = max(int(round(EASE_M / step)), 1)
        with np.errstate(invalid="ignore"):
            cuts = np.flatnonzero(np.abs(np.diff(along.mapped[k])) > JUMP * np.diff(s)) + 1
        for a, b in _runs(along.traced[k]):
            for part in np.split(np.arange(a, b + 1), cuts[(cuts > a) & (cuts <= b)] - a):
                off[part] = uniform_filter1d(off[part], size=size, mode="nearest")
        for a, b in _runs(np.isfinite(off)):
            if not np.isfinite(along.mapped[k][a:b + 1]).all():  # part coded: OSM's are never beside coded ones
                off[a:b + 1] = uniform_filter1d(off[a:b + 1], size=size, mode="nearest")
        out[k] = off
    return out


def flared(s, mask, beyond, mapped, least) -> np.ndarray:
    """`beyond` filled in where a barrier (`mask`) runs on, by the ground's slope, past the end of one that's `mapped`: from
    where that one stands in to `least`, by 1 m in FLARE_M, so the two are one line."""
    s, out = np.asarray(s, float), np.array(beyond, float)
    least = np.broadcast_to(np.asarray(least, float), out.shape)
    for a, b in _runs(np.asarray(mask, bool) & np.isnan(out)):
        rows = np.arange(a, b + 1)
        for at in (a - 1, b + 1):
            if 0 <= at < len(s) and mask[at] and mapped[at]:
                off = beyond[at] - np.abs(s[rows] - s[at]) / FLARE_M
                on = off > least[rows]
                out[rows[on]] = np.fmax(out[rows[on]], off[on])
    return out


def towards(s, beyond, fixed) -> np.ndarray:
    """`beyond` brought in to STANDARD_M, where a bridge's parapet or a tunnel's wall stands, towards the stations with
    one (`fixed`), by 1 m in FLARE_M: the barrier meets it instead of ending beside it."""
    beyond = np.asarray(beyond, float)
    at = np.asarray(s, float)[np.asarray(fixed, bool)]
    if not len(at):
        return beyond
    near = cKDTree(at[:, None]).query(np.asarray(s, float)[:, None])[0]
    return np.minimum(beyond, STANDARD_M + near / FLARE_M)


def on_level(s, rows, beyond, mapped, rise, least=STANDARD_M) -> np.ndarray:
    """How far beyond the road's edge the barrier stands at stations `rows`: `beyond`, or nearer the road where the ground
    between is further than LEVEL_M above or below its edge, or a bank starts right behind it (BANK_M), eased over EASE_M
    so the barrier bends and never jumps.
    One that's `mapped` stays where it is, and none comes nearer than `least`, on the verge. `rise(rows, d)`: the
    ground's height `d` metres beyond the edge, over it."""
    rows, beyond = np.asarray(rows, int), np.asarray(beyond, float)
    out = beyond.copy()
    least = np.broadcast_to(np.asarray(least, float), beyond.shape)
    bound = ~np.asarray(mapped, bool) & (beyond > least)
    going = bound.copy()
    out[bound] = least[bound]
    d = least.copy()
    while going.any():  # outwards a step at a time, as far as the ground stays level
        d = d + LEVEL_STEP_M
        at = np.flatnonzero(going)
        to = np.minimum(beyond[at], d[at])
        with np.errstate(invalid="ignore"):
            level = (np.abs(rise(rows[at], to)) <= LEVEL_M) & ~(rise(rows[at], to + BACK_M) > BANK_M)
        out[at[level]] = to[level]
        going[at] = level & (to < beyond[at])
    step = float(np.median(np.diff(s))) if len(s) > 1 else 1.0
    size = max(int(round(EASE_M / step)), 1) | 1
    for g in np.split(np.arange(len(rows)), np.flatnonzero(np.diff(rows) > 1) + 1):
        if len(g) and bound[g].any() and (out[g] < beyond[g]).any():
            # The least of its neighbours', then their mean: never further out than its own ground allows.
            eased = uniform_filter1d(minimum_filter1d(out[g], size, mode="nearest"), size, mode="nearest")
            out[g] = np.where(bound[g], np.maximum(eased, least[g]), out[g])
    return out


def lane_factor(along: Along, lane_m: np.ndarray) -> np.ndarray:
    """What to multiply the road's width by, per station: 1 where nothing was surveyed or `lane_m` (the width of one lane
    the build would have used, NaN where the road's width isn't made of lanes) is already inside the survey's band,
    else what brings a lane to the band's nearer end."""
    lane_m = np.asarray(lane_m, float)
    lo, hi = along.lane
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(lane_m) & (lane_m > 0)
    out = np.ones(len(lane_m))
    out[ok] = np.clip(lane_m[ok], lo[ok], hi[ok]) / lane_m[ok]
    return out
