"""Painted lane arrows on the approaches OpenStreetMap maps lane by lane, and the lane lines of every road with three
lanes or more.

**From the map, never from a rule** (`plan`, the section stage): a run whose way carries `turn:lanes` (one-way), or
`turn:lanes:forward` or `turn:lanes:backward` (two-way), on a sealed road with marked lanes. The tag lists each lane's
turns from the driver's left to right, so how many lanes there are, which way each runs and what its arrow shows are
all mapped. Without it, a run with MIN_COUNTED lanes or more by its `lanes`, `lanes:forward` and `lanes:backward` tags
has their lines and no arrows (`_counted`): random roads across Australia (Dec 2026) had such lanes for 7% of the way,
all with one line down the middle, so down the middle lane of three. A run is left out, with the reason, where the tags
don't add up (the lists and `lanes`, `lanes:forward`, `lanes:backward` and `lanes:both_ways` disagree, or a side's count
isn't known), where a `turn:lanes` with no direction is on a two-way road, where every lane of fewer than MIN_COUNTED is
blank, where a two-way road has an odd number of lanes and nothing says which way the odd one runs, or where the road as
built leaves a lane under MIN_LANE_M, but for its ends where it narrows to the next run's width.

**Where the lanes lie:** side by side, equally wide, at most MAX_LANE_M each, as a block in the middle of the
carriageway as built, less marked parking bays where the lanes still fit beside them. Traffic keeps left: the lanes
running with the route are on its left. Neighbouring runs with the same lanes, meeting where no side road leaves, are one
stretch.

**The lines:** the road's own texture has one dashed line down its middle, wrong for three lanes, so along a stretch
the road is drawn without it (`mesh.ribbon_meshes(lanes=)`) and its lines are painted here: DASH_M dashes every
ROAD_TILE_M between lanes running the same way, unbroken over the last SOLID_M of an approach with arrows, and an
unbroken line between opposing lanes. An approach with arrows has its lines stop at the mouths of the junctions it
starts and ends at, or at the stop line of one with traffic signals (`core.signal_lines`); other lanes' lines run on past
a side road, as the road's own does (`_bare`).

**The arrows:** one in each lane with a turn or `through` mapped, its tip HOLD_M short of the end of the approach, and
again every REPEAT_M back along it, at most MAX_SETS in all. Where along the lane an arrow lies isn't mapped, so those
distances are estimates. A `merge_to_left` or `merge_to_right` lane, and a blank one, has none. Straight and combined
arrows are THROUGH_M long and turn arrows TURN_M (the least lengths Brisbane City Council's BSD-3157 gives); their
other sizes are estimates, drawn here from plain shapes, copying no standard's artwork.

**Paint only:** a visual mesh of its own LIFT_M over the road, whose surface it follows exactly (every piece is cut at
the road mesh's rows and columns). The physics and the AI line are unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image

from mapcreator.core.scene import LocalFrame, Mesh
from mapcreator.core.section import WIDTH_EASE_M
from mapcreator.core.textures import ROAD_TILE_M

FORMAT_VERSION = 1

# The lane tags of a way the route stage keeps for this (`route_stage.KEEP_TAGS`), beside `lanes`.
TAGS = ("turn:lanes", "turn:lanes:forward", "turn:lanes:backward", "lanes:forward", "lanes:backward",
        "lanes:both_ways")
SAME_NODE_M = 5.0  # a side road this near where two runs meet leaves at that node (the smoothed centreline's slack)
MIN_COUNTED = 3  # the road's own line down the middle is right for two lanes
MIN_LANE_M = 2.5
MAX_LANE_M = 3.6
BAY_M = 1.65  # a marked parallel bay's reach in from the road's edge (2.1 m off the kerb face, less the 0.45 m channel)
LINE_W_M = 0.10
DASH_M = 3.0  # as the road texture's own dashes, every ROAD_TILE_M
SOLID_M = 30.0  # the lane lines are unbroken over this last part of an approach (estimate)
HOLD_M = 8.0  # the last arrow's tip, short of the approach's end, the stop line at signals (estimate)
REPEAT_M = 30.0  # (estimate)
MAX_SETS = 3
THROUGH_M = 6.0
TURN_M = 4.0
SHAFT_W_M = 0.2  # the arrows' own shape: estimates
LIFT_M = 0.015
CROSSING_CLEAR_M = 2.5  # an arrow keeps this far from a pedestrian crossing's middle, either way

LEFT = frozenset({"left", "slight_left", "sharp_left"})
RIGHT = frozenset({"right", "slight_right", "sharp_right"})
ARROWS = LEFT | RIGHT | {"through", "reverse"}
BLANK = frozenset({"", "none", "merge_to_left", "merge_to_right"})

MATERIAL = "lane_paint"
TEXTURE = "lane_paint"
YELLOW = "lane_yellow"  # the material, and its texture, of lines a country paints yellow (`core.centre_lines`)
MESH_PREFIX = "LANES_"
# The road's own values less its sheen, as the zebras' paint (`signs.KN5_PROPERTIES`).
KN5_PROPERTIES = {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.0, "ksSpecularEXP": 28.0}
PAINT_WHITE = (212, 212, 205)
PAINT_YELLOW = (226, 172, 28)  # by eye
# What ATTRIBUTION.txt says of a track with them.
ATTRIBUTION_NOTE = ("The painted lanes and their arrows follow OpenStreetMap's lane tags. Where along each lane an "
                    "arrow is painted is estimated.")


# =====================================================================================================================
# Reading the tags: the section stage
# =====================================================================================================================

def turns(value: str | None) -> list[tuple[str, ...]] | None:
    """`turn:lanes`' lanes, the driver's left to right, each its arrows sorted (none for a blank lane); None with no
    tag, or with a value that isn't a turn."""
    if value is None or not str(value).strip():
        return None
    out = []
    for lane in str(value).split("|"):
        parts = {p.strip() for p in lane.split(";")}
        if not parts <= ARROWS | BLANK:
            return None
        out.append(tuple(sorted(parts & ARROWS)))
    return out


def _count(tags: dict, key: str) -> int | None:
    v = str(tags.get(key) or "").strip()
    return int(v) if v.isdigit() else None


def _counted(tags: dict, reversed_: bool) -> tuple[list[tuple[int, tuple[str, ...]]] | None, str | None]:
    """As `lanes_of`, from how many lanes there are each way, with no arrows. A two-way road's even number is half each
    way where no tag says."""
    total = _count(tags, "lanes")
    oneway = str(tags.get("oneway") or "")
    if tags.get("junction") in ("roundabout", "circular"):
        return None, None
    if oneway in ("yes", "true", "1", "-1"):
        n = total or 0
        lanes = [(-1 if oneway == "-1" else 1, ())] * n
    else:
        both = _count(tags, "lanes:both_ways") or 0
        ways = {way: _count(tags, f"lanes:{way}") for way in ("forward", "backward")}
        if total is None and None in ways.values():
            return None, None
        n = total if total is not None else both + ways["forward"] + ways["backward"]
        if n < MIN_COUNTED:
            return None, None
        if ways["forward"] is None and ways["backward"] is None:
            if (n - both) % 2:
                return None, "odd_lane_unknown"
            ways = dict.fromkeys(ways, (n - both) // 2)
        ways = {way: k if k is not None else n - both - sum(v or 0 for v in ways.values()) for way, k in ways.items()}
        if min(ways.values()) < 1 or both + sum(ways.values()) != n:
            return None, "lane_counts_disagree"
        lanes = [(1, ())] * ways["forward"] + [(0, ())] * both + [(-1, ())] * ways["backward"]
    if n < MIN_COUNTED:
        return None, None
    return ([(-d, t) for d, t in reversed(lanes)] if reversed_ else lanes), None


def lanes_of(tags: dict, reversed_: bool) -> tuple[list[tuple[int, tuple[str, ...]]] | None, str | None]:
    """A run's lanes from the route's left to its right, each (direction, arrows): direction +1 runs with the route, -1
    against it, 0 is a centre lane for both. Or None and why not (None too where no lane is mapped)."""
    if not any(tags.get(k) for k in TAGS if k.startswith("turn")):
        return _counted(tags, reversed_)
    oneway = str(tags.get("oneway") or "")
    if oneway == "-1":
        return None, "oneway_against_its_way"
    total = _count(tags, "lanes")
    if oneway in ("yes", "true", "1") or tags.get("junction") in ("roundabout", "circular"):
        own = turns(tags.get("turn:lanes") or tags.get("turn:lanes:forward"))
        if own is None:
            return None, "unreadable"
        if total is not None and total != len(own):
            return None, "lane_counts_disagree"
        lanes = [(1, t) for t in own]
    else:
        if not (tags.get("turn:lanes:forward") or tags.get("turn:lanes:backward")):
            return None, "no_direction"
        both = _count(tags, "lanes:both_ways") or 0
        sides = {}
        for way in ("forward", "backward"):
            value = tags.get(f"turn:lanes:{way}")
            listed = turns(value)
            if value and listed is None:
                return None, "unreadable"
            n = _count(tags, f"lanes:{way}")
            if listed is not None and n is not None and n != len(listed):
                return None, "lane_counts_disagree"
            sides[way] = listed if listed is not None else [()] * n if n is not None else None
        for way, other in (("forward", "backward"), ("backward", "forward")):
            if sides[way] is None:
                n = total - both - len(sides[other]) if total is not None else 0
                if n < 1:
                    return None, "lane_count_unknown"
                sides[way] = [()] * n
        if total is not None and total != both + len(sides["forward"]) + len(sides["backward"]):
            return None, "lane_counts_disagree"
        # Along the way: forward lanes on its left, each side's from the centre line out being its driver's right to left.
        lanes = ([(1, t) for t in sides["forward"]] + [(0, ())] * both
                 + [(-1, t) for t in reversed(sides["backward"])])
    if len(lanes) < MIN_COUNTED and not any(t for _, t in lanes):
        return None, "all_blank"
    if reversed_:
        lanes = [(-d, t) for d, t in reversed(lanes)]
    return lanes, None


def plan(s, run, runs: Sequence[dict], half_l, half_r, unsealed, junctions: Sequence[float] = (), motorway=None) -> dict:
    """The stretches with lanes to mark, for `03_section/lanes.json`: `{"version", "stretches", "skipped"}`. `run` is
    each station's run in `runs` (`runs.json`). `junctions`: the side roads' stations; two runs with the same lanes
    that meet at one are two approaches, each with its own arrows. `motorway`: the route's motorways (`motorways.Plan`), or
    None; a stretch of one has its own places and sizes for the lines, under `motorway`."""
    s, run = np.asarray(s, float), np.asarray(run, int)
    width = np.asarray(half_l, float) + np.asarray(half_r, float)
    unsealed = np.asarray(unsealed, bool)
    out = {"version": FORMAT_VERSION, "stretches": [], "skipped": []}
    cuts = np.flatnonzero(np.diff(run)) + 1
    for a, b in zip([0, *cuts.tolist()], [*cuts.tolist(), len(s)]):
        r = runs[run[a]]
        tags = r.get("tags") or {}
        lanes, why = lanes_of(tags, bool(r.get("reversed")))
        own = motorway.runs[run[a]] if motorway is not None and motorway.on[a:b].all() else None
        if own is not None and (lanes is None or len(lanes) != own.lanes):  # two lanes, or arrows that can't be read
            lanes, why = [(1, ())] * own.lanes, None
        last = min(b, len(s) - 1)  # up to the next run's first station
        if lanes is not None:
            wide = width[a:b] >= len(lanes) * MIN_LANE_M
            fits = np.flatnonzero(wide)
            if unsealed[a:b].any() or tags.get("lane_markings") == "no":
                lanes, why = None, "unmarked_road"
            elif not len(fits) or not wide[fits[0]:fits[-1] + 1].all() or max(
                    s[a + fits[0]] - s[a], s[b - 1] - s[a + fits[-1]]) > WIDTH_EASE_M / 2:
                lanes, why = None, "too_narrow"
            else:  # not the ends eased to a narrower neighbour's width (`section.eased`)
                last = last if wide[-1] else a + int(fits[-1])
                a += int(fits[0])
        if lanes is None:
            if why is not None:
                out["skipped"].append({"way_id": r.get("way_id"), "from_m": round(float(s[a]), 2),
                                       "to_m": round(float(s[last]), 2), "reason": why})
            continue
        rows = [[d, list(t)] for d, t in lanes]
        drawn = None if own is None else motorway.rules.marking(own)
        prev = out["stretches"][-1] if out["stretches"] else None
        if (prev is not None and prev["lanes"] == rows and prev.get("motorway") == drawn and abs(prev["to_m"] - s[a]) < 0.02
                and not any(abs(j - s[a]) <= SAME_NODE_M for j in junctions)):
            prev["to_m"] = round(float(s[last]), 2)
            prev["way_ids"].append(r.get("way_id"))
        else:
            out["stretches"].append({"from_m": round(float(s[a]), 2), "to_m": round(float(s[last]), 2),
                                     "way_ids": [r.get("way_id")], "lanes": rows,
                                     **({"motorway": drawn} if drawn is not None else {})})
    return out


def rows(found: dict, s, edged: bool = False) -> np.ndarray:
    """The stations a stretch covers: the road's own centre line isn't drawn between two of one stretch. `edged`: only those
    whose edge lines are painted here too, a motorway's."""
    s = np.asarray(s, float)
    out = np.zeros(len(s), bool)
    for st in found.get("stretches") or []:
        if edged and "motorway" not in st:
            continue
        out |= (s >= st["from_m"] - 0.02) & (s <= st["to_m"] + 0.02)
    return out


# =====================================================================================================================
# The arrows' shapes
# =====================================================================================================================

def _branch(at: float, side: float) -> shapely.Geometry:
    """A turn's arm and head leaving the shaft: `at` is the head's middle along the lane, `side` +1 left, -1 right. The
    head is long along the lane, as arrows read from a driver's low eye are."""
    arm = shapely.Polygon([(at - 1.2, 0.0), (at - 1.0, 0.1 * side), (at - 0.25, 0.5 * side), (at + 0.25, 0.5 * side),
                           (at, 0.1 * side), (at, 0.0)])
    head = shapely.Polygon([(at - 0.9, 0.45 * side), (at + 0.9, 0.45 * side), (at + 0.1, 1.0 * side)])
    return shapely.union(arm, head)


def shape(arrows: Sequence[str]) -> tuple[shapely.Geometry, float]:
    """An arrow's outline (x along the lane from its tail, y to the driver's left) and its length."""
    kinds = set(arrows)
    through = "through" in kinds
    length = THROUGH_M if through else TURN_M
    half = SHAFT_W_M / 2
    at = 3.3 if through else length - 0.9
    parts = [shapely.box(0.0, -half, length - 1.6 if through else at, half)]
    if through:
        parts.append(shapely.Polygon([(length - 1.6, -0.45), (length, 0.0), (length - 1.6, 0.45)]))
    if kinds & LEFT:
        parts.append(_branch(at, 1.0))
    if kinds & RIGHT:
        parts.append(_branch(at, -1.0))
    elif "reverse" in kinds:  # a U-turn, to the right where traffic keeps left: over and back down
        parts.append(shapely.box(at - 0.2, -0.75, at + 0.0, half))
        parts.append(shapely.box(at - 1.0, -0.75, at, -0.75 + SHAFT_W_M))
        parts.append(shapely.Polygon([(at - 1.0, -0.25), (at - 1.0, -1.05), (at - 2.4, -0.65)]))
    return shapely.unary_union(parts), length


# =====================================================================================================================
# Painting: the mesh stage
# =====================================================================================================================

@dataclass
class Built:
    meshes: list[Mesh]
    stats: dict
    records: list = field(default_factory=list)
    dividers: list = field(default_factory=list)  # (from, to, offset(stations)) of each line between opposing lanes


class _Surface:
    """The road's surface as the ribbon has it, by station and offset (metres left of the centreline)."""

    def __init__(self, rb, s):
        c = rb.road_cols
        self.s = np.asarray(s, float)
        self.p = np.stack([rb.e[:, c], rb.n[:, c], rb.h[:, c]], axis=2)[:, ::-1]  # right edge to left edge
        mid = self.p.shape[1] // 2
        d = np.hypot(*np.moveaxis(self.p[:, :, :2] - self.p[:, mid:mid + 1, :2], 2, 0))
        self.off = d * np.sign(np.arange(self.p.shape[1]) - mid)

    def at(self, st, off) -> np.ndarray:
        """Points (e, n, h) at stations and offsets, on the road mesh's own cells."""
        st, off = np.broadcast_arrays(np.atleast_1d(np.asarray(st, float)), np.asarray(off, float))
        i = np.clip(np.searchsorted(self.s, st, side="right") - 1, 0, len(self.s) - 2)
        t = (st - self.s[i]) / (self.s[i + 1] - self.s[i])
        ends = []
        for r in (i, i + 1):
            x = self.off[r]
            j = np.clip((off[:, None] >= x).sum(axis=1) - 1, 0, x.shape[1] - 2)
            k = np.arange(len(j))
            f = (off - x[k, j]) / np.maximum(x[k, j + 1] - x[k, j], 1e-9)
            ends.append(self.p[r, j] * (1 - f)[:, None] + self.p[r, j + 1] * f[:, None])
        return ends[0] * (1 - t)[:, None] + ends[1] * t[:, None]


def _free(s: np.ndarray, a: float, b: float, blocked) -> tuple[float, float] | None:
    """The stretch a..b with the mouths it starts and ends in taken off its ends (one along its middle stays)."""
    inside = np.flatnonzero((s >= a - 0.02) & (s <= b + 0.02))
    if blocked is not None:
        clear = inside[~np.asarray(blocked, bool)[inside]]
    else:
        clear = inside
    return (float(s[clear[0]]), float(s[clear[-1]])) if len(clear) > 1 else None


def _arrowed(st: dict) -> bool:
    return any(arrows for _, arrows in st["lanes"])


def _bare(s: np.ndarray, stretches: Sequence[dict], blocked, ring) -> np.ndarray | None:
    """The stations where a stretch without arrows has no lines either: on a roundabout, between a set of signals' lines,
    and in a mouth that an approach with arrows ends at. Past any other side road its lines run on, as the road's own
    centre line does."""
    if blocked is None:
        return ring
    blocked = np.asarray(blocked, bool)
    ends = np.array([x for st in stretches if _arrowed(st) for x in (st["from_m"], st["to_m"])])
    edges = np.flatnonzero(np.diff(np.concatenate([[False], blocked, [False]]).astype(int))).reshape(-1, 2)
    out = np.zeros(len(s), bool) if ring is None else np.array(ring, bool)
    for i, j in edges:
        out[i:j] |= bool(((ends >= s[i] - 0.02) & (ends <= s[j - 1] + 0.02)).any())
    return out


def _split(s: np.ndarray, st: dict, bare) -> list[dict]:
    """A stretch without arrows as the pieces of it that have lines."""
    if _arrowed(st) or bare is None:
        return [st]
    clear = np.flatnonzero((s >= st["from_m"] - 0.02) & (s <= st["to_m"] + 0.02) & ~bare)
    pieces = [p for p in np.split(clear, np.flatnonzero(np.diff(clear) > 1) + 1) if len(p) > 1]
    return [{**st, "from_m": round(float(s[p[0]]), 2), "to_m": round(float(s[p[-1]]), 2)} for p in pieces] or [st]


def _margins(st: dict, zones: Sequence[dict], width: float) -> tuple[float, float]:
    """What marked parking bays take off the left and the right of a stretch's carriageway; nothing where the lanes
    wouldn't fit beside them (a clearway's lanes run over its bays)."""
    out = {"L": 0.0, "R": 0.0}
    for z in zones:
        if z.get("lined") and not z.get("yellow") and z["from_m"] < st["to_m"] and z["to_m"] > st["from_m"]:
            out[z["side"]] = BAY_M
    if width - out["L"] - out["R"] < len(st["lanes"]) * MIN_LANE_M:
        return 0.0, 0.0
    return out["L"], out["R"]


def block(st: dict, zones: Sequence[dict], left: np.ndarray, right: np.ndarray, inside) -> tuple[np.ndarray, np.ndarray]:
    """How wide each lane of a stretch is by station, and the middle of the lanes side by side, in metres left of the
    centreline. `left` and `right`: the carriageway's halves; `inside`: the stretch's own stations."""
    own = st.get("motorway")
    if own is not None:
        return (np.full(len(left), own["lane_m"]),
                np.full(len(left), own["from_m"] - len(st["lanes"]) * own["lane_m"] / 2))
    m_l, m_r = _margins(st, zones, float((left + right)[inside].min()))
    return np.minimum((left + right - m_l - m_r) / len(st["lanes"]), MAX_LANE_M), (left - m_l - right + m_r) / 2


def build(found: dict, rb, s, frame: LocalFrame, *, blocked=None, ring=None, zones: Sequence[dict] = (),
          crossings: Sequence[float] = (), middle_paint: str = MATERIAL, twin_m: float = 0.0,
          aside: np.ndarray | None = None, edges_off: dict[str, np.ndarray] | None = None) -> Built:
    """The lines and arrows of `found` (`plan`) on the ribbon `rb`, whose rows are at stations `s`. `blocked`: the
    stations in a side road's, ramp's or roundabout's mouth on either side; `ring`: those of them on a roundabout or
    between a set of signals' lines, which end the lines of a stretch without arrows too (`_bare`); `zones`: the
    parking zones (`core.parking`); `crossings`: the stations of the pedestrian crossings, which an arrow keeps clear
    of; `middle_paint`: the material of the lines between opposing lanes, MATERIAL or YELLOW; `twin_m`: how far either side
    of there two lines run, for a country with two: unbroken, but for dashes on the inside of a lane both ways turn from.
    `aside`: how much of the road's left half is a motorway's hard shoulder, per station; `edges_off`: per side, the stations
    where a motorway's edge line stops, for a side road's or a ramp's mouth."""
    s = np.asarray(s, float)
    stats = {"stretches": 0, "arrows": 0, "lines_m": 0.0, "left_out": 0}
    records: list = []
    stretches = found.get("stretches") or []
    if not stretches:
        return Built([], stats, records)
    surf = _Surface(rb, s)
    left, right = surf.off[:, -1], -surf.off[:, 0]
    paint = Paint()
    put = paint.put
    middle_line = paint if middle_paint == MATERIAL else Paint()
    dividers = []

    def line(t0: float, t1: float, offset, put=put, wide: float = LINE_W_M):
        ts = np.unique(np.concatenate([[t0, t1], s[(s > t0) & (s < t1)]]))
        o = offset(ts)
        k = np.arange(len(ts) - 1) * 2
        put(np.stack([surf.at(ts, o + wide / 2), surf.at(ts, o - wide / 2)], axis=1).reshape(-1, 3),
            np.concatenate([np.column_stack([k, k + 1, k + 3]), np.column_stack([k, k + 3, k + 2])]))
        stats["lines_m"] += t1 - t0

    bare = _bare(s, stretches, blocked, ring)
    for st in [piece for st in stretches for piece in _split(s, st, bare)]:
        record = {"from_m": st["from_m"], "to_m": st["to_m"], "way_ids": st["way_ids"], "lanes": len(st["lanes"])}
        own = st.get("motorway")
        free = _free(s, st["from_m"], st["to_m"], blocked if _arrowed(st) and own is None else bare)
        if free is None:
            stats["left_out"] += 1
            records.append({**record, "left_out": "in_a_mouth"})
            continue
        a, b = free
        lanes = st["lanes"]
        n = len(lanes)
        inside = (s >= a - 0.02) & (s <= b + 0.02)
        lane_w, middle = block(st, zones, left, right, inside)

        def across(k: float, lane_w=lane_w, middle=middle, n=n):
            """The offset of the line `k` lanes from the block's left edge, as a function of the station."""
            return lambda ts: np.interp(ts, s, middle + (n / 2 - k) * lane_w)

        if own is not None:
            _motorway(own, n, a, b, s, (left - (0.0 if aside is None else aside), right), across, edges_off, line)
        solid_m = SOLID_M if _arrowed(st) else 0.0
        for k in range(1, n if own is None else 1):
            d0, d1 = lanes[k - 1][0], lanes[k][0]
            if d0 != d1:
                for side, whole in ((1.0, d0), (-1.0, d1)) if twin_m else ((0.0, 1),):
                    beside = _moved(across(k), side * twin_m)
                    for t0, t1 in [(a, b)] if whole else _dashes(a, b):
                        line(t0, t1, beside, middle_line.put)
                dividers.append((a, b, across(k)))
                continue
            solid = (max(a, b - solid_m), b) if d0 > 0 else (a, min(b, a + solid_m)) if d0 < 0 else (a, b)
            if solid[1] > solid[0]:
                line(*solid, across(k))
            for j in range(int(a // ROAD_TILE_M), int(b // ROAD_TILE_M) + 1):
                t0, t1 = max(j * ROAD_TILE_M, a), min(j * ROAD_TILE_M + DASH_M, b)
                if d0 > 0:
                    t1 = min(t1, solid[0])
                else:
                    t0 = max(t0, solid[1])
                if t1 - t0 > 0.5:
                    line(t0, t1, across(k))
        drawn = 0
        for k, (d, arrows) in enumerate(lanes):
            if not arrows or not d:
                continue
            outline, length = shape(arrows)
            tip = HOLD_M
            for _ in range(MAX_SETS):
                near = [abs((b - x if d > 0 else x - a) - tip - length / 2) for x in crossings]
                if near and min(near) < length / 2 + CROSSING_CLEAR_M:
                    tip += length + 2 * CROSSING_CLEAR_M
                if tip + length > b - a:
                    break
                tail = b - tip - length if d > 0 else a + tip + length
                _arrow(surf, outline, tail, d, across(k + 0.5), put)
                drawn += 1
                tip += REPEAT_M
        stats["stretches"] += 1
        stats["arrows"] += drawn
        records.append({**record, "arrows": drawn, "lane_m": round(float(lane_w[inside].mean()), 2)})
    stats["lines_m"] = round(stats["lines_m"], 1)
    meshes = paint.meshes(frame)
    if middle_line is not paint:
        meshes += middle_line.meshes(frame, f"{MESH_PREFIX}M0", material=middle_paint)
    return Built(meshes, stats, records, dividers)


def _motorway(own: dict, n: int, a: float, b: float, s, half: tuple, across, edges_off, line) -> None:
    """A motorway's lines from `a` to `b` (`core.motorways`): dashes between its lanes, closer and broader beside one that
    leaves or joins, and a broad line along each edge. `half`: how far out its edge is on each side, the hard shoulder not
    counted, which a lane's line stops short of where the road narrows."""
    broad = own["broad_m"]
    at = {"L": half[0] - own["strip_m"][0] + broad / 2, "R": -(half[1] - own["strip_m"][1]) - broad / 2}
    for k in range(1, n):
        beside = k <= own["aside"]
        dash, gap = own["block_m"] if beside else own["dash_m"]
        here = across(k)(s)
        fits = (s >= a - 0.02) & (s <= b + 0.02) & (here < at["L"] - 1.0) & (here > at["R"] + 1.0)
        for j in range(int(a // (dash + gap)), int(b // (dash + gap)) + 1):
            t0, t1 = max(j * (dash + gap), a), min(j * (dash + gap) + dash, b)
            if t1 - t0 > 1.0 and fits[np.searchsorted(s, [t0, t1]).clip(0, len(s) - 1)].all():
                line(t0, t1, across(k), wide=broad if beside else own["line_m"])
    for side, offset in at.items():
        clear = (s >= a - 0.02) & (s <= b + 0.02)
        if edges_off is not None:
            clear &= ~np.asarray(edges_off[side], bool)
        rows = np.flatnonzero(clear)
        for part in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
            if len(part) > 1:
                line(float(s[part[0]]), float(s[part[-1]]), lambda ts, offset=offset: np.interp(ts, s, offset), wide=broad)


def _moved(offset, by: float):
    return lambda ts: offset(ts) + by


def _dashes(a: float, b: float) -> list[tuple[float, float]]:
    """The road texture's own dashes from `a` to `b`."""
    whole = [(max(j * ROAD_TILE_M, a), min(j * ROAD_TILE_M + DASH_M, b)) for j in range(int(a // ROAD_TILE_M), int(b // ROAD_TILE_M) + 1)]
    return [(t0, t1) for t0, t1 in whole if t1 - t0 > 0.5]


def _arrow(surf: _Surface, outline, tail: float, d: int, centre, put) -> None:
    """One arrow, its tail at station `tail`."""
    # To (station, offset from the lane's middle): forwards as drawn; against the route, turned half round.
    lay(surf, shapely.transform(outline, lambda p: np.column_stack([tail + d * p[:, 0], d * p[:, 1]])), centre, put)


def lay(surf: _Surface, placed, centre, put) -> None:
    """A shape in (station, offset from `centre(stations)`), cut at the road's rows and at its columns' lines, so every
    piece is flat on the road's own faces."""
    lo, _, hi, _ = placed.bounds
    s = surf.s
    ts = np.unique(np.concatenate([[lo, hi], s[(s > lo) & (s < hi)]]))
    for t0, t1 in zip(ts, ts[1:]):
        mid = (t0 + t1) / 2
        c = float(centre(np.array([mid]))[0])
        row = int(np.clip(np.searchsorted(s, mid) - 1, 0, len(s) - 2))
        cols = (surf.off[row] + surf.off[row + 1]) / 2 - c
        edges = [-9.0, *cols[1:-1].tolist(), 9.0]
        for y0, y1 in zip(edges, edges[1:]):
            piece = shapely.intersection(placed, shapely.box(t0, y0, t1, y1))
            for poly in shapely.get_parts(piece):
                if poly.geom_type != "Polygon" or poly.area < 1e-5:
                    continue
                for face in shapely.get_parts(shapely.constrained_delaunay_triangles(poly)):
                    p = np.asarray(face.exterior.coords)[:3]
                    put(surf.at(p[:, 0], centre(p[:, 0]) + p[:, 1]), np.array([[0, 1, 2]]))


class Paint:
    """Triangles of paint as they're laid: (e, n, h) on the road, lifted when they're made into meshes."""

    def __init__(self):
        self.pos: list[np.ndarray] = []
        self.tri: list[np.ndarray] = []
        self.count = 0

    def put(self, points: np.ndarray, faces: np.ndarray):
        self.pos.append(points)
        self.tri.append(np.asarray(faces, np.int64) + self.count)
        self.count += len(points)

    def grid(self, at, along, across, width: float, a: float, b: float, height, expect: float, drop_m: float,
             step_m: float) -> int:
        """A bar `width` wide from `a` to `b` along `across` through the point `at`, on a surface read at its own
        points (`height(e, n)`); nothing (0) where one has no road, or is `drop_m` off the height expected."""
        o = np.linspace(a, b, max(int(math.ceil((b - a) / step_m)), 1) + 1)
        p = (np.asarray(at) + o[:, None, None] * np.asarray(across)
             + np.array([1.0, -1.0])[None, :, None] * width / 2 * np.asarray(along)).reshape(-1, 2)
        h = np.asarray(height(p[:, 0], p[:, 1]), float)
        if not np.isfinite(h).all() or np.abs(h - expect).max() > drop_m:
            return 0
        k = np.arange(len(o) - 1) * 2
        self.put(np.column_stack([p, h]),
                 np.concatenate([np.column_stack([k, k + 2, k + 3]), np.column_stack([k, k + 3, k + 1])]))
        return 1

    def triangle(self, at, along, across, foot: float, tall: float, height, expect: float, drop_m: float) -> int:
        """A triangle of paint round the point `at`, its point the way `along` goes, as `grid` lays a bar."""
        at, along, across = (np.asarray(v, float) for v in (at, along, across))
        p = np.array([at - along * tall / 2 - across * foot / 2, at - along * tall / 2 + across * foot / 2,
                      at + along * tall / 2])
        h = np.asarray(height(p[:, 0], p[:, 1]), float)
        if not np.isfinite(h).all() or np.abs(h - expect).max() > drop_m:
            return 0
        (ax, ay), (bx, by) = p[1] - p[0], p[2] - p[0]
        self.put(np.column_stack([p, h]), np.array([[0, 1, 2] if ax * by - ay * bx > 0 else [0, 2, 1]]))
        return 1

    def meshes(self, frame: LocalFrame, name: str = f"{MESH_PREFIX}0", lift_m: float = LIFT_M,
               material: str = MATERIAL) -> list[Mesh]:
        from mapcreator.core.mesh import soup_meshes

        if not self.pos:
            return []
        p = np.vstack(self.pos)
        p[:, 2] += lift_m
        # One piece per few thousand triangles, so a long road's paint splits under the vertex limit.
        faces = np.vstack(self.tri)
        # The texture tiles every metre of ground: only its faint wear shows.
        uv = (p[:, :2] - p[:, :2].min(axis=0)) / 2.0
        pieces = [(p, uv, faces[k:k + 5000]) for k in range(0, len(faces), 5000)]
        return soup_meshes(name, material, pieces, frame)


def texture(size: int = 64, paint: tuple[int, int, int] = PAINT_WHITE) -> Image.Image:
    """Road paint, a little worn, as the road texture's own lines are."""
    from mapcreator.core.textures import tileable_noise

    wear = tileable_noise(size, 0.8, 31)[..., None]
    return Image.fromarray(np.clip(np.array(paint) * (0.92 + 0.08 * wear), 0, 255).astype(np.uint8))
