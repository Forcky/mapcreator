"""Parking restrictions along a kerbed town road: phase 3b of the kerbs and footpaths research (answered 2 Dec 2026,
Q1-Q7 and Q10): the bay marks, the yellow no-stopping lines and the parking signs, from a council's kerb restrictions
(the City of Hobart's Road Kerb Use, `providers.councils.kerb_use`; Brisbane City Council's parking lines,
`providers.councils.parking_lines`; the City of Melbourne's parking bays, `providers.councils.melbourne_bays`; the City of
Sydney's accessible bays, `providers.councils.sydney_bays`; Launceston's and the City of Perth's bays,
`providers.councils.kerb_bays`), and the bay marks OSM's `parking:*` gives.

**Paint, not parked cars** (Q1): a closed road's kerbs are cleared, so nothing here stands in the road. The marks are
drawn only, lifted PAINT_LIFT_M over the road and the kerb's channel, which they follow; the drivable road and the
racing line don't change.

**From data, never from rules** (Q2). Where a council's line says what a length of kerb is (`project`, the section
stage): each restriction's line is sampled every metre and taken to the route's nearest station, kept where it lies
COUNCIL_NEAR_M to COUNCIL_REACH_M out on a kerbed side, within SNAP_M of the kerb face as built and running within
45 degrees of the road (the kerb lines' own rule, `kerbs.COUNCIL_*`); the stretch between a line's first and last kept
stations is that restriction's, on that side. The layer's geometry is often sketched, so a restriction is drawn on
the kerb as built by station, never where its line lies. Where two overlap, the more restrictive (`PRIORITY`) wins.
Runs of one restriction are zones (two of one restriction within MERGE_GAP_M, nothing between, are one); a zone
under MIN_ZONE_M is dropped. Angle bays whose depth would leave less than MIN_LANE_M of the carriageway as built, beside
the other kerb's bays, or reach within half of it of the road's middle, get parallel marks instead (`_fit_angles`). The council's "Prohibition" lines (footpath
rules for skateboards and bicycles) aren't kerb restrictions and are left out.
A source that says what is painted (Brisbane's lines are the paint itself) sets a restriction's `yellow`, `lined`,
`signed` and `angle` (`kerb_use.Restriction`); where it leaves them None they follow from the type and the notes, as
Hobart's do. Its `parking` type is parking with no restriction known (no sign to draw).
Where OSM's `parking:<side>` (or `parking:lane:<side>`) gives parked cars an orientation on a kerbed stretch with no
council zone (`osm_zones`), it's a bay zone of its own, kept OSM_JUNCTION_CLEAR_M (OSM_SIGNALS_CLEAR_M at signals)
from every side road's mouth: the road rules' no-stopping distances (ARR r 170).

**Bay marks** (Q3; `paint`): in metered, time-limited, disabled, loading and motorcycle zones, unless the notes say
the zone isn't lined, and OSM's parallel zones: BAY_M parallel bays (the zone's length over `Number_Spaces` where that's
BAY_MIN_M to BAY_MAX_M), each division a TICK_M tick square to the kerb with a bar along the bays' outer edge,
BAY_WIDTH_M from the kerb face: a T between two bays, an L at a zone's end (AS 2890.5:2020's sizes as quoted; the
marks' own figures are estimates). Angle zones (OSM's diagonal and perpendicular, a council's with an `angle`) get
lines at their angle, ANGLE_BAY_M apart, or the zone's length over its bays where it counts them.
80 mm white lines. **Yellow lines:** along a no-stopping zone whose notes say "yellow line", YELLOW_OUT_M out from the
kerb face, in the channel. No mark crosses a driveway's crossing, a pram ramp or a side road's mouth.

**Parking signs** (Q4-Q7; `signs`): every zone but a driveway, a yellow-lined no-stopping zone (unless its notes say
signs too) and an OSM zone gets a post at each end, POST_IN_M inside it, shared where two zones meet within
SHARE_M, and repeaters at most REPEAT_M apart along it; a bus stop gets one post, at the end traffic reaches first.
Posts stand `kerbs.POST_BEHIND_M` behind the kerb face, as the other posts do, none within END_CLEAR_M of the route's
ends (the grid and pits: the regulatory signs' rule), kept off side roads' mouths, driveways' crossings and pram ramps (moved into the zone by MAX_SHIFT_M, or up to half a long zone to MAX_END_SHIFT_M, or left
out), and are solid (Q7). Each zone's panel
faces traffic coming along that kerb, square to it, its lower edge PANEL_BOTTOM_M over the footpath; panels for zones
meeting at a post stack. **The faces are our own** (Q6; `atlas`): drawn in Overpass from the layer's fields, green on
white for parking, red on white for restrictions, white on blue for disabled parking, with arrows: one pointing into
the zone at its ends (right for "ahead", seen by the driver approaching: an estimate of the practice), both ways on a
repeater. No artwork is copied.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from mapcreator.core import kerbs as kc
from mapcreator.core import furniture, lettering, signals
from mapcreator.core.scene import LocalFrame, Mesh

FORMAT_VERSION = 1

# -- the council's types (`providers.councils.kerb_use.TYPES`) ----------------------------------------------------------
DRIVEWAY, NO_STOPPING, BUS_STOP, PROHIBITION = "roadrive", "roanostd", "roabus", "roaprohib"
# The more restrictive first: where two overlap, the first wins.
PRIORITY = ("roadrive", "roanostd", "roaclwy", "roabus", "roabuszon", "roataxi", "roaldzn", "roadis", "roanoprk",
            "roameter", "roaptl", "roamptl", "roamp", "roaresp", "roaothp", "parking")
PARKING = "parking"  # parking, its restriction unknown (a source of paint alone: `providers.councils.parking_lines`)
BAY_TYPES = frozenset({"roameter", "roaptl", "roadis", "roaldzn", "roamp", "roamptl", "parking"})
# Bays too, but only where a source says that they're marked: residents' and permit holders'.
MARKABLE = BAY_TYPES | {"roaresp", "roaothp"}
RESTRICTIVE = frozenset({"roanostd", "roanoprk", "roaldzn", "roabuszon", "roabus", "roataxi", "roaclwy"})
OSM_TYPES = {"parallel": "osm_parallel", "diagonal": "osm_diagonal", "perpendicular": "osm_perpendicular"}

# -- projection (`project`) ------------------------------------------------------------------------------------------
SAMPLE_M = 1.0
SNAP_M = 3.0  # a line further than this from the kerb face as built isn't that kerb's (86.5% of its points are within
#               3 m of the council's Top of Kerb in the CBD, the research measured)
FILL_GAP = 3  # stations: a line's kept stations this close are one stretch
MIN_ZONE_M = 3.0
MERGE_GAP_M = 3.0  # two lengths of one restriction this near, with nothing between, are one zone
MIN_LANE_M = 3.0  # angle bays leave at least this much of the carriageway clear, or are drawn parallel (`_fit_angles`)
OSM_JUNCTION_CLEAR_M = 10.0  # ARR r 170: no stopping within 10 m of an intersecting road
OSM_SIGNALS_CLEAR_M = 20.0  # 20 m at traffic lights

# -- paint (`paint`) -------------------------------------------------------------------------------------------------
BAY_M = 6.0  # AS 2890.5:2020's intermediate parallel space (6.0-6.7 m), as quoted
BAY_MIN_M, BAY_MAX_M = 5.4, 6.7
BAY_WIDTH_M = 2.1  # the bays' outer edge from the kerb face (2.0-2.3 m at 50 km/h or less)
TICK_M = 0.6  # each division's tick, square to the kerb, in from the outer edge (estimate)
T_BAR_M = 1.0  # a T's bar along the outer edge, centred on the tick (estimate)
L_BAR_M = 0.5  # an L's, into the zone (estimate)
LINE_W_M = 0.08  # 80 mm lines
ANGLE_BAY_M = 2.6  # angle bays' spacing along the kerb (estimate), unless the zone counts its bays:
ANGLE_BAY_MIN_M, ANGLE_BAY_MAX_M = 2.3, 4.5  # then its length over the count, where it's this
ANGLE_BAY_DEPTH_M = 5.0  # and their lines' reach out from the kerb (estimate)
YELLOW_OUT_M = 0.3  # the yellow line's middle, out from the kerb face: in the 450 mm channel
PAINT_LIFT_M = 0.015
NOT_LINED = re.compile(r"\b(no|not)\s+(lines?|lined|marked)\b|\bunmarked\b", re.I)
YELLOW = re.compile(r"yellow\s+line", re.I)
SIGNED = re.compile(r"\bsign", re.I)

# -- signs (`signs`) ---------------------------------------------------------------------------------------------------
POST_IN_M = 0.3  # an end post stands this far inside its zone
SHARE_M = 3.0  # two zones' end posts this near are one post
REPEAT_M = 30.0  # repeaters at most this far apart (Q5)
MAX_SHIFT_M = 3.0  # a post moves this far into its zone to stand clear, or half a long zone's length, to MAX_END_SHIFT_M
MAX_END_SHIFT_M = 8.0
SIGHT_M = 5.0  # no parking post this short of a no-turn sign, where it can move: from 40 m its panels would cover the sign
SIGHT_ASIDE_M = 1.5  # a sign this far to either side of the post's line of sight along the road is behind it
PANEL_W_M, PANEL_H_M = 0.4, 0.6  # estimates (AS 1742.11's sizes aren't public)
PANEL_BOTTOM_M = 2.0  # AS 1428.1's 2,000 mm headroom over a path, as council drawings quote it
PANEL_GAP_M = 0.05
MAX_PANELS = 3
POST_D = 0.06
PLATE_M = 0.008
POST_CLEAR_M = 0.8  # no parking post this near another post
END_CLEAR_M = signals.END_CLEAR_M  # nor this near the route's ends, where the grid, pits and hot-lap start stand, as
#                                   the regulatory signs keep clear (a Lonsdale Street post stood 2.7 m from a spawn)
MATERIAL = "parking"
RETRO_MATERIAL = "parking_retro"
PAINT_MATERIAL = "parking_paint"
TEXTURE = "parking"
MESH_PREFIX = "PARKING"  # PARKING_k; the posts' colliders 1WALL_PARKING_k
KN5_PROPERTIES = {
    MATERIAL: {"ksAmbient": 0.4, "ksDiffuse": 0.6, "ksSpecular": 0.0, "ksSpecularEXP": 10.0},
    RETRO_MATERIAL: {"ksAmbient": 0.4, "ksDiffuse": 0.6, "ksSpecular": 0.0, "ksSpecularEXP": 10.0},
    PAINT_MATERIAL: {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.0, "ksSpecularEXP": 28.0},
}
NIGHT_DIFFUSE = {RETRO_MATERIAL: furniture.SIGN_FACE_NIGHT}
GREEN, RED, BLUE = (0, 112, 60), (196, 28, 36), (0, 84, 166)
WHITE, BLACK = (246, 246, 242), (12, 12, 12)
PAINT_WHITE, PAINT_YELLOW = (232, 232, 226), (236, 182, 20)


# =====================================================================================================================
# Zones: the section stage
# =====================================================================================================================

def _flags(kind: str, notes: str | None, r=None) -> dict:
    """A zone's `yellow`, `lined` and `signed`: from its type and notes, unless its restriction `r` sets them."""
    notes = notes or ""
    yellow = kind == NO_STOPPING and bool(YELLOW.search(notes))
    out = {"yellow": yellow, "lined": kind in BAY_TYPES and not NOT_LINED.search(notes),
           "signed": kind not in (DRIVEWAY, PROHIBITION, PARKING) and (not yellow or bool(SIGNED.search(notes)))}
    for k in out:
        v = getattr(r, k, None)
        if v is not None:
            out[k] = bool(v)
    angle = getattr(r, "angle", None)
    return out | ({"angle": float(angle)} if angle is not None else {})


def _key(r) -> tuple:
    """What makes two restrictions one zone where they meet."""
    return (r.type, r.park_time, r.day_from, r.day_to, r.time_from, r.time_to, r.notes, getattr(r, "yellow", None),
            getattr(r, "lined", None), getattr(r, "signed", None), getattr(r, "angle", None))


def project(s, xy, heading, half_l, half_r, kerb: dict, restrictions: Sequence) -> list[dict]:
    """A council's restrictions (`kerb_use.Restriction`s) on the route's kerbs (module notes), as zones: each {"side",
    "from_m", "to_m" (stations), "type", "park_time", "spaces", "day_from", "day_to", "time_from", "time_to", "notes",
    "yellow", "lined", "signed", "ids"}, ordered by side and station. `kerb`: each side's kerb weight per station."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float), np.asarray(heading, float)
    n = len(s)
    if n < 2 or not restrictions:
        return []
    step = float(s[1] - s[0])
    nrm = np.column_stack([-np.sin(heading), np.cos(heading)])
    face = {"L": np.asarray(half_l, float) + kc.CHANNEL_M, "R": np.asarray(half_r, float) + kc.CHANNEL_M}
    tree = cKDTree(xy)
    rank = {t: k for k, t in enumerate(PRIORITY)}
    best = {side: np.full(n, len(PRIORITY), int) for side in "LR"}
    which = {side: np.full(n, -1, int) for side in "LR"}
    cos_max = math.cos(math.radians(kc.COUNCIL_PARALLEL_DEG))
    for k, r in enumerate(restrictions):
        if r.type not in rank:
            continue  # "Prohibition", or a type the layer didn't have
        line = r.line
        length = float(line.length)
        if length <= 0:
            continue
        d = np.append(np.arange(0.0, length, SAMPLE_M), length)
        pts = shapely.get_coordinates(shapely.line_interpolate_point(line, d))
        ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(d + 0.5, length)))
        back = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(d - 0.5, 0.0)))
        tang = ahead - back
        tang /= np.maximum(np.hypot(*tang.T), 1e-9)[:, None]
        _, i = tree.query(pts)
        off = ((pts - xy[i]) * nrm[i]).sum(axis=1)
        along = np.abs(tang[:, 0] * np.cos(heading[i]) + tang[:, 1] * np.sin(heading[i]))
        for side, sign in (("L", 1.0), ("R", -1.0)):
            dist = sign * off
            ok = ((dist >= kc.COUNCIL_NEAR_M) & (dist <= kc.COUNCIL_REACH_M) & (np.abs(dist - face[side][i]) <= SNAP_M)
                  & (along >= cos_max) & (kerb[side][i] > 0.5) & (i > 0) & (i < n - 1))
            got = np.unique(i[ok])
            if not len(got):
                continue
            for part in np.split(got, np.flatnonzero(np.diff(got) > FILL_GAP) + 1):
                a, b = int(part[0]), int(part[-1]) + 1
                if len(part) < 2 and length > 2 * SAMPLE_M:
                    continue  # a stray point of a line that's another kerb's
                span = slice(a, b)
                wins = rank[r.type] < best[side][span]
                best[side][span] = np.where(wins, rank[r.type], best[side][span])
                which[side][span] = np.where(wins, k, which[side][span])
    zones = []
    for side in "LR":
        w = which[side]
        keys = [(_key(restrictions[j]) if j >= 0 else None) for j in w]
        pieces = []  # (key, from_m, to_m, restriction indices)
        i = 0
        while i < n:
            if keys[i] is None:
                i += 1
                continue
            j = i
            while j < n and keys[j] == keys[i]:
                j += 1
            from_m, to_m = float(s[i]) - step / 2, float(s[j - 1]) + step / 2
            got = set(w[i:j].tolist())
            if pieces and pieces[-1][0] == keys[i] and from_m - pieces[-1][2] <= MERGE_GAP_M:
                pieces[-1] = (keys[i], pieces[-1][1], to_m, pieces[-1][3] | got)  # one zone with a gap in its line
            else:
                pieces.append((keys[i], from_m, to_m, got))
            i = j
        for _, from_m, to_m, got in pieces:
            if to_m - from_m < MIN_ZONE_M:
                continue
            r = restrictions[min(got)]
            used = {restrictions[m].id: restrictions[m] for m in got}
            spaces = sum(int(x.spaces or 0) for x in used.values()) or None
            zones.append({"side": side, "from_m": round(from_m, 2), "to_m": round(to_m, 2), "type": r.type,
                          "park_time": r.park_time, "spaces": spaces, "day_from": r.day_from, "day_to": r.day_to,
                          "time_from": r.time_from, "time_to": r.time_to, "notes": r.notes,
                          **_flags(r.type, r.notes, r), "ids": sorted(int(x) for x in used)})
    _fit_angles(zones, s, half_l, half_r)
    return zones


def _fit_angles(zones: list[dict], s: np.ndarray, half_l, half_r) -> None:
    """Angle bays where the carriageway as built can't hold them: its kerb faces' distance apart, less the angle bays'
    ANGLE_BAY_DEPTH_M and whatever the other kerb's zones take (their depth, or BAY_WIDTH_M for parallel bays), must
    leave MIN_LANE_M, and the bays must end at least half of MIN_LANE_M short of the road's middle, where the racing
    and AI lines run; or the bays get parallel marks (`angle_dropped`: the angle they had). A street the rule builds
    narrower than it is (Melbourne's CBD) would otherwise have its angle bays painted across the traffic lane."""
    width = np.asarray(half_l, float) + np.asarray(half_r, float) + 2 * kc.CHANNEL_M
    taken = {side: np.zeros(len(s)) for side in "LR"}
    for z in zones:
        if not z.get("lined") or not (z["type"] in MARKABLE):
            continue
        on = (s >= z["from_m"]) & (s <= z["to_m"])
        depth = ANGLE_BAY_DEPTH_M if z.get("angle") else BAY_WIDTH_M
        taken[z["side"]][on] = np.maximum(taken[z["side"]][on], depth)
    for z in zones:
        if not z.get("angle"):
            continue
        on = (s >= z["from_m"]) & (s <= z["to_m"])
        other = "R" if z["side"] == "L" else "L"
        own = (np.asarray(half_l if z["side"] == "L" else half_r, float) + kc.CHANNEL_M)[on]
        if on.any() and (float((width[on] - ANGLE_BAY_DEPTH_M - taken[other][on]).min()) < MIN_LANE_M
                         or float((own - ANGLE_BAY_DEPTH_M).min()) < MIN_LANE_M / 2):
            z["angle_dropped"] = z.pop("angle")


def _osm_orientation(tags: dict, side: str) -> str | None:
    """OSM's orientation of the parked cars on a way's side ("left", "right"): `parking:<side>` (or `:both`) `lane`,
    `street_side` or `on_kerb`-less values with `parking:<side>:orientation`; or the older `parking:lane:<side>` set to
    `parallel`, `diagonal` or `perpendicular`. None where none is given."""
    for s in (side, "both"):
        v = str(tags.get(f"parking:{s}") or "").strip().lower()
        if v in ("lane", "street_side"):
            o = str(tags.get(f"parking:{s}:orientation") or tags.get(f"parking:both:orientation") or "").lower()
            if o in OSM_TYPES:
                return o
        old = str(tags.get(f"parking:lane:{s}") or "").strip().lower()
        if old in OSM_TYPES:
            return old
    return None


def osm_zones(s, run, run_tags: list[dict], reversed_runs, kerb: dict, council: list[dict], keep_clear: dict) -> list:
    """Bay zones where OSM gives parked cars an orientation (`_osm_orientation`) on a kerbed side with no council zone,
    less `keep_clear` (per side, the stations near a side road's mouth)."""
    s, run = np.asarray(s, float), np.asarray(run, int)
    n = len(s)
    if n < 2:
        return []
    step = float(s[1] - s[0])
    taken = {side: np.zeros(n, bool) for side in "LR"}
    for z in council:
        taken[z["side"]] |= (s >= z["from_m"]) & (s <= z["to_m"])
    out = []
    for side in "LR":
        orient = np.array([None] * n, dtype=object)
        for r, tags in enumerate(run_tags):
            way_side = {"L": "left", "R": "right"}[side]
            if reversed_runs is not None and reversed_runs[r]:
                way_side = "right" if way_side == "left" else "left"
            orient[run == r] = _osm_orientation(tags, way_side)
        on = (orient != None) & (np.asarray(kerb[side]) >= 0.99) & ~taken[side] & ~np.asarray(keep_clear[side], bool)  # noqa: E711
        for a, b in kc._runs(on):
            for c, d in _same(orient, a, b):
                if s[d - 1] - s[c] + step >= MIN_ZONE_M:
                    out.append({"side": side, "from_m": round(float(s[c]) - step / 2, 2),
                                "to_m": round(float(s[d - 1]) + step / 2, 2), "type": OSM_TYPES[orient[c]],
                                "yellow": False, "lined": True, "signed": False})
    return out


def _same(values, a: int, b: int):
    """Runs of equal values between a and b."""
    i = a
    while i < b:
        j = i
        while j < b and values[j] == values[i]:
            j += 1
        yield i, j
        i = j


def driveways(zones: list[dict]) -> list:
    """The council's driveways as mouths for `kerbs.crossovers` (Q10), beside OSM's."""
    return [CouncilDriveway(z["side"], z["from_m"], z["to_m"]) for z in zones if z["type"] == DRIVEWAY]


@dataclass
class CouncilDriveway:
    """A driveway from a council's kerb restrictions, as `kerbs.crossovers` reads a mouth."""
    side: str
    s0: float
    s1: float
    junction: dict = field(default_factory=lambda: {"kind": "council_driveway", "way_id": None})


def summary(zones: list[dict]) -> dict:
    by = {}
    for z in zones:
        by[z["type"]] = round(by.get(z["type"], 0.0) + z["to_m"] - z["from_m"], 1)
    return {"zones": len(zones), "zone_m": dict(sorted(by.items())),
            "yellow_zones": sum(bool(z.get("yellow")) for z in zones),
            "signed_zones": sum(bool(z.get("signed")) for z in zones)}


# =====================================================================================================================
# Panels
# =====================================================================================================================

DAYS = {"mon": "MON", "tue": "TUE", "tues": "TUE", "wed": "WED", "thu": "THU", "thur": "THU", "thurs": "THU",
        "fri": "FRI", "sat": "SAT", "sun": "SUN"}


def limit_text(park_time: str | None) -> str | None:
    """`Park_Time` as a sign has it: "2P" stays, minutes become hours ("60" is 1P, "30" is 1/2P), else "<n> MIN"."""
    v = (park_time or "").strip().upper()
    if not v:
        return None
    if re.fullmatch(r"\d+(\.\d+)?P|\d/\dP|P", v):
        return v
    m = re.fullmatch(r"(\d+)\s*(MIN|MINS|M)?", v)
    if not m:
        return v[:8]
    mins = int(m.group(1))
    if mins and mins % 60 == 0:
        return f"{mins // 60}P"
    return {30: "1/2P", 15: "1/4P"}.get(mins, f"{mins} MIN")


def _time(v: str | None) -> str | None:
    v = (v or "").strip().lower().replace(" ", "")
    if not v:
        return None
    if "midnight" in v:
        return "MIDNIGHT"
    if "noon" in v:
        return "NOON"
    return v.upper()


def _day(v: str | None) -> str | None:
    v = (v or "").strip().lower().rstrip(".")
    return DAYS.get(v, v[:3].upper() if v else None)


def panel_lines(z: dict) -> tuple[str, ...]:
    """A zone's panel, line by line: its limit or kind, then what it applies to, its times and its days."""
    kind = z["type"]
    limit = limit_text(z.get("park_time"))
    t0, t1 = _time(z.get("time_from")), _time(z.get("time_to"))
    d0, d1 = _day(z.get("day_from")), _day(z.get("day_to"))
    times = f"{t0}-{t1}" if t0 and t1 else None
    days = (d0 if d0 == d1 else f"{d0}-{d1}") if d0 and d1 else (d0 or d1)
    head = {"roanostd": ("NO", "STOPPING"), "roanoprk": ("NO", "PARKING"), "roaclwy": ("CLEARWAY",),
            "roabuszon": ("BUS", "ZONE"), "roabus": ("BUS", "STOP"), "roataxi": ("TAXI", "ZONE"),
            "roaldzn": ("LOADING", "ZONE"), "roadis": ("DISABLED", "ONLY"),
            "roamp": ("MOTOR", "BIKES ONLY"), "roamptl": ("MOTOR", "BIKES ONLY")}.get(kind)
    lines: list[str] = []
    if kind in ("roameter", "roaptl", "roaresp", "roaothp") or (limit and kind in ("roamptl", "roadis", "roaldzn")):
        lines.append(limit or "P")
    if head:
        lines += list(head)
    if kind == "roameter":
        lines.append("METER")
    elif kind == "roaresp":
        area = re.search(r"area\s*(\d+)", z.get("notes") or "", re.I)
        lines += [f"AREA {area.group(1)} PERMITS" if area else "PERMIT HOLDERS", "EXCEPTED"]
    elif kind == "roaothp":
        lines.append("PERMIT ZONE")
    if times:
        lines.append(times)
    if days:
        lines.append(days)
    return tuple(lines[:6])


def colours(kind: str) -> tuple[tuple, tuple]:
    """(ink, ground) for a zone's panel: red on white for a restriction, white on blue for disabled parking, green on
    white for parking."""
    if kind == "roadis":
        return WHITE, BLUE
    return (RED, WHITE) if kind in RESTRICTIVE else (GREEN, WHITE)


CELL_W, CELL_H = 128, 192  # one panel (PANEL_W_M x PANEL_H_M), in the atlas
SCALE = 4  # drawn this much larger, then reduced
COLS = 8


@dataclass
class Atlas:
    image: Image.Image
    cells: dict


def _arrow(d: ImageDraw.ImageDraw, box, arrow: str, ink) -> None:
    """An arrow along the panel's bottom: "R" (pointing right), "L", or "B" (both ways)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cy = (y0 + y1) / 2
    t = max(h * 0.18, 2)
    head = h * 0.42
    left, right = x0 + 0.1 * w, x1 - 0.1 * w
    d.rectangle([left + (head if arrow in "LB" else 0), cy - t / 2, right - (head if arrow in "RB" else 0), cy + t / 2],
                fill=ink)
    if arrow in "RB":
        d.polygon([(right - head, cy - head * 0.8), (right, cy), (right - head, cy + head * 0.8)], fill=ink)
    if arrow in "LB":
        d.polygon([(left + head, cy - head * 0.8), (left, cy), (left + head, cy + head * 0.8)], fill=ink)


def _wheelchair(d: ImageDraw.ImageDraw, box, ink) -> None:
    """Our own simple wheelchair symbol: a head, a seated body and a wheel."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    t = max(int(0.08 * w), 2)
    d.ellipse([x0 + 0.38 * w, y0, x0 + 0.56 * w, y0 + 0.18 * h], fill=ink)
    d.line([(x0 + 0.46 * w, y0 + 0.22 * h), (x0 + 0.46 * w, y0 + 0.55 * h), (x0 + 0.78 * w, y0 + 0.55 * h),
            (x0 + 0.86 * w, y0 + 0.85 * h)], fill=ink, width=t)
    d.ellipse([x0 + 0.12 * w, y0 + 0.42 * h, x0 + 0.66 * w, y1], outline=ink, width=t)


def atlas(panels: Sequence[tuple]) -> Atlas:
    """Every distinct panel (kind, lines, arrow) a build needs, a CELL_W x CELL_H cell each, with the post's steel,
    the panels' backs and the paint colours in the first cells: each panel drawn SCALE times larger on its own and
    reduced into its cell."""
    keys = list(dict.fromkeys(panels))
    plain = ["galv", "back", "paint_white", "paint_yellow"]
    count = len(plain) + len(keys)
    rows = max(math.ceil(count / COLS), 1)
    width, height = COLS * CELL_W, 1 << max(int(math.ceil(math.log2(rows * CELL_H))), 8)
    img = Image.new("RGB", (width, height), (40, 40, 40))
    cells = {}

    def place(k):
        col, row = k % COLS, k // COLS
        x0, y0 = col * CELL_W, row * CELL_H
        return x0, y0, x0 + CELL_W, y0 + CELL_H

    for k, (name, colour) in enumerate(zip(plain, [(156, 160, 158), (150, 152, 150), PAINT_WHITE, PAINT_YELLOW])):
        x0, y0, x1, y1 = place(k)
        cells[name] = (x0 / width, y0 / height, x1 / width, y1 / height)
        img.paste(colour, (x0, y0, x1, y1))
    for k, key in enumerate(keys, start=len(plain)):
        kind, lines, arrow = key
        x0, y0, x1, y1 = place(k)
        cells[key] = (x0 / width, y0 / height, x1 / width, y1 / height)
        big = Image.new("RGB", (CELL_W * SCALE, CELL_H * SCALE), (40, 40, 40))
        d = ImageDraw.Draw(big)
        X0, Y0, X1, Y1 = 0, 0, CELL_W * SCALE, CELL_H * SCALE
        ink, ground = colours(kind)
        d.rectangle([X0, Y0, X1 - 1, Y1 - 1], fill=BLACK if ground == WHITE else WHITE)
        m = int(0.03 * (X1 - X0))
        d.rectangle([X0 + m, Y0 + m, X1 - 1 - m, Y1 - 1 - m], fill=ground)
        w, h = X1 - X0, Y1 - Y0
        top = Y0 + 0.05 * h
        body = list(lines)
        if kind == "roadis":
            _wheelchair(d, (X0 + 0.3 * w, top, X1 - 0.3 * w, top + 0.26 * h), ink)
            top += 0.3 * h
        avail = Y0 + 0.8 * h - top
        if body:
            first_big = not (kind in RESTRICTIVE or kind == "roadis")
            weights = [2.2 if (k2 == 0 and first_big) else 1.0 for k2 in range(len(body))]
            unit = avail / sum(weights)
            # One size for the small lines, the largest each of them fits; the limit's own, larger.
            small = [lettering.fit(d, text, 0.84 * w, 0.78 * unit * wt)
                     for text, wt in zip(body, weights) if wt == 1.0]
            size = min(f.size for f in small) if small else None
            y = top
            for text, wt in zip(body, weights):
                hh = unit * wt
                f = lettering.fit(d, text, 0.84 * w, 0.78 * hh) if wt != 1.0 else lettering.font(size)
                bx0, by0, bx1, by1 = d.textbbox((0, 0), text, font=f)
                d.text((X0 + w / 2 - (bx0 + bx1) / 2, y + hh / 2 - (by0 + by1) / 2), text, fill=ink, font=f)
                y += hh
        _arrow(d, (X0 + 0.08 * w, Y0 + 0.82 * h, X1 - 0.08 * w, Y0 + 0.95 * h), arrow, ink)
        img.paste(big.resize((CELL_W, CELL_H), Image.Resampling.LANCZOS), (x0, y0))
    return Atlas(img, cells)


# =====================================================================================================================
# Paint: the mesh stage
# =====================================================================================================================

def _row_points(rb, side: str, inward: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Per ribbon row, the point `inward` metres from the kerb face toward the road's middle (e, n, h): on the road
    beyond the channel's lip (along the row's road columns), or in the channel inside it (the kerb's drawn channel,
    dipping `kerbs.CHANNEL_DIP_M` to the face's toe where kerbed, weight `k`)."""
    rows = rb.e.shape[0]
    inward = np.broadcast_to(np.asarray(inward, float), (rows,))
    cols = range(rb.road_cols.start, rb.road_cols.stop)
    order = list(cols) if side == "L" else list(cols)[::-1]
    e, n, h = rb.e[:, order], rb.n[:, order], rb.h[:, order]  # from this side's edge inward
    out = np.zeros((rows, 3))
    seg = np.hypot(np.diff(e, axis=1), np.diff(n, axis=1))
    cum = np.concatenate([np.zeros((rows, 1)), np.cumsum(seg, axis=1)], axis=1)
    on_road = inward - kc.CHANNEL_M  # beyond the lip
    for r in range(rows):
        d = on_road[r]
        if d >= 0:
            out[r] = [np.interp(d, cum[r], e[r]), np.interp(d, cum[r], n[r]), np.interp(d, cum[r], h[r])]
        else:  # in the channel: out from the lip, away from the next column in
            ux, uy = e[r, 0] - e[r, 1], n[r, 0] - n[r, 1]
            norm = math.hypot(ux, uy) or 1.0
            back = -d  # metres out from the lip
            dip = -kc.CHANNEL_DIP_M * float(k[r]) * back / kc.CHANNEL_M
            out[r] = [e[r, 0] + ux / norm * back, n[r, 0] + uy / norm * back, h[r, 0] + dip]
    return out


def _at(pts: np.ndarray, s: np.ndarray, t) -> np.ndarray:
    """Points between rows at stations `t`, linearly."""
    t = np.atleast_1d(np.asarray(t, float))
    return np.column_stack([np.interp(t, s, pts[:, c]) for c in range(3)])


def _strip(part, a: np.ndarray, b: np.ndarray, cell) -> None:
    """Quads between two rows of points (each (m, 3)), up-facing, into a builder's part with the cell's middle."""
    pos, nrm, uv, tri = part
    u0, v0, u1, v1 = cell
    uc, vc = (u0 + u1) / 2, (v0 + v1) / 2
    i = len(pos)
    m = len(a)
    for p, q in zip(a, b):
        pos.extend([p + [0.0, 0.0, PAINT_LIFT_M], q + [0.0, 0.0, PAINT_LIFT_M]])
        nrm.extend([np.array([0.0, 0.0, 1.0])] * 2)
        uv.extend([(uc, vc)] * 2)
    for j in range(m - 1):
        a0 = i + 2 * j
        tri.extend([(a0, a0 + 1, a0 + 3), (a0, a0 + 3, a0 + 2)])


@dataclass
class Painted:
    bays: int = 0
    bay_zones: int = 0
    yellow_m: float = 0.0
    lines_m: float = 0.0


def free_runs(s: np.ndarray, lo: float, hi: float, blocked: np.ndarray) -> list[tuple[float, float]]:
    """The parts of [lo, hi] (stations) clear of `blocked` stations, each a station's half-step short of a blocked one."""
    s = np.asarray(s, float)
    step = float(s[1] - s[0]) if len(s) > 1 else 1.0
    inside = (s >= lo - 1e-6) & (s <= hi + 1e-6)
    out = []
    for a, b in kc._runs(inside & ~np.asarray(blocked, bool)):
        x0 = lo if a == 0 or not blocked[a - 1] or s[a - 1] < lo - 1e-6 else s[a] - step / 2
        x1 = hi if b >= len(s) or not blocked[b] or s[b] > hi + 1e-6 else s[b - 1] + step / 2
        x0, x1 = max(x0, lo), min(x1, hi)
        if x1 > x0:
            out.append((float(x0), float(x1)))
    return out


def paint(b: signals._Builder, zones: list[dict], rb, s: np.ndarray, k: dict, blocked: dict) -> Painted:
    """The zones' bay marks and yellow lines (module notes) on the road and channel of ribbon `rb` (rows at stations
    `s`), into builder `b`'s PAINT_MATERIAL, clear of `blocked` (per side: stations of a driveway's crossing, a pram
    ramp or a side road's mouth). `k`: each side's kerb weight."""
    s = np.asarray(s, float)
    out = Painted()
    part = b.part(PAINT_MATERIAL)
    white, yellow = b.tex.cells["paint_white"], b.tex.cells["paint_yellow"]
    cache: dict = {}

    def line_pts(side, inward):
        key = (side, round(inward, 3))
        if key not in cache:
            cache[key] = _row_points(rb, side, np.full(len(s), inward), k[side])
        return cache[key]

    def along(side, t0, t1, inward, half_w, cell):
        """A line along the kerb from t0 to t1, `inward` from the face, 2 x half_w wide."""
        ts = np.unique(np.concatenate([[t0, t1], s[(s > t0) & (s < t1)]]))
        _strip(part, _at(line_pts(side, inward - half_w), s, ts), _at(line_pts(side, inward + half_w), s, ts), cell)
        return t1 - t0

    def across(side, t, in0, in1, cell, angle_deg=90.0):
        """A tick across the kerb at station t, from in0 to in1 inward of the face; at an angle (degrees from the
        kerb, leaning with the stations) for angle bays."""
        lean = 0.0 if angle_deg >= 89.9 else (in1 - in0) / math.tan(math.radians(angle_deg))
        hw = LINE_W_M / 2 / math.sin(math.radians(angle_deg))
        p0a, p0b = _at(line_pts(side, in0), s, [t - hw])[0], _at(line_pts(side, in0), s, [t + hw])[0]
        p1a, p1b = (_at(line_pts(side, in1), s, [t - hw + lean])[0], _at(line_pts(side, in1), s, [t + hw + lean])[0])
        _strip(part, np.array([p0a, p1a]), np.array([p0b, p1b]), cell)

    for z in zones:
        side = z["side"]
        runs = free_runs(s, z["from_m"], z["to_m"], blocked[side])
        if z.get("yellow"):
            for t0, t1 in runs:
                if t1 - t0 >= 1.0:
                    out.yellow_m += along(side, t0, t1, YELLOW_OUT_M, LINE_W_M / 2, yellow)
            continue
        kind = z["type"]
        if not z.get("lined") or not (kind in MARKABLE or kind in OSM_TYPES.values()):
            continue
        angle = z.get("angle") or {"osm_diagonal": 45.0, "osm_perpendicular": 90.0}.get(kind)
        drew = False
        for t0, t1 in runs:
            length = t1 - t0
            if angle:
                step = ANGLE_BAY_M
                if z.get("spaces"):
                    per = (z["to_m"] - z["from_m"]) / z["spaces"]
                    if ANGLE_BAY_MIN_M <= per <= ANGLE_BAY_MAX_M:
                        step = per
                count = int(length // step)
                if count < 1:
                    continue
                start = t0 + (length - count * step) / 2
                for j in range(count + 1):
                    across(side, start + j * step, 0.0, ANGLE_BAY_DEPTH_M, white, angle)
                out.bays += count
                drew = True
                continue
            bay = BAY_M
            if z.get("spaces"):
                per = (z["to_m"] - z["from_m"]) / z["spaces"]
                if BAY_MIN_M <= per <= BAY_MAX_M:
                    bay = per
            count = int(length // bay)
            if count < 1:
                continue
            start = t0 + (length - count * bay) / 2
            divs = [start + j * bay for j in range(count + 1)]
            outer = BAY_WIDTH_M
            for j, t in enumerate(divs):
                across(side, t, outer - TICK_M, outer, white)
                if j == 0:
                    out.lines_m += along(side, t, t + L_BAR_M, outer - LINE_W_M / 2, LINE_W_M / 2, white)
                elif j == count:
                    out.lines_m += along(side, t - L_BAR_M, t, outer - LINE_W_M / 2, LINE_W_M / 2, white)
                else:
                    out.lines_m += along(side, t - T_BAR_M / 2, t + T_BAR_M / 2, outer - LINE_W_M / 2,
                                         LINE_W_M / 2, white)
            out.bays += count
            drew = True
        out.bay_zones += int(drew)
    return out


# =====================================================================================================================
# Signs: the mesh stage
# =====================================================================================================================

@dataclass
class _PostPlan:
    side: str
    station: float
    panels: list = field(default_factory=list)  # (zone, arrow: "ahead", "back" or "both")


def post_plan(zones: list[dict], flow: dict) -> list[_PostPlan]:
    """Where each signed zone's posts go (module notes), by side and station, with the panels each carries. `flow`:
    per side, +1 where traffic along that kerb drives with the stations, -1 against (a callable of the station)."""
    posts: list[_PostPlan] = []

    def add(side, st, z, arrow):
        for p in posts:
            if p.side == side and abs(p.station - st) <= SHARE_M:
                if len(p.panels) < MAX_PANELS and all(q is not z for q, _ in p.panels):
                    p.panels.append((z, arrow))
                return
        posts.append(_PostPlan(side, st, [(z, arrow)]))

    for z in sorted((z for z in zones if z.get("signed")), key=lambda z: (z["side"], z["from_m"])):
        side, a, b = z["side"], z["from_m"], z["to_m"]
        f = flow[side]((a + b) / 2)
        first, last = (a, b) if f > 0 else (b, a)  # the end traffic reaches first
        if z["type"] == BUS_STOP:
            add(side, first + f * POST_IN_M, z, "ahead")
            continue
        add(side, first + f * POST_IN_M, z, "ahead")
        add(side, last - f * POST_IN_M, z, "back")
        length = b - a
        reps = max(int(math.ceil(length / REPEAT_M)) - 1, 0)
        for j in range(1, reps + 1):
            add(side, a + length * j / (reps + 1), z, "both")
    return sorted(posts, key=lambda p: (p.side, p.station))


@dataclass
class Signed:
    posts: int = 0
    panels: int = 0
    left_out: int = 0
    records: list = field(default_factory=list)


def _hides(e: float, n: float, along: np.ndarray, read_past: Sequence[tuple[float, float]]) -> bool:
    """Whether a post at (e, n) stands in front of one of the signs `read_past`, for traffic heading `along`."""
    for x, y in read_past:
        ahead = (x - e) * along[0] + (y - n) * along[1]
        aside = (x - e) * along[1] - (y - n) * along[0]
        if 0 < ahead < SIGHT_M and abs(aside) < SIGHT_ASIDE_M:
            return True
    return False


def signs(b: signals._Builder, plan: list[_PostPlan], road: signals._Road, flow: dict, blocked: dict,
          others: Sequence[tuple[float, float]] = (), read_past: Sequence[tuple[float, float]] = ()) -> Signed:
    """The parking posts and panels (module notes) into builder `b`: each post of `plan` on the footpath behind the kerb
    face (`road.place`), moved toward its zone's middle off `blocked` stations (per side), or left out; panels facing
    traffic coming along its kerb, stacked from PANEL_BOTTOM_M. `others`: posts already standing (e, n). `read_past`: the
    signs traffic reads past the parking posts (e, n), which a post keeps SIGHT_M clear of on the near side where its
    zone has room for that."""
    out = Signed()
    standing = [tuple(p) for p in others]
    s = road.s
    for p in plan:
        if p.station - s[0] < END_CLEAR_M or s[-1] - p.station < END_CLEAR_M:
            out.left_out += 1
            out.records.append({"side": p.side, "station_m": round(p.station, 1), "left_out": "route_end"})
            continue
        zone = p.panels[0][0]
        mid = (zone["from_m"] + zone["to_m"]) / 2
        toward = 1 if mid >= p.station else -1
        i = road.index(p.station)
        place = hiding = None
        length = zone["to_m"] - zone["from_m"]
        reach = max(MAX_SHIFT_M, min(MAX_END_SHIFT_M, length / 2))
        further = min(reach + SIGHT_M, length - SHARE_M)  # out of a no-turn sign's view, short of the zone's other end
        while 0 <= i < len(s) and abs(s[i] - p.station) <= (max(reach, further) if hiding else reach):
            near_end = s[i] - s[0] < END_CLEAR_M or s[-1] - s[i] < END_CLEAR_M
            if (not blocked[p.side][i] and not near_end and road.kerbs is not None
                    and road.kerbs.k[p.side][i] > 0.5):
                e, n, h = road.place(i, p.side, kc.POST_BEHIND_M)
                if all(math.hypot(e - x, n - y) >= POST_CLEAR_M for x, y in standing):
                    if not _hides(e, n, flow[p.side](float(s[i])) * road.tangent(i), read_past):
                        place = (i, e, n, h)
                        break
                    hiding = hiding or (i, e, n, h)
            i += toward
            if not 0 <= i < len(s):
                break
        place = place or hiding  # the restriction's own sign matters too: better close to the other than missing
        if place is None:
            out.left_out += 1
            out.records.append({"side": p.side, "station_m": round(p.station, 1), "left_out": "no_clear_place"})
            continue
        i, e, n, h = place
        standing.append((e, n))
        f2 = flow[p.side](float(s[i]))
        tangent = road.tangent(i)
        facing = -f2 * tangent  # toward the traffic coming along this kerb
        fz = np.array([*facing, 0.0])
        r = signals._right(facing)
        up = np.array([0.0, 0.0, 1.0])
        bottom = PANEL_BOTTOM_M
        for zone, arrow in p.panels:
            key = (zone["type"], panel_lines(zone), {"ahead": "R", "back": "L", "both": "B"}[arrow])
            c = np.array([e, n, h + bottom + PANEL_H_M / 2]) + fz * (POST_D / 2 + 0.01 + PLATE_M / 2)
            b.quad(c + fz * PLATE_M / 2, r, up, PANEL_W_M, PANEL_H_M, fz, key, RETRO_MATERIAL)
            b.quad(c - fz * PLATE_M / 2, -r, up, PANEL_W_M, PANEL_H_M, -fz, "back", MATERIAL)
            bottom += PANEL_H_M + PANEL_GAP_M
            out.panels += 1
        b.prism(e, n, h - 0.3, h + bottom, POST_D)
        b.collider(e, n, h - signals.COLLIDER_BELOW_M, h + signals.COLLIDER_TOP_M, signals.COLLIDER_W)
        out.posts += 1
        out.records.append({"side": p.side, "station_m": round(float(s[i]), 1), "e": round(e, 2), "n": round(n, 2),
                            "panels": [z["type"] for z, _ in p.panels]})
    return out


def panel_keys(plan: list[_PostPlan]) -> list[tuple]:
    """Every panel `signs` may draw for `plan`, for the atlas."""
    arrows = {"ahead": "R", "back": "L", "both": "B"}
    return [(z["type"], panel_lines(z), arrows[a]) for p in plan for z, a in p.panels]


@dataclass
class Built:
    meshes: list[Mesh]
    atlas: Atlas | None
    stats: dict
    records: list = field(default_factory=list)


def builder(keys: Sequence[tuple]) -> signals._Builder:
    """A builder on a parking atlas holding `keys`' panels, with the posts', faces' and paint's materials."""
    tex = atlas(keys)
    return signals._Builder(tex, (MATERIAL, RETRO_MATERIAL, PAINT_MATERIAL))


def meshes(b: signals._Builder, frame: LocalFrame) -> list[Mesh]:
    return b.meshes(frame, MESH_PREFIX)
