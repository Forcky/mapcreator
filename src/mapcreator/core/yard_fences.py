"""The fences between neighbouring houses along a street, and behind them, made up where the map has none.

Nearly every house in an Australian suburb has a fence down each side and across the back, and the map has few of them, so
the gap between two houses showed the open ground behind, all the way to the next street. Where the map does have them they
go one way. On the 600 street sides in Geelong, Casey, Ballarat, Fremantle and Launceston where most of the gaps between two
houses have a fence mapped (6,600 gaps, Dec 2026):

- 89 to 98 in 100 gaps have one, wherever the houses are GAP_M apart;
- it stands anywhere between the two walls, evenly spread about the middle, so `plan` puts it in the middle, or clear of a
  driveway that runs down the gap;
- it runs on behind the houses to a back fence, in the middle case halfway (0.52 to 0.62 of the way) to the building behind
  them, and BACK_M behind the houses' backs where nothing says.

Mapped ones begin at the street, 3 to 6 m before the houses' fronts. Nothing maps how high they are there, and that part is
often low or left out, so these begin level with the front of the nearer house.

**Which houses:** detached ones (`house_drives.HOUSE_M2`) SETBACK_M behind the route's edge, one of the two at least facing it,
with every other street `house_drives.CORNER_M` or more further from its middle; the other may be on a corner. A gap with a
mapped fence keeps that one; and on a route where MAPPED_SHARE of the gaps have theirs mapped, none is made up, as the rest
then really have none. None crosses a sports ground or a car park: a back fence stops at its edge.

**Checked** on 220 streets whose fences are mapped, by leaving those out and making them up: in the five cities 83 to 93 in 100
of the side fences stand within 2 m of the real one (the middle case 0.4 to 1.0 m off), and the back fences are 1.8 to 3.6 m
off in the middle case.

They're drawn as a yard's mapped ones are (`core.mapped_fences.yard_look`): paling or steel sheet, in the state's own share,
1.8 m high. None is made up on a race track.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator.core import streets as streets_core
from mapcreator.core.house_drives import CORNER_M, HOUSE_M2, HOUSE_WIDTH_M, MAPPED_SHARE

GAP_M = (0.6, 14.0)
SHARE = 0.95
SETBACK_M = (3.0, 25.0)
MAPPED_M = 4.0  # a gap with this much mapped fence down it has its own
BACK_M = 12.0
BACK_LEAST_M, BACK_MOST_M = 3.0, 30.0
BEHIND_M, BEHIND_WIDE_M = 70.0, 4.0  # how far back the building behind is looked for, and either side of the gap
STREET_M = 7.0  # a back fence is this far from the middle of the street behind
LEVEL_M = 3.0  # the houses stand side by side over this much at least
ROOM_M = 0.4  # the least room for a fence beside a driveway
DRIVE_M = 1.6  # half a mapped driveway, and a little
SKEW_DEG = 30.0  # houses turned further from the road than this don't say which way the fence runs
TRY_DEG = (0.0, 3.0, -3.0, 6.0, -6.0, 9.0, -9.0, 12.0, -12.0)  # from there, the first way that runs clear between the two
REACH_M = 60.0
FORMAT_VERSION = 1
NOTE = ("The fences between houses that have none on the map, and behind them, are made up.",)


@dataclass
class _Home:
    shape: shapely.Polygon
    ring: np.ndarray
    lo: float  # its first and last station
    hi: float
    away: np.ndarray  # from the road, at its middle
    turn: float  # how far its walls are turned from `away`, in radians
    corner: bool  # another street is about as near


def _homes(s, xy, away, half: dict, buildings: list, streets: shapely.STRtree) -> dict[str, list[_Home]]:
    """The houses facing the route on each side, in order along it."""
    route, line = cKDTree(xy), shapely.LineString(xy)
    out: dict[str, list[_Home]] = {"L": [], "R": []}
    for b in buildings:
        if not HOUSE_M2[0] <= b.area <= HOUSE_M2[1]:
            continue
        ring = shapely.get_coordinates(b.exterior)
        _, i = route.query(ring)
        off = ((ring - xy[i]) * away[i]).sum(axis=1)
        if off.min() < 0 < off.max():
            continue
        side, sign = ("L", 1.0) if off.min() >= 0 else ("R", -1.0)
        near = int(np.argmin(sign * off))
        lo, hi = float(s[i.min()]), float(s[i.max()])
        middle = b.centroid
        if (not SETBACK_M[0] <= sign * off[near] - half[side][i[near]] <= SETBACK_M[1] or not HOUSE_WIDTH_M <= hi - lo <= 45.0
                or i.min() == 0 or i.max() == len(s) - 1):
            continue
        d = sign * away[int(route.query((middle.x, middle.y))[1])]
        e = np.diff(ring, axis=0)
        four = 4.0 * (np.arctan2(e[:, 1], e[:, 0]) - np.arctan2(d[1], d[0]))
        length = np.hypot(*e.T)
        turn = float(np.arctan2((length * np.sin(four)).sum(), (length * np.cos(four)).sum())) / 4.0
        corner = len(streets.query(middle, "dwithin", distance=line.distance(middle) + CORNER_M)) > 0
        out[side].append(_Home(b, ring, lo, hi, d, turn, corner))
    return {side: sorted(homes, key=lambda h: h.lo + h.hi) for side, homes in out.items()}


def plan(s, xy, heading, half_l, half_r, buildings: list, ways: list = (), fences: list = (), drives: list = (),
         grounds: list = ()) -> tuple[list[shapely.LineString], dict]:
    """The lines of the fences made up beside a route, from the road back or along the backs, to be placed and built with the
    mapped ones; and how many gaps between houses it has. `ways`: the streets and driveways mapped beside it
    (`streets.Street`s); `fences`: the mapped fences and walls, as lines; `drives`: the ground of the made-up driveways;
    `grounds`: sports grounds and car parks, which belong to no house."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float)[:, :2], np.asarray(heading, float)
    stats = {"gaps": 0, "mapped": 0, "made_up": 0}
    buildings = [b for b in buildings if b.geom_type == "Polygon" and not b.is_empty]
    if len(s) < 2 or not buildings:
        return [], stats
    away = np.column_stack([-np.sin(heading), np.cos(heading)])  # to the left
    along = np.column_stack([np.cos(heading), np.sin(heading)])
    route = cKDTree(xy)
    roads = [w.line for w in ways if w.kind == streets_core.ROAD]
    others = shapely.STRtree([p for r in roads for p in streets_core.beside(r, route, along)])
    lanes = [w.line.buffer(DRIVE_M) for w in ways if w.kind not in (streets_core.ROAD, streets_core.PATH)] + list(drives)
    big = [b for b in buildings if b.area >= HOUSE_M2[0]]
    near = {"L": np.asarray(half_l, float), "R": np.asarray(half_r, float)}
    grounds = [g for g in grounds if not g.is_empty]
    find = tuple(shapely.STRtree(list(k)) for k in (big, roads, lanes, fences, grounds))
    out: list[shapely.LineString] = []
    rows = []
    for side, homes in _homes(s, xy, away, near, buildings, others).items():
        row: list = []  # the fences of one unbroken row of houses, each with the houses it's between
        for a, b in zip(homes, homes[1:]):
            gap = None if a.corner and b.corner else _gap(
                a, b, 1.0 if side == "R" else -1.0, find, big, roads, lanes, fences, grounds)
            if gap is None:
                rows.append(row)
                row = []
                continue
            stats["gaps"] += 1
            stats["mapped"] += gap == "mapped"
            if gap == "mapped" or np.random.default_rng([3, *(round(abs(v) * 10) for v in gap[0])]).random() >= SHARE:
                rows.append(row)
                row = []
                continue
            row.append((a, b, *gap))
        rows.append(row)
    if stats["mapped"] >= MAPPED_SHARE * max(stats["gaps"], 1):
        return [], stats
    for row in rows:
        out += _row(row, xy)
        stats["made_up"] += len(row)
    if grounds:
        around = shapely.union_all(grounds).buffer(-0.2)
        out = [part for f in out for part in shapely.get_parts(f.difference(around)) if part.length > 1.0]
    return out, stats


def _gap(a: _Home, b: _Home, hand: float, find: tuple, big: list, roads: list, lanes: list, fences: list,
         grounds: list):
    """The fence down the gap between two neighbours: its front end, the way it runs (away from the road), the way along the
    street, and how far back it goes. None where there's no room or no gap, and "mapped" where one is mapped. `hand`: 1 where
    the way along the route is to the left of the way away from the road."""
    solid, streets, driven, mapped, flat = find
    turns = [h.turn for h in (a, b) if abs(h.turn) <= np.radians(SKEW_DEG)]
    d = a.away + b.away
    d /= max(np.hypot(*d), 1e-9)
    turn = float(np.mean(turns)) if turns and np.ptp(turns) <= np.radians(15.0) else 0.0
    for deg in TRY_DEG:
        sin, cos = np.sin(turn + np.radians(deg)), np.cos(turn + np.radians(deg))
        way = np.array([d[0] * cos - d[1] * sin, d[0] * sin + d[1] * cos])
        t = hand * np.array([-way[1], way[0]])
        left, right = float((a.ring @ t).max()), float((b.ring @ t).min())
        if right - left >= GAP_M[0]:
            break
    if not GAP_M[0] <= right - left <= GAP_M[1]:
        return None
    d = way
    va, vb = a.ring @ d, b.ring @ d
    front, back = float(min(va.min(), vb.min())), float(min(va.max(), vb.max()))
    strip = shapely.Polygon([t * u + d * v for u, v in ((left, front), (right, front), (right, back), (left, back))])
    if back - float(max(va.min(), vb.min())) < LEVEL_M:
        return None
    if sum(fences[j].intersection(strip.buffer(0.5)).length for j in mapped.query(strip.buffer(0.5), "intersects")) >= MAPPED_M:
        return "mapped"
    free = [(left, right)]
    for j in driven.query(strip, "intersects"):
        cut = shapely.get_coordinates(lanes[j].intersection(strip)) @ t
        if len(cut):
            free = [piece for lo, hi in free for piece in ((lo, min(hi, cut.min())), (max(lo, cut.max()), hi))]
    lo, hi = max(free, key=lambda f: f[1] - f[0])
    if hi - lo < ROOM_M:
        return None
    middle = t * (lo + hi) / 2
    behind = shapely.LineString([middle + d * (back + 0.5), middle + d * (back + 0.5 + BEHIND_M)]).buffer(
        BEHIND_WIDE_M, cap_style="flat")

    def far(shape) -> float:
        return float((shapely.get_coordinates(shape.intersection(behind)) @ d).min()) - back

    depth = [far(big[j]) / 2 for j in solid.query(behind, "intersects") if big[j] is not a.shape and big[j] is not b.shape]
    depth += [far(roads[j]) - STREET_M for j in streets.query(behind, "intersects")]
    depth += [far(grounds[j]) for j in flat.query(behind, "intersects")]
    deep = float(np.clip(min(depth) if depth else BACK_M, BACK_LEAST_M, BACK_MOST_M))
    return middle + d * front, d, t, max(back + deep, float(max(va.max(), vb.max())) + 1.0) - front


def _row(row: list, xy: np.ndarray) -> list[shapely.LineString]:
    """The fences down a row's gaps, and the back fence from each to the next. The backs of neighbouring blocks line up, so a
    fence goes as far from the road as the middle one of it and its two neighbours."""
    if not row:
        return []
    line = shapely.LineString(xy)
    ends = np.array([front + d * deep for _, _, front, d, _, deep in row])
    far = shapely.distance(shapely.points(ends), line)
    settled = [float(np.median(far[max(k - 1, 0):k + 2])) if 0 < k < len(row) - 1 else float(far[k]) for k in range(len(row))]
    out = []
    for k, (a, b, front, d, t, deep) in enumerate(row):
        deep = max(deep + settled[k] - far[k], float(max((a.ring @ d).max(), (b.ring @ d).max()) - front @ d) + 1.0)
        ends[k] = front + d * deep
        out.append(shapely.LineString([front, ends[k]]))
    for k in range(len(row) - 1):
        step = ends[k + 1] - ends[k]
        if step @ row[k][4] > 0.8 * np.hypot(*step) > 3.0:
            out.append(shapely.LineString([ends[k], ends[k + 1]]))
    for k, home, way in ((0, row[0][0], -1.0), (-1, row[-1][1], 1.0)):  # and behind the row's first and last house
        t = row[k][4]
        wide = float(np.ptp(home.ring @ t)) + 1.0
        out.append(shapely.LineString([ends[k], ends[k] + way * t * wide]))
    return out
