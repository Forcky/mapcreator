"""What some countries have at a zebra crossing besides its stripes (`core.signs`): a post with a lamp or a disc on it in place
of a sign, a line to stop at, and lines on the road before it. Australia has a sign and nothing else, which is the default.

BRITAIN, from the Zebra, Pelican and Puffin Pedestrian Crossings Regulations 1997, schedule 1, and the Traffic Signs
Regulations 2016, schedule 14 (legislation.gov.uk, read 29 Dec 2026):
- A yellow globe, 275 to 335 mm across, at each end of the crossing, its lowest part 2.1 to 3.1 m above the ground, on a post
  banded black and white, each band 275 to 335 mm and the lowest black and up to 1 m.
- A give way line up to 3 m before the stripes. It's drawn 1.1 m before them, in marks of 0.5 m (estimates: the
  Regulations have them in a drawing).
- Zigzags on both sides of the road either way, and down the middle where the road is over 6 m wide, of 8 to 18 marks, or as
  few as 2 where there's no room. Southwark's street design manual (DS.308) gives a mark 2 m, and 8 of them. How far a mark
  leans and the gaps are estimates.

NEW_ZEALAND, from Waka Kotahi's Traffic Control Devices Manual, part 5 (read 29 Dec 2026):
- A post at least 2 m tall within 2 m of each end, banded black and white every 0.3 m, with an amber globe or a fluorescent
  orange disc at least 0.4 m across on it. Ours have the disc.
- An unbroken line at least 0.3 m wide 5 m before the crossing, and a diamond in the lane at least 50 m before it, best 1 m by
  6 m, its lines 0.1 m.

Everything is painted on the road as built, a little above it as the stripes are, and only along the route. Nothing crosses the
mouth of a side road: a zigzag ends before it, and with room for fewer than two marks there's none. The line down the middle of
the road gives way to a zigzag there (`unlined`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

BLACK_FOOT_M = 0.5  # the lowest band, black
BAND_M = 0.3
POST_D = 0.1  # estimate
ROW_M = 0.5  # a mark's points this far apart along the road, so it follows the surface
FROM_EDGE_M = 0.3  # a side's zigzag from the road's edge at its nearest (estimate)
GLOBE_SIDES, GLOBE_RINGS = 12, 8
MOUTH_CLEAR_M = 0.5


@dataclass(frozen=True)
class Crossing:
    beacon: str = ""  # "globe" or "disc", on a banded post at each end in place of a sign; "" for the sign
    beacon_m: float = 0.3  # across it
    colour: tuple[int, int, int] = (248, 196, 24)
    post_m: float = 2.3  # its post's height
    line: tuple[float, float, float] | None = None  # across the lane: its marks, their gaps (0: unbroken), its width
    line_m: float = 1.1  # and how far before the stripes
    zigzag: int = 0  # how many marks in each zigzag; 0 for none
    mark_m: float = 2.0
    mark_gap_m: float = 0.15
    mark_width_m: float = 0.1
    lean_m: float = 0.4  # how far across the road each mark goes
    middle_from_m: float = 6.0  # the narrowest road with a zigzag down its middle
    diamond: tuple[float, float] | None = None  # across and along
    diamond_m: float = 50.0  # its near point before the stripes
    diamond_width_m: float = 0.1


BRITAIN = Crossing(beacon="globe", line=(0.5, 0.5, 0.2), zigzag=8)
NEW_ZEALAND = Crossing(beacon="disc", beacon_m=0.4, colour=(255, 96, 16), post_m=2.1, line=(1.0, 0.0, 0.3), line_m=5.0,
                       diamond=(1.0, 6.0))


def _marks(rule: Crossing, at: float, way: int, half_m: float, ends: tuple[float, float],
           mouths: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The stations of one zigzag's marks (from, to) out from the crossing at `at`, `way` +1 onwards or -1 back, clear of the
    road's `ends` and of `mouths`: from the give way line outwards, none if there's room for fewer than two."""
    start = half_m + (rule.line_m + rule.line[2] if rule.line else 0.0) + rule.mark_gap_m
    room = (ends[1] - at) if way > 0 else (at - ends[0])
    for s0, s1 in mouths:
        near, far = (s0 - at, s1 - at) if way > 0 else (at - s1, at - s0)
        if far > start:
            room = min(room, near - MOUTH_CLEAR_M)
    step = rule.mark_m + rule.mark_gap_m
    count = min(rule.zigzag, int((room - start + rule.mark_gap_m) // step))
    return [(at + way * (start + k * step), at + way * (start + k * step + rule.mark_m)) for k in range(count)] if count >= 2 else []


def unlined(rule: Crossing, stations: Sequence[float], s, width, half_m: float, mouths: Sequence = ()) -> np.ndarray:
    """The road's rows with a zigzag down the middle, from one end of it to the other: no centre line there. `mouths`:
    `junctions.Mouth`s; `width`: of the road, by row; `half_m`: half the stripes' length."""
    s, width = np.asarray(s, float), np.asarray(width, float)
    out = np.zeros(len(s), bool)
    if not rule.zigzag:
        return out
    spans = [(m.s0, m.s1) for m in mouths]
    for at in stations:
        if width[int(np.argmin(np.abs(s - at)))] <= rule.middle_from_m:
            continue
        for way in (1, -1):
            marks = _marks(rule, at, way, half_m, (float(s[0]), float(s[-1])), spans)
            if marks:
                lo, hi = sorted((at, marks[-1][1]))
                out |= (s >= lo) & (s <= hi)
    return out


class _Road:
    """Points on the road's surface by station and how far left of its centreline."""

    def __init__(self, road, height: Callable, lift_m: float):
        self.road, self.height, self.lift_m = road, height, lift_m

    def half(self, side: str, station: float) -> float:
        return float(np.interp(station, self.road.s, self.road.half[side]))

    def points(self, station: np.ndarray, left: np.ndarray) -> np.ndarray | None:
        """In 3D, `lift_m` over the surface; None where any isn't on the road, or is on another far above or below it."""
        r = self.road
        xy = np.column_stack([np.interp(station, r.s, r.xy[:, k]) for k in (0, 1)])
        turn = np.interp(station, r.s, np.unwrap(r.heading))
        xy += np.column_stack([-np.sin(turn), np.cos(turn)]) * left[:, None]
        z = np.asarray(self.height(xy[:, 0], xy[:, 1]), float)
        if not np.isfinite(z).all() or float(np.abs(z - np.interp(station, r.s, r.z)).max()) > 0.5:
            return None
        return np.column_stack([xy, z + self.lift_m])


def _paint(b, part, on: _Road, p, q, width: float, across: bool = False) -> bool:
    """A stroke `width` wide from `p` to `q`, each (station, metres left of the centreline), ending square with the road:
    `across`, its width is along the road. False if it isn't all on the road."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    rows = max(int(math.ceil(float(np.abs(q - p).max()) / ROW_M)), 1) + 1
    t = np.linspace(0.0, 1.0, rows)[:, None]
    mid = p + (q - p) * t
    aside = np.array([width / 2, 0.0]) if across else np.array([0.0, width / 2])
    a, c = on.points(*(mid - aside).T), on.points(*(mid + aside).T)
    if a is None or c is None:
        return False
    pos, nrm, uv, tri = part
    u0, v0, u1, v1 = b.tex.cells["paint"]
    um, vm = (u0 + u1) / 2, (v0 + v1) / 2
    i = len(pos)
    pos.extend(x for pair in zip(a, c) for x in pair)
    nrm.extend([np.array([0.0, 0.0, 1.0])] * (2 * rows))
    uv.extend([(um, vm)] * (2 * rows))
    n = np.cross(c[0] - a[0], a[1] - a[0])[2]
    for k in range(rows - 1):
        j = i + 2 * k
        quad = [(j, j + 1, j + 3), (j, j + 3, j + 2)]
        tri.extend(quad if n < 0 else [(x, z, y) for x, y, z in quad])
    return True


def paint(b, part, rule: Crossing, road, height: Callable, at: float, half_m: float, ways: str, mouths: dict,
          lift_m: float) -> dict:
    """Everything painted before the stripes of the crossing at station `at` into `part` of builder `b`. `ways`: the traffic
    the road has ("both", or "ahead" or "back" alone); `mouths`: the stretches of the side roads' mouths by side. Returns how
    many of each were drawn."""
    on = _Road(road, height, lift_m)
    ends = (float(road.s[0]), float(road.s[-1]))
    done = {"zigzags": 0, "lines": 0, "diamonds": 0}
    clear = [w for side in ("L", "R") for w in mouths.get(side, ())]

    def lane(way: int, station: float) -> tuple[float, float]:
        """The part of the road whose traffic comes to the crossing from `way`: metres left of the centreline, from and to."""
        left, right = on.half("L", station), -on.half("R", station)
        if ways != "both":
            return right, left
        middle = (left + right) / 2
        return (middle, left) if way < 0 else (right, middle)

    for way in (-1, 1):
        comes = ways == "both" or (ways == "ahead") == (way < 0)
        if rule.line and comes:
            mark, gap, width = rule.line
            where = at + way * (half_m + rule.line_m + width / 2)
            if ends[0] < where < ends[1] and not any(a <= where <= z for a, z in clear):
                lo, hi = lane(way, where)
                lo, hi = lo + 0.1, hi - 0.1
                strokes = [(lo, hi)]
                if gap:
                    count = max(int((hi - lo + gap) // (mark + gap)), 1)
                    first = (lo + hi - count * mark - (count - 1) * gap) / 2
                    strokes = [(first + k * (mark + gap), first + k * (mark + gap) + mark) for k in range(count)]
                done["lines"] += any([_paint(b, part, on, (where, x0), (where, x1), width, across=True) for x0, x1 in strokes])
        if rule.zigzag:
            wide = on.half("L", at) + on.half("R", at) > rule.middle_from_m
            for side in ("L", "R", "") if wide else ("L", "R"):
                drawn = 0
                for k, (s0, s1) in enumerate(_marks(rule, at, way, half_m, ends, mouths.get(side, ()) if side else clear)):
                    lean = (k % 2, 1 - k % 2)
                    if side:
                        sign = 1.0 if side == "L" else -1.0
                        x0, x1 = (sign * (on.half(side, x) - FROM_EDGE_M - lean[j] * rule.lean_m) for j, x in enumerate((s0, s1)))
                    else:
                        x0, x1 = ((on.half("L", x) - on.half("R", x)) / 2 + (lean[j] - 0.5) * rule.lean_m
                                  for j, x in enumerate((s0, s1)))
                    drawn += _paint(b, part, on, (s0, x0), (s1, x1), rule.mark_width_m)
                done["zigzags"] += drawn > 0
        if rule.diamond and comes:
            across, along = rule.diamond
            near = at + way * (half_m + rule.diamond_m)
            far = near + way * along
            if ends[0] < min(near, far) and max(near, far) < ends[1]:
                x = sum(lane(way, (near + far) / 2)) / 2
                points = [(near, x), ((near + far) / 2, x + across / 2), (far, x), ((near + far) / 2, x - across / 2)]
                done["diamonds"] += all([_paint(b, part, on, points[k], points[(k + 1) % 4], rule.diamond_width_m)
                                         for k in range(4)])
    return done


def beacon(b, rule: Crossing, e: float, n: float, h: float, facing, glow) -> None:
    """The banded post at (e, n) on ground `h` high with its globe or disc, whose texture is the atlas's "beacon", in the
    material `glow`; a disc faces `facing` and the other way."""
    b.prism(e, n, h - 0.3, h + BLACK_FOOT_M, POST_D, "black", cap=False)
    at, dark = BLACK_FOOT_M, False
    while at < rule.post_m - 1e-6:
        top = min(at + BAND_M, rule.post_m)
        b.prism(e, n, h + at, h + top, POST_D, "black" if dark else "white", cap=top == rule.post_m)
        at, dark = top, not dark
    r = rule.beacon_m / 2
    middle = np.array([e, n, h + rule.post_m + r])
    if rule.beacon == "disc":
        f = np.asarray(facing, float) / float(np.linalg.norm(facing))
        up, right = np.array([0.0, 0.0, 1.0]), np.array([-f[1], f[0], 0.0])
        for way in (1.0, -1.0):
            normal = np.array([*(f * way), 0.0])
            b.disc(middle + normal * 0.01, right * way, up, r, normal, "beacon", glow, sides=20)
        return
    pos, nrm, uv, tri = b.part(glow)
    u0, v0, u1, v1 = b.tex.cells["beacon"]
    i = len(pos)
    for row in range(GLOBE_RINGS + 1):
        high = math.pi * (row / GLOBE_RINGS - 0.5)
        for k in range(GLOBE_SIDES + 1):
            turn = 2 * math.pi * k / GLOBE_SIDES
            out = np.array([math.cos(high) * math.cos(turn), math.cos(high) * math.sin(turn), math.sin(high)])
            pos.append(middle + out * r)
            nrm.append(out)
            uv.append(((u0 + u1) / 2, (v0 + v1) / 2))
    step = GLOBE_SIDES + 1
    for row in range(GLOBE_RINGS):
        for k in range(GLOBE_SIDES):
            a = i + row * step + k
            tri.extend([(a, a + 1, a + step + 1), (a, a + step + 1, a + step)])
