"""Signs a road authority has recorded one by one, stood where they really are along the route.

The furniture (`core.furniture`) makes up a speed sign wherever the limit changes. Where an authority records its
signs, its own stand instead: at their real distance along the road, on their real side, facing the traffic they
really face.

**A record** (`Sign`) is a point beside a road with what the source says of it. Only its place and `kind` are needed:
- `faces`: the way the face points (degrees clockwise from north), so the traffic that reads it travels the other
  way. Victoria's are mostly rounded to 45 degrees, hence the wide FACES_DEG.
- `side`: the side of the road for the driver who reads it, `left`, `right` or `both` (a pair).
- `value` (km/h), `board` (width and height, metres), `text` (what the source says it reads) and `post` (records on one
  post share it).
- `kind`: `SPEED` or `AREA` for a speed sign, any other the design's code (`plain_code`).

**Matching** (`match`, for any kind of sign) finds the route's own signs. A record belongs to the route within
MATCH_M of its centreline, not past its ends. With `faces`, its reader must travel within FACES_DEG of the route's
heading, one way or the other: a sign on a crossing road is neither. Without, a sign left of the road faces the
traffic that drives on the left of it, and one nearer another road (`others`) than the route is that road's; one
within ON_LINE_M of the centreline can't be told, and is left out. On one carriageway of a divided road (`divided`),
whose other one is among `others`, it faces the route's traffic on either side: 39% of South Australia's stand on the
median. One known only to be on its reader's right, as in a median, is the route's where all its traffic goes one way
and has the sign on that side. Without `side`, the point's own side is taken.

Only the distance along the road is kept from the point. The sign stands on the road as built, on its verge or
footpath where every other sign does: points are good to a few metres, which would put some of them on the road.

**Speed signs** (`speed_boards`). A record with no value takes the zone's limit for the traffic it faces, and is left
out where there's none. The zones still decide the limit itself (`core.speed_zones`), so a sign that reads otherwise
changes only its own board, and is counted (`differ`).

**Two limits on one post** (`_back_to_back`), where the source doesn't say which way each faces: they stand back to back
where the limit changes, so each faces the traffic its limit begins for, as the zones have it BEYOND_M on. Where the
zones don't tell, neither is drawn, and they're counted (`undecided`).

**Never a real sign and a made-up one for the same thing.** A source may say an area is complete (`Posted.complete`):
on the road inside it no sign is made up, even where a limit changes with no sign near. Elsewhere a made-up one is
left out where a real one faces the same traffic within NEAR_M (`made_up_ok`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import shapely

MATCH_M = 15.0  # 97% of Victoria's signs sampled are within about 10 m of OSM's line of a road (27 Dec 2026)
FACES_DEG = 45.0
ON_LINE_M = 1.0
END_CLEAR_M = 70.0  # no sign this near either end of the route: the grid and the start and finish gates stand there
SAME_M = 5.0  # two records of one sign, facing the same way on the same side, this near each other are one
NEAR_M = 250.0
BEYOND_M = 60.0  # the limit a sign begins is looked for this far past it

SPEED, AREA = "speed", "area"  # a speed limit sign, and one whose limit is a whole area's ("40 AREA")
BOARD = {SPEED: (0.6, 0.8), AREA: (0.6, 1.0)}  # where the record gives none: Victoria's commonest sizes


_CODE = re.compile(r"((?:MR-)?[A-Z]{1,4}\d*-\d+(?:-\d+)*)(?:[A-Z]?)(?:-NEW)?\s*(\((?:L|R|LR)\))?")


def plain_code(code) -> str:
    """A design's code without the letter for its size, as every state's lists write AS 1742's: `R4-1B` is `R4-1`,
    `R2-6A(L)` is `R2-6(L)`. Empty where it's not a code."""
    m = _CODE.match(str(code or "").strip().upper())
    return m[1] + (m[2] or "") if m else ""


@dataclass(frozen=True)
class Sign:
    """One recorded sign, in the region's CRS (see the module's notes)."""
    id: str
    xy: tuple[float, float]
    kind: str
    value: int | None = None
    faces: float | None = None
    side: str | None = None
    board: tuple[float, float] | None = None
    post: str | None = None
    source: str = ""
    text: str | None = None


@dataclass
class Posted:
    """The signs in a box (or several), each once, and the areas (in the region's CRS) where the source has every speed
    sign (`complete`), and every stop, give way and turn sign (`complete_rules`, for `core.sign_boards`)."""
    signs: list[Sign] = field(default_factory=list)
    complete: shapely.Geometry | None = None
    complete_rules: shapely.Geometry | None = None

    def merged(self, other: Posted) -> Posted:
        seen = {(r.source, r.id) for r in self.signs}
        both = [[a for a in pair if a is not None] for pair in ((self.complete, other.complete),
                                                                (self.complete_rules, other.complete_rules))]
        return Posted(self.signs + [r for r in other.signs if (r.source, r.id) not in seen],
                      *(shapely.union_all(areas) if areas else None for areas in both))


@dataclass(frozen=True)
class Placed:
    """A record on the route: the station's index, the side it stands on (left and right as the stations run), and the
    traffic it faces, 1 for that travelling as the stations run and -1 for the other way."""
    sign: Sign
    station: int
    side: str
    facing: int


@dataclass(frozen=True)
class Board:
    """A speed sign to draw."""
    station: int
    side: str
    facing: int
    kind: str
    value: int
    size: tuple[float, float]
    source: str = ""  # the record's (`Sign.source`)
    borrowed: bool = False  # the record doesn't say its limit: `value` is the road's


def match(signs: Sequence[Sign], s, xy, heading, others: Sequence[shapely.LineString] = (),
          oneway=None, divided=None) -> list[Placed]:
    """The records that are the route's own, in order along it; a pair (`both`) is two. Where `oneway` (a mask of the
    stations) says all its traffic goes as the stations run, one facing the other way is another carriageway's.
    `divided`: a mask of the stations on one carriageway of a road whose other one is in `others`."""
    xy = np.asarray(xy, float)
    if len(xy) < 2 or not signs:
        return []
    line = shapely.LineString(xy)
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    pts = shapely.points(np.array([r.xy for r in signs], float))
    far, at = shapely.distance(line, pts), shapely.line_locate_point(line, pts)
    tree = shapely.STRtree(list(others)) if len(others) else None
    out = []
    for r, p, d, a in zip(signs, pts, far, at):
        if d > MATCH_M or not 0.0 < a < along[-1]:
            continue
        i = int(np.argmin(np.abs(along - a)))
        ahead = np.array([np.cos(heading[i]), np.sin(heading[i])])
        beside = np.asarray(r.xy, float) - xy[i]
        left = float(ahead[0] * beside[1] - ahead[1] * beside[0])
        if r.faces is not None:
            f = np.radians(r.faces)
            travel = -(np.sin(f) * ahead[0] + np.cos(f) * ahead[1])
            if abs(travel) < np.cos(np.radians(FACES_DEG)) - 1e-9:
                continue
            facing = 1 if travel > 0 else -1
        else:
            if abs(left) < ON_LINE_M or (tree is not None and len(tree.query(p, predicate="dwithin", distance=d))):
                continue
            if r.side == "right" and (left > 0 or oneway is None or not oneway[i]):
                continue
            facing = 1 if left > 0 or r.side == "right" or (divided is not None and divided[i]) else -1
        if facing < 0 and oneway is not None and oneway[i]:
            continue
        own = "L" if facing > 0 else "R"  # the reader's left
        over = "R" if own == "L" else "L"
        sides = {"left": (own,), "right": (over,), "both": (own, over)}.get(r.side) or ("L" if left > 0 else "R",)
        out += [Placed(r, i, side, facing) for side in sides]
    return sorted(out, key=lambda q: (q.station, q.side, q.facing, q.sign.source, q.sign.id))


def speed_boards(placed: Sequence[Placed], s, limits, back) -> tuple[list[Board], dict]:
    """The speed signs to draw among the placed records, and a count of them. `limits` and `back` are the zones' limits
    at each station for the traffic going as the stations run and the other way (NaN where unknown)."""
    s = np.asarray(s, float)
    out: list[Board] = []
    count = {"signs": 0, "at_ends": 0, "no_value": 0, "repeated": 0, "differ": 0, "undecided": 0}
    placed, count["undecided"] = _back_to_back(placed, s, limits, back)
    for q in placed:
        if q.sign.kind not in BOARD:
            continue
        i = q.station
        if min(s[i] - s[0], s[-1] - s[i]) < END_CLEAR_M:
            count["at_ends"] += 1
            continue
        zone = (limits if q.facing > 0 else back)[i]
        value = q.sign.value if q.sign.value is not None else int(zone) if np.isfinite(zone) else None
        if value is None:
            count["no_value"] += 1
            continue
        if any(b.side == q.side and b.facing == q.facing and abs(s[b.station] - s[i]) < SAME_M for b in out):
            count["repeated"] += 1
            continue
        count["differ"] += bool(np.isfinite(zone) and int(zone) != value)
        out.append(Board(i, q.side, q.facing, q.sign.kind, value, q.sign.board or BOARD[q.sign.kind],
                         q.sign.source, q.sign.value is None))
    count["signs"] = len(out)
    return out, count


def _back_to_back(placed: Sequence[Placed], s, limits, back) -> tuple[list[Placed], int]:
    """The records with each post of two limits, neither saying which way it faces, turned to the traffic each begins
    for, and how many were left out because the zones don't tell."""
    posts: dict[str, list[Placed]] = {}
    for q in placed:
        if q.sign.kind in BOARD and q.sign.faces is None and q.sign.post and q.sign.value is not None:
            posts.setdefault(q.sign.post, []).append(q)
    turned: dict[int, Placed] = {}
    left_out: set[int] = set()
    for members in posts.values():
        values = sorted({q.sign.value for q in members})
        if len(values) < 2:
            continue
        i = members[0].station
        ahead = limits[int(np.argmin(np.abs(s - (s[i] + BEYOND_M))))]
        behind = back[int(np.argmin(np.abs(s - (s[i] - BEYOND_M))))]
        if len(values) == 2 and {int(v) for v in (ahead, behind) if np.isfinite(v)} == set(values):
            for q in members:
                turned[id(q)] = replace(q, facing=1 if q.sign.value == int(ahead) else -1)
        else:
            left_out.update(id(q) for q in members)
    return [turned.get(id(q), q) for q in placed if id(q) not in left_out], len(left_out)


def complete_at(xy, area: shapely.Geometry | None) -> np.ndarray:
    """The stations inside the area where the source has every sign."""
    xy = np.asarray(xy, float)
    return np.zeros(len(xy), bool) if area is None else shapely.contains_xy(area, xy[:, 0], xy[:, 1])


def made_up_ok(i: int, facing: int, s, boards: Sequence[Board], complete: np.ndarray) -> bool:
    """Whether a made-up speed sign may stand at station `i` for the traffic going `facing`."""
    return not complete[i] and not any(b.facing == facing and abs(s[b.station] - s[i]) < NEAR_M for b in boards)
