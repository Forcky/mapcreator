"""Sports grounds beside the road: ovals, fields and courts, with their goal posts, nets and lines.

OpenStreetMap maps 79,000 pitches in Australia as areas (`leisure=pitch`, 14 Dec 2026): 28,000 tennis courts, 15,000 for
netball and basketball, 6,300 cricket grounds, 4,600 for soccer, 2,400 Australian football ovals. In seven cities 2 to 25% of
the places along the streets are within 100 m of one. They were drawn as whatever the vegetation maps give: a paddock,
mostly.

**The ground** (`settled`): as mapped, else what's usual for the sport. Ovals and fields are mown green grass, courts
asphalt, concrete or painted green.

**What stands on it, and its lines** (`plan`), at their real sizes:
- Australian football: two goal posts 6.4 m apart and a behind post 6.4 m either side at each end; the goal squares (9 m),
  the centre square (50 m), the centre circles (3 and 10 m) and the 50 m arcs (Laws of Australian Football 2026, law 3).
  The boundary is the mapped outline.
- Rugby: H-shaped posts 5.6 m apart with the bar at 3 m (WA's Sports Dimensions Guide; league's are 5.5 m).
- Soccer: goals of 7.32 x 2.44 m, the penalty and goal areas and the centre circle (IFAB, law 1). Hockey: 3.66 x 2.14 m.
- Tennis: 23.77 x 10.97 m, the net 0.91 to 1.07 m high. Netball: 30.5 x 15.25 m in thirds, 3.05 m posts (the same guide).
- Basketball: 28 x 15 m, a 1.8 x 1.05 m backboard with its ring at 3.05 m (FIBA's Official Basketball Rules 2026).
- Cricket: a 3 m wide artificial strip in the middle of the ground, north to south, where none is mapped by itself.

**A tennis court's fence** (`fences`), chain link 3 m high, goes round it, or round a row of them, where the map has none.
Tennis Australia's guide asks for 3.0 or 3.6 m behind the baselines, at least 5.49 m back, and 3.05 m from the sidelines;
the 732 single courts with a fence mapped all round have it 5.9 and 3.3 m out in the middle case, and an area over 30 m long
is mapped to its fence (Dec 2026). The ground inside is all paved as the court is (`run_offs`). Only 7 in 100 of the 28,000 courts have theirs mapped, but about 7 in 10 of a club's do in
Geelong, where people have mapped nearly every yard's.

An area mapped round several courts gets as many as fit it, side by side. A smaller one, or one of another shape than its
sport has, gets less: no lines, or a single hoop.

**What's estimated:** the posts' heights (the laws give a least and a most), how the courts lie in an area mapped round
several, which lines a field has (they're all there), the ground where the map doesn't say, and that a tennis court has a fence.

The scenery stage plans them, and the track stage builds them on the ground as drawn (`build`). Posts near the road are
solid.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass, fields, replace

import numpy as np
import shapely
from PIL import Image

from mapcreator.core.buildings import split
from mapcreator.core.car_parks import cells
from mapcreator.core.mesh import orient_up
from mapcreator.core.scene import LocalFrame, Material, Mesh

REACH_M = 150.0  # from the road
SOLID_M = 40.0
LARGEST_M2, SMALLEST_M2 = 45_000.0, 20.0
GRASS, COURT, SEALED, CONCRETE, BARE = "grass", "court", "sealed", "concrete", "bare"  # COURT: painted, or artificial

AFL, CRICKET, SOCCER, HOCKEY = "australian_football", "cricket", "soccer", "field_hockey"
RUGBY = ("rugby", "rugby_league", "rugby_union", "touch_football")
TENNIS, NETBALL, BASKETBALL = "tennis", "netball", "basketball"
# What a pitch of each sport is on where the map doesn't say.
USUAL = {**dict.fromkeys((AFL, CRICKET, SOCCER, HOCKEY, *RUGBY, "baseball", "softball", "bowls", "croquet"), GRASS),
         TENNIS: COURT, NETBALL: SEALED, BASKETBALL: SEALED, "cricket_nets": CONCRETE, "skateboard": CONCRETE,
         "handball": CONCRETE, "four_square": CONCRETE, "multi": SEALED}
FIELDS = (AFL, *RUGBY, SOCCER, HOCKEY)  # of two mapped over each other, the first has its posts and lines
FIELD_M2 = 1000.0  # a grass sport's pitch smaller than this is only a part of one: a cricket strip, a jumping pit
ROUND = 0.93  # of the box round it: a pitch that fills less is drawn as an oval

LINE_M, FIELD_LINE_M, LIFT_M = 0.07, 0.12, 0.025  # a court's lines are 5 cm, a field's 10 to 12; this shows a little further
LINES_LOD_M, KIT_LOD_M = 300.0, 900.0
WHITE, STEEL, ORANGE, DARK = range(4)
COLOURS = ((236, 236, 232), (150, 154, 156), (214, 92, 40), (44, 52, 48))
NET, BOARD = range(2)
PAINT, KIT = "sports_paint", "sports_kit"
SHEETS = {NET: "sports_net", BOARD: "sports_board"}
NET_TILE_M = 1.28
LINE_MESH, KIT_MESH, SHEET_MESH, COLLIDER_MESH = "SPORTS_LINES", "SPORTS_KIT", "SPORTS_SHEET", "1WALL_SPORTS"
SIDES = 6
FENCE_M = 3.0  # how high a tennis court's fence is
FENCE_OUT_M = (5.9, 3.3)  # and how far beyond the baselines and the sidelines
TO_FENCE_M = 3.0  # an area reaching this far behind the baselines is mapped to its fence
FENCE_GAP_M = 2.0  # courts whose fences would be nearer than this share one
ROADSIDE_M = 8.0  # and its ground keeps this far from the middle of the road
FENCED_M, FENCED_SHARE = 5.0, 0.6  # a court with a mapped fence this near round so much of it has its own

NOTE = ("The sports grounds' outlines and sports are OpenStreetMap's. Where their posts, nets and lines are is worked out",
        "from each sport's own sizes, and a tennis court with no fence on the map has one made up.")


@dataclass(frozen=True)
class Pitch:
    shape: shapely.Geometry
    sports: tuple[str, ...] = ()
    ground: str = ""  # GRASS, COURT, SEALED, CONCRETE or BARE; "" where the map doesn't say (`settled`)


@dataclass
class Kit:
    """What's drawn. Every end's height is from the ground under it."""

    lines: np.ndarray  # (n, 5): e, n to e, n, and how wide
    sticks: np.ndarray  # (n, 8): e, n, height to e, n, height, the radius, and the colour (into COLOURS)
    panels: np.ndarray  # (n, 7): e, n to e, n, from a height to a height, and NET or BOARD

    def __len__(self) -> int:
        return len(self.lines) + len(self.sticks) + len(self.panels)


def none() -> Kit:
    return Kit(np.zeros((0, 5)), np.zeros((0, 8)), np.zeros((0, 7)))


def settled(pitches: list[Pitch], centre_xy: np.ndarray) -> list[Pitch]:
    """The pitches near the road, each one's ground as mapped or as usual for its sport. None the road runs over."""
    road = shapely.LineString(np.asarray(centre_xy)[:, :2])
    shapely.prepare(road)
    out = []
    for p in pitches:
        shape = max(shapely.get_parts(p.shape), key=lambda g: g.area)
        if (not SMALLEST_M2 <= shape.area <= LARGEST_M2 or not road.dwithin(shape, REACH_M) or road.intersects(shape)):
            continue
        ground = p.ground or next((USUAL[s] for s in p.sports if s in USUAL), "")
        if ground == GRASS and shape.area < FIELD_M2 and p.sports[:1] == (CRICKET,) and not p.ground:
            ground = COURT  # the strip by itself, artificial on most grounds
        if ground:
            out.append(replace(p, shape=shape, ground=ground))
    return out


def grounds(pitches: list[Pitch], ground: str) -> list:
    """The ground of that kind, a cricket ground's made-up strip among the painted."""
    out = [p.shape for p in pitches if p.ground == ground]
    return out + (strips(pitches) if ground == COURT else [])


def strips(pitches: list[Pitch]) -> list[shapely.Polygon]:
    """The strip in the middle of each cricket ground that has none mapped."""
    cricket = [p for p in pitches if CRICKET in p.sports]
    small = [p.shape for p in cricket if p.shape.area < FIELD_M2]
    out: list[shapely.Polygon] = []
    for p in cricket:
        if p.shape.area >= 4 * FIELD_M2 and p.ground == GRASS and not any(p.shape.intersects(s) for s in small + out):
            c = p.shape.centroid
            out.append(shapely.box(c.x - 1.5, c.y - 12.5, c.x + 1.5, c.y + 12.5))
    return out


# -- the lines and what stands ---------------------------------------------------------------------------------------------

class _Marks:
    """Lines, sticks and panels in a pitch's own metres: x along it from its middle, y to its left."""

    def __init__(self, middle, along, kit: tuple[list, list, list]) -> None:
        self.o, self.x = np.asarray(middle, float), np.asarray(along, float)
        self.y = np.array([-self.x[1], self.x[0]])
        self.lines, self.sticks, self.panels = kit

    def at(self, x: float, y: float) -> np.ndarray:
        return self.o + x * self.x + y * self.y

    def path(self, points, width: float, inside=None) -> None:
        q = np.array([self.at(*p) for p in points])
        for a, b in zip(q[:-1], q[1:]):
            if inside is None or inside.contains(shapely.Point((a + b) / 2)):
                self.lines.append([*a, *b, width])

    def box(self, x0: float, y0: float, x1: float, y1: float, width: float) -> None:
        self.path([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], width)

    def arc(self, x: float, y: float, r: float, width: float, start=0.0, end=360.0, inside=None) -> None:
        n = max(int(np.ceil(np.radians(abs(end - start)) * r / 2.0)), 6 if abs(end - start) > 90 else 3)
        turn = np.radians(np.linspace(start, end, n + 1))
        self.path(np.column_stack([x + r * np.cos(turn), y + r * np.sin(turn)]), width, inside)

    def stick(self, a, b, radius: float, colour: int = WHITE) -> None:
        """From one (x, y, height) to another."""
        self.sticks.append([*self.at(*a[:2]), a[2], *self.at(*b[:2]), b[2], radius, colour])

    def post(self, x: float, y: float, height: float, radius: float, colour: int = WHITE) -> None:
        self.stick((x, y, -0.1), (x, y, height), radius, colour)

    def panel(self, a, b, low: float, high: float, kind: int) -> None:
        self.panels.append([*self.at(*a), *self.at(*b), low, high, kind])

    def goal(self, x: float, wide: float, high: float, back: float) -> None:
        """A goal with a net's stays behind it, `back` away from the field."""
        r, way = 0.05, np.sign(x)
        for y in (-wide / 2, wide / 2):
            self.post(x, y, high, r)
            self.stick((x, y, high), (x + way * back, y, 0.0), 0.025)
        self.stick((x, -wide / 2, high), (x, wide / 2, high), r)


def _frame(shape: shapely.Polygon) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """A pitch's middle, the way its longer side runs, its length and width, and how much of that rectangle it fills."""
    c = np.array(shapely.minimum_rotated_rectangle(shape).exterior.coords)[:4]
    a, b = c[1] - c[0], c[2] - c[1]
    along = a / np.hypot(*a) if np.hypot(*a) >= np.hypot(*b) else b / np.hypot(*b)
    ring = shapely.get_coordinates(shapely.segmentize(shape.exterior, 2.0))[:-1]
    if shape.area < ROUND * np.hypot(*a) * np.hypot(*b):  # the least box round an oval leans; its outline's spread doesn't
        along = np.linalg.eigh(np.cov(ring.T))[1][:, 1]
    if along @ (1.0, 0.01) < 0:  # the same whichever way it was drawn
        along = -along
    left = np.array([-along[1], along[0]])
    x, y = ring @ along, ring @ left
    middle = along * (x.min() + x.max()) / 2 + left * (y.min() + y.max()) / 2
    return middle, along, float(np.ptp(x)), float(np.ptp(y)), shape.area / float(np.ptp(x) * np.ptp(y))


def _afl(m: _Marks, shape, length: float, width: float, filled: float) -> None:
    end, w = length / 2, FIELD_LINE_M
    if not 80 <= length <= 200 or width < 50:
        return
    for way in (-1, 1):
        x = way * end
        for y in (-3.2, 3.2):
            m.post(x, y, 9.0, 0.09)
        for y in (-9.6, 9.6):
            m.post(x, y, 6.0, 0.07)
        m.path([(x, -9.6), (x, 9.6)], w)
        m.path([(x, -3.2), (x - way * 9, -3.2), (x - way * 9, 3.2), (x, 3.2)], w)
        if length >= 130:
            m.arc(x, 0.0, 50.0, w, 90 if way > 0 else -90, 270 if way > 0 else 90, inside=shape)
    square = 25.0 if width >= 95 else 0.25 * width
    m.box(-square, -square, square, square, w)
    for r in (1.5, 5.0):
        m.arc(0.0, 0.0, r, w)
    if filled < ROUND:  # drawn as an oval, not a box round one
        ring = shapely.get_coordinates(shapely.segmentize(shape.exterior, 6.0))
        m.lines += [[*a, *b, w] for a, b in zip(ring[:-1], ring[1:])]


def _rugby(m: _Marks, shape, length: float, width: float, filled: float) -> None:
    if not 60 <= length <= 150 or not 35 <= width <= 90:
        return
    goal = 50.0 if length >= 108 else length / 2  # with its in-goals, or without
    w, side = FIELD_LINE_M, width / 2
    for way in (-1, 1):
        x = way * goal
        for y in (-2.8, 2.8):
            m.post(x, y, 9.0, 0.07)
        m.stick((x, -2.8, 3.0), (x, 2.8, 3.0), 0.05)
    if filled > 0.9:
        m.box(-length / 2, -side, length / 2, side, w)
        for x in {*np.arange(-4, 5) * goal / 5, -goal, goal}:
            m.path([(x, -side), (x, side)], w)


def _soccer(m: _Marks, shape, length: float, width: float, filled: float) -> None:
    if not 45 <= length <= 130 or not 28 <= width <= 100 or filled < 0.85:
        return
    w, end, side, full = FIELD_LINE_M, length / 2, width / 2, length >= 85 and width >= 45
    m.box(-end, -side, end, side, w)
    m.path([(0, -side), (0, side)], w)
    m.arc(0.0, 0.0, 9.15 if full else 6.0, w)
    for way in (-1, 1):
        m.goal(way * end, 7.32 if full else 5.0, 2.44 if full else 2.0, 1.5)
        for deep, half in ((16.5, 20.16), (5.5, 9.16)) if full else ((9.0, 10.0),):
            x = way * (end - deep)
            m.path([(way * end, -half), (x, -half), (x, half), (way * end, half)], w)


def _hockey(m: _Marks, shape, length: float, width: float, filled: float) -> None:
    if not 80 <= length <= 110 or not 45 <= width <= 72 or filled < 0.85:
        return
    end, side, w = min(length / 2, 45.7), min(width / 2, 27.5), FIELD_LINE_M
    m.box(-end, -side, end, side, w)
    for x in (-end + 22.9, 0.0, end - 22.9):
        m.path([(x, -side), (x, side)], w)
    for way in (-1, 1):
        x = way * end
        m.goal(x, 3.66, 2.14, 1.2)
        m.path([(x - way * 14.63, -1.83), (x - way * 14.63, 1.83)], w)
        m.arc(x, 1.83, 14.63, w, 90, 180 if way > 0 else 0)
        m.arc(x, -1.83, 14.63, w, 270, 180 if way > 0 else 360)


def _tennis(m: _Marks) -> None:
    end, side, single, w = 11.885, 5.485, 4.115, LINE_M
    m.box(-end, -side, end, side, w)
    for y in (-single, single):
        m.path([(-end, y), (end, y)], w)
    for x in (-6.4, 6.4):
        m.path([(x, -single), (x, single)], w)
    m.path([(-6.4, 0), (6.4, 0)], w)
    post = side + 0.914
    for y in (-post, post):
        m.post(0, y, 1.07, 0.04, DARK)
    for a, b in ((-post, 0.0), (0.0, post)):
        m.panel((0, a), (0, b), 0.02, 1.0, NET)


def _hoop(m: _Marks, x: float, way: int, back: float) -> None:
    """A basketball hoop: its board at `x` facing the other way from `way`, on a pole `back` behind it."""
    m.post(x + way * back, 0, 3.4, 0.07, STEEL)
    m.stick((x + way * back, 0, 3.3), (x, 0, 3.3), 0.05, STEEL)
    m.panel((x, -0.9), (x, 0.9), 2.9, 3.95, BOARD)
    _ring(m, x - way * 0.375, 0.225)


def _ring(m: _Marks, x: float, r: float) -> None:
    turn = np.radians(np.arange(0, 361, 60))
    for a, b in zip(turn[:-1], turn[1:]):
        m.stick((x + r * np.cos(a), r * np.sin(a), 3.05), (x + r * np.cos(b), r * np.sin(b), 3.05), 0.012, ORANGE)


def _basketball(m: _Marks) -> None:
    end, side, w = 14.0, 7.5, LINE_M
    m.box(-end, -side, end, side, w)
    m.path([(0, -side), (0, side)], w)
    m.arc(0, 0, 1.8, w)
    for way in (-1, 1):
        x = way * (end - 5.8)
        m.path([(way * end, -2.45), (x, -2.45), (x, 2.45), (way * end, 2.45)], w)
        m.arc(x, 0, 1.8, w, 90 if way > 0 else -90, 270 if way > 0 else 90)
        rim = way * (end - 1.575)
        m.arc(rim, 0, 6.75, w, 102 if way > 0 else -78, 258 if way > 0 else 78)
        _hoop(m, way * (end - 1.2), way, 1.9)


def _netball(m: _Marks) -> None:
    end, side, w = 15.25, 7.625, LINE_M
    m.box(-end, -side, end, side, w)
    for x in (-end / 3, end / 3):
        m.path([(x, -side), (x, side)], w)
    m.arc(0, 0, 0.45, w)
    for way in (-1, 1):
        m.arc(way * end, 0, 4.9, w, 90 if way > 0 else -90, 270 if way > 0 else 90)
        m.post(way * end, 0, 3.05, 0.045, STEEL)
        _ring(m, way * (end - 0.34), 0.19)


# A court's own size, and the ground left between two end to end and side by side.
COURTS = {TENNIS: (23.77, 10.97, 7.0, 3.66, _tennis), NETBALL: (30.5, 15.25, 3.65, 3.65, _netball),
          BASKETBALL: (28.0, 15.0, 4.0, 2.0, _basketball)}
SHORT_M = 1.2  # the map's outline may be this much smaller
MOST_COURTS = 24


def _laid(length: float, width: float, long: float, short: float, ends: float,
          sides: float) -> tuple[list[tuple[float, float]], bool]:
    """Where a court's middles go in an area of `length` by `width`, and whether they lie across it: as many as fit."""
    best: tuple[list, bool] = ([], False)
    for across, (a, b) in ((False, (length, width)), (True, (width, length))):
        n, k = (int((room + SHORT_M + gap) // (size + gap)) for room, size, gap in ((a, long, ends), (b, short, sides)))
        if n * k > len(best[0]):
            xs, ys = ((np.arange(c) + 0.5) * (room / c) - room / 2 for c, room in ((n, a), (k, b)))
            best = ([(float(x), float(y)) for x in xs for y in ys], across)
    return best


def _courts(m_kit, sport: str, middle, along, length: float, width: float, shape) -> None:
    *sizes, draw = COURTS[sport]
    at, across = _laid(length, width, *sizes)
    left = np.array([-along[1], along[0]])
    if 0 < len(at) <= MOST_COURTS:
        x, y = (left, -along) if across else (along, left)
        for a, b in at:
            here = middle + a * x + b * y
            if shape.buffer(SHORT_M).contains(shapely.Point(here)):
                draw(_Marks(here, x, m_kit))
    elif sport == BASKETBALL and min(length, width) >= 5:  # half a court
        way = 1 if zlib.crc32(f"{middle[0]:.0f},{middle[1]:.0f}".encode()) % 2 else -1
        _hoop(_Marks(middle, along, m_kit), way * (length / 2 - 0.6), way, 0.9)


def plan(pitches: list[Pitch], blocked: shapely.Geometry | None = None) -> Kit:
    """What stands on the pitches (`settled`), and their lines, clear of `blocked` (the road and its side roads, the
    buildings)."""
    kit: tuple[list, list, list] = ([], [], [])
    draw = {AFL: _afl, SOCCER: _soccer, HOCKEY: _hockey, **{s: _rugby for s in RUGBY}}
    taken: list[shapely.Geometry] = []
    for sport in FIELDS:
        for p in pitches:
            if sport not in p.sports or p.ground not in (GRASS, COURT):
                continue
            if next(s for s in FIELDS if s in p.sports) != sport or any(
                    p.shape.intersection(t).area > 0.3 * p.shape.area for t in taken):
                continue
            middle, along, length, width, filled = _frame(p.shape)
            taken.append(p.shape)
            draw[sport](_Marks(middle, along, kit), p.shape, length, width, filled)
    for p in pitches:
        sport = next((s for s in p.sports if s in COURTS), None)
        if sport is not None and p.ground in (COURT, SEALED, CONCRETE):
            middle, along, length, width, filled = _frame(p.shape)
            if filled > 0.8 or sport == TENNIS:
                _courts(kit, sport, middle, along, length, width, p.shape)
    out = Kit(*(np.array(part, float).reshape(-1, n) for part, n in zip(kit, (5, 8, 7))))
    if blocked is None or blocked.is_empty:
        return out
    shapely.prepare(blocked)

    def clear(x0, y0, x1, y1) -> np.ndarray:
        ends = np.stack([np.column_stack([x0, y0]), np.column_stack([x1, y1])], axis=1)
        return ~shapely.intersects(blocked, shapely.linestrings(ends))

    return Kit(out.lines[clear(*out.lines[:, :4].T)], out.sticks[clear(*out.sticks[:, [0, 1, 3, 4]].T)],
               out.panels[clear(*out.panels[:, :4].T)])


def to_the_fence(p: Pitch) -> shapely.Geometry | None:
    """A tennis court's or a row's whole area, to its fence: as mapped, or each court with its run-off. None where it isn't
    one, or is shared with other sports: most of those are a school's or a park's, and open."""
    long, short, *_ = COURTS[TENNIS]
    if set(p.sports) != {TENNIS}:
        return None
    middle, along, length, width, _ = _frame(p.shape)
    at, across = _laid(length, width, *COURTS[TENNIS][:-1])
    if not 0 < len(at) <= MOST_COURTS:
        return None
    if ((width if across else length) - long) / 2 >= TO_FENCE_M:
        return p.shape
    left = np.array([-along[1], along[0]])
    x, y = (left, -along) if across else (along, left)
    a, b = long / 2 + FENCE_OUT_M[0], short / 2 + FENCE_OUT_M[1]
    return shapely.union_all([shapely.Polygon([middle + (q[0] + i * a) * x + (q[1] + j * b) * y
                                               for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) for q in at])


def _together(areas: list[shapely.Geometry]) -> list[shapely.Polygon]:
    """The areas, those nearly touching as one."""
    square = dict(join_style="mitre", cap_style="square")
    return list(shapely.get_parts(shapely.union_all(areas).buffer(FENCE_GAP_M / 2, **square).buffer(-FENCE_GAP_M / 2, **square)))


def fences(pitches: list[Pitch], mapped: list[shapely.Geometry] = ()) -> list[shapely.LineString]:
    """The fences round the tennis courts (`settled`) that have none among the `mapped` ones. Courts beside each other are
    in one."""
    areas = [a for p in pitches if (a := to_the_fence(p)) is not None]
    own = shapely.union_all(list(mapped)).buffer(FENCED_M) if areas and len(mapped) else shapely.Polygon()
    out = []
    for part in _together(areas) if areas else ():
        ring = shapely.LineString(part.simplify(0.3).exterior.coords)
        rest = ring.difference(own)
        if rest.length <= (1.0 - FENCED_SHARE) * ring.length:
            continue
        out += [line for line in shapely.get_parts(shapely.line_merge(rest)) if line.length > 2 * FENCED_M]
    return out


def run_offs(pitches: list[Pitch], road: shapely.Geometry, taken: list[shapely.Geometry] = ()) -> list[Pitch]:
    """The rest of the ground inside a tennis court's fence, which is paved as the court is: OSM's outline is often only its
    lines'. Clear of the road and its verges, and of other ground that's `taken`."""
    out = []
    for ground in (COURT, SEALED, CONCRETE):
        courts = [p for p in pitches if p.ground == ground]
        areas = [a for p in courts if (a := to_the_fence(p)) is not None]
        if not areas:
            continue
        rest = shapely.union_all(_together(areas)).difference(road.buffer(ROADSIDE_M))
        rest = rest.difference(shapely.union_all([*(p.shape for p in pitches), *taken]))
        out += [Pitch(part, (), ground) for part in shapely.get_parts(rest) if part.area >= 1.0]
    return out


def save(path, kit: Kit) -> None:
    np.savez_compressed(path, **{f.name: getattr(kit, f.name) for f in fields(kit)})


def load(path) -> Kit:
    with np.load(path) as p:
        return Kit(**{f.name: p[f.name] for f in fields(Kit)})


# -- building --------------------------------------------------------------------------------------------------------------

def build(kit: Kit, centre_xy: np.ndarray, frame: LocalFrame, ground: Callable) -> tuple[list[Mesh], dict]:
    """The lines, the posts and the nets on the ground as drawn (`ground(e, n)`: its height, NaN off it), and the colliders
    of the posts near the road."""
    lines, sticks, sheets = _lines(kit.lines, frame, ground), [], []
    s = kit.sticks[np.isfinite(ground(*kit.sticks[:, :2].T)) & np.isfinite(ground(*kit.sticks[:, 3:5].T))]
    road = shapely.LineString(np.asarray(centre_xy, float)[:, :2])
    solids = []
    if len(s):
        near = (shapely.distance(shapely.points(s[:, :2]), road) <= SOLID_M) & (np.hypot(*(s[:, :2] - s[:, 3:5]).T) < 0.01)
        for name, here in cells(s[:, :2], frame):
            sticks.append(_tubes(s[here], f"{KIT_MESH}_{name}", KIT, frame, ground))
            if near[here].any():
                solids.append(_tubes(s[here][near[here]], f"{COLLIDER_MESH}_{name}", "walls", frame, ground))
    p = kit.panels[np.isfinite(ground(*kit.panels[:, :2].T)) & np.isfinite(ground(*kit.panels[:, 2:4].T))]
    for name, here in cells(p[:, :2], frame) if len(p) else ():
        for kind, material in SHEETS.items():
            if (of := p[here][p[here, 6] == kind]).size:
                sheets.append(_sheets(of, f"{SHEET_MESH}{kind}_{name}", material, frame, ground))
    counts = {"lines": len(kit.lines), "posts_and_bars": len(s), "nets": int((p[:, 6] == NET).sum()),
              "solid": sum(len(m.triangles) for m in solids) // (2 * SIDES)}
    return split([*lines, *sticks, *sheets, *solids]), counts


def _lines(lines: np.ndarray, frame: LocalFrame, ground: Callable) -> list[Mesh]:
    if not len(lines):
        return []
    a, b, width = lines[:, :2], lines[:, 2:4], lines[:, 4]
    length = np.hypot(*(b - a).T)
    n = np.maximum(np.ceil(length / 2.0).astype(int), 1)
    of = np.repeat(np.arange(len(lines)), n)
    k = np.arange(len(of)) - np.repeat(np.cumsum(n) - n, n)
    along = (b - a) / np.maximum(length, 1e-9)[:, None]
    side = np.column_stack([-along[:, 1], along[:, 0]]) * (width / 2)[:, None]
    ends = [a[of] + ((k + j) / n[of])[:, None] * (b - a)[of] for j in (0, 1)]
    q = np.stack([ends[0] - side[of], ends[1] - side[of], ends[1] + side[of], ends[0] + side[of]], axis=1)
    h = np.asarray(ground(q[..., 0], q[..., 1]), float)
    ok = np.isfinite(h).all(axis=1)
    q, h, middle = q[ok], h[ok] + LIFT_M, q[ok].mean(axis=1)
    out = []
    for name, here in cells(middle, frame) if len(q) else ():
        pos = frame.to_ac(*q[here].reshape(-1, 2).T, h[here].ravel())
        tri = (np.array([[0, 1, 2], [0, 2, 3]])[None] + 4 * np.arange(len(here))[:, None, None]).reshape(-1, 3)
        uv = np.tile([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], (len(here), 1))
        out.append(Mesh(f"{LINE_MESH}_{name}", PAINT, pos, np.tile([0.0, 1.0, 0.0], (len(pos), 1)), uv,
                        orient_up(pos, tri), lod_out_m=LINES_LOD_M, cast_shadows=False))
    return out


def _tubes(s: np.ndarray, name: str, material: str, frame: LocalFrame, ground: Callable) -> Mesh:
    a, b = (np.column_stack([x, y, np.asarray(ground(x, y), float) + up]) for x, y, up in (s[:, :3].T, s[:, 3:6].T))
    d = (b - a) / np.maximum(np.linalg.norm(b - a, axis=1), 1e-9)[:, None]
    x = np.cross(d, np.where(np.abs(d[:, 2:]) > 0.9, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(d, x)
    turn = np.arange(SIDES) * 2 * np.pi / SIDES
    out = np.cos(turn)[None, :, None] * x[:, None] + np.sin(turn)[None, :, None] * y[:, None]  # stick, corner, (e, n, up)
    ring = out * s[:, 6, None, None]
    pos = np.concatenate([a[:, None] + ring, b[:, None] + ring], axis=1).reshape(-1, 3)
    nrm = np.concatenate([out, out], axis=1).reshape(-1, 3)
    k = np.arange(SIDES)
    j = (k + 1) % SIDES
    one = np.concatenate([np.column_stack([k, j, j + SIDES]), np.column_stack([k, j + SIDES, k + SIDES])])
    tri = (one[None] + 2 * SIDES * np.arange(len(s))[:, None, None]).reshape(-1, 3)
    uv = np.column_stack([np.repeat((s[:, 7] + 0.5) / len(COLOURS), 2 * SIDES),
                          np.tile(np.repeat([0.1, 0.9], SIDES), len(s))])
    ac = frame.to_ac(*pos.T)
    normals = np.column_stack([nrm[:, 0], nrm[:, 2], -nrm[:, 1]])
    p = ac[tri]
    flip = (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * normals[tri].mean(axis=1)).sum(axis=1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    solid = name.startswith(COLLIDER_MESH)
    return Mesh(name, material, ac, normals, uv, tri, renderable=not solid, lod_out_m=0.0 if solid else KIT_LOD_M)


def _sheets(p: np.ndarray, name: str, material: str, frame: LocalFrame, ground: Callable) -> Mesh:
    """Nets or boards, from both sides."""
    ga, gb = (np.asarray(ground(p[:, k], p[:, k + 1]), float) for k in (0, 2))
    (e0, n0, e1, n1, low, high), stack = p[:, :6].T, np.column_stack
    corner = np.stack([stack([e0, n0, ga + low]), stack([e1, n1, gb + low]), stack([e1, n1, gb + high]),
                       stack([e0, n0, ga + high])], axis=1)
    along = p[:, 2:4] - p[:, :2]
    out = np.column_stack([along[:, 1], -along[:, 0], np.zeros(len(p))])
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    far = np.where(p[:, 6] == NET, np.hypot(*along.T) / NET_TILE_M, 1.0)
    u = np.column_stack([0 * far, far, far, 0 * far])
    pos = np.tile(corner.reshape(-1, 3), (2, 1))
    nrm = np.repeat(np.concatenate([out, -out]), 4, axis=0)
    uv = np.tile(np.column_stack([u.ravel(), np.tile([1.0, 1.0, 0.0, 0.0], len(p))]), (2, 1))
    tri = (np.array([[0, 1, 2], [0, 2, 3]])[None] + 4 * np.arange(2 * len(p))[:, None, None]).reshape(-1, 3)
    ac, normals = frame.to_ac(*pos.T), np.column_stack([nrm[:, 0], nrm[:, 2], -nrm[:, 1]])
    q = ac[tri]
    flip = (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * normals[tri[:, 0]]).sum(axis=1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return Mesh(name, material, ac, normals, uv, tri, lod_out_m=LINES_LOD_M)


def net_texture() -> Image.Image:
    """NET_TILE_M of a net, with its white band along the top."""
    img = np.zeros((128, 128, 4), np.uint8)
    img[..., :3] = (40, 42, 44)
    for k in range(0, 128, 8):  # over half of it covered, so it doesn't fade out further off
        img[k:k + 3, :, 3] = img[:, k:k + 3, 3] = 255
    img[:9] = (238, 238, 234, 255)
    return Image.fromarray(img, "RGBA")


def board_texture() -> Image.Image:
    """A basketball backboard: its edge, and the square over the ring."""
    img = np.full((128, 128, 3), (236, 236, 232), np.uint8)
    for x0, y0, x1, y1 in ((0, 0, 128, 128), (43, 66, 85, 120)):
        for a, b, c, d in ((x0, y0, x1, y0 + 5), (x0, y1 - 5, x1, y1), (x0, y0, x0 + 4, y1), (x1 - 4, y0, x1, y1)):
            img[b:d, a:c] = (40, 42, 44)
    return Image.fromarray(img)


def materials() -> dict[str, tuple[Material, Image.Image]]:
    kit = np.zeros((16, 64, 3), np.uint8)
    for k, colour in enumerate(COLOURS):
        kit[:, k * 16:(k + 1) * 16] = colour
    rng = np.random.default_rng(13)
    paint = np.clip(rng.normal(226, 8, (64, 64, 1)) * np.ones(3), 0, 255).astype(np.uint8)
    matt = {"ksAmbient": 0.4, "ksDiffuse": 0.48, "ksSpecular": 0.05, "ksSpecularEXP": 15.0}
    return {PAINT: (Material(PAINT, PAINT, properties=dict(matt)), Image.fromarray(paint)),
            KIT: (Material(KIT, KIT, properties=dict(matt)), Image.fromarray(kit)),
            SHEETS[NET]: (Material(SHEETS[NET], SHEETS[NET], kind="alpha_test", properties=dict(matt)), net_texture()),
            SHEETS[BOARD]: (Material(SHEETS[BOARD], SHEETS[BOARD], properties=dict(matt)), board_texture())}
