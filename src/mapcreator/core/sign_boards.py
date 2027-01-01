"""The regulatory and warning signs a road authority records one by one (`core.posted_signs`), drawn where they really
stand: give way, stop, roundabout and turn signs, the yellow diamonds, and the plates under them.

**What's drawn** (`face_of`): the designs named here by their AS 1742 code (`posted_signs.plain_code`), which every
state's lists use, and the few of Western Australia's own (`MR-...`) that are common there. Anything else is left out and
counted, never drawn as something it isn't:
- **The towns ahead and how far they are** (`core.distance_signs`), the same way.
- **A German motorway's** at its exits and service areas (`core.motorway_signs`), which stand further out and higher.
- **A town's or a creek's name** (`core.town_names`): South Australia's own, and elsewhere a town's by a rule.
- **A school zone's** (`core.school_zones`), with its limit and hours, where OpenStreetMap has the zone.
- **Plates that say something of their own** (an advisory speed, a distance, a street name) take it from the record's
  text, and are left out where it doesn't say. A plate is drawn only under a sign that is.
- **Not here:** speed signs (`posted_signs.speed_boards`), level crossings' (`core.railways`), and those that follow from
  the road network the route is built on: ONE WAY, NO ENTRY and pedestrian crossings (`core.signs`). Nor KEEP LEFT, which
  stands on islands this track doesn't have, nor parking, school zones and other signs for some hours only.

**One source for each kind of sign.** Where the authority's list is complete (`posted_signs.Posted.complete_rules`), the kinds
in `REPLACED` are this list's alone: `core.signs` puts up none of OpenStreetMap's (`without_replaced`).

**Where they stand** (`sort_out`, `build`): a sign belongs to the route or to a side road whose first metres are drawn (one
with a stub, `core.stubs`), whichever line it's nearer, if it faces along it. Only its distance along the road and its
side are kept: it stands on the verge, footpath or stub's edge as every other sign does (`core.signs`), moved by at most
`signs.MAX_SHIFT_M` (WIDE_SHIFT_M where it names a place) to be clear of mouths. The boards of one post that face the same
way stay together, the sign above its plates.

**Faces** (`atlas`): drawn here from plain written descriptions (the Queensland Government's "Road warning signs" page
says what each shows, read 26 Dec 2026); no artwork is traced or copied. Only the ones a track needs are in its texture.
Sizes are the record's, else `Face`'s (AS 1742's sizes aren't public).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from shapely.affinity import rotate, scale, translate
from shapely.ops import substring

from mapcreator.core import distance_signs, lettering, motorway_signs, posted_signs, school_zones, signals, signs, town_names
from mapcreator.core.centreline import cumulative
from mapcreator.core.posted_signs import Placed, Sign
from mapcreator.core.scene import LocalFrame, Mesh

FORMAT_VERSION = 1
MATERIAL = "sign_board"
RETRO_MATERIAL = "sign_board_retro"
TEXTURE = "sign_boards"
MESH_PREFIX = "SIGN_BOARD"
REPLACED = frozenset({"give_way", "stop", *signs.BAN_KINDS})  # `core.signs`' kinds
YIELDS = {"R1-1": "stop", "R1-2": "give_way"}
BANS = {"R2-6(L)": "no_left_turn", "R2-6(R)": "no_right_turn", "R2-5": "no_u_turn"}  # the same signs, by code
SAME_BAN_M = 30.0  # OSM gives a ban's junction or a give way's node, not its sign: a real one this near it, for the same
# traffic, is the same
SAME_BAN_DEG = 45.0
YIELDING = frozenset({"R1-1", "R1-2", "R1-3"})
AT_AN_END = frozenset({"R1-1", "R1-2"})  # stop and give way: a side road's, unless the record says who reads it
SIDE_REACH_M = 40.0  # a side road's sign this far, along it, from the route
POST_TOP_M = 4.2  # a diamond and two plates
APART_M = 1.5  # along the road, between posts of different signs
GAP_M = 0.03  # between a post's boards
YELLOW, RED, WHITE, BLACK = (246, 196, 12), signs.RED, signs.WHITE, signs.BLACK
YELLOW_GREEN = (196, 226, 38)  # the fluorescent one, on school zones' signs
GREEN = (0, 98, 66)  # direction signs' own, by eye
KN5_PROPERTIES = {MATERIAL: signs.KN5_PROPERTIES[signs.MATERIAL],
                  RETRO_MATERIAL: signs.KN5_PROPERTIES[signs.RETRO_MATERIAL]}
NIGHT_DIFFUSE = {RETRO_MATERIAL: signs.NIGHT_DIFFUSE[signs.RETRO_MATERIAL]}
SIZE_M = (0.15, 2.5)  # a recorded side outside this is a slip
WIDE_M = 1.4  # a board on the route's verge wider than this has two posts, 0.6 of its width apart
WIDE = (*town_names.KINDS, distance_signs.KIND, motorway_signs.KIND)  # which may be
OVER_SPEED_M = 2.45  # a name's bottom, over a speed sign (its top is 2.3 m up at most: `core.furniture`)
BY_SPEED_M = 6.0
WIDE_SHIFT_M = 30.0  # as far as one of them moves to stand clear: a wide side road's mouth


@dataclass(frozen=True)
class Face:
    """A sign's face: what tells it from others in the texture (`key`), its outline, its width and height where the
    record gives none, whether it's a plate, and what draws it: a list of (shape, colour) in a box from -1 to 1 either
    way, y up, or words."""
    key: str
    shape: str  # diamond, rect, octagon, triangle
    size: tuple[float, float]
    plate: bool = False
    ground: tuple = YELLOW
    marks: tuple = ()  # (shapely geometry, colour)
    words: tuple = ()  # (x0, y0, x1, y1, text), black
    lines: tuple = ()  # of a big board: (x, y, text, "l" or "r", colour), the end each line keeps and its foot
    edge: tuple = BLACK  # the line just inside its edge
    draw: Callable | None = field(default=None, compare=False)  # its whole picture, from its width and height in pixels


@dataclass
class Board:
    """A post's boards that face one way, from the top down."""
    placed: Placed
    faces: list[tuple[Face, tuple[float, float]]]
    junction: object = None  # the side road it's on, None for the route
    d_m: float = 0.0  # along that side road

    @property
    def height(self) -> float:
        return sum(h for _, (_, h) in self.faces) + GAP_M * (len(self.faces) - 1)


@dataclass
class Built:
    meshes: list[Mesh]
    atlas: signals.Atlas | None
    stats: dict
    records: list = field(default_factory=list)


# =====================================================================================================================
# The faces
# =====================================================================================================================

def _stroke(pts, w=0.14):
    return shapely.LineString(pts).buffer(w / 2, cap_style="flat", join_style="round")


def _head(at, deg, size=0.24):
    """An arrow's head, its tip at `at`, pointing `deg` anticlockwise from the right."""
    tri = shapely.Polygon([(0, 0), (-size, size * 0.62), (-size, -size * 0.62)])
    return translate(rotate(tri, deg, origin=(0, 0)), *at)


def _arrow(pts, w=0.14, size=0.26):
    """A line with a head at its end."""
    line = shapely.LineString(pts)
    neck = line.interpolate(line.length - size * 0.8)
    x1, y1 = pts[-1]
    a = math.atan2(y1 - neck.y, x1 - neck.x)
    return shapely.union_all([_stroke(substring(line, 0.0, line.length - size * 0.7), w),
                              _head((x1, y1), math.degrees(a), size)])


def _arc(cx, cy, r, a0, a1, n=16):
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n)]


def _mirror(marks, side):
    """The marks as drawn for a left-hand sign, turned over for a right-hand one."""
    return marks if side == "L" else tuple((scale(g, -1, 1, origin=(0, 0)), c) for g, c in marks)


def _ink(*geoms):
    return tuple((g, BLACK) for g in geoms)


def _person(cx, cy, h):
    """Our own walking figure, `h` tall."""
    def at(x, y):
        return cx + x * h, cy + y * h
    w = 0.1 * h
    return shapely.union_all([
        shapely.Point(at(0, 0.40)).buffer(0.09 * h), _stroke([at(0, 0.28), at(0, -0.04)], w * 1.7),
        _stroke([at(0.01, 0.0), at(-0.10, -0.25), at(-0.17, -0.48)], w), _stroke([at(-0.01, 0.0), at(0.10, -0.22), at(0.13, -0.48)], w),
        _stroke([at(0, 0.24), at(-0.14, 0.05), at(-0.19, -0.05)], w * 0.8), _stroke([at(0, 0.24), at(0.13, 0.08), at(0.20, 0.02)], w * 0.8)])


def _truck():
    body = shapely.union_all([shapely.box(-0.55, -0.12, 0.18, 0.34), shapely.box(0.22, -0.12, 0.52, 0.16),
                              shapely.box(-0.55, -0.2, 0.52, -0.1)])
    return shapely.union_all([body, *(shapely.Point(x, -0.24).buffer(0.1) for x in (-0.38, -0.12, 0.36))])


def _car(deg=0.0, at=(0.0, 0.0), size=1.0):
    """A car from the side."""
    g = shapely.union_all([shapely.box(-0.36, -0.06, 0.36, 0.1),
                           shapely.Polygon([(-0.24, 0.1), (-0.14, 0.26), (0.12, 0.26), (0.24, 0.1)]),
                           shapely.Point(-0.2, -0.08).buffer(0.085), shapely.Point(0.2, -0.08).buffer(0.085)])
    return translate(rotate(scale(g, size, size, origin=(0, 0)), deg, origin=(0, 0)), *at)


def _oval(cx, cy, rx, ry, deg=0.0):
    return rotate(scale(shapely.Point(cx, cy).buffer(1.0), rx, ry), deg)


def _kangaroo():
    """Our own leaping kangaroo, to the left."""
    tail = shapely.Polygon([(0.16, 0.02), (0.34, -0.02), (0.50, 0.03), (0.66, 0.13), (0.50, -0.04), (0.34, -0.12),
                            (0.14, -0.12)])
    return shapely.union_all([
        _oval(0.10, 0.0, 0.21, 0.15, 25), _oval(-0.10, 0.12, 0.22, 0.10, 32), tail,  # haunch, chest, tail
        _stroke([(-0.22, 0.18), (-0.36, 0.38)], 0.10), _oval(-0.41, 0.40, 0.12, 0.055, 20),  # neck, head
        _oval(-0.33, 0.52, 0.03, 0.09, -12), _oval(-0.38, 0.51, 0.025, 0.08, 6),  # ears
        _stroke([(-0.20, 0.10), (-0.32, -0.02), (-0.40, 0.02)], 0.05),  # forearm
        _stroke([(0.06, -0.06), (-0.06, -0.20), (0.12, -0.34)], 0.09), _stroke([(0.13, -0.33), (-0.14, -0.42)], 0.06)])


def _cow():
    return shapely.union_all([
        shapely.box(-0.34, -0.08, 0.40, 0.22), shapely.Polygon([(-0.34, 0.22), (-0.34, 0.02), (-0.58, -0.02), (-0.60, 0.10),
                                                               (-0.48, 0.24)]),
        _stroke([(-0.50, 0.22), (-0.56, 0.32)], 0.05), _stroke([(0.38, 0.20), (0.46, 0.04), (0.45, -0.12)], 0.04),
        *(shapely.box(x, -0.38, x + 0.08, 0.0) for x in (-0.32, -0.20, 0.20, 0.32))])


def _bicycle():
    wheel = [shapely.Point(x, -0.14).buffer(0.21).difference(shapely.Point(x, -0.14).buffer(0.155)) for x in (-0.28, 0.28)]
    frame = ([(-0.28, -0.14), (-0.12, 0.16), (0.18, 0.16), (-0.02, -0.14), (-0.28, -0.14)], [(-0.02, -0.14), (-0.15, 0.26)],
             [(0.28, -0.14), (0.15, 0.30), (0.27, 0.32)], [(-0.24, 0.27), (-0.06, 0.27)])
    return shapely.union_all([*wheel, *(_stroke(p, 0.055) for p in frame)])


def _roundabout(r=0.36, w=0.13):
    """Three arrows round a circle, clockwise as traffic goes here."""
    return shapely.union_all([_arrow(_arc(0, 0, r, a, a - 96), w, 0.24) for a in (90, 210, 330)])


def _signals():
    out = [(shapely.box(-0.19, -0.5, 0.19, 0.5), BLACK)]
    return tuple(out + [(shapely.Point(0, y).buffer(0.12), c) for y, c in
                        ((0.32, (214, 24, 30)), (0.0, (240, 160, 0)), (-0.32, (20, 150, 70)))])


_ROAD = ((0, -0.62), (0, 0.62))
_SIDE = _stroke([(0, 0.02), (-0.5, 0.02)], 0.13)
_BEND = [(0.16, -0.58), (0.16, -0.1), *_arc(-0.29, -0.1, 0.45, 10, 60, 8)]
_FACES: dict[str, Face] = {}


def _add(code: str, key: str, shape="diamond", size=(0.75, 0.75), **kw):
    _FACES[code] = Face(key, shape, size, **kw)


def _add_sided(code: str, key: str, marks, **kw):
    for side in "LR":
        _add(f"{code}({side})", f"{key}_{side}", marks=_mirror(marks, side), **kw)


def _catalogue() -> None:
    white = {"shape": "rect", "ground": WHITE}
    _add("R1-1", "stop", "octagon", (0.75, 0.75), ground=RED)
    _add("R1-2", "give_way", "triangle", (0.9, 0.78), ground=RED)
    _add("R1-3", "roundabout", "triangle", (0.9, 0.78), ground=RED)
    ban = ((shapely.Point(0, 0).buffer(0.92).difference(shapely.Point(0, 0).buffer(0.74)), RED),
           (_stroke([(-0.58, 0.58), (0.58, -0.58)], 0.16), RED))
    _add_sided("R2-6", "no_turn", (*_ink(_arrow([(0.22, -0.5), (0.22, 0.14), (-0.5, 0.14)], 0.2, 0.36)), *ban),
               size=(0.6, 0.6), **white)
    u_turn = _arrow([(0.26, -0.5), (0.26, 0.1), *_arc(0, 0.1, 0.26, 0, 180), (-0.26, -0.42)], 0.18, 0.34)
    _add("R2-5", "no_u_turn", size=(0.45, 0.45), marks=(*_ink(u_turn), *ban), **white)
    turn = _ink(_arrow([(0.62, -0.2), (-0.66, -0.2)], 0.2, 0.4))
    for side, word in (("L", "LEFT"), ("R", "RIGHT")):
        _add(f"R2-14({side})", f"all_turn_{side}", size=(0.6, 0.8), marks=_mirror(turn, side), **white,
             words=((-0.8, 0.66, 0.8, 0.86, "ALL"), (-0.84, 0.36, 0.84, 0.58, "TRAFFIC"), (-0.7, -0.84, 0.7, -0.58, word)))
        _add(f"R2-9({side})", f"lane_turn_{side}", size=(0.6, 1.0), **white,
             words=tuple((-0.8, y, 0.8, y + 0.24, t) for y, t in
                         ((0.62, word), (0.26, "LANE"), (-0.10, "MUST"), (-0.46, "TURN"), (-0.82, word))))
    _add("R4-2", "derestriction", size=(0.6, 0.8), **white, marks=_ink(
        scale(shapely.Point(0, 0).buffer(0.8).difference(shapely.Point(0, 0).buffer(0.68)), 1, 0.75, origin=(0, 0)),
        _stroke([(-0.52, -0.39), (0.52, 0.39)], 0.14)))
    _add("R6-29", "keep_left_unless", size=(1.8, 0.9), **white,
         words=((-0.9, 0.16, 0.9, 0.72, "KEEP LEFT"), (-0.9, -0.66, 0.9, -0.22, "UNLESS OVERTAKING")))
    _add("R2-11", "two_way_r", size=(0.45, 0.75), **white, words=(), marks=_ink(
        _arrow([(-0.36, 0.7), (-0.36, -0.7)], 0.2, 0.42), _arrow([(0.36, -0.7), (0.36, 0.7)], 0.2, 0.42)))
    # Bends.
    _add_sided("W1-1", "turn", _ink(_arrow([(0.24, -0.56), (0.24, 0.12), (-0.46, 0.12)])))
    _add_sided("W1-2", "reverse_turn", _ink(_arrow([(0.22, -0.58), (0.22, -0.08), (-0.22, -0.08), (-0.22, 0.58)])))
    _add_sided("W1-3", "curve", _ink(_arrow([(0.2, -0.6), (0.2, -0.12), *_arc(-0.42, -0.12, 0.62, 8, 62, 10)])))
    _add_sided("W1-4", "reverse_curve", _ink(_arrow(
        [(0.2, -0.62), (0.2, -0.36), *_arc(-0.1, -0.3, 0.3, 10, 80, 8), *reversed(_arc(0.1, 0.28, 0.3, 190, 260, 8)),
         (-0.2, 0.36), (-0.2, 0.62)])))
    _add_sided("W1-7", "hairpin", _ink(_arrow([(0.24, -0.5), (0.24, 0.12), *_arc(0, 0.12, 0.24, 0, 180), (-0.24, -0.4)])))
    _add("W1-5", "winding", marks=_ink(_arrow([(0.14 * math.sin(t), -0.6 + t * 0.082) for t in np.linspace(0, 11.6, 40)]
                                              + [(0, 0.62)])))
    # Junctions.
    road = _stroke(_ROAD)
    _add("W2-1", "cross_road", marks=_ink(road, _stroke([(-0.5, 0), (0.5, 0)])))
    _add("W2-3", "t_junction", marks=_ink(_stroke([(0, -0.6), (0, 0.2)]), _stroke([(-0.5, 0.2), (0.5, 0.2)])))
    for code in ("W2-4", "MR-WDI-5"):
        _add_sided(code, "side_road", _ink(road, _SIDE))
    _add_sided("W2-8", "staggered", _ink(road, _stroke([(0, -0.2), (-0.48, -0.2)]), _stroke([(0, 0.24), (0.42, 0.24)])))
    bend = _stroke([(0.2, -0.6), (0.2, -0.12), *_arc(-0.42, -0.12, 0.62, 8, 62, 10)])
    for code in ("W2-9", "MR-WDI-12"):
        _add_sided(code, "side_road_curve", _ink(bend, _stroke([(0.18, 0.0), (0.5, 0.3)], 0.13)))
    _add("W2-7", "roundabout_ahead", marks=_ink(_roundabout()))
    # Signs and signals ahead.
    octagon = shapely.Polygon(signs._octagon(0.8, 0.8))
    tri = shapely.Polygon([(-0.48, 0.34), (0, -0.48), (0.48, 0.34)])
    _add("W3-1", "stop_ahead", marks=((octagon, RED),))
    _add("W3-2", "give_way_ahead", marks=((tri, RED), (tri.buffer(-0.1, join_style="mitre"), WHITE)))
    _add("W3-3", "signals_ahead", marks=_signals())
    hump = shapely.union_all([_stroke([(-0.58, -0.12), (0.58, -0.12)], 0.09),
                              shapely.Polygon([(-0.32, -0.14), *_arc(0, -0.14, 0.32, 180, 0)]).intersection(
                                  shapely.box(-1, -0.14, 1, 1))])
    for code in ("W3-4", "W5-10", "MR-WDO-1"):
        _add(code, "hump", marks=_ink(hump))
    # The road's width, and its traffic.
    _add("W4-1", "narrow_bridge", marks=_ink(*(_stroke([(x * 0.42, -0.42), (x * 0.18, -0.2), (x * 0.18, 0.2), (x * 0.42, 0.42)],
                                                       0.12) for x in (-1, 1))))
    _add("W4-3", "narrows", marks=_ink(*(_stroke([(x * 0.38, -0.46), (x * 0.36, -0.16), (x * 0.16, 0.16), (x * 0.16, 0.6)],
                                                 0.12) for x in (-1, 1))))
    _add("W4-11", "two_way", marks=_ink(_arrow([(-0.2, 0.5), (-0.2, -0.5)]), _arrow([(0.2, -0.5), (0.2, 0.5)])))
    # The road's surface and grade.
    slope = shapely.Polygon([(-0.56, 0.12), (0.52, -0.42), (-0.56, -0.42)]).intersection(
        shapely.Polygon([(-0.86, 0), (0, -0.86), (0.86, 0), (0, 0.86)]))
    for code in ("W5-12", "W5-39"):
        _add(code, "descent", marks=_ink(slope, _car(-26.6, (0.04, 0.1), 0.9)))
    skid = [_stroke([(x + 0.05 * math.sin(t), -0.52 + 0.034 * t) for t in np.linspace(0, 9.4, 24)], 0.07)
            for x in (-0.14, 0.14)]
    _add("W5-20", "slippery", marks=_ink(_car(14, (0, 0.16), 1.0), *skid))
    _add("W5-22", "trucks", marks=_ink(scale(_truck(), 0.95, 0.95, origin=(0, 0))))
    _add("W5-29", "kangaroo", marks=_ink(scale(_kangaroo(), 0.95, 0.95, origin=(0, 0))))
    for code in ("W5-38", "MR-WDO-16"):
        _add(code, "cow", marks=_ink(_cow()))
    # People.
    _add("W6-1", "pedestrians", marks=_ink(_person(0.12, 0.04, 0.96), _person(-0.3, -0.12, 0.62)))
    stripes = [shapely.Polygon([(x, -0.44), (x + 0.1, -0.44), (x + 0.1, -0.34), (x, -0.34)]) for x in (-0.36, -0.13, 0.1, 0.33)]
    for code in ("W6-2", "MR-WDP-7"):
        _add(code, "crossing_ahead", marks=_ink(_person(0, 0.1, 0.84), *stripes))
    for code in ("W6-3", "MR-WDP-3"):
        _add(code, "children", marks=_ink(_person(-0.17, 0.0, 0.86), _person(0.22, -0.1, 0.66)))
    _add("W6-7", "bicycle", marks=_ink(_bicycle()))
    _add("W8-23", "crossing_arrows", "rect", (0.75, 0.25), plate=True, marks=_ink(
        scale(shapely.union_all([_arrow([(0, 0), (x, 0)], 0.26, 0.75) for x in (-2.4, 2.4)]), 1 / 3, 1, origin=(0, 0))))
    # Diamonds of words.
    for code, *lines in (("W4-9", "LEFT", "LANE", "ENDS"), ("W5-7", "FLOODWAY"), ("W5-9", "DIP"), ("W5-11", "CREST"),
                         ("W5-14", "GATE"), ("W5-16", "GRID"), ("W5-18", "ROAD", "ENDS"), ("W5-19", "GRAVEL", "ROAD"),
                         ("W5-33", "SLOW", "POINT")):
        h = 0.26 if len(lines) > 1 else 0.32
        top = (len(lines) * h + (len(lines) - 1) * 0.08) / 2
        rows = []
        for k, t in enumerate(lines):
            y1 = top - k * (h + 0.08)
            half = 0.84 - max(abs(y1), abs(y1 - h))
            rows.append((-half, y1 - h, half, y1, t))
        _add(code, "_".join(lines).lower(), words=tuple(rows))
    # Plates of fixed words.
    for code, size, *lines in (("W8-14", (0.6, 0.4), "SCHOOL"), ("W8-16", (0.6, 0.4), "ONE", "LANE"),
                               ("W8-18", (0.75, 0.25), "AGED"), ("W8-22", (0.75, 0.5), "CROSSING", "AHEAD"),
                               ("W8-25", (0.75, 0.5), "REFUGE", "ISLAND"), ("W8-26", (0.75, 0.5), "ADDED", "LANE"),
                               ("W8-27", (0.9, 0.45), "PREPARE", "TO STOP"), ("W8-28", (0.75, 0.5), "CROSSING", "RAMP"),
                               ("W8-7", (0.75, 0.5), "WHEN", "WET"), ("W8-13", (0.75, 0.5), "PLAYGROUND")):
        _add(code, "_".join(lines).lower(), "rect", size, plate=True, words=_rows(lines))
    for side in "LR":
        arrow = _mirror(_ink(_arrow([(0.6, -0.62), (-0.7, -0.62)], 0.16, 0.36)), side)
        _add(f"W8-3({side})", f"on_side_road_{side}", "rect", (0.75, 0.5), plate=True, marks=arrow,
             words=((-0.8, 0.42, 0.8, 0.8, "ON SIDE"), (-0.6, -0.22, 0.6, 0.18, "ROAD")))


def _rows(lines: Sequence[str]) -> tuple:
    pitch = 1.64 / len(lines)
    return tuple((-0.86, 0.82 - (k + 0.88) * pitch, 0.86, 0.82 - (k + 0.12) * pitch, t) for k, t in enumerate(lines))


_catalogue()
_NAME = re.compile(r"[A-Z][A-Z0-9 '&/.-]{2,27}")
_NOT_NAMES = re.compile(r"PANEL|SIGN\b|\bNAME\b|STANDARD|MIW|MCW|NCV|CONTRACT|\bTAG\b|FLURO|FLUORO", re.IGNORECASE)


def _number(text: str, unit: str) -> int | None:
    m = re.search(r"(?<!\d)(\d{1,4})\s*" + unit, text, re.IGNORECASE) or re.fullmatch(r"\s*(\d{1,4})\s*", text)
    return int(m[1]) if m else None


def face_of(sign: Sign) -> Face | None:
    """The face of a recorded sign, or None for one that isn't drawn (module docstring)."""
    got = _FACES.get(sign.kind)
    if got is not None:
        return got
    text = str(sign.text or "")
    if sign.kind == "W8-2":
        v = _number(text, r"KM/?H")
        if v is None or not (15 <= v <= 105 and v % 5 == 0):
            return None
        return Face(f"advisory_{v}", "rect", (0.75, 0.5), True, words=((-0.6, -0.1, 0.6, 0.8, str(v)), (-0.5, -0.78, 0.5, -0.3, "km/h")))
    if sign.kind in ("W8-5", "W8-17-2", "W8-17-1"):
        km = sign.kind == "W8-17-1"
        v = _number(text, r"KM\b" if km else r"M\b")
        if v is None or not (1 <= v <= 300 if km else 20 <= v <= 990 and v % 10 == 0):
            return None
        said = f"{v} km" if km else f"{v} m"
        if sign.kind == "W8-5":
            return Face(f"distance_{v}", "rect", (0.75, 0.25), True, words=((-0.8, -0.66, 0.8, 0.66, said),))
        return Face(f"next_{said}", "rect", (0.75, 0.5), True, words=_rows(("NEXT", said)))
    if sign.kind in school_zones.KINDS:
        return _school_face(sign)
    if sign.kind == distance_signs.KIND:
        return _distance_face(text) if text else None
    if sign.kind == motorway_signs.KIND:
        size, draw = motorway_signs.layout(text)
        return Face(f"motorway:{text}", "rect", size, draw=draw)
    if sign.kind in town_names.KINDS:  # a town's or a creek's name, one line, black on white
        name = town_names.name_on(text)
        if name is None:
            return None
        w, h = sign.board or town_names.board(name, "large")
        size = "small" if h <= town_names.BOARD_M["small"] else "large"
        tall, wide = town_names.LETTER[size], 1.0 - 0.5 * h * town_names.LETTER[size] / w
        return Face(f"{size}_{name}", "rect", (w, h), ground=WHITE, words=((-wide, -tall, wide, tall, name),))
    if sign.kind.startswith(("MR-GS-3", "MR-GS-4")):
        name = " ".join(text.upper().split())
        if not _NAME.fullmatch(name) or _NOT_NAMES.search(name) or not 3 <= len(name) <= 24:
            return None
        return Face(f"name_{name}", "rect", (min(max(0.09 * len(name) + 0.12, 0.6), 1.8), 0.2), True,
                    words=((-0.94, -0.6, 0.94, 0.6, name),))
    return None


def _size(face: Face, sign: Sign) -> tuple[float, float]:
    """A board's width and height across its outline: a diamond's recorded size is its side, so its width is across."""
    w, h = face.size
    if sign.board and all(SIZE_M[0] <= v <= SIZE_M[1] for v in sign.board):
        w, h = sign.board
        if face.shape == "diamond":
            w = h = min(w, h)
    return (w * math.sqrt(2), h * math.sqrt(2)) if face.shape == "diamond" else (w, h)


def _outline(shape: str, w: float, h: float) -> np.ndarray:
    if shape == "octagon":
        return signs._octagon(w, h)
    if shape == "triangle":
        return signs._triangle(w, h)
    if shape == "diamond":
        return np.array([[0, -h / 2], [w / 2, 0], [0, h / 2], [-w / 2, 0]])
    return np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])


CELL_PX = 160  # a diamond's box, about 1.06 m
LINES_PX_M = 170  # a big board's
ATLAS_W = 1024
SCALE = 4


def _ring(cx: float, cy: float, r_m: float, size: tuple[float, float]) -> tuple:
    """A speed limit's red ring on a board of `size`, `r_m` its radius, and the box its number goes in."""
    rx, ry = 2 * r_m / size[0], 2 * r_m / size[1]
    ring = _oval(cx, cy, rx, ry).difference(_oval(cx, cy, 0.8 * rx, 0.8 * ry))
    return (ring, RED), (cx - 0.62 * rx, cy - 0.46 * ry, cx + 0.62 * rx, cy + 0.46 * ry)


def _school_face(sign: Sign) -> Face:
    """A school zone's sign (`core.school_zones`): the limit in its ring with the hours, the end of the zone, or the usual
    limit's own sign after it."""
    size, value = sign.board, sign.value
    if sign.kind == school_zones.LIMIT:
        ring, box = _ring(0.0, 0.0, 0.26, size)
        return Face(f"limit_{value}", "rect", size, ground=WHITE, marks=(ring,), words=((*box, str(value)),))
    if sign.kind == school_zones.END and value is None:
        return Face("school_end", "rect", size, ground=YELLOW_GREEN, words=_rows(("END SCHOOL", "ZONE")))
    band = ((shapely.box(-0.94, 0.36, 0.94, 0.40), BLACK), (shapely.box(-0.93, 0.40, 0.93, 0.93), YELLOW_GREEN))
    if sign.kind == school_zones.END:
        ring, box = _ring(0.0, -0.28, 0.24 * size[0], size)
        return Face(f"school_end_{value}", "rect", size, ground=WHITE, marks=(*band, ring),
                    words=((-0.82, 0.45, 0.82, 0.88, "END SCHOOL ZONE"), (*box, str(value))))
    hours = [*str(sign.text).split("|"), "SCHOOL", "DAYS"]
    ring, box = _ring(-0.43, -0.28, 0.22 * size[0], size)
    tall = 1.1 / len(hours)
    lines = tuple((x, 0.27 - (k + 0.9) * tall, 0.93 - x, 0.27 - (k + 0.1) * tall, t) for k, t in enumerate(hours)
                  for x in (0.2 if t == "DAYS" else 0.07,))
    return Face(f"school_{value}_{sign.text}", "rect", size, ground=WHITE, marks=(*band, ring),
                words=((-0.82, 0.45, 0.82, 0.88, "SCHOOL ZONE"), (*box, str(value)), *lines))


def _distance_face(text: str) -> Face:
    """The towns ahead and how far they are (`core.distance_signs`), from its text."""
    (w, h), put = distance_signs.layout(text)
    return Face(f"distances_{text}", "rect", (w, h), ground=GREEN, edge=WHITE,
                lines=tuple((2 * x / w - 1, 1 - 2 * y / h, t, end, WHITE if colour == "white" else YELLOW)
                            for x, y, t, end, colour in put))


def atlas(faces: Sequence[tuple[Face, tuple[float, float]]]) -> signals.Atlas:
    """The texture of `faces` with the plain galvanised steel and back: a row of cells after another, drawn SCALE times
    larger and reduced. A face used at two sizes is drawn once."""
    want = {}
    for f, size in faces:
        want.setdefault(f.key, (f, size))
    boxes, x, y, row = {"galv": (0, 0, 32, 32), "back": (32, 0, 32, 32)}, 64, 0, 32
    for key, (f, (w, h)) in sorted(want.items(), key=lambda t: (-_px(t[1][0], t[1][1])[1], t[0])):
        pw, ph = _px(f, (w, h))
        if x + pw > ATLAS_W:
            x, y, row = 0, y + row, 0
        boxes[key] = (x, y, pw, ph)
        x, row = x + pw, max(row, ph)
    height = 2 ** math.ceil(math.log2(max(y + row, 64)))
    img = Image.new("RGB", (ATLAS_W, height), (40, 40, 40))
    for name, colour in (("galv", (156, 160, 158)), ("back", signs.BACK_GREY)):
        bx, by, bw, bh = boxes[name]
        img.paste(colour, (bx, by, bx + bw, by + bh))
    stock = signs.atlas()
    for key, (f, size) in want.items():
        bx, by, bw, bh = boxes[key]
        img.paste(_draw_face(f, bw, bh, stock), (bx, by))
    cells = {k: (a / ATLAS_W, b / height, (a + w) / ATLAS_W, (b + h) / height) for k, (a, b, w, h) in boxes.items()}
    return signals.Atlas(img, cells, {})


def _px(face: Face, size) -> tuple[int, int]:
    w, h = size
    if face.lines:  # read from far off, and big: as sharp as its cell has room for
        return int(round(w * min(LINES_PX_M, ATLAS_W / 2 / w))), int(round(h * min(LINES_PX_M, ATLAS_W / 2 / w)))
    if face.draw is not None:
        return int(round(w * motorway_signs.PX_M)), int(round(h * motorway_signs.PX_M))
    k = CELL_PX / max(w, h) if face.shape != "rect" else CELL_PX / 0.9 / max(1.0, max(w, h) / 1.6)
    return max(int(round(w * k)), 16), max(int(round(h * k)), 16)


def _draw_face(f: Face, w: int, h: int, stock: signals.Atlas) -> Image.Image:
    W, H = w * SCALE, h * SCALE
    if f.key in ("stop", "give_way"):  # `core.signs`' own
        u0, v0, u1, v1 = stock.cells[f.key]
        a, b = stock.image.size
        return stock.image.crop((round(u0 * a), round(v0 * b), round(u1 * a), round(v1 * b))).resize(
            (w, h), Image.Resampling.LANCZOS)
    if f.draw is not None:
        return f.draw(W, H).resize((w, h), Image.Resampling.LANCZOS)
    img = Image.new("RGB", (W, H), f.ground)
    d = ImageDraw.Draw(img)

    def px(pts):
        return [((x + 1) / 2 * W, (1 - y) / 2 * H) for x, y in pts]

    def paint(g, colour):
        for part in getattr(g, "geoms", [g]):
            if part.is_empty or part.geom_type != "Polygon":
                continue
            if part.interiors:  # a ring: cut out by a mask, so what's under shows through
                mask = Image.new("1", (W, H))
                m = ImageDraw.Draw(mask)
                m.polygon(px(part.exterior.coords), fill=1)
                for hole in part.interiors:
                    m.polygon(px(hole.coords), fill=0)
                img.paste(colour, (0, 0, W, H), mask)
            else:
                d.polygon(px(part.exterior.coords), fill=colour)

    if f.key == "roundabout":  # a red-edged triangle, white, with the arrows
        tri = np.array([(-1, 1), (0, -1), (1, 1)], float)
        mid = np.array([0.0, 1 / 3])
        paint(shapely.Polygon(mid + (tri - mid) * 0.70), WHITE)
        ring = scale(_roundabout(0.30, 0.14), 0.8, 0.8 * W / H, origin=(0, 0))
        paint(translate(ring, 0, 0.36), BLACK)
        return img.resize((w, h), Image.Resampling.LANCZOS)
    line = 0.03  # the black line just inside the edge
    if f.shape == "diamond":
        for r, colour in ((0.95, BLACK), (0.90, f.ground)):
            d.polygon(px([(0, r), (r, 0), (0, -r), (-r, 0)]), fill=colour)
    else:
        t = (distance_signs.BORDER * distance_signs.LETTER_M / f.size[1] if f.lines else line) * min(W, H)
        d.rectangle([t, t, W - 1 - t, H - 1 - t], fill=f.edge)
        d.rectangle([2 * t, 2 * t, W - 1 - 2 * t, H - 1 - 2 * t], fill=f.ground)
    for g, colour in f.marks:
        paint(g, colour)
    for x, y, text, end, colour in f.lines:
        (at, foot), = px([(x, y)])
        g = distance_signs.font(H * distance_signs.LETTER_M / f.size[1])
        d.text((at, foot), text, fill=colour, font=g, anchor="ls" if end == "l" else "rs")
    placed = [(*px([(x0, y1), (x1, y0)]), text) for x0, y0, x1, y1, text in f.words]
    fonts = [lettering.fit(d, text, c - a, e - b) for (a, b), (c, e), text in placed]
    small = min((g.size for g in fonts), default=0)
    for ((a, b), (c, e), text), g in zip(placed, fonts):  # lines in one size, but for one meant to be larger
        g = g if g.size > 1.6 * small else lettering.font(small)
        x0, y0, x1, y1 = d.textbbox((0, 0), text, font=g)
        d.text(((a + c) / 2 - (x0 + x1) / 2, (b + e) / 2 - (y0 + y1) / 2), text, fill=BLACK, font=g)
    return img.resize((w, h), Image.Resampling.LANCZOS)


# =====================================================================================================================
# Which signs, and where
# =====================================================================================================================

def without_replaced(doc: dict, complete: shapely.Geometry | None) -> dict:
    """`core.signs`' signs (signs.json) without the kinds the authority's list replaces, inside the area where it's
    complete."""
    if complete is None:
        return doc
    return {**doc, "signs": [r for r in doc.get("signs") or [] if r["kind"] not in REPLACED or not
                             shapely.contains_xy(complete, *r["xy"][:2])]}


def without_doubled(doc: dict, boards: Sequence[Board], heading) -> dict:
    """`core.signs`' signs without the turn bans, stop and give way signs that one of the authority's own signs (`boards`) already shows the same
    traffic. For where its list isn't complete, so that OSM's others stay."""
    real = []
    for b in boards:
        q = b.placed
        kind = BANS.get(q.sign.kind) or YIELDS.get(q.sign.kind)
        if kind is None:
            continue
        same = frozenset(YIELDS.values()) if kind in YIELDS.values() else frozenset({kind})  # a stop for a give way too
        if q.sign.faces is not None:  # a compass bearing, towards the traffic it's for
            travel = np.radians(270.0 - q.sign.faces)
        elif b.junction is None:
            travel = float(heading[q.station]) + (0.0 if q.facing > 0 else np.pi)
        else:
            continue
        real.append((same, q.sign.xy, travel))

    def shown(r: dict) -> bool:
        return any(r["kind"] in same and np.hypot(r["xy"][0] - xy[0], r["xy"][1] - xy[1]) <= SAME_BAN_M
                   and np.cos(r["travel"] - travel) >= np.cos(np.radians(SAME_BAN_DEG)) for same, xy, travel in real)

    return {**doc, "signs": [r for r in doc.get("signs") or [] if r["kind"] not in REPLACED or not shown(r)]}


def sort_out(signs_: Sequence[Sign], s, xy, heading, sides: dict, others=(), oneway=None,
             no_yield=None, divided=None) -> tuple[list[Board], dict]:
    """The boards to put up from the authority's records, on the route and on its side roads (`sides`: junction id ->
    the side road's line, outwards from the route), and a count of those left out. `no_yield`: the stations on a highway,
    where a sign to give way is for a slip lane beside it that nothing here tells apart. `divided` as
    `posted_signs.match` takes it."""
    count = {"at_ends": 0, "not_drawn": 0, "not_drawn_by_kind": {}, "plates_alone": 0}
    mine = [r for r in signs_ if r.kind not in posted_signs.BOARD]
    route = shapely.LineString(np.asarray(xy, float)) if len(xy) > 1 else None
    best: dict[str, tuple[float, Placed, object, float]] = {}

    def offer(placed, line, junction, at):
        for q in placed:
            far = shapely.distance(line, shapely.Point(q.sign.xy))
            if q.sign.id not in best or far < best[q.sign.id][0]:
                best[q.sign.id] = (float(far), q, junction, at(q.station))

    if route is not None:
        near_other = shapely.STRtree(list(others)) if len(others) else None

        def routes(q):  # a sign to give way is the road's it's nearest: a slip lane beside the route has its own
            at = shapely.Point(q.sign.xy)
            if q.sign.kind in YIELDING and no_yield is not None and no_yield[q.station]:
                return False
            if q.sign.kind in AT_AN_END and q.sign.faces is None:
                return False  # a side road's or driveway's, often nearer the route's line than its own
            return (q.sign.kind not in YIELDING or near_other is None or not len(near_other.query(
                at, predicate="dwithin", distance=shapely.distance(route, at))))

        offer([q for q in posted_signs.match(mine, s, xy, heading, others, oneway=oneway,
                                                   divided=divided) if routes(q)], route, None,
              lambda i: 0.0)
    for jid, line in sides.items():
        line = np.asarray(line, float)
        long = cumulative(line)
        if long[-1] < 2.0:
            continue
        at = np.arange(0.0, min(long[-1], SIDE_REACH_M), 1.0)
        pts = np.column_stack([np.interp(at, long, line[:, k]) for k in (0, 1)])
        d = np.gradient(pts, axis=0)
        near = shapely.LineString(pts)
        faced = [r for r in mine if r.faces is not None]  # on a side road only one that says which way it faces
        offer(posted_signs.match(faced, at, pts, np.arctan2(d[:, 1], d[:, 0])), near, jid, lambda i, at=at: float(at[i]))
    groups: dict[tuple, list] = {}
    for _, q, junction, d_m in best.values():
        if junction is None and min(s[q.station] - s[0], s[-1] - s[q.station]) < posted_signs.END_CLEAR_M:
            count["at_ends"] += 1  # the grid and the start and finish gates stand there
            continue
        key = (q.sign.post or q.sign.id, junction, q.side, q.facing)
        groups.setdefault(key, []).append((q, d_m))
    out = []
    for (_, junction, *_), members in groups.items():
        members.sort(key=lambda t: t[0].sign.id)
        faces = []
        for q, _ in members:
            f = face_of(q.sign)
            if f is None:
                count["not_drawn"] += 1
                count["not_drawn_by_kind"][q.sign.kind] = count["not_drawn_by_kind"].get(q.sign.kind, 0) + 1
            elif f.key not in {g.key for g, _ in faces}:
                faces.append((f, _size(f, q.sign)))
        if faces and all(f.plate for f, _ in faces):
            count["plates_alone"] += len(faces)
            continue
        if faces:
            faces.sort(key=lambda t: t[0].plate)
            out.append(Board(members[0][0], faces, junction, members[0][1]))
    out.sort(key=lambda b: (str(b.junction or ""), b.placed.station, b.placed.side, b.placed.facing, b.placed.sign.id))
    return out, count


# =====================================================================================================================
# Putting them up
# =====================================================================================================================

def named(placed: Sequence[Placed]) -> list[Board]:
    """The boards of the signs no authority lists: those with a town's name, those with the towns ahead and those at
    school zones (`core.town_names.plan`, `core.distance_signs.plan`, `core.school_zones.plan`)."""
    return [Board(q, [(face_of(q.sign), q.sign.board)]) for q in placed]


def build(boards: Sequence[Board], road: signals._Road, frame: LocalFrame, *, mouths: dict | None = None,
          keep_out: Sequence = (), blocked: dict | None = None, posts: Sequence[tuple[float, float, float]] = (),
          speed: Sequence[tuple[int, str]] = (), standing: Sequence[tuple[float, float]] = (),
          height: Callable | None = None, paved: shapely.Geometry | None = None) -> Built:
    """The boards as meshes in AC axes, their texture, a summary and a record of each. `mouths`: the side roads'
    (`core.junctions.Mouth`) by junction id; `keep_out`, `blocked`, `posts`, `height` and `paved` as `core.signs.build`
    takes them; `speed`: (station, side) of the speed signs, and `standing`: (e, n) of other signs' own posts, which these
    keep APART_M from."""
    stats = {"posts": 0, "boards": 0, "by_face": {}, "left_out": 0}
    records: list = []
    if not boards:
        return Built([], None, stats, records)
    tex = atlas([f for b in boards for f in b.faces])
    b = signals._Builder(tex, (MATERIAL, RETRO_MATERIAL))
    registry = signs._Posts(posts)
    keep = signs._prepared(keep_out)
    shapely.prepare(paved)
    half_max = np.maximum(road.half["L"], road.half["R"])
    tree = cKDTree(road.xy)
    taken = [(road.s[i], side) for i, side in speed]
    others = np.asarray(standing, float).reshape(-1, 2)
    second = []  # a wide board's other post: e, n, the ground's height, its top
    for q in boards:
        got = _on_route(q, road, registry, blocked, taken, others, height) if q.junction is None else _on_side(
            q, (mouths or {}).get(q.junction), registry, keep, tree, half_max, height, paved)
        if got is None:
            stats["left_out"] += 1
            records.append(_record(q) | {"left_out": "no_clear_place"})
            continue
        p, bottom, facing = got
        away = np.zeros(2)
        if q.placed.sign.kind in WIDE and q.junction is None and p.own and len(p.signs) == 1:
            by = [road.xy[i] for i, side in speed if side == q.placed.side]
            by += [xy for xy in others if (xy - road.xy[q.placed.station]) @ _outward(q, road) > 0]
            if q.placed.sign.kind in town_names.KINDS and any(np.hypot(*(xy - ref)) < BY_SPEED_M for xy in by for ref in (road.xy[q.placed.station], (p.e, p.n))):
                bottom = max(bottom, OVER_SPEED_M)
                p.signs[0] = (bottom, bottom + q.height, p.signs[0][2])
            widest = max(w for _, (w, _) in q.faces)
            if widest > WIDE_M:
                away = _outward(q, road) * 0.3 * widest
                second.append((p.e + 2 * away[0], p.n + 2 * away[1], p.h, bottom + q.height))
        top = bottom + q.height
        for f, (w, h) in q.faces:
            _plate(b, p, top - h, f, w, h, facing, away)
            top -= h + GAP_M
            stats["boards"] += 1
            stats["by_face"][f.key] = stats["by_face"].get(f.key, 0) + 1
        records.append(_record(q) | {"e": round(p.e, 2), "n": round(p.n, 2)})
    for p in registry.posts:
        if p.own and p.signs:
            b.prism(p.e, p.n, p.h - 0.3, p.h + max(t for _, t, _ in p.signs) + 0.02, signs.POST_D)
            b.collider(p.e, p.n, p.h - signals.COLLIDER_BELOW_M, p.h + signals.COLLIDER_TOP_M, signals.COLLIDER_W)
            stats["posts"] += 1
    for e, n, h, top in second:
        b.prism(e, n, h - 0.8, h + top + 0.02, signs.POST_D)
        b.collider(e, n, h - signals.COLLIDER_BELOW_M, h + signals.COLLIDER_TOP_M, signals.COLLIDER_W)
        stats["posts"] += 1
    meshes = b.meshes(frame, prefix=MESH_PREFIX)
    return Built(meshes, tex if meshes else None, stats, records)


def _outward(q: Board, road) -> np.ndarray:
    return road.left(q.placed.station) * (1.0 if q.placed.side == "L" else -1.0)


def _record(q: Board) -> dict:
    return {"id": q.placed.sign.id, "station": q.placed.station, "side": q.placed.side, "facing": q.placed.facing,
            "faces": [f.key for f, _ in q.faces]} | ({"junction": q.junction} if q.junction is not None else {})


def _on_route(q: Board, road, registry, blocked, taken, others, height=None):
    """A place on the route's verge at the board's station, or the nearest clear one within `signs.MAX_SHIFT_M`
    (WIDE_SHIFT_M for a wide one), upstream first: (post, the boards' bottom, the way they face)."""
    i0, side, motorway = q.placed.station, q.placed.side, q.placed.sign.kind == motorway_signs.KIND
    step = float(road.s[1] - road.s[0]) if len(road.s) > 1 else 1.0
    for k in range(int((WIDE_SHIFT_M if q.placed.sign.kind in WIDE else signs.MAX_SHIFT_M) / step) + 1):
        for i in dict.fromkeys((i0 - k * q.placed.facing, i0 + k * q.placed.facing)):
            if not 0 <= i < len(road.s) or (blocked is not None and blocked[side][i]):
                continue
            if any(sd == side and abs(at - road.s[i]) < APART_M for at, sd in taken):
                continue
            e, n, h = road.place(i, side, motorway_signs.OFFSET_M if motorway else signs.SIGN_OFFSET_M)
            if motorway and height is not None:
                h = float(height(np.array([e]), np.array([n]))[0])
            if len(others) and np.hypot(*(others - (e, n)).T).min() < APART_M:
                continue
            facing = -road.tangent(i) * q.placed.facing
            got = registry.mount(e, n, h, q.height, facing, top=motorway_signs.TOP_M if motorway else POST_TOP_M)
            if got is not None:
                return got[0], got[1], facing
    return None


def _on_side(q: Board, mouth, registry, keep, tree, half_max, height, paved=None):
    if mouth is None:
        return None
    got = signs._beside(np.asarray(mouth.line, float), q.d_m, mouth.half_m, 1.0 if q.placed.side == "L" else -1.0,
                        q.height, [-q.placed.facing], registry, keep, tree, half_max, height, top=POST_TOP_M,
                        paved=paved)
    if got is None:
        return None
    p, bottom, outward = got
    return p, bottom, outward * -q.placed.facing


def _plate(b: signals._Builder, p, bottom: float, f: Face, w: float, h: float, facing, away=(0.0, 0.0)) -> None:
    """A board on its post, as `signs._draw_sign` draws one; its middle `away` from the post, where it has two."""
    n = np.array([*signs._unit(facing), 0.0])
    r, up = signals._right(facing), np.array([0.0, 0.0, 1.0])
    post_r = (signs.POST_D if p.own else max(signals.POST_D, signals.MAST_D)) / 2
    c = np.array([p.e + away[0], p.n + away[1], p.h + bottom + h / 2]) + n * (post_r + 0.01 + signs.PLATE_M / 2)
    shape = _outline(f.shape, w, h)
    b.polygon(c + n * signs.PLATE_M / 2, r, up, shape, n, f.key, RETRO_MATERIAL)
    b.polygon(c - n * signs.PLATE_M / 2, -r, up, shape * np.array([-1.0, 1.0]), -n, "back", MATERIAL)
    for back in (np.array([*away, 0.0]), -np.array([*away, 0.0])) if np.any(away) else (np.zeros(3),):  # to each post
        b.beam(np.array([p.e + away[0], p.n + away[1], c[2]]) + back, c + back - n * signs.PLATE_M, 0.03, cell="galv")
