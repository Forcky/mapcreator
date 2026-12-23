"""A race track's pit lane: its ground, wall, speed limit boards, pit boxes and the AI's way through it.

**Where it is.** The venue's `pit_lane` ways in driving order (the facts' `ways`, else OSM's of that role), from where
they leave the circuit to where they join it again. A car drives the *drive line*: the ways themselves, or, beside a
mapped `pit_wall`, the fast lane's middle, close to the wall. Motorsport Australia's circuit race regulations put the
fast lane next to the signalling wall and the working lane beside it.

**How wide.** The fast lane, the entry and the exit are FAST_M wide. The working lane is what's mapped: OSM's paved
areas touching the lane, or the ground between the facts' `pit_wall` and `pit_lane_outer_edge`. With neither it's what
makes the whole lane LANE_M, on the side away from the track, along the middle of the lane (an estimate).

**What the game needs.** The ground between the two speed limit lines is PITLANE (IS_PITLANE=1), which switches on the
game's limiter; entry and exit are ROAD. `AC_PIT_<k>` are parked cars in the working lane, one per car that can race.
`ai/pit_lane.ai` runs from the racing line before the entry, down the drive line and back on to the racing line past
the exit, as people record it in the game (assettocorsamods.net, "how can i make AI path?"). In game a full field
came in, stopped in its boxes and raced on (docs/race-tracks.md).

The pits work in the real direction only: a reversed layout gets nothing from here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
import shapely.ops
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from mapcreator.core import ai_line
from mapcreator.core.buildings import _Builder
from mapcreator.core.layout import SPAWN_HEIGHT_M
from mapcreator.core.race import Built, Context, Patch, Venue
from mapcreator.core.scene import Dummy, Material

ITEM = "pit_lane"
KEY = "PITLANE"

FAST_M = 4.5  # the fast lane, entry and exit: FIM's Standards for Circuits 2024 give a fast lane 3.5 to 5 m
LANE_M = 12.0  # fast and working lanes together, at least: FIA Appendix O 2025, 7.9, and FIM 2024, 8.1
WALL_GAP_M = 0.5  # from the wall to the fast lane
JOIN_M = 2.0  # gaps up to twice this wide between the lane, its paved areas and the track are paved too
WORK_MIN_M = 2.4  # a working lane narrower than this takes no car
WORK_RADIUS_M = 60.0  # no boxes where the lane bends tighter than this: a parked car would stand across the way
WORK_REACH_M = 25.0  # as far out from the fast lane as a working lane is looked for
RULE_FROM, RULE_TO = 0.3, 0.8  # the working lane's stretch of the whole lane, with nothing mapped (estimate)
LIMIT_OUT_M = 10.0  # from the working lane's ends to the speed limit lines (estimate)
LIMIT_LINE_M = 0.3  # the limit lines' width, an estimate: in game a line 0.1 m wide breaks up from 20 m away
LIMIT_KMH = 40  # Motorsport Australia Circuit Race Standing Regulations 2025, 5.10.1
PIECE_MIN_M2 = 3.0  # scraps of ground smaller than this are left to the terrain
SMOOTH_M = 8.0  # the lane's heights are the ground's along it, smoothed this much
BLEND_M = 8.0  # and meet the track's edge height over this distance from it

BOX_MAX = 26
BOX_APART_M = 7.0  # between two boxes' middles, at least; further where there's room
BOX_WIDE_M = 12.0  # as far apart as they're spread: a car pulls out past the one in front
BOX_END_M = 4.0  # from the last box's middle, nearest the entry, to the working lane's start
BOX_AHEAD_M = 12.0  # from the first box's middle to the working lane's end: room to pull out on to the fast lane
CAR_HALF_M = 1.0
ROW_OUT_M = 0.1  # with two rows of boxes: from a parked car's side to the fast lane, and to the working lane's outer edge
ROWS_MIN_M = 2.2  # between the two rows' middles, at least
ROWS_APART_M = 2.6  # and where there's room
BOX_OUT_M = 0.6  # from the parked car's side to the working lane's outer edge, at least

WALL_M = 1.0  # high (FIM 2024, 8.2: 1 m over the platform); its real height isn't known
WALL_THICK_M = 0.25
WALL_SINK_M = 0.3

LEAD_M = 200.0  # of racing line before the entry and past the exit in pit_lane.ai
LEAVE_M = 25.0  # the AI starts to turn off this far before the lane's first point
ON_LANE_M = 15.0  # and is on the drive line this far down it; the same before the exit
REJOIN_M = 70.0  # back on the racing line this far past the exit: both tracks' rules keep a car to its side for ~75 m
AI_SMOOTH_M = 5.0

BOARD_M, BOARD_BOTTOM_M, POST_M = 0.6, 1.2, 0.08
BOARD_OUT_M = 0.7  # from the lane's edge to the board's middle
CONCRETE = "pit_concrete"
WALLS = "pit_wall"
BOARDS = "pit_boards"
ASPHALT = "pit_asphalt"  # the road's seal with no lines on it
PROPERTIES = {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.05, "ksSpecularEXP": 20.0}


class Line:
    """A line's points a metre or so apart, and places beside it as (metres along, metres to its left)."""

    def __init__(self, xy: np.ndarray, step: float = 1.0):
        xy = np.asarray(xy, dtype=float)[:, :2]
        ring = shapely.LineString(xy)
        self.t = np.linspace(0.0, ring.length, max(int(round(ring.length / step)), 1) + 1)
        self.xy = shapely.get_coordinates(shapely.line_interpolate_point(ring, self.t))
        self.geom = shapely.LineString(self.xy)
        d = np.gradient(self.xy, axis=0)
        self.way = d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        self.left = np.column_stack([-self.way[:, 1], self.way[:, 0]])

    @property
    def length(self) -> float:
        return float(self.t[-1])

    def locate(self, e, n) -> tuple[np.ndarray, np.ndarray]:
        p = np.column_stack([np.ravel(e), np.ravel(n)]).astype(float)
        t = shapely.line_locate_point(self.geom, shapely.points(p))
        away = p - self.at(t)
        i = np.clip(np.rint(t / max(self.length, 1e-9) * (len(self.t) - 1)).astype(int), 0, len(self.t) - 1)
        return t, np.copysign(np.hypot(*away.T), (away * self.left[i]).sum(axis=1))

    def at(self, t) -> np.ndarray:
        return np.column_stack([np.interp(t, self.t, self.xy[:, k]) for k in (0, 1)])

    def normal(self, t) -> np.ndarray:
        v = np.column_stack([np.interp(t, self.t, self.left[:, k]) for k in (0, 1)])
        return v / np.hypot(*v.T)[:, None]

    def part(self, a: float, b: float) -> shapely.LineString:
        return shapely.ops.substring(self.geom, max(a, 0.0), min(b, self.length))


@dataclass
class Lane:
    drive: Line
    side: float  # the working lane's side of the drive line: +1 left, -1 right
    outline: shapely.Geometry  # all of its ground
    apron: shapely.Geometry | None  # the concrete part, where it's mapped
    work: tuple[float, float]  # the working lane, metres along the drive line
    limits: tuple[float, float]  # the speed limit lines
    wall: np.ndarray | None
    estimated: list[str] = field(default_factory=list)


def _xy(fact) -> np.ndarray | None:
    return None if fact is None else np.asarray(fact["xy"], dtype=float)


def _ways(venue: Venue) -> list[np.ndarray]:
    ids = (venue.facts.get("pit_lane") or {}).get("ways")
    if ids:
        by_id = {w["id"]: np.asarray(w["xy"], dtype=float) for w in venue.ways}
        return [by_id[i] for i in ids if i in by_id]
    return [np.asarray(w["xy"], dtype=float) for w in venue.role("pit_lane") if w["tags"].get("area") != "yes"]


def _chain(ways: list[np.ndarray], ctx: Context) -> np.ndarray | None:
    """The ways end to end, turned the way the circuit runs beside them. None where they don't meet."""
    if not ways:
        return None
    line = ways[0]
    for w in ways[1:]:
        ends = [(np.hypot(*(a[-1] - b[0])), a, b) for a in (line, line[::-1]) for b in (w, w[::-1])]
        gap, a, b = min(ends, key=lambda x: x[0])
        if gap > 1.0:
            return None
        line = np.vstack([a, b[1:]])
    found = Line(line)
    route = Line(ctx.xy)
    i = np.linspace(0, len(found.t) - 1, 15).astype(int)
    at, _ = route.locate(*found.xy[i].T)
    along = (route.way[np.clip(at.astype(int), 0, len(route.t) - 1)] * found.way[i]).sum(axis=1)
    return line if along.sum() >= 0 else line[::-1]


def _paved(venue: Venue, line: shapely.LineString) -> shapely.Geometry:
    """OSM's sealed areas that are part of the pit lane: named for it, and touching it."""
    out = []
    for w in venue.ways:
        xy, tags = np.asarray(w["xy"], dtype=float), w["tags"]
        if tags.get("area") == "yes" and len(xy) > 3 and "pit" in tags.get("name", "").lower():
            poly = shapely.make_valid(shapely.Polygon(xy))
            if poly.distance(line) < 2 * JOIN_M + FAST_M:
                out.append(poly)
    return shapely.unary_union(out)


def lane(venue: Venue, ctx: Context) -> Lane | None:
    """The venue's pit lane, or None where none is mapped from one end to the other."""
    chain = _chain(_ways(venue), ctx)
    if chain is None:
        return None
    drive, estimated = Line(chain), []
    route = Line(ctx.xy)
    middle = np.linspace(0.3, 0.7, 9) * drive.length
    nearest = shapely.get_coordinates(shapely.line_interpolate_point(
        route.geom, route.locate(*drive.at(middle).T)[0]))
    side = -1.0 if np.median(((nearest - drive.at(middle)) * drive.normal(middle)).sum(axis=1)) > 0 else 1.0

    wall, outer = _xy(venue.facts.get("pit_wall")), _xy(venue.facts.get("pit_lane_outer_edge"))
    if wall is not None:
        # Close by the wall, eased on to and off the ways at its ends.
        at, off = drive.locate(*Line(wall).xy.T)
        order = np.argsort(at)
        target = np.interp(drive.t, at[order], off[order]) + side * (WALL_GAP_M + FAST_M / 2)
        by_wall = (drive.t >= at.min()) & (drive.t <= at.max())
        shift = gaussian_filter1d(np.where(by_wall, target, 0.0), SMOOTH_M, mode="nearest")
        ends = np.clip(np.minimum(drive.t, drive.length - drive.t) / ON_LANE_M, 0.0, 1.0)
        drive = Line(drive.xy + drive.left * (shift * ends)[:, None])
    parts = [drive.geom.buffer(FAST_M / 2, cap_style="flat")]
    apron = _paved(venue, drive.geom)
    if not apron.is_empty:
        parts.append(apron)
    if wall is not None and outer is not None:
        w, o = Line(wall), Line(outer)
        o_xy = o.xy if (o.way.mean(axis=0) @ w.way.mean(axis=0)) >= 0 else o.xy[::-1]
        parts.append(shapely.make_valid(shapely.Polygon(np.vstack([w.xy, o_xy[::-1]]))))
    if len(parts) == 1:
        a, b = RULE_FROM * drive.length, RULE_TO * drive.length
        strip = drive.part(a, b).buffer(side * (LANE_M - FAST_M / 2), single_sided=True)
        parts.append(strip)
        estimated.append("working_lane")
    tarmac = ctx.road if ctx.road is not None else ctx.tarmac
    near = shapely.unary_union(parts)
    closed = shapely.union(near, tarmac.intersection(near.buffer(20.0))).buffer(JOIN_M).buffer(-JOIN_M)
    built = [shapely.Polygon(b["xy"]).buffer(0) for b in venue.buildings if len(b["xy"]) > 3]
    outline = shapely.union(near, closed.intersection(near.buffer(2 * JOIN_M))).difference(tarmac)

    # The working lane: where the paved ground beside the fast lane is wide enough for a parked car.
    width = _work_width(drive, side, outline.difference(shapely.unary_union(built)))
    heading = np.unwrap(np.arctan2(drive.way[:, 1], drive.way[:, 0]))
    bend = np.abs(gaussian_filter1d(np.gradient(heading, drive.t), 3.0))
    runs = _runs((width >= WORK_MIN_M) & (bend <= 1 / WORK_RADIUS_M))
    if not runs:
        return None
    a, b = max(runs, key=lambda r: r[1] - r[0])
    work = float(drive.t[a]), float(drive.t[b])
    limits = _xy(venue.facts.get("pit_limits"))
    if limits is not None:
        limits = tuple(sorted(float(x) for x in drive.locate(*limits.T)[0]))
    else:
        limits = max(work[0] - LIMIT_OUT_M, 0.0), min(work[1] + LIMIT_OUT_M, drive.length)
        estimated.append("limits")
    return Lane(drive, side, outline, None if apron.is_empty else apron, work, limits, wall, estimated)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Each run of True, as its first and last index."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def _work_width(drive: Line, side: float, ground: shapely.Geometry) -> np.ndarray:
    """At each point of the drive line: how far the paved ground runs on past the fast lane's outer side."""
    out = drive.left * side
    rays = shapely.linestrings(np.stack([drive.xy + out * (FAST_M / 2 - 0.05),
                                         drive.xy + out * (FAST_M / 2 + WORK_REACH_M)], axis=1))
    found = np.zeros(len(rays))
    for i, cut in enumerate(shapely.intersection(rays, ground)):
        for piece in shapely.get_parts(cut):
            if piece.length and piece.distance(shapely.Point(rays[i].coords[0])) < 0.1:
                found[i] = piece.length - 0.05
    return found


# -- the ground --------------------------------------------------------------------------------------------------------

def _heights(found: Lane, ctx: Context):
    """(e, n) -> metres: level across the lane at its smoothed height along, and the track's at the track's edge."""
    drive = found.drive
    along = np.asarray(ctx.ground(*drive.xy.T), dtype=float)
    good = np.isfinite(along)
    along = np.interp(drive.t, drive.t[good], along[good]) if good.any() else np.zeros(len(drive.t))
    along = gaussian_filter1d(along, SMOOTH_M, mode="nearest")
    route = Line(ctx.xy)
    s = ctx.s - ctx.s[0]
    scale = s[-1] / route.length

    def height(e, n):
        shape = np.shape(e)
        t, _ = drive.locate(e, n)
        level = np.interp(t, drive.t, along)
        at, off = route.locate(e, n)
        at = at * scale
        left = off >= 0
        half = np.where(left, np.interp(at, s, ctx.half_left), np.interp(at, s, ctx.half_right))
        fall = np.where(left, np.interp(at, s, ctx.slope_left), np.interp(at, s, ctx.slope_right))
        edge = np.interp(at, s, ctx.z) - fall * np.minimum(np.abs(off), half)
        w = np.clip((np.abs(off) - half) / BLEND_M, 0.0, 1.0)
        w = w * w * (3 - 2 * w)
        return (edge * (1 - w) + level * w).reshape(shape)

    return height


def patches(venue: Venue, ctx: Context) -> list[Patch]:
    found = lane(venue, ctx)
    if found is None:
        return []
    drive, (a, b), height = found.drive, found.limits, _heights(found, ctx)
    # Cut square across the lane at the limit lines; what's past them goes to the nearer end.
    band = drive.part(a, b).buffer(WORK_REACH_M + LANE_M, cap_style="flat")
    pieces = {"entry": [], "exit": []}
    for p in shapely.get_parts(found.outline.difference(band)):
        first = p.distance(drive.part(0.0, a)) <= p.distance(drive.part(b, drive.length))
        pieces["entry" if first else "exit"].append(p)
    inside = found.outline.intersection(band)
    concrete = found.apron if found.apron is not None else shapely.Polygon()
    ends = shapely.unary_union(pieces["entry"] + pieces["exit"])
    out = []
    for name, shape, key, material in (
            ("entry", shapely.unary_union(pieces["entry"]).difference(concrete), "ROAD", ASPHALT),
            ("lane", inside.difference(concrete), KEY, ASPHALT),
            ("apron", inside.intersection(concrete), KEY, CONCRETE),
            ("apron_end", ends.intersection(concrete), "ROAD", CONCRETE),
            ("exit", shapely.unary_union(pieces["exit"]).difference(concrete), "ROAD", ASPHALT)):
        polys = [p for p in shapely.get_parts(shape) if p.geom_type == "Polygon" and p.area > PIECE_MIN_M2]
        out += [Patch(f"pit_{name}" + (f"_{k}" if k else ""), p, height, key, material) for k, p in enumerate(polys)]
    return out


# -- the plan ----------------------------------------------------------------------------------------------------------

def boxes(found: Lane, ground: shapely.Geometry) -> list[dict]:
    """The pit boxes: parked cars nose first along the working lane, the first nearest the exit, as many as fit up to
    BOX_MAX and no further apart than BOX_WIDE_M. Where one row falls short of that and the working lane is wide enough
    for two cars side by side, a second row stands outside the first, each car beside a gap in it."""
    a, b = found.work[0] + BOX_END_M, found.work[1] - BOX_AHEAD_M
    if b < a:
        return []
    want = min(int((b - a) // BOX_APART_M) + 1, BOX_MAX)
    apart = min((b - a) / (want - 1), BOX_WIDE_M) if want > 1 else 0.0
    width = _work_width(found.drive, found.side, ground)

    def room(t):
        return float(width[np.abs(found.drive.t - t) <= 3.0].min())

    near = CAR_HALF_M + ROW_OUT_M  # from the fast lane's edge to the inner row's middle
    row = [(t, room(t)) for t in b - apart * np.arange(want)]
    row = [(t, r) for t, r in row if r >= WORK_MIN_M]
    outer = [(t, room(t)) for t in b - apart * (np.arange(want - 1) + 0.5)]
    outer = [(t, min(r - near, near + ROWS_APART_M)) for t, r in outer if r >= 2 * near + ROWS_MIN_M]
    outer = outer[:BOX_MAX - len(row)]
    # One row stands out by the edge, or against the fast lane's far side where the ground is wide: a car needn't cross
    # it all. The inner of two stands by the fast lane.
    spots = [(t, near if outer else max(min(r - CAR_HALF_M - BOX_OUT_M, 2 * CAR_HALF_M + BOX_OUT_M), CAR_HALF_M))
             for t, r in row] + outer
    out = []
    for t, off in sorted(spots, reverse=True):
        way = found.drive.normal([t])[0]
        e, n = found.drive.at([t])[0] + way * found.side * (FAST_M / 2 + off)
        out.append({"item": "box", "k": len(out), "at_m": round(float(t), 2), "e": round(float(e), 3),
                    "n": round(float(n), 3), "heading": round(math.atan2(-way[0], way[1]), 5)})
    return out


def plan(venue: Venue, ctx: Context) -> list[dict]:
    """The lane, its boxes, and the lines the road markings paint (`item` "line")."""
    found = lane(venue, ctx)
    if found is None:
        return []
    built = [shapely.Polygon(b["xy"]).buffer(0) for b in venue.buildings if len(b["xy"]) > 3]
    free = found.outline.difference(shapely.unary_union(built))
    drive, side = found.drive, found.side

    def rounded(xy):
        return np.round(np.asarray(xy, dtype=float), 3).tolist()

    records = [{"item": "lane", "xy": rounded(drive.xy), "side": "L" if side > 0 else "R", "fast_m": FAST_M,
                "work_m": [round(x, 1) for x in found.work], "limits_m": [round(x, 1) for x in found.limits],
                "limit_kmh": LIMIT_KMH, "joins_m": [round(ctx.station(*drive.xy[i])[0], 1) for i in (0, -1)],
                "outline": rounded(shapely.get_coordinates(max(shapely.get_parts(found.outline),
                                                               key=lambda p: p.area).exterior)),
                "estimated": found.estimated}]
    records += boxes(found, free)
    if found.wall is not None:
        records.append({"item": "wall", "xy": rounded(found.wall), "height_m": WALL_M, "estimated": ["height_m"]})
    # The limit lines cross all of the lane's ground, up to the pit wall where there is one.
    cross = free if found.wall is None else free.difference(shapely.LineString(found.wall).buffer(0.15))
    width, inner = _work_width(drive, side, cross), _work_width(drive, -side, cross)
    for kind, t in zip(("limit_start", "limit_end"), found.limits):
        i = int(np.abs(drive.t - t).argmin())
        p, out = drive.at([t])[0], drive.normal([t])[0] * side
        records.append({"item": "line", "kind": kind, "width_m": LIMIT_LINE_M,
                        "xy": rounded([p - out * (FAST_M / 2 + inner[i]), p + out * (FAST_M / 2 + width[i])])})
    t = np.arange(found.work[0], found.work[1], 2.0)
    records.append({"item": "line", "kind": "fast_lane", "width_m": 0.1,
                    "xy": rounded(drive.at(t) + drive.normal(t) * side * FAST_M / 2)})
    return records


# -- what stands beside it ---------------------------------------------------------------------------------------------

def _face(text: str, struck: bool) -> Image.Image:
    """A speed board's face: black on white in a red ring, or struck out in black for the limit's end."""
    from mapcreator.core import lettering

    px = 256
    im = Image.new("RGB", (px, px), (236, 236, 232))
    d = ImageDraw.Draw(im)
    if not struck:
        d.ellipse((8, 8, px - 8, px - 8), outline=(196, 26, 32), width=26)
    d.text((px / 2, px / 2), text, font=lettering.font(130), fill=(24, 24, 26), anchor="mm")
    if struck:
        d.line((20, px - 20, px - 20, 20), fill=(24, 24, 26), width=16)
    return im


def _textures() -> dict[str, Image.Image]:
    from mapcreator.core import facades, textures

    sheet = Image.new("RGB", (512, 512), (120, 122, 124))  # two faces over plain grey for the backs and posts
    sheet.paste(_face(str(LIMIT_KMH), False), (0, 0))
    sheet.paste(_face(str(LIMIT_KMH), True), (256, 0))
    return {ASPHALT: textures.asphalt(), CONCRETE: facades.plain((172, 170, 164), 61),
            WALLS: facades.plain((214, 213, 208), 67), BOARDS: sheet}


def materials() -> dict[str, Material]:
    return {m: Material(m, m, properties=dict(PROPERTIES)) for m in (ASPHALT, CONCRETE, WALLS, BOARDS)}


def _wall(xy: np.ndarray, ctx: Context) -> list:
    """An upright slab along `xy`, and the same as its collider."""
    line = Line(xy, 2.0)
    base = np.asarray(ctx.ground(*line.xy.T), dtype=float)
    good = np.isfinite(base)
    if not good.any():
        return []
    base = np.interp(line.t, line.t[good], base[good])
    parts = _Builder()
    half = WALL_THICK_M / 2

    def at(i, off, h):
        return ctx.frame.to_ac(*(line.xy[i] + line.left[i] * off), base[i] + h)

    def ac_dir(v, up=0.0):
        return np.array([v[0], up, -v[1]])

    for i in range(len(line.t) - 1):
        u = line.t[[i, i + 1]] / 4.0
        for sgn in (1.0, -1.0):
            parts.quad(at(i, sgn * half, -WALL_SINK_M), at(i + 1, sgn * half, -WALL_SINK_M),
                       at(i + 1, sgn * half, WALL_M), at(i, sgn * half, WALL_M), ac_dir(line.left[i] * sgn),
                       [(u[0], 0.3), (u[1], 0.3), (u[1], 0.0), (u[0], 0.0)])
        parts.quad(at(i, half, WALL_M), at(i + 1, half, WALL_M), at(i + 1, -half, WALL_M), at(i, -half, WALL_M),
                   np.array([0.0, 1.0, 0.0]), [(u[0], 0.0), (u[1], 0.0), (u[1], 0.06), (u[0], 0.06)])
    for i, sgn in ((0, -1.0), (len(line.t) - 1, 1.0)):
        parts.quad(at(i, half, -WALL_SINK_M), at(i, -half, -WALL_SINK_M), at(i, -half, WALL_M), at(i, half, WALL_M),
                   ac_dir(line.way[i] * sgn), [(0, 0.3), (0.06, 0.3), (0.06, 0), (0, 0)])
    return [parts.mesh("PIT_WALL", WALLS), parts.mesh("1WALL_PITWALL", WALLS, renderable=False)]


def _boards(record: dict, ctx: Context):
    """A speed board either side at the start of the limit, and at its end: seen by a car driving down the lane."""
    drive, side = Line(record["xy"]), 1.0 if record["side"] == "L" else -1.0
    parts, spots = _Builder(), []
    for t, u0 in zip(record["limits_m"], (0.0, 0.5)):
        way = drive.way[int(np.abs(drive.t - t).argmin())]
        left = np.array([-way[1], way[0]])
        # On the working lane's side, as the wall or the track is on the other; there only where this side is all sealed.
        for s in (side, -side):
            c = drive.at([t])[0] + left * s * (_reach(record, drive, t, s) + BOARD_OUT_M)
            h = float(ctx.ground(c[0], c[1]))
            if math.isfinite(h) and (ctx.tarmac is None or ctx.tarmac.distance(shapely.Point(c)) >= 0.4):
                break
        else:
            continue
        spots.append(c)

        def quad(across, back, z0, z1, uv, sgn=-1.0, c=c, h=h, left=left, way=way):
            e = [c + left * across + way * back, c - left * across + way * back]
            pts = [ctx.frame.to_ac(*e[0], h + z0), ctx.frame.to_ac(*e[1], h + z0), ctx.frame.to_ac(*e[1], h + z1),
                   ctx.frame.to_ac(*e[0], h + z1)]
            u, v, w, x = uv
            parts.quad(*pts, np.array([way[0] * sgn, 0.0, -way[1] * sgn]), [(u, x), (w, x), (w, v), (u, v)])

        grey = (0.1, 0.7, 0.3, 0.9)
        top = BOARD_BOTTOM_M + BOARD_M
        quad(BOARD_M / 2, 0.0, BOARD_BOTTOM_M, top, (u0, 0.0, u0 + 0.5, 0.5))
        quad(BOARD_M / 2, 0.02, BOARD_BOTTOM_M, top, grey, 1.0)
        for back, sgn in ((0.03, -1.0), (0.03 + POST_M, 1.0)):
            quad(POST_M / 2, back, -WALL_SINK_M, top - 0.05, grey, sgn)
        for sgn in (1.0, -1.0):
            e = [c + left * sgn * POST_M / 2 + way * k for k in (0.03, 0.03 + POST_M)]
            parts.quad(*(ctx.frame.to_ac(*e[k], h + z) for k, z in ((0, -WALL_SINK_M), (1, -WALL_SINK_M),
                                                                    (1, top - 0.05), (0, top - 0.05))),
                       np.array([left[0] * sgn, 0.0, -left[1] * sgn]), [(0.1, 0.9), (0.2, 0.9), (0.2, 0.7), (0.1, 0.7)])
    return parts, spots


def _reach(record: dict, drive: Line, t: float, side: float) -> float:
    """From the drive line to the edge of the lane's ground at `t`, on `side`."""
    p, out = drive.at([t])[0], drive.normal([t])[0] * side
    ray = shapely.LineString([p, p + out * (WORK_REACH_M + LANE_M)]).intersection(shapely.Polygon(record["outline"]))
    first = [g for g in shapely.get_parts(ray) if g.length and g.distance(shapely.Point(p)) < 0.5]
    return max([g.length for g in first], default=FAST_M / 2)


def build(records: list[dict], ctx: Context) -> Built:
    head = next((r for r in records if r["item"] == "lane"), None)
    if head is None:
        return Built()
    meshes = []
    for r in records:
        if r["item"] == "wall":
            meshes += _wall(np.asarray(r["xy"], dtype=float), ctx)
    parts, spots = _boards(head, ctx)
    if parts.count:
        meshes.append(parts.mesh("PIT_BOARDS", BOARDS))
    zone = shapely.unary_union([shapely.Polygon(head["outline"]).buffer(0),
                                *[shapely.Point(c).buffer(0.5) for c in spots]])
    return Built(meshes, materials(), _textures(), records, zone)


# -- one layout --------------------------------------------------------------------------------------------------------

def line_through(racing: ai_line.AiLine, drive_xy: np.ndarray, ctx: Context) -> ai_line.AiLine:
    """`ai/pit_lane.ai`: the racing line to the entry, the drive line, and the racing line again past the exit, with
    points as far apart as the racing line's."""
    e, n, _ = ctx.frame.from_ac(racing.pos)
    lap = np.column_stack([e, n])
    ring = Line(np.vstack([lap, lap[:1]]))
    drive = Line(drive_xy)
    a, b = ring.locate(*drive.xy[[0, -1]].T)[0]

    def race(d0, d1):
        return ring.at(np.arange(d0, d1, 1.0) % ring.length)

    before, after = race(a - LEAD_M, a - LEAVE_M), race(b + REJOIN_M, b + REJOIN_M + LEAD_M)
    on = drive.at(np.arange(ON_LANE_M, drive.length - ON_LANE_M, 1.0))

    def bridge(p, q):
        """From p's last point to q's first, leaving and arriving along them."""
        p0, p1 = p[-1], q[0]
        far = np.hypot(*(p1 - p0))
        u = np.linspace(0.0, 1.0, max(int(far), 2) + 1)[1:-1, None]
        v0, v1 = ((x[1] - x[0]) / np.hypot(*(x[1] - x[0])) * far for x in (p[-2:], q[:2]))
        return ((2 * u**3 - 3 * u**2 + 1) * p0 + (u**3 - 2 * u**2 + u) * v0 + (3 * u**2 - 2 * u**3) * p1
                + (u**3 - u**2) * v1)

    raw = Line(np.vstack([before, bridge(before, on), on, bridge(on, after), after]))
    # Smoothed, but for its ends, which lie on the racing line.
    smooth = gaussian_filter1d(raw.xy, AI_SMOOTH_M, axis=0, mode="nearest")
    hold = np.clip((np.minimum(raw.t, raw.length - raw.t) - 20.0) / 20.0, 0.0, 1.0)[:, None]
    fine = Line(raw.xy * (1 - hold) + smooth * hold)

    heading = np.unwrap(np.arctan2(fine.way[:, 1], fine.way[:, 0]))
    curvature = gaussian_filter1d(np.gradient(heading, fine.t), 2.0)
    h = np.asarray(ctx.ground(*fine.xy.T), dtype=float)
    good = np.isfinite(h)
    h = np.interp(fine.t, fine.t[good], h[good])
    grade = np.gradient(gaussian_filter1d(h, 2.0), fine.t)
    # The racing line's own speeds on the racing line, the limit in the lane, and braking down to it in between.
    first, last = float(raw.locate(*on[:1].T)[0][0]), float(raw.locate(*on[-1:].T)[0][0])
    own = np.interp(ring.locate(*fine.xy.T)[0], np.append(racing.length, racing.lap) * ring.length / racing.lap,
                    np.append(racing.extra[:, 0], racing.extra[0, 0]))
    slow = (fine.t >= first) & (fine.t <= last)
    v = np.where(slow, LIMIT_KMH / 3.6, own)
    v = np.minimum(v, ai_line.speed_profile(fine.t, curvature, grade))
    step = float(fine.t[1])
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * 0.6 * ai_line.BRAKE * step))
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * 4.0 * step))
    dv = np.gradient(v, fine.t)

    count = max(int(round(fine.length / ai_line.AI_POINT_SPACING_M)), 2)
    t = np.linspace(0.0, fine.length, count + 1)

    def of(x):
        return np.interp(t, fine.t, x)

    xy = fine.at(t)
    pos = ctx.frame.to_ac(xy[:, 0], xy[:, 1], of(h) + ai_line.LIFT_M)
    way = np.column_stack([fine.normal(t)[:, 1], -fine.normal(t)[:, 0]])
    fwd = np.column_stack([way[:, 0], of(grade), -way[:, 1]])
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    across = np.cross([0.0, 1.0, 0.0], fwd)
    normal = np.cross(fwd, across / np.linalg.norm(across, axis=1, keepdims=True))
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    extra = np.zeros((len(t), ai_line.EXTRA_FIELDS))
    extra[:, 0] = of(v)
    extra[:, 1] = np.where(of(dv) >= -0.01, np.clip(0.4 + 6 * of(dv), 0, 1), 0.0)
    extra[:, 2] = np.where(of(dv) < -0.01, np.clip(-4 * of(dv), 0, 1), 0.0)
    extra[:, 4] = of(ai_line.radius_of(curvature))
    k = np.clip(np.searchsorted(racing.length * ring.length / racing.lap, ring.locate(*xy.T)[0]) - 1, 0, None)
    in_lane = (t > first - ON_LANE_M) & (t < last + ON_LANE_M)
    for col in (5, 6):
        extra[:, col] = np.where(in_lane, FAST_M / 2, racing.extra[k, col])
    extra[:, 8] = np.sign(of(curvature))
    extra[:, 9:12] = normal
    extra[:, 12] = np.append(seg, seg[-1])
    extra[:, 13:16] = fwd
    extra[:, 17] = of(grade)
    return ai_line.AiLine(pos=pos, length=np.concatenate([[0.0], np.cumsum(seg)]), extra=extra)


def layout(ctx: Context, lay) -> Built:
    """The pit boxes and the AI's line through the lane, for a layout driven the real way round."""
    records = ctx.records.get(ITEM, [])
    head = next((r for r in records if r["item"] == "lane"), None)
    if head is None or lay.reverse:
        return Built()
    dummies = []
    for r in records:
        if r["item"] != "box":
            continue
        h = float(ctx.ground(r["e"], r["n"]))
        if not math.isfinite(h):
            continue
        p = ctx.frame.to_ac(r["e"], r["n"], h + SPAWN_HEIGHT_M)
        dummies.append(Dummy(f"AC_PIT_{len(dummies)}", [float(x) for x in p],
                             [math.cos(r["heading"]), 0.0, -math.sin(r["heading"])]))
    lines = {}
    if ctx.line is not None:
        lines["pit_lane.ai"] = line_through(ctx.line, np.asarray(head["xy"], dtype=float), ctx)
    return Built(dummies=dummies, ai_lines=lines)
