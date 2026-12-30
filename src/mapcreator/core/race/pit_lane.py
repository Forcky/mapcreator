"""A race track's pit lane: its ground, wall, speed limit boards, pit boxes and the AI's way through it.

**Where it is.** Along the venue's `pit_lane` ways (the facts' `ways`, else OSM's of that role but the old ones), from
where they leave the circuit to where they join it again (`through`). A car drives the *drive line*: the ways themselves, or, beside a
`pit_wall` (the facts', else the wall OSM maps between the lane and the track), the fast lane's middle, close to the wall. Motorsport Australia's circuit race regulations put the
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
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import shapely
import shapely.ops
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d

from mapcreator.core import ai_line
from mapcreator.core.along import Along
from mapcreator.core.buildings import _Builder
from mapcreator.core.in_parts import in_parts
from mapcreator.core.layout import SPAWN_HEIGHT_M
from mapcreator.core.race import OVERHEAD_M, Built, Context, Patch, Venue, layouts
from mapcreator.core.scene import Dummy, Material

ITEM = "pit_lane"
KEY = "PITLANE"

OLD = re.compile(r"\b(old|former|disused|closed)\b", re.IGNORECASE)
BIKES = re.compile(r"\b(motor ?cycles?|motor ?bikes?|bikes?)\b", re.IGNORECASE)
GAP_M = 1.0  # two ways' ends this near each other meet
MEETS_M = 5.0  # and a lane's end this near the circuit is on it: smoothing moves the circuit a metre or so off OSM's nodes
ANOTHERS_M = 60.0  # a lane with neither end this near the circuit is another one's: a kart track lies beside many a circuit
AS_LONG = 1.6  # the lap beside a lane is as long as the lane, to within this many times (estimate)
PIECES_MAX = 8  # in one way through the pits

FAST_M = 4.5  # the fast lane, entry and exit: FIM's Standards for Circuits 2024 give a fast lane 3.5 to 5 m
LANE_M = 12.0  # fast and working lanes together, at least: FIA Appendix O 2025, 7.9, and FIM 2024, 8.1
WALL_GAP_M = 0.5  # from the wall to the fast lane
JOIN_M = 2.0  # gaps up to twice this wide between the lane, its paved areas and the track are paved too
WORK_MIN_M = 2.4  # a working lane narrower than this takes no car
WORK_RADIUS_M = 60.0  # no boxes where the lane bends tighter than this: a parked car would stand across the way
WORK_REACH_M = 25.0  # as far out from the fast lane as a working lane is looked for
RULE_FROM, RULE_TO = 0.3, 0.8  # the working lane's stretch of the whole lane, with nothing mapped (estimate)
SHORT_END_M = 20.0  # but to this far from each end of a lane cut short (`_off_bridges`), whose cars come on to it from the track beside it
LIMIT_OUT_M = 10.0  # from the working lane's ends to the speed limit lines (estimate)
LIMIT_LINE_M = 0.3  # the limit lines' width, an estimate: in game a line 0.1 m wide breaks up from 20 m away
LIMIT_KMH = 40  # Motorsport Australia Circuit Race Standing Regulations 2025, 5.10.1
PIECE_MIN_M2 = 3.0  # scraps of ground smaller than this are left to the terrain
SMOOTH_M = 8.0  # the lane's heights are the ground's along it, smoothed this much
NOTCH_M, NOTCH_DEEP_M = 30.0, 0.6  # a dip no longer than this and at least this deep is a way under the lane, not the lane
CROSS_M = 20.0  # to the height of another layout's road that crosses it. Rockingham's infield road, made smooth where it
# climbs to the oval, lies 0.6 m under the way into the pits, which met it with a step.
GAP_DEEP_M = 2.0  # a dip this deep over a road that crosses the lane is a bridge the lane hasn't got (estimate)
GAP_NEAR_M, GAP_EDGE_M = 1.0, 0.3  # a road this near is under the dip, which begins where it's this deep
GAP_CLEAR_M = 15.0  # the lane stops this far short of such a dip: past the ends of the rails at the lap's own bridge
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

WALL_BESIDE_M = 60.0  # a mapped wall this long beside the lane, and this near it, may be the pit wall
WALL_REACH_M = 9.0
WALL_END_M = 25.0  # no nearer than this to either end of the lane, where cars come over from the track (`ON_LANE_M` and a bit)
WALL_M = 1.0  # high (FIM 2024, 8.2: 1 m over the platform); its real height isn't known
WALL_THICK_M = 0.25
WALL_SINK_M = 0.3

LEAD_M = 200.0  # of racing line before the entry and past the exit in pit_lane.ai
LEAVE_M = 25.0  # the AI starts to turn off this far before the lane's first point
ON_LANE_M = 15.0  # and is on the drive line this far down it; the same before the exit
REJOIN_M = 70.0  # back on the racing line this far past the exit: both tracks' rules keep a car to its side for ~75 m
WIDE_M = 1.5  # further off the racing line than the lane's own end by this, the way to or from it is redrawn (estimate)
AI_SMOOTH_M = 5.0
SEAL_IN_M = 1.4  # its middle stays this far inside the tarmac: half a wide car (1 m) and a little to drift
SEAL_REACH_M = 6.0  # where there's tarmac that wide no further off than this: a lane may leave the road over grass
# And this far where a small move is enough: cars at 45 km/h ran 0.7 to 1.0 m beside the line on Spa's way in and way
# out, and put two wheels 0.3 m on the grass (in game, 30 Dec 2026). A lane too narrow for it keeps the first.
SEAL_ROOM_M, ROOM_REACH_M = 2.1, 0.9
SEAL_EASE_M = 6.0  # it eases over to it, this smoothly
SEAL_TRIES, SEAL_PUSH, SEAL_NEAR_M = 40, 2.0, 0.05  # rounds at most, how hard one may push, and near enough
DECK_M = 60.0  # a bridge over the lane is no wider than this along it (estimate)
OFF_LAP_M = 15.0  # an end of the lane this far off a layout's lap isn't on it: the AI goes round by the main lap's road
OFF_LAP_KMH = 120.0  # at this at most (estimate): the racing line has no speeds there
SHARED_M, SHARED_FOR_M = 1.0, 20.0  # the two laps are one road where they're this near each other for this far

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
        self.xy = shapely.get_coordinates(in_parts(lambda t: shapely.line_interpolate_point(ring, t), self.t))
        self.geom = shapely.LineString(self.xy)
        d = np.gradient(self.xy, axis=0)
        self.way = d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        self.left = np.column_stack([-self.way[:, 1], self.way[:, 0]])

    @cached_property
    def _along(self) -> Along:
        return Along(self.xy)

    @property
    def length(self) -> float:
        return float(self.t[-1])

    def locate(self, e, n) -> tuple[np.ndarray, np.ndarray]:
        p = np.column_stack([np.ravel(e), np.ravel(n)]).astype(float)
        t = self._along(p)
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
    wall_way: int | None = None  # OpenStreetMap's, where the wall is one of its barriers


def _xy(fact) -> np.ndarray | None:
    return None if fact is None else np.asarray(fact["xy"], dtype=float)


def _ways(venue: Venue) -> list[dict]:
    """The lane's ways: the facts' `pit_lane`, {"ways"}, or OpenStreetMap's. None where the facts say it isn't this
    lap's (`built: False`): another lap's comes out where this one doesn't go."""
    fact = venue.facts.get("pit_lane") or {}
    if fact.get("built") is False:
        return []
    ids = fact.get("ways")
    if ids:
        return [w for w in venue.ways if w["id"] in ids]
    return [w for w in venue.role("pit_lane") if w["tags"].get("area") != "yes" and not closed(w["tags"])]


def closed(tags: dict) -> bool:
    """Whether a way is one nobody drives any more: tagged so, or an "Old Pit Lane"."""
    return (any(str(tags.get(k) or "no") != "no" for k in ("disused", "abandoned"))
            or OLD.search(str(tags.get("name") or "")) is not None)


def through(ways: list[dict], loop_xy: np.ndarray, start_m: float | None = None) -> np.ndarray | None:
    """The way through the pits, turned the way the circuit runs beside it: the line along `ways`, joined where they
    share a point and never against a one-way piece, from the circuit back to the circuit. Of several (a second pit
    lane, an exit for motorcycles alone) the one the start line is beside, then the cars', then the longest. None where
    the ways don't make one line and none of them comes back to the circuit, or where it's the pit lane of a circuit
    beside this one (`ANOTHERS_M`)."""
    route = Line(loop_xy)
    pieces = _pieces(ways, route)
    if not pieces:
        return None
    paths = []

    def go(path, nodes):
        paths.append(path)
        if len(path) < PIECES_MAX:
            for a, b, xy, bikes in pieces:
                if a == nodes[-1] and b not in nodes:
                    go([*path, (xy, bikes)], [*nodes, b])

    for a, b, xy, bikes in pieces:
        if a != b:
            go([(xy, bikes)], [a, b])
    best = None
    for path in paths:
        xy = np.vstack([path[0][0], *(p[0][1:] for p in path[1:])])
        line = Line(xy)
        i = np.linspace(0, len(line.t) - 1, 15).astype(int)
        at, _ = route.locate(*line.xy[i].T)
        against = (route.way[np.clip(at.astype(int), 0, len(route.t) - 1)] * line.way[i]).sum() < 0
        # The nearest of the circuit may be a part that runs the other way: Monaco's pits lie between the start straight
        # and the harbour's edge. So where only one way round the lap is about as long as the lane, it's that way.
        (a, b), off = route.locate(*xy[[0, -1]].T)
        if np.abs(off).max() <= MEETS_M:
            on, back = (abs(math.log(max(d % route.length, 1.0) / line.length)) < math.log(AS_LONG) for d in (b - a, a - b))
            against = back if on != back else against
        else:
            on = back = True
        if against:
            xy, a, b = xy[::-1], b, a
        if np.abs(off).min() > ANOTHERS_M:
            continue
        ends = int((np.abs(off) <= MEETS_M).sum())
        beside = start_m is not None and (start_m - a) % route.length <= (b - a) % route.length
        # The Nürburgring's 24 hours lap has two ways in, and one of them leaves before the Nordschleife.
        score = (ends, beside, on or back, -sum(p[1] for p in path), round(line.length, 1), xy.tolist())
        if best is None or score > best[0]:
            best = (score, xy, len(path))
    whole = {(min(a, b), max(a, b)) for a, b, *_ in pieces}
    # Ways that neither join up nor reach the circuit at both ends are only part of a pit lane.
    return best[1] if best is not None and (best[0][0] == 2 or best[2] == len(whole)) else None


def _pieces(ways: list[dict], route: Line) -> list[tuple[int, int, np.ndarray, bool]]:
    """The ways cut where another one's end meets them: (from, to, xy, for motorcycles alone), each way it may be
    driven. A place where ends lie within GAP_M is one number. A way with an end off the circuit is cut where it first
    meets the circuit, too: Anglesey's pit lane begins on another circuit and crosses this one."""
    lines = [(np.asarray(w["xy"], dtype=float), w.get("tags") or {}) for w in ways if len(w["xy"]) > 1]
    if not lines:
        return []
    places: list[np.ndarray] = []

    def place(p):
        for k, q in enumerate(places):
            if np.hypot(*(p - q)) <= GAP_M:
                return k
        places.append(p)
        return len(places) - 1

    ends = [place(xy[i]) for xy, _ in lines for i in (0, -1)]
    for xy, _ in lines:
        off = np.abs(route.locate(*xy.T)[1])
        on = np.flatnonzero(off <= GAP_M)
        ends += [place(xy[on[i]]) for i in (0, -1) if len(on) and off[i] > MEETS_M]
    out = []
    for k, (xy, tags) in enumerate(lines):
        near = np.array([[np.hypot(*(p - places[e])) <= GAP_M for p in xy[1:-1]] for e in sorted(set(ends))])
        cuts = [0, *(np.flatnonzero(near.any(axis=0)) + 1).tolist(), len(xy) - 1]
        bikes = BIKES.search(str(tags.get("name") or "")) is not None
        oneway = str(tags.get("oneway") or "no")
        for i, j in zip(cuts, cuts[1:]):
            part = xy[i:j + 1]
            a, b = place(part[0]), place(part[-1])
            if oneway != "-1":
                out.append((a, b, part, bikes))
            if oneway not in ("yes", "1", "true"):
                out.append((b, a, part[::-1], bikes))
    return out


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
    """The venue's pit lane, or None where none is mapped from one end to the other. A working lane of our own estimate
    runs nearly the whole length of the lane where its usual stretch hasn't room for BOX_MAX cars and that has more: the
    game takes no more cars than there are boxes."""
    found = _lane(venue, ctx)
    if found is None or "working_lane" not in found.estimated:
        return found
    room = len(boxes(found, _free(found, venue)))
    longer = _lane(venue, ctx, short=True) if room < BOX_MAX else None
    return longer if longer is not None and len(boxes(longer, _free(longer, venue))) > room else found


def _free(found: Lane, venue: Venue) -> shapely.Geometry:
    """The lane's ground without the buildings on it."""
    return found.outline.difference(shapely.unary_union(
        [shapely.Polygon(b["xy"]).buffer(0) for b in venue.buildings if len(b["xy"]) > 3]))


def _lane(venue: Venue, ctx: Context, short: bool = False) -> Lane | None:
    """The lane; `short` of room, its estimated working lane reaches to SHORT_END_M from each end."""
    chain = through(_ways(venue), ctx.xy, ctx.start_m)
    if chain is None:
        return None
    whole, estimated = Line(chain), []
    drive = _off_bridges(whole, ctx)
    short = short or drive.length < whole.length  # what's left has the track beside it from end to end
    route = Line(ctx.xy)
    middle = np.linspace(0.3, 0.7, 9) * drive.length
    nearest = shapely.get_coordinates(shapely.line_interpolate_point(
        route.geom, route.locate(*drive.at(middle).T)[0]))
    side = -1.0 if np.median(((nearest - drive.at(middle)) * drive.normal(middle)).sum(axis=1)) > 0 else 1.0

    wall, outer = _xy(venue.facts.get("pit_wall")), _xy(venue.facts.get("pit_lane_outer_edge"))
    wall_way = None
    if wall is None:
        wall, wall_way = _mapped_wall(venue, drive, side, route)
    if wall is not None:
        # Close by the wall, eased on to and off the ways at its ends.
        at, off = drive.locate(*Line(wall).xy.T)
        order = np.argsort(at)
        target = np.interp(drive.t, at[order], off[order]) + side * (WALL_GAP_M + FAST_M / 2)
        by_wall = (drive.t >= at.min()) & (drive.t <= at.max())
        shift = gaussian_filter1d(np.where(by_wall, target, 0.0), SMOOTH_M, mode="nearest")
        ends = np.clip(np.minimum(drive.t, drive.length - drive.t) / ON_LANE_M, 0.0, 1.0)
        drive = Line(drive.xy + drive.left * (shift * ends)[:, None])
        line = Line(wall)
        at = drive.locate(*line.xy.T)[0]
        clear = (at >= WALL_END_M) & (at <= drive.length - WALL_END_M)
        if not clear.all() and clear.any():  # Sebring's, as mapped, stands across the way in and the way out
            a, b = max(_runs(clear), key=lambda r: r[1] - r[0])
            wall = line.xy[a:b + 1]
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
        if short:
            a, b = min(a, SHORT_END_M), max(b, drive.length - SHORT_END_M)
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
    return Lane(drive, side, outline, None if apron.is_empty else apron, work, limits, wall, estimated, wall_way)


def _off_bridges(drive: Line, ctx: Context) -> Line:
    """The longest stretch of the lane with no road deep under it. The ground can't be cut into a lane there, as the road
    below has its own, and only the route is built a bridge: the Nordschleife's cars drove off both ends of the lane it
    shares two bridges with, 5 m down. Cars turn on to what's left of it, and off it, from the track beside it."""
    if ctx.crossing is None or not ctx.crossing.intersects(drive.geom):
        return drive
    h = np.asarray(ctx.ground(*drive.xy.T), dtype=float)
    good = np.isfinite(h)
    if good.sum() < 3:
        return drive
    low = _notches(drive.t, np.interp(drive.t, drive.t[good], h[good]))
    over = shapely.dwithin(ctx.crossing, shapely.points(drive.xy), GAP_NEAR_M)
    clear = np.ones(len(low), dtype=bool)
    for a, b in _runs(low > GAP_EDGE_M):
        if low[a:b + 1].max() >= GAP_DEEP_M and over[a:b + 1].any():
            clear[(drive.t >= drive.t[a] - GAP_CLEAR_M) & (drive.t <= drive.t[b] + GAP_CLEAR_M)] = False
    if clear.all() or not clear.any():
        return drive
    a, b = max(_runs(clear), key=lambda r: r[1] - r[0])
    return Line(drive.xy[a:b + 1])


def _mapped_wall(venue: Venue, drive: Line, side: float, route: Line) -> tuple[np.ndarray | None, int | None]:
    """The wall OpenStreetMap maps between the pit lane and the track, and its way: the longest there is beside at least
    WALL_BESIDE_M of the lane, all of it on the track's side of the lane and nearer the track than the lane is."""
    best = None, None, WALL_BESIDE_M
    for b in venue.barriers:
        if b["tags"].get("barrier") not in ("wall", "jersey_barrier", "retaining_wall") or len(b["xy"]) < 2:
            continue
        line = Line(b["xy"], 2.0)
        t, off = drive.locate(*line.xy.T)
        beside = (t > 1.0) & (t < drive.length - 1.0)
        between = ((off * side < 0) & (np.abs(off) >= FAST_M / 2) & (np.abs(off) <= WALL_REACH_M)
                   & (np.abs(route.locate(*line.xy.T)[1]) < np.abs(route.locate(*drive.at(t).T)[1])))
        if beside.any() and between[beside].all() and beside.mean() * line.length > best[2]:
            best = line.xy[beside], b["id"], float(beside.mean() * line.length)
    return best[:2]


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

def _notches(t: np.ndarray, h: np.ndarray) -> np.ndarray:
    """How far the heights along a line dip under what's on either side, in dips no longer than NOTCH_M."""
    step = float(np.median(np.diff(t)))
    n = 2 * int(round(NOTCH_M / 2 / step)) + 1

    def filled(a):  # the lowest of the highest nearby: the same on any slope or crest, level across a dip
        return minimum_filter1d(maximum_filter1d(a, n, mode="nearest"), n, mode="nearest")

    trend = gaussian_filter1d(filled(h), NOTCH_M / step, mode="nearest")  # so a notch in a slope has level shoulders
    return filled(h - trend) - (h - trend)


def _over_notches(t: np.ndarray, h: np.ndarray) -> np.ndarray:
    """The heights `h` along a lane, carried straight over any notch NOTCH_DEEP_M deep that rises again within NOTCH_M.
    Heights measured from the air see into the mouth of a tunnel: Hampton Downs' pit lane crosses one, whose 3.4 m
    notch left its first two pit boxes on a 12% slope. A pit lane has no such dip of its own."""
    if len(t) < 3:
        return h
    low, out = _notches(t, h), h.copy()
    for a, b in _runs(low > 0.05):
        if low[a:b + 1].max() >= NOTCH_DEEP_M:
            a, b = max(a - 1, 0), min(b + 1, len(h) - 1)
            out[a:b + 1] = np.interp(t[a:b + 1], (t[a], t[b]), (h[a], h[b]))
    return out


def _heights(found: Lane, ctx: Context, links: Sequence[Patch] = ()):
    """(e, n) -> metres: level across the lane at its smoothed height along, and the track's at the track's edge.
    `links`: the roads of other layouts that cross the lane, whose height it takes there, coming to it over CROSS_M."""
    drive = found.drive
    along = np.asarray(ctx.ground(*drive.xy.T), dtype=float)
    good = np.isfinite(along)
    along = np.interp(drive.t, drive.t[good], along[good]) if good.any() else np.zeros(len(drive.t))
    along = _over_notches(drive.t, along)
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
        out = (edge * (1 - w) + level * w).reshape(shape)
        for link in links:
            near = np.clip(1 - shapely.distance(link.outline, shapely.points(e, n)) / CROSS_M, 0.0, 1.0)
            out = out + near * near * (3 - 2 * near) * (link.height(e, n) - out)
        return out

    return height


def patches(venue: Venue, ctx: Context) -> list[Patch]:
    found = lane(venue, ctx)
    if found is None:
        return []
    drive, (a, b) = found.drive, found.limits
    crossing = [w for w in venue.role("link") if drive.geom.intersects(shapely.LineString(w["xy"]))]
    height = _heights(found, ctx, [p for p in layouts.patches(venue, ctx) if p.outline.intersects(drive.geom)]
                      if crossing else ())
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
    free = _free(found, venue)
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
        records.append({"item": "wall", "xy": rounded(found.wall), "height_m": WALL_M, "estimated": ["height_m"],
                        **({"barrier": str(found.wall_way)} if found.wall_way is not None else {})})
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
    return Built(meshes, materials(), _textures(), records, zone,
                 words={BOARDS: [(0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 1.0, 0.5)]})


# -- one layout --------------------------------------------------------------------------------------------------------

def _round(ring: Line, end: np.ndarray, ctx: Context, leaving: bool, race, bridge) -> Line | None:
    """The way between a layout's lap and an end of the pit lane that isn't on it: along the main lap, which has it. From
    the racing line LEAD_M before the two laps part, or to it as far past where they meet, and on past the lane's end.
    None where the lane does end on the layout's own lap. Cadwell Park's Club Circuit misses the way into the pits, and
    its AI's line cut 400 m over the grass."""
    if ctx.loop is None:
        return None
    own = Line(ctx.xy)
    if abs(float(own.locate(*end)[1][0])) <= OFF_LAP_M:
        return None
    loop = Line(ctx.loop.xy)
    at, off = (float(x[0]) for x in loop.locate(*end))
    if abs(off) > OFF_LAP_M:
        return None
    way = 1.0 if leaving else -1.0  # which way round the main lap the layout's own is looked for
    t = np.arange(0.0, loop.length, 1.0)
    shared = np.abs(own.locate(*loop.at((at + way * t) % loop.length).T)[1]) <= SHARED_M
    runs = [i for i, j in _runs(shared) if j - i >= SHARED_FOR_M]
    if not runs:
        return None
    meets = runs[0] + SHARED_FOR_M / 2  # metres round the main lap from the lane's end
    beyond = LEAVE_M + REJOIN_M
    main = loop.at((at + way * np.arange(meets, -beyond, -1.0)) % loop.length)  # from where the laps meet to past the lane
    d = float(ring.locate(*main[:1].T)[0][0])
    if leaving:
        main, lap = main[::-1], race(d + REJOIN_M, d + REJOIN_M + LEAD_M)
        return Line(np.vstack([main, bridge(main, lap), lap]))
    lap = race(d - LEAVE_M - LEAD_M, d - LEAVE_M)
    return Line(np.vstack([lap, bridge(lap, main), main]))


def _on_seal(xy: np.ndarray, free: np.ndarray, sealed: shapely.Geometry | None, inset: float = SEAL_IN_M,
             reach: float = SEAL_REACH_M) -> np.ndarray:
    """A line's points moved, by no more than `reach` and as smoothly as SEAL_EASE_M, until each is `inset` inside the
    tarmac, but for those that aren't `free` to (0 to 1 each). The curve between the racing line and the lane knows
    nothing of the road's edge: Spa's cut across the grass inside the chicane before its pits."""
    if sealed is None:
        return xy
    inside = sealed.intersection(shapely.LineString(xy).buffer(3 * SEAL_REACH_M)).buffer(-inset)
    if inside.is_empty:
        return xy
    shapely.prepare(inside)
    at = xy
    for _ in range(SEAL_TRIES):
        points = shapely.points(at)
        far = shapely.distance(inside, points)
        near = (far > 0.0) & (np.hypot(*(at - xy).T) + far <= reach)
        if (far[near] * free[near, 0]).max(initial=0.0) < SEAL_NEAR_M:
            break
        to = shapely.get_coordinates(shapely.shortest_line(points[near], inside))[1::2]
        move = np.zeros_like(at)
        move[near] = to - at[near]
        # Spread out, a short move is a small one: made up for, so each round does about as much as is wanted.
        eased = gaussian_filter1d(move, SEAL_EASE_M, axis=0, mode="nearest")
        most = np.hypot(*eased.T).max()
        at = at + eased * free * min(np.hypot(*move.T).max() / max(most, 1e-9), SEAL_PUSH)
    return at


def _overhead(t: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Where the top of the ground along a line steps up by OVERHEAD_M and back down within DECK_M: a bridge over it."""
    out = np.zeros(len(h), dtype=bool)
    step = np.diff(h, append=h[-1])
    for i in np.flatnonzero(step > OVERHEAD_M):
        down = np.flatnonzero((step[i:] < -OVERHEAD_M) & (t[i:] - t[i] <= DECK_M))
        if len(down):
            out[i + 1:i + down[0] + 1] = True
    return out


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

    on = drive.at(np.arange(ON_LANE_M, drive.length - ON_LANE_M, 1.0))

    def bridge(p, q):
        """From p's last point to q's first, leaving and arriving along them."""
        p0, p1 = p[-1], q[0]
        far = np.hypot(*(p1 - p0))
        u = np.linspace(0.0, 1.0, max(int(far), 2) + 1)[1:-1, None]
        v0, v1 = ((x[1] - x[0]) / np.hypot(*(x[1] - x[0])) * far for x in (p[-2:], q[:2]))
        return ((2 * u**3 - 3 * u**2 + 1) * p0 + (u**3 - 2 * u**2 + u) * v0 + (3 * u**2 - 2 * u**3) * p1
                + (u**3 - u**2) * v1)

    def joined(p, q, leaving):
        """`bridge`. Where that swings wide of a bend, the lane to its very end, then along the racing line, closing on
        it evenly: past Cadwell Park's pits the Club Circuit turns back on itself, and the bridge ran up the bank
        outside the hairpin."""
        out, line = bridge(p, q), ends[leaving]
        if np.abs(line.locate(*out.T)[1]).max() <= np.abs(line.locate(*on[[-1 if leaving else 0]].T)[1])[0] + WIDE_M:
            return out
        rest = drive.at(np.arange(0.0, ON_LANE_M, 1.0) if not leaving else
                        np.arange(drive.length - ON_LANE_M, drive.length + 0.5, 1.0))
        d, off = (float(x[0]) for x in line.locate(*drive.xy[[-1 if leaving else 0]].T))
        far = REJOIN_M if leaving else -LEAVE_M
        u = np.linspace(0.0, 1.0, int(abs(far)) + 1)[1:-1]
        t = (d + u * far) % line.length
        out = line.at(t) + line.normal(t) * (off * (1 - u * u * (3 - 2 * u)))[:, None]
        return np.vstack([rest, out] if leaving else [out[::-1], rest])

    # The road each end of the lane is on: the layout's own lap, or the way between them along the main lap.
    ways = [_round(ring, end, ctx, leaving, race, bridge) for end, leaving in ((drive.xy[0], False), (drive.xy[-1], True))]
    ends = [way or ring for way in ways]
    before = race(a - LEAD_M, a - LEAVE_M) if ways[0] is None else ways[0].at(
        np.arange(0.0, float(ways[0].locate(*drive.xy[:1].T)[0][0]) - LEAVE_M, 1.0))
    after = race(b + REJOIN_M, b + REJOIN_M + LEAD_M) if ways[1] is None else ways[1].at(
        np.arange(float(ways[1].locate(*drive.xy[-1:].T)[0][0]) + REJOIN_M, ways[1].length, 1.0))
    raw = Line(np.vstack([before, joined(before, on, False), on, joined(on, after, True), after]))
    # Smoothed, but for its ends, which lie on the racing line.
    smooth = gaussian_filter1d(raw.xy, AI_SMOOTH_M, axis=0, mode="nearest")
    hold = np.clip((np.minimum(raw.t, raw.length - raw.t) - 20.0) / 20.0, 0.0, 1.0)[:, None]
    on_seal = _on_seal(raw.xy * (1 - hold) + smooth * hold, hold, ctx.sealed)
    fine = Line(_on_seal(on_seal, hold, ctx.sealed, SEAL_ROOM_M, ROOM_REACH_M))

    heading = np.unwrap(np.arctan2(fine.way[:, 1], fine.way[:, 0]))
    curvature = gaussian_filter1d(np.gradient(heading, fine.t), 2.0)
    h = np.asarray(ctx.ground(*fine.xy.T), dtype=float)
    good = np.isfinite(h) & ~_overhead(fine.t, h)
    h = np.interp(fine.t, fine.t[good], h[good])
    grade = np.gradient(gaussian_filter1d(h, 2.0), fine.t)
    # The racing line's own speeds on the racing line, the limit in the lane, and braking down to it in between.
    first, last = float(raw.locate(*on[:1].T)[0][0]), float(raw.locate(*on[-1:].T)[0][0])
    own = np.interp(ring.locate(*fine.xy.T)[0], np.append(racing.length, racing.lap) * ring.length / racing.lap,
                    np.append(racing.extra[:, 0], racing.extra[0, 0]))
    off_lap = np.abs(ring.locate(*fine.xy.T)[1]) > OFF_LAP_M  # on the main lap's road: as fast as its bends allow
    own = np.where(off_lap, OFF_LAP_KMH / 3.6, own)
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
        extra[:, col] = np.where(in_lane | (np.interp(t, fine.t, off_lap) > 0), FAST_M / 2, racing.extra[k, col])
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
