"""A race track's layouts: the ways of driving round it, each a layout of the one installed track.

The route is the main loop. A `link` (OpenStreetMap's raceway with both ends on the loop, such as Symmons Plains' bus
stop) makes another layout: the loop with the piece between the link's ends left out and the link driven instead. One
link is swapped in at a time. A link that can't be driven in the loop's direction, or that would leave out the
start/finish line, makes none.

    walks(venue, ctx, both) -> [Walk]    the layouts there are, the main loop first
    line(walk, ctx) -> Line              where one runs, before the link's ground is built
    road(walk, ctx, height) -> Context   the same as every item and `core.layout` read a road, on the ground as built

Away from its link a layout's stations are the loop's own, to the last bit, so its gates, grid and pits stand where the
loop's do. Within EASE_M of the link it's smoothed from one onto the other.

The names come from the venue's facts, `layouts`: a list of {"way", "key", "name", "width_m"}, `way` being the link's
or the raceway's own; a link of several ways (`pieces`) goes by `ways`, in the order they're driven. One that says
`built: False` makes none: it's no circuit anybody races, and nor does any link they don't name where the fact
`other_links` says `built: False`. Without them a layout has its link's name in OpenStreetMap, where it has one of its own, and else
the layouts are "Main circuit" and "Layout 2" on. Each layout is a whole track file, so of the links no fact names only
the longest are used, up to LINKS_MAX in all.

What stands across the piece a layout doesn't use isn't recorded anywhere we may read, so it's a rule, and its records
say `estimated`: a row of cones at each end, where its tarmac parts from the layout's. They have no collider.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import shapely
from PIL import Image
from scipy.interpolate import CubicSpline, make_smoothing_spline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from mapcreator.core import race, textures
from mapcreator.core.banking import Oval
from mapcreator.core.centreline import cumulative
from mapcreator.core.layout import Layout, RoadModel
from mapcreator.core.race import Built, Context, Patch, Venue
from mapcreator.core.scene import Material, Mesh
from mapcreator.core.textures import EDGE_INSET_M

log = logging.getLogger(__name__)

KEY = re.compile(r"[a-z0-9_]{1,11}")  # with REVERSE, within the 15 characters validation allows a layout's id
REVERSE = "_rev"
MAIN_KEY, MAIN_NAME = "main", "Main circuit"

MEETS_M = 5.0  # a link's end this near the loop is on it: smoothing moves the loop a metre or so off OSM's nodes
MEETS_MIN_COS = -0.5  # a link leaving or joining at more than 120 degrees to the loop isn't driven that way
HEADING_OVER_M = 10.0  # what a link's direction at its end is read over
LINKS_MAX = 4
MIN_LAP_M = 300.0  # as `route_stage.MIN_CIRCUIT_M`

SHIFT_M = 40.0  # a link's end is brought onto the loop, which smoothing has moved, over this much of it
SMOOTH_M = 5.0  # the sigma that rounds the corner between the loop and a link
FULL_M = 15.0  # the loop is smoothed in full this far beyond the link's ends...
EASE_M = 25.0  # ...and not at all from here
WIDTH_EASE_M = 15.0  # a link's width comes in over this much of it
EDGE_IN_M = 0.3  # the ground at a road's edge is read this far in from it

MIN_PIECE = 3  # stations a piece has to itself, or it's all shared tarmac and nothing is closed off

LINK_KEY = "LINK"  # the surface of what only some layouts drive (`core.package`)
SEAL = "race_link"  # its material: the road's seal with no lines on it
LAP_OVER_M = EASE_M  # the link's outline takes in this much of the loop at each end: all that's smoothed, so its edges
# part from the loop's little by little
LEVEL_SMOOTH_M = (10.0, 14.0, 20.0, 28.0)  # its heights along it leave out the ground's bumps up to a few times this
# long: the first that keeps...
LEVEL_RADIUS_M = 300.0  # ...its crests and dips this gentle: a car at 110 km/h is a third of its weight lighter over one
VERGE_M = 6.0  # the ground this near the loop falls away from its edge, so the link's heights don't follow it...
VERGE_EASE_M = 6.0  # ...and do in full from this much further
LOOP_EASE_M = 16.0  # out from the loop's edge the link goes from the loop's own slopes to its own over this
# Nothing we may read says how a link leans, and 5 m heights can't, so it falls to the inside of its bends by a rule. The
# FIA's Appendix O (2025, 7.5) asks for 1.5 to 3% across a straight, no more than 10% in a bend, and never outwards.
LEAN = 0.025
LEAN_RADIUS_M = 300.0  # a bend this tight or tighter
LEAN_EASE_M = 12.0  # the sigma it's eased by: from one bend to one the other way it turns over in about 40 m
BETWEEN_M = 2 * LOOP_EASE_M  # two stretches of the loop with less than this between them: a link there goes from edge to edge
EDGE_EASE_M = 2.0  # what little the link's heights still miss the loop's edge by is made up over this
MEET_OVER_M = 60.0  # a link this short between two others, or the loop, has them come nearer each other in height...
MEET_EASE_M = 25.0  # ...over about this far along them (a sigma)...
MEET_TRIES = 6  # ...in so many rounds at most
MEET_READ_M = 5.0  # how sharp a crest is, is read over twice this
MOUTH_IN_M = 0.02  # the loop's edge is in a link's mouth where it's this far inside the link's tarmac: hardly any, or
# the two edge lines run side by side for metres before the loop's stops

ALONG_M = 0.5  # a link's edge line this near another link's tarmac runs along it...
ALONG_MIN_M = 3.0  # ...where it does so for this long, and isn't painted there
EDGE_MIN_M = 1.0  # a shorter bit of a link's edge line isn't painted

CONE_HEIGHT_M = 0.7
CONE_BASE_M = 0.36
CONE_SPACING_M = 1.5
CONE_EDGE_M = 0.4  # the outer cones stand this far in from the tarmac's edge
CONE_BACK_M = 1.0  # the row stands this far past where the two roads part
CONE_SIDES = 10
MATERIAL = TEXTURE = "race_cone"
ORANGE, WHITE = (226, 84, 28), (232, 232, 226)


@dataclass(frozen=True)
class Swap:
    """A link in the loop's direction, and where on the loop it leaves and joins (metres along the route)."""

    way: int
    leave_m: float
    join_m: float  # less than `leave_m` where what's left out runs over the route's own join
    xy: np.ndarray  # from the loop to the loop
    width_m: float | None  # None: as the loop's
    oval: Oval | None = None  # a banked oval it goes round


@dataclass(frozen=True)
class Walk:
    key: str
    name: str
    swap: Swap | None = None  # None for the main loop
    reverse: bool = False

    @property
    def layout(self) -> Layout:
        return Layout(self.key, self.reverse, self.name)


@dataclass
class Line:
    """Where a layout runs, a station every step of the route's, closed (the last is the first)."""

    s: np.ndarray
    xy: np.ndarray
    half_left: np.ndarray
    half_right: np.ndarray
    route_m: np.ndarray  # where the station is along the route; NaN on the link
    new: np.ndarray  # 0 where the station is the route's own, 1 on the link and where it's smoothed in full

    @property
    def link(self) -> np.ndarray:
        return np.isnan(self.route_m)

    def station(self, xy) -> float | None:
        """Where a place on the route is along this layout; None if the layout leaves it out."""
        at, there = shapely.LineString(self.xy), shapely.Point(xy)
        if at.distance(there) > MEETS_M / 2:
            return None
        return float(np.interp(at.project(there), cumulative(self.xy), self.s))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.hypot(*v)), 1e-9)


def _swap(way: dict, ctx: Context, width: float | None, named: bool = False) -> Swap | None:
    """The link as the loop's direction drives it, or None where that can't be. One that meets the loop square on could
    be driven either way: it's the way its ends suit better, unless the facts name it (`named`) and that way leaves out
    the start line."""
    xy = np.asarray(way["xy"], dtype=float)
    loop = shapely.LineString(ctx.xy)
    if len(xy) < 2 or max(loop.distance(shapely.Point(p)) for p in (xy[0], xy[-1])) > MEETS_M:
        return None
    best = None

    def starts(a: float, b: float) -> bool:
        return (ctx.start_m - a) % ctx.length > (b - a) % ctx.length

    for pts in (xy, xy[::-1]):
        a, b = ctx.station(*pts[0])[0], ctx.station(*pts[-1])[0]
        if named and not starts(a, b):
            continue
        own = shapely.LineString(pts)
        reach = min(HEADING_OVER_M, own.length)
        out = _unit(np.array(own.interpolate(reach).coords[0]) - pts[0])
        back = _unit(pts[-1] - np.array(own.interpolate(own.length - reach).coords[0]))
        cos = [float(v @ (np.cos(h), np.sin(h))) for v, h in ((out, ctx.at(a)["heading"]), (back, ctx.at(b)["heading"]))]
        if min(cos) >= MEETS_MIN_COS and (best is None or sum(cos) > best[0]):
            best = (sum(cos), Swap(way["id"], a, b, pts, width))
    if best is None:
        return None
    swap = best[1]
    left_out = (swap.join_m - swap.leave_m) % ctx.length
    if left_out < 1.0 or not starts(swap.leave_m, swap.join_m):
        return None
    if ctx.length - left_out + _length(swap.xy) < MIN_LAP_M:
        return None
    return swap


def _length(xy: np.ndarray) -> float:
    return float(cumulative(np.asarray(xy, dtype=float))[-1])


def _width(way: dict, fact: dict) -> float | None:
    """A link's width: the venue's own fact, else OSM's `width`, else None."""
    if fact.get("width_m"):
        return float(fact["width_m"])
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*m?\s*", str((way.get("tags") or {}).get("width") or ""))
    return float(m[1]) if m and 3.0 <= float(m[1]) <= 40.0 else None


def walks(venue: Venue, ctx: Context, both: bool = False) -> list[Walk]:
    """The track's layouts in the direction it's raced, the main loop first and then a link each in the order the loop
    meets them; with `both`, each driven the other way after them."""
    given = venue.facts.get("layouts") or []
    given = given if isinstance(given, list) else [given]
    links = venue.role("link")
    facts = {}
    for f in given:
        way = f["way"] if "way" in f else next((w["id"] for w in links if _along(w, f["ways"])), None)
        if way is not None:
            facts[way] = f
    others = venue.facts.get("other_links") or {}
    swaps, joined = [], {w["id"] for w in links if "pieces" in w}
    for way in links:
        if facts.get(way["id"], others).get("built") is False:
            continue
        swap = _swap(way, ctx, _width(way, facts.get(way["id"], {})), way["id"] in facts)
        if swap is None:
            log.info("link %s makes no layout: it can't be driven from the loop to the loop", way["id"])
        else:
            swaps.append(_round_an_oval(swap, venue))
    swaps.sort(key=lambda w: (w.way not in facts, w.way in joined, -_length(w.xy), w.way))
    for left in swaps[LINKS_MAX:]:
        log.info("link %s makes no layout: the track has %d already", left.way, LINKS_MAX)
    del swaps[LINKS_MAX:]
    names = _own_names(venue, [w.way for w in swaps])
    swaps.sort(key=lambda w: ((w.leave_m - ctx.start_m) % ctx.length, w.way))
    found, used = [], set()
    for i, swap in enumerate([None, *swaps]):
        fact = facts.get(swap.way if swap else venue.raceway, {})
        key = str(fact.get("key") or (f"layout_{i + 1}" if swap else MAIN_KEY))
        if not KEY.fullmatch(key) or key.endswith(REVERSE) or key in used:
            raise ValueError(f"layout id {key!r} isn't usable, or is used twice")
        used.add(key)
        name = names.get(swap.way, f"Layout {i + 1}") if swap else MAIN_NAME
        found.append(Walk(key, str(fact.get("name") or name), swap))
    if both:
        found += [Walk(w.key + REVERSE, f"{w.name} (reverse)", w.swap, True) for w in found]
    return found


def _round_an_oval(swap: Swap, venue: Venue) -> Swap:
    """The link along the banked oval it goes round, where the venue's facts have one (`ovals`)."""
    for f in venue.facts.get("ovals") or []:
        way = next((w for w in venue.ways if w["id"] == f["way"] and "pieces" not in w), None)
        if way is not None:
            oval = Oval.of(way["id"], way["xy"], float(f["width_m"]), f["banking"]["stretches"])
            xy = oval.onto(swap.xy)
            if xy is not None:
                return replace(swap, xy=xy, oval=oval)
    return swap


def on_oval(walk: Walk, xy: np.ndarray) -> np.ndarray:
    """Which of these places are on the banked oval a layout goes round, or right beside it."""
    if walk.swap is None or walk.swap.oval is None:
        return np.zeros(len(xy), dtype=bool)
    return shapely.distance(walk.swap.oval.line, shapely.points(xy)) < 2 * walk.swap.oval.half


def _along(way: dict, ways: list[int]) -> bool:
    """Whether a link is the one made of these ways, driven either way."""
    return way.get("pieces") in (list(ways), list(ways)[::-1])


def _own_names(venue: Venue, links: list[int]) -> dict[int, str]:
    """The links' names in OpenStreetMap, but for the track's own name and one that several share."""
    named = {w["id"]: str((w.get("tags") or {}).get("name") or "").strip() for w in venue.role("link") if w["id"] in links}
    names = list(named.values())
    return {i: n for i, n in named.items() if n and n != venue.name and names.count(n) == 1}


def line(walk: Walk, ctx: Context) -> Line:
    """Where `walk` runs, in the route's direction whichever way it's driven (`model` turns it round)."""
    n = len(ctx.s) - 1  # stations in a lap: the last is the first
    if walk.swap is None:
        return Line(ctx.s, ctx.xy, ctx.half_left, ctx.half_right, ctx.s, np.zeros(n + 1))
    swap, step = walk.swap, ctx.length / n
    # The link's ends brought onto the smoothed loop, each end's shift fading over SHIFT_M, so that two links along one
    # mapped road stay together on it.
    own = shapely.LineString(swap.xy)
    pts = shapely.get_coordinates(shapely.segmentize(own, SHIFT_M / 8))
    s = cumulative(pts)
    fade = min(SHIFT_M, s[-1] / 2)
    near = [(lambda x: x * x * (3 - 2 * x))(np.clip(1 - d / fade, 0.0, 1.0))[:, None] for d in (s, s[-1] - s)]
    ends = [np.array(ctx.beside(d, 0.0)) for d in (swap.leave_m, swap.join_m)]
    link = pts + near[0] * (ends[0] - pts[0]) + near[1] * (ends[1] - pts[-1])
    # The loop's stations from past where the link joins, round to before it leaves; then the link.
    first = int(np.ceil(swap.join_m / step - 1e-9))
    last = int(np.floor(swap.leave_m / step + 1e-9))
    kept = first + np.arange((last - first) % n + 1)
    bridge = np.vstack([ctx.xy[last % n], link, ctx.xy[first % n]])
    bridge = bridge[np.concatenate([[True], np.hypot(*np.diff(bridge, axis=0).T) > 1e-6])]
    t = cumulative(bridge)
    m = max(int(round(t[-1] / step)), 2)
    at = np.linspace(0.0, t[-1], m + 1)[1:-1]
    xy = np.vstack([ctx.xy[kept % n], np.column_stack([np.interp(at, t, bridge[:, k]) for k in (0, 1)])])
    k_kept, k = len(kept), np.arange(len(xy))
    # How far each kept station is from the link, and with it how much of the smoothed line it takes.
    away = np.where(k < k_kept, np.minimum(k + 1, k_kept - k) * step, 0.0)
    x = np.clip((EASE_M - away) / (EASE_M - FULL_M), 0.0, 1.0)
    new = x * x * (3 - 2 * x)
    smooth = np.column_stack([gaussian_filter1d(xy[:, c], SMOOTH_M / step, mode="wrap") for c in (0, 1)])
    eased = xy + new[:, None] * (smooth - xy)

    # Widths: the loop's, and over the link its own, coming in from the loop's at each end.
    half = []
    into = np.minimum(at, t[-1] - at)
    for side in (ctx.half_left, ctx.half_right):
        a, b = side[last % n], side[first % n]
        loop_half = a + (b - a) * at / t[-1]
        own = min(a, b) if swap.width_m is None else swap.width_m / 2
        if swap.oval is not None:
            own = own + (swap.oval.half - own) * _near(shapely.distance(swap.oval.line, shapely.points(xy[len(kept):])),
                                                       swap.oval.half)
        half.append(np.concatenate([side[kept % n],
                                    loop_half + (own - loop_half) * np.clip(into / WIDTH_EASE_M, 0.0, 1.0)]))
    route_m = np.concatenate([(kept % n) * step, np.full(m - 1, np.nan)])

    # Smoothing closes the stations up where the line turns: from the last untouched one before the link to the first
    # after it they're spaced evenly again.
    order = np.roll(k, -k_kept // 2)  # the link's stretch in one piece, clear of the array's ends
    changed = np.flatnonzero(new[order] > 0)
    a, b = max(changed[0] - 1, 0), min(changed[-1] + 1, len(order) - 1)
    part = eased[order[a:b + 1]]
    d = cumulative(part)
    even = np.linspace(0.0, d[-1], max(int(round(d[-1] / step)), 2) + 1)[1:-1]
    is_link = np.isnan(route_m[order])

    def onto(v, inner):
        return np.concatenate([v[order[:a + 1]], inner, v[order[b:]]])

    def between(v):
        return onto(v, np.interp(even, d, v[order[a:b + 1]]))

    nearest = np.clip(np.searchsorted(d, even), 0, len(d) - 1)
    unrolled = np.unwrap(np.nan_to_num(route_m[order]) * 2 * np.pi / ctx.length) * ctx.length / (2 * np.pi)
    route_new = np.where(is_link[a:b + 1][nearest], np.nan, np.interp(even, d, unrolled[a:b + 1]) % ctx.length)
    cols = [np.vstack([eased[order[:a + 1]], CubicSpline(d, part)(even), eased[order[b:]]]), between(half[0]),
            between(half[1]), onto(route_m, route_new), between(new)]
    # Started where the route is, or, where the layout leaves that out, just past the link.
    own = cols[4] == 0
    zero = np.flatnonzero(own & (cols[3] == 0.0))
    start = int(zero[0]) if len(zero) else int(np.flatnonzero(own & ~np.roll(own, 1))[0])
    cols = [np.concatenate([np.roll(c, -start, axis=0), c[start:start + 1]]) for c in cols]
    return Line(np.arange(len(cols[0])) * step, *cols)


def road(walk: Walk, ctx: Context,
         height: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> Context:
    """`ctx` along `walk`: its road, start line and corners. `height`: the tarmac's own (the link's patch and the loop
    where they overlap); the ground as built otherwise. The rest of `ctx` is the place's and stays."""
    if walk.swap is None:
        return ctx
    at, height = line(walk, ctx), height or ctx.ground
    xy, new = at.xy, at.new
    n = len(xy) - 1
    d1 = (np.roll(xy[:-1], -1, axis=0) - np.roll(xy[:-1], 1, axis=0)) / 2
    d2 = np.roll(xy[:-1], -1, axis=0) - 2 * xy[:-1] + np.roll(xy[:-1], 1, axis=0)
    curvature = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3
    curvature = np.append(curvature, curvature[0])
    turned = np.unwrap(np.arctan2(d1[:, 1], d1[:, 0]))
    lap = 2 * np.pi * np.round((turned[-1] - turned[0]) / (2 * np.pi))
    heading = np.append(turned, turned[0] + lap)

    # The route's own values where the station is the route's; the ground's where it isn't.
    def route(v):
        return np.interp(np.nan_to_num(at.route_m), ctx.s, v)

    def mix(old, now):
        return np.where(new == 0, old, np.where(at.link, now, (1 - new) * old + new * now))

    z_now = np.asarray(height(xy[:, 0], xy[:, 1]), dtype=float)
    left = np.column_stack([-np.sin(heading), np.cos(heading)])
    slopes = []
    for half, sign, own in ((at.half_left, 1.0, ctx.slope_left), (at.half_right, -1.0, ctx.slope_right)):
        off = np.maximum(half - EDGE_IN_M, 0.5)
        edge = xy + left * (sign * off)[:, None]
        slopes.append(mix(route(own), (z_now - np.asarray(height(edge[:, 0], edge[:, 1]), dtype=float)) / off))
    k_route = route(ctx.curvature)
    h_route = np.interp(np.nan_to_num(at.route_m), ctx.s, np.unwrap(ctx.heading))
    h_route = heading + np.angle(np.exp(1j * (h_route - heading)))
    k = np.where(new == 0, k_route, curvature)
    start = at.station(ctx.beside(ctx.start_m, 0.0))
    if start is None:
        raise ValueError(f"layout {walk.key} leaves out the start line")
    return replace(ctx, s=at.s, xy=xy, z=mix(route(ctx.z), z_now), heading=np.where(new == 0, h_route, heading),
                   curvature=k, half_left=at.half_left, half_right=at.half_right, slope_left=slopes[0],
                   slope_right=slopes[1], start_m=start % (n * float(at.s[1])), corners=race.corners(at.s, k, start),
                   loop=ctx)


def model(ctx: Context, reverse: bool = False) -> RoadModel:
    """A layout's road (`road`) as the gates, the grid and the AI line read it."""
    step = float(ctx.s[1] - ctx.s[0])
    z = ctx.z[:-1]
    grade = (np.roll(z, -1) - np.roll(z, 1)) / (2 * step)
    return RoadModel.from_arrays(ctx.s, ctx.xy, ctx.z, ctx.heading, ctx.curvature, np.append(grade, grade[0]),
                                 ctx.half_left, ctx.half_right, ctx.slope_left, ctx.slope_right, reverse)


# -- the piece a layout doesn't use ------------------------------------------------------------------------------------

def _parted(xy: np.ndarray, half: np.ndarray, other: np.ndarray, other_half: np.ndarray) -> tuple[int, int] | None:
    """The first and last of a road's points whose whole width is clear of another road's tarmac."""
    tree = shapely.STRtree(shapely.points(other))
    _, near = tree.query_nearest(shapely.points(xy), all_matches=False)
    clear = np.flatnonzero(np.hypot(*(xy - other[near]).T) > half + other_half[near])
    return (int(clear[0]), int(clear[-1])) if len(clear) and clear[-1] - clear[0] >= MIN_PIECE else None


def _link_of(at: Line) -> tuple[np.ndarray, np.ndarray]:
    """A layout's link from the loop to the loop: its stations and their half widths."""
    on = _stretch(at.link[:-1])
    return at.xy[on], np.maximum(at.half_left, at.half_right)[on]


def _closed_links(walk: Walk, found: list[Walk], ctx: Context) -> list[dict]:
    """The stretches of the other links that are clear of the loop and of what `walk` drives: each to be closed off at
    both ends. Links may share ground (one goes on from another), and a stretch two of them have is closed once."""
    whole = np.maximum(ctx.half_left, ctx.half_right)[:-1]
    xy, half = ctx.xy[:-1], whole
    if walk.swap is not None:
        own, own_half = _link_of(line(walk, ctx))
        xy, half = np.vstack([xy, own]), np.concatenate([half, own_half])
    out = []
    for other in found:
        if other.swap is None or other.key == walk.key:
            continue
        link, link_half = _link_of(line(other, ctx))
        _, near = shapely.STRtree(shapely.points(xy)).query_nearest(shapely.points(link), all_matches=False)
        clear = np.flatnonzero(np.hypot(*(link - xy[near]).T) > link_half + half[near])
        for run in np.split(clear, np.flatnonzero(np.diff(clear) > 1) + 1):
            if len(run) > MIN_PIECE:
                out.append({"xy": link[run], "half": link_half[run]})
        xy, half = np.vstack([xy, link]), np.concatenate([half, link_half])
    return out


def pieces(walk: Walk, ctx: Context) -> dict | None:
    """Where a link and the piece of loop it replaces are each their own tarmac, clear of the other: {"link", "loop"},
    each with `xy`, `half` and, for the loop, `route_m`. Between these and the link's ends the two share their tarmac,
    which every layout drives. None where they never part."""
    at = line(walk, ctx)
    link, link_half = _link_of(at)
    lap = len(ctx.s) - 1
    step = ctx.length / lap
    a = int(np.ceil(walk.swap.leave_m / step))
    out = (a + np.arange(max(int((walk.swap.join_m - walk.swap.leave_m) % ctx.length / step), 1))) % lap
    loop, loop_half = ctx.xy[out], np.maximum(ctx.half_left, ctx.half_right)[out]
    whole = np.maximum(ctx.half_left, ctx.half_right)[:-1]
    p, q = _parted(link, link_half, ctx.xy[:-1], whole), _parted(loop, loop_half, link, link_half)
    if p is None or q is None:
        return None
    return {"link": {"xy": link[p[0]:p[1] + 1], "half": link_half[p[0]:p[1] + 1]},
            "loop": {"xy": loop[q[0]:q[1] + 1], "half": loop_half[q[0]:q[1] + 1],
                     "route_m": ctx.s[out][q[0]:q[1] + 1]}}


def edges(walk: Walk, others: list[Walk], ctx: Context) -> list[np.ndarray]:
    """Where a link's own painted edge lines run, `EDGE_INSET_M` in from its edges: clear of the loop's tarmac and of
    the links before it (`others`), whose lines they meet. One that runs along just outside another link's stops: they'd
    look like one line drawn twice."""
    xy, left, half_left, half_right = _band(walk, ctx)
    road = ctx.road if ctx.road is not None else ctx.tarmac
    links = [_outline(o, ctx) for o in others]
    # A line's middle runs to the middle of the line it meets, which stops where the link's edge is MOUTH_IN_M past it.
    taken = shapely.union_all([shapely.buffer(g, MOUTH_IN_M - EDGE_INSET_M) for g in (road, *links)])
    beside = shapely.union_all([shapely.buffer(g, ALONG_M) for g in links]) if links else shapely.Polygon()
    out = []
    for sign, half in ((1.0, half_left), (-1.0, half_right)):
        side = shapely.difference(shapely.LineString(xy + left * (sign * (half - EDGE_INSET_M))[:, None]), taken)
        along = [g for g in shapely.get_parts(shapely.intersection(side, beside))
                 if g.geom_type == "LineString" and g.length > ALONG_MIN_M]
        if along:
            side = shapely.difference(side, shapely.buffer(shapely.union_all(along), 0.01, cap_style="flat"))
        out += [shapely.get_coordinates(g) for g in shapely.get_parts(shapely.line_merge(side)
                                                                      if side.geom_type == "MultiLineString" else side)
                if g.geom_type == "LineString" and g.length > EDGE_MIN_M]
    return out


def _lapped(at: Line) -> np.ndarray:
    """The stations of a layout's link, and of LAP_OVER_M of the loop at each end."""
    on = _stretch(at.link[:-1])
    over = int(np.ceil(LAP_OVER_M / at.s[1]))
    return np.arange(on[0] - over, on[0] + len(on) + over) % (len(at.s) - 1)


def _band(walk: Walk, ctx: Context) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A link's stations, LAP_OVER_M of the loop's at each end among them, as its tarmac is cut (`patches`): where they
    are, the way to their left, and the half widths."""
    own = line(walk, ctx)
    on = _lapped(own)
    way = np.gradient(own.xy[on], axis=0)
    left = np.column_stack([-way[:, 1], way[:, 0]]) / np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    return own.xy[on], left, own.half_left[on], own.half_right[on]


def _outline(walk: Walk, ctx: Context) -> shapely.Geometry:
    """A link's tarmac."""
    xy, left, half_left, half_right = _band(walk, ctx)
    a, b = xy + left * half_left[:, None], xy - left * half_right[:, None]
    quads = shapely.polygons(np.stack([a[:-1], a[1:], b[1:], b[:-1], a[:-1]], axis=1))
    return shapely.union_all(shapely.make_valid(quads))


def mouths(walk: Walk, ctx: Context) -> list[tuple[str, float, float]]:
    """Where a link opens off the loop's edge: (side, from, to), "L" or "R" of the route and metres along it, `to` past
    the lap's length for a mouth over the route's own join. The loop's painted edge line stops there."""
    step = ctx.length / (len(ctx.s) - 1)
    # Counted from well before the link, so no mouth is cut in two.
    return opened(_outline(walk, ctx), ctx, int(walk.swap.leave_m / step) - (len(ctx.s) - 1) // 4)


def opened(tarmac: shapely.Geometry, ctx: Context, first: int = 0) -> list[tuple[str, float, float]]:
    """Where the loop's edge is inside some other tarmac, as `mouths` gives it, looked for from station `first` on."""
    tarmac = shapely.buffer(tarmac, -MOUTH_IN_M)
    shapely.prepare(tarmac)
    left = np.column_stack([-np.sin(ctx.heading), np.cos(ctx.heading)])
    n, step = len(ctx.s) - 1, ctx.length / (len(ctx.s) - 1)
    out = []
    for side, sign, half in (("L", 1.0, ctx.half_left), ("R", -1.0, ctx.half_right)):
        edge = (ctx.xy + left * (sign * half)[:, None])[:-1]
        inside = shapely.contains(tarmac, shapely.points(edge))
        k = np.flatnonzero(np.roll(inside, -first))
        for run in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1):
            if len(run):
                a = (int(run[0]) + first) % n
                out.append((side, a * step, (a + len(run) - 1) * step))
    return sorted(out, key=lambda m: m[1])


def _cones(piece: dict) -> list[list[float]]:
    """A row of cones across each end of a piece: (east, north) each."""
    xy, half = piece["xy"], piece["half"]
    s = cumulative(xy)
    back = min(CONE_BACK_M, s[-1] / 2)
    out = []
    for d in (back, s[-1] - back):
        p = np.array([np.interp(d, s, xy[:, 0]), np.interp(d, s, xy[:, 1])])
        i = int(np.clip(np.searchsorted(s, d), 1, len(s) - 1))
        along = _unit(xy[i] - xy[i - 1])
        reach = max(float(np.interp(d, s, half)) - CONE_EDGE_M, 0.0)
        for off in np.linspace(-reach, reach, max(int(np.ceil(2 * reach / CONE_SPACING_M)), 1) + 1):
            out.append([round(float(v), 3) for v in p + off * np.array([-along[1], along[0]])])
    return out


def patches(venue: Venue, ctx: Context) -> list[Patch]:
    """Each link's road, for the ground to be cut to: its width as `line` has it, on the ground's own heights smoothed
    along it, and leaning into its bends (`_lean`). Where it meets the loop it carries on at the loop's own slopes,
    along and across, so a wheel feels no change of grade at the edge. Where two links share ground it's the first
    one's in `_by_ground`, and the other leaves or joins it in the same way. Where a later link has only a few metres
    to go from one earlier link to another that lies higher or lower, those are graded again to come nearer each other
    there. A banked oval that one goes round comes before them all, whole."""
    moves: list[tuple] = []
    for _ in range(MEET_TRIES):
        out, more = _graded(venue, ctx, moves)
        if not more:
            break
        moves += more
    return out


def _too_sharp(d: np.ndarray, z: np.ndarray, off: np.ndarray, lies_on: np.ndarray, xy: np.ndarray,
               fixed: int = 0) -> list[tuple]:
    """How much to raise or lower the earlier links (which, easting, northing, metres) that a link runs between, so that
    it needs no crest or dip tighter than LEVEL_RADIUS_M in between. Nothing where that's so already, or where it's the
    loop on both sides, which stays as it is, or one of the first `fixed`, a banked oval."""
    out = []
    step = float(np.mean(np.diff(d)))
    wide, k = int(round(LOOP_EASE_M / step)), max(int(round(MEET_READ_M / step)), 1)
    sharp = np.zeros(len(d))
    if len(d) > 2 * k:
        sharp[k:-k] = np.abs(z[2 * k:] - 2 * z[k:-k] + z[:-2 * k]) / (k * step) ** 2
    free = np.flatnonzero(np.diff(np.concatenate([[False], off > 0, [False]]).astype(int)))
    for a, b in free.reshape(-1, 2):
        a, b = a - 1, b  # the last station on what it leaves, the first on what it joins
        if a < 0 or b >= len(d) or d[b] - d[a] > MEET_OVER_M:
            continue
        movable = [i for i in (a, b) if lies_on[i] > fixed]
        # What it meets eases towards what's beside it too, so it's judged from a little further out.
        lo, hi = max(a - wide, k), min(b + wide, len(d) - 1 - k)
        if not movable or sharp[lo:hi + 1].max() <= 1 / LEVEL_RADIUS_M:
            continue
        g0, g1 = (z[lo] - z[lo - k]) / (k * step), (z[hi + k] - z[hi]) / (k * step)
        much = (z[hi] - z[lo] - (d[hi] - d[lo]) * (g0 + g1) / 2) / len(movable)
        out += [(int(lies_on[i]) - 1, *xy[i], much if i == a else -much) for i in movable]
    return out


def _graded(venue: Venue, ctx: Context, moves: list[tuple]) -> tuple[list[Patch], list[tuple]]:
    """`patches` with the links' ground moved by `moves`, and what more to move (`_too_sharp`)."""
    out, more = [], []
    before: list[tuple[shapely.Geometry, Callable]] = []  # each earlier link's outline and heights
    road = ctx.road if ctx.road is not None else ctx.tarmac
    shapely.prepare(road)
    found = _by_ground(venue, walks(venue, ctx))
    ovals = {w.swap.oval.way: w.swap.oval for w in found if w.swap.oval is not None}
    for k, oval in enumerate(ovals.values()):
        before.append((oval.outline, oval.surface(ctx.bare or ctx.ground)))
        out.append(Patch(f"oval_{k}", *before[-1], LINK_KEY, SEAL, folds=oval.folds()))
    for n, walk in enumerate(found, len(ovals)):
        at = line(walk, ctx)
        on = _lapped(at)
        lean = _lean(at, on)
        xy, left, right = at.xy[on], at.half_left[on], at.half_right[on]
        d = cumulative(xy)
        at = shapely.points(xy)
        # What the link meets, the loop and then each earlier link it shares ground with: its tarmac, its height on and
        # beside it, and that along this link. The link lies on it from where the first of its own edges does.
        met = [(road, lambda e, n: _carried_on(ctx, shapely.points(e, n)))] + before[::-1]
        met = [(area, own, own(*xy.T)) for area, own in met]
        ground, off = np.asarray(ctx.ground(xy[:, 0], xy[:, 1]), dtype=float), np.full(len(xy), np.inf)
        for which, e, n_, much in moves:
            if which == n:
                ground = ground + much * np.exp(-((xy[:, 0] - e) ** 2 + (xy[:, 1] - n_) ** 2) / (2 * MEET_EASE_M**2))
        lies_on = np.full(len(xy), -1)  # 0: the loop; 1 and up: an earlier link
        for k, (area, _, along) in enumerate(met):
            apart = shapely.distance(area, at) - np.maximum(left, right)
            lies_on = np.where(apart <= 0, len(met) - k if k else 0, lies_on)
            ground = np.where(apart <= 0, along, ground)
            off = np.minimum(off, apart)
        z = _level(d, ground, off)
        more += _too_sharp(d, z, off, lies_on, xy, len(ovals))
        way = np.gradient(xy, axis=0)
        side = np.column_stack([-way[:, 1], way[:, 0]]) / np.maximum(np.hypot(*way.T), 1e-9)[:, None]
        outline = shapely.make_valid(shapely.Polygon(np.vstack([xy + side * left[:, None],
                                                                (xy - side * right[:, None])[::-1]])))

        def height(e, n, line=shapely.LineString(xy), d=d, z=z, met=tuple(met), xy=xy, side=side, lean=lean):
            e, n = np.asarray(e, dtype=float), np.asarray(n, dtype=float)
            at = shapely.points(e.ravel(), n.ravel())
            # Read between the stations: the nearest one's height would make steps of the grade.
            by = shapely.line_locate_point(line, at)
            middle = np.interp(by, d, z)
            left = sum((v - np.interp(by, d, xy[:, i])) * np.interp(by, d, side[:, i])
                       for i, v in enumerate((e.ravel(), n.ravel())))
            level = middle + np.interp(by, d, lean) * left
            for area, own, along in met:
                there, apart = own(e.ravel(), n.ravel()), shapely.distance(area, at)
                # Its slopes across, on the link's own way up or down; and its very height at its edge.
                level = level + _near(apart, LOOP_EASE_M) * (middle + there - np.interp(by, d, along) - level)
                level = level + _near(apart, EDGE_EASE_M) * (there - level)
            return level.reshape(e.shape)

        shapely.prepare(outline)
        new = shapely.difference(outline, shapely.union_all([a for a, _ in before])) if before else outline
        before.append((outline, height))
        for k, part in enumerate(p for p in shapely.get_parts(new) if p.geom_type == "Polygon" and p.area > 1.0):
            out.append(Patch(f"link_{walk.key}" + (f"_{k}" if k else ""), part, height, LINK_KEY, SEAL))
    return out, more


def _lean(at: Line, on: np.ndarray) -> np.ndarray:
    """How a link leans at the stations `on` of its layout's line, its rise to the left per metre across: LEAN down to
    the inside of each bend, and between two of them as the nearer one does. Level where it has no bend."""
    xy = at.xy[:-1]
    d1 = (np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)) / 2
    d2 = np.roll(xy, -1, axis=0) - 2 * xy + np.roll(xy, 1, axis=0)
    step = float(at.s[1])
    bend = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3
    bend = gaussian_filter1d(bend, 3.0 / step, mode="wrap")[on]
    tight = np.flatnonzero(np.abs(bend) >= 1 / LEAN_RADIUS_M)
    if not len(tight):
        return np.zeros(len(on))
    k = np.arange(len(on))
    after = np.clip(np.searchsorted(tight, k), 0, len(tight) - 1)
    before = np.maximum(after - 1, 0)
    nearer = np.where(np.abs(tight[after] - k) <= np.abs(tight[before] - k), tight[after], tight[before])
    return gaussian_filter1d(-LEAN * np.sign(bend[nearer]), LEAN_EASE_M / step, mode="nearest")


def _by_ground(venue: Venue, found: list[Walk]) -> list[Walk]:
    """The layouts with a link, in the order their links take the ground they share: those that are one way in
    OpenStreetMap before those made of several, and the longest first. So a road is graded from end to end as one, and
    what turns off it follows it, instead of the bits left between other links each being graded alone."""
    joined = {w["id"] for w in venue.role("link") if "pieces" in w}
    return sorted((w for w in found if w.swap is not None),
                  key=lambda w: (w.swap.way in joined, -_length(w.swap.xy), w.swap.way))


def _near(apart: np.ndarray, over_m: float) -> np.ndarray:
    """1 where `apart` is 0, easing to 0 at `over_m`."""
    x = np.clip(apart / over_m, 0.0, 1.0)
    return 1 - x * x * (3 - 2 * x)


def _level(d: np.ndarray, ground: np.ndarray, off: np.ndarray) -> np.ndarray:
    """A link's heights along it, from the ground's: a smooth curve through the loop's tarmac at each end, which takes no
    notice of the verge between them and the open ground. `off`: how far each station is from where the link's edge meets
    the loop's. Where the ground rises or falls to the loop in a few metres, as a race car would leave the road over, the
    curve is made smoother until it no longer does, or is as smooth as it may be."""
    known = np.isfinite(ground)
    x = np.clip((off - VERGE_M) / VERGE_EASE_M, 0.0, 1.0)
    weight = np.where(off <= 0, 1e3, np.maximum(x, 1e-6))
    for smooth_m in LEVEL_SMOOTH_M:
        # In a smoothing spline, a penalty of L**4 for each metre of evenly weighted points takes out what's shorter than
        # L.
        curve = make_smoothing_spline(d[known], ground[known], weight[known], lam=smooth_m**4 / float(np.mean(np.diff(d))))
        if np.abs(curve(d, 2)[off > 0]).max(initial=0.0) <= 1 / LEVEL_RADIUS_M:
            break
    return curve(d)


def _carried_on(ctx: Context, at: np.ndarray) -> np.ndarray:
    """The loop's own height at points on it or beside it, its crossfall carried on past its edge. Between two stretches
    of the loop near each other it goes from the one's edge to the other's: Cadwell Park's Club Hairpin joins two that are
    7 m apart and 0.6 m different in height, and by the nearer one alone the link had a step half-way over."""
    line, step = shapely.LineString(ctx.xy), float(ctx.s[1] - ctx.s[0])
    s = np.interp(shapely.line_locate_point(line, at), cumulative(ctx.xy), ctx.s)
    p = shapely.get_coordinates(at)

    def beside(s, p):
        """The height there by the loop's stretch at `s`, and how far past its edge that is."""
        e, n = p.T
        heading = np.interp(s, ctx.s, np.unwrap(ctx.heading))
        left = (-np.sin(heading) * (e - np.interp(s, ctx.s, ctx.xy[:, 0]))
                + np.cos(heading) * (n - np.interp(s, ctx.s, ctx.xy[:, 1])))
        fall = np.where(left > 0, np.interp(s, ctx.s, ctx.slope_left), np.interp(s, ctx.s, ctx.slope_right))
        half = np.where(left > 0, np.interp(s, ctx.s, ctx.half_left), np.interp(s, ctx.s, ctx.half_right))
        return np.interp(s, ctx.s, ctx.z) - fall * np.abs(left), np.maximum(np.abs(left) - half, 0.0)

    z, out = beside(s, p)
    off = np.flatnonzero(out > 0)
    if not len(off):
        return z
    # The other stretch: the nearest station that's further round the loop than the ground between them could be.
    reach = BETWEEN_M + 2 * float(max(ctx.half_left.max(), ctx.half_right.max()))
    apart, near = cKDTree(ctx.xy[:-1]).query(p[off], k=min(int(4 * reach / step), len(ctx.xy) - 1),
                                             distance_upper_bound=reach)
    apart, near = apart.reshape(len(off), -1), near.reshape(len(off), -1)
    away = np.abs(near * step - s[off, None])
    away = np.where(np.isfinite(apart) & (np.minimum(away, ctx.length - away) > 2 * reach), apart, np.inf)
    k = away.argmin(axis=1)
    found = np.isfinite(away[np.arange(len(off)), k])
    off, there = off[found], near[found, k[found]] * step
    z_there, out_there = beside(there, p[off])
    gap = out[off] + out_there
    x = np.clip(out[off] / np.maximum(gap, 1e-6), 0.0, 1.0)
    x = x * x * (3 - 2 * x) * _near(gap - LOOP_EASE_M, BETWEEN_M - LOOP_EASE_M)
    z[off] += x * (z_there - z[off])
    return z


def _stretch(on: np.ndarray) -> np.ndarray:
    """The stations a closed line's mask holds, in one piece even where it runs over the line's join."""
    at = np.flatnonzero(on)
    gap = np.flatnonzero(np.diff(at) > 1)
    return np.concatenate([at[gap[0] + 1:], at[:gap[0] + 1]]) if len(gap) else at


def build(records: list[dict], ctx: Context) -> Built:
    """What the links' road looks like: the ground itself is cut by the pipeline (`patches`)."""
    if not any(p.material == SEAL for p in ctx.patches):
        return Built()
    return Built(materials={SEAL: Material(SEAL, SEAL, properties={
        "ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.05, "ksSpecularEXP": 20.0})},
        textures={SEAL: textures.asphalt()})


def plan(venue: Venue, ctx: Context) -> list[dict]:
    """A record for each layout, driven the way the track is raced: its key and name, its link, and the cones across
    the pieces it doesn't use. Nothing for a track with one layout."""
    found = walks(venue, ctx)
    if len(found) < 2:
        return []
    parted = {w.key: pieces(w, ctx) for w in found if w.swap is not None}
    records = []
    for w in found:
        cones = []
        if parted.get(w.key) is not None:  # its own link is driven and what that replaces isn't; no other link is
            cones += _cones(parted[w.key]["loop"])
        for piece in _closed_links(w, found, ctx):
            cones += _cones(piece)
        rec = {"layout": w.key, "name": w.name, "cones": cones, "estimated": bool(cones),
               "length_m": round(float(line(w, ctx).s[-1]), 1)}
        if w.swap is not None:
            rec |= {"way": w.swap.way, "leave_m": round(w.swap.leave_m, 1), "join_m": round(w.swap.join_m, 1)}
        records.append(rec)
    return records


def layout(ctx: Context, lay: Layout) -> Built:
    """The cones of one layout, whichever way it's driven, in that layout's KN5 alone."""
    key = lay.key.removesuffix(REVERSE)
    record = next((r for r in ctx.records.get("layouts", []) if r["layout"] == key), None)
    if record is None or not record["cones"]:
        return Built()
    at = np.array(record["cones"], dtype=float)
    return Built(meshes=[_cone_mesh(at, np.asarray(ctx.ground(at[:, 0], at[:, 1]), dtype=float), ctx.frame)],
                 materials={MATERIAL: Material(MATERIAL, TEXTURE, properties={
                     "ksAmbient": 0.4, "ksDiffuse": 0.5, "ksSpecular": 0.05, "ksSpecularEXP": 20.0})},
                 textures={TEXTURE: _texture()}, records=[record])


def _texture() -> Image.Image:
    """A cone from its tip (top) to its foot: orange with one white band."""
    im = Image.new("RGB", (64, 64), ORANGE)
    im.paste(WHITE, (0, 20, 64, 38))
    return im


def _cone_mesh(at: np.ndarray, z: np.ndarray, frame) -> Mesh:
    a = np.linspace(0, 2 * np.pi, CONE_SIDES + 1)
    ring = np.column_stack([np.cos(a), np.sin(a)])
    top, foot = 0.12 * CONE_BASE_M, 0.38 * CONE_BASE_M  # radii
    rise = (foot - top) / CONE_HEIGHT_M
    base = CONE_BASE_M / 2 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
    plan_xy = np.vstack([ring * top, ring * foot, base])
    up = np.concatenate([np.full(len(a), CONE_HEIGHT_M), np.full(len(a), 0.03), np.full(4, 0.03)])
    v = np.concatenate([np.full(len(a), 0.02), np.full(len(a), 0.98), np.full(4, 0.98)])
    side = np.column_stack([ring[:, 0], np.full(len(a), rise), -ring[:, 1]]) / np.hypot(1, rise)  # AC axes
    normals = np.vstack([side, side, np.tile([0.0, 1.0, 0.0], (4, 1))])
    k, m = np.arange(CONE_SIDES), len(a)
    tri = np.vstack([np.column_stack([k, k + m, k + m + 1]), np.column_stack([k, k + m + 1, k + 1]),
                     [[2 * m, 2 * m + 1, 2 * m + 2], [2 * m, 2 * m + 2, 2 * m + 3]]])
    size = len(plan_xy)
    pos = [frame.to_ac(e + plan_xy[:, 0], n + plan_xy[:, 1], h + up) for (e, n), h in zip(at, z)]
    count = len(at)
    return Mesh("RACECONES_0", MATERIAL, np.vstack(pos).astype(np.float32),
                np.tile(normals, (count, 1)).astype(np.float32),
                np.tile(np.column_stack([np.full(size, 0.5), v]), (count, 1)).astype(np.float32),
                np.vstack([tri + i * size for i in range(count)]).astype(np.int64))
