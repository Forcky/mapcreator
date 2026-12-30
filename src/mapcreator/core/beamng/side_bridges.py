"""Bridges on the roads beside the route, for a game where they're open from end to end.

An ordinary track closes them a few metres in, so only a bridge over the route itself is drawn there. Here a car drives on, and
the ground under a bridge is what the height data has: the bed of the creek, or the cutting.

**Where it's carried** (`find`). A deck runs from bank to bank. The map's own ends of a bridge can be a little way down the bank,
so it's followed out along the road that goes on from it, to where the ground levels off, and past the bank's own lip. Bridges
that go on from one another are one, and where several meet in the air, their heights there come from all their banks. The deck's
top is a string pulled tight over the ground between its two ends, so nothing comes up through it. Where that's nowhere much over
the ground, the height data has the bridge's own top in it, and the road is drawn on the ground as any other.

**What goes under it** (`over_roads`). The ground's heights have no cutting and no viaduct in them, so many a bridge in a town would lie on
the road it goes over. It's lifted clear of that, or is level with it where there's no length for a ramp: a car gets over a road that
lies on the ground, and wedges under a deck that's a little too low.

**What's drawn** (`pieces`): the generic bridge of `core.decks`, a concrete deck with a barrier along each side but where another
road comes onto it, and columns under a long one, none on a road or a bridge below. The asphalt is its top alone, level with the ground at both
ends: a tyre is pressed a few centimetres into what it rolls on, and a face there that looks down pushes it further down. As a thin
box, the asphalt burst all four tyres of a car at 35 km/h."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np
import shapely
from scipy import ndimage

from mapcreator.core import decks

LEAST_GAP_M = 0.7  # a deck nowhere this far over the ground isn't drawn
REACH_M = 25.0  # how far past a bridge's mapped end its bank is looked for
BANK_SLOPE, BANK_M = 0.2, 2.0  # ground that climbs more than this over so many metres is still the bank
# On a motorway anything as steep as this is the bank, however far out: the height data has the bridge taken off and its bank drawn out.
EVEN_SLOPE, EVEN_REACH_M = 0.07, 50.0
LIP_M, LIP_COST = 6.0, 0.01  # past that, how far to a gentler end, and how much gentler for each metre further
STRAIGHT_ON_DEG = 50.0
STEP_M = 1.0
LEAST_STEP, ROUNDINGS = 0.2, 60  # an edge goes on by this much of its middle's step at least, after so many goes at rounding a corner
LIFT_M = 0.05  # the deck over the ground it's pulled tight across
SEAL_M, UNDER_M = 0.03, 0.02  # the asphalt over that, and the concrete under it
UP_OVER_M = 6.0  # both come up over so much of it: within 2 m a car felt a bump at the start of a bridge
BESIDE_M = 0.25  # between a lane's edge and the barrier
PAST_EDGE_M, LEDGE_M, OVER_BARRIER_M, DROP_M = 0.5, 0.5, 1.5, 1.0  # beside a deck's edge, what's level with it, what a barrier would stand up into, and a fall
ON_M = 5.0  # a deck that the map's edge cuts off goes on this far past the end of its road, with room for a car to stop
BANK_OUT_M, BANK_DOWN_M = 3.0, 2.0  # and so is a bank that's this far down, this much further out
TAPER, STRAIGHT_ON = 12.0, 0.87  # metres along for each metre a deck narrows by, from a wider road that goes on to it: within 30 degrees of its line
PARTED_M, PARTED_BY_M, UNDER_TAPER_M = 15.0, 0.1, 0.004  # where two that part are compared, and by how much
BETWEEN_M = 15.0  # two decks with no more of a road on the ground between them than this meet
LAST_M = 1.0  # two points of a road are no nearer than this where the map ends
MEET_M, PAST_END_M = 1.0, 8.0  # where two ends are one point, and how far a deck goes on over the road past its own end
LAP_M, LAPPED_M = 0.05, 1.5  # two that meet at an angle go on under each other by this more than the gap at their edges, and by this at most
FAR_M = 20.0  # as far as a taper and half a road reach
IN_LANE_M = 0.3  # a barrier this far into another road's lanes is in the way
OFF_LANES_M = 0.75  # and this far from the lanes of a road that comes onto it, a barrier ends: a car hit one that ended at their edge
LEAST_BARRIER_M = 2.0  # a barrier shorter than this, with nothing at either end of it, is only in the way
DEPTH_M = 0.8  # an estimate, as the spans are
CLEAR_M = (4.6, 3.8, 3.0)  # the room under a deck lifted over a road: for any truck, for most, or else for a car
SHORT_M = 15.0  # less of a bridge than this isn't one, between two places where it's on the ground
WEDGED_M, MEETS_M = 2.5, 0.2  # a car or a van wedges under a deck with less room, and a wheel feels a step of more than this
STEEPEST, CREST_M, EASE_M = 1 / 6, 75.0, 12.0  # no steeper than this, how tight its crest is, and how long the curve at its foot
PIER_EVERY_M, PIER_GAP_M, PIER_OFF_M = 20.0, 2.5, 1.5  # columns this far apart, where the ground is so far below, and off a road


@dataclass(frozen=True, eq=False)
class Way:
    """A mapped road: its `line` in plan, the map's `nodes` along it, one a point, and how wide it is."""
    line: np.ndarray
    nodes: tuple[int, ...]
    width: float
    bridge: bool = False
    cut: int | None = None  # the node it has where the map's edge cuts it off
    even: bool = False  # a motorway, which is never steep


@dataclass(eq=False)
class Bridge:
    line: np.ndarray  # in plan
    top: np.ndarray  # the height of its road at each point
    width: float  # its road's
    gap: np.ndarray  # how far it is over the ground there
    ways: list[int]  # which ways are on it, by their place in the list
    onto: list[int]  # and those it goes on to
    open_to: shapely.Geometry  # the other roads and decks that it meets, in plan: no barrier stands on one
    floor: np.ndarray  # as low as it can be: the ground, or clear of the water
    level: list[tuple[float, float]] = field(default_factory=list)  # from where to where along it it's level with a road that it crosses
    last: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))  # where the map's edge cuts it off
    s: np.ndarray = field(init=False)

    def __post_init__(self):
        self.s = _along(self.line)

    @property
    def needed(self) -> bool:
        """Whether it's far enough over the ground somewhere, or over water: the height data has the top of any other in it."""
        return bool(self.gap.max() >= LEAST_GAP_M or (self.floor > self.top - self.gap + LIFT_M).any())

    def height(self, xy: np.ndarray, off_m: float = 1.0) -> np.ndarray:
        """Its road's height at points on it, NaN for one further than `off_m` from its middle line."""
        line, at = shapely.LineString(self.line), shapely.points(np.asarray(xy, float)[:, :2])
        return np.where(shapely.distance(line, at) <= off_m, np.interp(shapely.line_locate_point(line, at), self.s, self.top), np.nan)


def carrying(bridges: Sequence[Bridge]) -> dict[int, list[Bridge]]:
    """The decks that each way is on: its own first, then those that go on to it from its ends. One can have both, as a freeway has
    whose deck another's meets at a fork: with the other alone, it was drawn on the ground under its own."""
    out: dict[int, list[Bridge]] = {}
    for which in ("ways", "onto"):
        for b in bridges:
            for i in getattr(b, which):
                if b not in out.setdefault(i, []):
                    out[i].append(b)
    return out


def _along(line: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])


def _on_it(s: np.ndarray) -> np.ndarray:
    """How much of its height over the ground a deck has at places so far along it: none at its ends."""
    return np.clip(np.minimum(s, s[-1] - s) / UP_OVER_M, 0, 1)


def across_ends(bridges: Sequence[Bridge]) -> shapely.Geometry:
    """A line across each end of the bridges, as wide as they are."""
    lines = []
    for b in bridges:
        for end, by in ((0, 1), (-1, -2)):
            way = (b.line[by] - b.line[end]) / max(math.dist(b.line[by], b.line[end]), 1e-9)
            lines.append(b.line[end] + np.outer((-0.5, 0.5), (-way[1], way[0])) * _wide(b.width))
    return shapely.union_all(shapely.linestrings(lines)) if lines else shapely.MultiLineString()


def _rounded(line: np.ndarray, width: float) -> np.ndarray:
    """Points evenly along a deck's middle, its corners rounded until neither edge doubles back on itself there: a fold has a face
    that looks down under one that looks up."""
    s = _along(line)
    to = np.linspace(0, s[-1], max(math.ceil(s[-1] / STEP_M), 1) + 1)
    line = np.column_stack([np.interp(to, s, line[:, k]) for k in (0, 1)])
    for _ in range(ROUNDINGS):
        ahead = np.diff(line, axis=0)
        least = LEAST_STEP * np.einsum("ij,ij->i", ahead, ahead)
        if all((np.einsum("ij,ij->i", np.diff(decks.offset(line, side * width / 2), axis=0), ahead) >= least).all() for side in (1, -1)):
            break
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    return line


def cut_off(way: Way, box: shapely.Polygon, name: int) -> Way | None:
    """What of a bridge is inside the `box`, where only one end of it is: it goes on over the map's edge, to a node called `name`. On the
    ground the road dropped off its bank there, and a motorway with such a step in it is closed for miles back."""
    line, nodes = way.line, way.nodes
    within = [box.covers(shapely.Point(p)) for p in (line[0], line[-1])]
    if sum(within) != 1:
        return None
    line, nodes = (line, nodes) if within[0] else (line[::-1], nodes[::-1])
    out = next((k for k, p in enumerate(shapely.points(line)) if not box.covers(p)), len(line))
    edge = shapely.intersection(shapely.LineString(line[out - 1:out + 1]), box.exterior)
    if edge.is_empty:
        return None
    inside = np.vstack([line[:out], shapely.get_coordinates(edge)[:1]])
    if math.dist(inside[-1], inside[-2]) < LAST_M:
        inside, nodes = np.delete(inside, -2, axis=0), nodes[:out - 1]
    if len(inside) < 2:
        return None
    inside, nodes = (inside, (*nodes[:out], name)) if within[0] else (inside[::-1], (name, *nodes[:out][::-1]))
    return replace(way, line=inside, nodes=nodes, bridge=True, cut=name)


def _wide(width: float) -> float:
    """How wide a road's deck is, its barriers on it."""
    return width + 2 * (BESIDE_M + decks.style.PARAPET_W)


def tight(s: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The heights of a string pulled tight over `z` between its two ends."""
    kept = [0]
    for i in range(1, len(s)):
        while len(kept) > 1:
            a, b = kept[-2], kept[-1]
            if (z[b] - z[a]) * (s[i] - s[a]) > (z[i] - z[a]) * (s[b] - s[a]):
                break
            kept.pop()
        kept.append(i)
    return np.interp(s, s[kept], z[kept])


def lifted(b: Bridge, over: np.ndarray, road_z: np.ndarray, clear_m: float = CLEAR_M[0]) -> Bridge | None:
    """The bridge with its deck `clear_m` above a road of the heights `road_z` at its points `over`, its ends where they are and as
    steep as they were. None where that takes too steep a ramp."""
    n = math.ceil(b.s[-1]) + 1
    s, was = (t := np.linspace(0, b.s[-1], n)), np.interp(t, b.s, b.top)
    ease = math.ceil(EASE_M / 2 / s[1])
    if n < 4 * ease:
        return None
    crest = (road_z + DEPTH_M + clear_m + EASE_M ** 2 / (24 * CREST_M))[:, None] - (s - b.s[over][:, None]) ** 2 / (2 * CREST_M)
    top, inner = was.copy(), slice(ease, n - ease)
    need = np.maximum(was, crest.max(axis=0))[inner]
    need[[0, -1]] = was[inner][[0, -1]]
    top[inner] = tight(s[inner], need)
    if np.abs(np.diff(top)).max() > STEEPEST * s[1]:
        return None
    # A foot as sharp as the string's throws a car: the mean of so many metres is a curve, which leaves the ends as they are.
    ends = 2 * top[0] - top[ease:0:-1], 2 * top[-1] - top[-2:-ease - 2:-1]
    eased = ndimage.uniform_filter1d(np.concatenate([ends[0], top, ends[1]]), 2 * ease + 1)[ease:n + ease]
    up = np.maximum(np.interp(b.s, s, eased), b.top)
    return replace(b, top=up, gap=b.gap + up - b.top)


class Crossed(NamedTuple):
    """Another road where a bridge goes over it, or comes to it at a node of both."""
    s: float  # how far along the bridge
    half: float  # half as wide as it is there, and a metre
    z: float  # how high it is
    way: int
    ground: bool  # it lies on the ground, where the bridge can come down to it
    meets: bool = False


def _level_with(b: Bridge, down: Sequence[Crossed]) -> Bridge | None:
    """The bridge on the ground where it comes to each of the roads `down`, and pulled tight from there on as from a bank. None
    where that's too steep."""
    top, on = b.top.copy(), np.zeros(len(b.s), bool)
    for c in down:
        on |= np.abs(b.s - c.s) < c.half
    ground = b.floor + LIFT_M
    top[on] = ground[on]
    fixed = np.flatnonzero(on | np.isin(np.arange(len(top)), (0, len(top) - 1)))
    for a, z in itertools.pairwise(fixed):
        if z - a > 1:
            between = ground[a:z + 1].copy()
            between[[0, -1]] = top[[a, z]]
            top[a:z + 1] = tight(b.s[a:z + 1], between)
    near = ndimage.binary_dilation(on, iterations=round(EASE_M / 2)) & (np.arange(len(top)) % (len(top) - 1) != 0)
    top[near] = np.maximum(ndimage.uniform_filter1d(top, 2 * round(EASE_M / 4) + 1, mode="nearest"), ground)[near]
    if (np.abs(np.diff(top)) > np.maximum(STEEPEST * np.diff(b.s), np.abs(np.diff(b.top)) + 0.01)).any():
        return None
    return replace(b, top=top, gap=np.maximum(b.gap + top - b.top, 0))


def _raised(b: Bridge, over: np.ndarray, z: float, down: Sequence[Crossed]) -> Bridge:
    """The bridge with room over a road at its points `over`, as much as there's length for between the places where it's `down`."""
    held = np.flatnonzero(np.any([np.abs(b.s - c.s) < c.half for c in down], axis=0)) if down else np.zeros(0, int)
    first, last = max(held[held < over[0]], default=0), min(held[held > over[-1]], default=len(b.s) - 1)
    part = slice(first, last + 1)
    one = replace(b, line=b.line[part], top=b.top[part], gap=b.gap[part], floor=b.floor[part])
    for clear in CLEAR_M:
        if (higher := lifted(one, over - first, np.full(len(over), z), clear)) is not None:
            top, gap = b.top.copy(), b.gap.copy()
            top[part], gap[part] = higher.top, higher.gap
            return replace(b, top=top, gap=gap)
    return b


def _beside(b: Bridge, line: shapely.LineString, width: float, way: int) -> list[Crossed]:
    """Where the bridge's lanes lie on those of a road on the ground that leaves it at one of its ends, or that it leaves: a fork at a
    flat angle. A deck that rose from the fork on had its side in the other road's lane."""
    near, out = shapely.distance(line, shapely.points(b.line)) < (b.width + width) / 2 + BESIDE_M + OFF_LANES_M, []
    for along, at in ((near, b.s), (near[::-1], b.s[::-1])):
        far = at[0 if along.all() else int(np.argmin(along))]
        if EASE_M < abs(far - at[0]) < b.s[-1] / 2:
            out.append(Crossed((at[0] + far) / 2, abs(far - at[0]) / 2 + 0.01, 0.0, way, True, True))
    return out


def _clear(b: Bridge, others: Sequence[Crossed], lift: bool = True, forks: Sequence[Crossed] = ()) -> tuple[Bridge, list[Crossed]]:
    """The bridge with room for a car under it at each road that it crosses, or level with it: lifted where that can be, and else
    down on the ground, where a car gets over what it would wedge under. It's on the ground at its `forks` too, unless what's between
    them is too steep for that. Returns the roads on the ground that it's level with too."""
    def room(of: Bridge, c: Crossed) -> float:
        over = np.abs(of.s - c.s) < c.half
        return float(of.top[over].min() if over.any() else np.interp(c.s, of.s, of.top)) - c.z

    def wedges(of: Bridge, c: Crossed) -> bool:
        if c.meets:
            return abs(room(of, c)) > MEETS_M
        over = np.abs(of.s - c.s) < c.half
        return room(of, c) < WEDGED_M + DEPTH_M and bool((of.top[over] - (of.floor[over] if c.ground else c.z) > MEETS_M).any())

    todo, left, down, base = [c for c in others if lift and not c.meets], list(others), [], b
    for c in forks:
        if (lower := _level_with(b, [*down, c])) is not None:
            base = lower
            down.append(c)
    forks = [*down]
    while True:
        up = base
        for c in sorted(todo, key=lambda c: -min(c.s, b.s[-1] - c.s)):
            over = np.flatnonzero(np.abs(up.s - c.s) < c.half)
            if len(over) and room(up, c) < CLEAR_M[0] + DEPTH_M:
                up = _raised(up, over, c.z, down)
        bad = [c for c in left if wedges(up, c)]
        if not bad:
            return up, forks + [c for c in others if c.ground and room(up, c) < WEDGED_M + DEPTH_M and not wedges(up, c)]
        worst = min(bad, key=lambda c: (not c.meets, room(up, c)))
        if worst.ground and room(base, worst) < WEDGED_M + DEPTH_M and (lower := _level_with(b, [*down, worst])) is not None:
            base = lower
            down.append(worst)
            left.remove(worst)
            todo = [c for c in todo if c is not worst]
        elif todo and room(up, worst) > room(base, worst) + MEETS_M:
            todo.remove(min(todo, key=lambda c: abs(c.s - worst.s)))
        else:
            left.remove(worst)


def _stretches(b: Bridge, level: Sequence[Crossed], theirs: Sequence[shapely.Geometry]) -> list[tuple[float, float]]:
    """From where to where along the bridge its lanes lie on those of the roads it's `level` with. A stretch of bridge too short to
    stand between two of them, or at its end, is part of them."""
    line, out = shapely.LineString(b.line), []
    for c, road in zip(level, theirs):
        parts = shapely.get_parts(shapely.intersection(shapely.buffer(line, b.width / 2, cap_style="flat"), road))
        at = shapely.Point(shapely.line_interpolate_point(line, c.s))
        here = shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(min(parts, key=at.distance)))) if len(parts) else np.array([c.s])
        out.append((min(here.min(), c.s - c.half), max(here.max(), c.s + c.half)))
    joined: list[tuple[float, float]] = []
    for a, z in sorted(out):
        a, z = 0.0 if a < SHORT_M else a, float(b.s[-1]) if z > b.s[-1] - SHORT_M else z
        if joined and a - joined[-1][1] < SHORT_M:
            a, z = joined[-1][0], max(z, joined.pop()[1])
        joined.append((float(a), float(z)))
    return joined


def on_the_ground(b: Bridge, way: Way, name: Callable[[], int]) -> list[Way]:
    """One of the bridge's ways, cut where the bridge is `level` with the roads it crosses: there it's a road on the ground. `name`
    gives a new node, for each place where it's cut."""
    on, line = shapely.LineString(b.line), shapely.LineString(way.line)
    ends = shapely.line_interpolate_point(on, [e for stretch in b.level for e in stretch])
    cuts = [float(shapely.line_locate_point(line, p)) for p in ends if line.distance(p) < 1.0]
    cuts = sorted(c for c in cuts if 1.0 < c < line.length - 1.0)
    s, out = _along(way.line), []
    first = (way.line[0], way.nodes[0])
    for a, z in itertools.pairwise([0.0, *cuts, line.length]):
        last = (shapely.get_coordinates(line.interpolate(z))[0], name()) if z < line.length else (way.line[-1], way.nodes[-1])
        inside = [k for k in range(1, len(s) - 1) if a < s[k] < z]
        middle = float(shapely.line_locate_point(on, line.interpolate((a + z) / 2)))
        out.append(Way(np.array([first[0], *way.line[inside], last[0]]), (first[1], *(way.nodes[k] for k in inside), last[1]), way.width,
                       not any(p <= middle <= q for p, q in b.level), way.cut if way.cut in (first[1], last[1]) else None, way.even))
        first = last
    return out


def over_roads(found: Sequence[Bridge], ways: Sequence[Way], layers: Sequence[int], height: Callable[[np.ndarray], np.ndarray],
               left: set[int], lift: bool = True) -> list[Bridge]:
    """The bridges, each lifted clear of the other `ways` that it crosses, on ground of this `height` or on a bridge of a lower
    layer, or level with them where there's no length for that. The heights are the ground's, with neither a cutting nor a viaduct in
    them: 58 of Brisbane's 83 such crossings had no room for a truck, and 30 none for a car. `left`: the ways that aren't looked at.
    Without `lift` they're level with what they'd have to be lifted over."""
    lines = np.array([shapely.LineString(w.line) for w in ways], dtype=object)
    tree, done, out = shapely.STRtree(lines), {}, list(found)
    up = {i for b in found for i in b.ways}
    for k in 2 * sorted(range(len(found)), key=lambda k: max(layers[i] for i in found[k].ways)):  # twice: two may each be over the other
        b, line = found[k], shapely.LineString(found[k].line)
        if not left & set(b.ways):
            own, others, forks = {n: xy for i in b.ways for n, xy in zip(ways[i].nodes, ways[i].line)}, [], []
            for i in set(tree.query(line, predicate="intersects").tolist()) - set(b.ways) - left:
                if i in up and i not in done:
                    continue
                meets = own.keys() & set(ways[i].nodes)
                if meets and i not in up:
                    forks += [c for c in _beside(b, lines[i], ways[i].width, i)
                              if (b.floor - height(b.line))[np.abs(b.s - c.s) < c.half].max() < MEETS_M]  # not over water
                for p in [shapely.Point(own[n]) for n in meets] or shapely.get_parts(shapely.intersection(lines[i], line)):
                    at = float(shapely.line_locate_point(line, p))
                    over = i not in up or layers[min(b.ways, key=lambda j: lines[j].distance(p))] > layers[i]  # what's no bridge of ours is on the ground
                    if p.geom_type != "Point" or (min(at, b.s[-1] - at) < EASE_M if meets else not over):
                        continue
                    xy = np.array([[p.x, p.y]])
                    z = float((done[i].height(xy, 3.0) if i in up else height(xy))[0])
                    if np.isfinite(z):
                        others.append(Crossed(at, ways[i].width / 2 + 1, z, i, i not in up, bool(meets)))
            out[k], level = _clear(b, others, lift, forks)
            if level:
                theirs = [shapely.buffer(lines[c.way], ways[c.way].width / 2 + 1) for c in level]
                out[k] = replace(out[k], open_to=shapely.union_all([b.open_to, *theirs]), level=_stretches(b, level, theirs))
        done |= dict.fromkeys(found[k].ways, out[k])
    return out


def higher(one: Bridge, other: Bridge) -> bool:
    """Whether a bridge is over another where they're nearest to each other."""
    at = shapely.get_coordinates(shapely.shortest_line(shapely.LineString(one.line), shapely.LineString(other.line)))
    return bool(one.height(at[:1])[0] > other.height(at[1:])[0])


def _outward(way: Way, node: int) -> np.ndarray:
    return way.line if way.nodes[0] == node else way.line[::-1]


def _heading(line: np.ndarray, over_m: float = 5.0) -> np.ndarray:
    s = _along(line)
    to = np.array([np.interp(min(over_m, s[-1]), s, line[:, k]) for k in (0, 1)])
    return (to - line[0]) / max(math.dist(to, line[0]), 1e-9)


def _straight_on(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether two ways that head off so from a node are one road through it."""
    return bool(one @ other <= -math.cos(math.radians(STRAIGHT_ON_DEG)))


def _chains(ways: Sequence[Way], ending: dict[int, list[int]]) -> list[list[int]]:
    """Bridges that go on from one another, in order. Two that a road on the ground forks into aren't one: their heads lie side by
    side, and it's the road that each goes on from."""
    left, out = {i for i, w in enumerate(ways) if w.bridge}, []
    while left:
        chain = [left.pop()]
        for ahead in (True, False):
            node = ways[chain[0]].nodes[-1 if ahead else 0]
            while True:
                more = [i for i in ending[node] if i in left]
                if len(more) != 1 or sum(ways[i].bridge for i in ending[node]) != 2 or len(ending[node]) > 2 and not _straight_on(
                        *(_heading(_outward(ways[i], node)) for i in ending[node] if ways[i].bridge)):
                    break
                left.discard(more[0])
                chain.insert(len(chain) if ahead else 0, more[0])
                far = ways[more[0]].nodes
                node = far[-1] if far[0] == node else far[0]
        out.append(chain)
    return out


def _past_the_lip(z: np.ndarray, t: np.ndarray, first: int, slope: float) -> float:
    """Where, from the place `first` on, a deck that comes up at `slope` goes over to the ground with the least bend up: the end
    of a bridge can lie in a dip, and a car would hit the far side of it. `z`: the ground's height every half metre along the
    road, `t` how far out the places are that the deck may end at, the first of them."""
    those = range(first, min(first + int(2 * LIP_M), len(t) - 1) + 1)
    bend = np.array([max(z[k + 2] - z[k], z[k + 4] - z[k + 2], slope) - slope for k in those])
    return float(t[first + int((bend + LIP_COST * 0.5 * np.arange(len(bend))).argmin())])


def _up_to_the_next(past: dict[tuple[int, int], tuple[int, np.ndarray, float]], ways: Sequence[Way], height: Callable[[np.ndarray], np.ndarray],
                    joined: set[int]) -> None:
    """Has two decks that go on over the same road, towards each other, meet where no more than `BETWEEN_M` of it is left: at the highest
    place there. The ground between was off both of them, and cars took a step of 16 cm up on to the second one (North Quay in Brisbane).
    Not over a junction, at one of the nodes that are `joined`."""
    by_road: dict[int, list[tuple[int, int]]] = {}
    for key, (on, _, _) in past.items():
        by_road.setdefault(on, []).append(key)
    for on, keys in by_road.items():
        if len(keys) != 2 or np.array_equal(past[keys[0]][1][0], past[keys[1]][1][0]):
            continue
        (_, path, one), (_, _, other) = (past[key] for key in keys)
        s = _along(path)
        low, high = sorted((one, s[-1] - other))
        there = ways[on].nodes if np.array_equal(ways[on].line[0], path[0]) else ways[on].nodes[::-1]
        if high - low > BETWEEN_M or any(low < at < high and n in joined for n, at in zip(there, s)):
            continue
        q = np.linspace(low, high, max(int(high - low), 1) + 1)
        z = height(np.column_stack([np.interp(q, s, path[:, k]) for k in (0, 1)]))
        meet = float(q[(z - np.interp(q, q[[0, -1]], z[[0, -1]])).argmax()])
        past[keys[0]], past[keys[1]] = (on, path, meet), (on, path[::-1], s[-1] - meet)


def find(ways: Sequence[Way], height: Callable[[np.ndarray], np.ndarray], held: dict[int, tuple[float, float]] | None = None,
         least: Callable[[np.ndarray], np.ndarray] | None = None) -> list[Bridge]:
    """The decks that the bridges among `ways` need over ground of this `height`. `held`: the height and half the width of the road
    at the nodes where a way meets one that isn't among them. `least`: how low a deck may be over water, and -inf where there's none."""
    held, used = held or {}, Counter(n for w in ways for n in set(w.nodes))
    ending: dict[int, list[int]] = {}
    for i, w in enumerate(ways):
        for n in {w.nodes[0], w.nodes[-1]}:
            ending.setdefault(n, []).append(i)
    chains: list[tuple[list[int], np.ndarray, tuple[int, ...]]] = []
    past: dict[tuple[int, int], tuple[int, np.ndarray, float]] = {}  # by chain and end: the road it goes on over, from there, and how far
    for chain in _chains(ways, ending):
        line, nodes = ways[chain[0]].line, ways[chain[0]].nodes
        if len(chain) > 1 and nodes[-1] not in (ways[chain[1]].nodes[0], ways[chain[1]].nodes[-1]):
            line, nodes = line[::-1], nodes[::-1]
        for i in chain[1:]:
            more = _outward(ways[i], nodes[-1])
            line = np.vstack([line, more[1:]])
            nodes = nodes + (ways[i].nodes[1:] if ways[i].nodes[0] == nodes[-1] else ways[i].nodes[::-1][1:])
        chains.append((chain, line, nodes))
        for end in (0, -1):
            node, back = nodes[end], _heading(line if end == 0 else line[::-1])
            others = [i for i in ending[node] if i not in chain]
            along = {i: _outward(ways[i], node) for i in others}
            on = min(others, key=lambda i: float(_heading(along[i]) @ back), default=None)
            # Another deck that starts there is as high there as this one: it goes no further. On over that, it was half a metre off it.
            if node in held or on is None or ways[on].bridge or not _straight_on(_heading(along[on]), back):
                continue
            path, there = along[on], ways[on].nodes if ways[on].nodes[0] == node else ways[on].nodes[::-1]
            s = _along(path)
            # Not as far as the next junction, which its barriers would close.
            stop = next((s[k] - ways[on].width / 2 - 3 for k in range(1, len(there)) if used[there[k]] > 1 or there[k] in held), s[-1])
            most, reach = (EVEN_SLOPE, EVEN_REACH_M) if ways[on].even else (BANK_SLOPE, REACH_M)
            t = np.arange(0, max(min(stop, reach, s[-1]), 0) + 1e-6, 0.5)
            on_t = np.append(t, t[-1] + np.arange(0.5, BANK_M + 0.1, 0.5))
            z = height(np.column_stack([np.interp(on_t, s, path[:, k]) for k in (0, 1)]))
            level = np.flatnonzero(z[len(on_t) - len(t):] - z[:len(t)] < most * BANK_M)
            # Past the last of the bank: the map's bridge can end short of it, on the level by the road below.
            level = level[level > np.max(np.setdiff1d(np.arange(len(t)), level), initial=-1)]
            slope = (z[level[0]] - height(line[[-1 - end]])[0]) / max(_along(line)[-1], 1.0) if len(level) else 0.0
            to = _past_the_lip(z, t, level[0], slope) if len(level) else t[int(z[:len(t)].argmax())]
            past[len(chains) - 1, end] = on, path, float(to)
    _up_to_the_next(past, ways, height, {n for n, uses in used.items() if uses > 1} | held.keys())
    found = []
    for k, (chain, line, nodes) in enumerate(chains):
        ends, onto = [], []
        for end in (0, -1):
            on, path, to = past.get((k, end), (-1, line, 0.0))
            s = _along(path)
            ends.append(np.column_stack([np.interp(np.append(s[(s > 0) & (s < to)], to), s, path[:, j]) for j in (0, 1)]) if to else np.zeros((0, 2)))
            onto += [on] * bool(to)
        whole = np.vstack([ends[0][::-1], line, ends[1]])
        found.append((chain, nodes, _rounded(whole, _wide(max(ways[i].width for i in chain))), onto))

    # Where only bridges meet, there's no bank to go by: each such place is as high as its neighbours along them say, by how near
    # they are.
    cut = {w.cut for w in ways} - {None}  # and one that goes on over the map's edge is level, from what's known of it
    hung = sorted({nodes[end] for _, nodes, _, _ in found for end in (0, -1) if nodes[end] not in held
                   and (nodes[end] in cut or len(ending[nodes[end]]) > 1) and all(ways[i].bridge for i in ending[nodes[end]])})
    pull, known = np.zeros((len(hung), len(hung))), np.zeros(len(hung))
    tops, grounds = [], []
    for _, nodes, line, _ in found:
        grounds.append(np.array(height(line), float))
        z = grounds[-1].copy() if least is None else np.maximum(grounds[-1], least(line))
        for end in (0, -1):
            z[end] = held[nodes[end]][0] if nodes[end] in held else z[end]
        tops.append(z)
        near = 1 / max(_along(line)[-1], 1.0)
        for end, other in ((0, -1), (-1, 0)):
            if nodes[end] in hung and nodes[end] != nodes[other]:
                k = hung.index(nodes[end])
                pull[k, k] += near
                if nodes[other] in hung:
                    pull[k, hung.index(nodes[other])] -= near
                else:
                    known[k] += near * z[other]
    up = dict(zip(hung, np.linalg.lstsq(pull, known, rcond=None)[0])) if hung else {}
    fixed, more = np.zeros(len(hung), bool), pull.sum(axis=1) > 1e-9
    while (more & ~fixed).any():
        fixed |= more
        more = (pull[:, fixed] < 0).any(axis=1)
    up = {n: z for n, z, known_of in zip(up, up.values(), fixed) if known_of}  # nothing says how high the others are but the ground

    out = []
    for (chain, nodes, line, onto), z, ground in zip(found, tops, grounds):
        s, wet = _along(line), bool((z[1:-1] > ground[1:-1]).any())
        for end in (0, -1):
            ground[end] = z[end]
        for end in (0, -1):
            z[end] = max(z[end], up.get(nodes[end], -np.inf))
        top = tight(s, z)
        if (top - ground).max() < LEAST_GAP_M and not wet:
            continue
        met = [shapely.buffer(shapely.LineString(w.line), w.width / 2 + OFF_LANES_M) for i, w in enumerate(ways)
               if i not in chain and i not in onto and {nodes[0], nodes[-1]} & set(w.nodes)]
        met += [shapely.buffer(shapely.Point(line[end]), held[nodes[end]][1]) for end in (0, -1) if nodes[end] in held]
        lift = LIFT_M * _on_it(s)
        last = np.array([line[end] for end in (0, -1) if nodes[end] in cut]).reshape(-1, 2)
        out.append(Bridge(line, top + lift, max(ways[i].width for i in chain), top - ground, chain, onto, shapely.union_all(met), z, last=last))
    return out


class Asphalt:
    """Where there's a road to drive on, and how high: of each its middle, its heights and its width at every point."""

    def __init__(self, roads: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]):
        self.roads = [(shapely.LineString(line[:, :2]), _along(line[:, :2]), z, width) for line, z, width in roads]
        self._near = shapely.STRtree([shapely.buffer(line, float(width.max()) / 2 + BESIDE_M, cap_style="flat") for line, _, _, width in self.roads])

    def at(self, xy: np.ndarray, z: np.ndarray, low: float, high: float, past: float = BESIDE_M) -> np.ndarray:
        """Whether there's another road over points in plan, no further under or over the heights `z` than this. It goes on `past` the
        edge of its lanes."""
        out = np.zeros(len(xy), bool)
        k, road = self._near.query(points := shapely.points(xy), predicate="intersects")
        for i in np.unique(road):
            line, s, top, width = self.roads[i]
            here = k[road == i]
            along = shapely.line_locate_point(line, points[here])
            up = np.interp(along, s, top) - z[here]
            out[here] |= (shapely.distance(line, points[here]) < np.interp(along, s, width) / 2 + past) & (up > low) & (up < high)
        return out


def tapers(bridges: Sequence[Bridge], roads: Sequence[np.ndarray]) -> list[np.ndarray]:
    """How much wider than its road each bridge is, to its left and its right at each point. A wider road that goes on to one ends at
    the point where it starts, and the barriers stood in its outer lanes there: where three lanes go on to a deck of two and a ramp of
    one, a car in the third drove into the end of one. So a deck narrows from that road's width to its own, over `TAPER`. Of two that
    part there, each does on its outer side alone. `roads`: the others' points, each with its height and width."""
    if not bridges:
        return []
    lines = [*((b.line, b.top, b.width) for b in bridges), *((n[:, :2], n[:, 2], n[:, 3]) for n in roads if len(n) > 1)]
    ends, on, up, width = [], [], [], []
    for line, z, w in lines:
        w = np.broadcast_to(w, len(line))
        for step in (1, -1):
            way = shapely.LineString(line[::step])
            ends.append(line[::step][0])
            on.append(shapely.get_coordinates(way.interpolate(min(PARTED_M, way.length)))[0] - ends[-1])
            up.append(z[::step][0])
            width.append(w[::step][0])
    ends, on, up, width = map(np.array, (ends, on, up, width))
    where = shapely.STRtree([shapely.LineString(line) for line, _, _ in lines])
    way = on / np.maximum(np.linalg.norm(on, axis=1, keepdims=True), 1e-6)
    tree = shapely.STRtree(shapely.points(ends))
    out = []
    for i, b in enumerate(bridges):
        more, met = np.zeros((len(b.line), 2)), {i}
        middle = shapely.LineString(b.line)
        for e, step in ((2 * i, 1), (2 * i + 1, -1)):
            there = np.setdiff1d(tree.query(shapely.Point(ends[e]), "dwithin", PAST_END_M + MEET_M), [2 * i, 2 * i + 1])
            points = shapely.points(ends[there])
            at = shapely.line_locate_point(middle, points)
            level = abs(up[there] - np.interp(at, b.s, b.top)) < LEDGE_M
            at = at if step == 1 else b.s[-1] - at
            near = level & (at <= PAST_END_M) & (shapely.distance(middle, points) <= MEET_M)
            there, at = there[near], at[near]
            met |= set((there // 2).tolist())
            before, beside = way[there] @ way[e] < -STRAIGHT_ON, way[there] @ way[e] > 0.7
            by = (width[there[before]].max(initial=0.0) - b.width) / 2
            if by <= PARTED_BY_M:
                continue
            start = at[before][width[there[before]].argmax()]
            gone = (b.s if step == 1 else b.s[-1] - b.s) - start
            left, others = np.array([-way[e][1], way[e][0]]), there[beside]
            out_by = ((ends[others] + on[others] - ends[e] - on[e]) @ left)
            for side, sign in enumerate((step, -step)):
                if not (sign * out_by + (width[others] - b.width) / 2 > PARTED_BY_M).any():
                    more[:, side] = np.maximum(more[:, side], by * np.clip(1 - gone / min(by * TAPER, b.s[-1]), 0, 1))
        out.append(_with_room(b, more, lines, where, met))
    return out


def _with_room(b: Bridge, more: np.ndarray, lines: list, where: shapely.STRtree, met: set[int]) -> np.ndarray:
    """No more than there's room for beside the lanes of a road that goes by at about its height, but for those it has `met` at an end."""
    for side, sign in enumerate((1.0, -1.0)):
        k = np.flatnonzero(more[:, side] > 0)
        if not len(k):
            continue
        edge = shapely.points(decks.offset(b.line, sign * b.width / 2)[k])
        for o in set(where.query(shapely.MultiPoint(edge), "dwithin", FAR_M).tolist()) - met:
            line, z, w = lines[o]
            way, s = shapely.LineString(line), _along(line)
            along = shapely.line_locate_point(way, edge)
            by = abs(np.interp(along, s, z) - b.top[k]) < CLEAR_M[-1]
            room = shapely.distance(way, edge) - np.interp(along, s, np.broadcast_to(w, len(line))) / 2 - (_wide(b.width) - b.width) / 2
            more[k[by], side] = np.minimum(more[k[by], side], np.maximum(room[by], 0))
    return more


def tapered(b: Bridge, more: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The middle of a bridge that's `more` than its road's width, its heights and its width."""
    return decks.offset(b.line, (more[:, :1] - more[:, 1:]) / 2), b.top, b.width + more.sum(1)


def opened(bridges: Sequence[Bridge], wider: Sequence[np.ndarray]) -> list[Bridge]:
    """The bridges, each open as well to what the others that it meets at an end are `wider` by."""
    ends = [shapely.MultiPoint(b.line[[0, -1]]) for b in bridges]
    tree, out = shapely.STRtree(ends), list(bridges)
    for i in (i for i, more in enumerate(wider) if more.any()):
        line, _, width = tapered(bridges[i], wider[i])
        left, right = (decks.offset(line, side * (width / 2 + BESIDE_M)[:, None]) for side in (1, -1))
        it = shapely.make_valid(shapely.Polygon([*left, *right[::-1]]))
        for k in tree.query(ends[i], "dwithin", MEET_M):
            if k != i:
                out[k] = replace(out[k], open_to=shapely.union(out[k].open_to, it))
    return out


def laps(bridges: Sequence[Bridge]) -> list[tuple[float, float]]:
    """How far each bridge goes on past its two ends, under the next one that starts there. Each is as square at its end as a box, so where
    they meet at an angle there's a gap between them on the outer side, a wheel wide at 3 degrees."""
    ends = np.array([b.line[end] for b in bridges for end in (0, -1)]).reshape(-1, 2)
    ways = np.array([_heading(b.line if end == 0 else b.line[::-1], STEP_M) for b in bridges for end in (0, -1)]).reshape(-1, 2)
    tree, out = shapely.STRtree(shapely.points(ends)), np.zeros(len(ends))
    for i, b in enumerate(b for b in bridges for _ in range(2)):
        near = tree.query(shapely.Point(ends[i]), "dwithin", MEET_M)
        turn = [math.degrees(math.acos(np.clip(-ways[i] @ ways[k], -1, 1))) for k in near if k // 2 != i // 2]
        if turn := [t for t in turn if t < STRAIGHT_ON_DEG]:
            out[i] = min(b.width / 2 * math.tan(math.radians(max(turn))) + LAP_M, LAPPED_M)
    return [(float(a), float(z)) for a, z in out.reshape(-1, 2)]


def falls(b: Bridge, side: float, asphalt: Asphalt, ground: Callable[[np.ndarray], np.ndarray], more: np.ndarray) -> np.ndarray:
    """Where a car would fall off one side of a bridge if it had no barrier there. A road that it meets has none across it, but two that
    part at a flat angle, or pass at different heights, had none for 10 m and more where there's nothing beside them. `more`: how much
    wider than its road it is on that side."""
    wide = _wide(b.width)
    edge, out, further = (decks.offset(b.line, side * (off + more[:, None]))
                          for off in ((wide - decks.style.PARAPET_W) / 2, wide / 2 + PAST_EDGE_M, wide / 2 + PAST_EDGE_M + BANK_OUT_M))
    down = (b.top - ground(out) > DROP_M) | (b.top - ground(further) > BANK_DOWN_M) & ~asphalt.at(further, b.top, -LEDGE_M, LEDGE_M)
    return ~asphalt.at(edge, b.top, -LEDGE_M, OVER_BARRIER_M) & ~asphalt.at(out, b.top, -LEDGE_M, LEDGE_M) & down


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    """From where to where it's so, two points and more at a time."""
    on = np.concatenate([[False], on, [False]])
    return [(k, end) for k, end in np.flatnonzero(on[1:] != on[:-1]).reshape(-1, 2).tolist() if end - k > 1]


def _gone_on(b: Bridge, more: np.ndarray) -> tuple[Bridge, np.ndarray, list[int]]:
    """A bridge a little further on past each end where the map's edge cuts it off in the air, and which ends those are."""
    shut = [end for end in (0, -1) if b.gap[end] >= LEAST_GAP_M and any(math.dist(b.line[end], p) < 0.1 for p in b.last)]
    for end in shut:
        at, by = (0, 1) if end == 0 else (len(b.line), -2)
        out = b.line[end] - b.line[by]
        b = replace(b, line=np.insert(b.line, at, b.line[end] + ON_M * out / math.hypot(*out), axis=0),
                    **{k: np.insert(getattr(b, k), at, getattr(b, k)[end]) for k in ("top", "gap", "floor")})
        more = np.insert(more, at, more[end], axis=0)
    return b, more, shut


def pieces(b: Bridge, below=None, around: tuple[Asphalt, Callable[[np.ndarray], np.ndarray]] | None = None,
           more: np.ndarray | None = None, lap: tuple[float, float] = (0.0, 0.0)) -> tuple[list[decks.Piece], list[decks.Piece], list[decks.Piece]]:
    """A bridge's asphalt, concrete and steel. No column stands on `below`: the other roads and lower bridges, in plan. A barrier stands
    off the roads that it meets, out of any other's lanes at its height, and wherever else a car would fall off that side: `around` is
    every road there is and the ground. So does one across its end, where the map's edge cuts it off in the air. `more`: how much wider
    it is than its road (`tapers`). `lap`: how far it goes on past each end (`laps`)."""
    more = np.zeros((len(b.line), 2)) if more is None else more
    b, more, shut = _gone_on(b, more)
    wide = _wide(b.width)
    w = b.width / 2 + BESIDE_M
    over = SEAL_M * _on_it(b.s)
    box = decks.sweep(b.line, b.top + over, ((-w, -SEAL_M), (w, -SEAL_M), (w, 0.0), (-w, 0.0)), caps=False, uv_m=4.0)
    seal = [replace(box, tri=box.tri[box.nrm[box.tri[:, 0], 2] > 0.9])]
    low = b.top - UNDER_M
    concrete, steel = [decks.deck(b.line, low, wide, DEPTH_M)], []
    for side, by in zip((1.0, -1.0), more.T):
        line = decks.offset(b.line, side * by[:, None])
        edge = decks.offset(b.line, side * ((wide - decks.style.PARAPET_W) / 2 + by[:, None]))
        free = ~shapely.intersects(b.open_to, shapely.points(edge))
        if around is not None:
            free = free & ~around[0].at(edge, b.top, -LEDGE_M, LEDGE_M, -IN_LANE_M) | falls(b, side, *around, by)
        for k, end in _runs(free):
            if 0 < k and end < len(free) and b.s[end - 1] - b.s[k] < LEAST_BARRIER_M:
                continue
            some, rail = decks.barrier(line[k:end], low[k:end], wide, (side,))
            concrete, steel = concrete + some, steel + rail
        for k, end in _runs(by > 0):  # what's past its own width, a little under it where the two overlap
            across, down = side * (by.max() + 0.1), (b.top + over)[k:end] - UNDER_TAPER_M
            box = decks.sweep(line[k:end], down, ((side * w - across, -SEAL_M), (side * w, -SEAL_M), (side * w, 0.0), (side * w - across, 0.0)), caps=False, uv_m=4.0)
            seal.append(replace(box, tri=box.tri[box.nrm[box.tri[:, 0], 2] > 0.9]))
            out = side * wide / 2
            concrete.append(decks.sweep(line[k:end], low[k:end] - UNDER_TAPER_M, ((out - across, -DEPTH_M), (out, -DEPTH_M), (out, 0.0), (out - across, 0.0))))
    n = max(int(b.s[-1] / PIER_EVERY_M), 1)
    t, _ = decks.frames(b.line)
    for end in shut:
        way = -1 if end == 0 else 1  # its left as one goes out
        by = (wide / 2 + more[end])[::way] * (1, -1)
        some, rail = decks.barrier(b.line[end] + np.outer(by, way * np.array([-t[end, 1], t[end, 0]])), np.repeat(low[end], 2), 0.0, (1.0,))
        concrete, steel = concrete + some, steel + rail
    for end, by, on in ((0, 1, lap[0]), (-1, -2, lap[1])):
        if on and end not in shut:
            out = (b.line[end] - b.line[by]) / math.dist(b.line[end], b.line[by])
            z = b.top[end] - UNDER_TAPER_M + np.array([0, on]) * (b.top[end] - b.top[by]) / math.dist(b.line[end], b.line[by])
            left, right = (more[end] + w)[:: -1 if end == 0 else 1]
            box = decks.sweep([b.line[end], b.line[end] + on * out], z, ((-right, -SEAL_M), (left, -SEAL_M), (left, 0.0), (-right, 0.0)), caps=False, uv_m=4.0)
            seal.append(replace(box, tri=box.tri[box.nrm[box.tri[:, 0], 2] > 0.9]))
            left, right = left - w + wide / 2, right - w + wide / 2
            concrete.append(decks.sweep([b.line[end], b.line[end] + on * out], z - UNDER_M, ((-right, -DEPTH_M), (left, -DEPTH_M), (left, 0.0), (-right, 0.0))))
    for at in np.arange(1, n) * b.s[-1] / n:
        k = int(np.abs(b.s - at).argmin())
        for side in (-0.25, 0.25):
            foot = b.line[k] + side * wide * np.array([-t[k, 1], t[k, 0]])
            if b.gap[k] > PIER_GAP_M and (below is None or not shapely.dwithin(below, shapely.Point(foot), PIER_OFF_M)):
                concrete.append(decks.prism(foot, decks.COLUMN_R, b.top[k] - b.gap[k] - 1.0, b.top[k] - DEPTH_M + 0.05))
    return seal, concrete, steel
