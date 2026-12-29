"""Bridges on the roads beside the route, for a game where they're open from end to end.

An ordinary track closes them a few metres in, so only a bridge over the route itself is drawn there. Here a car drives on, and
the ground under a bridge is what the height data has: the bed of the creek, or the cutting.

**Where it's carried** (`find`). A deck runs from bank to bank. The map's own ends of a bridge can be a little way down the bank,
so it's followed out along the road that goes on from it, to where the ground levels off, and past the bank's own lip. Bridges
that go on from one another are one, and where several meet in the air, their heights there come from all their banks. The deck's
top is a string pulled tight over the ground between its two ends, so nothing comes up through it. Where that's nowhere much over
the ground, the height data has the bridge's own top in it, and the road is drawn on the ground as any other.

**What's drawn** (`pieces`): the generic bridge of `core.decks`, a concrete deck with a barrier along each side but where another
road comes onto it, and columns under a long one, none on a road below. The asphalt is its top alone, level with the ground at both
ends: a tyre is pressed a few centimetres into what it rolls on, and a face there that looks down pushes it further down. As a thin
box, the asphalt burst all four tyres of a car at 35 km/h."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import shapely

from mapcreator.core import decks

LEAST_GAP_M = 0.7  # a deck nowhere this far over the ground isn't drawn
REACH_M = 25.0  # how far past a bridge's mapped end its bank is looked for
BANK_SLOPE, BANK_M = 0.2, 2.0  # ground that climbs more than this over so many metres is still the bank
LIP_M, LIP_COST = 6.0, 0.01  # past that, how far to a gentler end, and how much gentler for each metre further
STRAIGHT_ON_DEG = 50.0
STEP_M = 1.0
LEAST_STEP, ROUNDINGS = 0.2, 60  # an edge goes on by this much of its middle's step at least, after so many goes at rounding a corner
LIFT_M = 0.05  # the deck over the ground it's pulled tight across
SEAL_M, UNDER_M = 0.03, 0.02  # the asphalt over that, and the concrete under it
BESIDE_M = 0.25  # between a lane's edge and the barrier
DEPTH_M = 0.8  # an estimate, as the spans are
OVER_M, STEEPEST, CREST_M = DEPTH_M + 4.6, 1 / 6, 75.0  # a deck lifted over the route: by so much, no steeper, and how tight its crest is
PIER_EVERY_M, PIER_GAP_M, PIER_OFF_M = 20.0, 2.5, 1.5  # columns this far apart, where the ground is so far below, and off a road


@dataclass(frozen=True, eq=False)
class Way:
    """A mapped road: its `line` in plan, the map's `nodes` along it, one a point, and how wide it is."""
    line: np.ndarray
    nodes: tuple[int, ...]
    width: float
    bridge: bool = False


@dataclass(eq=False)
class Bridge:
    line: np.ndarray  # in plan
    top: np.ndarray  # the height of its road at each point
    width: float  # its road's
    gap: np.ndarray  # how far it is over the ground there
    ways: list[int]  # which ways are on it, by their place in the list
    onto: list[int]  # and those it goes on to
    open_to: shapely.Geometry  # the other roads and decks that it meets, in plan: no barrier stands on one
    s: np.ndarray = field(init=False)

    def __post_init__(self):
        self.s = _along(self.line)

    def height(self, xy: np.ndarray, off_m: float = 1.0) -> np.ndarray:
        """Its road's height at points on it, NaN for one further than `off_m` from its middle line."""
        line, at = shapely.LineString(self.line), shapely.points(np.asarray(xy, float)[:, :2])
        return np.where(shapely.distance(line, at) <= off_m, np.interp(shapely.line_locate_point(line, at), self.s, self.top), np.nan)


def _along(line: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])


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


def lifted(b: Bridge, over: np.ndarray, road_z: np.ndarray) -> Bridge | None:
    """The bridge with its deck clear above a road of the heights `road_z` at its points `over`, its ends where they are. None where
    that's too steep: the heights, or the map's layers, are wrong there."""
    crest = (road_z + OVER_M)[:, None] - (b.s - b.s[over][:, None]) ** 2 / (2 * CREST_M)
    need = np.maximum(b.top, crest.max(axis=0))
    need[[0, -1]] = b.top[[0, -1]]
    top = tight(b.s, need)
    if (np.abs(np.diff(top)) > STEEPEST * np.diff(b.s)).any():
        return None
    return replace(b, top=top, gap=b.gap + top - b.top)


def _outward(way: Way, node: int) -> np.ndarray:
    return way.line if way.nodes[0] == node else way.line[::-1]


def _heading(line: np.ndarray, over_m: float = 5.0) -> np.ndarray:
    s = _along(line)
    to = np.array([np.interp(min(over_m, s[-1]), s, line[:, k]) for k in (0, 1)])
    return (to - line[0]) / max(math.dist(to, line[0]), 1e-9)


def _chains(ways: Sequence[Way], ending: dict[int, list[int]]) -> list[list[int]]:
    """Bridges that go on from one another, in order."""
    left, out = {i for i, w in enumerate(ways) if w.bridge}, []
    while left:
        chain = [left.pop()]
        for ahead in (True, False):
            node = ways[chain[0]].nodes[-1 if ahead else 0]
            while True:
                more = [i for i in ending[node] if i in left]
                if len(more) != 1 or sum(ways[i].bridge for i in ending[node]) != 2:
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


def find(ways: Sequence[Way], height: Callable[[np.ndarray], np.ndarray], held: dict[int, tuple[float, float]] | None = None,
         least: Callable[[np.ndarray], np.ndarray] | None = None) -> list[Bridge]:
    """The decks that the bridges among `ways` need over ground of this `height`. `held`: the height and half the width of the road
    at the nodes where a way meets one that isn't among them. `least`: how low a deck may be over water, and -inf where there's none."""
    held, used = held or {}, Counter(n for w in ways for n in set(w.nodes))
    ending: dict[int, list[int]] = {}
    for i, w in enumerate(ways):
        for n in {w.nodes[0], w.nodes[-1]}:
            ending.setdefault(n, []).append(i)
    found, on_chain = [], _chains(ways, ending)
    for chain in on_chain:
        line, nodes = ways[chain[0]].line, ways[chain[0]].nodes
        if len(chain) > 1 and nodes[-1] not in (ways[chain[1]].nodes[0], ways[chain[1]].nodes[-1]):
            line, nodes = line[::-1], nodes[::-1]
        for i in chain[1:]:
            more = _outward(ways[i], nodes[-1])
            line = np.vstack([line, more[1:]])
            nodes = nodes + (ways[i].nodes[1:] if ways[i].nodes[0] == nodes[-1] else ways[i].nodes[::-1][1:])
        ends, onto = [], []
        for end in (0, -1):
            node, back = nodes[end], _heading(line if end == 0 else line[::-1])
            others = [i for i in ending[node] if i not in chain]
            along = {i: _outward(ways[i], node) for i in others}
            on = min(others, key=lambda i: float(_heading(along[i]) @ back), default=None)
            if node in held or on is None or _heading(along[on]) @ back > -math.cos(math.radians(STRAIGHT_ON_DEG)):
                ends.append(np.zeros((0, 2)))
                continue
            path, there = along[on], ways[on].nodes if ways[on].nodes[0] == node else ways[on].nodes[::-1]
            s = _along(path)
            # Not as far as the next junction, which its barriers would close.
            stop = next((s[k] - ways[on].width / 2 - 3 for k in range(1, len(there)) if used[there[k]] > 1 or there[k] in held), s[-1])
            t = np.arange(0, max(min(stop, REACH_M, s[-1]), 0) + 1e-6, 0.5)
            on_t = np.append(t, t[-1] + np.arange(0.5, BANK_M + 0.1, 0.5))
            z = height(np.column_stack([np.interp(on_t, s, path[:, k]) for k in (0, 1)]))
            level = np.flatnonzero(z[len(on_t) - len(t):] - z[:len(t)] < BANK_SLOPE * BANK_M)
            slope = (z[level[0]] - height(line[[-1 - end]])[0]) / max(_along(line)[-1], 1.0) if len(level) else 0.0
            to = _past_the_lip(z, t, level[0], slope) if len(level) else t[int(z[:len(t)].argmax())]
            ends.append(np.column_stack([np.interp(np.append(s[(s > 0) & (s < to)], to), s, path[:, k]) for k in (0, 1)]) if to else np.zeros((0, 2)))
            onto += [on] * bool(to)
        whole = np.vstack([ends[0][::-1], line, ends[1]])
        found.append((chain, nodes, _rounded(whole, _wide(max(ways[i].width for i in chain))), onto))

    # Where only bridges meet, there's no bank to go by: each such place is as high as its neighbours along them say, by how near
    # they are.
    hung = sorted({nodes[end] for _, nodes, _, _ in found for end in (0, -1) if nodes[end] not in held
                   and len(ending[nodes[end]]) > 1 and all(ways[i].bridge for i in ending[nodes[end]])})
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
        met = [shapely.buffer(shapely.LineString(w.line), w.width / 2) for i, w in enumerate(ways)
               if i not in chain and i not in onto and {nodes[0], nodes[-1]} & set(w.nodes)]
        met += [shapely.buffer(shapely.Point(line[end]), held[nodes[end]][1]) for end in (0, -1) if nodes[end] in held]
        lift = LIFT_M * np.clip(np.minimum(s, s[-1] - s) / 2, 0, 1)
        out.append(Bridge(line, top + lift, max(ways[i].width for i in chain), top - ground, chain, onto, shapely.union_all(met)))
    return out


def pieces(b: Bridge, below=None) -> tuple[list[decks.Piece], list[decks.Piece], list[decks.Piece]]:
    """A bridge's asphalt, concrete and steel. No column stands on `below`: the other roads, in plan."""
    wide = _wide(b.width)
    w = b.width / 2 + BESIDE_M
    over = SEAL_M * np.clip(np.minimum(b.s, b.s[-1] - b.s) / 2, 0, 1)
    box = decks.sweep(b.line, b.top + over, ((-w, -SEAL_M), (w, -SEAL_M), (w, 0.0), (-w, 0.0)), caps=False, uv_m=4.0)
    seal = [replace(box, tri=box.tri[box.nrm[box.tri[:, 0], 2] > 0.9])]
    low = b.top - UNDER_M
    concrete, steel = [decks.deck(b.line, low, wide, DEPTH_M)], []
    for side in (1.0, -1.0):
        edge = decks.offset(b.line, side * (wide - decks.style.PARAPET_W) / 2)
        free = np.concatenate([[False], ~shapely.intersects(b.open_to, shapely.points(edge)), [False]])
        for k, end in np.flatnonzero(free[1:] != free[:-1]).reshape(-1, 2):
            if end - k > 1:
                more, rail = decks.barrier(b.line[k:end], low[k:end], wide, (side,))
                concrete, steel = concrete + more, steel + rail
    n = max(int(b.s[-1] / PIER_EVERY_M), 1)
    t, _ = decks.frames(b.line)
    for at in np.arange(1, n) * b.s[-1] / n:
        k = int(np.abs(b.s - at).argmin())
        for side in (-0.25, 0.25):
            foot = b.line[k] + side * wide * np.array([-t[k, 1], t[k, 0]])
            if b.gap[k] > PIER_GAP_M and (below is None or shapely.distance(below, shapely.Point(foot)) > PIER_OFF_M):
                concrete.append(decks.prism(foot, decks.COLUMN_R, b.top[k] - b.gap[k] - 1.0, b.top[k] - DEPTH_M + 0.05))
    return seal, concrete, steel
