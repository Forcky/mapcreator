"""The lines painted on the side roads round a road: which ones, and where they stop for the roads that meet there.

An ordinary track has the first few metres of a side road and no lines on it. Here a whole one can be driven, and a main road
of plain asphalt looks like nobody finished it.

**Which** (`across`): the same as the road itself would have, had it been the one built. By `usual_roads.LINES` where the
country has rules of its own, and in Australia and New Zealand by `section.unmarked_street`: a line down the middle of every
road but local streets, 3 m in every 12, one between lanes, and an unbroken one between the two ways where there are three
lanes or more. Edge lines on the bigger roads out of town alone, as most countries' rules have it (`usual_roads.UsualRoads.edged`):
an estimate in Australia, where out of town is by the speed limit, if there's one. A roundabout has none.

**Where they stop** (`stops`), from how the mapped roads meet: a road that ends at another stops short of it. One that goes on
past a side road keeps its middle line, and its edge line stops on that side for as wide as the side road's mouth. The middle
line stops too where a bigger road crosses, or one of its own class goes straight over.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mapcreator.core import section, usual_roads
from mapcreator.core.road_rules import LineRules

DASHES = (3.0, 9.0)  # a mark and a gap, as on the road's own texture
WIDTH_M = 0.10
EDGE_INSET_M = 0.15
SOLID = (1.0, 0.0)
MOUTH_M = 1.5  # an edge line stops this far before a side road's edge, whose corners are round
SHORT_M = 1.0  # and a middle line this far before the edge of a road it doesn't cross
LEAST_SIN = 0.35  # a mouth is no longer than that of a road that leaves at 20 degrees
GOES_ON = 0.7  # the cosine of the most a road bends where it goes on under another number on the map
LEAST_M = 4.0  # no shorter line than this


@dataclass(frozen=True)
class Paint:
    mark: float  # metres of paint, and of nothing, over and over
    gap: float
    colour: str = ""  # "" for white, or "yellow"
    width: float = WIDTH_M


@dataclass(frozen=True)
class Road:
    """A mapped road: its line in plan, the map's points on it, its width, how lesser its class is (0: the greatest) and name."""
    line: np.ndarray
    nodes: tuple[int, ...]
    width: float
    rank: int
    name: str = ""


@dataclass(frozen=True)
class Arm:
    """A road as it leaves a point: which of the roads it is, which of its points that is, and which way it goes."""
    road: int
    at: int
    on: bool  # whether along its own way
    ahead: np.ndarray


def across(tags: dict, width: float, lanes: tuple[int, int], rules: LineRules | None) -> list[tuple[float, Paint]]:
    """The lines on a sealed road, each so many metres to the left of its middle. `lanes`: its own way's, on the left, and the
    other's, none on a one-way road."""
    if tags.get("junction") in ("roundabout", "circular"):
        return []
    kind = tags.get(usual_roads.LINES)
    if kind is None:
        usual, base = usual_roads.UsualRoads, tags.get("highway", "").removesuffix("_link")
        limit = usual_roads.limit_kmh(tags)  # 60 km/h, too: a main road's short bridge seldom says that it's lit
        edged = base in usual.edged and width >= usual.edged_from_m and (usual_roads.out_of_town(tags) if limit is None else limit > 65)
        kind = usual_roads.NONE if section.unmarked_street(tags) else usual_roads.EDGED if edged else usual_roads.CENTRE
    thick = rules.width_m if rules else WIDTH_M
    edge = width / 2 - EDGE_INSET_M
    if kind == usual_roads.BROKEN and rules:
        return [(side * edge, Paint(*rules.edge, width=rules.edge_width_m)) for side in (1, -1)]
    if kind not in (usual_roads.CENTRE, usual_roads.EDGED):
        return []
    slow = rules is not None and (usual_roads.limit_kmh(tags) or 0) < rules.slow_to_kmh
    ordinary, lane = ((rules.ordinary[not slow], rules.lane[not slow]) if rules else (DASHES, DASHES))
    ahead, other = lanes
    out = []
    if not section.single_lane(tags, width, False):
        for k in range(1, ahead + other):
            middle = k == ahead
            how = SOLID if middle and ahead + other > 2 else ordinary if middle else lane
            out.append((width / 2 - k * width / (ahead + other), Paint(*how, rules.colour if rules and middle else "", thick)))
    if kind == usual_roads.EDGED:
        broken = rules is not None and rules.edges_broken
        out += [(side * edge, Paint(*(rules.edge if broken else SOLID), width=rules.edge_width_m if rules else WIDTH_M)) for side in (1, -1)]
    return out


def meetings(roads: Sequence[Road]) -> dict[int, list[Arm]]:
    """Every arm of every road at each point of the map that two of them share, or one comes back to."""
    seen: dict[int, list[tuple[int, int]]] = {}
    for r, road in enumerate(roads):
        for i, n in enumerate(road.nodes):
            seen.setdefault(n, []).append((r, i))
    out = {}
    for n, here in seen.items():
        if len(here) > 1:
            arms = [Arm(r, i, on, to / size) for r, i in here for on, j in ((False, i - 1), (True, i + 1)) if 0 <= j < len(roads[r].line)
                    and (size := float(np.hypot(*(to := roads[r].line[j] - roads[r].line[i])))) > 0.01]
            out[n] = arms
    return out


def stops(roads: Sequence[Road], arms: Sequence[Arm], road: int, at: int) -> tuple[float, float, float]:
    """How far to both sides of the point `at` of a road, where `arms` meet, its left edge's line stops, its middle one and its
    right edge's; 0 where a line goes on through."""
    own = [a for a in arms if (a.road, a.at) == (road, at)]
    others = [a for a in arms if (a.road, a.at) != (road, at)]
    if not own or not others:
        return 0.0, 0.0, 0.0
    me = roads[road]
    if len(own) == 1:
        next_ = others[0] if len(others) == 1 else _goes_on(roads, arms, own[0])
        if next_ is None:
            far = max(_mouth(roads[a.road].width, own[0].ahead, a.ahead) for a in others) + SHORT_M
            return far, far, far
        others = [a for a in others if a is not next_]
    if not others:
        return 0.0, 0.0, 0.0
    ahead = next((a.ahead for a in own if a.on), None)
    ahead = -own[0].ahead if ahead is None else ahead
    left, right = 0.0, 0.0
    for a in others:
        far = _mouth(roads[a.road].width, ahead, a.ahead) + MOUTH_M
        if ahead[0] * a.ahead[1] - ahead[1] * a.ahead[0] > 0:
            left = max(left, far)
        else:
            right = max(right, far)
    greater, alike = ([a for a in others if test(roads[a.road].rank)] for test in (lambda k: k < me.rank, lambda k: k == me.rank))
    over = greater + (alike if len(alike) > 1 else [])
    return left, max((_mouth(roads[a.road].width, ahead, a.ahead) + SHORT_M for a in over), default=0.0), right


def _mouth(width: float, along: np.ndarray, arm: np.ndarray) -> float:
    """Half as far as a road so wide takes up of one that goes `along`."""
    return width / 2 / max(abs(float(along[0] * arm[1] - along[1] * arm[0])), LEAST_SIN)


def _goes_on(roads: Sequence[Road], arms: Sequence[Arm], arm: Arm) -> Arm | None:
    """The road that one which ends at a point goes on as: another that ends there, of its class or name, and neither has one
    straighter ahead."""
    ends = [a for a in arms if sum((b.road, b.at) == (a.road, a.at) for b in arms) == 1]

    def best(a: Arm) -> Arm | None:
        like = [b for b in ends if b is not a and -float(a.ahead @ b.ahead) > GOES_ON
                and (roads[b.road].rank == roads[a.road].rank or roads[a.road].name and roads[b.road].name == roads[a.road].name)]
        return max(like, key=lambda b: -float(a.ahead @ b.ahead), default=None)
    found = best(arm)
    return found if found is not None and best(found) is arm else None


def kept(length: float, gaps: Sequence[tuple[float, float]], least: float = LEAST_M) -> list[tuple[float, float]]:
    """What's left of a line of a `length` between its `gaps`, from and to, m along it."""
    out, at = [], 0.0
    for a, b in [*sorted(gaps), (length, length)]:
        if a - at >= least:
            out.append((at, a))
        at = max(at, b)
    return out


def beside(line: np.ndarray, aside: float | np.ndarray) -> np.ndarray:
    """A line so many metres to the left of another, or as many as it says for each, with a point for each of its points."""
    step = np.diff(line, axis=0)
    step /= np.hypot(*step.T)[:, None]
    left = np.column_stack([-step[:, 1], step[:, 0]])
    mean = np.vstack([left[:1], (left[:-1] + left[1:]) / 2, left[-1:]])
    return line + aside * mean / np.maximum((mean**2).sum(axis=1), 0.5)[:, None]
