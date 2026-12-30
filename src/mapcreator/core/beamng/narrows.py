"""Side streets as narrow as the gap between the houses, in a BeamNG.drive level.

Most of a map's streets have no width of their own, so they get the usual one of their kind. In an old village that's often more
than there is between its houses, and the asphalt ran into their walls: at a tenth of the side streets of one in Cornwall, 818 m of
them (30 December 2026). In a suburb of Hobart it's none, and in the middle of Melbourne 1 in 100.

So a street without a width of its own gives way to a wall that stands inside its edge. It moves aside first, as the map's lines and
its houses are each a metre or so out, and then it narrows, a little at a time to either side of the place. Where that leaves less
than a car needs, the street goes on through the house as it did, as narrow as it may be: under an arch, most likely.

So does one with a step in the ground inside its edge (`steps`). Where a ramp leaves a street at a flat angle and climbs beside it, the
two are nearer to each other on the map than both are wide, and the side of the higher one stood up to 2.4 m high in a lane of the
other, whose edge was a drop to the higher one. In the middle of Brisbane that's 1.9 of 810 km of its side streets.

And a wide road that goes on as a narrower one with something solid beside it (`before`): it's narrow by the time it gets there.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapely

CLEAR_M = 0.3  # between a street's edge and a wall
OUT_M = 1.0  # neither edge moves out further than this: the ground is level for as much past them
LEAST_M = 2.6  # and gets no narrower
EVERY_M, APART = 3.0, 1.1  # how far apart its places are at least, and in half widths of the street
BENDS_M = 0.2  # a point this near the line between its neighbours is no bend
STEP_M, ACROSS_M = 0.35, 0.5  # the ground is a step to a car where it goes up or down by this much in a metre, and how far apart that's looked at
MOVES, NARROWS = 1 / 10, 1 / 6  # how fast it does either, in metres a metre


def steps(nodes: np.ndarray, height: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Where the ground of a street jumps up or down between its middle and its edges, as pieces along it for `between`. `height`:
    the ground's, at points in plan."""
    line, half = shapely.LineString(nodes[:, :2]), float(nodes[:, 3].max()) / 2
    n = max(int(line.length), 1)
    at = (np.arange(n) + 0.5) * line.length / n
    s = np.append(0, np.cumsum(np.hypot(*np.diff(nodes[:, :2], axis=0).T)))
    ahead = (np.diff(nodes[:, :2], axis=0) / np.maximum(np.diff(s), 1e-9)[:, None])[np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(s) - 2)]
    xy, wide = np.column_stack([np.interp(at, s, c) for c in nodes[:, :2].T]), np.interp(at, s, nodes[:, 3])
    off = np.arange(0, half + ACROSS_M / 2, ACROSS_M)
    found = []
    for left in (np.column_stack([-ahead[:, 1], ahead[:, 0]]), np.column_stack([ahead[:, 1], -ahead[:, 0]])):
        points = xy[:, None] + left[:, None] * off[:, None]
        z = height(points.reshape(-1, 2)).reshape(points.shape[:2])
        jumps = (np.abs(z[:, 2:] - z[:, :-2]) > STEP_M) & (off[2:] <= wide[:, None] / 2)
        k = np.flatnonzero(jumps.any(axis=1))
        first = points[k, jumps[k].argmax(axis=1)]
        found.append(np.stack([first - ahead[k] / 4, first + ahead[k] / 4], axis=1))
    return np.concatenate(found)


def between(nodes: np.ndarray, walls: np.ndarray) -> np.ndarray:
    """A street's `nodes` (x, y, height and width) with room for the `walls`: pieces of them in plan (two ends each), all as high as
    a car over the street. The street's ends stay where they are."""
    line, half = shapely.LineString(nodes[:, :2]), float(nodes[:, 3].min()) / 2
    if not len(walls) or shapely.distance(line, shapely.multilinestrings(walls)) >= half:
        return nodes
    s = np.append(0, np.cumsum(np.hypot(*np.diff(nodes[:, :2], axis=0).T)))
    q = _places(line, s, max(EVERY_M, half * APART))
    xy = np.column_stack([np.interp(q, s, c) for c in nodes[:, :2].T])
    ahead = np.diff(nodes[:, :2], axis=0) / np.maximum(np.diff(s), 1e-9)[:, None]

    p = shapely.get_coordinates(shapely.segmentize(shapely.linestrings(walls), 0.5))
    at = shapely.line_locate_point(line, shapely.points(p))
    d = ahead[np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(ahead) - 1)]
    off = p - np.column_stack([np.interp(at, s, c) for c in nodes[:, :2].T])
    beside = np.abs((off * d).sum(axis=1)) < 1.0  # not past the end of the street
    left, at = (d[:, 0] * off[:, 1] - d[:, 1] * off[:, 0])[beside], at[beside]
    room = np.full((2, len(q)), np.inf)  # on its left and on its right
    after = np.clip(np.searchsorted(q, at), 1, len(q) - 1)
    for place in (after - 1, after):  # a wall is beside the places before it and after it
        for side, how_far in enumerate((left, -left)):
            np.minimum.at(room[side], place[how_far >= 0], how_far[how_far >= 0] - CLEAR_M)

    most = np.minimum(room, half + OUT_M)  # how far from the middle of the map's line either edge may be
    whole = np.minimum(most.sum(axis=0), 2 * half)
    want = np.where(whole < LEAST_M, (most[0] - most[1]) / 2, np.clip(0, whole / 2 - most[1], most[0] - whole / 2))  # the least that has room for it
    ends = np.minimum(q, q[-1] - q) * MOVES
    aside = np.clip(-_eased(-np.maximum(want, 0), q, MOVES) + _eased(np.minimum(want, 0), q, MOVES), -ends, ends)
    wide = _eased(np.clip(np.minimum(most[0] - aside, most[1] + aside), LEAST_M / 2, half), q, NARROWS)
    k = np.clip(np.searchsorted(s, q, side="right") - 1, 0, len(ahead) - 1)
    out = np.column_stack([xy + aside[:, None] * np.column_stack([-ahead[k, 1], ahead[k, 0]]), np.interp(q, s, nodes[:, 2]), 2 * wide])
    changed = (wide < half - 0.01) | (np.abs(aside) > 0.01)
    keep = changed | np.isin(q, s)
    after = np.clip(np.searchsorted(q, s), 1, len(q) - 1)
    own = ~np.isin(s, q) & ~changed[after - 1] & ~changed[after]  # where it stays as it was
    order = np.argsort(np.concatenate([q[keep], s[own]]), kind="stable")
    out = np.concatenate([out[keep], nodes[own]])[order]
    apart = np.hypot(*np.diff(out[:, :2], axis=0).T) > EVERY_M / 10  # on the inside of a bend they come together
    apart[-1:] = True
    return out[np.append(True, apart)]


def before(nodes: np.ndarray, on: np.ndarray, walls: np.ndarray, lanes: int, car_m: float) -> np.ndarray:
    """A road's `nodes` with room at its last end for the `walls` a little way along the road `on` that it goes on as, whose first
    node is there: a car in the outermost of its `lanes` hasn't the length to come in after the joint. `car_m`: what a car needs from
    the middle of its lane."""
    half = float(nodes[-1, 3]) / 2
    if lanes < 2 or not len(walls):
        return nodes
    line = shapely.LineString(on[:, :2])
    some = shapely.points(shapely.get_coordinates(shapely.segmentize(shapely.linestrings(walls), 0.5)))
    most = float((shapely.distance(line, some) + MOVES * shapely.line_locate_point(line, some)).min())
    room = max((most - car_m) / (1 - 1 / lanes), LEAST_M / 2)
    if room >= half - 0.05:
        return nodes
    s = np.append(0, np.cumsum(np.hypot(*np.diff(nodes[:, :2], axis=0).T)))
    first = int(np.flatnonzero(s <= max(s[-1] - (half - room) / NARROWS, 0)).max())  # the road's last point as wide as it was
    line = shapely.LineString(nodes[first:, :2])
    at = s[first] + _places(line, s[first:] - s[first], max(EVERY_M, half * APART))
    made = np.column_stack([np.interp(at, s, c) for c in nodes.T])
    made[:, 3] = np.minimum(made[:, 3], 2 * (room + NARROWS * (s[-1] - at)))
    return np.concatenate([nodes[:first], made])


def _places(line: shapely.LineString, s: np.ndarray, every: float) -> np.ndarray:
    """How far along a street its places are: those of its points that it bends at, and between them others no nearer than `every`, if
    it's that far. The game makes one point of two that are nearer than half its width, and the cars then drove past the narrow
    place as if it were wide."""
    bends = np.unique(s[np.isin(shapely.get_coordinates(line), shapely.get_coordinates(shapely.simplify(line, BENDS_M))).all(axis=1)])
    gaps = np.diff(bends)
    return np.unique(np.concatenate([a + np.arange(n) * gap / n for a, gap, n in zip(bends, gaps, np.maximum(gaps // every, 1).astype(int))] + [bends[-1:]]))


def _eased(value: np.ndarray, at: np.ndarray, most: float) -> np.ndarray:
    """The greatest that's nowhere over `value` and changes by no more than `most` a metre along the places `at`."""
    return np.minimum(np.minimum.accumulate(value - most * at) + most * at, np.minimum.accumulate((value + most * at)[::-1])[::-1] - most * at)
