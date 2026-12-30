"""Side streets as narrow as the gap between the houses, in a BeamNG.drive level.

Most of a map's streets have no width of their own, so they get the usual one of their kind. In an old village that's often more
than there is between its houses, and the asphalt ran into their walls: at a tenth of the side streets of one in Cornwall, 818 m of
them (30 December 2026). In a suburb of Hobart it's none, and in the middle of Melbourne 1 in 100.

So a street without a width of its own gives way to a wall that stands inside its edge. It moves aside first, as the map's lines and
its houses are each a metre or so out, and then it narrows, a little at a time to either side of the place. Where that leaves less
than a car needs, the street goes on through the house as it did, as narrow as it may be: under an arch, most likely.
"""

from __future__ import annotations

import numpy as np
import shapely

CLEAR_M = 0.3  # between a street's edge and a wall
ASIDE_M = 1.0  # a street moves no further than this: the ground is level under it for as much past its edges
LEAST_M = 2.6  # and gets no narrower
EVERY_M = 3.0  # how far apart its places are
MOVES, NARROWS = 1 / 10, 1 / 6  # how fast it does either, in metres a metre


def between(nodes: np.ndarray, walls: np.ndarray) -> np.ndarray:
    """A street's `nodes` (x, y, height and width) with room for the `walls`: pieces of them in plan (two ends each), all as high as
    a car over the street. The street's ends stay where they are."""
    line, half = shapely.LineString(nodes[:, :2]), float(nodes[:, 3].min()) / 2
    if not len(walls) or shapely.distance(line, shapely.multilinestrings(walls)) >= half:
        return nodes
    s = np.append(0, np.cumsum(np.hypot(*np.diff(nodes[:, :2], axis=0).T)))
    q = np.unique(np.concatenate([s, np.linspace(0, s[-1], int(np.ceil(s[-1] / EVERY_M)) + 1)]))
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

    most, least = room[0] - half, half - room[1]  # as far to its left as it may move, and as it must
    want = np.where(least <= most, np.clip(0, least, np.maximum(least, most)), 0)
    both = least > most
    want[both] = (least[both] + most[both]) / 2
    want = np.clip(want, -ASIDE_M, ASIDE_M)
    ends = np.minimum(q, q[-1] - q) * MOVES
    aside = np.clip(-_eased(-np.maximum(want, 0), q, MOVES) + _eased(np.minimum(want, 0), q, MOVES), -ends, ends)
    wide = _eased(np.clip(np.minimum(room[0] - aside, room[1] + aside), LEAST_M / 2, half), q, NARROWS)
    keep = np.isin(q, s) | (wide < half - 0.01) | (np.abs(aside) > 0.01)
    k = np.clip(np.searchsorted(s, q, side="right") - 1, 0, len(ahead) - 1)
    out = np.column_stack([xy + aside[:, None] * np.column_stack([-ahead[k, 1], ahead[k, 0]]), np.interp(q, s, nodes[:, 2]), 2 * wide])
    return out[keep]


def _eased(value: np.ndarray, at: np.ndarray, most: float) -> np.ndarray:
    """The greatest that's nowhere over `value` and changes by no more than `most` a metre along the places `at`."""
    return np.minimum(np.minimum.accumulate(value - most * at) + most * at, np.minimum.accumulate((value + most * at)[::-1])[::-1] - most * at)
