"""Hedges, walls and fences made up along the fields beside a country road, where the map has none.

Britain's fields nearly all have one along the road, and OpenStreetMap has it for one roadside in eleven. Where nearly
everything is mapped, 85 to 95 in 100 field roadsides have one (Dec 2026, 1.4 million places beside country roads), so a
road without any looks wrong. Where each stands is an estimate.

**Which it is** comes from the shares of the three round there (`Edges`, a country's own: `regions.mapped.Country.edges`),
drawn once for each piece of country FIELD_M across, so both sides of the road and the next road along mostly agree.

**Where** (`plan`): farmland on that side (`fences.FARMLAND`), no building close behind (HOUSE_M), and nothing mapped between the
road and CLEAR_M past its edge. It stands SET_BACK_M beyond the road's edge, the middle of what's mapped: 3.5 m on a lane
and 4.2 m on a wider road, a little nearer or further from field to field. `core.mapped_fences` then builds it as it does a
mapped one, with gaps for side roads, driveways, tracks, water and bridges.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import binary_dilation, uniform_filter1d

from mapcreator.core import fences, mapped_fences

FORMAT_VERSION = 1

STEP_M = 4.0
FIELD_M = 220.0  # an estimate, as is how much further or nearer the edge stands in one field than in the next
SET_BACK_M, LANE_SET_BACK_M, LANE_UNDER_M, WANDERS_M = 4.2, 3.5, 5.6, 0.8
EASE_M = 24.0
INSIDE_M = (9.0, 20.0)  # beyond the road's edge: both must be farmland
HOUSE_M, BEHIND_M = 16.0, 10.0  # no building this near a place that far behind it: across the road, one doesn't count
CLEAR_M = 14.0
APART_M = 6.0  # along the road, from where one is mapped to where one is made up
LEAST_M = 12.0
HEDGE_M = (1.3, 1.9)  # high


@dataclass(frozen=True)
class Edges:
    """How many of the field roadsides round a place have any (`any`), and of those the share of each look of
    `mapped_fences` ("" for a fence nobody has said more of: post and wire in the country)."""

    any: float
    looks: tuple[tuple[str, float], ...]


def _draw(cells: np.ndarray, salt: int) -> np.ndarray:
    """A number from 0 to 1 for each cell (i, j), always the same for a place."""
    unique, at = np.unique(cells, axis=0, return_inverse=True)
    return np.array([np.random.default_rng([salt, int(i) & 0xFFFFFFFF, int(j) & 0xFFFFFFFF]).random()
                     for i, j in unique])[at.ravel()]


def plan(c, sec, edges: Edges, classes: Callable[[np.ndarray], np.ndarray], mapped: Sequence, footprints: Sequence,
         blocked: np.ndarray | None = None) -> list[mapped_fences.Mapped]:
    """The made-up field edges beside the route. `c` and `sec`: the centreline and its half widths; `classes`: the ground's
    class at points (`core.grass`); `mapped`: the fences, walls and hedges the map has (`mapped_fences.Mapped`);
    `footprints`: buildings' outlines; `blocked`: stations with none beside them."""
    s = np.asarray(c["s"], float)
    step = max(int(round(STEP_M / max(float(np.median(np.diff(s))), 1e-6))), 1) if len(s) > 1 else 1
    k = np.arange(0, len(s), step)
    if len(k) < 4 or not edges.looks:
        return []
    xy, h = np.asarray(c["xy"], float)[k], np.asarray(c["heading"], float)[k]
    normal = np.column_stack([-np.sin(h), np.cos(h)])
    half = {side: np.asarray(sec[f"half_{side}"], float)[k] for side in ("left", "right")}
    lane = half["left"] + half["right"] < LANE_UNDER_M
    lines = [f.line for f in mapped]
    lines, homes = (shapely.STRtree(g) if len(g) else None for g in (lines, [p for p in footprints if p is not None]))
    off = np.zeros(len(k), bool) if blocked is None else np.asarray(blocked, bool)[k]
    share = np.cumsum([w for _, w in edges.looks])
    share /= share[-1]
    out = []
    for side, sign in (("left", 1.0), ("right", -1.0)):
        beside = lambda m: xy + normal * (sign * (half[side] + m))[:, None]  # noqa: B023, E731
        ok = ~off
        for m in INSIDE_M:
            ok &= np.isin(classes(beside(m)), fences.FARMLAND)
        if not ok.any():
            continue
        cells = np.floor(beside(SET_BACK_M * 2) / FIELD_M).astype(np.int64)
        ok &= _draw(cells, 11) < edges.any
        if homes is not None:
            ok[homes.query(shapely.points(beside(SET_BACK_M + BEHIND_M)), "dwithin", distance=HOUSE_M)[0]] = False
        if lines is not None:
            rays = shapely.linestrings(np.stack([beside(0.0), beside(CLEAR_M)], axis=1))
            there = np.zeros(len(k), bool)
            there[lines.query(rays, predicate="intersects")[0]] = True
            ok &= ~binary_dilation(there, iterations=int(np.ceil(APART_M / STEP_M)))
        look = np.minimum(np.searchsorted(share, _draw(cells, 12), side="right"), len(share) - 1)
        back = np.where(lane, LANE_SET_BACK_M, SET_BACK_M) + WANDERS_M * (2 * _draw(cells, 13) - 1)
        at = beside(uniform_filter1d(back, max(int(EASE_M / STEP_M), 1), mode="nearest"))
        high = _draw(cells, 14)
        code = np.where(ok, look, -1)
        cuts = np.r_[0, np.flatnonzero(np.diff(code)) + 1, len(code)]
        for a, b in zip(cuts, cuts[1:]):
            if code[a] < 0:
                continue
            # On to where the next kind starts, so there's no gap where one meets another.
            to = b + 1 if b < len(code) and code[b] >= 0 else b
            line = shapely.LineString(at[a:to]) if to - a > 1 else None
            if line is None or line.length < LEAST_M:
                continue
            name = edges.looks[code[a]][0]
            tall = round(HEDGE_M[0] + (HEDGE_M[1] - HEDGE_M[0]) * float(high[a]), 2) if name == mapped_fences.HEDGE else None
            out.append(mapped_fences.Mapped(line, name, tall, made_up=True))
    return out
