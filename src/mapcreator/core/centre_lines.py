"""The line down the middle of the road where a country has rules of its own for it (`core.road_rules.LineRules`): longer
dashes where a driver can't see far, and unbroken lines where they can't see far enough to pass.

The road's own texture has Australia's line, 3 m in every 12 whatever the road does. Along the stations where a country's
rules say there's a line (`usual_roads.LINES`), the road is drawn without that one (`mesh.ribbon_meshes(lanes=)`) and this
paints its own, on the road's own faces as the lane lines are (`core.lane_marks`).

**How far a driver sees** (`sight`): along the road from the middle of it, over crests (`EYE_M` up at both ends) and across
the inside of bends as far as `BESIDE_M` past the road's edge, where hedges, walls and banks start. What really stands
there isn't looked at, so an open moor's bends have more unbroken line than they may in life.

**What's painted** (`plan`), by the speed limit:
- the ordinary line, mostly gap;
- the warning line, mostly mark, where either way's drivers see less than `LineRules.warn_m`, and past side roads;
- two lines, the one nearer the drivers who can't see `LineRules.solid_m` unbroken and the other in dashes, on main roads
  wide enough; both unbroken where neither can, or one unbroken line (`LineRules.one_solid`).
A mountain road whose limit is 100 has bends nobody takes at half of that, so a country can go by the speed driven there
(`driven`, `LineRules.by_bends`).
Short stretches join what's beside them, so the line doesn't flicker (`LineRules.least_m`).

Some countries paint a road too narrow for a line down its middle broken lines along its edges (`usual_roads.BROKEN`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d, minimum_filter1d

from mapcreator.core import lane_marks
from mapcreator.core.road_rules import LineRules
from mapcreator.core.scene import LocalFrame, Mesh

FORMAT_VERSION = 1
FILE = "centre_lines.json"
MESH_NAME = lane_marks.MESH_PREFIX + "C0"
EDGE_MESH_NAME = lane_marks.MESH_PREFIX + "E0"
EDGE_INSET_M = 0.15  # the middle of an edge line, from the road's edge: as the road texture's
NONE, ORDINARY, WARNING, LEFT_SOLID, RIGHT_SOLID, SOLID, LANE = range(7)  # the solid line's side, + = left of the line
NAMES = ("", "ordinary", "warning", "left_solid", "right_solid", "solid", "lane")
EYE_M = 1.05
BESIDE_M = 2.0
# The speed driven (`driven`): estimates. OPEN_ROAD_KMH is where a road has no limit mapped, and the fastest one looked at.
BEND_MS2, BEND_M, BEND_SMOOTH_M, SLOWEST_KMH, OPEN_ROAD_KMH = 3.5, 40.0, 6.0, 30.0, 100.0
STEPS = 16  # places looked at between a driver and what they look at
ATTRIBUTION_NOTE = ("Where the centre line is broken, longer or unbroken follows this country's guidance and the road's own "
                    "bends and crests. It isn't mapped, so it differs from the real road's.")


def _by_speed(table, speed: np.ndarray) -> np.ndarray:
    tops, values = np.array([t for t, _ in table]), np.array([v for _, v in table])
    return values[np.minimum(np.searchsorted(tops, speed - 0.5), len(values) - 1)]


def sight(s, xy, z, half, far: np.ndarray, *, closed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Whether a driver at each station sees the road `far` metres on, going the way the stations run and coming back. Past
    the end of the road they see as far as it goes."""
    s, xy, z = np.asarray(s, float), np.asarray(xy, float)[:, :2], np.asarray(z, float)
    out = []
    for way in (1.0, -1.0):
        end = np.clip(s + way * far, s[0], s[-1])
        t = np.linspace(0.0, 1.0, STEPS + 2)[1:-1, None]
        at = s + (end - s) * t
        x, y, h, wide = (np.interp(at, s, v) for v in (xy[:, 0], xy[:, 1], z, np.asarray(half, float)))
        ex, ey, eh = (np.interp(end, s, v) for v in (xy[:, 0], xy[:, 1], z))
        dx, dy = ex - xy[:, 0], ey - xy[:, 1]
        off = np.abs((x - xy[:, 0]) * dy - (y - xy[:, 1]) * dx) / np.maximum(np.hypot(dx, dy), 1.0)
        out.append((off <= wide + BESIDE_M).all(axis=0) & (h - (z + (eh - z) * t) <= EYE_M).all(axis=0))
    return out[0], out[1]


def _settled(mask: np.ndarray, step: float, least_m: float = LineRules.least_m) -> np.ndarray:
    """Gaps under `least_m` filled, then stretches under half of it dropped."""
    n = max(int(round(least_m / step)), 1)
    pad = np.pad(mask, n, mode="edge")
    pad = binary_closing(pad, np.ones(n, bool))
    return binary_opening(pad, np.ones(max(n // 2, 1), bool))[n:-n]


def driven(s, xy, limit_kmh: np.ndarray) -> np.ndarray:
    """The speed at each station: the limit, or what the bends within BEND_M allow at BEND_MS2 across the car."""
    s, xy = np.asarray(s, float), np.asarray(xy, float)[:, :2]
    step = max(float(np.median(np.diff(s))), 0.1)
    heading = np.unwrap(np.arctan2(*np.gradient(xy, s, axis=0).T[::-1]))
    bend = np.abs(np.gradient(gaussian_filter1d(heading, max(BEND_SMOOTH_M / step, 0.5)), s))
    allowed = 3.6 * np.sqrt(BEND_MS2 / np.maximum(bend, 1e-6))
    allowed = minimum_filter1d(allowed, 2 * int(round(BEND_M / step)) + 1, mode="nearest")
    return np.minimum(np.asarray(limit_kmh, float), np.maximum(allowed, SLOWEST_KMH))


def plan(s, xy, z, half, limit_kmh, marked: np.ndarray, major: np.ndarray, rules: LineRules, *, lane=None, mouths=None,
         ) -> np.ndarray:
    """The kind of line at each station (NONE to LANE). `marked`: where there is one; `major`: the roads that take two
    lines; `lane`: one-way roads with a line between their lanes; `mouths`: beside a side road's."""
    s, marked = np.asarray(s, float), np.asarray(marked, bool)
    step = float(np.median(np.diff(s)))
    speed = np.asarray(limit_kmh, float)
    speed = np.where(np.isfinite(speed), speed, 1e3)  # no limit mapped: as the fastest
    signed = speed
    if rules.by_bends:
        speed = driven(s, xy, np.minimum(speed, OPEN_ROAD_KMH))
    kind = np.where(marked, ORDINARY, NONE).astype(np.int8)
    warn = np.logical_or.reduce([~seen for seen in sight(s, xy, z, half, _by_speed(rules.warn_m, speed))])
    kind[marked & _settled(warn, step, rules.least_m)] = WARNING
    ahead, back = (_settled(~seen, step, rules.least_m) for seen in sight(s, xy, z, half, _by_speed(rules.solid_m, speed)))
    room = marked & np.asarray(major, bool) & (2 * np.asarray(half, float) >= rules.solid_from_m - 0.05) & (
        signed >= rules.solid_from_kmh)
    kind[room & ahead] = LEFT_SOLID  # traffic keeps left: the line on their own side
    kind[room & back] = RIGHT_SOLID
    kind[room & ahead & back] = SOLID
    if mouths is not None:
        kind[np.asarray(mouths, bool) & (kind != NONE)] = WARNING
    if lane is not None:
        kind[np.asarray(lane, bool) & marked] = LANE
    return kind


@dataclass
class Built:
    meshes: list[Mesh]
    stats: dict = field(default_factory=dict)
    records: list = field(default_factory=list)


def _runs(kind: np.ndarray) -> list[tuple[int, int, int]]:
    edges = np.r_[0, np.flatnonzero(np.diff(kind)) + 1, len(kind)]
    return [(int(a), int(b), int(kind[a])) for a, b in zip(edges, edges[1:]) if kind[a] != NONE]


def material(rules) -> str:
    """The paint between opposing lanes. `rules`: a country's `road_rules.LineRules`, or None where the road's texture has its lines."""
    return lane_marks.YELLOW if rules is not None and rules.colour == "yellow" else lane_marks.MATERIAL


def build(kind: np.ndarray, limit_kmh, rb, s, frame: LocalFrame, rules: LineRules,
          edges: dict[str, np.ndarray] | None = None) -> Built:
    """The lines of `plan` on the ribbon `rb`, whose rows are at stations `s`. `edges`: per side, the stations with a broken
    edge line."""
    s, limit = np.asarray(s, float), np.asarray(limit_kmh, float)
    surf, middles, sides, records = lane_marks._Surface(rb, s), lane_marks.Paint(), lane_marks.Paint(), []
    middle = (surf.off[:, -1] + surf.off[:, 0]) / 2
    metres = dict.fromkeys(NAMES[1:], 0.0)

    def line(t0: float, t1: float, side: float, at=middle, width_m: float = rules.width_m, paint=middles) -> None:
        ts = np.unique(np.concatenate([[t0, t1], s[(s > t0) & (s < t1)]]))
        o = np.interp(ts, s, at) + side
        k = np.arange(len(ts) - 1) * 2
        paint.put(np.stack([surf.at(ts, o + width_m / 2), surf.at(ts, o - width_m / 2)], axis=1).reshape(-1, 3),
                  np.concatenate([np.column_stack([k, k + 1, k + 3]), np.column_stack([k, k + 3, k + 2])]))

    def dashes(a: float, b: float, pattern: tuple[float, float], side: float = 0.0, *where) -> None:
        mark, gap = pattern
        for t in np.arange(np.ceil(a / (mark + gap)) * (mark + gap), b - mark / 2, mark + gap):
            line(float(t), float(min(t + mark, b)), side, *where)

    for i, j, k in _runs(np.asarray(kind)):
        a, b = float(s[i]), float(s[min(j, len(s) - 1)])
        if b - a < 1.0:
            continue
        fast = int(not np.nanmax(np.append(limit[i:j], 0.0)) <= rules.slow_to_kmh or not np.isfinite(limit[i:j]).any())
        if k in (ORDINARY, WARNING) and rules.twin and fast:
            for side in (rules.apart_m, -rules.apart_m):
                dashes(a, b, (rules.ordinary if k == ORDINARY else rules.warning)[fast], side)
        elif k in (ORDINARY, WARNING, LANE):
            dashes(a, b, {ORDINARY: rules.ordinary, WARNING: rules.warning, LANE: rules.lane}[k][fast])
        elif k == SOLID and rules.one_solid:
            line(a, b, 0.0)
        else:
            for side, solid in ((rules.apart_m, k in (LEFT_SOLID, SOLID)), (-rules.apart_m, k in (RIGHT_SOLID, SOLID))):
                line(a, b, side) if solid else dashes(a, b, rules.warning[fast], side)
        metres[NAMES[k]] += b - a
        records.append({"from_m": round(a, 1), "to_m": round(b, 1), "kind": NAMES[k]})
    # The ribbon's first column is on the right of the stations' way, its last on the left.
    for side, column, inward in (("L", -1, -1.0), ("R", 0, 1.0)):
        on = np.asarray((edges or {}).get(side, np.zeros(len(s), bool))).astype(np.int8)
        if rules.lined_edge is not None:
            on = np.where((on > 0) & (np.asarray(kind) != NONE), 2, on)
        for i, j, lined in _runs(on):
            a, b = float(s[i]), float(s[min(j, len(s) - 1)])
            pattern, wide = (rules.lined_edge, rules.lined_edge_width_m) if lined == 2 else (rules.edge, rules.edge_width_m)
            dashes(a, b, pattern, inward * EDGE_INSET_M, surf.off[:, column], wide, sides)
            records.append({"from_m": round(a, 1), "to_m": round(b, 1), "kind": "broken_edge", "side": side})
            metres["broken_edge"] = metres.get("broken_edge", 0.0) + b - a
    return Built(middles.meshes(frame, MESH_NAME, material=material(rules))
                 + sides.meshes(frame, EDGE_MESH_NAME), {k: round(v) for k, v in metres.items() if v}, records)


def major(classes: Sequence[str]) -> np.ndarray:
    return np.array([c.removesuffix("_link") in ("trunk", "primary", "secondary") for c in classes], dtype=bool)
