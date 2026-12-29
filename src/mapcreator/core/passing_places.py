"""Passing places on a road with one lane: where OpenStreetMap maps one, the road is wider on one side for a car's length or
two, so that two can pass.

**How big:** 5.5 m of road in all, level over LONG_M and tapering to nothing over TAPER_M at either end. Suffolk County
Council's drawing DM 000 12 gives a passing place's road 5.5 m at least; the lengths are the middle of what stands beside 16
mapped ones in the Lake District, on Dartmoor and in Snowdonia in the 1 m heights (29 Dec 2026).

**Which side:** as mapped (`side`, or `passing_place=left`), which 3 in 100 are. Otherwise the side where the ground lies level
with the road furthest out, and further than it does past either end of the place. Of 238 British ones whose side is mapped
and whose ground is surveyed, that tells a side for 139, and 76% of those are right (29 Dec 2026). Where the heights don't
tell, as 30 m ones don't, the side is made up, the same one every time.

The road itself is widened (`plan`), so a car can stand there and everything beside it moves out. The AI cars' line keeps
to the lane (`layout.RoadModel.aside_left`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import shapely

WIDTH_M = 5.5
LONG_M, TAPER_M = 12.0, 7.0
LEAST_M = 0.8  # a road with less than this to gain has room for two already
NEAR_M = 6.0  # a place mapped further from the route is on another road
JUNCTION_M = 20.0  # from a side road's middle, whose mouth is wide enough
LEVEL = 0.12  # ground falling or rising more than this across the road isn't level with it
LOOK_M, STEP_M = 6.0, 0.25  # how far out is looked at, and how often
CLEAR_M = 0.75  # one side is level this much further out than the other, or it isn't told


@dataclass(frozen=True)
class Place:
    xy: tuple[float, float]
    side: str = ""  # "L", "R" or "LR" along the road as it's mapped; "": not mapped


def _level(z: np.ndarray) -> np.ndarray:
    """How far out from the road each row of heights stays level, metres."""
    ok = np.abs(np.diff(z, axis=1)) <= LEVEL * STEP_M
    return np.where(ok.all(axis=1), ok.shape[1], np.argmin(ok, axis=1)) * STEP_M


def _side(at: np.ndarray, beyond: np.ndarray, xy, normal, half: dict, sample: Callable) -> str:
    """The side with level ground beside stations `at`, more of it than beside those `beyond` the place's ends."""
    more = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        def level(rows, side=side, sign=sign):
            out = sign * (half[side][rows, None] - 0.5 + np.arange(0.0, LOOK_M, STEP_M))
            p = xy[rows, None] + normal[rows, None] * out[..., None]
            z = np.asarray(sample(p[..., 0].ravel(), p[..., 1].ravel()), float).reshape(out.shape)
            return float(np.median(_level(z))) if len(rows) else 0.0

        more[side] = level(at) - level(beyond)
    side = max(more, key=more.get)
    return side if more[side] >= CLEAR_M and more[side] - min(more.values()) >= CLEAR_M else ""


def plan(places: Sequence[Place], s, xy, heading, half_l, half_r, *, backwards=None, blocked=None, junctions_m=(),
         sample: Callable | None = None, fine=None) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """How much wider the road is on its left and right at each station, and each passing place built. `backwards`: the
    stations where the route goes against the road as mapped; `blocked`: those that stay as they are (bridges, tunnels, kerbs,
    roundabouts); `junctions_m`: how far along the side roads are; `sample`: the ground's heights, where they're
    `fine` enough to tell a side by."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float)[:, :2], np.asarray(heading, float)
    half = {"L": np.asarray(half_l, float), "R": np.asarray(half_r, float)}
    wider = {side: np.zeros(len(s)) for side in "LR"}
    records: list[dict] = []
    if not len(places) or len(s) < 2:
        return wider["L"], wider["R"], records
    line, normal = shapely.LineString(xy), np.column_stack([-np.sin(heading), np.cos(heading)])
    blocked = np.zeros(len(s), bool) if blocked is None else np.asarray(blocked, bool)
    reach = LONG_M / 2 + TAPER_M
    for place in sorted(places, key=lambda p: p.xy):
        point = shapely.Point(place.xy)
        if line.distance(point) > NEAR_M:
            continue
        at = float(s[0] + line.project(point))
        rows = np.flatnonzero(np.abs(s - at) <= reach)
        gain = WIDTH_M - float(np.median((half["L"] + half["R"])[rows])) if len(rows) else 0.0
        if (at - reach < s[0] or at + reach > s[-1] or gain < LEAST_M or blocked[rows].any()
                or any(abs(at - j) < JUNCTION_M for j in junctions_m)):
            continue
        side, how = place.side, "mapped"
        if side in ("L", "R") and backwards is not None and np.asarray(backwards, bool)[rows].mean() > 0.5:
            side = "LR".replace(side, "")
        if not side and sample is not None and (fine is None or np.asarray(fine, bool)[rows].all()):
            off = np.abs(s - at)
            side, how = _side(np.flatnonzero(off <= LONG_M / 2), np.flatnonzero((off > reach + 2) & (off <= reach + 12)),
                              xy, normal, half, sample), "heights"
        if not side:
            side, how = "LR"[int(abs(place.xy[0]) + abs(place.xy[1])) % 2], "made up"
        bump = np.clip((reach - np.abs(s - at)) / TAPER_M, 0.0, 1.0)
        bump = bump * bump * (3 - 2 * bump) * gain / len(side)
        for k in side:
            wider[k] = np.maximum(wider[k], bump)
        records.append({"at_m": round(at, 1), "side": side, "by": how, "wider_m": round(gain, 2)})
    records.sort(key=lambda r: r["at_m"])
    return wider["L"], wider["R"], records
