"""Trackside cameras for the game's replays: `data/cameras.ini`, one set for each layout.

**Every place is an estimate:** a camera by each corner, and more between them so that none has more than MAX_GAP_M of
road to itself. Each shows the cars coming and a little of them going, then hands over to the next. Of the places
within reach (`_spots`) it takes the one that sees most of its stretch over the ground as built and past the venue's
buildings, passing neither too close nor too far away. Trees aren't looked at.

**The file.** `[HEADER]` with VERSION 3, the number of cameras and the set's name, then a `[CAMERA_n]` each from 0.
IN_POINT and OUT_POINT are fractions of the AI line, end to end from 0 to 1. A camera on both sides of the start line is
written twice, first and last, since a stretch that runs over the line can leave the game without a camera for a replay
started there. The keys are those of modders' guides (site.hagn.io, "cameras.ini"; assettocorsamods.net, "How can I make
Track cams"; overtake.gg, "Track Cameras - a tutorial"). In game on 23 Dec 2026 they switched where the file says, with
the cars in view.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import shapely

from mapcreator.core.package import ini
from mapcreator.core.race import Built, Context, Venue

FILE = "cameras.ini"
SET_NAME = "Trackside"
CORNERS_APART_M = 90.0  # corners nearer than this share a camera
MAX_GAP_M = 260.0
AFTER_M = 45.0  # a camera keeps a car this long after it passes, or a third of the way to the next
ALONG_M = (0.0, 20.0, -20.0)  # places tried: along the road from the corner,
OUT_M = (7.0, 11.0, 16.0)  # out from its edge,
UP_M = (3.0, 6.0)  # and over the ground
TARMAC_CLEAR_M = 4.0
CAR_M = 0.8  # the height looked at
SAMPLE_M = 20.0
RAY = np.linspace(0.08, 0.92, 8)
FRAME_M = 9.0  # what a view is high, at the car
FOV_FAR, FOV_NEAR = (6.0, 30.0), (25.0, 55.0)  # degrees, least and most


class _Way:
    """The track as one layout drives it: metres on from the start line, or up a hillclimb, from the end it starts at."""

    def __init__(self, ctx: Context, reverse: bool):
        self.ctx, self.sign, self.lap, self.closed = ctx, -1.0 if reverse else 1.0, ctx.length, ctx.closed
        self.zero = ctx.start_m if self.closed else ctx.length if reverse else 0.0

    def station(self, u):
        s = self.zero + self.sign * np.asarray(u, float)
        return s % self.lap if self.closed else np.clip(s, 0.0, self.lap)

    def on(self, station: float) -> float:
        u = self.sign * (station - self.zero)
        return u % self.lap if self.closed else u

    def points(self, u: np.ndarray) -> np.ndarray:
        s = self.station(u)
        return np.column_stack([np.interp(s, self.ctx.s, v) for v in (self.ctx.xy[:, 0], self.ctx.xy[:, 1], self.ctx.z)])


def _places(way: _Way) -> list[float]:
    """Where along the lap the cameras go: by the corners, then evenly between those far apart."""
    at: list[float] = []
    for u in sorted(way.on(c.apex_m) for c in way.ctx.corners):
        if not at or u - at[-1] >= CORNERS_APART_M:
            at.append(u)
    if not way.closed:
        at = at or [way.lap / 2]
        before, after = (math.ceil(d / MAX_GAP_M) for d in (at[0], way.lap - at[-1]))
        out = [at[0] * k / before for k in range(1, before)]
        out += [at[-1] + (way.lap - at[-1]) * k / after for k in range(after)]
        for a, b in zip(at[:-1], at[1:]):
            n = math.ceil((b - a) / MAX_GAP_M)
            out += [a + (b - a) * k / n for k in range(n)]
        return sorted(out)
    if len(at) > 1 and at[0] + way.lap - at[-1] < CORNERS_APART_M:
        at.pop()
    at = at or [0.0]
    out = []
    for a, b in zip(at, [*at[1:], at[0] + way.lap]):
        n = math.ceil((b - a) / MAX_GAP_M)
        out += [(a + (b - a) * k / n) % way.lap for k in range(n)]
    return sorted(out)


def _seen(ctx: Context, cam: np.ndarray, cars: np.ndarray, blocks) -> float:
    """The share of `cars` in sight of `cam`."""
    rays = cam + (cars[:, None, :] - cam) * RAY[None, :, None]
    ground = np.asarray(ctx.ground(rays[..., 0], rays[..., 1]), float)
    clear = ~(np.where(np.isfinite(ground), ground, -np.inf) > rays[..., 2]).any(axis=1)
    if blocks is not None:
        sight = shapely.linestrings(np.stack([np.broadcast_to(cam[:2], (len(cars), 2)), cars[:, :2]], axis=1))
        clear &= ~shapely.intersects(blocks, sight)
    return float(clear.mean())


def _spots(ctx: Context, station: float, blocks):
    """The places a camera could stand near `station`: (e, n, height)."""
    for along in ALONG_M:
        p = ctx.at(station + along)
        for side, half in ((1.0, p["half_left"]), (-1.0, p["half_right"])):
            for out in OUT_M:
                e, n = ctx.beside(station + along, side * (half + out))
                here = shapely.Point(e, n)
                if shapely.dwithin(ctx.tarmac, here, TARMAC_CLEAR_M) or (
                        blocks is not None and shapely.dwithin(blocks, here, 1.0)):
                    continue
                h = float(np.asarray(ctx.ground(np.array([e]), np.array([n]))).ravel()[0])
                for up in UP_M:
                    yield np.array([e, n, (h if math.isfinite(h) else p["z"]) + up])


def _fov(distance: float, limits: tuple[float, float]) -> float:
    return round(float(np.clip(2 * math.degrees(math.atan(FRAME_M / 2 / max(distance, 1.0))), *limits)), 1)


def plan(venue: Venue, ctx: Context) -> list[dict]:
    """The cameras of both directions, `from_m` and `to_m` being metres on from the start line as each drives."""
    walls = [shapely.Polygon(b["xy"]).buffer(0) for b in venue.buildings if len(b["xy"]) > 3]
    blocks = shapely.union_all(walls) if walls else None
    if blocks is not None:
        shapely.prepare(blocks)
    shapely.prepare(ctx.tarmac)
    out = []
    for direction, reverse in (("forward", False), ("reverse", True)):
        way = _Way(ctx, reverse)
        at = _places(way)
        gaps = [((b - a) % way.lap) or way.lap for a, b in zip(at, [*at[1:], at[0]])]
        for k, u in enumerate(at):
            to = u + min(AFTER_M, gaps[k] / 3)
            start = at[k - 1] + min(AFTER_M, gaps[k - 1] / 3)
            if not way.closed:  # the first has the road from its start, the last to its end
                start, to = start if k else 0.0, to if k + 1 < len(at) else way.lap
            length = ((to - start) % way.lap) or way.lap
            start = to - length
            cars = way.points(np.linspace(start, to, max(int(length / SAMPLE_M), 2) + 1)) + [0.0, 0.0, CAR_M]
            best = None
            for cam in _spots(ctx, way.station(u), blocks):
                far = np.linalg.norm(cars - cam, axis=1)
                seen = _seen(ctx, cam, cars, blocks)
                score = 4 * seen - abs(far.min() - 14.0) / 20
                if best is None or score > best[0] + 1e-9:
                    best = (score, cam, seen, far)
            if best is None:  # no room beside the road: the one before keeps the cars
                continue
            _, cam, seen, far = best
            out.append({"direction": direction, "at": [round(float(v), 2) for v in cam], "from_m": round(start % way.lap, 1),
                        "to_m": round(to % way.lap if way.closed else to, 1), "seen": round(seen, 2), "fov": [_fov(far.max(), FOV_FAR),
                                                                                      _fov(far.min(), FOV_NEAR)],
                        "estimated": True})
    return out


def _views(records: list[dict], lap: float, closed: bool = True) -> list[tuple[dict, float, float]]:
    """Each camera's stretch as fractions of the lap, end to end from 0 to 1; the one over the start line comes twice.
    Up a hillclimb the last one has the rest of the road."""
    order = sorted(records, key=lambda r: r["to_m"])
    ends = [r["to_m"] / lap for r in order]
    out = [(r, a, b) for r, a, b in zip(order, [0.0, *ends], ends) if b > a]
    if ends[-1] < 1.0:
        out.append((order[0 if closed else -1], ends[-1], 1.0))
    return out


def line_fraction(ctx: Context, reverse: bool) -> Callable[[float], float]:
    """Metres on from the start line, as the layout drives (`_Way`), to how far along its AI line that is, 0 to 1: what
    the game's data files go by."""
    way, line = _Way(ctx, reverse), ctx.line
    e, n, _ = ctx.frame.from_ac(line.pos)
    u = np.array([way.on(ctx.station(float(a), float(b))[0]) for a, b in zip(e, n)])
    if not way.closed:
        u = np.maximum.accumulate(u)
        return lambda x: float(np.interp(x, u, line.length) / line.length[-1])
    u = np.unwrap(u, period=way.lap)
    u -= way.lap * round(u[0] / way.lap)
    u = np.maximum.accumulate(u)
    return lambda x: float(np.interp(x, np.append(u, u[0] + way.lap), np.append(line.length, line.lap)) / line.lap)


def layout(ctx: Context, lay) -> Built:
    records = [r for r in ctx.records.get("cameras", []) if r["direction"] == ("reverse" if lay.reverse else "forward")]
    if not records:
        return Built()
    way = _Way(ctx, lay.reverse)
    along = line_fraction(ctx, lay.reverse)
    views = _views(records, way.lap, way.closed)
    cuts = [0.0, *(along(b * way.lap) for _, _, b in views[:-1]), 1.0]
    sections = [("HEADER", {"VERSION": "3", "CAMERA_COUNT": str(len(views)), "SET_NAME": SET_NAME})]
    for k, (r, a, b) in enumerate(views):
        cam = ctx.frame.to_ac(*r["at"])
        mid = way.points(np.array([(a + b) / 2 * way.lap]))[0]
        fwd = ctx.frame.to_ac(*mid) - cam
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        up = np.cross(right / np.linalg.norm(right), fwd)
        sections.append((f"CAMERA_{k}", {
            "NAME": f"Camera {k + 1}", "POSITION": _vector(cam), "FORWARD": _vector(fwd), "UP": _vector(up),
            "MIN_FOV": f"{r['fov'][0]:g}", "MAX_FOV": f"{r['fov'][1]:g}",
            "IN_POINT": f"{cuts[k]:.5f}", "OUT_POINT": f"{cuts[k + 1]:.5f}",
            "SHADOW_SPLIT0": "50", "SHADOW_SPLIT1": "180", "SHADOW_SPLIT2": "600",
            "NEAR_PLANE": "0.5", "FAR_PLANE": "5000", "MIN_EXPOSURE": "0", "MAX_EXPOSURE": "10000",
            "DOF_FACTOR": "10", "DOF_RANGE": "10000", "DOF_FOCUS": "0", "DOF_MANUAL": "0",
            "SPLINE": "", "SPLINE_ROTATION": "0", "FOV_GAMMA": "0", "SPLINE_ANIMATION_LENGTH": "15", "IS_FIXED": "0"}))
    return Built(data={FILE: ini(sections)})


def _vector(v: np.ndarray) -> str:
    return " ,".join(f"{x:.4f}" for x in v)
