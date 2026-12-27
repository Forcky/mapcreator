"""The ACT's own road signs, one by one, from the ACT's one mirror (`act.assets`): regulatory, speed and warning signs,
each at its post.

**The dataset** ("ACTGOV Sign Group Assets", 76,831 posts, 27 Dec 2026) gives a post's place and the codes of its signs
(`SIGN_BLADE_CODES`: "W5-10, W8-2(20)"), AS 1742's, with what a sign reads in the brackets. Kept (`signs_from`): the codes of
KEPT, a record each, in the post's order. Left out: street names, direction signs, parking and bus zones, and the speed
signs on a post with a school zone's sign or a time plate, whose limit holds only at some hours.

**The way a sign faces isn't recorded,** so it's worked out here (`Roads`) from the lines of the ACT's own roads, those its
speed zones are drawn on:
- **Beside a road** a sign faces the traffic that has it on the left. Of 422 curve signs (27 Dec 2026), the road bends only
  ahead of that traffic at 32% and only behind it at 10%; at the rest it bends both ways or neither.
- **A give way, stop or roundabout sign** stands where two roads or more meet, so the nearest line may be the other road's.
  It faces the traffic that has it on the left and a junction close ahead (JUNCTION_M). 3,757 of 5,045 beside the road have
  one such road, or one clearly nearest. The others are left out, and so are those in medians, which are mostly for the
  traffic that crosses there: put up for the road's own, they'd tell it to stop where it needn't.
- **In a median** ("ROAD MEDIAN" in the post's location) it's on its reader's right. Which carriageway's isn't known, so it's
  given that side and no bearing: it stands only beside a one-way carriageway (`core.posted_signs.match`).
- **Where two roads that run differently are about as near,** nothing is said, and the route's own line decides.

**Curves:** the ACT's codes don't say which way a curve sign bends ("W1-3"), so it's read off the road's line ahead (`_bend`).
Where the line doesn't bend clearly, the sign is left out.

**Two limits on one post** (73 posts) are two signs back to back. Which faces whom isn't known, so each takes the road's own
limit for its traffic.

**It isn't every sign** (`COMPLETE`): the roads the National Capital Authority looks after are missing, so OpenStreetMap's
signs and the made-up speed signs stay where the ACT has none near.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import shapely

from mapcreator.core.posted_signs import AREA, ON_LINE_M, SPEED, Sign, plain_code
from mapcreator.providers.act import assets

ATTRIBUTION = assets.SIGNS_ATTRIBUTION
COMPLETE = COMPLETE_RULES = False
SPEED_CODES = {"R4-1": SPEED, "R4-10": AREA}
PART_TIME = re.compile(r"R4-8|R4-9|R9-")  # a school zone's sign, or a plate of hours
YIELDING = frozenset({"R1-1", "R1-2", "R1-3"})
KEPT = re.compile(r"(?:R[12]|R4-2$|R6|W\d)")
CURVES = frozenset({"W1-1", "W1-2", "W1-3", "W1-4", "W1-7"})
UNITS = {"W8-2": "km/h", "W8-5": "m", "W8-17-1": "km", "W8-17-2": "m"}  # what a plate's number counts
SPEEDS = range(10, 111, 10)
REACH_M = 20.0  # 95% of give way and stop signs are within 18 m of a road's line
JUNCTION_M = 30.0
CLEARER = 1.5  # a road this many times as near, and a metre more, is the sign's
SAME_WAY_DEG = 45.0
BEND_M, BEND_DEG = 200.0, 15.0  # how far ahead a curve sign's bend is looked for, and the least it turns
_BLADE = re.compile(r"([A-Z]{1,3}\d*-[A-Z]?\d+(?:[-/]\d+)*(?:MOD\d*)?)\s*(?:\(([^)]*)\))?")


def blades(codes) -> list[tuple[str, str]]:
    """A post's signs, (code, what's in its brackets) each. A side stays with the code: "R2-6(L)"."""
    out = []
    for code, said in _BLADE.findall(str(codes or "").upper()):
        said = said.strip()
        out.append((f"{code}({said})", "") if said in ("L", "R") else (code, said))
    return out


class Roads:
    """The ACT's road lines: which way a sign beside one faces."""

    def __init__(self, lines: Iterable[shapely.LineString]):
        self.lines = list(lines)
        self.tree = shapely.STRtree(self.lines)
        ends = [np.round(line.coords[k], 0) for line in self.lines for k in (0, -1)]
        self.ends = Counter((float(e), float(n)) for e, n in ends)

    def _near(self, xy) -> list[tuple[float, int, np.ndarray, float]]:
        """The roads that have the point on the left of their traffic one way: (metres off, line, which way that traffic
        goes, metres along the line), the nearest first."""
        p, out = shapely.Point(xy), []
        for i in self.tree.query(p, predicate="dwithin", distance=REACH_M):
            line = self.lines[i]
            at = line.project(p)
            if not 0.0 < at < line.length:
                continue
            a, b, foot = (np.array(line.interpolate(d).coords[0]) for d in (max(at - 1.0, 0.0), min(at + 1.0, line.length), at))
            u, v = (b - a) / np.hypot(*(b - a)), np.asarray(xy, float) - foot
            left = float(u[0] * v[1] - u[1] * v[0])
            if abs(left) >= ON_LINE_M:
                out.append((float(np.hypot(*v)), int(i), u if left > 0 else -u, at))
        return sorted(out, key=lambda r: (r[0], r[1]))

    def _meets_ahead(self, i: int, way: np.ndarray, at: float) -> bool:
        """Whether the traffic going `way` from `at` on a line comes to a junction within JUNCTION_M."""
        line = self.lines[i]
        on = self._runs_with(i, way, at)
        end = np.round(line.coords[-1 if on else 0], 0)
        return (line.length - at if on else at) <= JUNCTION_M and self.ends[(float(end[0]), float(end[1]))] >= 3

    def _runs_with(self, i: int, way: np.ndarray, at: float) -> bool:
        line = self.lines[i]
        a, b = (np.array(line.interpolate(d).coords[0]) for d in (max(at - 1.0, 0.0), min(at + 1.0, line.length)))
        return bool((b - a) @ way > 0)

    def reader(self, xy, yields: bool = False) -> tuple[int, np.ndarray, float] | None:
        """The road a sign is on (line, the way its readers travel, metres along), or None where it can't be told."""
        near = self._near(xy)
        if yields:
            near = [r for r in near if self._meets_ahead(r[1], r[2], r[3])]
        if not near:
            return None
        far, i, way, at = near[0]
        other = [d for d, _, w, _ in near if w @ way < np.cos(np.radians(SAME_WAY_DEG))]
        return (i, way, at) if not other or min(other) > CLEARER * far + 1.0 else None

    def bend(self, i: int, way: np.ndarray, at: float) -> str | None:
        """"L" or "R", the way the road first bends ahead, or None where it doesn't clearly."""
        line = self.lines[i]
        on = self._runs_with(i, way, at)
        ahead = np.arange(0.0, min(line.length - at if on else at, BEND_M), 10.0)
        if len(ahead) < 4:
            return None
        d = np.diff([line.interpolate(at + x if on else at - x).coords[0] for x in ahead], axis=0)
        turned = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        turned = np.degrees(turned - turned[0])
        past = np.flatnonzero(np.abs(turned) >= BEND_DEG)
        return None if not len(past) else "L" if turned[past[0]] > 0 else "R"


def signs_from(features: Iterable[dict], roads: Roads) -> list[Sign]:
    """The signs of the posts that stand, a record each (module notes), their places in `assets.EPSG`."""
    posts, xy = [], []
    for f in features:
        a, g = f.get("attributes") or {}, f.get("geometry") or {}
        got = blades(a.get("SIGN_BLADE_CODES"))
        if g.get("x") in (None, "NaN") or a.get("OPERATIONAL_STATE") not in ("ACTIVE", None):
            continue
        if any(KEPT.match(code) or code in SPEED_CODES for code, _ in got):
            posts.append((str(a.get("OBJECTID")), "MEDIAN" in str(a.get("LOCATION") or "").upper(), got))
            xy.append((g["x"], g["y"]))
    out = []
    for (post, median, got), at in zip(posts, assets.to_road_frame(xy) if xy else ()):
        out += _post(post, median, got, (float(at[0]), float(at[1])), roads)
    return out


def _post(post: str, median: bool, got: Sequence[tuple[str, str]], xy, roads: Roads) -> list[Sign]:
    on = None if median else roads.reader(xy, yields=any(code in YIELDING for code, _ in got))
    faces = None if on is None else round(float(np.degrees(np.arctan2(-on[1][0], -on[1][1]))) % 360.0, 1)
    side = "right" if median else None
    part_time = any(PART_TIME.match(code) for code, _ in got)
    limits = {said for code, said in got if code in SPEED_CODES}
    out = []
    for k, (code, said) in enumerate(got, 1):
        kind, value, text, way = plain_code(code), None, None, faces
        if code in SPEED_CODES:
            if part_time or not said.isdigit() or int(said) not in SPEEDS:
                continue
            kind, value = SPEED_CODES[code], int(said)
            if len(limits) > 1:  # back to back
                if faces is None or len(limits) > 2:
                    continue
                value, way = None, faces if said == min(limits) else round((faces + 180.0) % 360.0, 1)
        elif not KEPT.match(code) or "MOD" in code or "/" in code or not kind:
            continue
        elif code in YIELDING and way is None:
            continue
        elif code in CURVES:
            bend = roads.bend(*on) if on is not None else None
            if bend is None:
                continue
            kind = f"{code}({bend})"
        elif code in UNITS:
            if not said.isdigit():
                continue
            text = f"{said} {UNITS[code]}"
        out.append(Sign(id=f"{post}/{k}", xy=xy, kind=kind, value=value, faces=way, side=side, post=post, text=text))
    return out


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int, source: str = "") -> list[Sign]:
    """The mirror's signs in `bbox` (in `epsg`, the route's CRS), their places in `epsg`."""
    from pyproj import Transformer

    from mapcreator.providers.speed_zones import _bounds

    same = epsg == assets.EPSG
    rows = assets.road_signs(path, bbox if same else _bounds(bbox, epsg, assets.EPSG))
    x, y = [r[-2] for r in rows], [r[-1] for r in rows]
    if not same and rows:
        x, y = Transformer.from_crs(assets.EPSG, epsg, always_xy=True).transform(x, y)
    return [Sign(id=i, xy=(float(e), float(n)), kind=kind, value=value, faces=faces, side=side, post=post, source=source,
                 text=text)
            for (i, kind, value, faces, side, post, text, _, _), e, n in zip(rows, x, y)
            if bbox[0] <= e <= bbox[2] and bbox[1] <= n <= bbox[3]]
