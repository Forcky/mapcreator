"""One road of a network (`pipeline.network`): where it meets the others, for the stages that build it.

Each road of a network is built by the ordinary stages, in a work folder of its own. Where one ends on another, the
other's side-road stub (`core.stubs`) is the junction: it's cut to JOIN_M, left open, and the road that ends there starts
at the stub's last row instead of at the junction. `joins.json`, in the work folder's root, says so:

- `open_arms`: the side roads (OSM node, way and side) that are another road of the network. Their stubs are drawn as far
  as `stub_m` says and aren't closed.
- `start`, `finish`: the row this road's first or last station must be, off the other road's stub.
- `frame`: the local frame all of them share.
- `along`: points along all of them, so that what's judged on the whole road (how dry its grass is) is the same on each.

A single road has no such file, and every function here then changes nothing.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np

from mapcreator.core import centreline as cl
from mapcreator.core import kerbs, mesh
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import graph as osm_graph

FILE = "joins.json"
FORMAT_VERSION = 1

# How far along the side road, from the other road's middle, a stub that's joined runs before the road of its own takes
# over: the sooner, the less of it is drawn as a side road is. A long, skewed corner takes more room, so the next is
# tried where a stub won't fit.
JOIN_M = (25.0, 35.0, 50.0, 70.0, 100.0)
USUAL_JOIN_M = JOIN_M[1]  # what most corners in a town take, for telling a person how long to draw a road
# The road's line, height, width and cross-fall ease from the stub's last row to its own over this.
EASE_LINE_M = 40.0
EASE_HEIGHT_M = 60.0
EASE_SECTION_M = 30.0
EASE_PATH_M = 6.0  # and what's behind its kerb over this
# The stub's end must lie this near the road's own line: both follow the same mapped road.
MATCH_M = 6.0
SEARCH_M = 200.0  # and this near its end, along it


Arm = tuple[int, int, str]  # a side road at a junction: its OSM node and way, and the side of the route it leaves on


def arm(junction: dict) -> Arm:
    """The side road a junction's record (junctions.json) is for, however the route is cut."""
    return int(junction["node"]), int(junction["way_id"]), junction["side"]


class JoinError(osm_graph.RouteError):
    """Two roads of a network can't be joined; the message says which and why, for the person who drew them."""

    def __init__(self, message: str, *, kind: str = "join_blocked", xy: tuple[float, float] | None = None):
        super().__init__(message, kind=kind, xy=xy)


def long_enough(length_m: float) -> str:
    """How long a road has to be to have room at its joined ends, in words for the person who drew it: to the next 10 m."""
    return f"{math.ceil(round(length_m, 1) / 10) * 10} m"


@dataclasses.dataclass(frozen=True)
class Row:
    """A row across the road where two roads of a network join, looking along the road that starts or ends there."""
    xy: tuple[float, float]
    z: float
    heading: float
    grade: float
    half: float
    slope_left: float
    slope_right: float
    kerb: bool = False  # whether the stub's edges are kerbed, to its last row

    def turned(self) -> Row:
        """The same row looking the other way."""
        return Row(self.xy, self.z, self.heading + math.pi, -self.grade, self.half, self.slope_right, self.slope_left,
                   self.kerb)


def end_row(stub: dict) -> Row:
    """A stub's last row (stubs.json), looking away from the road it leaves."""
    r = stub["rows"]
    half, z = float(r["half_m"][-1]), float(r["z"][-1])
    return Row(tuple(map(float, r["xy"][-1])), z, float(r["heading"][-1]), float(r["grade"][-1]), half,
               (z - float(r["z_left"][-1])) / half, (z - float(r["z_right"][-1])) / half, bool(stub.get("kerb")))


@dataclasses.dataclass(frozen=True)
class Joins:
    open_arms: tuple[Arm, ...] = ()
    start: Row | None = None
    finish: Row | None = None
    frame: LocalFrame | None = None
    along: tuple[tuple[float, float], ...] = ()
    stub_m: tuple[float, ...] = ()  # one for each open arm: how much of its line to draw

    def write(self, work: WorkDir) -> None:
        work.root.mkdir(parents=True, exist_ok=True)
        doc = {"version": FORMAT_VERSION, **dataclasses.asdict(self)}
        (work.root / FILE).write_text(json.dumps(doc, indent=2), encoding="utf-8")

    @property
    def joined_ends(self) -> tuple[bool, bool]:
        return self.start is not None, self.finish is not None

    # -- the route stage ----------------------------------------------------------------------------------------------

    def trimmed(self, route: osm_graph.Route) -> osm_graph.Route:
        """The route from the stubs' ends on, not from the junctions."""
        xy, seg_way = np.asarray(route.xy, float), np.asarray(route.seg_way)
        for row in (self.start, self.finish):  # the start, then, turned round, the finish
            if row is not None:
                xy, seg_way = _cut_to(xy, seg_way, np.array(row.xy))
            xy, seg_way = xy[::-1], seg_way[::-1]
        return dataclasses.replace(route, xy=xy, seg_way=seg_way)

    # -- the profile stage --------------------------------------------------------------------------------------------

    def line(self, line: cl.Centreline) -> cl.Centreline:
        """The centreline with its joined ends moved onto the stubs' last rows, heading as they do."""
        if self.start is None and self.finish is None:
            return line
        xy, heading = line.xy.copy(), line.heading.copy()
        if self.start is not None:
            xy, heading = _onto(line.s, xy, heading, self.start)
        if self.finish is not None:
            back = line.s[-1] - line.s[::-1]
            rxy, rh = _onto(back, xy[::-1], heading[::-1] + math.pi, self.finish.turned())
            xy, heading = rxy[::-1], rh[::-1] - math.pi
        near = np.zeros(len(line.s), dtype=bool)
        if self.start is not None:
            near |= line.s <= EASE_LINE_M + 2
        if self.finish is not None:
            near |= line.s[-1] - line.s <= EASE_LINE_M + 2
        curvature = np.where(near, np.gradient(heading, line.s), line.curvature)
        return dataclasses.replace(line, xy=xy, heading=heading, curvature=curvature)

    def height(self, s: np.ndarray, z: np.ndarray, grade: np.ndarray, vc: np.ndarray) -> tuple[np.ndarray, ...]:
        """The road's height, grade and vertical curvature, with its joined ends at the stubs' height and grade."""
        z, grade, vc = z.copy(), grade.copy(), vc.copy()
        for row, d, way in ((self.start, s - s[0], 1.0), (self.finish and self.finish.turned(), s[-1] - s, -1.0)):
            if row is None:
                continue
            i = 0 if way > 0 else -1
            dz, dg = row.z - z[i], row.grade - way * grade[i]
            t = np.clip(d / EASE_HEIGHT_M, 0.0, 1.0)
            # Quintic: height, grade and curvature all run out to nothing.
            a, a1, a2 = _hermite0(t)
            b, b1, b2 = _hermite1(t)
            z += dz * a + dg * EASE_HEIGHT_M * b
            grade += way * (dz * a1 / EASE_HEIGHT_M + dg * b1)
            vc += dz * a2 / EASE_HEIGHT_M ** 2 + dg * b2 / EASE_HEIGHT_M
        return z, grade, vc

    # -- the section stage --------------------------------------------------------------------------------------------

    def across(self, s: np.ndarray, half_l, half_r, slope_l, slope_r) -> tuple[np.ndarray, ...]:
        """The road's half widths and cross-falls, with its joined ends as wide and as steep across as the stubs."""
        out = [np.asarray(a, float).copy() for a in (half_l, half_r, slope_l, slope_r)]
        for row, d, i in ((self.start, s - s[0], 0), (self.finish, s[-1] - s, -1)):
            if row is None:
                continue
            w = _hermite0(np.clip(d / EASE_SECTION_M, 0.0, 1.0))[0]
            for a, want in zip(out, (row.half, row.half, row.slope_left, row.slope_right)):
                a += (want - a[i]) * w
        return tuple(out)

    def kerbed(self, s: np.ndarray, plan: kerbs.Plan) -> kerbs.Plan:
        """The road's kerbs with those of the stubs it's joined to carried on: where it's kerbed there itself its own
        starts at full height, its back edge easing out from the stub's to the footpath's, and where it isn't the stub's
        runs out over `kerbs.KERB_TAPER_M`."""
        kerb, path, paved = ({side: v.copy() for side, v in a.items()} for a in (plan.kerb, plan.path, plan.paved))
        behind = mesh.VERGE_M - kerbs.CHANNEL_M  # how far behind the kerb's face a stub's kerb reaches
        for row, d in ((self.start, s - s[0]), (self.finish, s[-1] - s)):
            if row is None or not row.kerb:
                continue
            fade = _hermite0(np.clip(d / kerbs.KERB_TAPER_M, 0.0, 1.0))[0]
            for side in "LR":
                full = np.flatnonzero(kerb[side] >= 0.99)
                if len(full) and d[full].min() <= kerbs.KERB_TAPER_M + 1:
                    kerb[side] = np.where(d <= d[full].min(), 1.0, kerb[side])
                    w = _hermite0(np.clip(d / EASE_PATH_M, 0.0, 1.0))[0]
                    path[side] += (behind - path[side]) * w
                    paved[side] = np.minimum(paved[side], path[side])
                else:
                    near = fade > kerb[side]
                    kerb[side] = np.where(near, fade, kerb[side])
                    path[side], paved[side] = np.where(near, behind, path[side]), np.where(near, 0.0, paved[side])
        return dataclasses.replace(plan, kerb=kerb, path=path, paved=paved)

    def shortened(self, found: list[dict]) -> list[dict]:
        """The junctions with the open ones' lines cut to where the other road takes over, and marked `open`; `beyond` is
        the rest of each line."""
        reach = dict(zip(self.open_arms, self.stub_m, strict=True))
        out = []
        for j in found:
            if arm(j) in reach:
                line, rest = _split(np.asarray(j["line"], float), reach[arm(j)])
                j = {**j, "open": True, "line": line.tolist(), "beyond": rest.tolist()}
            out.append(j)
        return out


def load(work: WorkDir) -> Joins | None:
    """The work folder's joins, or None for a road that's built on its own."""
    path = work.root / FILE if work is not None else None
    if path is None or not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))

    def row(d):
        return None if d is None else Row(**{**d, "xy": tuple(d["xy"])})

    return Joins(tuple((n, w, side) for n, w, side in doc["open_arms"]), row(doc["start"]), row(doc["finish"]),
                 LocalFrame(**doc["frame"]) if doc["frame"] else None, tuple(map(tuple, doc["along"])),
                 tuple(doc["stub_m"]))


def closed(records: list[dict]) -> list[dict]:
    """The stubs that get a closure: all but those another road of the network carries on from."""
    return [r for r in records if not r.get("open")]


def _split(line: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    s = cl.cumulative(line)
    if s[-1] <= reach:
        return line, line[-1:]
    k = int(np.searchsorted(s, reach))
    at = [[np.interp(reach, s, line[:, 0]), np.interp(reach, s, line[:, 1])]]
    return np.vstack([line[:k], at]), np.vstack([at, line[k:]])


def _cut_to(xy: np.ndarray, seg_way: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The polyline from its point nearest `p` on, looked for in its first SEARCH_M."""
    s = cl.cumulative(xy)
    a, d = xy[:-1], np.diff(xy, axis=0)
    t = np.clip(((p - a) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-12), 0.0, 1.0)
    at = a + t[:, None] * d
    gap = np.where(s[:-1] <= SEARCH_M, np.hypot(*(at - p).T), np.inf)
    k = int(np.argmin(gap))
    if gap[k] > MATCH_M:
        raise JoinError(f"the road runs {gap[k]:.1f} m from where the other road's junction ends")
    rest = xy[k + 1:]
    if len(rest) and np.hypot(*(rest[0] - p)) < 0.5:  # no sliver of a segment
        if len(rest) < 2:
            raise JoinError("the road is too short to join")
        rest, k = rest[1:], k + 1
    return np.vstack([p, rest]), seg_way[k:]


def _onto(s: np.ndarray, xy: np.ndarray, heading: np.ndarray, row: Row) -> tuple[np.ndarray, np.ndarray]:
    """A line's first EASE_LINE_M bent so it starts on `row`, heading as it does."""
    d = s - s[0]
    t = np.clip(d / EASE_LINE_M, 0.0, 1.0)
    turn = (row.heading - heading[0] + math.pi) % (2 * math.pi) - math.pi
    a, a1, _ = _hermite0(t)
    b, b1, _ = _hermite1(t)
    left = np.array([-math.sin(heading[0]), math.cos(heading[0])])
    off = np.array(row.xy) - xy[0]
    slope = math.tan(turn)
    moved = xy + a[:, None] * off + (slope * EASE_LINE_M * b)[:, None] * left
    along = np.column_stack([np.cos(heading), np.sin(heading)])
    along = along + (a1 / EASE_LINE_M)[:, None] * off + (slope * b1)[:, None] * left
    new = np.arctan2(along[:, 1], along[:, 0])
    new = heading + (new - heading + math.pi) % (2 * math.pi) - math.pi
    # The first row is the stub's to the last digit, so the two roads share its corners.
    moved[0], new[0] = row.xy, heading[0] + turn
    return moved, new


def _hermite0(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1 at t = 0 and 0 at t = 1, level and straight at both; with its first two derivatives."""
    return (1 - 10 * t**3 + 15 * t**4 - 6 * t**5, -30 * t**2 + 60 * t**3 - 30 * t**4,
            -60 * t + 180 * t**2 - 120 * t**3)


def _hermite1(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """0 at both ends, with a slope of 1 at t = 0 and level at t = 1, straight at both; with its derivatives."""
    return (t - 6 * t**3 + 8 * t**4 - 3 * t**5, 1 - 18 * t**2 + 32 * t**3 - 15 * t**4,
            -36 * t + 96 * t**2 - 60 * t**3)
