"""The overhead wires over tram and light rail tracks, and the poles that hold them.

The tracks are where the map has them (`core.railways`), and so is which of them are electrified. The poles aren't mapped, but
for 94 in the whole country, so they stand by a rule. Its figures come from the standards Melbourne's and Adelaide's tram
companies publish (Yarra Trams' overhead network design and construction, Torrens Connect's TP2-DOC-003519, read 27 Dec 2026):

- **The contact wire** hangs CONTACT_M (5.6 m) above the track, straight from support to support. On a bend it strays no more
  than STRAY_M (300 mm) from the track's middle, so the supports stand closer.
- **On a street** a span wire crosses it from a pole behind one kerb to a pole behind the other, level over the tracks and
  rising 1 in 10 to each pole.
- **On its own reservation** a pole stands between the two tracks, where they leave room for one, with an arm out over each;
  else a pole either side, or one beside a single track.
- **The poles** are plain steel tube, 11 m long with a fifth of it in the ground.

SPACING_M, 30 m, is the usual gap between the mapped ones on a side, most of them Adelaide's.

A pole stands on no road, driveway, track or building, and moves a few metres along to keep clear. Where there's no room for one,
the wire runs on to the next, MAX_GAP_M at most, and stops where that isn't enough. None within a bridge or a tunnel, or under a
bridge over the road. The section stage plans them (`plan`), so that the trees keep off them, and the mesh stage builds them on
the finished ground (`build`). Not solid.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image
from scipy.spatial import cKDTree

from mapcreator.core import power, railways, sprites
from mapcreator.core import streets as streets_core
from mapcreator.core.kerbs import CHANNEL_M
from mapcreator.core.scene import LocalFrame, Material, Mesh

FORMAT_VERSION = 1
FILE = "tram_wires.json"
ATTRIBUTION_NOTE = ("The poles and overhead wires along the tram tracks are estimated: the tracks are where OpenStreetMap maps "
                    "them, and the poles are spaced by a rule.")
KINDS = (railways.TRAM, "light_rail")

REACH_M = 120.0  # from the route: beyond it the wires are a fraction of a pixel wide
SPACING_M = 30.0
LEAST_M = 6.0
STRAY_M = 0.3
MAX_GAP_M = 65.0
MAX_STRAY_M = 1.5  # a wire this far off its track, for want of a pole, isn't drawn
STEP_M = 1.0
ALONG_DEG = 20.0
POLE_BACK_M = 0.5  # from the kerb face to the pole's middle
VERGE_BACK_M = 1.2  # and from the road's edge where it has no kerb
STREET_BACK_M = 0.8  # the same beside a street that's only mapped
TRACK_CLEAR_M = 1.75  # a tram is 2.65 m wide
BESIDE_TRACK_M = 2.2
PAIR_M = (2.6, 8.0)  # two tracks this far apart are one line's
WALL_CLEAR_M = 0.4
ROAD_CLEAR_M = 0.3
ARM_REACH_M = 7.0
TREE_CLEAR_M = 1.2

CONTACT_M = 5.6
RISE = 0.1
POLE_M = 8.8
POLE_SINK_M = 0.5
POLE_RADIUS_M = (0.12, 0.095)  # up to the first joint, and above it
JOINT_M = 5.0
ARM_RADIUS_M = 0.03
ARM_OVER_M = 0.45  # the arm's end above the contact wire it holds
WIRE_RADIUS_M = 0.011  # twice a real one's: thinner, it breaks into dashes
SAG = 1 / 200.0

CHUNK_M = 250.0
LOD_M = {"wire": 350.0, "pole": 700.0}
PREFIX = "TRAMWIRE"
WIRE_MATERIAL, POLE_MATERIAL = "tram_wire", "tram_pole"
COLOURS = {WIRE_MATERIAL: (52, 50, 48), POLE_MATERIAL: (128, 132, 132)}

SPAN, CENTRE, SIDE = "span", "centre", "side"


@dataclass
class Support:
    """A span wire between two poles, or one pole with an arm to each wire. `holds`: the wires' places on it, in plan."""

    kind: str
    poles: list[np.ndarray]
    holds: list[np.ndarray] = field(default_factory=list)

    def record(self) -> dict:
        return {"kind": self.kind, "poles": [np.round(p, 2).tolist() for p in self.poles],
                "holds": [np.round(p, 2).tolist() for p in self.holds]}


@dataclass
class Line:
    """A track at every metre. `on`: where it has a wire that may be held; `hung`: where it may hang."""

    xy: np.ndarray
    s: np.ndarray
    on: np.ndarray
    hung: np.ndarray
    way: np.ndarray  # its direction, a unit vector
    shape: shapely.LineString
    marks: list = field(default_factory=list)  # how far along it each support holds it


def lines_near(doc: dict, route_xy: np.ndarray, blocked: shapely.Geometry | None, kinds: Sequence[str] = KINDS,
               reach_m: float = REACH_M) -> list[Line]:
    out = []
    for t in railways.tracks(doc, route_xy, reach_m=reach_m):
        wired = np.array([p["railway"] in kinds and bool(p.get("electrified")) for p in t.pieces])
        length = t.s[-1] - t.s[0]
        if not wired.any() or length < 10.0:
            continue
        s = np.linspace(0.0, length, int(length / STEP_M) + 1)
        xy = np.column_stack([np.interp(s, t.s - t.s[0], t.xy[:, k]) for k in (0, 1)])
        piece = t.piece[np.clip(np.searchsorted(t.s - t.s[0], s), 0, len(t.s) - 1)]
        hung = wired[piece]
        if blocked is not None:
            hung &= ~shapely.intersects_xy(blocked, xy[:, 0], xy[:, 1])
        way = np.gradient(xy, axis=0)
        way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
        bridge = np.array([bool(p["bridge"]) for p in t.pieces])[piece]
        out.append(Line(xy, s, hung & ~bridge, hung, way, shapely.LineString(xy)))
    return out


def spacing(line: Line, most_m: float = SPACING_M, stray_m: float = STRAY_M, least_m: float = LEAST_M) -> np.ndarray:
    """How far on from each place along a track the next support may stand: nearer on a bend, for the wire's sake."""
    angle = np.unwrap(np.arctan2(line.way[:, 1], line.way[:, 0]))
    k = min(5, max((len(angle) - 1) // 2, 1))
    bend = np.abs(np.gradient(np.convolve(np.pad(angle, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid"), STEP_M))
    gap = np.clip(np.sqrt(8.0 * stray_m / np.maximum(bend, 1e-6)), least_m, most_m)
    n = int(most_m / STEP_M)
    ahead = np.minimum.accumulate(np.lib.stride_tricks.sliding_window_view(np.pad(gap, (0, n), mode="edge"), n + 1), axis=1)
    return np.maximum((ahead >= np.arange(n + 1) * STEP_M).sum(axis=1) - 1, least_m / STEP_M) * STEP_M


class _Planner:
    def __init__(self, lines, tracks, s, xy, heading, half, kerbs, streets, buildings, clear, keep_out, blocked=None):
        self.lines, self.xy = lines, np.asarray(xy, float)[:, :2]
        self.away = np.column_stack([-np.sin(heading), np.cos(heading)])  # to the left
        self.along = np.column_stack([np.cos(heading), np.sin(heading)])
        self.half, self.kerbs, self.clear = half, kerbs, clear
        self.route = cKDTree(self.xy)
        self.roads = [(p, w.width_m) for w in streets if w.kind == streets_core.ROAD
                      for p in streets_core.beside(w.line, self.route, self.along)]
        self.road_tree = shapely.STRtree([p for p, _ in self.roads])
        ribbon = [p.buffer(w / 2, cap_style="flat") for p, w in self.roads]
        ribbon += [w.line.buffer(w.width_m / 2, cap_style="flat") for w in streets
                   if w.kind in (streets_core.DRIVEWAY, streets_core.SERVICE, streets_core.TRACK)]
        self.ribbon = shapely.STRtree(ribbon)
        self.own = streets_core.beside_road(self.xy, heading, half["L"], half["R"]) if len(self.xy) > 1 else shapely.Polygon()
        shapely.prepare(self.own)
        self.walls = shapely.STRtree([b for b in buildings if not b.is_empty])
        self.keep_out = shapely.Polygon() if keep_out is None else keep_out
        shapely.prepare(self.keep_out)
        self.tracks = shapely.STRtree(tracks)
        self.decks = shapely.Polygon() if blocked is None else blocked
        shapely.prepare(self.decks)

    def free(self, p: np.ndarray) -> bool:
        q = shapely.Point(p)
        return not (shapely.dwithin(self.own, q, ROAD_CLEAR_M) or shapely.intersects(self.keep_out, q)
                    or len(self.ribbon.query(q, "dwithin", distance=ROAD_CLEAR_M))
                    or len(self.walls.query(q, "dwithin", distance=WALL_CLEAR_M))
                    or len(self.tracks.query(q, "dwithin", distance=TRACK_CLEAR_M)))

    def _on_route(self, p: np.ndarray, way: np.ndarray) -> int | None:
        """The route's station beside a place on a track, if the track runs along the route's own road there."""
        _, i = self.route.query(p)
        d = p - self.xy[i]
        off = float(d @ self.away[i])
        if abs(way @ self.along[i]) < np.cos(np.radians(ALONG_DEG)) or abs(d @ self.along[i]) > 2.0:
            return None
        return int(i) if -self.half["R"][i] - 0.3 <= off <= self.half["L"][i] + 0.3 else None

    def _kerb_pole(self, i: int, side: str) -> np.ndarray | None:
        k = 0.0 if self.kerbs is None else self.kerbs.k[side][i]
        if k >= 0.99:
            back = CHANNEL_M + POLE_BACK_M
        elif k == 0.0 and self.clear[side][i]:
            back = VERGE_BACK_M
        else:  # where a side road's kerb returns
            return None
        p = self.xy[i] + (1.0 if side == "L" else -1.0) * self.away[i] * (self.half[side][i] + back)
        return p if self.free(p) else None

    def _on_street(self, p: np.ndarray, way: np.ndarray) -> tuple | None:
        """The street a track runs along at a place: the point on its middle, its direction and its width."""
        for k in self.road_tree.query(shapely.Point(p), "dwithin", distance=12.0):
            line, width = self.roads[k]
            m = line.project(shapely.Point(p))
            a, b = (np.array(line.interpolate(v).coords[0]) for v in (max(m - 2.0, 0.0), min(m + 2.0, line.length)))
            d = (b - a) / max(np.hypot(*(b - a)), 1e-9)
            q = np.array(line.interpolate(m).coords[0])
            if np.hypot(*(p - q)) <= width / 2 + 0.3 and abs(d @ way) >= np.cos(np.radians(ALONG_DEG)):
                return q, d, width
        return None

    def at(self, line: Line, j: int) -> Support | None:
        """The support for a track at a place, or None where there's no room for one, or a bridge between its poles and wires."""
        got, p = self._support(line, j), line.xy[j]
        if got is None:
            return None
        far = [2 * got.poles[0] - p] if got.kind == CENTRE else []  # the other track, past a pole between the two
        return None if shapely.intersects(self.decks, shapely.LineString([p, *got.poles, *far, p])) else got

    def _support(self, line: Line, j: int) -> Support | None:
        p, way = line.xy[j], line.way[j]
        left = np.array([-way[1], way[0]])
        i = self._on_route(p, way)
        street = None if i is not None else self._on_street(p, way)
        if i is not None:
            poles = [self._kerb_pole(i, side) for side in "LR"]
        elif street is not None:
            q, d, width = street
            n = np.array([-d[1], d[0]])
            poles = [q + f * n * (width / 2 + STREET_BACK_M) for f in (1.0, -1.0)]
            poles = [q if self.free(q) else None for q in poles]
        else:
            return self._reserved(p, way, left)
        if all(q is not None for q in poles):
            return Support(SPAN, poles)
        got = self._reserved(p, way, left)  # a wide street's trams, down its middle
        if got is not None and got.kind == CENTRE:
            return got
        one = [q for q in poles if q is not None and np.hypot(*(q - p)) <= ARM_REACH_M]
        return Support(SIDE, one[:1]) if one else None

    def _reserved(self, p: np.ndarray, way: np.ndarray, left: np.ndarray) -> Support | None:
        beside = []  # the other track, by how far to the left it is
        for other in self.lines:
            hit = other.shape.intersection(shapely.LineString([p - left * PAIR_M[1], p + left * PAIR_M[1]]))
            for q in shapely.get_coordinates(hit):
                d = float((q - p) @ left)
                if PAIR_M[0] <= abs(d) <= PAIR_M[1]:
                    beside.append(d)
        if beside:
            d = min(beside, key=abs)
            middle = p + left * d / 2
            if self.free(middle):
                return Support(CENTRE, [middle])
            out = [p - left * np.sign(d) * BESIDE_TRACK_M, p + left * (d + np.sign(d) * BESIDE_TRACK_M)]
            return Support(SPAN, out) if all(map(self.free, out)) else None
        for f in (1.0, -1.0):
            if self.free(q := p + f * left * BESIDE_TRACK_M):
                return Support(SIDE, [q])
        return None

    def attach(self, got: Support, line: Line, j: int) -> Support:
        """Hang on a support every track it reaches."""
        p, way = line.xy[j], line.way[j]
        if got.kind == SPAN:
            a, b = got.poles
        else:
            out = p - got.poles[0]
            far = np.hypot(*out)
            a = got.poles[0] + out / far * (1.05 * far if got.kind == CENTRE else max(far + 0.2, ARM_REACH_M))
            b = got.poles[0] - out * 1.4 if got.kind == CENTRE else got.poles[0]
        across = shapely.LineString([a, b])
        for other in self.lines:
            for q in shapely.get_coordinates(other.shape.intersection(across)):
                m = other.shape.project(shapely.Point(q))
                k = int(np.clip(round(m / STEP_M), 0, len(other.s) - 1))
                if other.on[k] and abs(other.way[k] @ way) >= np.cos(np.radians(ALONG_DEG)) and all(
                        abs(m - v) > 1.0 for v in other.marks):
                    other.marks.append(float(m))
                    got.holds.append(np.asarray(q, float))
        return got


def plan(doc: dict | None, s, xy, heading, half_l, half_r, kerbs=None, streets: Sequence = (), buildings: Sequence = (),
         clear: dict | None = None, blocked: shapely.Geometry | None = None, keep_out: shapely.Geometry | None = None
         ) -> tuple[list[Support], list[np.ndarray]]:
    """The supports along a route's tram tracks, and the contact wires: each one's places from support to support. `doc`:
    railways.json; `streets` and `buildings`: what's mapped beside the route; `clear`: per side, where the road's edge is free of
    side roads; `blocked`: the ground with none over it (bridges and tunnels); `keep_out`: with no pole on it."""
    if doc is None:
        return [], []
    n = len(s)
    lines = lines_near(doc, np.asarray(xy, float)[:, :2], blocked)
    if not lines:
        return [], []
    every = [shapely.LineString(p["xy"]) for pieces in doc["lines"] for p in pieces if len(p["xy"]) >= 2]
    half = {"L": np.asarray(half_l, float), "R": np.asarray(half_r, float)}
    way = _Planner(lines, every, s, xy, np.asarray(heading, float), half, kerbs, streets, buildings,
                   clear or {k: np.ones(n, bool) for k in "LR"}, keep_out, blocked)
    supports = []
    for line in sorted(lines, key=lambda v: -sum(way._on_route(p, w) is not None for p, w in zip(v.xy[::10], v.way[::10]))):
        supports += along_track(line, spacing(line), way.at, way.attach)
    return supports, wires_between(lines, blocked=blocked)


def along_track(line: Line, gap: np.ndarray, support_at: Callable, attach: Callable) -> list:
    """The supports along a track, `gap` apart at most where there's room for them, those it shares with another counted."""
    supports = []
    for i0, i1 in railways.runs(line.on):
        at, end = line.s[i0], line.s[i1 - 1]
        last = None
        while True:
            room = gap[min(int(round(at / STEP_M)), len(gap) - 1)]
            want = at + (0.0 if last is None else room)
            if want > end:
                break
            held = [m for m in line.marks if at + 1e-6 < m <= want + 0.2 * room or last is None and abs(m - at) < 0.5 * room]
            if held:
                at = last = max(held)
                continue
            got = None
            for d in np.arange(0.0, 0.6 * room, 2.0):
                for f in (1.0, -1.0) if d else (1.0,):
                    j = int(round((want + f * d) / STEP_M))
                    if not (i0 <= j < i1) or got is not None:
                        continue
                    got = support_at(line, j)
                    if got is not None:
                        got = attach(got, line, j)
                        if got.holds:
                            supports.append(got)
                            at = last = float(line.s[j])
                        else:
                            got = None
                if got is not None:
                    break
            if got is None:
                at, last = want + 0.5 * room, -1.0
    return supports


def wires_between(lines: list[Line], most_m: float = MAX_GAP_M, stray_m: float = MAX_STRAY_M,
                  blocked: shapely.Geometry | None = None) -> list[np.ndarray]:
    """The wire over each track, from support to support: none over a longer gap, where it would stray from the track, or
    across `blocked`."""
    out = []
    if blocked is not None:
        shapely.prepare(blocked)
    for line in lines:
        marks = np.sort(line.marks)
        run = []
        for a, b in zip(marks, marks[1:]):
            i, j = (int(round(m / STEP_M)) for m in (a, b))
            p, q = (np.array(line.shape.interpolate(m).coords[0]) for m in (a, b))
            d = (q - p) / max(np.hypot(*(q - p)), 1e-9)
            stray = np.abs((line.xy[i:j + 1] - p) @ np.array([-d[1], d[0]])).max(initial=0.0)
            clear = blocked is None or not shapely.intersects(blocked, shapely.LineString([p, q]))
            if b - a <= most_m and stray <= stray_m and line.hung[i:j + 1].all() and clear:
                run = run or [p]
                run.append(q)
            elif run:
                out.append(np.array(run))
                run = []
        if run:
            out.append(np.array(run))
    return out


def wired(doc: dict) -> bool:
    """Whether any track in railways.json is a tram's, with a wire."""
    return any(p["railway"] in KINDS and p.get("electrified") for pieces in doc["lines"] for p in pieces)


def summary(supports: list[Support], wires: list[np.ndarray]) -> dict:
    kinds = [p.kind for p in supports]
    return {**{k: kinds.count(k) for k in (SPAN, CENTRE, SIDE)},
            "wire_m": round(sum(float(np.hypot(*np.diff(w, axis=0).T).sum()) for w in wires))}


def record(supports: list[Support], wires: list[np.ndarray]) -> dict:
    return {"version": FORMAT_VERSION, "supports": [p.record() for p in supports], "wires": [np.round(w, 2).tolist() for w in wires]}


def zone(doc: dict | None) -> shapely.Geometry | None:
    """The ground round the poles of tram_wires.json, where no tree stands; None without any."""
    poles = [p for sup in (doc or {}).get("supports", []) for p in sup["poles"]]
    return shapely.union_all(shapely.buffer(shapely.points(poles), TREE_CLEAR_M)) if poles else None


@dataclass
class Built:
    meshes: list[Mesh] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def materials(self) -> dict[str, Material]:
        return {m: Material(m, m, properties={"ksAmbient": 0.4, "ksDiffuse": 0.5, "ksSpecular": 0.15, "ksSpecularEXP": 25.0})
                for m in sorted({m.material for m in self.meshes})}

    def textures(self) -> dict[str, Image.Image]:
        return {m: sprites.plain(COLOURS[m]) for m in sorted({m.material for m in self.meshes})}


class Parts:
    """Rods and wires, gathered by the CHUNK_M square they stand in."""

    def __init__(self, frame: LocalFrame):
        self.frame = frame
        self.of: dict[tuple, list] = {}

    def _add(self, what: str, geometry) -> None:
        e, n = geometry[0][0, :2]
        cell = (int(np.floor((e - self.frame.e0) / CHUNK_M)), int(np.floor((n - self.frame.n0) / CHUNK_M)))
        self.of.setdefault((what, cell), []).append(geometry)

    def tube(self, points, radius: float = WIRE_RADIUS_M) -> None:
        self._add("wire", power._tube(np.asarray(points, float), radius))

    def rod(self, a, b, radius: float, sides: int = 6) -> None:
        self._add("pole", power._prisms(np.asarray(a, float), np.asarray(b, float), radius, sides))

    def meshes(self, prefix: str, lod_m: dict[str, float], names: tuple[str, str] = (WIRE_MATERIAL, POLE_MATERIAL)) -> list:
        out = []
        for (what, cell), group in sorted(self.of.items()):
            material = names[what != "wire"]
            name = f"{prefix}_{what.upper()}S_{cell[0]}_{cell[1]}".replace("-", "M")
            for m in power._meshes(name, material, True, group, self.frame):
                m.lod_out_m, m.cast_shadows = lod_m[what], what == "pole"
                out.append(m)
        return out


def build(doc: dict | None, frame: LocalFrame, top: Callable) -> Built:
    """tram_wires.json's supports and wires as meshes. `top`: the height of the ground, the road or the footpath, whichever is
    drawn there; NaN where there's none, and nothing is built."""
    if not doc or not doc["supports"]:
        return Built()

    def heights(points) -> np.ndarray:
        p = np.asarray(points, float).reshape(-1, 2)
        return np.asarray(top(p[:, 0], p[:, 1]), float)

    parts = Parts(frame)
    tube, rod = parts.tube, parts.rod
    poles = 0
    for sup in doc["supports"]:
        feet, under = heights(sup["poles"]), heights(sup["holds"])
        if not (np.isfinite(feet).all() and np.isfinite(under).all()):
            continue
        stand, holds = np.asarray(sup["poles"], float), np.asarray(sup["holds"], float)
        wire = under + CONTACT_M
        order = np.argsort(np.hypot(*(holds - stand[0]).T))
        holds, wire = holds[order], wire[order]
        for p, foot in zip(stand, feet):
            tall = max(foot + POLE_M, wire.max() + 1.2)
            rod([*p, foot - POLE_SINK_M], [*p, foot + JOINT_M], POLE_RADIUS_M[0])
            rod([*p, foot + JOINT_M], [*p, tall], POLE_RADIUS_M[1])
            poles += 1
        if sup["kind"] == SPAN:
            ends = [wire[k] + 0.04 + RISE * np.hypot(*(holds[k] - stand[k])) for k in (0, -1)]
            tube([[*stand[0], ends[0]], *([*h, w + 0.04] for h, w in zip(holds, wire)), [*stand[-1], ends[1]]])
        else:
            for h, w in zip(holds, wire):
                out = (h - stand[0]) / max(np.hypot(*(h - stand[0])), 1e-9)
                rod([*stand[0], w + ARM_OVER_M], [*(h + out * 0.3), w + ARM_OVER_M], ARM_RADIUS_M, 4)
                rod([*h, w], [*h, w + ARM_OVER_M], 0.015, 3)
                tube([[*stand[0], w + ARM_OVER_M + 1.2], [*(stand[0] + 0.75 * (h - stand[0])), w + ARM_OVER_M]])
    metres = 0.0
    for wire in doc["wires"]:
        p = np.asarray(wire, float)
        h = heights(p) + CONTACT_M
        for a, b, ha, hb in zip(p, p[1:], h, h[1:]):
            if not np.isfinite([ha, hb]).all():
                continue
            t = np.linspace(0.0, 1.0, 5)
            length = float(np.hypot(*(b - a)))
            sag = SAG * length * 4 * t * (1 - t)
            tube(np.column_stack([a + t[:, None] * (b - a), ha + t * (hb - ha) - sag]))
            metres += length
    return Built(parts.meshes(PREFIX, LOD_M), {"poles": poles, "wire_m": round(metres)})
