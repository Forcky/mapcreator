"""The overhead wires over electric railways, with the masts and portals that hold them.

The tracks, and which of them are electric, come from the map (`core.railways`): about 6,300 km of them, round Sydney,
Melbourne, Brisbane, Perth and Adelaide and on Queensland's coal lines. Few of the masts are mapped (2,148 on 14 Dec
2026), so they stand by a rule, measured on those:

- **Where:** 3.2 m from the middle of the nearest track, 48 m apart along it in the middle case (half are 36 to 61 m), and
  six in ten with another straight across, 10.6 m off: one each side of a pair of tracks.
- **What holds the wires:** an arm from a mast over the track beside it. Three tracks or more have a beam across them,
  from a mast on one side to a mast on the other, and over a yard one between the tracks in the middle.
- **The contact wire** hangs CONTACT_M above the rails, the nominal height of the 1500 V wires in ARTC's rolling stock
  standard WOS 01. Over it a second wire sags from support to support, and holds the first level by droppers, no more than
  DROPPER_M apart (Transport for NSW's TS 00103.3, whose longest span is 75 m). How far apart the two are at a support,
  DEPTH_M, is an estimate.

A mast stands on no road, track or building, and moves along the line to keep clear. The wires run across a short railway
bridge, which has none of its own, and stop where the route goes over the line. They're planned and built by the mesh
stage, on the finished ground and rails. Not solid.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely

from mapcreator.core import railways, sprites
from mapcreator.core import streets as streets_core
from mapcreator.core import tram_wires as tw
from mapcreator.core.scene import LocalFrame, Material

ATTRIBUTION_NOTE = ("The masts and overhead wires along the electric railways are estimated: the tracks are where OpenStreetMap "
                    "maps them, and the masts are spaced by a rule.")
KINDS = ("rail", "narrow_gauge")
STREETS = (streets_core.ROAD, streets_core.DRIVEWAY, streets_core.SERVICE, streets_core.TRACK)

REACH_M = 250.0
SPACING_M = 50.0
LEAST_M = 20.0
STRAY_M = 0.6  # both wires swing out on a bend, to either side of the track's middle
MAX_GAP_M = 75.0
MAX_STRAY_M = 2.0  # a wire this far off its track, for want of a mast, isn't drawn
MAST_M = 3.2
SAME_LINE_M = 7.0  # tracks further apart than this have masts of their own
MOST_WIDE_M = 60.0  # a yard wider than this isn't spanned (estimate)
MIDDLE_M = 25.0  # and a beam over a yard wider than this has a mast in the middle too, where one fits (estimate)
ALONG_DEG = 15.0
OUT_M = (0.0, 0.6, 1.2, -0.7)  # a mast may stand this much further out, or closer in where the road is
TRACK_CLEAR_M = 2.4
WALL_CLEAR_M = 0.4
ROAD_CLEAR_M = 1.0
DECK_CLEAR_M = 1.0  # from a bridge's edge

CONTACT_M = 5.2
DEPTH_M = 1.3
LEAST_DEPTH_M = 0.2
DROPPER_M = 10.0
DROPPERS_WITHIN_M = 120.0  # of the route: further off they're a fraction of a pixel wide
MAST_OVER_M = 0.5  # above the upper wire
MAST_SINK_M = 0.5
MAST_RADIUS_M = 0.15
BEAM_M = (0.2, 0.35)  # half its height, and its height above the upper wire
ARM_RADIUS_M = 0.035
CROSSING_M = 12.0  # how far along to look for the rails where a road covers them

PREFIX = "RAILWIRE"
LOD_M = {"wire": 350.0, "pole": 900.0}
WIRE_MATERIAL, MAST_MATERIAL = "rail_wire", "rail_mast"
COLOURS = {WIRE_MATERIAL: (52, 50, 48), MAST_MATERIAL: (138, 140, 138)}  # galvanised steel

MAST, PORTAL = "mast", "portal"


@dataclass
class Support:
    """A mast with an arm over a track or two, or a portal over several: its two ends first, then any mast between them.
    `holds`: the wires' places on it, in plan."""

    kind: str
    masts: list[np.ndarray]
    holds: list[np.ndarray] = field(default_factory=list)


@dataclass
class Plan:
    supports: list[Support]
    wires: list[np.ndarray]


def wired(doc: dict | None) -> bool:
    return doc is not None and any(p["railway"] in KINDS and p.get("electrified") for pieces in doc["lines"] for p in pieces)


@dataclass
class Held:
    """What was put up at one place, and every track's wire that hangs there."""

    supports: list[Support]
    holds: list = field(default_factory=list)


class _Planner:
    def __init__(self, lines: list, tracks: list, roads, streets: Sequence, buildings: Sequence, blocked=None,
                 own: Sequence = ()):
        self.lines = lines
        self.tracks = shapely.STRtree(tracks)
        self.roads = shapely.Polygon() if roads is None else roads
        shapely.prepare(self.roads)
        self.streets = shapely.STRtree([w.line.buffer(w.width_m / 2, cap_style="flat") for w in streets if w.kind in STREETS])
        self.walls = shapely.STRtree([b for b in buildings if not b.is_empty])
        self.decks = shapely.Polygon() if blocked is None else blocked.buffer(DECK_CLEAR_M)
        shapely.prepare(self.decks)
        self.own = shapely.STRtree(list(own))

    def free(self, p: np.ndarray) -> bool:
        q = shapely.Point(p)
        return not (shapely.intersects(self.roads, q) or shapely.intersects(self.decks, q)
                    or len(self.own.query(q, "dwithin", distance=DECK_CLEAR_M))
                    or len(self.streets.query(q, "dwithin", distance=ROAD_CLEAR_M))
                    or len(self.walls.query(q, "dwithin", distance=WALL_CLEAR_M))
                    or len(self.tracks.query(q, "dwithin", distance=TRACK_CLEAR_M)))

    def _abreast(self, p: np.ndarray, left: np.ndarray) -> np.ndarray:
        """How far to the left each track of the same line is, this one's 0 among them."""
        across = shapely.LineString([p - left * MOST_WIDE_M, p + left * MOST_WIDE_M])
        hit = shapely.intersection(self.tracks.geometries[self.tracks.query(across, "intersects")], across)
        at = np.unique(np.round(np.append((shapely.get_coordinates(hit) - p) @ left, 0.0), 1))
        at = at[np.r_[True, np.diff(at) > 1.0]]
        here = int(np.abs(at).argmin())
        group = np.concatenate([[0], np.cumsum(np.diff(at) > SAME_LINE_M)])
        return at[group == group[here]]

    def at(self, line: tw.Line, j: int) -> list[Support] | None:
        p, way = line.xy[j], line.way[j]
        left = np.array([-way[1], way[0]])
        at = self._abreast(p, left)
        if np.ptp(at) > MOST_WIDE_M - MAST_M:
            return None
        sides = []
        for edge, f in ((at[-1], 1.0), (at[0], -1.0)):
            sides.append(next((q for out in OUT_M if self.free(q := p + left * (edge + f * (MAST_M + out)))), None))
        stand = [q for q in sides if q is not None]
        # On a viaduct over inner Melbourne's tracks (Dec 2026) masts came up through the road, and beams crossed it at the
        # height of a windscreen.
        reach = shapely.LineString([p + left * at[-1], p + left * at[0], *stand, p + left * at[-1]])
        if shapely.intersects(self.decks, reach):
            return None
        if len(at) >= 3:
            if len(stand) < 2:
                return None
            if np.ptp(at) > MIDDLE_M:
                gaps = (at[1:] + at[:-1]) / 2
                near = [p + left * g for g in sorted(gaps, key=lambda g: abs(g - at.mean()))[:3]]
                stand += [q for q in near if self.free(q)][:1]
            return [Support(PORTAL, stand)]
        if not stand:
            return None
        return [Support(MAST, [q]) for q in (stand if len(at) == 2 else stand[:1])]

    def attach(self, got: list[Support], line: tw.Line, j: int) -> Held:
        """Hang on the supports at one place every electric track they reach, each on the nearest."""
        way = line.way[j]
        left = np.array([-way[1], way[0]])
        ends = [q for sup in got for q in sup.masts[:2]]
        far = max((float((q - line.xy[j]) @ left) for q in ends), key=abs)
        if len(ends) == 1:  # over to a second track, where the one mast holds both
            ends = [ends[0], line.xy[j] - left * np.sign(far) * SAME_LINE_M]
        across = shapely.LineString(ends)
        held = Held(got)
        for other in self.lines:
            for q in shapely.get_coordinates(other.shape.intersection(across)):
                m = other.shape.project(shapely.Point(q))
                k = int(np.clip(round(m / tw.STEP_M), 0, len(other.s) - 1))
                if other.on[k] and abs(other.way[k] @ way) >= np.cos(np.radians(ALONG_DEG)) and all(
                        abs(m - v) > 1.0 for v in other.marks):
                    other.marks.append(float(m))
                    min(got, key=lambda sup: np.hypot(*(sup.masts[0] - q))).holds.append(np.asarray(q, float))
                    held.holds.append(q)
        return held


def plan(doc: dict | None, route_xy: np.ndarray, roads: shapely.Geometry | None = None, streets: Sequence = (),
         buildings: Sequence = (), blocked: shapely.Geometry | None = None, own: Sequence = ()) -> Plan:
    """The masts along the electric tracks near a route, and the wires' places from support to support. `doc`: railways.json;
    `roads`: the ground of the route and its side roads, verges and all; `streets` and `buildings`: what's mapped beside it;
    `blocked`: the ground with no wires over it, nor masts, arms or beams (the route's bridges and tunnels, and the bridges
    over it); `own`: the railways' own decks over the route as drawn, further than they're mapped where the bank starts
    further off. A mast stands on the ground, so none in one; the wires and beams go over."""
    if not wired(doc):
        return Plan([], [])
    lines = tw.lines_near(doc, np.asarray(route_xy, float)[:, :2], blocked, KINDS, REACH_M)
    if not lines:
        return Plan([], [])
    tracks = [shapely.LineString(p["xy"]) for pieces in doc["lines"] for p in pieces if len(p["xy"]) >= 2]
    way = _Planner(lines, tracks, roads, streets, buildings, blocked, own)
    supports = []
    for line in sorted(lines, key=lambda v: -len(v.s)):
        for held in tw.along_track(line, tw.spacing(line, SPACING_M, STRAY_M, LEAST_M), way.at, way.attach):
            supports += [sup for sup in held.supports if sup.holds]
    return Plan(supports, tw.wires_between(lines, MAX_GAP_M, MAX_STRAY_M, blocked))


@dataclass
class Built:
    meshes: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def materials(self) -> dict[str, Material]:
        return {m: Material(m, m, properties={"ksAmbient": 0.4, "ksDiffuse": 0.5, "ksSpecular": 0.15, "ksSpecularEXP": 25.0})
                for m in sorted({m.material for m in self.meshes})}

    def textures(self) -> dict:
        return {m: sprites.plain(COLOURS[m]) for m in sorted({m.material for m in self.meshes})}


def build(planned: Plan, frame: LocalFrame, rails: Callable, ground: Callable, route_xy: np.ndarray) -> Built:
    """The masts, their arms and the wires as meshes. `rails`: the height of the railway as drawn, NaN where none is: a track
    that isn't drawn has no wires. `ground`: that of the ground beside it."""
    out = Built()
    if not planned.supports:
        return out
    level = _levels(planned, rails)
    parts = tw.Parts(frame)
    masts = 0
    for sup in planned.supports:
        holds = [(q, level[tuple(np.round(q, 2))]) for q in sup.holds]
        holds = [(q, h) for q, h in holds if np.isfinite(h)]
        stand = np.array(sup.masts)
        feet = np.asarray(ground(stand[:, 0], stand[:, 1]), float)
        if not holds or not np.isfinite(feet).all():
            continue
        upper = max(h for _, h in holds) + CONTACT_M + DEPTH_M
        beam = upper + BEAM_M[1]
        for p, foot in zip(stand, feet):
            tall = beam + BEAM_M[0] if sup.kind == PORTAL else upper + MAST_OVER_M
            parts.rod([*p, min(foot, upper - CONTACT_M) - MAST_SINK_M], [*p, tall], MAST_RADIUS_M, 4)
            masts += 1
        if sup.kind == PORTAL:
            parts.rod([*stand[0], beam], [*stand[1], beam], BEAM_M[0], 4)
        for q, h in holds:
            wire = h + CONTACT_M
            if sup.kind == PORTAL:
                parts.rod([*q, wire], [*q, beam], ARM_RADIUS_M, 3)
            else:
                parts.rod([*stand[0], wire + DEPTH_M], [*q, wire + DEPTH_M], ARM_RADIUS_M, 3)
                parts.rod([*stand[0], wire + 0.25], [*q, wire + DEPTH_M], ARM_RADIUS_M, 3)
                part = stand[0] + 0.45 * (q - stand[0])
                parts.rod([*part, wire + 0.25 + 0.45 * (DEPTH_M - 0.25)], [*q, wire], ARM_RADIUS_M / 2, 3)
    route = shapely.LineString(np.asarray(route_xy, float)[:, :2])
    shapely.prepare(route)
    metres = 0.0
    for wire in planned.wires:
        for a, b in zip(wire, wire[1:]):
            ha, hb = (level.get(tuple(np.round(q, 2)), np.nan) + CONTACT_M for q in (a, b))
            if not np.isfinite([ha, hb]).all():
                continue
            length = float(np.hypot(*(b - a)))
            metres += length
            parts.tube([[*a, ha], [*b, hb]])
            t = np.linspace(0.0, 1.0, 7)
            sag = (DEPTH_M - LEAST_DEPTH_M) * min(1.0, (length / 60.0) ** 2)
            over = DEPTH_M - sag * 4 * t * (1 - t)
            parts.tube(np.column_stack([a + t[:, None] * (b - a), ha + t * (hb - ha) + over]))
            if shapely.dwithin(route, shapely.LineString([a, b]), DROPPERS_WITHIN_M):
                n = max(int(np.ceil(length / DROPPER_M)), 1)
                for u in (np.arange(n) + 0.5) / n:
                    q, h = a + u * (b - a), ha + u * (hb - ha)
                    parts.tube([[*q, h], [*q, h + DEPTH_M - sag * 4 * u * (1 - u)]], tw.WIRE_RADIUS_M / 2)
    out.meshes = parts.meshes(PREFIX, LOD_M, (WIRE_MATERIAL, MAST_MATERIAL))
    out.stats = {"masts": masts, "portals": sum(sup.kind == PORTAL for sup in planned.supports), "wire_m": round(metres)}
    return out


def _levels(planned: Plan, rails: Callable) -> dict[tuple, float]:
    """The railway's height at each place a wire is held, from the bed between the rails; where a road crosses it, from the bed
    beside the road. By the place, to the centimetre."""
    at = [q for wire in planned.wires for q in wire] + [q for sup in planned.supports for q in sup.holds]
    at = np.array(at).reshape(-1, 2)
    out = np.asarray(rails(at[:, 0], at[:, 1]), float)
    ahead = {}
    for wire in planned.wires:
        way = np.gradient(wire, axis=0)
        ahead |= {tuple(np.round(q, 2)): w / max(np.hypot(*w), 1e-9) for q, w in zip(wire, way)}
    for k in np.flatnonzero(~np.isfinite(out)):
        way = ahead.get(tuple(np.round(at[k], 2)))
        if way is not None:
            along = at[k] + np.arange(-CROSSING_M, CROSSING_M + 0.5, 2.0)[:, None] * way
            near = np.asarray(rails(along[:, 0], along[:, 1]), float)
            if np.isfinite(near).any():
                out[k] = np.nanmedian(near)
    return {tuple(np.round(q, 2)): float(h) for q, h in zip(at, out)}
