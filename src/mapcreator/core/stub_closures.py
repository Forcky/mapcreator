"""Closures on the side roads' stubs: each stub (`core.stubs`) closed off the stage with the props `core.closures`
builds, and police cars (`core.police_car`) parked at some of the major closures.

The maintainer's answers to the intersections research of 10 Nov 2026 this follows:
- **Level** (Q6), the junction's closure: **major** (trunk to tertiary and their links) gets course tape, barrier boards
  across the full width with ROAD CLOSED, and a police car if it's chosen (below); **minor** (unclassified,
  residential, living street, `road`) tape, one obstacle and a sign; **limited** (permit, forestry, destination) tape
  and a sign. No arrows of any kind (Q12).
- **A minor closure's obstacle** is barrier boards or straw bales, about half each, chosen per junction from its OSM
  node and way (`obstacle_for`), so a real junction gets the same one on every track that passes it. Bales go only
  where the whole row keeps SOLID_CLEAR_M from the road's edge (they're solid); elsewhere boards.
- **Layout** (Q8): `closures.layout` from the closure's origin, 100 m stubs: tape at 4 m, obstacle at 12 m, second
  tape and sign at 37 m, and the sign on the obstacle on a short stub.
- **Collision** (Q9, option 2 after the in-game look): straw bales and the police car are solid; boards, trestles,
  signs and tape are passable (`closures.SOLID`). Nothing solid within SOLID_CLEAR_M (5 m) of the road's edge.
- **Overshoot** (Q9): on the stub straight ahead where the route turns (`is_overshoot`), nothing solid in its first
  25 m (`closures.closure(overshoot=True)`).
- **Cars** (Q7): only at major closures, no two within CAR_SPACING_M (2 km) of each other along the route, at most
  CARS_MAX (6) a track. The biggest side roads get one first (`_car_rank`); one jurisdiction a track
  (`police_car.jurisdiction_for`).

**Where a closure stands.** A stub's `d` runs along its centreline from the road's edge line, so on a skewed junction
a line square across the stub 4 m in runs back onto the road on the acute side. The closure's **origin** (its local
z = 0) is the first place along the stub, in ORIGIN_STEP_M steps, where its tape, stake to stake, keeps TAPE_CLEAR_M
from the road's edge: d = 0 on a square junction, so the tape stands 4 m in as Q8 has it; further in on a skewed one.

**How wide.** Inside the throat the paved width is the stub and its flares, so every line of props spans the stub's
paved outline along the line square across it (`span`), and a metre more onto each verge (VERGE_SPAN_M), as the kit's
8 m for a 6 m road; not just the stub's own width, or cars would go round on the flare. A line never reaches nearer
than LINE_CLEAR_M to the road's edge. A span off centre (a flare on one side) moves the props' centre with it, through
the pose `closures.place` takes. Feet stand on the built ground (`TopSurface`: the road, stub and grass meshes).
In a cluster (side roads drawn as one patch, `stubs._merge`) a stub's outline is its own share of the merged throat,
and no line of props reaches onto another of the cluster's carriageways: each stops short of them, and where two side
roads leave one node and share their first metres, the origin moves in until the tape's line is clear of the other.

**A car** stands in its closure's vehicle slot (`closures.Slot`): behind the boards, right of the middle, nose out and
turned in. It keeps the slot's distance in and heading; across the stub it stays within the span where it stands, so a
slot sized to boards across a wide throat still parks it on the side road. Where that would put it within
SOLID_CLEAR_M of the road's edge it tries the mirror image (left of the middle); failing both, that closure gets no
car and the next in line may.
"""

from __future__ import annotations

import functools
import hashlib
import math
from collections.abc import Callable, Collection
from dataclasses import dataclass, field

import numpy as np
import shapely
import shapely.prepared
from scipy.spatial import cKDTree

from mapcreator.core import closures, kerbs, police_car
from mapcreator.core import mesh as mesh_core
from mapcreator.core import stubs as stubs_core
from mapcreator.core.scene import Z_SIGN, LocalFrame, Material, Mesh

VERGE_SPAN_M = 1.0  # every line of props reaches this far beyond the paved edge, onto the verge
TAPE_CLEAR_M = 3.5  # the tape, stake to stake, keeps this far from the road's edge: 4 m in on a square junction
LINE_CLEAR_M = 1.5  # no line of props reaches nearer the road's edge than this
SOLID_CLEAR_M = 5.0  # Q9: nothing solid (bales, a car) nearer the road's edge than this; the validator checks it
SOLID_SLACK_M = 0.25  # placement keeps this much more, so the check holds with float32 vertices
ORIGIN_STEP_M = 0.5
REACH_M = 160.0  # the road within this of a stub is what its clearances are measured against
CROSS_M = 80.0  # how far either side of the centreline a line of props is looked for in the outline
CAR_ON_STUB_M = mesh_core.VERGE_M  # a car's footprint stays within the stub's paved outline and its verge
OVERSHOOT_TURN_DEG = 30.0  # the route turns at least this much at the junction
OVERSHOOT_AHEAD_DEG = 30.0  # and the side road leaves within this of the way a car arrives (and nearer than the route)
CAR_SPACING_M = 2000.0  # Q7: at most one per 2 km
CARS_MAX = 6  # Q7: and six a track
CLASS_RANK = {"trunk": 0, "primary": 1, "secondary": 2, "tertiary": 3}  # the biggest side roads first; links after
GROUND_PREFIXES = ("1ROAD", "1GRAVEL", "1DIRT", "1GRASS")  # the meshes props stand on


# -- the ground the props stand on -----------------------------------------------------------------------------

class TopSurface:
    """Heights of the built ground (road, stub, verge and terrain meshes) under region points: the highest triangle
    over each, NaN where none is. Only triangles inside `areas` ((minx, miny, maxx, maxy), region metres) are kept, of
    the meshes whose names start with `prefixes` (a town road's footpaths too, for the stage boards). `only_inside`: no point
    outside the areas' own box is asked for, so nothing is worked out for the rest of a triangle that reaches past it: a
    lake's go on for kilometres."""

    CELL_M = 2.0
    PAIRS = 500_000  # points against triangles at once

    def __init__(self, meshes: list[Mesh], frame: LocalFrame, areas: list[tuple[float, float, float, float]],
                 prefixes: tuple[str, ...] = GROUND_PREFIXES, only_inside: bool = False):
        self.frame = frame
        boxes = np.array([(x0 - frame.e0, Z_SIGN * (y1 - frame.n0), x1 - frame.e0, Z_SIGN * (y0 - frame.n0))
                          for x0, y0, x1, y1 in areas]).reshape(-1, 4)
        boxes[:, [1, 3]] = np.sort(boxes[:, [1, 3]], axis=1)
        tris = []
        for m in meshes:
            if not m.name.startswith(prefixes) or not len(boxes):
                continue
            x, z = (m.positions[:, k].astype(float) for k in (0, 2))
            mine = boxes[(boxes[:, 0] <= x.max(initial=-np.inf)) & (boxes[:, 2] >= x.min(initial=np.inf))
                         & (boxes[:, 1] <= z.max(initial=-np.inf)) & (boxes[:, 3] >= z.min(initial=np.inf))]
            if not len(mine):  # the mesh's own box is off them all, as most are
                continue
            tri = np.asarray(m.triangles)
            (x_lo, x_hi), (z_lo, z_hi) = _spans(x, tri), _spans(z, tri)
            near = np.zeros(len(tri), bool)
            for b in mine:
                near |= (x_lo <= b[2]) & (x_hi >= b[0]) & (z_lo <= b[3]) & (z_hi >= b[1])
            tris.append(m.positions[tri[near]].astype(float))
        self.tri = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        # Which triangles each cell has, all in arrays: the cells in order, and each one's stretch of `_of`. (Lists filled
        # triangle by triangle took a minute of a town's build with trams, Dec 2026.)
        xz = self.tri[:, :, [0, 2]]
        least, most = xz.min(axis=1), xz.max(axis=1)
        if only_inside and len(boxes):
            least, most = np.maximum(least, boxes[:, :2].min(axis=0)), np.minimum(most, boxes[:, 2:].max(axis=0))
        lo = np.floor(least / self.CELL_M).astype(np.int64)
        size = np.floor(most / self.CELL_M).astype(np.int64) - lo + 1
        self._lo = lo.min(axis=0) if len(lo) else np.zeros(2, np.int64)
        self._wide = (lo + size).max(axis=0) - self._lo if len(lo) else np.ones(2, np.int64)
        many = size.prod(axis=1)
        of = np.repeat(np.arange(len(many)), many)
        nth = np.arange(len(of)) - (np.cumsum(many) - many)[of]
        cells = lo[of] + np.column_stack([nth // size[of, 1], nth % size[of, 1]])
        key = self._key(cells)
        order = np.argsort(key, kind="stable")
        self._of = of[order]
        self._cells, self._first, self._many = np.unique(key[order], return_index=True, return_counts=True)

    def _key(self, cells: np.ndarray) -> np.ndarray:
        """One number for each cell; -1 off the triangles' own box."""
        i, j = (cells - self._lo).T
        return np.where((i >= 0) & (i < self._wide[0]) & (j >= 0) & (j < self._wide[1]), i * self._wide[1] + j, -1)

    def __call__(self, e, n) -> np.ndarray:
        e, n = np.broadcast_arrays(np.asarray(e, float), np.asarray(n, float))
        shape = e.shape
        p = self.frame.to_ac(e.ravel(), n.ravel(), np.zeros(e.size))[:, [0, 2]]
        out = np.full(len(p), np.nan)
        if not len(self._cells):
            return out.reshape(shape)
        key = self._key(np.floor(np.where(np.isfinite(p), p, -1e9) / self.CELL_M).astype(np.int64))
        cell_of = np.minimum(np.searchsorted(self._cells, key), len(self._cells) - 1)
        # Each point against every triangle of its cell, the pairs a block at a time.
        asked = np.flatnonzero(self._cells[cell_of] == key)
        pairs = self._many[cell_of[asked]]
        for idx in np.split(asked, np.flatnonzero(np.diff(np.cumsum(pairs) // self.PAIRS)) + 1):
            if not len(idx):
                continue
            cell = cell_of[idx]
            count = self._many[cell]
            start = np.cumsum(count) - count
            of = np.repeat(np.arange(len(idx)), count)
            t = self.tri[self._of[np.arange(len(of)) - start[of] + self._first[cell][of]]]
            a, b, c = t[:, 0][:, [0, 2]], t[:, 1][:, [0, 2]], t[:, 2][:, [0, 2]]
            v0, v1, v2 = c - a, b - a, p[idx][of] - a
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            good = np.abs(den) > 1e-12
            den = np.where(good, den, 1.0)
            u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
            v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
            inside = good & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
            h = t[:, 0, 1] + u * (t[:, 2, 1] - t[:, 0, 1]) + v * (t[:, 1, 1] - t[:, 0, 1])
            h = np.maximum.reduceat(np.where(inside, h, -np.inf), start)
            out[idx] = np.where(np.isfinite(h), h + self.frame.h0, np.nan)
        return out.reshape(shape)


def _spans(v: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The least and the most of `v` at each triangle's corners: a corner at a time, as numpy takes ten times as long over
    an axis of three."""
    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    return np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)


# -- the rules ---------------------------------------------------------------------------------------------------

def obstacle_for(junction: dict) -> str:
    """A minor closure's obstacle, "boards" or "bales", about half each: from a hash of the junction's OSM node and
    way, so it never changes between builds, and a real junction gets the same one on every track."""
    key = f"{junction.get('node', junction.get('id'))}:{junction.get('way_id', '')}".encode()
    return "bales" if hashlib.sha256(key).digest()[0] & 1 else "boards"


def seed_for(junction: dict) -> int:
    """The closure's seed (where the tape's tag hangs, the bales' sizes), from the same hash."""
    key = f"{junction.get('node', junction.get('id'))}:{junction.get('way_id', '')}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[1:5], "little")


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def is_overshoot(junction: dict, stub: dict, s: np.ndarray, heading: np.ndarray, reverses=(False,)) -> bool:
    """Whether the stub is the road straight ahead where the route turns (Q9), for a direction the track is driven
    in (`reverses`: whether each layout runs backwards): the route turns at least OVERSHOOT_TURN_DEG there, and the side
    road leaves within OVERSHOOT_AHEAD_DEG of the way a car arrives, nearer straight on than the route goes.

    The angles are junctions.json's: the side road's (`angle_deg`, + left) from the route's mean direction through
    the node, and the route's turn (`route_turn_deg`); the turn's sign comes from the centreline."""
    turn = float(junction.get("route_turn_deg") or 0.0)
    if turn < OVERSHOOT_TURN_DEG:
        return False
    at = float(stub["station_m"])
    hd = np.unwrap(np.asarray(heading, float))
    signed = math.copysign(turn, math.degrees(np.interp(at + 15.0, s, hd) - np.interp(at - 15.0, s, hd)))
    angle = float(junction["angle_deg"])
    for reverse in reverses:
        arrive = signed / 2 + 180.0 if reverse else -signed / 2  # the way a car arrives, from the mean direction
        ahead = abs(_wrap_deg(angle - arrive))
        if ahead <= OVERSHOOT_AHEAD_DEG and ahead < turn:
            return True
    return False


def _car_rank(stub: dict) -> tuple:
    """Biggest side roads first: by class (trunk to tertiary, a link after its road), then width, then length."""
    highway = str(stub.get("highway") or "")
    base = highway.removesuffix("_link")
    return (CLASS_RANK.get(base, len(CLASS_RANK)) + (0.5 if highway.endswith("_link") else 0.0),
            -float(stub.get("width_m") or 0.0), -float(stub.get("length_m") or 0.0), float(stub["station_m"]))


# -- geometry along a stub ---------------------------------------------------------------------------------------

def _road_near(c, section, centre: np.ndarray, tree: cKDTree) -> shapely.Geometry:
    """The road's carriageway within REACH_M of a point, other parts of the route passing by included."""
    s_idx = np.array(sorted(tree.query_ball_point(centre, REACH_M)), dtype=int)
    if len(s_idx) < 2:
        return shapely.Polygon()
    xy, hd = np.asarray(c["xy"], float), np.asarray(c["heading"], float)
    nrm = np.column_stack([-np.sin(hd[s_idx]), np.cos(hd[s_idx])])
    left = xy[s_idx] + nrm * np.asarray(section["half_left"], float)[s_idx, None]
    right = xy[s_idx] - nrm * np.asarray(section["half_right"], float)[s_idx, None]
    keep = np.flatnonzero(np.diff(s_idx) == 1)  # consecutive rows only
    quads = shapely.polygons(np.stack([left[keep], left[keep + 1], right[keep + 1], right[keep]], axis=1))
    return shapely.union_all(shapely.make_valid(quads))


def _kerb_m(section, centre: np.ndarray, tree: cKDTree) -> float:
    """How far past the carriageway the road's own surface goes on within REACH_M of a point: a kerb's hidden ramp
    (`kerbs.RAMP_M`), which is driven on like the rest of the road, or 0 where no kerb is near."""
    near = tree.query_ball_point(centre, REACH_M)
    kerbed = any(name in section and np.asarray(section[name], float)[near].any() for name in ("kerb_left", "kerb_right"))
    return kerbs.RAMP_M if kerbed else 0.0


@dataclass
class _Stub:
    """A stub, as its closure needs it."""
    record: dict
    outline: shapely.Geometry
    road: shapely.Geometry  # the carriageway near it
    pose: object  # stubs.pose
    half: float
    mates: shapely.Geometry | None = None  # the other side roads' carriageways in its cluster (`stubs._merge`)
    kerb_m: float = 0.0  # how far the road's surface goes on past `road` (`_kerb_m`)

    @property
    def solid_clear_m(self) -> float:
        """How far from `road` a solid thing stands: SOLID_CLEAR_M from the edge of all that's driven on."""
        return SOLID_CLEAR_M + SOLID_SLACK_M + self.kerb_m

    def frame_at(self, d: float) -> tuple[np.ndarray, np.ndarray, float]:
        e, n, _, hd = self.pose(d)
        return np.array([e, n]), np.array([-math.sin(hd), math.cos(hd)]), hd

    def cross(self, d: float) -> tuple[float, float]:
        """The paved outline's extent along the line square across the stub `d` in, as lateral offsets from its
        centreline (+ left): the piece of that line inside the outline that holds the centreline."""
        p, nl, _ = self.frame_at(d)
        line = shapely.LineString([p - CROSS_M * nl, p + CROSS_M * nl])
        centre = shapely.Point(p)
        pieces = [g for g in shapely.get_parts(line.intersection(self.outline)) if g.distance(centre) < 0.02]
        if not pieces:
            return -self.half, self.half
        lat = (np.asarray(pieces[0].coords) - p) @ nl
        return float(min(lat.min(), -1e-3)), float(max(lat.max(), 1e-3))

    def clearance(self, d: float, lo: float, hi: float) -> float:
        p, nl, _ = self.frame_at(d)
        return float(shapely.LineString([p + lo * nl, p + hi * nl]).distance(self.road)) if not self.road.is_empty \
            else math.inf

    def span(self, d: float, clear: float = LINE_CLEAR_M) -> tuple[float, float, bool]:
        """Where a line of props `d` in reaches: the outline's extent and VERGE_SPAN_M more each side, less any part
        within `clear` of the road's edge (stakes included), and stopping short of another side road in its cluster
        (stakes included). Returns (lo, hi, whole): whole is False where the road cut it short."""
        lo, hi = self.cross(d)
        lo, hi = lo - VERGE_SPAN_M, hi + VERGE_SPAN_M
        stake = closures.STAKE_OUT_M + closures.STAKE_W
        if self.mates is not None and self.on_mates(d, lo - stake, hi + stake):
            lo, hi = self.off_mates(d, lo - stake, hi + stake)
            lo, hi = min(lo + stake, -1e-3), max(hi - stake, 1e-3)
        if self.road.is_empty or self.clearance(d, lo - stake, hi + stake) >= clear:
            return lo, hi, True
        p, nl, _ = self.frame_at(d)
        seg = shapely.LineString([p + (lo - stake) * nl, p + (hi + stake) * nl])
        left = seg.difference(self.road.buffer(clear, quad_segs=4))
        pieces = [g for g in shapely.get_parts(left) if g.distance(shapely.Point(p)) < 0.02]
        if not pieces:
            return -self.half, self.half, False
        lat = (np.asarray(pieces[0].coords) - p) @ nl
        return float(min(lat.min() + stake, -closures.MIN_WIDTH_M / 2)), \
            float(max(lat.max() - stake, closures.MIN_WIDTH_M / 2)), False

    def on_mates(self, d: float, lo: float, hi: float) -> bool:
        """Whether the line `d` in from `lo` to `hi` (lateral offsets) crosses another side road in its cluster."""
        p, nl, _ = self.frame_at(d)
        return shapely.LineString([p + lo * nl, p + hi * nl]).intersection(self.mates).length > 1e-3

    def off_mates(self, d: float, lo: float, hi: float) -> tuple[float, float]:
        """The part of the line `d` in from `lo` to `hi` (lateral offsets) off the other side roads in its cluster: the
        piece holding its centreline; as given where its centreline is on one."""
        p, nl, _ = self.frame_at(d)
        seg = shapely.LineString([p + lo * nl, p + hi * nl])
        pieces = [g for g in shapely.get_parts(seg.difference(self.mates)) if g.distance(shapely.Point(p)) < 0.02]
        if not pieces:
            return lo, hi
        lat = (np.asarray(pieces[0].coords) - p) @ nl
        return float(lat.min()), float(lat.max())

    def clears(self, d: float) -> bool:
        """Whether the line of props `d` in, as `span` has it, keeps off the road. One leaving at so sharp an angle that it's
        still beside the road there has no line to give: `span` then gives the least a closure can be."""
        stake = closures.STAKE_OUT_M + closures.STAKE_W
        lo, hi, _ = self.span(d)
        return self.clearance(d, lo - stake, hi + stake) >= LINE_CLEAR_M - 0.05  # the road grown by a polygon of few sides

    def origin(self) -> float:
        """The closure's origin: the first d (ORIGIN_STEP_M apart) where the tape keeps TAPE_CLEAR_M from the road, and
        the outline's extent there, stake to stake, keeps off the other side roads in its cluster (two leaving one node
        share their first metres). Where there's none, the first where the tape, cut short, is off the road."""
        stake = closures.STAKE_OUT_M + closures.STAKE_W
        last = float(self.record["length_m"]) - closures.TAPE_M - 1.0
        d0 = 0.0
        while d0 <= last:
            d = d0 + closures.TAPE_M
            lo, hi = self.cross(d)
            if self.clearance(d, lo - VERGE_SPAN_M - stake, hi + VERGE_SPAN_M + stake) >= TAPE_CLEAR_M and (
                    self.mates is None or not self.on_mates(d, lo - stake, hi + stake)):
                return d0
            d0 += ORIGIN_STEP_M
        return next((d0 for d0 in np.arange(0.0, max(last, 0.0) + 1e-9, ORIGIN_STEP_M).tolist()
                     if self.clears(d0 + closures.TAPE_M)), 0.0)


# -- placing -----------------------------------------------------------------------------------------------------

@dataclass
class Placement:
    """The closures and police cars for a track, ready to append to the mesh stage's scene."""
    meshes: list[Mesh]  # merged: CLOSURE_k, 1WALL_CLOSURE_k, POLICE_<CODE>_k, 1WALL_POLICE_k
    materials: dict[str, Material]
    textures: dict[str, object]  # texture name -> PIL image
    records: list[dict]  # one per stub
    stats: dict = field(default_factory=dict)


def _ground_fn(lines: dict[str, float], centre_of, top: TopSurface):
    """`closures.closure`'s ground(x, z): the built ground's height under each local point, relative to the pose's
    height at that point's element line. `closures.place` puts each element rigidly at its line's pose, so a point is
    found in the frame of the line nearest it (`lines`: element -> local z)."""
    zs = np.array(sorted(lines.values())) if lines else np.zeros(1)

    def ground(x, z):
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        line = zs[np.argmin(np.abs(z.ravel()[:, None] - zs[None, :]), axis=1)]
        out = np.empty(line.shape)
        for zl in np.unique(line):
            k = line == zl
            e, n, h, hd = centre_of(float(zl))
            r, f = np.array([math.sin(hd), -math.cos(hd)]), np.array([math.cos(hd), math.sin(hd)])
            px, pz = x.ravel()[k], z.ravel()[k] - zl
            g = top(e + px * r[0] + pz * f[0], n + px * r[1] + pz * f[1])
            out[k] = np.where(np.isfinite(g), g, h) - h
        return out.reshape(x.shape)

    return ground


def _car_pose(st: _Stub, slot: closures.Slot, origin: float, centre_lat: float, mirror: bool):
    """The car's footprint middle (e, n) and heading (radians) for a closure's slot, kept within the span where it
    stands (see the module notes)."""
    a = math.radians(closures.VEHICLE_ANGLE_DEG)
    half_l, half_w = slot.size[0] / 2, slot.size[1] / 2
    reach_x = half_l * math.sin(a) + half_w * math.cos(a)
    d = origin + slot.z
    x, _, _ = slot.position
    fx, _, fz = slot.forward
    lat = centre_lat - x  # local +x is to the right; lateral offsets are + left
    if mirror:
        lat, fx = -lat, -fx
    lo, hi, _ = st.span(d)
    lat = (lo + hi) / 2 if hi - lo < 2 * reach_x else float(np.clip(lat, lo + reach_x, hi - reach_x))
    p, nl, hd = st.frame_at(d)
    en = p + nl * lat
    r, f = np.array([math.sin(hd), -math.cos(hd)]), np.array([math.cos(hd), math.sin(hd)])
    fen = r * fx + f * fz
    return float(en[0]), float(en[1]), math.atan2(fen[1], fen[0])


def _place_car(car: police_car.PoliceCar, e: float, n: float, heading: float, top: TopSurface, frame: LocalFrame,
               index: int) -> list[Mesh]:
    """A copy of the car on the built ground: its height and tilt from the ground under its four wheels."""
    f = np.array([math.cos(heading), math.sin(heading)])
    r = np.array([math.sin(heading), -math.cos(heading)])
    track, base = car.body.width / 2 - 0.1, (car.body.axles[0] - car.body.axles[1]) / 2
    centre_z = (car.body.axles[0] + car.body.axles[1]) / 2
    wheels = [np.array([e, n]) + f * (centre_z + sz * base) + r * sx * track for sz in (1, -1) for sx in (1, -1)]
    wheels = np.array(wheels)
    g = top(wheels[:, 0], wheels[:, 1])
    if not np.isfinite(g).all():
        g = np.where(np.isfinite(g), g, np.nanmean(g) if np.isfinite(g).any() else frame.h0)
    # The ground's plane through the four contact points (least squares), in region axes.
    a = np.column_stack([wheels - [e, n], np.ones(4)])
    (gx, gy, h0), *_ = np.linalg.lstsq(a, g, rcond=None)
    up_en = np.array([-gx, -gy, 1.0])
    up = np.array([up_en[0], up_en[2], Z_SIGN * up_en[1]])
    fwd = np.array([f[0], 0.0, Z_SIGN * f[1]])
    pos = frame.to_ac(e, n, h0)
    return police_car.place(car, pos, fwd, up, index=index)


def _xy(meshes: list[Mesh], frame: LocalFrame) -> np.ndarray:
    if not meshes:
        return np.zeros((0, 2))
    p = np.concatenate([m.positions for m in meshes]).astype(float)
    e, n, _ = frame.from_ac(p)
    return np.column_stack([e, n])


def place(stubs: list[dict], junctions: list[dict], c, section, frame: LocalFrame, top: TopSurface, *,
          jurisdiction: str = police_car.DEFAULT_JURISDICTION, reverses=(False,),
          parents: dict[str, tuple[dict, dict]] | None = None, extra_road: shapely.Geometry | None = None) -> Placement:
    """Close every stub (stubs.json's `stubs`; a junction stubs.json skipped has none, so gets nothing) and park the
    police cars. `junctions` are junctions.json's, `c` and `section` the centreline's and cross-section's arrays,
    `top` the built ground, `jurisdiction` the track's police (`police_car.jurisdiction_for`), `reverses` whether each
    layout runs backwards (for the overshoot rule).

    Roundabouts (`core.roundabouts`): a stub whose `parent` names a ring in `parents` (that ring's arrays, as `c` and
    `section` are the road's) leaves the ring, so its clearances are measured from the ring's carriageway as well as
    the road's; `extra_road` (the rings' paved outlines) counts as road for every stub's clearances."""
    by_id = {j["id"]: j for j in junctions}
    s, heading = np.asarray(c["s"], float), np.asarray(c["heading"], float)
    tree = cKDTree(np.asarray(c["xy"], float))
    parent_trees = {key: cKDTree(np.asarray(pc["xy"], float)) for key, (pc, _) in (parents or {}).items()}

    def road_for(rec, centre):
        road = _road_near(c, section, centre, tree)
        parent = rec.get("parent")
        if parents and parent in parents:
            pc, ps = parents[parent]
            road = shapely.union(road, _road_near(pc, ps, centre, parent_trees[parent]))
        if extra_road is not None and not extra_road.is_empty:
            road = shapely.union(road, extra_road)
        return road

    kits, records, closure_meshes, candidates = [], [], [], []
    carriageways = {id(rec): _carriageway(rec) for rec in stubs if rec.get("cluster") is not None}

    def mates_of(rec):
        if rec.get("cluster") is None:
            return None
        others = [g for other in stubs if other is not rec and other.get("cluster") == rec["cluster"]
                  and (g := carriageways.get(id(other))) is not None]
        return shapely.union_all(others) if others else None

    for k, rec in enumerate(sorted(stubs, key=lambda r: (r["station_m"], r["junction"]))):
        j = by_id.get(rec["junction"], {"id": rec["junction"]})
        outline = shapely.Polygon(rec["outline"]).buffer(0)
        middle = np.asarray(outline.centroid.coords[0])
        st = _Stub(rec, outline, road_for(rec, middle), stubs_core.pose(rec), float(rec["rows"]["half_m"][0]),
                   mates_of(rec), _kerb_m(section, middle, tree))
        level = rec.get("closure") if rec.get("closure") in closures.LEVELS else "minor"
        overshoot = is_overshoot(j, rec, s, heading, reverses) if "angle_deg" in j else False
        origin = st.origin()
        length = float(rec["length_m"]) - origin
        lines = closures.layout(level, length=length, overshoot=overshoot)
        spans = {name: st.span(origin + z) for name, z in lines.items()}
        chosen = obstacle_for(j) if level == "minor" else "boards"
        obstacle, note = chosen, None
        if level == "minor" and chosen == "bales" and "obstacle" in lines:
            lo, hi, whole = spans["obstacle"]
            half_depth = closures.BALE[2] / 2 + closures.BALE_STAGGER_M
            z = origin + lines["obstacle"]
            near = min(st.clearance(z + dz, lo, hi) for dz in (-half_depth, half_depth))
            if not whole or near < st.solid_clear_m:
                obstacle, note = "boards", f"bales within {SOLID_CLEAR_M:.0f} m of the road: boards instead"

        def centre_of(z, st=st, spans=spans, lines=lines, origin=origin):
            name = min(lines, key=lambda nm: abs(lines[nm] - z)) if lines else None
            lo, hi, _ = spans[name] if name else (-st.half, st.half, True)
            p, nl, hd = st.frame_at(origin + z)
            q = p + nl * (lo + hi) / 2
            h = float(top(q[0], q[1]))
            return float(q[0]), float(q[1]), h if np.isfinite(h) else float(st.pose(origin + z)[2]), hd

        def width(z, spans=spans, lines=lines):
            name = min(lines, key=lambda nm: abs(lines[nm] - z))
            lo, hi, _ = spans[name]
            return hi - lo

        ground = _ground_fn(lines, centre_of, top)
        kit = closures.closure(level, width, overshoot=overshoot, length=length, obstacle=obstacle, ground=ground,
                               seed=seed_for(j))
        placed = closures.place(kit, centre_of, frame, index=k)
        closure_meshes += placed.meshes + placed.colliders
        first = float(rec.get("ribbon_from_m", 0.0))
        record = {"junction": rec["junction"], "name": rec.get("name"), "highway": rec.get("highway"),
                  "station_m": rec["station_m"], "side": rec.get("side"), "level": level,
                  "obstacle": kit.obstacle, "overshoot": overshoot, "origin_m": round(origin, 1),
                  "elements": {name: {"d_m": round(origin + z, 1), "width_m": round(spans[name][1] - spans[name][0], 2),
                                      "offset_m": round((spans[name][0] + spans[name][1]) / 2, 2),
                                      "in_throat": origin + z < first, "cut_by_road": not spans[name][2]}
                               for name, z in lines.items()},
                  "car": False}
        if note:
            record["note"] = note
        records.append(record)
        if level == "major" and kit.slots:
            ob = spans.get("obstacle")
            centre_lat = (ob[0] + ob[1]) / 2 if ob else 0.0
            candidates.append((rec, st, kit.slots[0], origin, centre_lat, record, k))

    # Police cars: the biggest side roads first, spaced out, within the cap; each where it clears the road.
    if not jurisdiction:  # a country whose police have no car here
        candidates = []
    car = police_car.police_car(jurisdiction) if candidates else None
    cars, chosen = [], []
    for rec, st, slot, origin, centre_lat, record, k in sorted(candidates, key=lambda cand: _car_rank(cand[0])):
        if len(chosen) >= CARS_MAX:
            break
        if any(abs(rec["station_m"] - other) < CAR_SPACING_M for other in chosen):
            continue
        for mirror in (False, True):
            e, n, hd = _car_pose(st, slot, origin, centre_lat, mirror)
            copy = _place_car(car, e, n, hd, top, frame, len(cars))
            xy = _xy([m for m in copy if not m.renderable], frame)
            pts = shapely.points(xy)
            far = st.road.is_empty or float(shapely.distance(st.road, pts).min()) >= st.solid_clear_m
            on_stub = bool(shapely.contains_xy(st.outline.buffer(CAR_ON_STUB_M), xy[:, 0], xy[:, 1]).all())
            if far and on_stub:
                cars += copy
                chosen.append(rec["station_m"])
                record["car"] = {"mirrored": mirror, "d_m": round(origin + slot.z, 1)}
                break

    meshes = closures.merge(closure_meshes) if closure_meshes else []
    materials = dict(closures.materials()) if closure_meshes else {}
    textures = {closures.TEXTURE: closures.atlas().image} if closure_meshes else {}
    if cars:
        meshes += police_car.merge(cars)
        for name, mat in car.materials.items():
            materials[name] = Material(name, mat.texture, properties=dict(car.kn5_properties[name]),
                                       night_diffuse=car.night_diffuse.get(name))
        textures |= car.textures
    visual = [m for m in meshes if m.renderable]
    solid = [m for m in meshes if not m.renderable]
    levels: dict[str, int] = {}
    for r in records:
        key = r["level"] + (f" ({r['obstacle']})" if r["level"] == "minor" and r["obstacle"] else "")
        levels[key] = levels.get(key, 0) + 1
    stats = {"closures": len(records), "by_level": dict(sorted(levels.items())),
             "overshoot": sum(r["overshoot"] for r in records),
             "bales_to_boards": sum("note" in r for r in records),
             "moved_in": sum(r["origin_m"] > 0 for r in records),
             "cars": len(chosen), "jurisdiction": jurisdiction if chosen else None,
             "majors_without_car": sum(r["level"] == "major" and not r["car"] for r in records),
             "meshes": len(meshes), "vertices": int(sum(len(m.positions) for m in visual)),
             "triangles": int(sum(len(m.triangles) for m in visual)),
             "collider_vertices": int(sum(len(m.positions) for m in solid))}
    return Placement(meshes, materials, textures, records, stats)


def _carriageway(rec: dict) -> shapely.Geometry:
    """A stub's carriageway, from the road's edge line to its end."""
    r = rec["rows"]
    xy, hd, half = np.asarray(r["xy"], float), np.asarray(r["heading"], float), np.asarray(r["half_m"], float)
    nrm = np.column_stack([-np.sin(hd), np.cos(hd)]) * half[:, None]
    return shapely.Polygon(np.vstack([xy + nrm, (xy - nrm)[::-1]])).buffer(0)


def areas(stubs: list[dict], margin: float = 10.0) -> list[tuple[float, float, float, float]]:
    """Each stub's outline's bounds, `margin` metres larger: where `TopSurface` needs the ground."""
    out = []
    for rec in stubs:
        xy = np.asarray(rec["outline"], float)
        out.append((float(xy[:, 0].min() - margin), float(xy[:, 1].min() - margin),
                    float(xy[:, 0].max() + margin), float(xy[:, 1].max() + margin)))
    return out


# -- side tracks (forestry tracks phase 3) -----------------------------------------------------------------------

TRACK_KINDS = ("track",)  # driveways.json kinds closed with tape and a sign; never a house's driveway or yard
TRACK_PREFIX = "TRACKTAPE"  # not CLOSURE_: the validator checks those stand on a stub
MOUTH_PREFIX = "TRACKMOUTH"  # a taped track's first metres, drawn over the ground (`mouth_mesh`); no physics
MOUTH_MATERIAL = "dirt_track"  # takes the dirt's KN5 values (`track_stage.MATERIAL_PROPS`, the name before the _)
MOUTH_TEXTURE = "track_mouth"  # `textures.track_mouth`
MOUTH_M = 25.0  # how far up the track from the road's edge it's drawn, at most
MOUTH_LIFT_M = 0.03  # above the built ground's highest triangle under it
MOUTH_ROW_M = 0.5
MOUTH_COLS = 7
MOUTH_STEP_M = 0.25  # how finely each line's start is looked for along the track
MOUTH_BACK_M = 6.0  # how far back towards the road a line's start may move, on a skewed track's obtuse side
MOUTH_MAX_GRADE = 0.3  # it stops where its line climbs or falls more steeply than this
MOUTH_GRADE_OVER_M = 2.0  # measured over this far along it
MOUTH_MIN_M = 4.0  # shorter than this, there's no strip
MOUTH_EDGE_SAMPLES = 5  # the ground is looked at this many times along each edge of the strip's triangles


def _line_pose(line: np.ndarray, top: TopSurface, fallback_h: float):
    """`stubs.pose` for a way that has no stub: its mapped line from the route (easting, northing, the built ground's
    height there, heading along it) at any distance along it, held straight past its ends."""
    seg = np.diff(line, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    keep = lens > 1e-6
    seg, lens = seg[keep], lens[keep]
    pts = np.vstack([line[:1], line[1:][keep]])
    cum = np.concatenate([[0.0], np.cumsum(lens)])

    def pose(d: float):
        k = int(np.clip(np.searchsorted(cum, d, side="right") - 1, 0, len(seg) - 1))
        u = seg[k] / lens[k]
        p = pts[k] + u * (d - cum[k])
        h = float(top(p[0], p[1]))
        return float(p[0]), float(p[1]), h if np.isfinite(h) else fallback_h, math.atan2(u[1], u[0])

    return pose, float(cum[-1])


def batter_foot(along, edge: float, far: float, top: TopSurface) -> float | None:
    """How far from the road's edge a track's mapped line first meets ground too steep to drive up or down (a
    cutting's batter, or an embankment's fill, with no ramp cut for the track): the first point, MOUTH_ROW_M apart,
    where the built ground (`top`) climbs or falls more than MOUTH_MAX_GRADE over the next MOUTH_GRADE_OVER_M. None
    where it's never that steep within `far`. `along` and `edge` are `mouth_mesh`'s."""
    if far < MOUTH_GRADE_OVER_M:
        return None
    ds = np.arange(0.0, far + 1e-9, MOUTH_ROW_M)
    centre = np.array([along(edge + d)[:2] for d in ds])
    hc = np.asarray(top(centre[:, 0], centre[:, 1]), float)
    span = max(int(round(MOUTH_GRADE_OVER_M / MOUTH_ROW_M)), 1)
    for i in range(len(ds) - span):
        if np.isfinite(hc[i]) and np.isfinite(hc[i + span]) and \
                abs(hc[i + span] - hc[i]) > MOUTH_MAX_GRADE * (ds[i + span] - ds[i]):
            return float(ds[i])
    return None


def _crease_lift(e: np.ndarray, n: np.ndarray, h: np.ndarray, top: TopSurface) -> np.ndarray:
    """How much each point of a (rows, cols) grid over the ground must rise so the ground between it and its
    neighbours stays under the triangles: along every edge of `mesh._grid_triangles`' triangles (rows, columns and
    the diagonals), the most the ground at MOUTH_EDGE_SAMPLES points rises over the straight line between its ends,
    taken by both ends. Nothing on flat or evenly sloping ground, so the strip lies on a cutting's slope; at a crease
    (a verge meeting the slope) the points either side rise just enough to clear it."""
    lift = np.zeros_like(h)
    edges = (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),  # across
             ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),  # along
             ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1))))  # the diagonals
    for a, b in edges:
        worst = np.zeros_like(h[a])
        for f in np.linspace(0.0, 1.0, MOUTH_EDGE_SAMPLES + 2)[1:-1]:
            g = np.asarray(top(e[a] + f * (e[b] - e[a]), n[a] + f * (n[b] - n[a])), float)
            rise = g - (h[a] + f * (h[b] - h[a]))
            worst = np.maximum(worst, np.where(np.isnan(rise), 0.0, rise))
        lift[a] = np.maximum(lift[a], worst)
        lift[b] = np.maximum(lift[b], worst)
    return lift


def mouth_mesh(name: str, along, edge: float, length: float, half: float, road: shapely.Geometry, top: TopSurface,
               frame: LocalFrame, fallback_h: float) -> Mesh | None:
    """A side track's first metres, from the road's edge up to MOUTH_M along its mapped line, `half` either side of
    it: a strip MOUTH_LIFT_M over the built ground (`top`), with `textures.track_mouth` stretched over it once, so the
    tape stands across a track rather than plain ground. Each of its MOUTH_COLS lines along the track starts where
    that line leaves the road's carriageway (`road`), so on a skewed track the strip meets the road's edge along it
    and never lies on the road. Visual only: no surface, so the ground under it is what a car drives on. `along(d)` is
    `_line_pose`'s, `edge` where the line leaves the road; None where there's no room."""
    far = min(length, MOUTH_M)
    if far < 2 * MOUTH_ROW_M:
        return None
    # It stops at the foot of ground too steep to drive up (a cutting's batter, which has no ramp cut for the track):
    # draped up the batter it would stand as a wall of dirt beside the road.
    foot = batter_foot(along, edge, far, top)
    far = far if foot is None else foot
    if far < MOUTH_MIN_M:
        return None
    lat = np.linspace(-half, half, MOUTH_COLS)
    prepared = shapely.prepared.prep(road) if not road.is_empty else None

    def point(d, w):
        e, n, _, hd = along(edge + d)
        return e - math.sin(hd) * w, n + math.cos(hd) * w

    def on_road(d, w):
        return prepared is not None and prepared.contains(shapely.Point(point(d, w)))

    starts = []
    for w in lat:  # where each line leaves the carriageway: further in on a skewed track's acute side, back out on
        d = 0.0     # its obtuse side, so no wedge of ground is left between the strip and the road's edge
        while d < far - 2 * MOUTH_ROW_M and on_road(d, w):
            d += MOUTH_STEP_M
        if d == 0.0 and prepared is not None:
            while d > -MOUTH_BACK_M and not on_road(d - MOUTH_STEP_M, w):
                d -= MOUTH_STEP_M
            if d <= -MOUTH_BACK_M:  # no road behind it within reach (the road bends away): as mapped
                d = 0.0
        starts.append(d)
    rows = max(int(math.ceil(far / MOUTH_ROW_M)) + 1, 3)
    t = np.linspace(0.0, 1.0, rows)
    e = np.empty((rows, MOUTH_COLS))
    n = np.empty((rows, MOUTH_COLS))
    for j, (w, d0) in enumerate(zip(lat, starts)):
        for i, ti in enumerate(t):
            e[i, j], n[i, j] = point(d0 + ti * (far - d0), w)
    h = np.asarray(top(e, n), float)
    if np.isnan(h).all():
        h = np.full_like(e, fallback_h)
    else:  # a gap in the ground (none expected): the strip's mean height
        h = np.where(np.isnan(h), np.nanmean(h), h)
    h = h + _crease_lift(e, n, h, top)
    pos = frame.to_ac(e, n, h + MOUTH_LIFT_M).reshape(-1, 3)
    uv = np.column_stack([np.tile(np.linspace(0.0, 1.0, MOUTH_COLS), rows), np.repeat(t, MOUTH_COLS)])
    return mesh_core._mesh(name, MOUTH_MATERIAL, pos, mesh_core._grid_triangles(rows, MOUTH_COLS), uv)


SIGHT_BACK_M = (10.0, 20.0, 30.0, 40.0, 50.0)  # a driver on the route this far before a taped track, either way
SIGHT_ACROSS = (-0.5, 0.0, 0.5)  # their eye across the road, as shares of its half-width: either lane and the middle
SIGHT_CLEAR_M = 2.5  # trees within this of a line from there to the tape or the sign are left out (the scenery stage)
SIGHT_CROWN_PER_M = 0.15  # and their crowns' reach, this much of their height
SIGHT_CROWN_MAX_M = 3.0  # at most


def sight_targets(rec: dict, half: float, ground: Callable | None = None) -> list[np.ndarray]:
    """Where a side track's tape and sign stand, near enough to aim a driver's sight at, before the mesh stage has
    placed them: on its mapped line TAPE_M and OBSTACLE_M past the road's edge (`half` from the centreline, square
    on), moved in before a batter's foot as `place_tracks` moves them. `ground(e, n)` is the ground's height (the
    scenery stage's, near enough the built ground's); without it, no batter is looked for. None at all where
    `place_tracks` leaves the track out for its batter."""
    line = np.asarray(rec.get("line") or [], float)
    if len(line) < 2:
        return []
    way = shapely.LineString(line)
    room = way.length - half
    if ground is not None:
        def along(d):
            p = way.interpolate(d)
            q = way.interpolate(min(d + 0.1, way.length))
            return p.x, p.y, 0.0, math.atan2(q.y - p.y, q.x - p.x)

        def top(e, n):
            return np.asarray(ground(np.asarray(e, float), np.asarray(n, float)), float)

        foot = batter_foot(along, half, min(room, closures.OBSTACLE_M + closures.OBSTACLE_SPARE_M
                                            + MOUTH_GRADE_OVER_M), top)
        room = room if foot is None else min(room, foot)
    origin = 0.0
    if room < closures.TAPE_M + 1.0:
        origin = room - closures.TAPE_M - 1.0
        if origin + closures.TAPE_M < LINE_CLEAR_M:
            return []
    lines = closures.layout("limited", length=room - origin)
    return [np.array(way.interpolate(half + origin + d).coords[0]) for d in lines.values()]


def sight_lines(driveways: list[dict], c, section, ground: Callable | None = None) -> shapely.Geometry | None:
    """The lines a taped track's tape and sign are seen along on the way to it, from either direction: from a
    driver's eye on the route SIGHT_BACK_M before the track's mouth (each way), in either lane or the middle, to where
    they stand (`sight_targets`). The scenery stage keeps trees off them, by SIGHT_CLEAR_M and the tree's crown. It
    only matters on a bend's inside or past a tree at the verge: on a straight the lines run along the verge, which is
    clear already. None with no tracks."""
    s = np.asarray(c["s"], float)
    xy = np.asarray(c["xy"], float)
    hd = np.asarray(c["heading"], float)
    hl, hr = np.asarray(section["half_left"], float), np.asarray(section["half_right"], float)
    lines = []
    for rec in driveways:
        if rec.get("kind") not in TRACK_KINDS:
            continue
        at = float(rec["at_m"])
        k = int(np.clip(np.searchsorted(s, at), 0, len(s) - 1))
        half = float((hl if rec.get("side") == "left" else hr)[k])
        targets = sight_targets(rec, half, ground)
        for back in SIGHT_BACK_M:
            for at_eye in (at - back, at + back):
                if at_eye < s[0] or at_eye > s[-1]:
                    continue
                j = int(np.clip(np.searchsorted(s, at_eye), 0, len(s) - 1))
                mid = np.array([np.interp(at_eye, s, xy[:, 0]), np.interp(at_eye, s, xy[:, 1])])
                nl = np.array([-math.sin(hd[j]), math.cos(hd[j])])
                for f in SIGHT_ACROSS:
                    eye = mid + nl * f * (hl[j] if f > 0 else hr[j])
                    lines += [shapely.LineString([eye, t]) for t in targets]
    return shapely.MultiLineString(lines) if lines else None


@functools.lru_cache(maxsize=1)
def _sight_zone(lines: shapely.Geometry) -> shapely.Geometry:
    """The ground a tree could block `lines` from. Kept, as the trees, ferns, shrubs and crops all ask for the same."""
    zone = lines.buffer(SIGHT_CLEAR_M + SIGHT_CROWN_MAX_M, quad_segs=2)
    shapely.prepare(zone)
    return zone


def sight_blocked(lines: shapely.Geometry, xy: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Which trees (trunk `xy`, `height`) stand in the way of `sight_lines`: within SIGHT_CLEAR_M of one, and the
    crown's reach (SIGHT_CROWN_PER_M of its height, SIGHT_CROWN_MAX_M at most)."""
    if not len(xy):
        return np.zeros(0, bool)
    reach = SIGHT_CLEAR_M + np.minimum(SIGHT_CROWN_PER_M * np.asarray(height, float), SIGHT_CROWN_MAX_M)
    out = shapely.contains_xy(_sight_zone(lines), xy[:, 0], xy[:, 1])
    idx = np.flatnonzero(out)
    if len(idx):
        out[idx] = shapely.distance(lines, shapely.points(xy[idx])) < reach[idx]
    return out


def place_tracks(driveways: list[dict], c, section, frame: LocalFrame, top: TopSurface, *,
                 skip: Callable[[dict], bool] | None = None, gated: Collection[int] = ()) -> Placement:
    """Tape and a ROAD CLOSED sign across each side track's mouth (driveways.json, kind `track`): the closure kit's
    limited level, as a stage closes the forestry tracks off it (the forestry tracks research's phase 3, Q10). A track
    has no stub, so the kit stands across its mapped line and width on the ground as built, its tape TAPE_CLEAR_M
    from the road's edge as a side road's is. Each taped track's first metres are drawn as a dirt strip over the
    ground (`mouth_mesh`), so the tape stands across a track. `skip(record)` leaves one out (a track off a bridge,
    say). `gated`: the ids of those a shut farm gate closes (`farm_gates.shut_ways`), which get the strip alone: with
    tape and a sign as well they were closed twice."""
    tree = cKDTree(np.asarray(c["xy"], float))
    z = np.asarray(c["z"], float)
    closure_meshes, records, mouths = [], [], []
    for k, rec in enumerate(sorted(driveways, key=lambda r: (r["at_m"], r["id"]))):
        if rec.get("kind") not in TRACK_KINDS or (skip is not None and skip(rec)):
            continue
        line = np.asarray(rec["line"], float)
        if len(line) < 2:
            continue
        half = float(rec.get("width_m") or 3.5) / 2
        along, length = _line_pose(line, top, float(z[int(tree.query(line[0])[1])]))
        outline = shapely.LineString(line).buffer(half, cap_style="flat")
        road = _road_near(c, section, line[0], tree)
        # Distances run from the road's edge, as on a stub: the line starts on the route's centreline.
        on_road = shapely.LineString(line).intersection(road)
        edge = max((float(g.length) for g in shapely.get_parts(on_road)
                    if g.distance(shapely.Point(line[0])) < 0.05), default=0.0)
        length -= edge

        def pose(d, along=along, edge=edge):
            return along(edge + d)

        st = _Stub({"length_m": length}, outline, road, pose, half)
        origin = st.origin()
        # The kit stays on the ground at the batter's foot, where a car on the road sees it: up a cutting's batter (or
        # down a fill's) it would stand out of sight. Short of room there, the tape comes nearer the road, as long as it
        # keeps LINE_CLEAR_M off it, and the sign stays out; shorter still, the track gets nothing.
        foot = batter_foot(along, edge, min(length, origin + closures.OBSTACLE_M + closures.OBSTACLE_SPARE_M
                                                    + MOUTH_GRADE_OVER_M), top)
        room = length if foot is None else min(length, foot)
        if foot is not None and room - origin < closures.TAPE_M + 1.0:
            nearer = room - closures.TAPE_M - 1.0
            stake = closures.STAKE_OUT_M + closures.STAKE_W
            d = nearer + closures.TAPE_M
            lo, hi = st.cross(d) if d > 0.0 else (-half, half)
            if d > 0.0 and st.clearance(d, lo - VERGE_SPAN_M - stake, hi + VERGE_SPAN_M + stake) >= LINE_CLEAR_M:
                origin = nearer
        lines = closures.layout("limited", length=room - origin)
        if "tape" not in lines:
            records.append({"driveway": rec["id"], "name": rec.get("name"), "at_m": rec["at_m"],
                            "side": rec.get("side"), "left_out": "too_short" if foot is None else "batter",
                            **({"batter_m": round(foot, 1)} if foot is not None else {})})
            continue
        mouth = mouth_mesh(f"{MOUTH_PREFIX}_{len(mouths):03d}", along, edge, length, half, road, top, frame,
                           float(z[int(tree.query(line[0])[1])]))
        if mouth is not None:
            mouths.append(mouth)
        if rec["id"] in gated:
            records.append({"driveway": rec["id"], "name": rec.get("name"), "at_m": rec["at_m"],
                            "side": rec.get("side"), "left_out": "shut_gate"})
            continue
        # A track that runs along beside the road for as far as it's mapped here can't be closed off it: its tape would stand
        # in the road, as one did by 1.7 m on Schauinsland (Dec 2026).
        if not all(st.clears(origin + zz) for zz in lines.values()):
            records.append({"driveway": rec["id"], "name": rec.get("name"), "at_m": rec["at_m"],
                            "side": rec.get("side"), "left_out": "beside_road"})
            continue
        spans = {name: st.span(origin + zz) for name, zz in lines.items()}

        def centre_of(zz, st=st, spans=spans, lines=lines, origin=origin):
            name = min(lines, key=lambda nm: abs(lines[nm] - zz))
            lo, hi, _ = spans[name]
            p, nl, hd = st.frame_at(origin + zz)
            q = p + nl * (lo + hi) / 2
            h = float(top(q[0], q[1]))
            return float(q[0]), float(q[1]), h if np.isfinite(h) else float(st.pose(origin + zz)[2]), hd

        def width(zz, spans=spans, lines=lines):
            name = min(lines, key=lambda nm: abs(lines[nm] - zz))
            lo, hi, _ = spans[name]
            return hi - lo

        kit = closures.closure("limited", width, length=room - origin, ground=_ground_fn(lines, centre_of, top),
                               seed=seed_for(rec))
        placed = closures.place(kit, centre_of, frame, index=k)
        closure_meshes += placed.meshes + placed.colliders
        records.append({"driveway": rec["id"], "name": rec.get("name"), "at_m": rec["at_m"], "side": rec.get("side"),
                        "level": "limited", "edge_m": round(edge, 1), "origin_m": round(origin, 1),
                        **({"batter_m": round(foot, 1)} if foot is not None else {}),
                        "elements": {name: {"d_m": round(origin + zz, 1),
                                            "width_m": round(spans[name][1] - spans[name][0], 2),
                                            "cut_by_road": not spans[name][2]} for name, zz in lines.items()}})
    meshes = closures.merge(closure_meshes, prefix=TRACK_PREFIX) if closure_meshes else []
    placed_n = sum("left_out" not in r for r in records)
    stats = {"tracks": placed_n, "left_out": len(records) - placed_n,
             "vertices": int(sum(len(m.positions) for m in meshes if m.renderable))}
    if mouths:
        stats["mouths"] = len(mouths)
    materials = dict(closures.materials()) if meshes else {}
    if mouths:
        materials[MOUTH_MATERIAL] = Material(MOUTH_MATERIAL, texture=MOUTH_TEXTURE, kind="alpha_test")
    return Placement(meshes + mouths, materials,
                     {closures.TEXTURE: closures.atlas().image} if meshes else {}, records, stats)
