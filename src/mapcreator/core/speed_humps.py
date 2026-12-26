"""Speed humps, raised tables and speed cushions on the route, where OpenStreetMap maps them (`traffic_calming`).

**Which** (`find`, the route stage): a node on the route, or a way it follows, tagged `traffic_calming` with one of KINDS.
A `bump` is drawn as a hump: the short, sharp kind belongs in car parks, not on a street. Islands, chicanes, chokers and
dips aren't drawn; nor is one on the side roads.

**Their shape** isn't mapped, so it's an estimate from Australian councils' and road authorities' drawings:
- **hump**: the Watts profile, an arc HUMP_M long (the drawings of Central Coast Council, SD0908, Inner West Council,
  Waverley Council, R14, and Main Roads WA, 200331-0128, all give 3.7 m);
- **table**: flat on top, TABLE_M long, or TABLE_BUS_M on a road that may carry buses (`tertiary` and above, an estimate),
  with ramps of 1 in 15 (SD0908). On a road posted at RAISED_KMH or more it's a raised safety platform: TABLE_BUS_M at
  least, with the ramps Transport for NSW gives for that speed (1 in 20, or 1 in 25 from 70 km/h). One mapped as a way is
  as long as the way, up to LONGEST_M;
- **cushion**: one in the middle of each lane, CUSHION_W_M wide (SD0907; the ACT's MIS 13 leaves 0.75 m or more to the
  kerb), its length and slopes an estimate.
All stand HEIGHT_M high. The drawings allow 75 to 100 mm, and 75 mm is what they ask for on bus routes: the least a real
one is likely to be, so that a low car isn't stopped by a height nobody measured.

**How they're built** (`build`, the mesh stage): each is a piece of its own on top of the road, from one channel's lip to the
other, easing down to the road over EDGE_M at each side (SD0908's "0 to 300"). The road under it stays whole. What's drawn is
what's driven (`1ROAD_SH###`), with "piano keys" painted on its ramps. A zebra drawn there afterwards lies on top
of it, as on a real raised crossing.

**Left out** (`plan`), with the reason: on an unsealed road; a hump or cushion on a road posted over HUMP_MAX_KMH, or a table
over TABLE_MAX_KMH, which is likelier a slip in the map; on a roundabout; a way longer than LONGEST_M (LONGEST_HUMP_M for a
hump), which says what a street has; under a car's starting place; at the road's very ends; and one nearer than
APART_M to another, which is the same device mapped twice (a table is kept before a hump, a hump before a cushion).

**Signs** (`signed`, drawn by `core.furniture`): the road hump sign and its advisory speed facing each way's
traffic, on a road posted over UNSIGNED_KMH. Main Roads WA's drawing says they're generally not needed up to 40 km/h.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely

from mapcreator.core import textures
from mapcreator.core.lane_marks import _Surface
from mapcreator.core.mesh import _grid_triangles, _mesh
from mapcreator.core.scene import LocalFrame, Material, Mesh

FORMAT_VERSION = 1

HUMP, TABLE, CUSHION = "hump", "table", "cushion"
# OSM's values -> what's drawn. `table;island`, and the like, is each of its parts.
KINDS = {"hump": HUMP, "bump": HUMP, "table": TABLE, "choked_table": TABLE, "cushion": CUSHION}
FIRST = (TABLE, HUMP, CUSHION)  # which is kept where two are too near each other
ON_ROUTE_M = 0.5  # a node this near the route's line is on it

HEIGHT_M = 0.075
HUMP_M = 3.7
TABLE_M, TABLE_BUS_M = 4.2, 6.0
BUS_CLASSES = frozenset({"primary", "secondary", "tertiary", "trunk"})
RAMP_RUN = ((70.0, 25.0), (60.0, 20.0), (0.0, 15.0))  # posted from this -> metres along for each metre up
RAISED_KMH = 60.0
LONGEST_M = 40.0
LONGEST_HUMP_M = 10.0  # a longer way tagged with a hump or cushion is a street that has some, not one of them
CUSHION_W_M, CUSHION_M, CUSHION_RAMP_M, CUSHION_SIDE_M = 1.9, 3.0, 0.6, 0.3
MIN_CUSHION_M = 1.6
CUSHION_GAP_M = 0.4  # at least, between two cushions (MIS 13), or to the lip of the channel
LANE_MAX_M = 3.6
EDGE_M = 0.3
SINK_M = 0.01  # its outer edges, under the road: no gap shows, and a tyre meets no step

HUMP_MAX_KMH = 60.0
TABLE_MAX_KMH = 80.0
APART_M = 3.0
SPAWN_CLEAR_M = 4.0  # from a car's starting place to a device's nearest edge
END_CLEAR_M = 5.0

KEY_W_M, KEY_GAP_M, KEY_M = 0.5, 0.5, 1.0
CUSHION_KEY_W_M, CUSHION_KEY_GAP_M = 0.3, 0.3
KEY_IN_M = 0.1  # from the ramp's foot, and from the edge that eases down
PAINT_LIFT_M = 0.012

UNSIGNED_KMH = 40.0
AI_KMH = 45.0  # AI cars cross one at this, an estimate: over the arc it takes 0.7 of the load off the tyres
AI_RAMP_KMH = ((25.0, 70.0), (20.0, 60.0))  # a table's ramps, metres along for each metre up -> km/h

CROSSING_M = 6.0  # one this near a pedestrian crossing has the crossing's own signs instead

MATERIAL, PAINT_MATERIAL = "road_hump", "hump_paint"
MESH_PREFIX, PAINT_PREFIX = "1ROAD_SH", "HUMP_PAINT_"
PAINT_PROPERTIES = {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.0, "ksSpecularEXP": 28.0}
ATTRIBUTION_NOTE = ("Speed humps, raised tables and speed cushions stand where OpenStreetMap maps them. Their height, "
                    "shape, markings and signs are estimates from Australian standard drawings.")


# -- where they are (the route stage) ----------------------------------------------------------------------------------

def kind_of(tags: dict) -> str | None:
    """What a `traffic_calming` value is drawn as (`KINDS`), or None."""
    values = [v.strip() for v in str(tags.get("traffic_calming") or "").lower().split(";")]
    return next((k for k in FIRST if k in {KINDS.get(v) for v in values}), None)


def find(route_xy: np.ndarray, nodes, ways: Sequence[tuple[dict, float, float]] = (), *, to_lonlat=None) -> dict:
    """The devices on the route, for speed_humps.json: from the tagged road `nodes` ({"id", "xy", "tags"}) within
    ON_ROUTE_M of its line, and from its own `ways`, (tags, from, to) in metres along it. Each has its kind, the tag's value and
    its place along the routed line (`at_m`, with `length_m` where a way gives one)."""
    route_xy = np.asarray(route_xy, float)
    out = {"version": FORMAT_VERSION, "on_route_m": ON_ROUTE_M, "devices": []}
    if len(route_xy) < 2:
        return out
    line = shapely.LineString(route_xy)

    def put(kind, tags, xy, at, **more):
        rec = {"kind": kind, "tag": str(tags["traffic_calming"]), "xy": [round(float(v), 2) for v in xy],
               "at_m": round(float(at), 2), **more}
        if to_lonlat is not None:
            lon, lat = to_lonlat.transform(*xy)
            rec["lonlat"] = [round(float(lon), 7), round(float(lat), 7)]
        out["devices"].append(rec)

    for n in nodes or ():
        kind = kind_of(n.get("tags") or {})
        if kind is None:
            continue
        p = shapely.Point(n["xy"])
        if line.distance(p) <= ON_ROUTE_M:
            put(kind, n["tags"], n["xy"], line.project(p), node=int(n["id"]))
    for tags, a, b in ways:
        kind = kind_of(tags)
        if kind is not None and b > a:
            mid = line.interpolate((a + b) / 2)
            put(kind, tags, (mid.x, mid.y), (a + b) / 2, length_m=round(float(b - a), 2))
    out["devices"].sort(key=lambda r: r["at_m"])
    return out


# -- what's drawn (the mesh stage) -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Device:
    kind: str
    at: float  # its middle, metres along the centreline
    flat: float  # its flat top, along the road; a hump has none
    ramp: float  # each ramp, along the road (a hump's: half its length)
    posted: float  # km/h, NaN where not known
    record: dict

    @property
    def half(self) -> float:
        return self.flat / 2 + self.ramp

    def height(self, x) -> np.ndarray:
        """Its height `x` metres along the road from its middle, 0 past its ends."""
        x = np.abs(np.asarray(x, float))
        if self.kind == HUMP:
            r = (self.half ** 2 + HEIGHT_M ** 2) / (2 * HEIGHT_M)
            return np.maximum(np.sqrt(np.maximum(r * r - x * x, 0.0)) - (r - HEIGHT_M), 0.0)
        return HEIGHT_M * np.clip((self.half - x) / self.ramp, 0.0, 1.0)


def _shaped(rec: dict, at: float, tags: dict, posted: float) -> Device:
    kind = rec["kind"]
    if kind == HUMP:
        return Device(kind, at, 0.0, HUMP_M / 2, posted, rec)
    if kind == CUSHION:
        return Device(kind, at, CUSHION_M - 2 * CUSHION_RAMP_M, CUSHION_RAMP_M, posted, rec)
    known = posted if np.isfinite(posted) else 0.0
    ramp = HEIGHT_M * next(run for least, run in RAMP_RUN if known >= least)
    bus = str(tags.get("highway") or "").removesuffix("_link") in BUS_CLASSES
    flat = TABLE_BUS_M if bus or known >= RAISED_KMH else TABLE_M
    return Device(kind, at, max(flat, float(rec.get("length_m") or 0.0) - 2 * ramp), ramp, posted, rec)


def plan(found: dict, s: np.ndarray, station_of, tags_at, posted: np.ndarray, *, unsealed=None,
         rings=None, spawns: Sequence[float] = ()) -> tuple[list[Device], list[dict]]:
    """The devices of `found` to draw, in order along the road, and a record of each left out with why (module
    docstring). `station_of(record)`: its station on the centreline; `tags_at(i)`: the way's tags at station i; `posted`:
    the speed limit at each station (NaN where not known); `unsealed` and `rings`: whether each station is on a loose road
    or a roundabout; `spawns`: the stations cars start at."""
    s = np.asarray(s, float)
    out: list[Device] = []
    left: list[dict] = []

    def leave(rec, why):
        left.append({**rec, "left_out": why})

    devices = []
    for rec in found.get("devices") or ():
        at = float(station_of(rec))
        i = int(np.clip(np.searchsorted(s, at), 0, len(s) - 1))
        tags, limit = tags_at(i), float(posted[i])
        d = _shaped(rec, at, tags, limit)
        if float(rec.get("length_m") or 0.0) > (LONGEST_M if d.kind == TABLE else LONGEST_HUMP_M):
            leave(rec, "too_long")
        elif rings is not None and bool(rings[i]):
            leave(rec, "roundabout")
        elif unsealed is not None and bool(unsealed[i]):
            leave(rec, "unsealed")
        elif limit > (TABLE_MAX_KMH if d.kind == TABLE else HUMP_MAX_KMH):
            leave(rec, "fast_road")
        elif at - d.half < s[0] + END_CLEAR_M or at + d.half > s[-1] - END_CLEAR_M:
            leave(rec, "road_end")
        elif any(abs(at - p) < d.half + SPAWN_CLEAR_M for p in spawns):
            leave(rec, "start_grid")
        else:
            devices.append(d)
    for d in sorted(devices, key=lambda d: (FIRST.index(d.kind), "length_m" not in d.record, d.at)):
        if any(abs(d.at - o.at) < d.half + o.half + APART_M for o in out):
            leave(d.record, "mapped_twice")
        else:
            out.append(d)
    return sorted(out, key=lambda d: d.at), left


def lanes_across(tags: dict) -> int:
    """How many lanes a road has for its cushions: `lanes`, else one on a one-way road and two on any other."""
    try:
        return max(int(float(tags.get("lanes"))), 1)
    except (TypeError, ValueError):
        return 1 if str(tags.get("oneway") or "no") in ("yes", "1", "-1", "true") else 2


def cushions(tags: dict, left: float, right: float) -> list[tuple[float, float]]:
    """(middle, half width) of each cushion across a road reaching `left` and `right` metres from its centreline: one
    in the middle of each lane, narrower where the lanes are. A road too narrow for MIN_CUSHION_M in each gets fewer."""
    for n in range(lanes_across(tags), 0, -1):
        lane = min((left + right) / n, LANE_MAX_M)
        width = min(CUSHION_W_M, lane - CUSHION_GAP_M)
        if width >= MIN_CUSHION_M or n == 1:
            mid = (left - right) / 2
            return [(mid + (k - (n - 1) / 2) * lane, max(width, 0.5) / 2) for k in range(n)]
    return []


@dataclass
class Built:
    meshes: list = field(default_factory=list)
    records: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _rows(d: Device, s: np.ndarray) -> np.ndarray:
    """Metres from the middle of each row of points: fine over an arc, and on a table at the road's own rows, so its top
    follows the road."""
    if d.kind == HUMP:
        return np.linspace(-d.half, d.half, 13)
    own = s[(s > d.at - d.flat / 2 + 0.2) & (s < d.at + d.flat / 2 - 0.2)] - d.at
    return np.unique(np.r_[-d.half, -d.flat / 2, own, d.flat / 2, d.half])


def _keys(lo: float, hi: float, width: float, gap: float) -> list[tuple[float, float]]:
    """The painted keys between two offsets, evenly about the middle."""
    n = max(int((hi - lo + gap) // (width + gap)), 0)
    a = (lo + hi) / 2 - (n * width + (n - 1) * gap) / 2
    return [(a + k * (width + gap), a + k * (width + gap) + width) for k in range(n)]


def build(devices: Sequence[Device], rb, s, half_l, half_r, tags_at, frame: LocalFrame) -> Built:
    """The devices on the ribbon `rb`, whose rows are at stations `s`: a mesh each and the paint on it."""
    out = Built()
    if not devices:
        return out
    s = np.asarray(s, float)
    surf = _Surface(rb, s)

    def points(d: Device, x: np.ndarray, off: np.ndarray, rise: np.ndarray) -> np.ndarray:
        """Points (e, n, h) in rows along `x` and columns at `off` (rows, cols), `rise` above the road."""
        p = surf.at((d.at + np.broadcast_to(x[:, None], off.shape)).ravel(), off.ravel())
        p[:, 2] += rise.ravel()
        return p

    def part(d: Device, x, off, across, name):
        """One raised piece: `across`, 0..1 at each column, is how much of its height it has there."""
        rise = d.height(x)[:, None] * across
        rise = np.where(rise <= 1e-9, -SINK_M, rise)
        p = points(d, x, off, rise)
        pos = frame.to_ac(*p.T).reshape(-1, 3)
        uv = np.column_stack([pos[:, 0], pos[:, 2]]) / textures.ROAD_TILE_M * 2
        out.meshes.append(_mesh(name, MATERIAL, pos, _grid_triangles(*off.shape), uv))

    def paint(d: Device, spans, width, gap):
        """Keys on both ramps, between each pair of offsets of `spans`."""
        pos, tri, at = [], [], 0
        length = min(KEY_M, d.ramp - KEY_IN_M)
        for sign in (-1, 1):
            x = sign * np.linspace(d.half - KEY_IN_M, d.half - KEY_IN_M - length, 5)
            for lo, hi in spans:
                for a, b in _keys(lo, hi, width, gap):
                    off = np.broadcast_to([a, b], (5, 2))
                    pos.append(points(d, x, off, np.repeat(d.height(x)[:, None], 2, axis=1) + PAINT_LIFT_M))
                    tri.append(_grid_triangles(5, 2) + at)
                    at += 10
        if pos:
            p = frame.to_ac(*np.vstack(pos).T).reshape(-1, 3)
            out.meshes.append(_mesh(f"{PAINT_PREFIX}{len(out.records):03d}", PAINT_MATERIAL, p, np.vstack(tri),
                                    np.column_stack([p[:, 0], p[:, 2]]) / 2.0))

    for k, d in enumerate(devices):
        x = _rows(d, s)
        i = int(np.argmin(np.abs(s - d.at)))
        left, right = (np.interp(d.at + x, s, np.asarray(h, float)) for h in (half_l, half_r))
        if d.kind == CUSHION:
            spans = []
            for j, (mid, half) in enumerate(cushions(tags_at(i), float(left.min()), float(right.min()))):
                side = min(CUSHION_SIDE_M, half / 2)
                off = np.tile([mid - half, mid - half + side, mid + half - side, mid + half], (len(x), 1))
                part(d, x, off, np.array([0.0, 1.0, 1.0, 0.0]), f"{MESH_PREFIX}{k:03d}_{j}")
                spans.append((mid - half + side, mid + half - side))
            paint(d, spans, CUSHION_KEY_W_M, CUSHION_KEY_GAP_M)
        else:
            off = np.column_stack([-right, -right + EDGE_M, -right / 2, 0 * x, left / 2, left - EDGE_M, left])
            part(d, x, off, np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]), f"{MESH_PREFIX}{k:03d}")
            inside = float(min(left.min(), right.min())) - EDGE_M - KEY_IN_M
            paint(d, [(-inside, inside)], KEY_W_M, KEY_GAP_M)
        out.records.append({**d.record, "station_m": round(d.at, 1), "drawn_as": d.kind,
                            "long_m": round(2 * d.half, 2), "ramp_m": round(d.ramp, 2), "height_m": HEIGHT_M,
                            **({"posted_kmh": d.posted} if math.isfinite(d.posted) else {})})
    out.stats = {kind: sum(d.kind == kind for d in devices) for kind in FIRST if any(d.kind == kind for d in devices)}
    return out


def signed(devices: Sequence[Device], crossings: Sequence[float] = ()) -> list[float]:
    """The stations of the devices with a hump sign: on a road posted over UNSIGNED_KMH, and not at a pedestrian crossing
    (`crossings`, their stations)."""
    return [d.at for d in devices if d.posted > UNSIGNED_KMH and not any(abs(d.at - x) <= CROSSING_M for x in crossings)]


def ai_speeds(records: Sequence[dict]) -> list[tuple[float, float, float]]:
    """(east, north, km/h) of each device built (speed_humps.json's records), at the speed the AI should cross it: AI_KMH,
    or what a raised safety platform's gentler ramps are made for (AI_RAMP_KMH)."""
    out = []
    for r in records:
        if "left_out" in r:
            continue
        run = r["ramp_m"] / r["height_m"] if r["drawn_as"] == TABLE else 0.0
        out.append((*r["xy"], next((v for least, v in AI_RAMP_KMH if run >= least - 1e-6), AI_KMH)))
    return out


def texture():
    """White road paint, a little worn, as the lane arrows'."""
    from mapcreator.core import lane_marks

    return lane_marks.texture()


def materials(used) -> dict[str, Material]:
    """Those of the materials drawn: plain asphalt, and paint with no sheen, as the zebras'."""
    every = {MATERIAL: Material(MATERIAL, texture="asphalt"),
             PAINT_MATERIAL: Material(PAINT_MATERIAL, texture=PAINT_MATERIAL, properties=PAINT_PROPERTIES)}
    return {k: v for k, v in every.items() if k in used}
