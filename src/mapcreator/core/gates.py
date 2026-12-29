"""Gates, cattle grids and fords on the route: found on the OSM nodes the route passes through, and drawn.

Forestry and farm tracks pass through gates and cattle grids and ford creeks, and OpenStreetMap maps most of them on a
node of the way (`barrier=gate`, `barrier=cattle_grid`, `ford=yes`); the OSM index keeps those nodes from layout 6
(`providers.osm.index.ROAD_NODE_BARRIERS`). A ford can be a way too (`ford=yes` on the way itself).

**Found** (`find`, the route stage): a node is on the route when it's one of the route's own vertices (the routed line
runs through its ways' nodes). Each is recorded once, at its first pass, with its distance along the routed line.
A ford mapped as a way is its stretch of the route.

**A state's own records** (`find`'s `records`, from `Region.road_points`) can hold more than OpenStreetMap. They're points
near a road rather than on OSM's line of it, and many a gate beside a public road stands in a side road's mouth, so one is
on the route only when it's within RECORD_NEAR_M of it and the state's own road lines through the point run along the
route both ways (`on_route`). A state's gate is taken only on a minor road built unsealed: across a sealed or a main road
it's more likely beside the road, or gone. For each of gates, cattle grids, and fords with floodways, a route takes one
source, whichever has more on it (OSM where they're equal), never both: the two seldom agree to better than several
metres, and the same gate would stand twice.

**A gate** is drawn open, so the stage stays drivable and nothing crosses the road: a timber post either side, outside
the road's edge (POST_OUT_M), solid, and the leaf (a galvanised tube frame) swung back past square (OPEN_DEG) so it
lies along the verge, angled away from the road, passable. A gateway wider than LEAF_MAX_M takes two leaves, one on
each post. A short wire fence runs off each post, away from the road (FENCE_M), visual only.

**A cattle grid** is rails across the road over a dark pit, a few centimetres proud of the road as built (visual only:
the road under them is what a car drives on), with a solid post either side and the fence off each.

**A ford** is a shallow dip in the road with water lying in its bottom. The profile stage lowers the road over the ford
(`dip`) by as much as it takes to make the dip FORD_DIP_M deep, unless the ground already dips that much: a raised
cosine over FORD_SHOULDER_M either side of the ford's stretch, so its vertical curves stay gentle (0.3 m over 15 m pulls
0.33 g at 80 km/h, under the validator's 0.5 g warning). The mesh stage lays the water, facing up (`water_meshes`); it
isn't physical, and Grass FX's blades are kept off it (`package.ext_config_ini`). It's a creek crossing the road
(`_water`): a sheet RUN_DEPTH_M deep over the ford's stretch and RUN_HALF_M either side, lying on the road and the
ground as they slope, level to the foot of a bank beside the road, and narrowing to an end where the ground falls away.
On a climb of more than about 3% so shallow a dip has no low point to hold still water, and beside most roads the ground
falls away and never closes round any. Where the road is lowest at the ford, the water lies no higher than WATER_DEPTH_M
above that. Its texture lets the ground show through by how deep it is (`textures.ford_water`), so it fades out at the
shore, and CSP's water shader gives it the sky and ripples. In dry country the creek only runs after rain, so its bed is
drawn dry (`runs_dry`).

**A floodway** is a stretch of road made to be flooded now and then. It's dry and its profile is left as it is; the
furniture stands its signs (`core.furniture`).

Nothing is drawn on a bridge or in a tunnel, in a side road's mouth, or within END_CLEAR_M of either end of the route
(the grid and the pits stand there, in both layouts); such a gate is listed as left out, with why.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
import shapely.ops
from PIL import Image
from scipy import ndimage

from mapcreator.core import closures, grass
from mapcreator.core import mesh as mesh_core
from mapcreator.core import section
from mapcreator.core.scene import LocalFrame, Material, Mesh

FORMAT_VERSION = 1
FILE = "gates.json"  # the route stage's record of what's on the route
FORDS_FILE = "fords.json"  # the profile stage's record of the dips it made

GATE_BARRIERS = frozenset({"gate", "swing_gate", "lift_gate"})
ON_ROUTE_M = 0.5  # a node this near one of the routed line's vertices is on the route (they're the same point)
MERGE_M = 6.0  # a second gate or grid this near the first is the same one, mapped twice
END_CLEAR_M = 120.0  # nothing drawn this near either end of the route (the grid, the pits, the finish)
STATE_KINDS = ("gate", "cattle_grid", "ford", "floodway")  # what a state's record can be
# Which kinds are one choice of source.
SOURCE_GROUPS = (("gate",), ("cattle_grid",), ("ford", "floodway"))
RECORD_NEAR_M = 12.0  # a state's record this near the route may be on it: its stated accuracy is about 10 m
RECORD_ARM_M = 40.0  # its road is followed this far each way (or to its line's end)
RECORD_ALONG_M = 12.0  # and must still be this near the route there
RECORD_MIN_ARM_M = 3.0  # a line that ends nearer the point than this says nothing about that way
# No state's gate on these.
MAIN_ROADS = frozenset({"motorway", "trunk", "primary", "secondary"})
FORD_MATCH_M = 50.0  # a record's distance along the route is matched to the centreline within this

# -- a gate (guesses from common Australian farm gates: 100-150 mm galvanised tube frames, 3.6-4.8 m, on timber posts)
POST_OUT_M = 0.8  # each post's middle this far beyond the road's edge
POST_W = 0.2
POST_TOP_M = 1.4
POST_SINK_M = 0.4
LEAF_MAX_M = 4.8  # a wider gateway has two leaves
LEAF_H = (0.15, 1.15)  # bottom and top rails above the hinge post's foot
LEAF_RAILS = (0.15, 0.48, 0.81, 1.15)
LEAF_R = 0.022  # the tubes' radius
LEAF_GAP_M = 0.12  # hinge side: from the post's middle to the leaf's end
OPEN_DEG = 100.0  # swung from shut past square, so it lies along the verge angled away from the road
FENCE_M = 8.0  # the fence off each post, away from the road
FENCE_POST_EVERY_M = 4.0
FENCE_POST_W = 0.05
FENCE_POST_TOP_M = 1.1
FENCE_WIRES = (0.45, 0.75, 1.05)
WIRE_R = 0.006
WIRE_STEP_M = 1.0
COLLIDER_BELOW_M = 1.0

# -- a cattle grid
GRID_LENGTH_M = 2.4  # along the road
GRID_RAIL_EVERY_M = 0.15
GRID_RAIL_W = 0.06
GRID_PROUD_M = 0.025  # the rails' tops above the road as built
GRID_PIT_M = 0.006  # the pit's dark face, just above the road, under the rails
GRID_STEP_M = 0.5  # across the road, the rails follow the crown in steps this long

# -- a ford
FORD_DIP_M = 0.3
FORD_SHOULDER_M = 15.0
FORD_MIN_ADD_M = 0.02  # a dip the ground already has, to within this, is left as it is
WATER_DEPTH_M = 0.1
WATER_FLAT_M = 4.0  # the water keeps its depth this far beyond the road
WATER_END_M = 8.0  # then narrows to a rounded end this far out
WATER_OUT_M = 10.0  # and nothing is looked for past this
WATER_SINK_M = 0.15  # how far under the ground it ends
WATER_TILE_M = 8.0  # the water texture's repeat
WATER_TEXTURE_DEPTH_M = 0.5  # the texture's v is how deep the water is, up to this
# The creek (estimates: one a car drives through without slowing much).
RUN_DEPTH_M = 0.1
WATER_GRID_M = 0.25  # the water's mesh is squares this size
RUN_HALF_M = 2.5  # it reaches this far along the road either side of the ford's stretch, wandering by RUN_WANDER_M
RUN_WANDER_M = 0.5
COMES_AND_GOES = ("intermittent", "seasonal")  # OSM's tags for water that isn't there all year

PREFIX = "GATE"  # GATE_k visual, 1WALL_GATE_k colliders (`closures.merge`)
FORD_PREFIX = "FORD"
MATERIAL = "gate"
TEXTURE = "gate"
WATER_MATERIAL = "ford_water"
WATER_TEXTURE = "ford_water"
KN5_PROPERTIES = {"ksAmbient": 0.4, "ksDiffuse": 0.55, "ksSpecular": 0.12, "ksSpecularEXP": 20.0}
WATER_PROPERTIES = {"ksAmbient": 0.25, "ksDiffuse": 0.35, "ksSpecular": 0.8, "ksSpecularEXP": 90.0}
# The atlas: four cells side by side, each one colour with a little grain.
CELLS = {"timber": 0, "galvanised": 1, "wire": 2, "pit": 3}
CELL_COLOURS = {"timber": (112, 98, 80), "galvanised": (170, 174, 172), "wire": (92, 92, 88), "pit": (24, 22, 20)}
ATLAS_CELL = 64


def kind_of(tags: dict) -> str | None:
    """"gate", "cattle_grid" or "ford" for a node so tagged, else None. A gate that's also a ford is a gate."""
    barrier = tags.get("barrier")
    if barrier == "cattle_grid":
        return "cattle_grid"
    if barrier in GATE_BARRIERS:
        return "gate"
    if str(tags.get("ford") or "no").strip().lower() not in ("no", ""):
        return "ford"
    return None


def is_ford_way(tags: dict) -> bool:
    """Whether a road is a ford along its whole length. A race circuit never is, whatever the map says (Magny-Cours is
    tagged as one)."""
    if tags.get("highway") == "raceway":
        return False
    return str(tags.get("ford") or "no").strip().lower() not in ("no", "") or tags.get("highway") == "ford"


def _cumulative(xy: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])


def _ahead_and_behind(line: shapely.LineString, at: float, xy, road: np.ndarray) -> tuple[bool, bool]:
    """Whether a road's line through the point `xy`, `at` metres along the route, runs along the route ahead of it, and
    behind it."""
    r = shapely.LineString(road)
    m = r.project(shapely.Point(xy))
    # Only the route near the point: one that comes back past it later is another pass.
    reach = 1.5 * RECORD_ARM_M
    lo = max(at - reach, 0.0)
    here = shapely.ops.substring(line, lo, min(at + reach, line.length))
    ahead = behind = False
    for to in (max(m - RECORD_ARM_M, 0.0), min(m + RECORD_ARM_M, r.length)):
        arm = abs(to - m)
        if arm < RECORD_MIN_ARM_M:
            continue
        end = r.interpolate(to)
        if end.distance(here) > RECORD_ALONG_M:
            continue
        gone = lo + here.project(end) - at
        ahead |= gone > arm / 2
        behind |= gone < -arm / 2
    return ahead, behind


def on_route(line: shapely.LineString, record: dict) -> float | None:
    """How far along the route a state's record stands, or None when it isn't on it (the module's notes)."""
    p = shapely.Point(record["xy"])
    if p.distance(line) > RECORD_NEAR_M:
        return None
    at = float(line.project(p))
    ways = [_ahead_and_behind(line, at, record["xy"], road) for road in record.get("roads", ())]
    return at if any(a for a, _ in ways) and any(b for _, b in ways) else None


def _minor_and_unsealed(tags: dict) -> bool:
    """Whether a way is a minor road that's built unsealed by its own tags."""
    highway = str(tags.get("highway") or "")
    surface = section.surface_class(tags) or (section.track_surface(tags) if highway == "track" else None)
    return highway.removesuffix("_link") not in MAIN_ROADS and section.loose(surface)


def _state_records(xy: np.ndarray, s: np.ndarray, seg_tags: Sequence[dict], records: Sequence[dict],
                   to_lonlat) -> list[dict]:
    """The state's records that are on the route, as `find` lists them."""
    line = shapely.LineString(xy)
    out = []
    for r in records:
        at = on_route(line, r)
        if at is None:
            continue
        k = min(int(np.searchsorted(s, at, side="right")) - 1, len(seg_tags) - 1)
        if r["kind"] == "gate" and not _minor_and_unsealed(seg_tags[k]):
            continue
        p = line.interpolate(at)
        rec = {"record": f"{r['source']}:{r['id']}", "source": r["source"], "kind": r["kind"], "at_m": round(at, 2),
               "xy": [round(p.x, 2), round(p.y, 2)]}
        if to_lonlat is not None:
            lon, lat = to_lonlat.transform(p.x, p.y)
            rec["lonlat"] = [round(float(lon), 7), round(float(lat), 7)]
        if r["kind"] in ("ford", "floodway"):
            rec |= {"from_m": rec["at_m"], "to_m": rec["at_m"]}
        out.append(rec)
    return out


def _choose(out: dict, state: list[dict]) -> None:
    """For each group of kinds, the source with more of it on the route takes it (OSM where they're equal)."""
    for group in SOURCE_GROUPS:
        key = "fords" if "ford" in group else "gates"
        have = [r for r in out[key] if r["kind"] in group]
        theirs = [r for r in state if r["kind"] in group]
        if len(theirs) <= len(have):
            continue
        out[key] = [r for r in out[key] if r["kind"] not in group] + [r for r in theirs if r["kind"] != "floodway"]
        out["floodways"] += [r for r in theirs if r["kind"] == "floodway"]


def find(route_xy: np.ndarray, seg_tags: Sequence[dict], nodes, *, records: Sequence[dict] = (),
         to_lonlat=None) -> dict:
    """The gates, cattle grids and fords on the route, for gates.json: `nodes` the tagged road nodes
    (`{"id", "xy", "tags"}`, region CRS; None when the data has none), `seg_tags` each routed segment's way's tags (for
    the fords mapped as a way). Each gate, grid or node ford is `{"node", "kind", "at_m", "xy"}`; a way's ford is
    `{"way", "kind": "ford", "from_m", "to_m"}`. `records` are a state's own (`providers.road_points`: `id`, `kind`,
    `xy`, `source`, `roads`); one used is `{"record", "source", "kind", "at_m", "xy"}`, and the floodways, which only they
    have, are `floodways`."""
    xy = np.asarray(route_xy, float)
    s = _cumulative(xy)
    out = {"version": FORMAT_VERSION, "length_m": round(float(s[-1]), 2), "gates": [], "fords": [], "floodways": []}
    if len(xy) < 2:
        return out
    from scipy.spatial import cKDTree

    tree = cKDTree(xy)
    for n in nodes or ():
        kind = kind_of(n.get("tags") or {})
        if kind is None:
            continue
        hits = tree.query_ball_point(np.asarray(n["xy"], float), ON_ROUTE_M)
        if not hits:
            continue
        k = min(hits)  # its first pass
        tags = n.get("tags") or {}
        rec = {"node": int(n["id"]), "kind": kind, "at_m": round(float(s[k]), 2),
               "xy": [round(float(v), 2) for v in n["xy"]],
               **{t: tags[t] for t in ("barrier", "ford", "access", *COMES_AND_GOES) if t in tags}}
        if to_lonlat is not None:
            lon, lat = to_lonlat.transform(*n["xy"])
            rec["lonlat"] = [round(float(lon), 7), round(float(lat), 7)]
        if kind == "ford":
            rec |= {"from_m": rec["at_m"], "to_m": rec["at_m"]}
            out["fords"].append(rec)
        else:
            out["gates"].append(rec)
    flags = [is_ford_way(t) for t in seg_tags]
    k = 0
    while k < len(flags):
        if flags[k]:
            e = k
            while e + 1 < len(flags) and flags[e + 1]:
                e += 1
            mid = (xy[k] + xy[e + 1]) / 2
            out["fords"].append({"way": int(seg_tags[k].get("id") or 0) if "id" in seg_tags[k] else None,
                                 "kind": "ford", "from_m": round(float(s[k]), 2), "to_m": round(float(s[e + 1]), 2),
                                 "at_m": round(float((s[k] + s[e + 1]) / 2), 2),
                                 "xy": [round(float(v), 2) for v in mid],
                                 **{t: seg_tags[k][t] for t in COMES_AND_GOES if t in seg_tags[k]}})
            k = e + 1
        else:
            k += 1
    if records:
        _choose(out, _state_records(xy, s, seg_tags, records, to_lonlat))
    out["gates"].sort(key=lambda r: r["at_m"])
    out["fords"].sort(key=lambda r: r["from_m"])
    out["floodways"].sort(key=lambda r: r["at_m"])
    return out


def stations(records: Sequence[dict], s: np.ndarray, xy: np.ndarray, length_m: float) -> list[float]:
    """Each record's station on the smoothed centreline (stations `s`, points `xy`): the nearest to its point among
    those within FORD_MATCH_M of its distance along the routed line (of length `length_m`), scaled to the
    centreline's length; NaN where none is."""
    scale = float(s[-1]) / max(float(length_m), 1e-9)
    out = []
    for r in records:
        near = np.flatnonzero(np.abs(s - r["at_m"] * scale) <= FORD_MATCH_M)
        if not len(near):
            out.append(float("nan"))
            continue
        d = np.hypot(*(xy[near] - np.asarray(r["xy"], float)).T)
        out.append(float(s[near[int(np.argmin(d))]]))
    return out


# -- fords: the dip ------------------------------------------------------------------------------------------------

@dataclass
class Dip:
    dz: np.ndarray
    dgrade: np.ndarray
    dvc: np.ndarray
    records: list[dict] = field(default_factory=list)


def dip(s: np.ndarray, z: np.ndarray, spans: Sequence[tuple[float, float]], *, skip: np.ndarray | None = None) -> Dip:
    """The change to a profile (`z` at stations `s`) that makes each ford's stretch (`spans`, centreline stations, from
    and to; equal for a ford on a node) the bottom of a dip FORD_DIP_M deep: flat over the stretch, a raised cosine
    over FORD_SHOULDER_M either side, lowered only by as much as the ground's own dip falls short. `skip` marks
    stations where nothing changes (a bridge, a tunnel); a ford touching one is left as it is. Returns the change in
    height, grade and vertical curvature, and a record per ford."""
    s, z = np.asarray(s, float), np.asarray(z, float)
    dz, dg, dv = np.zeros(len(s)), np.zeros(len(s)), np.zeros(len(s))
    recs = []
    sh = FORD_SHOULDER_M
    for a, b in spans:
        a, b = float(min(a, b)), float(max(a, b))
        rec = {"from_s": round(a, 1), "to_s": round(b, 1)}
        lo, hi = a - sh, b + sh
        inside = (s >= lo) & (s <= hi)
        if lo < s[0] or hi > s[-1] or not inside.any():
            recs.append(rec | {"left_out": "at_an_end"})
            continue
        if skip is not None and skip[inside].any():
            recs.append(rec | {"left_out": "on_a_bridge_or_in_a_tunnel"})
            continue
        za, zb = float(np.interp(lo, s, z + dz)), float(np.interp(hi, s, z + dz))
        bottom = (s >= a) & (s <= b)
        if not bottom.any():
            bottom = np.abs(s - (a + b) / 2) == np.abs(s - (a + b) / 2).min()
        ref = za + (zb - za) * (s - lo) / (hi - lo)
        have = float(max((ref - (z + dz))[bottom].max(), 0.0))
        need = FORD_DIP_M - have
        rec |= {"ground_dip_m": round(have, 3)}
        if need > FORD_MIN_ADD_M:
            w, w1, w2 = np.zeros(len(s)), np.zeros(len(s)), np.zeros(len(s))
            k = np.pi / sh
            left = (s >= lo) & (s < a)
            t = s[left] - lo
            w[left], w1[left], w2[left] = 0.5 * (1 - np.cos(k * t)), 0.5 * k * np.sin(k * t), 0.5 * k * k * np.cos(k * t)
            right = (s > b) & (s <= hi)
            t = hi - s[right]
            w[right], w1[right], w2[right] = (0.5 * (1 - np.cos(k * t)), -0.5 * k * np.sin(k * t),
                                              0.5 * k * k * np.cos(k * t))
            w[(s >= a) & (s <= b)] = 1.0
            dz -= need * w
            dg -= need * w1
            dv -= need * w2
            rec["added_m"] = round(need, 3)
        else:
            rec["added_m"] = 0.0
        zz = z + dz
        rec["level"] = round(float(zz[inside].min()) + WATER_DEPTH_M, 3)
        recs.append(rec)
    return Dip(dz, dg, dv, recs)


# -- drawing ---------------------------------------------------------------------------------------------------

def atlas() -> Image.Image:
    """The gates' atlas: a cell each of timber, galvanised steel, wire and the grid's pit, with a little grain."""
    rng = np.random.default_rng(7)
    img = np.zeros((ATLAS_CELL, ATLAS_CELL * len(CELLS), 3))
    for name, k in CELLS.items():
        grain = rng.normal(0.0, 6.0, (ATLAS_CELL, ATLAS_CELL, 1))
        if name == "timber":  # grain along the post
            grain = grain.mean(axis=0, keepdims=True) * 2.0 + rng.normal(0.0, 3.0, (ATLAS_CELL, ATLAS_CELL, 1))
        img[:, k * ATLAS_CELL:(k + 1) * ATLAS_CELL] = np.array(CELL_COLOURS[name], float) + grain
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def _uv(cell: str) -> list[tuple[float, float]]:
    k = CELLS[cell]
    u0, u1 = (k + 0.2) / len(CELLS), (k + 0.8) / len(CELLS)
    return [(u0, 0.8), (u1, 0.8), (u1, 0.2), (u0, 0.2)]


def materials() -> dict[str, Material]:
    return {MATERIAL: Material(MATERIAL, TEXTURE, properties=dict(KN5_PROPERTIES))}


def _ident(rec: dict) -> dict:
    """What names a record of gates.json: its OSM node, or a state's record and source."""
    return {k: rec[k] for k in ("node", "record", "source") if k in rec}


def _seed(node: int | str) -> int:
    return int.from_bytes(hashlib.sha256(f"gate:{node}".encode()).digest()[:4], "little")


Ground = Callable[[np.ndarray, np.ndarray], np.ndarray]  # local x, z -> height relative to the pose's


class _Parts:
    """A gate's visual pieces and collider boxes in its local frame (x right of the road, y up, z along it)."""

    def __init__(self):
        self.b = closures._Builder()
        self.boxes: list[closures.Box] = []

    def box(self, x0, x1, y0, y1, z0, z1, cell: str, *, solid: bool = False, top: bool = True) -> None:
        faces = {f: (_uv(cell), MATERIAL) for f in ("front", "back", "left", "right") + (("top",) if top else ())}
        self.b.box(x0, x1, y0, y1, z0, z1, faces)
        if solid:
            self.boxes.append(closures.Box(x0, x1, z0, z1, y0 - COLLIDER_BELOW_M + POST_SINK_M, y1))

    def tube(self, a, b, cell: str, radius: float) -> None:
        self.b.tube(a, b, _uv(cell)[:1], MATERIAL, radius=radius)

    def meshes(self, name: str) -> tuple[list[Mesh], list[Mesh]]:
        vis = []
        if MATERIAL in self.b.parts:
            pos, nrm, uv, tri = self.b.parts[MATERIAL]
            vis.append(closures._mesh(f"{PREFIX}_{name}", MATERIAL, np.array(pos), np.array(nrm), np.array(uv),
                                      np.array(tri, dtype=np.int64)))
        col = []
        if self.boxes:  # invisible boxes, solid by the mesh's name (WALL), on the gates' own material
            b = closures._Builder()
            faces = {f: (_uv("pit"), MATERIAL) for f in ("front", "back", "left", "right", "top")}
            for k in self.boxes:
                b.box(k.x0, k.x1, k.y0, k.y1, k.z0, k.z1, faces)
            pos, nrm, uv, tri = b.parts[MATERIAL]
            col.append(closures._mesh(f"1WALL_{PREFIX}_{name}", MATERIAL, np.array(pos), np.array(nrm), np.array(uv),
                                      np.array(tri, dtype=np.int64), renderable=False))
        return vis, col


def _post(p: _Parts, x: float, g: float, *, solid: bool = True) -> None:
    h = POST_W / 2
    p.box(x - h, x + h, g - POST_SINK_M, g + POST_TOP_M, -h, h, "timber", solid=solid)


def _fence(p: _Parts, x0: float, side: float, ground: Ground) -> None:
    """Wire off a post at x0, away from the road (`side` -1 left, +1 right): star pickets and three wires."""
    xs = x0 + side * np.arange(FENCE_POST_EVERY_M, FENCE_M + 1e-6, FENCE_POST_EVERY_M)
    gs = ground(xs, np.zeros(len(xs)))
    g0 = float(ground(np.array([x0]), np.zeros(1))[0])
    h = FENCE_POST_W / 2
    for x, g in zip(xs, gs):
        p.box(x - h, x + h, g - 0.3, g + FENCE_POST_TOP_M, -h, h, "wire")
    # The wires follow the ground between the pickets, a metre at a time, rather than running straight over a bank.
    wx = x0 + side * np.linspace(0.0, FENCE_M, int(round(FENCE_M / WIRE_STEP_M)) + 1)
    wg = ground(wx, np.zeros(len(wx)))
    wg[0] = g0
    for a in range(len(wx) - 1):
        for w in FENCE_WIRES:
            p.tube((wx[a], wg[a] + w, 0.0), (wx[a + 1], wg[a + 1] + w, 0.0), "wire", WIRE_R)


def _leaf(p: _Parts, hinge_x: float, g: float, direction: tuple[float, float], length: float) -> None:
    """A tube frame from the hinge post along `direction` (local x, z): rails, stiles and a brace."""
    ux, uz = direction
    x0, z0 = hinge_x + ux * LEAF_GAP_M, uz * LEAF_GAP_M
    x1, z1 = x0 + ux * length, z0 + uz * length
    r = LEAF_R
    for y in LEAF_RAILS:
        p.tube((x0, g + y, z0), (x1, g + y, z1), "galvanised", r)
    for x, z in ((x0, z0), (x1, z1)):
        p.tube((x, g + LEAF_H[0] - 0.05, z), (x, g + LEAF_H[1] + 0.03, z), "galvanised", r)
    p.tube((x0, g + LEAF_H[0], z0), (x1, g + LEAF_H[1], z1), "galvanised", r)


def gate_parts(kind: str, half_l: float, half_r: float, ground: Ground, node: int | str) -> _Parts:
    """One gate or cattle grid in its local frame: x right of the road, z along it, y up from the road's middle."""
    p = _Parts()
    xl, xr = -(half_l + POST_OUT_M), half_r + POST_OUT_M
    gl, gr = (float(v) for v in ground(np.array([xl, xr]), np.zeros(2)))
    _post(p, xl, gl)
    _post(p, xr, gr)
    _fence(p, xl, -1.0, ground)
    _fence(p, xr, 1.0, ground)
    seed = _seed(node)
    if kind == "gate":
        span = xr - xl - 2 * LEAF_GAP_M
        along = 1.0 if seed & 1 else -1.0  # swung ahead or back, as it was left
        a = math.radians(OPEN_DEG)
        if span > LEAF_MAX_M:  # two leaves, one on each post
            for hx, g, inward in ((xl, gl, 1.0), (xr, gr, -1.0)):
                _leaf(p, hx, g, (inward * math.cos(a), along * math.sin(a)), span / 2 - 0.05)
        else:
            left = bool(seed & 2)
            hx, g, inward = (xl, gl, 1.0) if left else (xr, gr, -1.0)
            _leaf(p, hx, g, (inward * math.cos(a), along * math.sin(a)), span)
    else:  # cattle grid: the pit, then the rails across the road
        xs = np.arange(-half_l, half_r + 1e-6, GRID_STEP_M)
        if xs[-1] < half_r - 1e-6:
            xs = np.append(xs, half_r)
        zs = np.array([-GRID_LENGTH_M / 2, GRID_LENGTH_M / 2])
        hz = ground(np.repeat(xs, 2), np.tile(zs, len(xs))).reshape(len(xs), 2)
        for i in range(len(xs) - 1):
            corners = [(xs[i], hz[i, 0] + GRID_PIT_M, zs[0]), (xs[i + 1], hz[i + 1, 0] + GRID_PIT_M, zs[0]),
                       (xs[i + 1], hz[i + 1, 1] + GRID_PIT_M, zs[1]), (xs[i], hz[i, 1] + GRID_PIT_M, zs[1])]
            p.b.quad(corners, (0.0, 1.0, 0.0), _uv("pit"), MATERIAL)
        n = int(GRID_LENGTH_M / GRID_RAIL_EVERY_M)
        hw = GRID_RAIL_W / 2
        for z in (np.arange(n) - (n - 1) / 2) * GRID_RAIL_EVERY_M:
            hs = ground(xs, np.full(len(xs), z))
            for i in range(len(xs) - 1):
                y0 = float(min(hs[i], hs[i + 1])) + GRID_PIT_M
                y1 = float(max(hs[i], hs[i + 1])) + GRID_PROUD_M
                p.box(xs[i], xs[i + 1], y0, y1, z - hw, z + hw, "galvanised")
    return p


@dataclass
class Placement:
    meshes: list[Mesh]
    records: list[dict]
    stats: dict

    @property
    def materials(self) -> dict[str, Material]:
        return materials() if self.meshes else {}

    @property
    def textures(self) -> dict[str, Image.Image]:
        return {TEXTURE: atlas()} if self.meshes else {}


def place(found: dict, c: dict, sec: dict, frame: LocalFrame, top, *,
          blocked: np.ndarray | None = None) -> Placement:
    """The gates and cattle grids of gates.json (`found`) on the centreline as built (`c`: s, xy, heading; `sec`: the
    road's half widths), standing on the ground as built (`top`, `stub_closures.TopSurface`). `blocked` marks the
    stations where nothing may stand (a bridge, a tunnel, a side road's mouth)."""
    s, xy, hd = np.asarray(c["s"], float), np.asarray(c["xy"], float), np.asarray(c["heading"], float)
    gates = found.get("gates", [])
    at = stations(gates, s, xy, found.get("length_m") or float(s[-1]))
    meshes, records, last = [], [], -1e9
    for k, (g, st) in enumerate(zip(gates, at)):
        rec = {**_ident(g), "kind": g["kind"], "at_m": g["at_m"]}
        if not np.isfinite(st):
            records.append(rec | {"left_out": "off_the_centreline"})
            continue
        i = int(np.argmin(np.abs(s - st)))
        rec["s"] = round(float(s[i]), 1)
        if s[i] - s[0] < END_CLEAR_M or s[-1] - s[i] < END_CLEAR_M:
            records.append(rec | {"left_out": "near_an_end"})
            continue
        near = np.abs(s - s[i]) <= MERGE_M
        if blocked is not None and blocked[near].any():
            records.append(rec | {"left_out": "on_a_bridge_in_a_tunnel_or_a_mouth"})
            continue
        if s[i] - last < MERGE_M:
            records.append(rec | {"left_out": "mapped_twice"})
            continue
        last = float(s[i])
        e, n, h0, heading = float(xy[i, 0]), float(xy[i, 1]), float(c["z"][i]), float(hd[i])
        rx, ry = math.sin(heading), -math.cos(heading)
        fx, fy = math.cos(heading), math.sin(heading)

        def ground(x, z, e=e, n=n, h0=h0, rx=rx, ry=ry, fx=fx, fy=fy):
            x, z = np.asarray(x, float), np.asarray(z, float)
            hh = top(e + x * rx + z * fx, n + x * ry + z * fy)
            return np.where(np.isfinite(hh), hh, h0) - h0

        parts = gate_parts(g["kind"], float(sec["half_left"][i]), float(sec["half_right"][i]), ground,
                           g["node"] if "node" in g else g["record"])
        vis, col = parts.meshes(f"{k:03d}")
        pose = (e, n, h0, heading)
        meshes += [closures._to_ac(m, 0.0, pose, frame, m.name) for m in vis + col]
        records.append(rec | {"e": round(e, 2), "n": round(n, 2)})
    merged = closures.merge(meshes, prefix=PREFIX) if meshes else []
    kinds = [r["kind"] for r in records if "left_out" not in r]
    stats = {"gates": kinds.count("gate"), "cattle_grids": kinds.count("cattle_grid"),
             "left_out": sum("left_out" in r for r in records),
             "vertices": int(sum(len(m.positions) for m in merged if m.renderable))}
    return Placement(merged, records, stats)


def _strip(rows: np.ndarray, xy, hd, sec) -> shapely.Geometry:
    """The road from one of the stations `rows` to the last, as a polygon."""
    right = np.column_stack([np.sin(hd[rows]), -np.cos(hd[rows])])
    return shapely.union_all([shapely.MultiPoint(np.vstack([
        xy[rows[i:i + 2]] - right[i:i + 2] * np.asarray(sec["half_left"], float)[rows[i:i + 2], None],
        xy[rows[i:i + 2]] + right[i:i + 2] * np.asarray(sec["half_right"], float)[rows[i:i + 2], None],
    ])).convex_hull for i in range(len(rows) - 1)])


def _water(f: dict, c: dict, sec: dict) -> tuple[shapely.Geometry, Callable] | None:
    """A ford's water (the module's notes): the road under it, as a polygon, and its height at points (n, 2) `d` metres
    from that road over ground `g`; below the ground there's none. None for a ford left out."""
    if "level" not in f or "left_out" in f:
        return None
    s, xy, z, hd = (np.asarray(c[k], float) for k in ("s", "xy", "z", "heading"))
    a, b = float(f["from_s"]), float(f["to_s"])
    reach = RUN_HALF_M + RUN_WANDER_M
    rows = np.flatnonzero((s >= a - reach - 1.0) & (s <= b + reach + 1.0))
    if len(rows) < 2:
        return None
    around = (s >= a - 3 * WATER_OUT_M) & (s <= b + 3 * WATER_OUT_M)
    line = shapely.LineString(xy[around])
    s0 = float(s[around][0])
    mid = int(np.argmin(np.abs(s - (a + b) / 2)))
    across = np.array([-np.sin(hd[mid]), np.cos(hd[mid])])
    edge = {k: z - np.asarray(sec[f"half_{n}"], float) * np.asarray(sec.get(f"slope_{n}", 0.0), float)
            for k, n in (("L", "left"), ("R", "right"))}
    level = float(f["level"]) if z[mid] < float(f["level"]) else math.inf

    def height(pts: np.ndarray, d: np.ndarray, g: np.ndarray) -> np.ndarray:
        at = s0 + shapely.line_locate_point(line, shapely.points(pts))
        beyond = np.maximum(np.maximum(a - at, at - b), 0.0)
        q = (pts - xy[mid]) @ across
        half = RUN_HALF_M + RUN_WANDER_M * (0.65 * np.sin(1.1 * q + 0.7) + 0.35 * np.sin(2.7 * q + 2.0))
        out = np.maximum(d - WATER_FLAT_M, 0.0) / (WATER_END_M - WATER_FLAT_M)
        depth = np.maximum(RUN_DEPTH_M * (1.0 - (beyond / half) ** 2 - out ** 2), -WATER_SINK_M)
        # Off the road it's never higher than at the road's edge there: level to the foot of a bank, not up it.
        side = np.where(q > 0, np.interp(at, s, edge["L"]), np.interp(at, s, edge["R"]))
        return np.minimum(np.where(d > 0, np.minimum(g, side), g) + depth, level)

    return _strip(rows, xy, hd, sec), height


def in_water(fords: Sequence[dict], c: dict, sec: dict, pts: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """Which points (region easting and northing, on ground at heights `ground`) stand in a ford's water as
    `water_meshes` draws it: the scenery stage plants no tree there."""
    pts, ground = np.asarray(pts, float).reshape(-1, 2), np.asarray(ground, float)
    out = np.zeros(len(pts), bool)
    for f in fords:
        found = _water(f, c, sec)
        if found is None or not len(pts):
            continue
        road, height = found
        d = shapely.distance(road, shapely.points(pts))
        near = np.flatnonzero(d < WATER_OUT_M)
        if len(near):
            out[near] |= height(pts[near], d[near], ground[near]) > ground[near]
    return out


def runs_dry(ford: dict, look: grass.Look, sealed: bool) -> bool:
    """Whether a ford's bed (one of gates.json's `fords`) is dry most of the year: OSM says so; or it's in arid country,
    where rivers run a few days a year (every one of the 70 fords mapped round Alice Springs); or it's on a `sealed` road
    where the grass is straw, which is a floodway. A track's ford in the tropics keeps its water: the bigger rivers there
    run all through the dry season (the Pentecost's on the Gibb River Road)."""
    if any(str(ford.get(t) or "no").strip().lower() not in ("no", "") for t in COMES_AND_GOES):
        return True
    return look.key == grass.ARID.key or (sealed and look.key in (grass.SAVANNA_LOOK.key, grass.TEMPERATE_DRY.key))


def _folds(ground: Callable, gx: np.ndarray, gy: np.ndarray, g: np.ndarray) -> np.ndarray:
    """How far the ground stands above a sheet laid straight between a grid's points (`gx`, `gy`, at heights `g`), at
    each of them: the most at the middle of any of the triangles' edges that meet there. The ground's own folds don't
    lie on the grid, and pieces of it stood through the water (in game, 27 Dec 2026)."""
    out = np.zeros(g.shape)
    ny, nx = g.shape
    here = np.isfinite(g)
    for dj, di in ((0, 1), (1, 0), (1, 1)):  # the triangles' edges: along, up, and the squares' diagonal
        lo, hi = (slice(0, ny - dj), slice(0, nx - di)), (slice(dj, ny), slice(di, nx))
        both = here[lo] & here[hi]
        j, i = np.nonzero(both)
        mid = np.asarray(ground(gx[i] + di * (gx[1] - gx[0]) / 2, gy[j] + dj * (gy[1] - gy[0]) / 2), float)
        over = np.zeros(both.shape)
        over[j, i] = np.nan_to_num(np.clip(mid - (g[lo][j, i] + g[hi][j, i]) / 2, 0.0, RUN_DEPTH_M))
        np.maximum(out[lo], over, out=out[lo])
        np.maximum(out[hi], over, out=out[hi])
    return out


def water_meshes(fords: Sequence[dict], c: dict, sec: dict, frame: LocalFrame,
                 ground: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> list[Mesh]:
    """The water at each ford (fords.json's records with a `level`), facing up, over the ground as built (`ground`,
    region easting and northing to height, NaN where unknown), as `_water` has it. It runs out to where the ground comes
    up through it, or it goes down through the ground, by WATER_OUT_M, so it never ends in a cut edge. Only water joined
    to the road's is drawn: another hollow nearby stays dry."""
    step = WATER_GRID_M
    out = []
    for k, f in enumerate(fords):
        found = _water(f, c, sec)
        if found is None:
            continue
        road, height = found  # distances are measured from the road
        x0, y0, x1, y1 = road.bounds
        nx, ny = (int(math.ceil((hi - lo) / step + 2 * WATER_OUT_M / step)) + 3 for lo, hi in ((x0, x1), (y0, y1)))
        gx = x0 - WATER_OUT_M - step + step * np.arange(nx)
        gy = y0 - WATER_OUT_M - step + step * np.arange(ny)
        ee, nn = np.meshgrid(gx, gy)
        d = shapely.distance(road, shapely.points(ee, nn))
        near = d <= WATER_OUT_M + 2 * step
        g = np.full(ee.shape, np.nan)
        g[near] = np.asarray(ground(ee[near], nn[near]), float)
        known = np.isfinite(g)
        h = np.full(ee.shape, float(f["level"]))
        h[known] = height(np.column_stack([ee[known], nn[known]]), d[known], g[known])
        wet = known & (h > g)
        lifted = height(np.column_stack([ee[wet], nn[wet]]), d[wet], (g + _folds(ground, gx, gy, g))[wet])
        h[wet] = np.maximum(h[wet], lifted)
        labels, _ = ndimage.label(wet)
        joined = np.unique(labels[wet & (d <= 0)])
        wet &= np.isin(labels, joined[joined > 0])
        # Each grid square with a wet corner, so its dry corners lie under the bank and the ground draws the shore.
        sq = (wet[:-1, :-1] | wet[:-1, 1:] | wet[1:, :-1] | wet[1:, 1:]) & (
            known[:-1, :-1] & known[:-1, 1:] & known[1:, :-1] & known[1:, 1:])
        if not sq.any():
            continue
        j, i = np.nonzero(sq)
        a = j * nx + i
        quads = np.column_stack([a, a + 1, a + nx + 1, a + nx])
        used, inv = np.unique(quads, return_inverse=True)
        quads = inv.reshape(quads.shape)
        pos = frame.to_ac(ee.ravel()[used], nn.ravel()[used], h.ravel()[used])
        tri = mesh_core.orient_up(pos, np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]))
        dn, de = np.gradient(h, step)
        up = np.column_stack([-de.ravel()[used], -dn.ravel()[used], np.ones(len(used))])
        up /= np.linalg.norm(up, axis=1, keepdims=True)
        nrm = frame.to_ac(up[:, 0] + frame.e0, up[:, 1] + frame.n0, up[:, 2] + frame.h0)
        # v is the depth, kept off the texture's ends, where it would wrap round from the deepest to the shore.
        deep = np.clip((h - g).ravel()[used] / WATER_TEXTURE_DEPTH_M, 0.01, 0.98)
        uv = np.column_stack([(ee.ravel()[used] - x0 + 0.6 * (nn.ravel()[used] - y0)) / WATER_TILE_M, deep])
        out.append(Mesh(f"{FORD_PREFIX}_{k}", WATER_MATERIAL, pos.astype(np.float32), nrm.astype(np.float32),
                        uv.astype(np.float32), tri.astype(np.int64)))
    return out


def water_materials() -> dict[str, Material]:
    return {WATER_MATERIAL: Material(WATER_MATERIAL, WATER_TEXTURE, kind="alpha_blend",
                                     properties=dict(WATER_PROPERTIES))}
