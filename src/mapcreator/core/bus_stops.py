"""Bus stops where OpenStreetMap maps them: the stop's post and sign, and a shelter or a bench where it's tagged.

**Which stops** (`find`, the route stage; `01_route/bus_stops.json`): a `highway=bus_stop` node beside the route, no
more than REACH_M from its line and nearer to it than to any other road, so a side street's or the other
carriageway's stop isn't this road's. Left out, with the reason: one mapped on the road's own line (which side it's on
isn't said), one within END_CLEAR_M of the route's ends, and one on the right of a one-way road (a bus's doors are on
its left).

**Where they stand** (`plan`, the section stage; `03_section/bus_stops.json`): along the road, where the stop is mapped.
Across it, where the road as built leaves room, because our road and footpath are rarely as wide as the real ones to
the decimetre:
- The post stands where every sign's post does (`signals._Road.place`): `kerbs.POST_BEHIND_M` behind the kerb face, or
  POST_OFFSET_M beyond the edge of a road with no kerb. In a mouth, or beside another post, it moves along by at most
  POST_SHIFT_M, or isn't put up.
- **A shelter only where the stop is tagged `shelter=yes`, a bench alone only at `bench=yes`.** How far each stands from
  the post and the kerb isn't mapped, so that's an estimate, and ATTRIBUTION.txt says so (`ATTRIBUTION_NOTE`):
  SHELTER_GAP_M back from the post, away from where the bus's front door stops, its back to the footpath's back edge
  but never more than FRONT_MAX_M from the kerb face to its front; on a footpath too narrow for it, on the ground
  behind. It keeps BUILDING_CLEAR_M from every building, or moves further back by at most SHELTER_SHIFT_M, or isn't
  built. The mesh stage (`build`) leaves out one in a mouth, on a guard rail's line, against another post or on ground
  that falls more than MAX_FALL_M across it. The scenery stage keeps trees and power poles off `zone`.

**What's drawn** (`build`, the mesh stage): sizes from the Tasmanian Department of State Growth's standard drawings for
bus stop shelters (SD-087-020 to -032): about 3.5 m by 1.5 m, 75 mm square posts, a roof at 10 degrees, perforated metal
walls, a grey finish, a slatted bench. Our own model, not a copy of the drawings, and one shape everywhere: which real
shelters differ isn't mapped. The walls are drawn solid. The sign is our own plain one, a bus over BUS STOP, or the bus alone
where they speak another language (`RoadRules.bus_words`): no operator's livery or name. The post and the shelter's walls are
solid (`1WALL_BUSSTOP_k`); the open front isn't.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image, ImageDraw

from mapcreator.core import kerbs as kerbs_core
from mapcreator.core import furniture, lettering, signals, signs
from mapcreator.core.centreline import cumulative
from mapcreator.core.scene import LocalFrame, Material, Mesh

FORMAT_VERSION = 1

# -- finding them (route stage) ---------------------------------------------------------------------------------------
REACH_M = 20.0  # from the route's line: half a wide road and its footpath
ON_ROAD_M = 1.0  # a stop this near a road's line is mapped on the road, not beside it
OTHER_ROAD_M = 0.5  # nearer another road than the route by this much: that road's stop
END_CLEAR_M = signals.END_CLEAR_M

# -- placing them (section stage) -------------------------------------------------------------------------------------
POST_OFFSET_M = signs.SIGN_OFFSET_M
POST_SHIFT_M = 10.0
POST_CLEAR_M = 1.0  # between the stop's post and any other
LENGTH_M, DEPTH_M = 3.5, 1.5  # a shelter for three, the common one of the drawings
SHELTER_GAP_M = 1.5  # along the road, from the post to the shelter's near end
SHELTER_SHIFT_M = 6.0
FRONT_MIN_M = 0.6  # a shelter's front, behind the kerb face (as posts are)
FRONT_MAX_M = 2.0
BACK_GAP_M = 0.1  # between its back and the footpath's back edge
VERGE_FRONT_M = 2.5  # its front beyond the edge of a road with no kerb: past the 2 m verge and its guide posts
BUILDING_CLEAR_M = 0.3
CLEAR_M = 0.5  # round a shelter, to any post
TREE_CLEAR_M = 1.0  # round a shelter and a post, to any trunk or pole
MAX_FALL_M = 0.45

# -- drawing them (mesh stage) ----------------------------------------------------------------------------------------
COLUMN_M = 0.075
FRONT_H_M = 2.45
ROOF_FALL = math.tan(math.radians(10))
EAVES_M = 0.1  # the roof beyond the columns
ROOF_T_M = 0.08
PANEL_Z = (0.15, 2.0)  # the walls' lower and upper edges
WALL_T_M = 0.1  # their colliders
WALL_TOP_M = 2.0
SLAB_M = 0.02  # the slab's top above the highest ground under it
SLAB_BELOW_M = 0.3
SEAT_M = (2.6, 0.4, 0.45, 0.06)  # the bench: length, depth, height of its seat, thickness
BLADE_M = (0.36, 0.48)
BLADE_BOTTOM_M = 2.1
POST_D = 0.06

MATERIAL = "bus_stop"
RETRO_MATERIAL = "bus_stop_retro"
TEXTURE = "bus_stop"
MESH_PREFIX = "BUSSTOP"  # BUSSTOP_k; the colliders 1WALL_BUSSTOP_k
_MATT = {"ksAmbient": 0.4, "ksDiffuse": 0.6, "ksSpecular": 0.0, "ksSpecularEXP": 10.0}
NIGHT_DIFFUSE = {MATERIAL: 0.35, RETRO_MATERIAL: furniture.SIGN_FACE_NIGHT}  # the first as the closures' plain grey
ATTRIBUTION_NOTE = (
    "Bus stops stand where OpenStreetMap maps them, with a shelter or bench where it says there is one. How far a "
    "shelter or bench stands from its stop and the kerb, and its shape and size, are estimates.")


# =====================================================================================================================
# Finding them
# =====================================================================================================================

def find(g, route_xy: np.ndarray, stops: Sequence[dict], *, to_lonlat=None) -> dict:
    """The bus stops beside the route (module docstring), from the graph it was routed on (`osm_graph.RoadGraph`), its
    line and the mapped stops (each `{"id", "xy", "tags"}`, xy in the graph's CRS). Returns `{"version", "rule",
    "stops", "skipped"}` for `bus_stops.json` (docs/ac-format.md)."""
    route_xy = np.asarray(route_xy, float)
    out = {"version": FORMAT_VERSION, "rule": {"reach_m": REACH_M, "end_clear_m": END_CLEAR_M}, "stops": [],
           "skipped": []}
    if len(route_xy) < 2 or not stops:
        return out
    s = cumulative(route_xy)
    length = float(s[-1])
    ra, rab = route_xy[:-1], np.diff(route_xy, axis=0)
    xy = np.asarray(g.xy, float)
    ga = xy[g.seg_a]
    gab = xy[g.seg_b] - ga

    def nearest(p, a, ab):
        t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
        d = np.hypot(*(a + ab * t[:, None] - p).T)
        k = int(np.argmin(d))
        return k, float(t[k]), float(d[k])

    for stop in sorted(stops, key=lambda m: int(m["id"])):
        p = np.asarray(stop["xy"], float)
        k, t, d = nearest(p, ra, rab)
        if d > REACH_M:
            continue

        def skip(reason, stop=stop):
            out["skipped"].append({"node": int(stop["id"]), "reason": reason})

        at = float(s[k] + t * (s[k + 1] - s[k]))
        left = float(rab[k][0] * (p - ra[k])[1] - rab[k][1] * (p - ra[k])[0]) > 0
        j, _, d_any = nearest(p, ga, gab)
        if d_any < d - OTHER_ROAD_M:
            skip("beside_another_road")
        elif d < ON_ROAD_M:
            skip("on_the_road")
        elif at < END_CLEAR_M or length - at < END_CLEAR_M:
            skip("route_end")
        elif not left and bool(g.seg_fwd[j]) != bool(g.seg_rev[j]):
            skip("right_of_a_one_way_road")
        else:
            tags = stop.get("tags") or {}
            rec = {"node": int(stop["id"]), "at_m": round(at, 2), "side": "L" if left else "R", "d_m": round(d, 2),
                   "xy": [round(float(v), 2) for v in p], "shelter": tags.get("shelter") == "yes",
                   "bench": tags.get("bench") == "yes"}
            if to_lonlat is not None:
                lon, lat = to_lonlat.transform(*rec["xy"])
                rec["lonlat"] = [round(float(lon), 7), round(float(lat), 7)]
            rec |= {key: tags[key] for key in ("name", "ref") if tags.get(key)}
            out["stops"].append(rec)
    out["stops"].sort(key=lambda r: (r["at_m"], r["node"]))
    return out


# =====================================================================================================================
# Placing them
# =====================================================================================================================

def front_m(road: signals._Road, side: str, i: int) -> tuple[float, bool]:
    """How far beyond the road's edge a shelter's front stands at station i, and whether it's on a footpath."""
    kerbs = road.kerbs
    if kerbs is None or kerbs.k[side][i] <= 0.5:
        return VERGE_FRONT_M, False
    path = float(kerbs.path[side][i])  # from the kerb face to the footpath's back edge
    front = path - BACK_GAP_M - DEPTH_M
    if front >= FRONT_MIN_M:
        return kerbs_core.CHANNEL_M + min(front, FRONT_MAX_M), True
    return kerbs_core.CHANNEL_M + path + BACK_GAP_M, False


def _axes(road: signals._Road, side: str, i: int) -> tuple[np.ndarray, np.ndarray]:
    """Along the road the way the near side's traffic drives, and out from the road, at station i."""
    sign = 1.0 if side == "L" else -1.0
    return road.tangent(i) * sign, road.left(i) * sign


def rectangle(road: signals._Road, side: str, i: int, front: float) -> np.ndarray:
    """A shelter's plan, LENGTH_M along the road centred on station i and DEPTH_M out from `front`: its corners, the
    front two first, in the order traffic beside it passes them, then the back two the other way."""
    along, out = _axes(road, side, i)
    mid = road.xy[i] + out * (road.half[side][i] + front)
    a = along * LENGTH_M / 2
    return np.array([mid - a, mid + a, mid + a + out * DEPTH_M, mid - a + out * DEPTH_M])


def plan(found: dict, road: signals._Road, buildings: Sequence = (), *, station_of: Callable | None = None) -> dict:
    """Where each stop's post, and its shelter or bench, may stand (module docstring): `found`'s stops with their
    `station_m` on the centreline and, for a shelter or bench, `spots`: the stations it may stand at, the nearest the
    post first, each with its `front_m`; none where a building is in the way. `buildings`: footprints, region CRS."""
    s = road.s
    near = shapely.STRtree(list(buildings)) if len(buildings) else None
    stops = []
    for rec in found.get("stops") or []:
        st = station_of(rec) if station_of is not None else float(rec["at_m"])
        side = rec["side"]
        rec = {**rec, "station_m": round(float(st), 2)}
        if rec["shelter"] or rec["bench"]:
            back = -1.0 if side == "L" else 1.0  # away from the way its traffic drives
            spots = []
            for shift in np.arange(0.0, SHELTER_SHIFT_M + 1e-9, 1.0):
                at = st + back * (SHELTER_GAP_M + LENGTH_M / 2 + shift)
                if not s[0] <= at <= s[-1]:
                    break
                i = road.index(at)
                front, on_path = front_m(road, side, i)
                box = shapely.Polygon(rectangle(road, side, i, front)).buffer(BUILDING_CLEAR_M, join_style="mitre")
                if near is None or not len(near.query(box, predicate="intersects")):
                    spots.append({"station_m": round(float(s[i]), 2), "front_m": round(front, 3), "on_path": on_path})
            rec["spots"] = spots
        stops.append(rec)
    return {"version": FORMAT_VERSION, "stops": stops}


def zone(planned: dict | None, road: signals._Road):
    """Where no tree or pole stands: TREE_CLEAR_M round every place a shelter or bench may stand, and round each post
    where it's due. None with no stops."""
    parts = []
    for rec in (planned or {}).get("stops") or []:
        parts.append(shapely.Point(_post_xy(road, rec["side"], road.index(rec["station_m"]))).buffer(TREE_CLEAR_M))
        parts += [shapely.Polygon(rectangle(road, rec["side"], road.index(sp["station_m"]), sp["front_m"]))
                  .buffer(TREE_CLEAR_M) for sp in rec.get("spots") or []]
    return shapely.unary_union(parts) if parts else None


def drawn_zone(records: Sequence[dict], road: signals._Road, clear_m: float):
    """The ground `clear_m` round each shelter and bench as drawn (`Built.records`), or None with none."""
    spots = [(r["side"], r[k]) for r in records for k in ("shelter", "bench") if isinstance(r.get(k), dict)]
    return shapely.unary_union([shapely.Polygon(rectangle(road, side, road.index(sp["station_m"]), sp["front_m"]))
                                .buffer(clear_m) for side, sp in spots]) if spots else None


def _post_xy(road: signals._Road, side: str, i: int) -> np.ndarray:
    """Where the stop's post stands at station i, as `signals._Road.place` puts it (which also records it as drawn)."""
    kerbed = road.kerbs.offset(side, i, kerbs_core.POST_BEHIND_M) if road.kerbs is not None else None
    beyond = road.verge(i, side, POST_OFFSET_M) if kerbed is None else kerbed
    return road.xy[i] + _axes(road, side, i)[1] * (road.half[side][i] + beyond)


# =====================================================================================================================
# Drawing them
# =====================================================================================================================

ATLAS_PX = 256
SCALE = 4
CELLS = {"galv": (0, 0, 32, 32), "back": (32, 0, 32, 32), "frame": (64, 0, 32, 32), "slab": (96, 0, 64, 64),
         "slat": (160, 0, 64, 32), "wall": (0, 64, 128, 96), "roof": (0, 160, 128, 64), "blade": (160, 64, 96, 128)}
GREY = (109, 114, 116)  # a mid grey steel finish
NAVY = (22, 52, 104)
WHITE = (246, 246, 242)
WORDS = ("BUS", "STOP")


def atlas(words: Sequence[str] = WORDS) -> signals.Atlas:
    """The stops' one texture, drawn SCALE times larger and reduced: our own faces and finishes. `words`: under the sign's
    bus, a line each; none where they speak another language, and the bus has the whole sign."""
    big = Image.new("RGB", (ATLAS_PX * SCALE, ATLAS_PX * SCALE), GREY)
    d = ImageDraw.Draw(big)
    cells = {name: ((x + 0.5) / ATLAS_PX, (y + 0.5) / ATLAS_PX, (x + w - 0.5) / ATLAS_PX, (y + h - 0.5) / ATLAS_PX)
             for name, (x, y, w, h) in CELLS.items()}

    def box(name):
        x, y, w, h = CELLS[name]
        return x * SCALE, y * SCALE, (x + w) * SCALE, (y + h) * SCALE

    for name, colour in (("galv", (156, 160, 158)), ("back", (148, 150, 148)), ("frame", GREY),
                         ("slab", (150, 147, 140))):
        x0, y0, x1, y1 = box(name)
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=colour)
    # The bench: three slats along it, dark gaps between.
    x0, y0, x1, y1 = box("slat")
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(40, 40, 38))
    h = (y1 - y0) / 3
    for k in range(3):
        d.rectangle([x0, y0 + k * h + 0.1 * h, x1 - 1, y0 + (k + 1) * h - 0.1 * h], fill=(142, 108, 74))
    # A wall: a frame round perforated metal, which from a car reads as a darker sheet with a fine grain.
    x0, y0, x1, y1 = box("wall")
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(92, 97, 99))
    for y in range(y0, y1, 2 * SCALE):
        for x in range(x0 + (y // (2 * SCALE) % 2) * SCALE, x1, 2 * SCALE):
            d.rectangle([x, y, x + SCALE - 1, y + SCALE - 1], fill=(66, 70, 72))
    d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=GREY, width=3 * SCALE)
    # The roof: corrugations running down its fall.
    x0, y0, x1, y1 = box("roof")
    for x in range(x0, x1):
        shade = 1.0 + 0.13 * math.sin(2 * math.pi * (x - x0) / (4 * SCALE))
        d.line([(x, y0), (x, y1 - 1)], fill=tuple(int(v * shade) for v in GREY))
    # The sign: a bus, white on blue, over BUS STOP.
    x0, y0, x1, y1 = box("blade")
    w, h = x1 - x0, y1 - y0
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=WHITE)
    d.rectangle([x0 + 0.03 * w, y0 + 0.02 * h, x1 - 0.03 * w, y0 + (0.64 if words else 0.98) * h], fill=NAVY)

    def at(px, py):
        return x0 + px * w, y0 + (py if words else py + 0.17) * h

    d.rounded_rectangle([*at(0.14, 0.16), *at(0.86, 0.46)], radius=0.05 * w, fill=WHITE)
    for k in range(4):
        d.rectangle([*at(0.19 + 0.165 * k, 0.21), *at(0.315 + 0.165 * k, 0.31)], fill=NAVY)
    for px in (0.30, 0.70):
        cx, cy = at(px, 0.47)
        r = 0.075 * w
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=WHITE, outline=NAVY, width=2 * SCALE)
    for text, top in zip(words, (0.67, 0.83)):
        px0, py0 = at(0.16, top)
        px1, py1 = at(0.84, top + 0.13)
        f = lettering.fit(d, text, px1 - px0, py1 - py0)
        bx0, by0, bx1, by1 = d.textbbox((0, 0), text, font=f)
        d.text(((px0 + px1) / 2 - (bx0 + bx1) / 2, (py0 + py1) / 2 - (by0 + by1) / 2), text, fill=NAVY, font=f)
    return signals.Atlas(big.resize((ATLAS_PX, ATLAS_PX), Image.Resampling.LANCZOS), cells, {})


def materials() -> dict[str, Material]:
    return {name: Material(name, TEXTURE, properties=_MATT, night_diffuse=NIGHT_DIFFUSE[name])
            for name in (MATERIAL, RETRO_MATERIAL)}


@dataclass
class Built:
    meshes: list[Mesh]
    atlas: signals.Atlas | None
    stats: dict
    records: list = field(default_factory=list)  # each stop as drawn (`04_mesh/bus_stops.json`)


def build(planned: dict | None, road: signals._Road, frame: LocalFrame, *, blocked: dict | None = None,
          no_shelter: dict | None = None, posts: Sequence[tuple[float, float]] = (),
          height: Callable | None = None, words: Sequence[str] = WORDS) -> Built:
    """The stops of `planned` (`plan`) as meshes in AC axes. `blocked`: per side, the stations nothing stands at (the
    mouths); `no_shelter`: per side, those a shelter doesn't besides (a guard rail's); `posts`: what's standing already,
    (e, n) each; `height(e, n)`: the ground, NaN where there's none; `words`: as `atlas`."""
    stats = {"stops": 0, "shelters": 0, "benches": 0, "left_out": {}}
    stops = (planned or {}).get("stops") or []
    if not stops:
        return Built([], None, stats)
    tex = atlas(words)
    b = signals._Builder(tex, (MATERIAL, RETRO_MATERIAL))
    records: list = []
    standing = [tuple(map(float, p[:2])) for p in posts]
    s = road.s
    free = {k: np.ones(len(s), bool) if blocked is None else ~np.asarray(blocked[k], bool) for k in "LR"}
    roomy = {k: free[k] if no_shelter is None else free[k] & ~np.asarray(no_shelter[k], bool) for k in "LR"}

    def left_out(what, reason):
        key = f"{what}_{reason}"
        stats["left_out"][key] = stats["left_out"].get(key, 0) + 1
        return reason

    def clear(e, n, gap):
        return all(math.hypot(e - x, n - y) >= gap for x, y in standing)

    for rec in stops:
        side, st = rec["side"], rec["station_m"]
        done = {"node": rec["node"], "side": side, "station_m": st}
        records.append(done)
        got = None
        i0 = road.index(st)
        reach = np.flatnonzero(np.abs(s - s[i0]) <= POST_SHIFT_M)
        for i in sorted(reach.tolist(), key=lambda k: (abs(k - i0), k)):
            if free[side][i] and clear(*_post_xy(road, side, i), POST_CLEAR_M):
                got = i
                break
        if got is None:
            done["left_out"] = left_out("stop", "no_clear_place")
            continue
        e, n, h = road.place(got, side, POST_OFFSET_M)
        _post(b, e, n, h, road.tangent(got))
        standing.append((e, n))
        stats["stops"] += 1
        done |= {"e": round(e, 2), "n": round(n, 2), "moved_m": round(abs(float(s[got]) - st), 1)}
        what = "shelter" if rec["shelter"] else "bench" if rec["bench"] else None
        if what is None:
            continue
        reason = "building_in_the_way"
        for spot in rec.get("spots") or []:
            i = road.index(spot["station_m"])
            under = np.abs(s - s[i]) <= LENGTH_M / 2 + CLEAR_M
            if not roomy[side][under].all():
                reason = "no_clear_place"
                continue
            corners = rectangle(road, side, i, spot["front_m"])
            box = shapely.Polygon(corners).buffer(CLEAR_M)
            if any(shapely.contains_xy(box, x, y) for x, y in standing):
                reason = "no_clear_place"
                continue
            pts = np.vstack([corners, corners.mean(axis=0)])
            ground = np.asarray(height(pts[:, 0], pts[:, 1]), float) if height is not None else np.full(5, h)
            if not np.isfinite(ground).all() or float(np.ptp(ground)) > MAX_FALL_M:
                reason = "ground_too_steep"
                continue
            along, out = _axes(road, side, i)
            _shelter(b, corners, along, out, float(ground.min()), float(ground.max()), bench_only=what == "bench")
            standing += [tuple(p) for p in corners]
            stats["shelters" if what == "shelter" else "benches"] += 1
            done[what] = {"station_m": spot["station_m"], "front_m": spot["front_m"], "on_path": spot["on_path"]}
            break
        else:
            done[f"{what}_left_out"] = left_out(what, reason)
    meshes = b.meshes(frame, prefix=MESH_PREFIX)
    return Built(meshes, tex if meshes else None, stats, records)


def _post(b: signals._Builder, e: float, n: float, h: float, tangent: np.ndarray) -> None:
    """The stop's post, and its sign edge on to the road so traffic both ways reads it."""
    w, tall = BLADE_M
    top = BLADE_BOTTOM_M + tall
    b.prism(e, n, h - 0.3, h + top + 0.05, POST_D)
    b.collider(e, n, h - signals.COLLIDER_BELOW_M, h + signals.COLLIDER_TOP_M, signals.COLLIDER_W)
    up = np.array([0.0, 0.0, 1.0])
    for facing in (tangent, -tangent):
        f = np.array([*facing, 0.0])
        c = np.array([e, n, h + BLADE_BOTTOM_M + tall / 2]) + f * (POST_D / 2 + 0.01)
        b.quad(c, signals._right(facing), up, w, tall, f, "blade", RETRO_MATERIAL)


def _shelter(b: signals._Builder, corners: np.ndarray, along, out, low: float, high: float, *,
             bench_only: bool = False) -> None:
    """A shelter (or a bench alone, at its back) on a slab over `corners` (`rectangle`), the ground under it between
    `low` and `high`."""
    a, o = np.array([*along, 0.0]), np.array([*out, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    floor = high + SLAB_M
    mid = np.array([*corners.mean(axis=0), floor])

    def at(x, y, z):  # along, out from the middle, above the floor
        return mid + a * x + o * y + up * z

    half_l, half_d = LENGTH_M / 2, DEPTH_M / 2
    seat_l, seat_d, seat_h, seat_t = SEAT_M
    seat_y = half_d - COLUMN_M - 0.12 - seat_d / 2
    if not bench_only:
        thick = floor - (low - SLAB_BELOW_M)
        _box(b, at(0, 0, -thick / 2), a, o, LENGTH_M, DEPTH_M, thick, "slab")
        # The posts, up to the roof's underside; the roof falls to the back.
        inset = COLUMN_M / 2
        for x in (-half_l + inset, half_l - inset):
            for y in (-half_d + inset, half_d - inset):
                b.beam(at(x, y, 0.0), at(x, y, FRONT_H_M - ROOF_FALL * (y + half_d)), COLUMN_M, "frame")
        # The walls: the back, and both ends.
        z0, z1 = PANEL_Z
        zm, tall = (z0 + z1) / 2, z1 - z0
        for c, right, w, normal in ((at(0, half_d - inset, zm), a, LENGTH_M - 2 * COLUMN_M, o),
                                    (at(-half_l + inset, 0, zm), o, DEPTH_M - 2 * COLUMN_M, a),
                                    (at(half_l - inset, 0, zm), o, DEPTH_M - 2 * COLUMN_M, a)):
            for nv in (normal, -normal):
                b.quad(c + nv * 0.01, right, up, w, tall, nv, "wall")
        # The roof: a thin slab tilted to the back.
        fall = o - up * ROOF_FALL
        down = fall / np.linalg.norm(fall)
        normal = np.cross(a, down)
        normal = normal if normal[2] > 0 else -normal
        w, d = LENGTH_M + 2 * EAVES_M, (DEPTH_M + 2 * EAVES_M) / down.dot(o)
        c = at(0, 0, FRONT_H_M - ROOF_FALL * half_d + ROOF_T_M / 2)
        b.quad(c + normal * ROOF_T_M / 2, a, -down, w, d, normal, "roof")
        b.quad(c - normal * ROOF_T_M / 2, a, down, w, d, -normal, "frame")
        for nv, right, span, off in ((-down, a, w, d / 2), (down, a, w, d / 2), (a, down, d, w / 2),
                                     (-a, down, d, w / 2)):
            b.quad(c + nv * off, right, normal, span, ROOF_T_M, nv, "frame")
        # What stops a car: the back and the ends. The front is open.
        for p, q in (((-half_l, half_d - WALL_T_M / 2), (half_l, half_d - WALL_T_M / 2)),
                     ((-half_l + WALL_T_M / 2, -half_d), (-half_l + WALL_T_M / 2, half_d)),
                     ((half_l - WALL_T_M / 2, -half_d), (half_l - WALL_T_M / 2, half_d))):
            b.wall(at(*p, 0)[:2], at(*q, 0)[:2], low - signals.COLLIDER_BELOW_M, floor + WALL_TOP_M, WALL_T_M)
    else:
        b.wall(at(-seat_l / 2, seat_y, 0)[:2], at(seat_l / 2, seat_y, 0)[:2], low - signals.COLLIDER_BELOW_M,
               floor + seat_h, seat_d)
    _box(b, at(0, seat_y, seat_h - seat_t / 2), a, o, seat_l, seat_d, seat_t, "slat")
    for x in (-seat_l / 2 + 0.3, seat_l / 2 - 0.3):
        b.beam(at(x, seat_y, low - floor), at(x, seat_y, seat_h - seat_t), 0.06, "frame")


def _box(b: signals._Builder, c, a, o, length: float, depth: float, tall: float, cell: str) -> None:
    """A box `length` along `a`, `depth` along `o` and `tall`, centred on `c`: its top and sides (nobody sees under)."""
    up = np.array([0.0, 0.0, 1.0])
    b.quad(c + up * tall / 2, a, o, length, depth, up, cell)
    for nv, right, w, off in ((o, a, length, depth), (-o, a, length, depth), (a, o, depth, length),
                              (-a, o, depth, length)):
        b.quad(c + nv * off / 2, right, up, w, tall, nv, cell)
