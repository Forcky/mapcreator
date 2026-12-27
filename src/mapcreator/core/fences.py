"""Post-and-wire fences between country roads and the paddocks beside them.

No open dataset says where farm fences are, so these are an estimate: a paddock beside a road is nearly always fenced
on, or close to, its boundary with the road reserve, and the land parcels give that boundary. A boundary isn't proof of
a fence. Only the boundary facing the route is fenced, never the ones between paddocks.

**Where** (`plan`), sampled every SAMPLE_M along the parcels' boundary, a fence stands where all of these hold:
- It's the first boundary out from the road: no other parcel lies between them. A road that runs through a parcel (no
  reserve of its own) has none.
- It's at most MAX_EDGE_M beyond the road's edge: further out it isn't this road's fence. Nearer than MIN_EDGE_M, as on a
  lane with a narrow reserve, the fence is set back to MIN_EDGE_M, off the verge. A boundary more than MAX_OVER_M inside
  the road's edge has none: the parcels and the road disagree about where the road is.
- The parcel behind it is at least MIN_LOT_M2: smaller ones are house blocks, with fences of every other kind.
- Most of the ground behind it, at INSIDE_M, is pasture or crop (`FARMLAND`, of `core.grass`' classes). Forest, heath,
  moorland, native grassland and wetland get none, nor does a gap in the ground map.
- Fewer than TOWN_BUILDINGS buildings stand within TOWN_M: grass among more than that is a park, a school, a golf course
  or railway land, whatever the ground map calls it.
- It's beside the route, not past either end of it.
- The sea isn't within FORESHORE_M behind it: a strip of grass between a road and the sea is a foreshore.
- It's outside the ground kept clear (`keep_out`: side roads, driveways, tracks, water, buildings, bus shelters) and off the stations
  marked `blocked` (bridges, tunnels, fords, towns).
Gaps of up to CLASS_GAP_M in the farmland alone are fenced across, and a piece under MIN_RUN_M is dropped.

**The fence** (`build`): a timber strainer at each end and corner, braced along the fence at an end, then a post at most
POST_EVERY_M apart, every TIMBER_EVERYth timber and the rest steel pickets, with four wires. The wires run straight from
post to post, and a post is added where the ground between two rises or falls POST_SAG_M from that line. A fence breaks
where there's no ground, where a road was built after all, and where the ground along it is steeper than MAX_GRADE.

**Nothing here is solid.** Wire gives way to a car, a row of thin posts makes for harsh and unreliable contacts in the
game's physics, and the wings beside the gates (`core.gates`) are passable too. The trees behind keep their colliders.

**Cost:** posts and wires are separate meshes, each CHUNK_M of road, with a distance past which the game needn't draw
them (`POSTS_LOD_M`, `WIRES_LOD_M`): a wire is far under a pixel wide by then. It was seen to draw them past it all the
same (free camera, 23 Dec 2026), at no measurable cost. Wires cast no shadow.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image
from scipy.spatial import cKDTree

from mapcreator.core import grass, power, scenery
from mapcreator.core.scene import LocalFrame, Material, Mesh

FORMAT_VERSION = 1

# -- where
SAMPLE_M = 2.0
MIN_EDGE_M = 3.0  # beyond the road's edge: clear of the 2 m verge
MAX_OVER_M = 2.0  # a boundary this far onto the road is still taken as beside it: the parcels and the road are a metre or two out
MAX_EDGE_M = 35.0
MIN_LOT_M2 = 10_000.0
FARMLAND = (grass.PASTURE, grass.PASTURE_DRY, grass.CROP, grass.CROP_GREEN)
INSIDE_M = (5.0, 15.0, 30.0)  # behind the boundary; most of these must be farmland
# 104 km of fence on 27 random roads (Dec 2026), against OSM's land use: 61% of the 25 km beside mapped parks, schools,
# golf courses, railways and the like had 20 or more buildings within 300 m, none of the 0.7 km beside mapped farmland
# did, and 13% of the 33 km beside land with no use mapped.
TOWN_M, TOWN_BUILDINGS = 300.0, 20
CLASS_GAP_M = 30.0
MIN_RUN_M = 30.0
SLIVER_M = 0.25  # neighbouring parcels digitised this far apart still meet
SET_BACK_SLACK_M = 0.25  # a point set back may end this much closer to the road, on the inside of a bend
NUDGE_M = 0.5  # how far off the boundary a point is tested for being inside a parcel
ROAD_CLEAR_M = 2.5  # from a side road's edge
DRIVE_CLEAR_M = 1.0  # from a driveway's or a track's: its gateway
WATER_CLEAR_M = 1.0
FORESHORE_M = 80.0
BUILDING_CLEAR_M = 1.0
SHELTER_CLEAR_M = 0.5  # from a bus shelter or bench

# -- the fence
POST_EVERY_M = 5.0
TIMBER_EVERY = 5
CORNER_DEG = 12.0
SIMPLIFY_M = 0.15
POST_SAG_M = 0.2
MAX_GRADE = 0.8
SINK_M = 0.4
PICKET_TOP_M, PICKET_R = 1.2, 0.025
TIMBER_TOP_M, TIMBER_R = 1.25, 0.07
WIRES_M = (0.3, 0.57, 0.84, 1.1)
WIRE_R = 0.006  # as the gates' wire: thicker than real, so it can be seen
STAY_M, STAY_TOP_M, STAY_R = 1.8, 0.9, 0.045
CHUNK_M = 250.0
POSTS_LOD_M = 500.0
WIRES_LOD_M = 250.0

PREFIX = "FENCE"  # FENCE_POSTS_### and FENCE_WIRES_###
MATERIAL = TEXTURE = "fence"
KN5_PROPERTIES = {"ksAmbient": 0.4, "ksDiffuse": 0.5, "ksSpecular": 0.08, "ksSpecularEXP": 15.0}
CELLS = {"timber": 0, "picket": 1, "wire": 2}
CELL_COLOURS = {"timber": (122, 112, 98), "picket": (70, 62, 56), "wire": (120, 122, 120)}
CELL_PX = 64

Sampler = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class Run:
    """One unbroken fence line, before it's stood on the ground."""

    xy: np.ndarray  # (n, 2) region CRS, along the boundary, or MIN_EDGE_M from the road where that's closer
    side: str  # "L" or "R" of the centreline, at its middle
    s: np.ndarray  # (n,) each point's nearest station

    @property
    def length_m(self) -> float:
        return float(np.hypot(*np.diff(self.xy, axis=0).T).sum())


@dataclass
class Plan:
    runs: list[Run] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


# -- where the fences go -----------------------------------------------------------------------------------------------

def farmed_stations(c, sec, classes: Callable[[np.ndarray], np.ndarray], every: int = 10) -> np.ndarray:
    """The stations with farmland on either side, 10 to 60 m beyond the road's edge: where it's worth reading the
    parcels. Sampled every `every` stations and held between."""
    xy, hd = np.asarray(c["xy"], float), np.asarray(c["heading"], float)
    idx = np.arange(0, len(xy), every)
    nrm = np.column_stack([-np.sin(hd[idx]), np.cos(hd[idx])])
    hit = np.zeros(len(idx), bool)
    for half, sign in ((sec["half_left"], 1.0), (sec["half_right"], -1.0)):
        for out in (10.0, 25.0, 40.0, 60.0):
            pts = xy[idx] + nrm * (sign * (np.asarray(half, float)[idx] + out))[:, None]
            hit |= np.isin(classes(pts), FARMLAND)
    return hit[np.minimum(np.round(np.arange(len(xy)) / every).astype(int), len(idx) - 1)]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """The [from, to) of each stretch of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False].astype(int)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _boundary_lines(lots: np.ndarray, near: shapely.Geometry) -> list[np.ndarray]:
    """The boundary of the land the parcels cover together, inside `near`, as polylines with a point at least every
    SAMPLE_M (their own corners kept)."""
    land = shapely.union_all(shapely.buffer(lots, SLIVER_M, join_style="mitre"))
    land = shapely.buffer(land, -SLIVER_M, join_style="mitre")
    edge = shapely.intersection(shapely.boundary(land), near)
    parts = [g for g in shapely.get_parts(edge) if g.geom_type in ("LineString", "MultiLineString")]
    if not parts:
        return []
    merged = shapely.line_merge(shapely.multilinestrings([p for g in parts for p in shapely.get_parts(g)]))
    merged = shapely.segmentize(shapely.simplify(merged, SIMPLIFY_M), SAMPLE_M)
    return [shapely.get_coordinates(g) for g in shapely.get_parts(merged) if g.length >= MIN_RUN_M]


def _set_back(pts: np.ndarray, c, sec, at: np.ndarray, edge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boundary points moved out to MIN_EDGE_M beyond the road's edge, square to the road at their nearest stations
    `at`, and which of them were off the centreline, so on a side to be moved to."""
    h = np.asarray(c["heading"], float)[at]
    nrm = np.column_stack([-np.sin(h), np.cos(h)])
    off = ((pts - np.asarray(c["xy"], float)[at]) * nrm).sum(axis=1)
    return pts + nrm * (np.sign(off) * (MIN_EDGE_M - edge))[:, None], np.abs(off) > 0.1


def plan(c, sec, lots: list, classes: Callable[[np.ndarray], np.ndarray], *,
         keep_out: shapely.Geometry | None = None, blocked: np.ndarray | None = None,
         buildings: np.ndarray | None = None, sea: shapely.Geometry | None = None) -> Plan:
    """The fence lines along a route: `c` its centreline (s, xy, heading), `sec` its half widths, `lots` the land
    parcels beside it, `classes` the ground's class at points (`grass.GroundMap.classes`), `keep_out` ground no fence
    may cross, `blocked` the stations with none beside them, `buildings` the middles (x, y) of the buildings round about,
    and `sea` the sea."""
    s, xy = np.asarray(c["s"], float), np.asarray(c["xy"], float)
    left_out = {k: 0.0 for k in ("behind_another_parcel", "too_near", "small_parcel", "not_farmland", "foreshore",
                                 "in_town", "kept_clear", "short")}
    out = Plan(stats={"fence_m": 0.0, "set_back_m": 0.0, "runs": 0, "left_out_m": left_out})
    lots = np.array([p for p in lots if p is not None and not p.is_empty], dtype=object)
    if not len(lots) or len(xy) < 2:
        return out
    half = float(max(np.max(sec["half_left"]), np.max(sec["half_right"])))
    lines = _boundary_lines(lots, shapely.LineString(xy).buffer(half + MAX_EDGE_M + SAMPLE_M))
    if not lines:
        return out
    tree = shapely.STRtree(lots)
    shrunk = shapely.STRtree(shapely.buffer(lots, -NUDGE_M))
    area = shapely.area(lots)
    for g in (keep_out, sea):
        if g is not None:
            shapely.prepare(g)
    houses = cKDTree(buildings) if buildings is not None and len(buildings) else None
    for line in lines:
        edge, at = scenery.edge_distance(line, xy, c["heading"], sec["half_left"], sec["half_right"])
        n = len(line)
        seg = np.r_[np.hypot(*np.diff(line, axis=0).T), 0.0]
        # Past either end of the route its nearest point is the end itself, which says nothing about the verge there.
        along = np.array([np.cos(c["heading"][at]), np.sin(c["heading"][at])]).T
        ahead = ((line - xy[at]) * along).sum(axis=1)
        beyond = ((at == 0) & (ahead < -1.0)) | ((at == len(xy) - 1) & (ahead > 1.0))
        near = (edge <= MAX_EDGE_M) & ~beyond
        clear = near & (edge >= -MAX_OVER_M)
        # Closer than MIN_EDGE_M it's set back, square to the road, unless that brings it near another part of the road.
        back = np.flatnonzero(clear & (edge < MIN_EDGE_M))
        fence = line.copy()
        if len(back):
            fence[back], on_side = _set_back(line[back], c, sec, at[back], edge[back])
            again, _ = scenery.edge_distance(fence[back], xy, c["heading"], sec["half_left"], sec["half_right"])
            clear[back[~on_side | (again < MIN_EDGE_M - SET_BACK_SLACK_M)]] = False
        left_out["too_near"] += float(seg[near & ~clear].sum())
        # Nothing between it and the road. The parcels are shrunk, so a point on its own parcel's edge passes.
        idx = np.flatnonzero(clear)
        if not len(idx):
            continue
        sight = shapely.linestrings(np.stack([line[idx], xy[at[idx]]], axis=1))
        hidden = np.zeros(n, bool)
        hidden[idx[np.unique(shrunk.query(sight, predicate="intersects")[0])]] = True
        left_out["behind_another_parcel"] += float(seg[clear & hidden].sum())
        ok = clear & ~hidden
        # The parcel behind: on whichever side of the line has one.
        t = np.gradient(line, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        inward = np.column_stack([-t[:, 1], t[:, 0]])
        big, farmed = np.zeros(n, bool), np.zeros(n, bool)
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        lot = np.full(n, -1)
        for sign in (1.0, -1.0):
            todo = idx[lot[idx] < 0]
            pi, li = tree.query(shapely.points(line[todo] + sign * 2 * NUDGE_M * inward[todo]), predicate="within")
            lot[todo[pi]] = li
            if sign < 0:
                inward[todo[pi]] *= -1.0
        found = idx[lot[idx] >= 0]
        big[found] = area[lot[found]] >= MIN_LOT_M2
        # Set back it's still on its own parcel, not across the road from it or past a corner of it.
        moved = np.intersect1d(found, back)
        astray = moved[~shapely.intersects_xy(lots[lot[moved]], fence[moved, 0], fence[moved, 1])]
        left_out["too_near"] += float(seg[astray].sum())
        ok[astray] = False
        left_out["small_parcel"] += float(seg[ok & ~big].sum())
        ok &= big
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        votes = sum(np.isin(classes(fence[idx] + d * inward[idx]), FARMLAND).astype(int) for d in INSIDE_M)
        farmed[idx] = votes * 2 > len(INSIDE_M)
        for a, b in _runs(~farmed):  # a clump of trees or a gap in the map, between two paddocks
            if a > 0 and b < n and ok[a:b].all() and seg[a - 1:b].sum() <= CLASS_GAP_M:
                farmed[a:b] = True
        left_out["not_farmland"] += float(seg[ok & ~farmed].sum())
        ok &= farmed
        idx = np.flatnonzero(ok)
        if sea is not None and len(idx):
            strip = shapely.linestrings(np.stack([line[idx], line[idx] + FORESHORE_M * inward[idx]], axis=1))
            shore = idx[shapely.intersects(sea, strip)]
            left_out["foreshore"] += float(seg[shore].sum())
            ok[shore] = False
            idx = np.flatnonzero(ok)
        if houses is not None and len(idx):
            town = idx[houses.query_ball_point(fence[idx], TOWN_M, return_length=True) >= TOWN_BUILDINGS]
            left_out["in_town"] += float(seg[town].sum())
            ok[town] = False
        stop = np.zeros(n, bool)
        if keep_out is not None:
            stop |= shapely.intersects_xy(keep_out, fence[:, 0], fence[:, 1])
        if blocked is not None:
            stop |= np.asarray(blocked, bool)[at]
        left_out["kept_clear"] += float(seg[ok & stop].sum())
        for a, b in _runs(ok & ~stop):
            piece = fence[a:b]
            length = float(np.hypot(*np.diff(piece, axis=0).T).sum())
            if length < MIN_RUN_M:
                left_out["short"] += length
                continue
            m = (a + b) // 2
            h = float(c["heading"][at[m]])
            off = fence[m] - xy[at[m]]
            side = "L" if -np.sin(h) * off[0] + np.cos(h) * off[1] > 0 else "R"
            out.runs.append(Run(piece, side, s[at[a:b]]))
            out.stats["set_back_m"] += float(seg[a:b][edge[a:b] < MIN_EDGE_M].sum())
    out.runs.sort(key=lambda r: (float(r.s.min()), r.side))
    out.stats["fence_m"] = round(sum(r.length_m for r in out.runs), 1)
    out.stats["set_back_m"] = round(out.stats["set_back_m"], 1)
    out.stats["runs"] = len(out.runs)
    out.stats["left_out_m"] = {k: round(v, 1) for k, v in left_out.items()}
    return out


# -- the fence itself --------------------------------------------------------------------------------------------------

def _posts(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the posts of a fence line stand, at its ends, its bends and at most POST_EVERY_M apart between them, and
    which are strainers (its ends and corners)."""
    p = shapely.get_coordinates(shapely.simplify(shapely.LineString(xy), SIMPLIFY_M))
    d = np.diff(p, axis=0)
    turn = np.degrees(np.abs((np.diff(np.arctan2(d[:, 1], d[:, 0])) + np.pi) % (2 * np.pi) - np.pi))
    corner = np.r_[True, turn >= CORNER_DEG, True]
    pts, strainer = [p[:1]], [True]
    for i, v in enumerate(d):
        k = max(int(np.ceil(np.hypot(*v) / POST_EVERY_M - 1e-6)), 1)
        pts.append(p[i] + np.arange(1, k + 1)[:, None] / k * v)
        strainer += [False] * (k - 1) + [bool(corner[i + 1])]
    return np.vstack(pts), np.array(strainer)


def _on_ground(xy: np.ndarray, strainer: np.ndarray, ground: Sampler):
    """The posts with their heights, and one more midway wherever the ground there is POST_SAG_M off the line between
    two."""
    mid = (xy[:-1] + xy[1:]) / 2
    h, hm = ground(xy[:, 0], xy[:, 1]), ground(mid[:, 0], mid[:, 1])
    with np.errstate(invalid="ignore"):
        extra = np.flatnonzero(np.abs(hm - (h[:-1] + h[1:]) / 2) > POST_SAG_M)
    at = extra + 1
    return np.insert(xy, at, mid[extra], axis=0), np.insert(h, at, hm[extra]), np.insert(strainer, at, False)


def _with_uv(geometry, cell: str):
    """A piece with its texture coordinates put in one cell of the atlas."""
    pos, nrm, uv, tri = geometry
    u = (CELLS[cell] + 0.2 + 0.6 * np.clip(uv[:, 0], 0.0, 1.0)) / len(CELLS)
    return pos, nrm, np.column_stack([u, uv[:, 1]]), tri


def _caps(top: np.ndarray, radius: float, sides: int):
    """The flat tops of upright members."""
    ang = np.arange(sides) * 2 * np.pi / sides
    ring = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(sides)]) * radius
    pos = (top[:, None, :] + ring[None]).reshape(-1, 3)
    fan = np.column_stack([np.zeros(sides - 2, int), np.arange(1, sides - 1), np.arange(2, sides)])
    tri = (fan[None] + (np.arange(len(top)) * sides)[:, None, None]).reshape(-1, 3)
    uv = np.tile(np.column_stack([0.5 + 0.5 * np.cos(ang), 0.5 + 0.5 * np.sin(ang)]), (len(top), 1))
    return pos, np.tile([0.0, 0.0, 1.0], (len(pos), 1)), uv, tri


def _uprights(xy: np.ndarray, h: np.ndarray, top_m: float, radius: float, sides: int, cell: str, cap: bool) -> list:
    lo, hi = np.column_stack([xy, h - SINK_M]), np.column_stack([xy, h + top_m])
    out = [_with_uv(power._prisms(lo, hi, np.full(len(xy), radius), sides), cell)]
    return out + ([_with_uv(_caps(hi, radius, sides), cell)] if cap else [])


@dataclass
class Built:
    meshes: list[Mesh]
    records: list[dict]
    stats: dict
    gates: list[dict] = field(default_factory=list)  # the gates in them (`core.farm_gates.build`'s records)

    @property
    def materials(self) -> dict[str, Material]:
        return materials() if self.meshes else {}

    @property
    def textures(self) -> dict[str, Image.Image]:
        return {TEXTURE: atlas()} if self.meshes else {}


def build(p: Plan, frame: LocalFrame, ground: Sampler, road: Sampler | None = None, gates: Sequence = ()) -> Built:
    """The planned fences standing on the ground as built: `ground` gives its height at points (NaN where there's
    none), `road` the height of any road built there (NaN off it), which a fence never crosses. `gates` are the pieces of
    the gates in them, each with its station (`core.farm_gates.build`): they're put in with the posts."""
    parts: dict[tuple[str, int], list] = {}
    for s, pieces in gates:
        parts.setdefault(("POSTS", int(s // CHUNK_M)), []).extend(pieces)
    records, posts, wires_m, broken = [], 0, 0.0, 0.0
    for run in p.runs:
        xy, strainer = _posts(run.xy)
        xy, h, strainer = _on_ground(xy, strainer, ground)
        gap = np.hypot(*np.diff(xy, axis=0).T)
        with np.errstate(invalid="ignore"):
            span = np.isfinite(h[:-1]) & np.isfinite(h[1:]) & (np.abs(np.diff(h)) <= MAX_GRADE * gap)
        if road is not None:
            step = np.linspace(0.0, 1.0, 6)
            along = xy[:-1, None, :] + step[None, :, None] * np.diff(xy, axis=0)[:, None, :]
            span &= ~np.isfinite(road(along[..., 0], along[..., 1])).any(axis=1)
        broken += float(gap[~span].sum())
        for a, b in _runs(span):
            if gap[a:b].sum() < MIN_RUN_M:
                broken += float(gap[a:b].sum())
                continue
            q, g = xy[a:b + 1], h[a:b + 1]
            timber = strainer[a:b + 1].copy()
            timber[::TIMBER_EVERY] = True
            timber[-1] = True
            at = np.interp(np.r_[0.0, np.cumsum(gap[a:b])] + gap[:a].sum(),
                           np.r_[0.0, np.cumsum(np.hypot(*np.diff(run.xy, axis=0).T))], run.s)
            chunk = (at // CHUNK_M).astype(int)
            for k in np.unique(chunk):
                here = chunk == k
                add = parts.setdefault(("POSTS", int(k)), [])
                if (here & timber).any():
                    add += _uprights(q[here & timber], g[here & timber], TIMBER_TOP_M, TIMBER_R, 5, "timber", True)
                if (here & ~timber).any():
                    add += _uprights(q[here & ~timber], g[here & ~timber], PICKET_TOP_M, PICKET_R, 3, "picket", False)
            for end, nxt in ((0, 1), (-1, -2)):  # each end's stay, leaning along the fence
                v = np.r_[q[nxt] - q[end], g[nxt] - g[end]]
                v = v / np.hypot(*v[:2])
                foot = np.r_[q[end], g[end]] + v * STAY_M - [0.0, 0.0, 0.1]
                head = np.r_[q[end], g[end] + STAY_TOP_M]
                parts[("POSTS", int(chunk[end]))].append(
                    _with_uv(power._prisms(foot, head, np.array([STAY_R]), 4), "timber"))
            for i, j in _runs_of(chunk[:-1]):
                line = np.column_stack([q[i:j + 1], g[i:j + 1]])
                add = parts.setdefault(("WIRES", int(chunk[i])), [])
                add += [_with_uv(power._tube(line + [0.0, 0.0, w], WIRE_R), "wire") for w in WIRES_M]
            posts += len(q)
            wires_m += float(gap[a:b].sum())
            records.append({"side": run.side, "from_s": round(float(at.min()), 1), "to_s": round(float(at.max()), 1),
                            "length_m": round(float(gap[a:b].sum()), 1), "posts": len(q),
                            "line": np.round(q[timber], 2).tolist()})
    meshes = []
    for (kind, k), geoms in sorted(parts.items()):
        for m in power._meshes(f"{PREFIX}_{kind}_{k:03d}", MATERIAL, True, geoms, frame):
            m.lod_out_m = POSTS_LOD_M if kind == "POSTS" else WIRES_LOD_M
            m.cast_shadows = kind == "POSTS"
            meshes.append(m)
    stats = {**p.stats, "built_m": round(wires_m, 1), "broken_m": round(broken, 1), "fences": len(records),
             "posts": posts, "meshes": len(meshes), "vertices": int(sum(len(m.positions) for m in meshes)),
             "triangles": int(sum(len(m.triangles) for m in meshes))}
    return Built(meshes, records, stats)


def _runs_of(values: np.ndarray) -> list[tuple[int, int]]:
    """The [from, to) of each stretch of one value."""
    cuts = np.flatnonzero(np.diff(values)) + 1
    return list(zip(np.r_[0, cuts].tolist(), np.r_[cuts, len(values)].tolist()))


def atlas() -> Image.Image:
    """The fences' texture: a cell each of weathered timber, steel picket and wire, with a little grain."""
    rng = np.random.default_rng(11)
    img = np.zeros((CELL_PX, CELL_PX * len(CELLS), 3))
    for name, k in CELLS.items():
        grain = rng.normal(0.0, 5.0, (CELL_PX, CELL_PX, 1))
        if name == "timber":  # grain along the post
            grain = rng.normal(0.0, 9.0, (1, CELL_PX, 1)) + grain * 0.6
        img[:, k * CELL_PX:(k + 1) * CELL_PX] = np.array(CELL_COLOURS[name], float) + grain
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def materials() -> dict[str, Material]:
    return {MATERIAL: Material(MATERIAL, TEXTURE, properties=dict(KN5_PROPERTIES))}
