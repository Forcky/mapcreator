"""Roundabouts the route drives: the rest of the ring drawn as road, a grass island inside it, and every exit the
route doesn't take closed off with a stub, as a side road is.

The maintainer's answers to the intersections research (10 Nov 2026) this follows:
- **Q14:** draw the whole ring and a grass island, with no collider on the island; close the other exits; keep the
  route's centreline exactly as it is; and say at preview time when a ring is small enough that the route may fail
  validation's 5 m bend check (`preview_notes`).
- **Q15:** a reverse layout drives the ring against its one-way. Nothing on the ring says which way to go: no arrows
  or chevrons anywhere (Q12).

**What the route stage records** (`core.junctions`): each ring the route drives, its nodes in the order it's driven,
where the route joins and leaves it, and its exits. A way leaving the ring where the route is on it is a side road
like any other, so `core.stubs` closes it. The rest are this module's.

**The plan** (`plan`, run by the section stage; `03_section/roundabouts.json`, its format in docs/ac-format.md):
- **The ring's line:** the mapped ring from where the route leaves it, round to where it joins it, carried on
  EXTEND_M back along the route's own arc at each end, and smoothed as the route is (`centreline.smooth`). At each
  end its first EASE_M are moved so its inner edge starts just inside the road's edge (FIT_INSIDE_M; further in where
  the smoothing pulls it out again, FIT_TRIES): where the
  route leaves the ring the two part along the inner edge, not with a step (the route's line is up to 3 m off the
  mapped ring on small rings). Its rows are a metre apart.
- **Width, surface and look** by the road's rules (`core.section`): each of the ring's ways' tagged or class-default
  width as mapped, times the job's width option, eased along the ring; sealed or unsealed by its `surface`. Crown,
  no camber.
- **Heights:** the DEM along the ring (smoothed over DEM_SMOOTH_M) with its crown, blended into the road's own
  cross-fall near the road (`stubs.BLEND_M`, longer where the ring sits well above or below the road), so where they
  meet the ring is the road's surface carried on.
- **The two ends** (`_end`) are joined to the road as a side road's stub is (`core.stubs`): where each of the ring's
  edges leaves the road's edge, a flare tangent to both (a splitter's nose, 4 m; capped as a stub's are),
  and between them the throat, triangulated over the road's own edge vertices. The road's edge rows between the
  flares are the mouth. The flare on the island's side is short: there the ring's inner edge peels off the road's.
- **Small rings** (`FITS`): most town roundabouts are too small for those flares and still have ribbon left for their
  exits. A ring is planned with less and less room for its ends and exits until every exit fits, and drawn with the
  roomiest that has them all, else the one with the most.
- **The island:** inside the ring's inner edge and the road's island-side edge, between the two ends. Its edge is
  every vertex of the road's edge, the island-side flares and the ring's inner edge, shared exactly. Its first
  ISLAND_APRON_M is a concrete apron, flush with the road's edge and falling ISLAND_APRON_FALL towards the island (a
  mountable apron, as real roundabouts have); then it rises ISLAND_KERB_H over ISLAND_KERB_W (the kerb), then domes
  gently (DOME_GRADE, at most DOME_MAX_M) under mown grass: the verge's `grass` material, Grass FX class A where the
  grass pack is on. The route's line apexes 1.2-1.4 m from the island's edge on a small ring, so a wheel just past
  the road's edge there meets the flush apron, not the kerb. No collider: a car that cuts across it drives on. Trees stay off it unless its inner radius is at least
  TREES_INNER_RADIUS_M, and then they keep the road's clearance from its edge; guide posts and rails never stand
  on it.
- **The road beside it:** its verge and skirt on the island's side come out from one end's mouth to the other's
  (the island, throats and flares cover that ground), and its edge line there breaks, as across a side road's mouth.
  The ring has an edge line on its outer edge only: none on the island's side, and none across the route's own
  entry and exit, where the road is the route's.
- **Closed exits:** each exit off the rest of the ring is a stub leaving the ring (`stubs.plan` with the ring as the
  road), closed as a side road is (`core.stub_closures`), its level by its class. An exit that meets the route again
  within its first 100 m is the other carriageway of a road the route arrives or leaves by: a splitter (below). Two
  exits that become one road within 100 m (the two one-way arms of a road with a splitter island) are one stub, down
  the middle, at that road's width.
- A ring whose ends can't be joined, whose island isn't one piece, or whose mouth would leave a timing gate nowhere
  to stand is left out whole, with the reason (`skipped`); the route's arc is then built as before. Each exit's stub
  is kept or left out on its own, as a side road's is.

**Kerbs** (`kerb_fill`, run by the section stage after the plan; `core.kerbs`): a town roundabout, one with the
route's full-height kerb within KERB_NEAR_M of either end's mouth, gets a KC kerb and footpath along the ring's outer
edge in place of its verge, the island side's footpath carried round (`kerb` in its record). The kerb plan leaves a
gap round every ring (`kerbs.BLOCK_MARGIN_M`); for a town ring the route's kerb is carried on through it, at the
road's width as drawn: on the road's outer side along the arc, on its island side to the mouth's first and last rows.
Each outer flare is a kerb return from the route's kerb to the ring's, with a pram ramp on it (the crossing of the
route's leg) and one on the road's outer kerb opposite (`crossing_stations`, planned with the route's ramps). The
exits are kerbed as side roads leaving a kerbed stretch are, with a ramp on each return. The hidden ramp lies under
every kerb, as on a straight road. The island's apron and kerb are as before. A splitter's carriageway has the kerb
and footpath along its outer edge, from the route's kerb to the ring's, with no pram ramp, and the route's kerb on
the island side stops where it merges; the end's outer flare is the island's nose, so it has no kerb return.

**Splitter islands** (`_splitter`): where an approach is divided (an exit off the rest of the ring meets the route
again within 100 m: the road's other one-way carriageway, ending beyond that end's mouth), that carriageway is drawn
from the ring's outer edge to where its outer edge meets the road's island-side edge, at its width by the road's rules
(one lane, untagged and one-way), level across with the road's edge and blended into the ring's over SPLIT_BLEND_M.
Its outer edge leaves the ring round a corner from SPLIT_FLARE_ROWS along the ring, with a mown verge (or a town
ring's kerb and footpath) along it. Between it, the road and the ring is the splitter island: a raised island as the
ring's, kerbed (ISLAND_KERB_H) but with no apron, grass inside, its nose where it narrows to SPLIT_NOSE_M. The road's
verge on the island side comes out, and its edge line breaks, from the mouth to where the carriageway merges; the
ring's outer verge from the end to the carriageway. One whose island would never be SPLIT_MIN_W_M wide, that crosses
the ring or the road in the wrong order, or overlaps anything else, isn't drawn (`exits_skipped`: `route_carriageway`,
with `why`), and the ground there is as before.

**The meshes** (`build`, run by the mesh stage), from the plan alone: the ring's own ribbon (`1ROAD_RB<k>_###`,
verge `1GRASS_RB<k>_V###L/R` on its outer side), the throats (`1ROAD_RB<k>_J`), the outer flares' verges, the
island (`1GRASS_RB<k>_I`) and its kerb (`1ROAD_RB<k>_K`, material `kerb`), the splitters' carriageways
(`1ROAD_RB<k>_S`), their islands' kerbs (`1ROAD_RB<k>_SK`) and grass (in `1GRASS_RB<k>_I`), and the exits' stubs
(`stubs.build` on the ring's ribbon). The terrain leaves room for them all, sharing their outlines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from mapcreator.core import centreline as cl
from mapcreator.core import junctions as jn
from mapcreator.core import kerbs as kerbs_core
from mapcreator.core import mesh
from mapcreator.core import section as sec
from mapcreator.core import stubs
from mapcreator.core import textures
from mapcreator.core.scene import LocalFrame, Mesh

FORMAT_VERSION = 1

EXTEND_M = 25.0  # the ring's line carries on this far back along the route's arc at each end, at most
EXTEND_SHARE = 0.4  # and never more than this share of the route's arc
FIT_INSIDE_M = 0.3  # at each end the ring's inner edge starts this far inside the road's edge
FIT_TRIES = 4  # smoothed, the line may start further out than that: its ends are aimed further in, this often at most
EASE_M = 15.0  # and eases back onto the mapped ring over this, past where the route leaves it
DEM_SMOOTH_M = stubs.DEM_SMOOTH_M
WIDTH_EASE_M = 30.0
CORNER_WITHIN_M = 40.0  # each of the ring's edges must leave the road's edge within this of its centreline


@dataclass(frozen=True)
class Fit:
    """How much room a ring's ends and exits are given (`FITS`)."""
    ribbon_m: float  # the least of its own ribbon between its ends
    end_radius_m: float  # the flares where the ring meets the road: a splitter island's nose, tighter than a side
    # road's corner (8 m), so the throats stay short and leave the ring's own ribbon room for its exits
    exit_scales: tuple[float, ...]  # an exit tries a side road's flares (8 m), then these shares of them
    least_radius_m: float  # and no flare is tighter than this
    extend_share: float = EXTEND_SHARE  # the ring's line reaches back along the route's arc by no more of it than this


# A ring is drawn by the first of these that has room for all its exits, else the one with room for the most. Town
# roundabouts are small, most of 5 to 11 m radius: of 69 driven by test routes (Canberra, Hobart, Launceston and the
# towns round them, Dec 2026) the first alone drew 27, only 10 of them with every exit; the five draw 67, 62 with every
# exit.
FITS = (Fit(10.0, 4.0, (1.0, 0.5), stubs.FLARE_MIN_RADIUS_M),
        Fit(4.0, 2.0, (1.0, 0.5, 0.3), 2.0),
        Fit(2.0, 1.0, (1.0, 0.5, 0.3, 0.15), 1.0),
        Fit(2.0, 1.0, (1.0, 0.5, 0.3, 0.15), 1.0, extend_share=0.2),
        Fit(1.0, 0.4, (1.0, 0.5, 0.3, 0.15, 0.05), 0.4, extend_share=0.15))
# The island's apron: a concrete band this wide inside its edge, flush with the road there and falling this much a
# metre towards the island, before the kerb. In game (11 Nov), with the kerb flush against the road's edge, a car on
# Sugarloaf Road's 10 m ring took its inside wheels onto the kerb at the apex, where the racing line comes within
# 1.2 m of the edge: a bump of 0.7 g where main had 0.4. Narrower on an island too small for it.
ISLAND_APRON_M = 1.5
ISLAND_APRON_FALL = 0.025
ISLAND_KERB_H = 0.15  # the island's kerb: 150 mm high (a mountable kerb)
ISLAND_KERB_W = 0.3  # and this wide
DOME_GRADE = 0.03  # inside the kerb the grass rises this much a metre in from the kerb
DOME_MAX_M = 0.5  # to at most this above the kerb's top
ISLAND_LATTICE_M = 3.0  # the island's grass has a point every this many metres inside its kerb
ISLAND_POINT_CLEAR_M = 1.0  # kept this far from the kerb, so no sliver triangles
TREES_INNER_RADIUS_M = 15.0  # an island at least this big (its inner radius) may have trees, clear of its edge
SMALL_RING_M = 10.3  # the preview warns of a ring this small or smaller: the largest that failed in the survey
# An exit skipped for one of these had no room on the ring: a ring with one tries the next of `FITS`.
NO_ROOM = ("road_end", "corner", "skew", "flare", "short", "overlaps")
EXIT_ID_BASE = 100000  # the ring's exits are side roads too; their ids are this plus 100 times the ring's, plus k
KERB_MATERIAL = "kerb"
KERB_TEXTURE = "kerb"
KERB_TILE_M = 2.0
# A town roundabout (`kerb_fill`): the route's full-height kerb within this of either end's mouth kerbs the ring.
KERB_NEAR_M = 40.0


# -- the ring's line and rows -----------------------------------------------------------------------------------------

def _loop_sample(loop: np.ndarray, start_m: float, end_m: float) -> np.ndarray:
    """The closed ring `loop` (its nodes, in driving order, not repeated) from `start_m` to `end_m` along it, measured
    from its first node (either may be negative or past its perimeter: it goes round), with every node between."""
    closed = np.vstack([loop, loop[:1]])
    s = cl.cumulative(closed)
    per = float(s[-1])
    laps = int(math.floor(start_m / per)) - 1, int(math.ceil(end_m / per)) + 1
    ss = np.concatenate([s[:-1] + k * per for k in range(laps[0], laps[1] + 1)])
    pts = np.vstack([loop] * (laps[1] - laps[0] + 1))
    inside = (ss > start_m) & (ss < end_m)

    def at(m):
        m = m - per * math.floor(m / per)
        return np.array([np.interp(m, s, closed[:, 0]), np.interp(m, s, closed[:, 1])])

    return np.vstack([at(start_m)[None], pts[inside], at(end_m)[None]])


def _ring_widths(ring: dict, width_factor: float) -> tuple[np.ndarray, list[dict]]:
    """Each segment of the ring's loop (from node k to k+1, in driving order): its way's width as mapped (with the
    job's width option); and each way's surface and look."""
    ways = ring.get("ways") or [{"tags": ring.get("tags") or {}}]
    looks = []
    for w in ways:
        tags = {**(w.get("tags") or {}), "highway": (w.get("tags") or {}).get("highway", ring.get("highway"))}
        surface = sec.surface_class(tags) or sec.SEALED
        unsealed = sec.loose(surface)
        width, source = sec.width_from_tags(tags, unsealed=unsealed)
        looks.append({"surface": surface, "width_m": width * width_factor, "mapped_m": width, "source": source,
                      "style": sec.style_for(surface, _one_lane(tags) if not unsealed else
                                             sec.single_lane(tags, width, unsealed))})
    n = len(ring["ring"]) - (1 if ring.get("closed") else 0)
    seg_way = ring.get("segment_way") or [0] * n
    return np.array([looks[k]["width_m"] for k in seg_way], float), looks


def _one_lane(tags: dict) -> bool:
    """Whether a ring is one lane round: it has no line down its middle, unless it's mapped as two lanes or more."""
    lanes = str(tags.get("lanes") or "")
    return not (lanes.isdigit() and int(lanes) >= 2)


@dataclass
class _Rows:
    """The ring's rows, a metre apart along its smoothed line, from one end's overlap with the road to the other's."""
    s: np.ndarray
    xy: np.ndarray
    heading: np.ndarray
    curvature: np.ndarray
    half: np.ndarray
    nrm: np.ndarray = field(init=False)

    def __post_init__(self):
        self.nrm = cl.normals(self.heading)

    def edge(self, k, es):
        """Its edge on side `es` (+1 its left, -1 its right, looking along it) at row(s) k."""
        k = np.asarray(k)
        return self.xy[k] + (es * self.half[k])[..., None] * self.nrm[k]

    def reversed(self) -> "_Rows":
        return _Rows(self.s[-1] - self.s[::-1], self.xy[::-1].copy(), self.heading[::-1] + math.pi,
                     -self.curvature[::-1], self.half[::-1].copy())


# -- one end: where the ring leaves the road ------------------------------------------------------------------------

def _end(rows: _Rows, m: stubs._Mainline, near: stubs._Near, side: str, island_es: float, fit: Fit,
         scale: float = 1.0) -> tuple[dict | None, str | None]:
    """Where the ring (its rows from deep in the road outwards) leaves the road on `side`: as a side road's stub does
    (`stubs._candidate`), a flare either side between the road's edge and the ring's, and the throat between them.
    `island_es` is the ring's island-side edge (+1 its left, -1 its right). Returns the end, or why there's none."""
    de = rows.s
    d0 = stubs._crossing(de, near.beyond(rows.xy, side), 1)
    if d0 is None:
        return None, "stays_on_road"
    corners = []
    for es in (1.0, -1.0):
        edge = rows.edge(np.arange(len(de)), es)
        g = near.beyond(edge, side)
        # Only this end's half of the ring: on a small ring the far end comes back onto the road within reach.
        within = np.flatnonzero(de <= min(d0 + CORNER_WITHIN_M, max(de[-1] / 2, d0 + 1.0)))
        k_min = int(within[np.argmin(g[within])])
        dc = stubs._crossing(de[:within[-1] + 1], g[:within[-1] + 1], k_min + 1)
        if dc is None:
            return None, "corner"
        pc = np.array([np.interp(dc, de, edge[:, 0]), np.interp(dc, de, edge[:, 1])])
        sc = float(near.project(pc)[0][0])
        corners.append({"es": es, "dc": dc, "sc": sc, "heading": float(np.interp(dc, de, rows.heading))})
    up, down = sorted(corners, key=lambda k: k["sc"])
    n_rows = len(de)
    sign_side = 1.0 if side == "L" else -1.0
    flares, first = {}, 0
    for name, cn, toward in (("upstream", up, -1.0), ("downstream", down, 1.0)):
        hm = float(np.interp(cn["sc"], m.s, m.heading))
        mdir = toward * np.array([math.cos(hm), math.sin(hm)])
        u = np.array([math.cos(cn["heading"]), math.sin(cn["heading"])])
        alpha = float(np.arccos(np.clip(u @ mdir, -1.0, 1.0)))
        half_tan = math.tan(alpha / 2)
        if half_tan < 1e-3:
            return None, "skew"
        radius = max(min(fit.end_radius_m, stubs.FLARE_MAX_M * half_tan) * scale, fit.least_radius_m)
        tangent = radius / half_tan
        if tangent > stubs.FLARE_MAX_TANGENT_M:
            return None, "skew"
        r_t1 = m.row(cn["sc"] + toward * tangent)
        r_t1 = int(math.floor(r_t1)) if toward < 0 else int(math.ceil(r_t1))
        if r_t1 < 2 or r_t1 > len(m.s) - 3:
            return None, "road_end"
        tangent = abs(float(m.s[r_t1]) - cn["sc"])
        corner_so = np.array([cn["sc"], np.interp(cn["sc"], m.s, m.half[side])])
        k_t2 = max(int(np.searchsorted(de, cn["dc"] + tangent + 1e-6)), 1)
        while k_t2 < n_rows - 1:
            s_e, o_e = near.project(rows.edge(k_t2, cn["es"])[None])
            if np.hypot(s_e[0] - corner_so[0], sign_side * o_e[0] - corner_so[1]) >= tangent + 0.25:
                break
            k_t2 += 1
        flares[name] = {"es": cn["es"], "corner": cn["sc"], "row": r_t1, "k": k_t2, "radius": radius,
                        "tangent": tangent, "angle": math.degrees(alpha), "island": cn["es"] == island_es}
        first = max(first, k_t2)
    if n_rows - 1 - first < 2:
        return None, "short"
    for f in flares.values():
        end = rows.edge(f["k"], f["es"])
        s_end, o_end = near.project(end[None])
        corner = np.array([f["corner"], np.interp(f["corner"], m.s, m.half[side])])
        so, f["radius"] = stubs._fillet(np.array([m.s[f["row"]], m.half[side][f["row"]]]), corner,
                                        np.array([s_end[0], sign_side * o_end[0]]))
        curve = m.to_xy(so[:, 0], sign_side * so[:, 1])
        curve[0], curve[-1] = m.edge(f["row"], side), end
        f["points"] = (np.vstack([curve, rows.edge(np.arange(f["k"] + 1, first + 1), f["es"])])
                       if f["k"] < first else curve)
        f["shape_ok"] = stubs._flare_shape_ok(curve, f["angle"])
    a, b = flares["upstream"]["row"], flares["downstream"]["row"]
    if b - a < 2:
        return None, "corner"
    across = [rows.xy[first] + o * rows.half[first] * rows.nrm[first] for o in (1.0, 0.5, 0.0, -0.5, -1.0)]
    if flares["downstream"]["es"] < 0:
        across = across[::-1]
    ring = ([m.edge(r, side) for r in range(a, b + 1)] + list(flares["downstream"]["points"][1:])
            + across[1:-1] + list(flares["upstream"]["points"][::-1][:-1]))
    throat = shapely.Polygon(ring)
    lo, hi = max(a - 20, 0), min(b + 20, len(m.s) - 1)
    road = shapely.Polygon([m.edge(r, "L") for r in range(lo, hi + 1)]
                           + [m.edge(r, "R") for r in range(hi, lo - 1, -1)]).buffer(0)
    k0 = int(np.searchsorted(de, d0))
    inside = [rows.xy[k] + t * rows.half[k] * rows.nrm[k] for k in range(max(k0, 1), first) for t in (0.0, 0.5, -0.5)]
    if (not throat.is_valid or throat.area < 1.0 or throat.intersection(road).area > 0.05
            or not all(f["shape_ok"] for f in flares.values())
            or not shapely.union(throat, road).buffer(0.01).contains(shapely.MultiPoint(inside or [rows.xy[first]]))):
        if scale > stubs.SHRINK ** 2 - 1e-9:
            return _end(rows, m, near, side, island_es, fit, scale * stubs.SHRINK)
        return None, "flare"
    p0 = np.array([np.interp(d0, de, rows.xy[:, 0]), np.interp(d0, de, rows.xy[:, 1])])
    return {"d0": float(d0), "first": int(first), "mouth": (int(a), int(b)), "flares": flares, "throat": throat,
            "inside_from": max(k0, 1), "station_m": float(near.project(p0[None])[0][0])}, None


# -- the plan ---------------------------------------------------------------------------------------------------------

def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _fit_line(line: np.ndarray, near: stubs._Near, side: str, island_es: float, half: np.ndarray,
              hold: float, inside: tuple[float, float]) -> np.ndarray:
    """The ring's extended line moved sideways at each end so its island-side edge starts `inside` metres (at its
    first point, at its last) inside the road's edge: by as much as that takes over its first and last `hold` metres
    (the extension along the route's arc), easing back onto the mapped ring over the next EASE_M."""
    s = cl.cumulative(line)
    d = np.gradient(line, axis=0)
    nl = cl.normals(np.arctan2(d[:, 1], d[:, 0]))
    sign_side = 1.0 if side == "L" else -1.0
    offset = np.zeros(len(line))
    for k, dist, by in ((0, s, inside[0]), (len(line) - 1, s[-1] - s, inside[1])):
        edge = line[k] + island_es * half[k] * nl[k]
        sp, o = near.project(edge[None])
        target = sign_side * (float(np.interp(sp[0], near.m.s, near.m.half[side])) - by)
        # The road's left and the ring's left agree where the ring runs along the road at its ends.
        offset += (target - float(o[0])) * (1.0 - _smoothstep((dist - hold) / EASE_M))
    return line + nl * offset[:, None]


def _rows_for(ring: dict, near: stubs._Near, side: str, island_es: float, width_factor: float,
              fit: Fit) -> tuple[_Rows, list[dict], np.ndarray] | tuple[None, str, None]:
    """The ring's rows from the route's arc, round the rest of the ring, and back onto the route's arc; each way's look,
    and the style at each row."""
    pts = np.asarray(ring["ring"], float)
    loop = pts[:-1] if ring.get("closed") else pts
    entry, leave = ring["route_ring_index"]
    seg = np.hypot(*np.diff(np.vstack([loop, loop[:1]]), axis=0).T)
    at = np.concatenate([[0.0], np.cumsum(seg)])
    per = float(at[-1])
    arc = (float(at[leave]) - float(at[entry])) % per  # the route's arc, joining to leaving
    if arc < 1.0 or per - arc < 2 * fit.ribbon_m:
        return None, "touches", None
    ext = min(EXTEND_M, fit.extend_share * arc)
    start = float(at[leave]) - ext
    line = _loop_sample(loop, start, start + (per - arc) + 2 * ext)
    seg_w, looks = _ring_widths(ring, width_factor)
    seg_way = ring.get("segment_way") or [0] * len(seg_w)
    s_line = cl.cumulative(line)
    # Each point's segment of the loop (the midpoint between two points decides, so a node takes the segment after it).
    mid = (start + np.concatenate([(s_line[:-1] + s_line[1:]) / 2, s_line[-1:]])) % per
    k_seg = np.clip(np.searchsorted(at, mid, side="right") - 1, 0, len(seg_w) - 1)
    # Smoothing the line can pull its ends back out: an end whose island-side edge no longer starts inside the road's is
    # aimed further in, by what it missed by.
    inside = [FIT_INSIDE_M, FIT_INSIDE_M]
    for _ in range(FIT_TRIES):
        try:
            sm = cl.smooth(_fit_line(line, near, side, island_es, seg_w[k_seg] / 2, ext, tuple(inside)))
        except ValueError:
            return None, "short", None
        reach = max(int(ext), 1)
        out = near.beyond(sm.xy + island_es * np.interp(sm.s, s_line, seg_w[k_seg] / 2)[:, None]
                          * cl.normals(sm.heading), side)
        missed = [float(out[:reach].min()), float(out[-reach:].min())]
        if max(missed) < 0:
            break
        inside = [by + (miss + FIT_INSIDE_M if miss >= 0 else 0.0) for by, miss in zip(inside, missed)]
    pick = np.clip(np.searchsorted(s_line, sm.s, side="right") - 1, 0, len(k_seg) - 1)
    width = sec.eased(sm.s, seg_w[k_seg][pick], WIDTH_EASE_M)
    style = np.array([looks[seg_way[k]]["style"] for k in k_seg[pick]], np.int8)
    return _Rows(sm.s, sm.xy, sm.heading, sm.curvature, width / 2), looks, style


def _record_rows(rows: _Rows, k0: int, k1: int, z, zl, zr, style) -> dict:
    sl = slice(k0, k1 + 1)
    return {"d": np.round(rows.s[sl] - rows.s[k0], 3).tolist(), "xy": np.round(rows.xy[sl], 2).tolist(),
            "z": np.round(z[sl], 3).tolist(), "z_left": np.round(zl[sl], 3).tolist(),
            "z_right": np.round(zr[sl], 3).tolist(), "heading": np.round(rows.heading[sl], 5).tolist(),
            "curvature": np.round(rows.curvature[sl], 5).tolist(), "grade": np.round(np.gradient(z[sl]), 4).tolist(),
            "half_m": np.round(rows.half[sl], 3).tolist(), "style": [sec.STYLES[int(v)] for v in style[sl]]}


def _flare_record(f: dict, heights: np.ndarray) -> dict:
    return {"stub_side": "left" if f["es"] > 0 else "right", "island": bool(f["island"]),
            "radius_m": round(f["radius"], 2), "tangent_m": round(f["tangent"], 2), "angle_deg": round(f["angle"], 1),
            "mainline_row": f["row"], "points": [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(h), 3)]
                                                 for p, h in zip(f["points"], heights)]}


def plan(rings: list[dict], c, section, dem_sample, *, width_factor: float = 1.0,
         layouts: tuple[bool, ...] = (False,), mouths_avoid=None) -> dict:
    """The roundabouts to draw, for the rings junctions.json lists: the content of roundabouts.json (without `crs`).
    `c` and `section` are the centreline's and cross-section's arrays, `dem_sample` the region's elevation, `layouts`
    whether each layout is reversed (for the timing gates)."""
    m = stubs._Mainline(c, section)
    out, skipped = [], []
    for ring in rings:
        rec, why = _plan_ring(ring, m, c, section, dem_sample, width_factor, layouts)
        if rec is None:
            skipped.append({"roundabout": ring["id"], "name": ring.get("name"), "reason": why})
        else:
            out.append(rec)
    return {"version": FORMAT_VERSION,
            "rule": {"extend_m": EXTEND_M, "fit_inside_m": FIT_INSIDE_M, "ease_m": EASE_M,
                     "island_apron_m": ISLAND_APRON_M, "island_apron_fall": ISLAND_APRON_FALL,
                     "island_kerb_h": ISLAND_KERB_H, "island_kerb_w": ISLAND_KERB_W, "dome_grade": DOME_GRADE,
                     "dome_max_m": DOME_MAX_M, "trees_inner_radius_m": TREES_INNER_RADIUS_M,
                     "width_factor": width_factor},
            "roundabouts": out, "skipped": skipped}


def _plan_ring(ring: dict, m: stubs._Mainline, c, section, dem_sample, width_factor: float,
               layouts: tuple[bool, ...]) -> tuple[dict | None, str | None]:
    """A ring's record, or why there's none: by the first of `FITS` with room for all its exits, else the one with room
    for the most."""
    best, why = None, None
    for fit in FITS:
        rec, why = _ring_with(ring, m, dem_sample, width_factor, fit)
        if rec is None:
            continue
        drawn = len(rec["exits"]) + len(rec["splitters"])
        if best is None or drawn > best[0]:
            best = drawn, rec
        if not any(sk["reason"] in NO_ROOM for sk in rec["exits_skipped"]):
            break
    return (best[1], None) if best is not None else (None, why)


def _ring_with(ring: dict, m: stubs._Mainline, dem_sample, width_factor: float,
               fit: Fit) -> tuple[dict | None, str | None]:
    if not ring.get("on_route") or not ring.get("closed") or ring.get("route_ring_index") is None:
        return None, "not_driven"
    if not ring.get("oneway"):
        return None, "not_one_way"
    centre = np.asarray(ring["centre"], float)
    # The island is on the right of a ring driven clockwise, which is the route's right there.
    island_es = -1.0 if ring.get("clockwise", True) else 1.0
    side = "R" if island_es < 0 else "L"
    at = jn._station(m.xy, m.s, centre, float(ring.get("route_from_m") or 0.0))
    reach = 2 * float(ring["radius_m"]) + 2 * EXTEND_M + stubs.MAIN_REACH_M
    near = m.near(at, reach)
    rows, looks, style = _rows_for(ring, near, side, island_es, width_factor, fit)
    if rows is None:
        return None, looks
    # Each end, from deep in the road outwards: the leaving end forwards, the joining end backwards.
    end1, why = _end(rows, m, near, side, island_es, fit)
    if end1 is None:
        return None, f"leaving_{why}"
    back = rows.reversed()
    end2, why = _end(back, m, near, side, -island_es, fit)
    if end2 is None:
        return None, f"joining_{why}"
    n = len(rows.s)
    k0, k1 = end1["first"], n - 1 - end2["first"]
    if rows.s[k1] - rows.s[k0] < fit.ribbon_m:
        return None, "short"
    # The mouths, in the road's stations: the joining end's is the earlier.
    a2, b2 = end2["mouth"]
    a1, b1 = end1["mouth"]
    if not b2 < a1:
        return None, "ends_overlap"

    # Heights: the ring's own profile and crown, blended into the road's cross-fall near the road.
    unsealed = sec.is_unsealed(style)
    crown = np.where(unsealed, sec.CROWN_UNSEALED, sec.CROWN)
    own = dem_sample(rows.xy[:, 0], rows.xy[:, 1])
    ok = np.isfinite(own)
    if not ok.any():
        return None, "no_dem"
    own = np.interp(np.arange(n), np.flatnonzero(ok), own[ok])
    own = uniform_filter1d(own, max(int(round(DEM_SMOOTH_M)), 1), mode="nearest")
    rise = max(abs(float(own[k] - near.surface(rows.xy[k:k + 1], side)[0])) for k in (k0, k1))
    blend = float(np.clip(max(stubs.BLEND_M, rise / stubs.MAX_BLEND_GRADE), stubs.BLEND_M,
                          max(stubs.BLEND_M, 0.4 * (rows.s[k1] - rows.s[k0]))))
    row_tree = cKDTree(rows.xy)

    def height(p):
        p = np.atleast_2d(np.asarray(p, float))
        _, k = row_tree.query(p)
        t = np.column_stack([np.cos(rows.heading[k]), np.sin(rows.heading[k])])
        rel = p - rows.xy[k]
        d = np.clip(k + (rel * t).sum(axis=1), 0.0, n - 1)
        lateral = (rel * rows.nrm[k]).sum(axis=1)
        ring_h = np.interp(d, np.arange(n), own) - np.interp(d, np.arange(n), crown) * np.abs(lateral)
        main_h = near.surface(p, side)
        wgt = _smoothstep(near.beyond(p, side) / blend)
        return main_h + wgt * (ring_h - main_h)

    idx = np.arange(n)
    z, zl, zr = height(rows.xy), height(rows.edge(idx, 1.0)), height(rows.edge(idx, -1.0))
    # Each flare ends on the ring's edge at that end's first full row: its left or right looking along that end
    # (the joining end looks back along the ring, so its left is the ring's right).
    for e, k, left, right in ((end1, k0, zl, zr), (end2, k1, zr, zl)):
        for f in e["flares"].values():
            h = height(f["points"])
            h[0] = m.edge_h(f["row"], side)
            h[-1] = left[k] if f["es"] > 0 else right[k]
            f["heights"] = h

    # The island: the road's island-side edge between the two ends, the island-side flares, the ring's inner edge.
    f1 = next(f for f in end1["flares"].values() if f["island"])
    f2 = next(f for f in end2["flares"].values() if f["island"])
    r_from, r_to = f2["row"], f1["row"]
    if r_to - r_from < 2:
        return None, "island"
    road_edge = [m.edge(r, side) for r in range(r_from, r_to + 1)]
    inner = rows.edge(np.arange(k0, k1 + 1), island_es)
    boundary = np.vstack([road_edge, f1["points"][1:-1], inner, f2["points"][::-1][1:-1]])
    island = shapely.Polygon(boundary)
    if not island.is_valid or island.area < 4.0:
        return None, "island"
    paved = shapely.unary_union([end1["throat"].buffer(0), end2["throat"].buffer(0),
                                 shapely.Polygon(np.vstack([rows.edge(np.arange(k0, k1 + 1), 1.0),
                                                            rows.edge(np.arange(k1, k0 - 1, -1), -1.0)])).buffer(0)])
    if paved.geom_type != "Polygon":
        paved = paved.buffer(stubs.OUTLINE_CLOSE_M, join_style="mitre").buffer(-stubs.OUTLINE_CLOSE_M,
                                                                                join_style="mitre")
    if paved.geom_type != "Polygon":
        return None, "outline"
    inner_r = float(np.hypot(*(inner - centre).T).mean())

    def r2(a):
        return np.round(np.asarray(a, float), 2).tolist()

    rec = {
        "id": ring["id"], "name": ring.get("name"), "label": label(ring), "ref": (ring.get("tags") or {}).get("ref"),
        "highway": ring.get("highway"), "way_ids": ring.get("way_ids"),
        "radius_m": ring["radius_m"], "clockwise": bool(ring.get("clockwise", True)),
        "island_side": "left" if side == "L" else "right", "centre": r2(centre),
        "surface": looks[0]["surface"], "width_m": [round(float(rows.half[k0:k1 + 1].min() * 2), 2),
                                                    round(float(rows.half[k0:k1 + 1].max() * 2), 2)],
        "blend_m": round(blend, 1), "length_m": round(float(rows.s[k1] - rows.s[k0]), 1),
        "rows": _record_rows(rows, k0, k1, z, zl, zr, style),
        "mouth": {"from_m": round(float(m.s[a2]), 2), "to_m": round(float(m.s[b1]), 2), "rows": [int(a2), int(b1)]},
        "ends": [_end_record(end1, rows, z, zl, zr, "leaving", side, m),
                 _end_record(end2, back, z[::-1], zr[::-1], zl[::-1], "joining", side, m)],
        "island": {"outline": r2(boundary), "area_m2": round(float(island.area), 1), "inner_radius_m": round(inner_r, 1),
                   "trees": inner_r >= TREES_INNER_RADIUS_M, "mainline_rows": [int(r_from), int(r_to)],
                   "apron_m": ISLAND_APRON_M, "apron_fall": ISLAND_APRON_FALL, "kerb_h": ISLAND_KERB_H,
                   "kerb_w": ISLAND_KERB_W},
        "outline": r2(np.asarray(paved.exterior.coords)[:-1]),
    }
    # Its exits off the rest of the ring, closed as side roads are.
    ring_c, ring_sec = ribbon_arrays(rec)
    exits, exit_skipped = _exit_junctions(ring, rec, ring_c)
    rec["exits"] = []
    # The other carriageway of a road the route arrives or leaves by, and the splitter island beside it.
    ks = np.arange(int(near.idx.min()), int(near.idx.max()) + 1)
    left = np.array([m.edge(k, "L") for k in ks])
    right = np.array([m.edge(k, "R") for k in ks])
    road = shapely.union_all(shapely.make_valid(shapely.polygons(
        np.stack([left[:-1], left[1:], right[1:], right[:-1]], axis=1))))
    rec["splitters"] = []
    taken = shapely.union(paved, island)
    for sk in exit_skipped:
        if sk["reason"] != "route_carriageway":
            continue
        e = ring["exits"][sk["junction"] - EXIT_ID_BASE - 100 * int(ring["id"])]
        s_far = float(near.project(np.asarray(e["line"], float)[-1][None])[0][0])
        which = "leaving" if s_far >= m.s[b1] else "joining" if s_far <= m.s[a2] else None
        if which is None or any(sp["end"] == which for sp in rec["splitters"]):
            sk["why"] = "mouth" if which is None else "taken"
            continue
        end = end1 if which == "leaving" else end2
        sp, why = _splitter(e, sk["junction"], which, m, near, rows, k0, k1, end, side, island_es,
                            (zl if island_es < 0 else zr)[k0:k1 + 1], road, taken, width_factor)
        if sp is None:
            sk["why"] = why
            continue
        sk["reason"] = "splitter"
        rec["splitters"].append(sp)
        taken = shapely.union_all([taken, shapely.Polygon(sp["island"]), shapely.Polygon(sp["paved"])])
    rec["exits_skipped"] = exit_skipped
    if exits:
        # They keep off the road the route drives, its verge and a little more, as a stub keeps off another part of
        # the route (`stubs.CLEAR_M`), and off the splitters.
        keep_off = road.buffer(mesh.VERGE_M + stubs.CLEAR_M)
        for sp in rec["splitters"]:
            keep_off = shapely.union_all([keep_off, shapely.Polygon(sp["island"]).buffer(stubs.CLEAR_M),
                                          shapely.Polygon(sp["paved"]).buffer(mesh.VERGE_M + stubs.CLEAR_M)])
        planned = None
        exits = [{**j, "flare_min_radius_m": fit.least_radius_m} for j in exits]
        for scale in fit.exit_scales:
            attempt = stubs.plan(exits, ring_c, ring_sec, dem_sample, width_factor=width_factor, layouts=(),
                                 flare_scale=scale, avoid=keep_off, clusters=False)
            if planned is None or len(attempt["stubs"]) > len(planned["stubs"]):
                planned = attempt
        rec["exits"] = planned["stubs"]
        for st in rec["exits"]:
            st["parent"] = f"ring:{ring['id']}"
        rec["exits_skipped"] += [{**sk, "reason": "near_route" if sk["reason"] == "roundabout" else sk["reason"]}
                                 for sk in planned["skipped"]]
        rec["exit_junctions"] = [j for j in exits if j["id"] in {st["junction"] for st in rec["exits"]}]
    else:
        rec["exit_junctions"] = []
    return rec, None


def label(ring: dict) -> str:
    """How a report names a ring: its name, else its ref, else the roads that leave it."""
    if ring.get("name"):
        return str(ring["name"])
    ref = (ring.get("tags") or {}).get("ref") or ring.get("ref")
    if ref:
        return f"the {ref} roundabout"
    roads = sorted({e["name"] for e in ring.get("exits") or [] if e.get("name")})
    return f"the roundabout at {' and '.join(roads)}" if roads else "an unnamed roundabout"


def _end_record(e: dict, rows: _Rows, z, zl, zr, which: str, side: str, m: stubs._Mainline) -> dict:
    """An end as the mesh stage and the checks read it, shaped as a side road's stub is (`core.stubs`): its rows from
    just inside the road to the ring's first full row (`ribbon_from_m`, a row index here), looking along that end, so
    the validator checks its seams and cover as it checks a stub's (`validate.stub_check`)."""
    a, b = e["mouth"]
    first = e["first"]
    k_lo = max(e["inside_from"] - 1, 0)
    sl = slice(k_lo, first + 1)
    rows_rec = {"d": np.round(rows.s[sl] - rows.s[k_lo], 3).tolist(), "xy": np.round(rows.xy[sl], 2).tolist(),
                "z": np.round(z[sl], 3).tolist(), "z_left": np.round(zl[sl], 3).tolist(),
                "z_right": np.round(zr[sl], 3).tolist(), "heading": np.round(rows.heading[sl], 5).tolist(),
                "half_m": np.round(rows.half[sl], 3).tolist()}
    outline = e["throat"].buffer(0)
    return {"end": which, "side": "left" if side == "L" else "right", "station_m": round(e["station_m"], 2),
            "ribbon_from_m": int(first - k_lo),
            "mouth": {"from_m": round(float(m.s[a]), 2), "to_m": round(float(m.s[b]), 2), "rows": [int(a), int(b)]},
            "flares": {name: _flare_record(f, f["heights"]) for name, f in e["flares"].items()},
            "rows": rows_rec,
            "outline": np.round(np.asarray(outline.exterior.coords)[:-1], 2).tolist()}


def ribbon_arrays(rec: dict) -> tuple[dict, dict]:
    """The ring's own ribbon as a road's centreline and cross-section arrays (`centreline.npz`, `section.npz`), for
    the exits' stubs (`stubs.plan`, `stubs.build`) and their closures: rows a metre apart, crown, no camber."""
    r = rec["rows"]
    xy = np.asarray(r["xy"], float)
    z, zl, zr = (np.asarray(r[k], float) for k in ("z", "z_left", "z_right"))
    half = np.asarray(r["half_m"], float)
    d = np.asarray(r["d"], float)
    style = np.array([sec.STYLES.index(v) for v in r["style"]], np.int8)
    c = {"s": d, "xy": xy, "heading": np.asarray(r["heading"], float), "z": z,
         "curvature": np.asarray(r["curvature"], float), "grade": np.asarray(r["grade"], float)}
    section = {"half_left": half, "half_right": half, "slope_left": (z - zl) / half, "slope_right": (z - zr) / half,
               "style": style}
    return c, section


def _exit_junctions(ring: dict, rec: dict, ring_c: dict) -> tuple[list[dict], list[dict]]:
    """The exits off the rest of the ring as junctions.json's junctions, leaving the ring's ribbon: each a side road
    the route doesn't use. One that meets the route again is the other carriageway of a road the route uses, and
    isn't drawn; two that become one road within their first 100 m are one, down the middle, at that road's width."""
    xy = np.asarray(ring_c["xy"], float)
    s = np.asarray(ring_c["s"], float)
    hd = np.asarray(ring_c["heading"], float)
    out, skipped, pending = [], [], []
    for k, e in enumerate(ring.get("exits") or []):
        if e.get("on_route"):
            continue  # leaves where the route is on the ring: a side road of the route's (core.junctions)
        jid = EXIT_ID_BASE + 100 * int(ring["id"]) + k
        if e.get("ends") == "meets_route":
            skipped.append({"junction": jid, "name": e.get("name"), "reason": "route_carriageway"})
            continue
        pending.append((jid, e))
    used = set()
    for i, (jid, e) in enumerate(pending):
        if jid in used:
            continue
        mate = None
        for jid2, e2 in pending[i + 1:]:
            if jid2 not in used and e2["far_way"]["way_id"] == e["far_way"]["way_id"] and \
                    e2["far_way"]["way_id"] not in (e["way_id"], e2["way_id"]):
                mate = (jid2, e2)
                break
        line = np.asarray(e["line"], float)
        record = dict(e)
        if mate is not None:
            used.add(mate[0])
            other = np.asarray(mate[1]["line"], float)
            n_pts = max(int(min(cl.cumulative(line)[-1], cl.cumulative(other)[-1])), 2)
            a, _, _ = cl.resample(line, cl.cumulative(line)[-1] / n_pts)
            b, _, _ = cl.resample(other, cl.cumulative(other)[-1] / n_pts)
            k_min = min(len(a), len(b))
            line = (a[:k_min] + b[:k_min]) / 2
            far = e["far_way"]
            record.update({"line": np.round(line, 2).tolist(), "tags": far["tags"], "highway": far["highway"],
                           "width_m": far["width_m"], "surface_class": far["surface_class"],
                           "length_m": round(float(cl.cumulative(line)[-1]), 1), "paired_with": mate[1]["way_id"]})
            skipped.append({"junction": mate[0], "name": mate[1].get("name"), "reason": "paired",
                            "with": jid})
        p0 = line[0]
        kk = int(np.argmin(np.hypot(*(xy - p0).T)))
        u = np.array([math.cos(hd[kk]), math.sin(hd[kk])])
        direction = jn._along(line, jn.ANGLE_AT_M) - p0
        angle = jn._wrap(jn._heading(direction) - jn._heading(u))
        out.append({**record, "id": jid, "at_m": round(float(s[kk]), 1), "xy": np.round(p0, 2).tolist(),
                    "side": "left" if angle > 0 else "right", "angle_deg": round(angle, 1),
                    "off_mainline_deg": round(min(abs(angle), 180 - abs(angle)), 1), "route_turn_deg": 0.0,
                    "closure": jn.closure_level({**(record.get("tags") or {}), "highway": record.get("highway")}),
                    "roundabout": ring["id"]})
    return out, skipped


# -- splitter islands: an approach's other carriageway ----------------------------------------------------------------

SPLIT_STEP_M = 1.0  # the other carriageway's line is resampled this finely
SPLIT_NOSE_M = 0.6  # the splitter island ends in its nose where it's narrower than this between the two carriageways
SPLIT_MIN_W_M = 1.2  # one never wider than this isn't drawn: the two carriageways are as good as one road there
SPLIT_MIN_AREA_M2 = 3.0
SPLIT_FLARE_ROWS = (4, 2, 0)  # the carriageway's outer edge leaves the ring's this many of its rows along, rounded
# (the first of these whose outline is simple: a carriageway meeting the ring at a shallow angle may need less)
SPLIT_MERGE_TOL_M = 1.0  # an outer edge that never quite reaches the road's edge merges where it's nearest, within this
SPLIT_CORNER_ROWS = 1  # and the island's corner on the ring is cut back this many rows towards the end
SPLIT_RING_CLEAR_M = 0.02  # and past where it leaves the ring, its outer edge this far from it
SPLIT_EDGE_CLEAR_M = 0.3  # a carriageway edge's own points keep this far from the road's and the ring's edges
SPLIT_INNER_CLEAR_M = 0.6  # its centreline's points inside it keep this far from its outline
SPLIT_BLEND_M = 10.0  # its surface is the ring's outer edge's height at the ring, the road's edge's this far out


def _carriageway_half(e: dict, width_factor: float) -> float:
    """Half the other carriageway's width: as mapped, by the road's rules; one untagged and one-way is one lane (its
    class's lane, at least `section.MIN_LANES_WIDTH_M`), as a one-way link is, not a two-way road's two."""
    tags = {**(e.get("tags") or {}), "highway": e.get("highway")}
    width = float(e.get("width_m") or 0.0)
    if e.get("width_source", "class") == "class" and tags.get("oneway") in ("yes", "true", "1", "-1") \
            and not sec.loose(e.get("surface_class")):
        base = str(tags.get("highway") or "").removesuffix("_link")
        width = max(sec.LANE_WIDTH.get(base, 3.0), sec.MIN_LANES_WIDTH_M)
    return 0.5 * width * width_factor


def _first(mask: np.ndarray, start: int) -> int | None:
    hit = np.flatnonzero(mask[start:])
    return int(hit[0]) + start if len(hit) else None


def _splitter(e: dict, jid: int, which: str, m: stubs._Mainline, near: stubs._Near, rows: _Rows, k0: int, k1: int,
              end: dict, side: str, island_es: float, ring_h: np.ndarray, road: shapely.Geometry,
              taken: shapely.Geometry, width_factor: float) -> tuple[dict | None, str | None]:
    """The other carriageway of the road the route leaves by (`which` "leaving") or arrives by ("joining"), drawn
    from the ring's outer edge to where it meets the road's island-side edge, and the splitter island between it, the
    road and the ring (module notes, "Splitter islands"). Ring rows are the record's (0 at the leaving end); road rows
    the road's. Its surface is level across with the road's edge beside it, blended into the ring's outer edge over
    SPLIT_BLEND_M from the ring (`ring_h`, its heights row by row). Returns its record, or why it isn't drawn."""
    n = k1 - k0 + 1
    away = 1 if which == "leaving" else -1  # along the road's rows, away from the ring
    to_end = -away  # along the ring's rows, from the carriageway towards this end
    f_out = next(f for f in end["flares"].values() if not f["island"])
    rf = int(f_out["row"])
    line = np.asarray(e["line"], float)
    if len(line) < 2 or cl.cumulative(line)[-1] < 10.0:
        return None, "short"
    # Carried a little back into the ring, so both its edges cross the ring's outer edge.
    d0 = line[1] - line[0]
    d0 /= max(float(np.hypot(*d0)), 1e-9)
    pts, _, _ = cl.resample(np.vstack([line[0] - 8.0 * d0, line]), SPLIT_STEP_M)
    if len(pts) > 6:
        sm = uniform_filter1d(pts, 5, axis=0, mode="nearest")
        sm[0], sm[-1] = pts[0], pts[-1]
        pts = sm
    hd = np.arctan2(*np.gradient(pts, axis=0)[:, ::-1].T)
    nrm = cl.normals(hd)
    half = _carriageway_half(e, width_factor)
    edges = [pts + nrm * half, pts - nrm * half]
    g = [near.beyond(x, side) for x in edges]
    mid = len(pts) // 2
    inner_k = 0 if g[0][mid] < g[1][mid] else 1
    inner, outer = edges[inner_k], edges[1 - inner_k]
    g_in, g_out = g[inner_k], g[1 - inner_k]
    ring_edge = rows.edge(np.arange(k0, k1 + 1), -island_es)
    ring_line = shapely.LineString(ring_edge)

    def crossing(edge):
        """Where an edge first crosses out over the ring's outer edge: (its index along the edge, the ring row)."""
        for i in range(len(edge) - 1):
            hit = shapely.LineString(edge[i:i + 2]).intersection(ring_line)
            if hit.is_empty:
                continue
            p = np.asarray(shapely.get_coordinates(hit))[0]
            j = int(np.argmin(np.hypot(*(ring_edge - p).T)))
            return i + 1, j, p
        return None

    got_in, got_out = crossing(inner), crossing(outer)
    if got_in is None or got_out is None:
        return None, "ring_corner"
    i_in, j_in, _ = got_in
    i_out, j_out, p_out = got_out
    ji = j_in + to_end * SPLIT_CORNER_ROWS
    ring_end = 0 if which == "leaving" else n - 1
    if not 0 <= ji < n or (ji - ring_end) * away < 1:
        return None, "ring_room"
    # The island's nose: where it narrows to SPLIT_NOSE_M; the carriageway meets the road where its outer edge does.
    clear = shapely.Polygon(ring_edge).buffer(0)
    out_of_ring = ~shapely.contains_xy(clear, inner[:, 0], inner[:, 1])
    if not (g_in[i_in:] > SPLIT_MIN_W_M).any():
        return None, "no_room"
    i_wide = _first(g_in > SPLIT_MIN_W_M, i_in)
    i_nose = _first(g_in < SPLIT_NOSE_M, i_wide)
    i_merge = _first(g_out <= 0.0, max(i_out, i_wide))
    if i_merge is None and i_nose is not None:  # it ends just short of the road's edge (the road's line smoothed)
        k = max(i_out, i_wide) + int(np.argmin(g_out[max(i_out, i_wide):]))
        i_merge = k if g_out[k] <= SPLIT_MERGE_TOL_M else None
    if i_nose is None or i_merge is None or i_merge <= i_nose:
        return None, "no_merge"
    rn = int(round(m.row(float(near.project(inner[i_nose][None])[0][0]))))
    rm = int(round(m.row(float(near.project(outer[i_merge][None])[0][0]))))
    if (rn - rf) * away < 2 or (rm - rn) * away < 2 or min(rm, len(m.s) - 1 - rm) < 2:
        return None, "road_room"
    # The edges as drawn: exact ring and road vertices at their ends, their own points between, clear of both.
    road_v = lambda r: m.edge(r, side)  # noqa: E731
    ring_v = lambda j: rows.edge(k0 + j, -island_es)  # noqa: E731

    def own(edge, a, b):
        p = edge[a:b]
        ok = (near.beyond(p, side) > SPLIT_EDGE_CLEAR_M) & (shapely.distance(ring_line, shapely.points(p))
                                                             > SPLIT_EDGE_CLEAR_M)
        ok &= out_of_ring[a:b] if edge is inner else ~shapely.contains_xy(clear, p[:, 0], p[:, 1])
        return p[ok]

    inner_c = np.vstack([ring_v(ji)[None], own(inner, i_in + 1, i_nose), road_v(rn)[None]])

    def rng(a, b):
        return range(a, b + 1) if b >= a else range(a, b - 1, -1)

    f_pts = np.asarray(f_out["points"], float)[:, :2]  # from the road's edge (row rf) to the ring's (row ring_end)
    island = np.vstack([np.array([road_v(r) for r in rng(rf, rn)]), inner_c[::-1][1:-1],
                        np.array([ring_v(j) for j in rng(ji, ring_end)]), f_pts[::-1][1:-1]])
    isl = shapely.Polygon(island)
    if not isl.is_valid or isl.area < SPLIT_MIN_AREA_M2:
        return None, "outline"
    i_t = min(i_out + 6, i_merge - 1)

    def outer_edge(flare_rows):
        """The outer edge from the ring's row `flare_rows` past where it crosses, round a corner from there
        (`stubs._fillet`), to the road, and the carriageway's outline; None if there's no room or it isn't simple."""
        jo = j_out - to_end * flare_rows
        if not 0 <= jo < n or (jo - ji) * away < 2 or min(jo, n - 1 - jo) < 2:
            return None
        arc = None
        if i_t > i_out and flare_rows:
            t1, q = ring_v(jo), outer[i_t]
            hr = float(rows.heading[k0 + jo])
            along_r = np.array([math.cos(hr), math.sin(hr)])
            if along_r @ (p_out - t1) < 0:
                along_r = -along_r
            u = q - outer[i_out]
            u /= max(float(np.hypot(*u)), 1e-9)
            if abs(along_r[0] * -u[1] + u[0] * along_r[1]) > 1e-3:
                # Where the ring's tangent at its row meets the carriageway's outer edge: the corner to round.
                ab = np.linalg.solve(np.column_stack([along_r, -u]), q - t1)
                corner = t1 + along_r * ab[0]
                if ab[0] > 0.5 and ab[1] < 0 and ab[0] < float(np.hypot(*(q - corner))):
                    arc, _ = stubs._fillet(t1, corner, q)
        if arc is None or not shapely.LineString(arc).is_simple:
            arc = np.vstack([ring_v(jo)[None], own(outer, i_out, i_t + 1)])
        oc = np.vstack([arc, own(outer, i_t + 1, i_merge), road_v(rm)[None]])
        oc[0] = ring_v(jo)
        pv = np.vstack([np.array([road_v(r) for r in rng(rn, rm)]), oc[::-1][1:-1],
                        np.array([ring_v(j) for j in rng(jo, ji)]), inner_c[1:-1]])
        poly = shapely.Polygon(pv)
        if not poly.is_valid or poly.area < SPLIT_MIN_AREA_M2:
            return None
        # Nor may it graze the ring past where it leaves: once rounded to the mesh's vertices the two would cross.
        beside = shapely.LineString([ring_v(j) for j in rng(jo + to_end, ji)])
        if shapely.LineString(oc).distance(beside) < SPLIT_RING_CLEAR_M:
            return None
        return jo, oc, pv, poly

    got = next((g for g in map(outer_edge, SPLIT_FLARE_ROWS) if g is not None), None)
    if got is None:
        return None, "outline"
    jo, outer_c, paved, pav = got
    both = shapely.union(isl, pav)
    if both.buffer(-0.05).intersects(road) or (taken is not None and both.buffer(-0.05).intersects(taken)):
        return None, "overlaps"
    shapely.prepare(pav)
    inside = pts[shapely.contains_xy(pav, pts[:, 0], pts[:, 1])]
    inside = inside[shapely.distance(pav.exterior, shapely.points(inside)) >= SPLIT_INNER_CLEAR_M] \
        if len(inside) else inside

    edge_h = m.z - m.slope[side] * m.half[side]  # the road's edge, as `stubs._Mainline.edge_h`
    ring_tree = cKDTree(ring_edge)

    def height(p):
        dist, j = ring_tree.query(p)
        sp = near.project(p)[0]
        h_road = np.interp(sp, m.s, edge_h)
        w = _smoothstep(dist / SPLIT_BLEND_M)
        return ring_h[j] + w * (h_road - ring_h[j])

    def with_h(p):
        p = np.asarray(p, float).reshape(-1, 2)
        return np.round(np.column_stack([p, height(p) if len(p) else np.zeros(0)]), 3).tolist()

    return {"junction": jid, "way_id": e.get("way_id"), "name": e.get("name"), "end": which,
            "width_m": round(2 * half, 2), "flare_row": rf, "road_rows": [rn, rm], "ring_rows": [ji, jo],
            "inner": with_h(inner_c), "outer": with_h(outer_c), "centre": with_h(inside),
            "island": np.round(island, 2).tolist(), "paved": np.round(paved, 2).tolist(),
            "island_m2": round(float(isl.area), 1), "length_m": round(abs(float(m.s[rm] - m.s[rf])), 1)}, None


# -- reading the plan -------------------------------------------------------------------------------------------------

def exit_stubs(rings: list[dict]) -> list[dict]:
    """Every ring's exits' stubs (stubs.json's shape, each with `parent`: the ring it leaves)."""
    return [st for r in rings for st in r.get("exits") or []]


def exit_junctions(rings: list[dict]) -> list[dict]:
    """Every ring's exits as junctions.json's junctions (`core.junctions`), for the closures and the checks."""
    return [j for r in rings for j in r.get("exit_junctions") or []]


def exit_roads(r: dict, beyond_m: float = 0.0) -> list[tuple[dict, shapely.Geometry]]:
    """Each of a ring's exits' stubs with its road's carriageway as far as it was followed (its junction's line, 100 m
    at most), `beyond_m` wider either side: it goes on past a stub cut short, as where it meets the route's own road."""
    lines = {j["id"]: j.get("line") for j in r.get("exit_junctions") or []}
    return [(st, shapely.LineString(np.asarray(lines.get(st["junction"]) or st["rows"]["xy"], float))
             .buffer(float(st["width_m"]) / 2 + beyond_m, cap_style="flat")) for st in r.get("exits") or []]


def parents(rings: list[dict]) -> dict[str, tuple[dict, dict]]:
    """Each ring's ribbon as a road's arrays (`ribbon_arrays`), by the `parent` its exits' stubs carry."""
    return {f"ring:{r['id']}": ribbon_arrays(r) for r in rings}


def splitters(rings: list[dict]) -> list[dict]:
    """Every ring's splitters (`_splitter`)."""
    return [sp for r in rings for sp in r.get("splitters") or []]


def island_rows(r: dict) -> tuple[int, int]:
    """The road's rows on a ring's island side that aren't its own edge and verge: the mouth, and on past each
    splitter to where its carriageway meets the road."""
    a, b = (int(v) for v in r["mouth"]["rows"])
    for sp in r.get("splitters") or []:
        if sp["end"] == "leaving":
            b = max(b, int(sp["road_rows"][1]))
        else:
            a = min(a, int(sp["road_rows"][1]))
    return a, b


def _island_span_m(r: dict, s: np.ndarray) -> tuple[float, float]:
    a, b = island_rows(r)
    return min(float(r["mouth"]["from_m"]), float(s[a])), max(float(r["mouth"]["to_m"]), float(s[b]))


def centres(rings: list[dict]) -> np.ndarray:
    """Every ring's, its exits' and its splitters' carriageways' centreline points: other roads' skirts stop short of
    them (`stubs.side_caps`)."""
    pts = [np.asarray(r["rows"]["xy"], float) for r in rings]
    pts += [stubs._centre(st) for st in exit_stubs(rings)]
    pts += [np.asarray(sp["outer"], float)[:, :2] for sp in splitters(rings)]
    return np.vstack(pts) if pts else np.zeros((0, 2))


def paved(rings: list[dict]) -> shapely.Geometry:
    """The rings' paved outlines (their ribbons and the throats where they meet the road, and their splitters' other
    carriageways), as one geometry."""
    if not rings:
        return shapely.Polygon()
    return shapely.unary_union([shapely.Polygon(r["outline"]).buffer(0) for r in rings]
                               + [shapely.Polygon(sp["paved"]).buffer(0) for sp in splitters(rings)])


def avoid(rings: list[dict]) -> shapely.Geometry | None:
    """The ground a side road's stub keeps off (`stubs.plan(avoid=)`): each ring's paved outline, its island and its
    exits' stubs. None with no rings."""
    if not rings:
        return None
    parts = [shapely.Polygon(r["outline"]).buffer(0) for r in rings]
    parts += [shapely.Polygon(r["island"]["outline"]).buffer(0) for r in rings]
    parts += [shapely.Polygon(st["outline"]).buffer(mesh.VERGE_M) for st in exit_stubs(rings)]
    parts += [shapely.Polygon(sp["island"]).buffer(0) for sp in splitters(rings)]
    parts += [shapely.Polygon(sp["paved"]).buffer(mesh.VERGE_M) for sp in splitters(rings)]
    return shapely.unary_union(parts)


def zone(rings: list[dict], beyond_m: float) -> shapely.Geometry | None:
    """The ground to keep clear of trees, buildings or power-line supports: `beyond_m` beyond the rings' paved outlines
    and their exits' stubs and roads (`exit_roads`); and each island, all of it, or on a big one (`island.trees`) its
    edge out to `beyond_m` in from the kerb."""
    if not rings:
        return None
    # A kerbed ring's footpath is behind its kerb (`kerb_fill`): the clearance is from the footpath's back edge.
    parts = [shapely.Polygon(r["outline"]).buffer(beyond_m + (kerbs_core.CHANNEL_M + r["kerb"]["path_m"]
                                                              if r.get("kerb") else 0.0)) for r in rings]
    parts += [shapely.Polygon(st["outline"]).buffer(beyond_m) for st in exit_stubs(rings)]
    parts += [road for r in rings for _, road in exit_roads(r, beyond_m)]
    parts += [shapely.Polygon(sp["paved"]).buffer(beyond_m) for sp in splitters(rings)]
    parts += [shapely.Polygon(sp["island"]).buffer(0) for sp in splitters(rings)]
    for r in rings:
        island = shapely.Polygon(r["island"]["outline"]).buffer(0)
        parts.append(island.difference(island.buffer(-beyond_m)) if r["island"]["trees"] else island)
    return shapely.unary_union(parts)


def island_edges(rings: list[dict], beyond_m: float) -> shapely.Geometry | None:
    """The edge of each big island (`island.trees`), out to `beyond_m` in from its kerb, where nothing solid stands. A
    small island is all in `zone`."""
    parts = [island.difference(island.buffer(-beyond_m)) for island in
             (shapely.Polygon(r["island"]["outline"]).buffer(0) for r in rings if r["island"]["trees"])]
    return shapely.unary_union(parts) if parts else None


def off_the_edges(edges: shapely.Geometry | None, xy: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Whether each tree's trunk keeps off the islands' edges (`island_edges`): further in on a big island a trunk may
    stand, but none so thick that it reaches the edge. `height` is the tree's as it will be drawn, since its trunk
    grows with it (`street_trees.TRUNK_PER_M`)."""
    from mapcreator.core import street_trees

    if edges is None or not len(xy):
        return np.ones(len(xy), bool)
    return shapely.distance(edges, shapely.points(xy)) > street_trees.TRUNK_PER_M * np.asarray(height, float)


def masks(rings: list[dict], s: np.ndarray, margin_m: float = jn.MOUTH_MARGIN_M) -> dict[str, np.ndarray]:
    """Which centreline stations a ring takes on the road's island side, from one end's mouth to the other's (on past
    its splitters), and `margin_m` either side: no guard rail, guide post, curve marker or sign stands there."""
    s = np.asarray(s, float)
    out = {"L": np.zeros(len(s), bool), "R": np.zeros(len(s), bool)}
    for r in rings:
        side = "L" if r["island_side"] == "left" else "R"
        lo, hi = _island_span_m(r, s)
        out[side] |= (s >= lo - margin_m) & (s <= hi + margin_m)
    return out


def cam_mask(rings: list[dict], s: np.ndarray) -> np.ndarray:
    """The stations of the route's arc of each ring, from one end's mouth to the other's: no curve alignment marker
    stands there on either side (`furniture.furniture(no_cams=)`). Nothing on a ring points the way to go (Q15)."""
    s = np.asarray(s, float)
    out = np.zeros(len(s), bool)
    for r in rings:
        out |= (s >= r["mouth"]["from_m"]) & (s <= r["mouth"]["to_m"])
    return out


def unlined(rings: list[dict], s: np.ndarray) -> np.ndarray:
    """The stations of the route's arc of each ring that's one lane round (`_one_lane`), from one end's mouth to the
    other's: the road is drawn there with no centre line, as the ring is."""
    s = np.asarray(s, float)
    out = np.zeros(len(s), bool)
    for r in rings:
        if r["rows"]["style"][0] == "road_plain":
            out |= (s >= r["mouth"]["from_m"]) & (s <= r["mouth"]["to_m"])
    return out


def layout_intervals(rings: list[dict], s: np.ndarray, reverse: bool,
                     margin_m: float = jn.MOUTH_MARGIN_M) -> list[tuple[float, float]]:
    """The rings' stretches of the road, their splitters' included, as (from, to) metres from a layout's start: no
    timing gate stands in one."""
    s = np.asarray(s, float)
    s0, total = float(s[0]), float(s[-1] - s[0])
    spans = [(lo - margin_m - s0, hi + margin_m - s0) for lo, hi in (_island_span_m(r, s) for r in rings)]
    if reverse:
        spans = [(total - b, total - a) for a, b in spans]
    return sorted(spans)



def layout_islands(rings: list[dict], s: np.ndarray, reverse: bool) -> list[tuple[float, float, str]]:
    """Each ring's arc of the road as (from, to, side) metres from a layout's start, side the island's, "left" or
    "right" in the layout's driving direction: the AI's line keeps its room from the island there
    (`ai_line.ring_clearance`)."""
    s0, total = float(s[0]), float(s[-1] - s[0])
    out = []
    for r in rings:
        a, b, side = r["mouth"]["from_m"] - s0, r["mouth"]["to_m"] - s0, r["island_side"]
        if reverse:
            a, b, side = total - b, total - a, ("right" if side == "left" else "left")
        out.append((a, b, side))
    return sorted(out)

# -- kerbs round a town roundabout (`core.kerbs`) ---------------------------------------------------------------------

def kerb_fill(rings: list[dict], kerbs: "kerbs_core.Kerbs | None", s: np.ndarray) -> "kerbs_core.Kerbs | None":
    """Town roundabouts kerbed (module notes, "Kerbs"): each ring with the route's full-height kerb within KERB_NEAR_M
    of either end's mouth, on either side, gets `kerb` in its record (its outer edge's footpath: `path_m`, `paved_m`,
    `concrete`) and its exits are kerbed (`kerb`, as a side road's stub on a kerbed stretch). Returns the route's kerbs
    with the gap the kerb plan leaves round each such ring (`kerbs.BLOCK_MARGIN_M`) filled: on the road's outer side
    from the approach's kerb, along the route's arc, to the far approach's; on its island side from each approach's
    kerb to the mouth's first and last rows, where the kerb returns round the outer flares. Each side's footpath there
    is its nearest kerbed station's; where a side has none within reach the kerb starts at the mouth, rising over
    KERB_TAPER_M. The road's width isn't changed: the kerb stands at its edge as drawn. `kerbs` None, or no ring
    kerbed: `kerbs` as it was. Changes the rings' records in place."""
    if kerbs is None or not rings:
        return kerbs
    s = np.asarray(s, float)
    n = len(s)
    step = float(s[1] - s[0]) if n > 1 else 1.0
    near = max(int(round(KERB_NEAR_M / step)), 1)
    taper = max(int(math.ceil(kerbs_core.KERB_TAPER_M / step)), 1)
    k = {x: np.asarray(kerbs.k[x], float).copy() for x in "LR"}
    path = {x: np.asarray(kerbs.path[x], float).copy() for x in "LR"}
    paved = {x: np.asarray(kerbs.paved[x], float).copy() for x in "LR"}
    concrete = {x: np.asarray(kerbs.concrete[x], bool).copy() for x in "LR"}
    filled = False
    for r in rings:
        a, b = (int(v) for v in r["mouth"]["rows"])
        ia, ib = island_rows(r)  # the island side's kerb stops where a splitter's carriageway meets the road
        island = "L" if r["island_side"] == "left" else "R"

        def full(x, rows):
            return [i for i in rows if 0 <= i < n and kerbs.k[x][i] >= 0.99]

        up = {x: (full(x, range(a - near, a + 1)) or [None])[-1] for x in "LR"}
        down = {x: (full(x, range(b, b + near + 1)) or [None])[0] for x in "LR"}
        if all(v is None for v in list(up.values()) + list(down.values())):
            continue  # not a town roundabout: built as before
        filled = True
        for x in "LR":
            src = [i for i in (up[x], down[x]) if i is not None]
            if x == island:
                lo = min(up[x], ia) if up[x] is not None else ia
                hi = max(down[x], ib) if down[x] is not None else ib
                spans = [(lo, ia), (ib, hi)]
            else:
                lo = up[x] if up[x] is not None else a
                hi = down[x] if down[x] is not None else b
                spans = [(lo, hi)]
            for p, q in spans:
                for i in range(p, q + 1):
                    j = min(src, key=lambda m: abs(m - i)) if src else None
                    k[x][i] = 1.0
                    path[x][i], paved[x][i], concrete[x][i] = ((kerbs.path[x][j], kerbs.paved[x][j],
                                                                kerbs.concrete[x][j]) if j is not None else
                                                               (kerbs_core.PATH_DEFAULT_M, kerbs_core.PATH_DEFAULT_M,
                                                                False))
            # Rising from nothing over KERB_TAPER_M where a side's kerb starts at the mouth.
            for start, toward in ((lo, -1), (hi, 1)):
                if (toward < 0 and up[x] is not None) or (toward > 0 and down[x] is not None):
                    continue
                for t in range(1, taper + 1):
                    i = start + toward * t
                    if not 0 <= i < n:
                        break
                    w = 1.0 - float(_smoothstep(abs(s[i] - s[start]) / kerbs_core.KERB_TAPER_M))
                    if w > k[x][i]:
                        if kerbs.k[x][i] <= 0:
                            path[x][i], paved[x][i], concrete[x][i] = path[x][start], paved[x][start], \
                                concrete[x][start]
                        k[x][i] = w
        # The ring's outer edge carries on the island side's footpath round the ring (its widest end's).
        ends = [i for i in (up[island], down[island]) if i is not None]
        if ends:
            pv = max(float(kerbs.paved[island][i]) for i in ends)
            pth = max(float(kerbs.path[island][i]) for i in ends)
            conc = any(bool(kerbs.concrete[island][i]) for i in ends)
        else:
            pv = pth = kerbs_core.PATH_DEFAULT_M
            conc = False
        pth = max(pv, min(pth, kerbs_core.WIDE_VERGE_M))
        r["kerb"] = {"path_m": round(pth, 2), "paved_m": round(pv, 2), "concrete": conc}
        for st in r.get("exits") or []:
            st["kerb"] = True
    if not filled:
        return kerbs
    return kerbs_core.Kerbs(k, path, paved, concrete)


def kerb_through(spans: list[tuple[int, int]], kerbs: "kerbs_core.Kerbs | None",
                 s: np.ndarray) -> "kerbs_core.Kerbs | None":
    """The route's kerbs carried on along its arc of each ring that isn't drawn (`spans`: its first and last rows), on
    each side whose kerb the kerb plan's gap there cut (`kerbs.BLOCK_MARGIN_M`): a full-height kerb within
    KERB_NEAR_M of both ends of the arc. Between them the footpath is the nearer end's. `kerbs` as it was if there's
    none such."""
    if kerbs is None or not spans:
        return kerbs
    s = np.asarray(s, float)
    n = len(s)
    near = max(int(round(KERB_NEAR_M / (float(s[1] - s[0]) if n > 1 else 1.0))), 1)
    own = [{x: np.asarray(v[x]).copy() for x in "LR"} for v in (kerbs.k, kerbs.path, kerbs.paved, kerbs.concrete)]
    filled = False
    for a, b in spans:
        for x in "LR":
            up = [i for i in range(max(a - near, 0), a + 1) if kerbs.k[x][i] >= 0.99]
            down = [i for i in range(b, min(b + near, n - 1) + 1) if kerbs.k[x][i] >= 0.99]
            if not up or not down or kerbs.k[x][up[-1]:down[0] + 1].min() >= 0.99:
                continue
            filled = True
            i0, i1 = up[-1], down[0]
            rows = np.arange(i0 + 1, i1)
            nearer = np.where(rows - i0 <= i1 - rows, i0, i1)
            own[0][x][rows] = 1.0
            for mine in own[1:]:
                mine[x][rows] = mine[x][nearer]
    return kerbs_core.Kerbs(*own) if filled else kerbs


def kerbed(r: dict) -> bool:
    """Whether a ring is kerbed (`kerb_fill`)."""
    return bool(r.get("kerb"))


def ring_kerbs(r: dict, n_rows: int) -> "kerbs_core.Kerbs | None":
    """A kerbed ring's kerb along its own ribbon, row by row (`kerbs.Kerbs`): full height on its outer side, its
    footpath the record's; none on its island side. None for a ring not kerbed."""
    kb = r.get("kerb")
    if not kb:
        return None
    island = "L" if r["island_side"] == "left" else "R"
    outer = "R" if island == "L" else "L"
    zero, one = np.zeros(n_rows), np.ones(n_rows)
    k = {outer: one, island: zero}
    path = {outer: np.full(n_rows, float(kb["path_m"])), island: zero}
    paved = {outer: np.full(n_rows, float(kb["paved_m"])), island: zero}
    concrete = {outer: np.full(n_rows, bool(kb["concrete"])), island: np.zeros(n_rows, bool)}
    return kerbs_core.Kerbs(k, path, paved, concrete)


def exit_ramps(r: dict) -> dict:
    """A pram ramp on each kerb return of a kerbed ring's exits (`core.pram_ramps`, as a kerbed side road's), by
    (junction, flare): its centre's distance along the flare's planned points. None for a ring not kerbed."""
    from mapcreator.core import pram_ramps

    if not r.get("kerb"):
        return {}
    out = {}
    for st in r.get("exits") or []:
        for name in ("upstream", "downstream"):
            c = pram_ramps.return_centre(np.asarray(st["flares"][name]["points"], float)[:, :2])
            if c is not None:
                out[(st["junction"], name)] = c
    return out


def crossing_stations(rings: list[dict], s: np.ndarray, xy: np.ndarray) -> list[tuple[str, float]]:
    """Where a kerbed ring's crossings of the route's own legs meet the route's kerb opposite the ring: for each end's
    outer flare (the kerb return from the approach to the ring), its pram ramp's station along the road (`return_row`
    on its planned points), on the road's outer side. The return's own ramp is drawn with the ring (`build`); this one
    is planned with the route's (`pram_ramps.plan(rings=)`)."""
    from mapcreator.core import pram_ramps

    s, xy = np.asarray(s, float), np.asarray(xy, float)
    tree = cKDTree(xy)
    out = []
    for r in rings:
        if not r.get("kerb"):
            continue
        outer = "L" if r["island_side"] == "right" else "R"
        split_ends = {sp["end"] for sp in r.get("splitters") or []}
        for end in r["ends"]:
            if end["end"] in split_ends:  # its outer flare is a splitter island's nose, not a kerb return
                continue
            for f in end["flares"].values():
                if f["island"]:
                    continue
                pts = np.asarray(f["points"], float)[:, :2]
                d = pram_ramps.along(pts)
                c = pram_ramps.return_row(d)
                if c is None:
                    continue
                out.append((outer, float(s[int(tree.query(pts[c])[1])])))
    return sorted(out, key=lambda v: v[1])


# -- the meshes -------------------------------------------------------------------------------------------------------

@dataclass
class Built:
    """The rings' meshes, and what the road and the terrain need to make room for them."""
    meshes: list[Mesh]
    cut: dict[str, np.ndarray]  # the road's verge and skirt quads taken out, per side
    edge_break: dict[str, np.ndarray]  # the road's rows whose edge line breaks, per side
    ribbons: list[mesh.Ribbon]
    ribbon_cuts: list
    open_last: list[bool]
    patches: list[np.ndarray]
    edges: list[tuple[np.ndarray, np.ndarray]]
    interior: set
    stats: dict


def _strip(rr: mesh.Ribbon, island: str) -> mesh.Ribbon:
    """A ring's ribbon less its verge and skirt on the island's side: the island meets its road's edge there."""
    rc = rr.road_cols
    if island == "R":
        keep = slice(0, rc.stop)
        return mesh.Ribbon(rr.e[:, keep], rr.n[:, keep], rr.h[:, keep], rc, rr.left_cols, slice(rc.stop - 1, rc.stop))
    off = rc.start
    keep = slice(off, rr.e.shape[1])
    return mesh.Ribbon(rr.e[:, keep], rr.n[:, keep], rr.h[:, keep], slice(0, 5), slice(0, 1),
                       slice(rr.right_cols.start - off, rr.right_cols.stop - off))


def _idw(points: np.ndarray, heights: np.ndarray, at: np.ndarray, power: float = 2.0) -> np.ndarray:
    """Heights at `at` interpolated from scattered `points` by inverse distance (the island's base, from its edge)."""
    if not len(at):
        return np.zeros(0)
    d = np.hypot(at[:, None, 0] - points[None, :, 0], at[:, None, 1] - points[None, :, 1])
    w = 1.0 / np.maximum(d, 1e-3) ** power
    return (w * heights[None, :]).sum(axis=1) / w.sum(axis=1)


def _cdt(outer: np.ndarray, holes: list[np.ndarray]) -> np.ndarray:
    """Triangles over a polygon with holes, using only its own vertices (outer, then each hole's, in order)."""
    pts = np.vstack([outer] + holes)
    index = {(float(x), float(y)): i for i, (x, y) in enumerate(pts.tolist())}
    poly = shapely.Polygon(outer, holes)
    out = []
    for g in shapely.get_parts(shapely.constrained_delaunay_triangles(poly)):
        corners = np.asarray(g.exterior.coords)[:3]
        tri = [index.get((float(x), float(y))) for x, y in corners.tolist()]
        if None not in tri:
            out.append(tri)
    return np.array(out, dtype=np.int64).reshape(-1, 3)


def _densify(points: np.ndarray, step: float = 1.0) -> np.ndarray:
    """A closed ring's points (not repeated), no two further apart than `step`."""
    closed = np.vstack([points, points[:1]])
    out = []
    for a, b in zip(closed[:-1], closed[1:]):
        k = max(int(math.ceil(float(np.hypot(*(b - a))) / step)), 1)
        out.append(a + (b - a) * (np.arange(k) / k)[:, None])
    return np.vstack(out)


def _inset(poly: shapely.Geometry, by: float) -> list[shapely.Polygon]:
    """A polygon's parts `by` metres inside it, the biggest first, leaving out slivers."""
    inner = poly.buffer(-by, join_style="mitre", mitre_limit=2.0)
    return [p for p in sorted(shapely.get_parts(inner), key=lambda g: -g.area) if p.area > 1.0] \
        if not inner.is_empty else []


def _band(outer: np.ndarray, outer_h: np.ndarray, parts: list[shapely.Polygon], heights_in, frame: LocalFrame):
    """The concrete band between a ring of points (in order, with their heights) and the inset `parts` inside it:
    (piece, the parts' rings densified to 1 m, their heights from `heights_in(points)`), or None if it can't be
    triangulated over exactly those points."""
    rings = [_densify(np.asarray(p.exterior.coords)[:-1], 1.0) for p in parts]
    hs = [heights_in(r) for r in rings]
    tri = _cdt(outer, rings)
    if not len(tri):
        return None
    xy = np.vstack([outer] + rings)
    h = np.concatenate([outer_h] + hs)
    uv = frame.to_ac(xy[:, 0], xy[:, 1], h)[:, [0, 2]] / KERB_TILE_M
    return (np.column_stack([xy, h]), uv, tri), rings, hs


def _island(boundary: np.ndarray, heights: np.ndarray, frame: LocalFrame, apron_m: float = ISLAND_APRON_M):
    """The island's apron (a concrete band ISLAND_APRON_M wide, flush with the road's edge and falling
    ISLAND_APRON_FALL inwards), its kerb (a band ISLAND_KERB_W wide rising ISLAND_KERB_H) and its grass inside, domed
    gently: (concrete pieces, grass pieces), each (positions, uv, triangles) in region axes, each sharing the next's
    edge exactly. The apron narrows, to none, on an island too small for it. (None, None) if there's no room inside
    the kerb."""
    poly = shapely.Polygon(boundary)
    apron = apron_m
    while apron > 0.1 and not _inset(poly, apron + ISLAND_KERB_W + ISLAND_POINT_CLEAR_M):
        apron /= 2
    concrete = []
    if apron > 0.1:
        fall = ISLAND_APRON_FALL * apron
        got = _band(boundary, heights, _inset(poly, apron), lambda r: _idw(boundary, heights, r) - fall, frame)
        if got is None:
            return None, None
        piece, feet, feet_h = got
        concrete.append(piece)
        bases = list(zip(_inset(poly, apron), feet, feet_h))
    else:
        bases = [(poly, boundary, heights)]
    parts, rings, tops = [], [], []
    for base, ring, ring_h in bases:
        inner = _inset(base, ISLAND_KERB_W)
        if not inner:
            continue
        got = _band(ring, ring_h, inner, lambda r, ring=ring, ring_h=ring_h: _idw(ring, ring_h, r) + ISLAND_KERB_H,
                    frame)
        if got is None:
            return None, None
        concrete.append(got[0])
        parts += inner
        rings += got[1]
        tops += got[2]
    if not parts:
        return None, None
    grass = []
    for p, ring, top in zip(parts, rings, tops):
        minx, miny, maxx, maxy = p.bounds
        gx, gy = np.meshgrid(np.arange(minx, maxx, ISLAND_LATTICE_M), np.arange(miny, maxy, ISLAND_LATTICE_M))
        lattice = np.column_stack([gx.ravel(), gy.ravel()])
        shapely.prepare(p)
        lattice = lattice[shapely.contains_xy(p, lattice[:, 0], lattice[:, 1])]
        dist = cKDTree(ring).query(lattice)[0] if len(lattice) else np.zeros(0)
        lattice, dist = lattice[dist >= ISLAND_POINT_CLEAR_M], dist[dist >= ISLAND_POINT_CLEAR_M]
        h_lat = _idw(ring, top, lattice) + np.minimum(DOME_GRADE * dist, DOME_MAX_M)
        t = stubs._triangulate(ring, lattice.reshape(-1, 2))
        xy = np.vstack([ring, lattice]) if len(lattice) else ring
        h = np.concatenate([top, h_lat])
        grass.append((np.column_stack([xy, h]), frame.to_ac(xy[:, 0], xy[:, 1], h)[:, [0, 2]] / 6.0, t))
    return concrete, grass


def _rng(a: int, b: int) -> range:
    """Rows a to b inclusive, either way."""
    return range(a, b + 1) if b >= a else range(a, b - 1, -1)


def _splitter_pieces(sp: dict, flare, rb: mesh.Ribbon, edge_col: int, rr: mesh.Ribbon, ring_col: int,
                     frame: LocalFrame, material: str):
    """A splitter's meshes from its plan (`_splitter`): its island, a kerbed, raised island as the ring's is but with
    no apron (`_island`), and the other carriageway, plain surface triangulated over its outline and its centreline,
    every vertex where they meet the road, the ring and the end's outer flare (`flare`, as `_throat` gives it) shared
    exactly. Returns (kerb pieces, grass pieces, carriageway piece, its material, both outlines, (its outer edge
    facing the terrain, heights)), or None if a piece can't be triangulated."""
    rf, (rn, rm), (ji, jo) = int(sp["flare_row"]), sp["road_rows"], sp["ring_rows"]
    ring_end = 0 if sp["end"] == "leaving" else rr.e.shape[0] - 1

    def road(a, b):
        k = list(_rng(int(a), int(b)))
        return np.column_stack([rb.e[k, edge_col], rb.n[k, edge_col]]), rb.h[k, edge_col]

    def ring(a, b):
        k = list(_rng(int(a), int(b)))
        return np.column_stack([rr.e[k, ring_col], rr.n[k, ring_col]]), rr.h[k, ring_col]

    inner = np.asarray(sp["inner"], float)
    outer = np.asarray(sp["outer"], float)
    _, _, fxy, fh, _ = flare  # from the road's edge to the ring's
    parts = [road(rf, rn), (inner[::-1][1:-1, :2], inner[::-1][1:-1, 2]), ring(ji, ring_end),
             (fxy[::-1][1:-1], fh[::-1][1:-1])]
    ixy, ih = stubs._dedupe(np.vstack([p for p, _ in parts]), np.concatenate([h for _, h in parts]))
    parts = [road(rn, rm), (outer[::-1][1:-1, :2], outer[::-1][1:-1, 2]), ring(jo, ji),
             (inner[1:-1, :2], inner[1:-1, 2])]
    pxy, ph = stubs._dedupe(np.vstack([p for p, _ in parts]), np.concatenate([h for _, h in parts]))
    for xy in (ixy, pxy):
        if not shapely.Polygon(xy).is_valid:
            return None
    concrete, grass = _island(ixy, ih, frame, apron_m=0.0)
    if concrete is None:
        return None
    centre = np.asarray(sp["centre"], float).reshape(-1, 3)
    tri = stubs._triangulate(pxy, centre[:, :2])
    if not len(tri):
        return None
    pts = np.vstack([pxy, centre[:, :2]]) if len(centre) else pxy
    hts = np.concatenate([ph, centre[:, 2]])[:len(pts)]
    u0, u1 = stubs.THROAT_U[material]
    band = (u1 - u0) * stubs.TEXTURE_WIDTH_M[material]
    tile = textures.GRAVEL_TILE_M if sec.is_unsealed(sec.STYLES.index(material)) else textures.ROAD_TILE_M
    o = outer[0, :2]
    d = outer[-1, :2] - o
    d /= max(float(np.hypot(*d)), 1e-9)
    along, lateral = (pts - o) @ d, (pts - o) @ np.array([-d[1], d[0]])
    uv = np.column_stack([u0 + (u1 - u0) * stubs._tri_wave(lateral / band), along / tile])
    face = (outer[:, :2].copy(), outer[:, 2].copy())
    face[0][0], face[1][0] = ring(jo, jo)[0][0], ring(jo, jo)[1][0]
    face[0][-1], face[1][-1] = road(rm, rm)[0][0], road(rm, rm)[1][0]
    return concrete, grass, (np.column_stack([pts, hts]), uv, tri), material, [ixy, pxy], face


def _throat(end: dict, rb: mesh.Ribbon, side: str, rr: mesh.Ribbon, row: int, cols: list[int], material: str):
    """An end's throat, as a side road's (`stubs.build`): the road's edge vertices across its mouth, its flares, the
    ring's ribbon's row where the ribbon starts (`row`; `cols`, its road's columns from the end's left to its right,
    looking along the end), and the end's own cross-section inside. Returns (piece, boundary ring, its two flares as
    (es, road row, points, heights, island side)), or None."""
    a, b = end["mouth"]["rows"]
    edge_col = rb.road_cols.start if side == "L" else rb.road_cols.stop - 1
    main_edge = np.column_stack([rb.e[a:b + 1, edge_col], rb.n[a:b + 1, edge_col]])
    main_edge_h = rb.h[a:b + 1, edge_col]
    flares = {}
    for name in ("upstream", "downstream"):
        f = end["flares"][name]
        es = 1.0 if f["stub_side"] == "left" else -1.0
        pts = np.asarray(f["points"], float)
        fxy, fh = pts[:, :2].copy(), pts[:, 2].copy()
        mrow = a if name == "upstream" else b
        fxy[0], fh[0] = (rb.e[mrow, edge_col], rb.n[mrow, edge_col]), rb.h[mrow, edge_col]
        cc = cols[0] if es > 0 else cols[-1]
        fxy[-1], fh[-1] = (rr.e[row, cc], rr.n[row, cc]), rr.h[row, cc]
        fxy, fh = stubs._dedupe(fxy, fh)
        flares[name] = (es, mrow, fxy, fh, bool(f["island"]))
    across = np.array([(rr.e[row, cc], rr.n[row, cc], rr.h[row, cc]) for cc in cols])
    if flares["downstream"][0] < 0:
        across = across[::-1]
    down, up = flares["downstream"], flares["upstream"]
    ring = np.vstack([main_edge, down[2][1:], across[1:-1, :2], up[2][::-1][:-1]])
    ring_h = np.concatenate([main_edge_h, down[3][1:], across[1:-1, 2], up[3][::-1][:-1]])
    poly = shapely.Polygon(ring)
    if not poly.is_valid:
        return None
    shapely.prepare(poly)
    boundary = poly.exterior
    r = end["rows"]
    xy = np.asarray(r["xy"], float)
    z, zl, zr = (np.asarray(r[k], float) for k in ("z", "z_left", "z_right"))
    hd, half = np.asarray(r["heading"], float), np.asarray(r["half_m"], float)
    k_first = int(end["ribbon_from_m"])
    inner, inner_h = [], []
    for kk in range(1, k_first):
        nrm = cl.normals(np.array([hd[kk]]))[0]
        for t in (1.0, 0.5, 0.0, -0.5, -1.0):
            p = xy[kk] + nrm * t * half[kk]
            if poly.contains(shapely.Point(p)) and boundary.distance(shapely.Point(p)) >= stubs.STEINER_CLEAR_M:
                inner.append(p)
                inner_h.append(z[kk] + ((zl[kk] if t > 0 else zr[kk]) - z[kk]) * abs(t))
    inner = np.array(inner).reshape(-1, 2)
    tri = stubs._triangulate(ring, inner)
    pts = np.vstack([ring, inner])
    hts = np.concatenate([ring_h, np.asarray(inner_h, float)])
    u0, u1 = stubs.THROAT_U[material]
    band = (u1 - u0) * stubs.TEXTURE_WIDTH_M[material]
    tile = textures.GRAVEL_TILE_M if sec.is_unsealed(sec.STYLES.index(material)) else textures.ROAD_TILE_M
    o, h0 = xy[k_first], float(hd[k_first])
    along = (pts - o) @ np.array([math.cos(h0), math.sin(h0)])
    lateral = (pts - o) @ np.array([-math.sin(h0), math.cos(h0)])
    uv = np.column_stack([u0 + (u1 - u0) * stubs._tri_wave(lateral / band), along / tile])
    return (np.column_stack([pts, hts]), uv, tri), ring, (up, down)


def _flare_verge(rb: mesh.Ribbon, side: str, rr: mesh.Ribbon, row: int, verge_col: int, flare,
                 kerb: tuple[float, float, float] | None = None, ramp: bool = True):
    """A mown verge along an outer flare, from the road's verge vertex at its tangent row to the ring's (`verge_col`)
    at its row, as a side road's (`stubs.build`). Returns (piece, patch ring, outer edge points, their heights, None,
    None). On a kerbed ring (`kerb`: the road's kerb weight and paved footpath at the flare's road row, and the ring's
    paved footpath) the flare is a kerb return, as a kerbed side road's is (`stubs._flare_verge`): the piece is None,
    the fifth item the kerb's columns (`kerbs.columns`) round it from the road's kerb to the ring's, the footpath
    carried round between them, and the last item its pram ramp's weight per point (`pram_ramps.return_row`, the
    crossing of the road's leg), or None where the return is too short for one or `ramp` is False."""
    _, mrow, fxy, fh, _ = flare
    edge_col = rb.road_cols.start if side == "L" else rb.road_cols.stop - 1
    main_verge = edge_col - 1 if side == "L" else edge_col + 1
    outer_main = np.array([rb.e[mrow, main_verge], rb.n[mrow, main_verge]])
    outer_ring = np.array([rr.e[row, verge_col], rr.n[row, verge_col]])
    w0 = float(np.hypot(*(outer_main - fxy[0])))
    w1 = float(np.hypot(*(outer_ring - fxy[-1])))
    tang = np.gradient(fxy, axis=0)
    tang /= np.maximum(np.hypot(*tang.T), 1e-9)[:, None]
    perp = np.column_stack([-tang[:, 1], tang[:, 0]])
    if perp[0] @ (outer_main - fxy[0]) < 0:
        perp = -perp
    frac = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(fxy, axis=0).T))])
    frac /= max(frac[-1], 1e-9)
    outer = fxy + perp * (w0 + (w1 - w0) * frac)[:, None]
    outer_h = fh - mesh.VERGE_M * mesh.VERGE_FALL
    if kerb is not None:
        k_main, paved_main, paved_ring = kerb
        k = k_main + (1.0 - k_main) * frac
        k[0], k[-1] = k_main, 1.0  # exactly the road's and the ring's own, so their vertices are shared
        w = w0 + (w1 - w0) * frac
        behind = kerbs_core.RAMP_RISE_M + kerbs_core.PATH_FALL * np.maximum(w - kerbs_core.KC_WIDTH_M, 0.0)
        outer_h = fh + k * behind - (1 - k) * w * mesh.VERGE_FALL
    outer[0], outer_h[0] = outer_main, rb.h[mrow, main_verge]
    outer[-1], outer_h[-1] = outer_ring, rr.h[row, verge_col]
    if kerb is not None:
        from mapcreator.core import pram_ramps

        paved = paved_main + (paved_ring - paved_main) * frac
        room = np.hypot(*(outer - fxy).T) - kerbs_core.CHANNEL_M
        # Paved to within a few centimetres of the outer edge is paved to it: no sliver of grass between.
        paved = np.where(paved > room - 0.05, np.maximum(room, paved), paved)
        paved[0], paved[-1] = paved_main, paved_ring
        p = None
        if k_main >= 0.99 and ramp:
            c = pram_ramps.return_row(pram_ramps.along(fxy))
            if c is not None:
                p = kerbs_core.pram_weights(pram_ramps.along(fxy), [c])
        cols = kerbs_core.columns(np.column_stack([fxy, fh]), np.column_stack([outer, outer_h]), k,
                                  np.zeros(len(fxy)), paved, p)
        patch = mesh.strip_patch([c[:, :2] for c in (cols.lip, cols.back, cols.paved, cols.out)])
        return None, patch, outer, outer_h, cols, p
    strip_xy = np.stack([fxy, outer], axis=1)
    strip_h = np.stack([fh, outer_h], axis=1)
    piece = (np.column_stack([strip_xy.reshape(-1, 2), strip_h.ravel()]), None, mesh._grid_triangles(len(fxy), 2))
    return piece, mesh.strip_patch([fxy, outer]), outer, outer_h, None, None


def build(rings: list[dict], rb: mesh.Ribbon, s: np.ndarray, frame: LocalFrame, dem_sample, *, skirt: bool,
          others: np.ndarray, kerbs: "kerbs_core.Kerbs | None" = None) -> Built:
    """The rings' meshes from the plan (`plan`): each ring's ribbon, throats, outer flares' verges, island and kerb, and
    its exits' stubs; the road's cut and edge break; and the pieces the terrain leaves room for. `rb` is the road's
    ribbon, `s` its stations, `others` every other centreline point the rings' skirts stop short of (the road's and
    its stubs'). With `skirt` False (ground classes) the ring's verge mesh is the 2 m verge alone, and its skirt goes
    with the terrain, as the road's does. A kerbed ring (`kerb_fill`) has a kerb and footpath along its outer edge in
    place of the verge (`kerbs.add_strip`, meshes tagged `RB<k>_`), kerb returns with pram ramps round its outer flares,
    joined to the road's kerb (`kerbs`, the route's as the mesh stage builds them), and its exits kerbed as side
    roads are, with ramps on their returns."""
    rows = len(s)
    cut = {"L": np.zeros(rows - 1, bool), "R": np.zeros(rows - 1, bool)}
    edge_break = {"L": np.zeros(rows, bool), "R": np.zeros(rows, bool)}
    meshes: list[Mesh] = []
    ribbons, ribbon_cuts, open_last, patches, edges = [], [], [], [], []
    interior: set = set()
    others = np.asarray(others, float).reshape(-1, 2)
    kerb_returns = kerb_ramps = 0
    for r in rings:
        side = "L" if r["island_side"] == "left" else "R"
        outer = "R" if side == "L" else "L"
        a, b = r["mouth"]["rows"]
        cut[side][a:b] = True
        edge_break[side][a + 1:b] = True
        splitters = {sp["end"]: sp for sp in r.get("splitters") or []}
        for sp in splitters.values():  # the road's verge comes out, and its edge line breaks, to where each merges
            lo, hi = sorted((int(sp["flare_row"]), int(sp["road_rows"][1])))
            cut[side][lo:hi] = True
            edge_break[side][lo:hi + 1] = True
        c_ring, sec_ring = ribbon_arrays(r)
        xy, hd = c_ring["xy"], c_ring["heading"]
        rest = centres([q for q in rings if q is not r])
        ex = r.get("exits") or []
        exit_pts = np.vstack([stubs._centre(st) for st in ex]) if ex else np.zeros((0, 2))
        cap_l, cap_r = stubs.side_caps(xy, cl.normals(hd), np.vstack([others, rest, exit_pts]), stubs.REACH_M)
        half = sec_ring["half_left"]
        kb = ring_kerbs(r, len(xy))  # a town roundabout's kerb and footpath on its outer edge (`kerb_fill`)
        full = mesh.build_ribbon(xy, c_ring["z"], hd, c_ring["curvature"], half, half, sec_ring["slope_left"],
                                 sec_ring["slope_right"], dem_sample, skirt_cap_l=cap_l, skirt_cap_r=cap_r,
                                 **(kb.ribbon() if kb is not None else {}))
        rr = _strip(full, side)
        n_rows = rr.e.shape[0]
        # Its exits, leaving the ring as side roads leave the road.
        ex_built = (stubs.build(ex, rr, c_ring["s"], frame, dem_sample, skirt=skirt,
                                main_xy=np.vstack([xy, others, rest]), name_tag=f"R{r['id']}_", kerbs=kb,
                                pram=exit_ramps(r) or None) if ex else None)
        ring_cut = ex_built.cut if ex_built is not None else {"L": np.zeros(n_rows - 1, bool),
                                                              "R": np.zeros(n_rows - 1, bool)}
        ring_cut = {k: np.asarray(v, bool).copy() for k, v in ring_cut.items()}
        eb = {"L": np.zeros(n_rows, bool), "R": np.zeros(n_rows, bool)}
        if ex_built is not None:
            eb[outer] |= ex_built.edge_break[outer]
        for sp in splitters.values():  # the ring's outer verge comes out from its end to the carriageway's far edge
            jo = int(sp["ring_rows"][1])
            if sp["end"] == "leaving":
                ring_cut[outer][:jo] = True
                eb[outer][:jo + 1] = True
            else:
                ring_cut[outer][jo:] = True
                eb[outer][jo:] = True
        eb[side][:] = True  # no edge line on the island's side
        style = sec_ring["style"]
        kerb_pieces = kerbs_core.Pieces.empty()
        kerb_q = None
        if kb is not None:  # nor where a kerb runs (a town street's channel is its edge)
            eb[outer][:] = True
            kerb_q = {outer: ~np.asarray(ring_cut[outer], bool), side: np.zeros(n_rows - 1, bool)}
            zero = np.zeros(n_rows)
            cols_k = kerbs_core.ribbon_columns(rr, outer, kb.k[outer], zero, kb.paved[outer])
            kerbs_core.add_strip(kerb_pieces, cols_k, kerb_q[outer], np.asarray(c_ring["s"], float),
                                 np.zeros(n_rows - 1, int), np.full(n_rows - 1, bool(kb.concrete[outer][0])))
        meshes += mesh.ribbon_meshes(rr, c_ring["s"], frame, style=style, skirt=skirt, cut=ring_cut, edge_break=eb,
                                     name_prefix=f"RB{r['id']}_", kerb=kerb_q)
        ribbons.append(rr)
        ribbon_cuts.append(ring_cut)
        open_last.append(True)
        island_col = rr.road_cols.stop - 1 if side == "R" else rr.road_cols.start
        outer_verge = rr.road_cols.start - 1 if side == "R" else rr.road_cols.stop
        interior |= {(float(e), float(n)) for e, n in zip(rr.e[:, island_col], rr.n[:, island_col])}
        if ex_built is not None:
            meshes += ex_built.meshes
            ribbons += ex_built.footprint.ribbons
            ribbon_cuts += [None] * len(ex_built.footprint.ribbons)
            open_last += [False] * len(ex_built.footprint.ribbons)
            patches += ex_built.footprint.patches
            edges += ex_built.footprint.edges
        # The two throats, and the verges along the outer flares.
        roads, grass, island_flares, split_flares = [], [], [], {}
        cols = list(range(rr.road_cols.start, rr.road_cols.stop))
        for end, row, looking in ((r["ends"][0], 0, cols), (r["ends"][1], n_rows - 1, cols[::-1])):
            material = sec.STYLES[int(style[row])]
            got = _throat(end, rb, side, rr, row, looking, material)
            if got is None:
                raise RingFault(r["id"], f"its {end['end']} end's throat isn't a simple polygon")
            piece, ring_pts, flares = got
            roads.append((material, piece))
            patches.append(ring_pts)
            for fl in flares:
                if fl[4]:
                    island_flares.append(fl)
                    continue
                if end["end"] in splitters:  # the splitter island's nose: no verge, no kerb return
                    split_flares[end["end"]] = fl
                    continue
                ret = None
                if kb is not None:  # a kerb return, from the road's kerb to the ring's
                    mrow = fl[1]
                    ret = ((float(kerbs.k[side][mrow]), float(kerbs.paved[side][mrow])) if kerbs is not None
                           else (1.0, float(kb.paved[outer][0]))) + (float(kb.paved[outer][0]),)
                vpiece, vpatch, vout, vout_h, cols_f, p_f = _flare_verge(rb, side, rr, row, outer_verge, fl, ret)
                if cols_f is None:
                    grass.append(vpiece)
                else:
                    fxy = cols_f.lip[:, :2]
                    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(fxy, axis=0).T))])
                    q = np.ones(len(fxy) - 1, bool)
                    kerbs_core.add_strip(kerb_pieces, cols_f, q, along, np.zeros(len(q), int),
                                         np.full(len(q), bool(kb.concrete[outer][0])), p_f)
                    kerb_returns += 1
                    kerb_ramps += int(p_f is not None)
                patches.append(vpatch)
                edges.append((vout, vout_h))
        for material in sorted({mat for mat, _ in roads}):
            key = sec.mesh_key(sec.STYLES.index(material))
            letter = "N" if material in ("road_plain", "gravel_narrow", "dirt_narrow") else ""
            meshes += mesh.soup_meshes(f"{key}_RB{r['id']}_T{letter}", material,
                                       [p for mat, p in roads if mat == material], frame)
        grass = [(p, frame.to_ac(p[:, 0], p[:, 1], p[:, 2])[:, [0, 2]] / 6.0, t) for p, _, t in grass]
        # The island: the road's island-side edge, the leaving end's island flare, the ring's inner edge, and the
        # joining end's island flare, every vertex shared with the meshes it meets.
        r_from, r_to = r["island"]["mainline_rows"]
        edge_col = rb.road_cols.start if side == "L" else rb.road_cols.stop - 1
        fl_leave = next(f for f in island_flares if f[1] == r_to)
        fl_join = next(f for f in island_flares if f[1] == r_from)
        bxy = np.vstack([np.column_stack([rb.e[r_from:r_to + 1, edge_col], rb.n[r_from:r_to + 1, edge_col]]),
                         fl_leave[2][1:-1], np.column_stack([rr.e[:, island_col], rr.n[:, island_col]]),
                         fl_join[2][::-1][1:-1]])
        bh = np.concatenate([rb.h[r_from:r_to + 1, edge_col], fl_leave[3][1:-1], rr.h[:, island_col],
                             fl_join[3][::-1][1:-1]])
        bxy, bh = stubs._dedupe(bxy, bh)
        if np.hypot(*(bxy[-1] - bxy[0])) < 1e-6:
            bxy, bh = bxy[:-1], bh[:-1]
        concrete, island_grass = _island(bxy, bh, frame)
        if concrete is None:
            raise RingFault(r["id"], "no room for its island inside the kerb")
        meshes += mesh.soup_meshes(f"1ROAD_RB{r['id']}_K", KERB_MATERIAL, concrete, frame)
        # The splitter islands and the carriageways beside them (`_splitter`).
        ring_oc = rr.road_cols.start if side == "R" else rr.road_cols.stop - 1
        split_kerb, split_roads = [], []
        for which, sp in splitters.items():
            got = _splitter_pieces(sp, split_flares[which], rb, edge_col, rr, ring_oc, frame,
                                   sec.STYLES[int(style[0 if which == "leaving" else n_rows - 1])])
            if got is None:
                raise RingFault(r["id"], f"its {which} splitter isn't simple", splitter=which)
            concrete_s, grass_s, paved_piece, material, outlines, face = got
            split_kerb += concrete_s
            island_grass += grass_s
            split_roads.append((material, paved_piece))
            patches += outlines
            # Along its outer edge, from the road to the ring, a mown verge as along a flare, or on a kerbed ring a
            # kerb and footpath joining the road's to the ring's (no pram ramp).
            rm, jo = int(sp["road_rows"][1]), int(sp["ring_rows"][1])
            along = (None, rm, face[0][::-1], face[1][::-1], False)
            ret = None
            if kb is not None:
                ret = ((float(kerbs.k[side][rm]), float(kerbs.paved[side][rm])) if kerbs is not None
                       else (1.0, float(kb.paved[outer][0]))) + (float(kb.paved[outer][0]),)
            vpiece, vpatch, vout, vout_h, cols_f, p_f = _flare_verge(rb, side, rr, jo, outer_verge, along, ret,
                                                                     ramp=False)
            if cols_f is None:
                grass.append((vpiece[0], frame.to_ac(*vpiece[0].T)[:, [0, 2]] / 6.0, vpiece[2]))
            else:
                fxy = cols_f.lip[:, :2]
                dd = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(fxy, axis=0).T))])
                q = np.ones(len(fxy) - 1, bool)
                kerbs_core.add_strip(kerb_pieces, cols_f, q, dd, np.zeros(len(q), int),
                                     np.full(len(q), bool(kb.concrete[outer][0])), None)
            patches.append(vpatch)
            edges.append((vout, vout_h))
        for material in sorted({mat for mat, _ in split_roads}):
            key = sec.mesh_key(sec.STYLES.index(material))
            letter = "N" if material in ("road_plain", "gravel_narrow", "dirt_narrow") else ""
            meshes += mesh.soup_meshes(f"{key}_RB{r['id']}_S{letter}", material,
                                       [p for mat, p in split_roads if mat == material], frame)
        if split_kerb:
            meshes += mesh.soup_meshes(f"1ROAD_RB{r['id']}_SK", KERB_MATERIAL, split_kerb, frame)
        if kb is not None:
            meshes += kerbs_core.meshes(kerb_pieces, frame, tag=f"RB{r['id']}_")
        meshes += mesh.soup_meshes(f"1GRASS_RB{r['id']}_I", "grass", island_grass + grass, frame)
        patches.append(bxy)
    stats = {"rings": len(rings), "exits": len(exit_stubs(rings)), "meshes": len(meshes),
             "vertices": int(sum(len(m.positions) for m in meshes)),
             "triangles": int(sum(len(m.triangles) for m in meshes))}
    if any(kerbed(r) for r in rings):
        stats["kerbed"] = sum(kerbed(r) for r in rings)
        stats["kerb_returns"] = kerb_returns
        stats["pram_ramps_on_returns"] = kerb_ramps
    return Built(meshes, cut, edge_break, ribbons, ribbon_cuts, open_last, patches, edges, interior, stats)


def footprint(stub_built, ring_built: Built, cut: dict) -> mesh.Footprint:
    """The terrain's footprint with the side roads' stubs (`stubs.Built`, or None) and the rings together. `cut` is the
    road's verge and skirt quads taken out for both."""
    sb = stub_built.footprint if stub_built is not None else mesh.Footprint(cut, [], [], [])
    return mesh.Footprint(cut, sb.ribbons + ring_built.ribbons, sb.patches + ring_built.patches,
                          sb.edges + ring_built.edges,
                          ribbon_cuts=[None] * len(sb.ribbons) + ring_built.ribbon_cuts,
                          open_last=[False] * len(sb.ribbons) + ring_built.open_last,
                          interior=ring_built.interior)


# -- checking them as built -------------------------------------------------------------------------------------------

def checks(rings: list[dict], c, section, frame: LocalFrame) -> list:
    """Each ring as the validator's stub checks see it (`validate.stub_check`, `validate.stub_failures`), keyed
    ("ring", id, part): each end shaped as a stub on the road; the ring's ribbon, drawn as road along its centreline
    with no hole round it; the island, with no hole in it; and each exit, a stub on the ring (keyed by its junction)."""
    from mapcreator.core import validate

    def ac(p):
        p = np.asarray(p, float).reshape(-1, 2)
        return frame.to_ac(p[:, 0], p[:, 1], np.zeros(len(p)))[:, [0, 2]]

    out = []
    no_seams = np.zeros((0, 2, 2))
    for r in rings:
        for end in r["ends"]:
            out.append((("ring", r["id"], end["end"]),
                        validate.stub_check(end, c["s"], c["xy"], c["heading"], section["half_left"],
                                            section["half_right"], frame)))
        rows = np.asarray(r["rows"]["xy"], float)
        out.append((("ring", r["id"], "ring"),
                    validate.StubCheck(shapely.Polygon(ac(r["outline"])).buffer(0), ac(rows[1:-1:2]), no_seams)))
        out.append((("ring", r["id"], "island"),
                    validate.StubCheck(shapely.Polygon(ac(r["island"]["outline"])).buffer(0), np.zeros((0, 2)),
                                       no_seams)))
        for sp in r.get("splitters") or []:
            for part in ("island", "paved"):
                out.append((("ring", r["id"], f"splitter_{sp['end']}_{part}"),
                            validate.StubCheck(shapely.Polygon(ac(sp[part])).buffer(0),
                                               ac(np.asarray(sp["centre"], float)[:, :2]) if part == "paved"
                                               else np.zeros((0, 2)), no_seams)))
        c_ring, sec_ring = ribbon_arrays(r)
        for st in r.get("exits") or []:
            out.append((st["junction"], validate.stub_check(st, c_ring["s"], c_ring["xy"], c_ring["heading"],
                                                            sec_ring["half_left"], sec_ring["half_right"], frame)))
    return out


class RingFault(ValueError):
    """A ring `build` can't draw as planned, or one of its splitters (its end): `settle` leaves that out."""

    def __init__(self, ring: int, why: str, splitter: str | None = None):
        super().__init__(f"roundabout {ring}: {why}")
        self.ring, self.why, self.splitter = ring, why, splitter


def settle(state: tuple[list[dict], list[dict]], build, check, rebuilds: int = 3, log=None):
    """`stubs.settle` with roundabouts: build with (stubs, rings), check, and build again without any stub, ring exit
    or ring the check finds faulty (a fault in a ring's end, ribbon or island leaves the whole ring out; its exits go
    with it; an exit's fault, only that exit), until nothing is. What `build` itself can't draw goes too (`RingFault`):
    a splitter and its carriageway, or the ring. After `rebuilds` rounds all of them go, so neither
    a side road nor a roundabout ever fails a build. Returns the stubs and rings kept, the last result, and what was
    left out: stubs.json's `skipped` records for the stubs, and roundabouts.json's for the rings and exits."""
    stubs_now, rings_now = state
    dropped_stubs: list[dict] = []
    dropped_rings: list[dict] = []

    def built(stubs_now, rings_now):
        while True:
            try:
                return rings_now, build((stubs_now, rings_now))
            except RingFault as fault:
                r = next(r for r in rings_now if r["id"] == fault.ring)
                gone = {"roundabout": r["id"], "name": r.get("name"), "reason": "build", "faults": [fault.why]}
                less = [sp for sp in r.get("splitters") or [] if sp["end"] != fault.splitter]
                if fault.splitter is not None and len(less) < len(r["splitters"]):
                    dropped_rings.append(gone | {"junction": next(sp["junction"] for sp in r["splitters"]
                                                                  if sp["end"] == fault.splitter)})
                    rings_now = [{**x, "splitters": less} if x is r else x for x in rings_now]
                else:
                    dropped_rings.append(gone)
                    rings_now = [x for x in rings_now if x is not r]
                if log is not None:
                    log.warning("part of %s left out: %s", r.get("label") or "a roundabout", fault.why)

    for attempt in range(rebuilds + 2):
        rings_now, result = built(stubs_now, rings_now)
        found = check((stubs_now, rings_now), result) if (stubs_now or rings_now) else {}
        if not found:
            return stubs_now, rings_now, result, dropped_stubs, dropped_rings
        bad_rings = {key[1] for key in found if isinstance(key, tuple)}
        for st in stubs_now:
            if st["junction"] in found:
                dropped_stubs.append({"junction": st["junction"], "name": st.get("name"), "reason": "build_check",
                                      "faults": found[st["junction"]]})
                if log is not None:
                    log.warning("side-road stub left out: %s (junction %s) at %.0f m: %s",
                                st.get("name") or "an unnamed road", st["junction"], st["station_m"],
                                ", ".join(found[st["junction"]]))
        kept_rings = []
        for r in rings_now:
            if r["id"] in bad_rings or attempt >= rebuilds:
                why = sorted({f"{key[2]}: {f}" for key, faults in found.items() if isinstance(key, tuple)
                              and key[1] == r["id"] for f in faults})
                dropped_rings.append({"roundabout": r["id"], "name": r.get("name"), "reason": "build_check",
                                      "faults": why})
                if log is not None:
                    log.warning("roundabout left as the route's arc alone: %s (%s)", r.get("label") or "unnamed",
                                "; ".join(why) or "gave up")
                continue
            ex_bad = [st for st in r.get("exits") or [] if st["junction"] in found]
            for st in ex_bad:
                dropped_rings.append({"roundabout": r["id"], "junction": st["junction"], "name": st.get("name"),
                                      "reason": "build_check", "faults": found[st["junction"]]})
                if log is not None:
                    log.warning("roundabout exit left out: %s (junction %s): %s", st.get("name") or "an unnamed road",
                                st["junction"], ", ".join(found[st["junction"]]))
            if ex_bad:
                r = {**r, "exits": [st for st in r["exits"] if st["junction"] not in found]}
            kept_rings.append(r)
        if attempt >= rebuilds:
            dropped_stubs += [{"junction": st["junction"], "name": st.get("name"), "reason": "build_check",
                               "faults": []} for st in stubs_now if st["junction"] not in found]
            stubs_now = []
        else:
            stubs_now = [st for st in stubs_now if st["junction"] not in found]
        rings_now = kept_rings
    rings_now, result = built(stubs_now, rings_now)
    return stubs_now, rings_now, result, dropped_stubs, dropped_rings


# -- the preview's warning --------------------------------------------------------------------------------------------

NEAR_RING_M = 40.0  # the route's tightest bend within this of a roundabout counts as the roundabout's


def smoothed(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The route as validation's route check reads it: the line smoothed as the profile stage smooths it
    (`centreline.smooth`), and the radius from its curvature every metre, smoothed as `ai_line.radius_of` smooths it.
    None if the line is too short to smooth. The whole route's line, never the stretch near a ring alone: how much the
    smoothing gives anywhere depends on all of it."""
    from mapcreator.core import ai_line

    try:
        line = cl.smooth(np.asarray(xy, float))
    except ValueError:
        return None
    return line.xy, ai_line.radius_of(line.curvature)


def tightest_near(xy: np.ndarray, from_m: float, to_m: float,
                  smooth: tuple[np.ndarray, np.ndarray] | None = None) -> float | None:
    """The route's tightest radius between `from_m` and `to_m` (and NEAR_RING_M either side) as validation judges it.
    `smooth`: `smoothed(xy)`, where it's already made. None if the line is too short to smooth."""
    smooth = smooth if smooth is not None else smoothed(xy)
    if smooth is None:
        return None
    line_xy, r = smooth
    raw = cl.cumulative(np.asarray(xy, float))
    # The smoothed line's stations drift a little from the routed line's: map the stretch across by projection.
    lo, hi = from_m - NEAR_RING_M, to_m + NEAR_RING_M
    pts = np.column_stack([np.interp([max(lo, 0.0), min(hi, raw[-1])], raw, xy[:, 0]),
                           np.interp([max(lo, 0.0), min(hi, raw[-1])], raw, xy[:, 1])])
    k = cKDTree(line_xy).query(pts)[1]
    a, b = int(min(k)), int(max(k))
    return float(r[a:b + 1].min()) if b > a else None


FIT_TOLERANCE = 0.05  # a fitted circle's points stay within this share of its radius of it, or it's no circle


def fit_radius(points: np.ndarray) -> float | None:
    """A circle's radius through points on an arc (least squares), or None: fewer than three, or no circle fits them
    (a straight line)."""
    p = np.asarray(points, float)
    if len(p) < 3:
        return None
    centre = p.mean(axis=0)
    q = p - centre
    a = np.column_stack([2 * q, np.ones(len(q))])
    if np.linalg.matrix_rank(a, tol=1e-6 * max(float(np.abs(q).max()), 1e-9)) < 3:
        return None
    rhs = (q * q).sum(axis=1)
    (cx, cy, c0), *_ = np.linalg.lstsq(a, rhs, rcond=None)
    r2 = c0 + cx * cx + cy * cy
    if r2 <= 0 or not np.isfinite(r2) or math.sqrt(r2) > 1000.0:
        return None
    r = math.sqrt(r2)
    if np.abs(np.hypot(q[:, 0] - cx, q[:, 1] - cy) - r).max() > FIT_TOLERANCE * r:
        return None
    return float(r)


def _distance(m: float) -> str:
    return f"{m:.0f} m" if m < 1000 else f"{m / 1000:.1f} km"


def preview_notes(xy: np.ndarray, rings: list[dict]) -> list[dict]:
    """What to tell the person drawing a route about the roundabouts it drives (Q14), before they build: each ring
    (`from_m`, `to_m` along `xy`, the route's line in metres, and `radius_m`, None where unknown) whose radius is
    SMALL_RING_M or less, or whose stretch of the smoothed route bends tighter than validation's 5 m. Each note has
    the ring's place along the route, its radius, the tightest bend found, and a plain message."""
    from mapcreator.core import validate

    out = []
    smooth = smoothed(xy) if rings else None  # once: on a long route it takes seconds
    for ring in rings:
        radius = ring.get("radius_m")
        tight = tightest_near(xy, ring["from_m"], ring["to_m"], smooth) if smooth is not None else None
        small = radius is not None and radius <= SMALL_RING_M
        fails = tight is not None and tight < validate.MIN_RADIUS_M
        if not (small or fails):
            continue
        along = (ring["from_m"] + ring["to_m"]) / 2
        size = f" ({radius:.0f} m radius)" if radius is not None else ""
        # The preview's line is the router's, not always the build's (GraphHopper simplifies it), so neither message
        # promises what the build will find.
        if fails:
            text = (f"The route goes round a small roundabout{size} {_distance(along)} along, and its path through it "
                    f"looks tighter than the {validate.MIN_RADIUS_M:.0f} m radius a build accepts (about "
                    f"{tight:.1f} m). If the build stops there, you can generate it anyway, tight bend and all.")
        else:
            text = (f"The route goes round a small roundabout{size} {_distance(along)} along. A path through a ring "
                    f"this small can bend tighter than the {validate.MIN_RADIUS_M:.0f} m radius a build accepts: if "
                    "the build stops there, you can generate it anyway, tight bend and all.")
        out.append({"along_m": round(along, 1), "radius_m": round(radius, 1) if radius is not None else None,
                    "tightest_m": round(tight, 1) if tight is not None else None, "message": text})
    return out
