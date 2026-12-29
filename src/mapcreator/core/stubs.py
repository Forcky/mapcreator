"""Side-road stubs: the first 100 m of each real side road (`core.junctions`), drawn as road and joined to the
mainline by a corner flare either side.

**The plan** (`plan`, run by the section stage; `03_section/stubs.json`, its format in docs/ac-format.md). For each
junction:
- **the line:** the side road as junctions.json has it, its start moved onto the smoothed centreline and then smoothed
  as the route is (`centreline.smooth`). Its rows are every metre from where it leaves the mainline's edge (d = 0)
  to its end, so `d` is "metres in from the mainline's edge line";
- **width, surface and look** by the mainline's rules (`core.section`): the tagged or class-default width as mapped,
  times the job's width option; sealed or unsealed by its `surface` tag, or, untagged, as the mainline is at the
  junction; one lane or two by the same rules. Its crown is the mainline's for that surface, with no camber;
- **heights:** beside the mainline the surface carries on the mainline's own cross-fall, and further out it follows
  the side road's own profile (the DEM along it, smoothed over DEM_SMOOTH_M) with its crown. The two blend over
  BLEND_M from the mainline's edge, or longer where the side road sits well above or below it, so it climbs or falls
  no more than MAX_BLEND_GRADE away from the road;
- **two corner flares**, a curve either side from the mainline's edge to the side road's edge, tangent to both: a
  corner of FLARE_RADIUS_M, which makes the flare on the acute side of a skewed junction longer (its tangent length
  is the radius over tan(angle / 2)). The tangent length is capped at FLARE_MAX_M, the radius kept at
  FLARE_MIN_RADIUS_M or more. The road between the flares, the mainline's edge and the stub's first full row is the
  throat;
- **the mouth:** the mainline's rows between the two flares' tangent points.

A stub that would come within a verge of another part of the route is cut short before it; one that would overlap
a stub already kept is cut short, or with smaller flares left out, keeping major roads, then longer ones, first. A
stub whose mouth would leave a timing gate nowhere clear to stand (`layout.gate_distances`) is left out. Each one left
out is listed under `skipped`, with the reason. A shallow side road, under 15 degrees (`junctions.gore_only`), gets no
stub (`shallow`): it gets a gore stub where it can (`core.forks`, as one too skewed to flare does), and its mouth still
keeps the timing gates clear.

**Clusters** (`_merge`): a stub that doesn't fit beside the others even with smaller flares, because its mouth shares
the road's rows with kept stubs on its side, is drawn with them as one cluster where each can keep its own ribbon: their
throats one patch, each its own flares, ribbon, closure and record (`cluster`: its lead stub's junction id). Where two
ribbons would overlap near their start (two side roads leaving one node), each starts further in. Each one's outline
is its own share of the merged throat (`_split_outline`). One that still can't be drawn is left out (`overlaps`), or
(`joins`) where its line runs into a kept stub's road.

**The meshes** (`build`, run by the mesh stage) come from the plan alone, so the mesh and scenery stages, which run
side by side, see the same stubs:
- the stub's own ribbon (`mesh.build_ribbon`) from its first full row on: road, verges and skirts like the
  mainline's, its rows a metre apart for FINE_ROWS_M and COARSE_STEP_M beyond (the cost is in docs/known-issues.md);
- the throat, triangulated over the mainline's edge vertices, the flares and the ribbon's first row, sharing their
  vertices exactly, with the stub's own cross-section inside it;
- a mown verge along each flare, from the mainline's verge to the stub's;
- the mainline's verge and skirt cut across the mouth, its skirt held short of the stub's where they'd meet (and the
  stub's of the mainline's: each stops where the ground is nearer the other's centreline), and its edge lines broken
  across the mouth by texture coordinates (`mesh.ribbon_meshes(edge_break=)`);
- a cluster's throats triangulated as one patch over the outline of their union (`_cluster_throat`), with mown verges
  along its two outer flares only, and the ground between its side roads left to the terrain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import uniform_filter1d
from scipy.optimize import linprog
from scipy.spatial import Delaunay, cKDTree

from mapcreator.core import centreline as cl
from mapcreator.core import circuit, cobbles
from mapcreator.core import junctions as jn
from mapcreator.core import kerbs as kerbs_core
from mapcreator.core import mesh
from mapcreator.core import section as sec
from mapcreator.core import textures
from mapcreator.core.layout import RoadModel, gate_distances
from mapcreator.core.scene import LocalFrame, Mesh

FORMAT_VERSION = 1

FLARE_RADIUS_M = cl.CORNER_RADIUS_M  # 8 m: "about the path a car takes through a town junction"
FLARE_MAX_M = 25.0  # the longest a flare's tangent runs along the road, on the acute side of a skewed junction
FLARE_MIN_RADIUS_M = 3.5  # and its tightest corner: over the 2.5 m a skirt always reaches past its verge
FLARE_MAX_TANGENT_M = 40.0  # a corner needing more than this is too skewed to flare: no stub
FLARE_SAMPLE_M = 1.0  # flare points no further apart than this, as the ribbons' rows are
FLARE_BACK_M = 0.5  # beside a bend the road's frame is squeezed, and a flare's last point can lie up to this much
#                     past its end: an open stub's flare leaves that point out (`_straight_to_end`)
START_EASE_M = 20.0  # the side road's start moves onto the centreline, easing back to its own line over this
BACK_M = 40.0  # the side road's first direction carried back across the mainline, to find where its edges leave it
CORNER_WITHIN_M = 40.0  # an edge must leave the mainline's edge within this of where its centreline does
BLEND_M = 15.0
MAX_BLEND_GRADE = 0.12
DEM_SMOOTH_M = 15.0
MIN_RIBBON_M = 10.0  # a stub with less than this of its own ribbon past the throat is left out
CLEAR_M = 0.5  # between a stub's verge and another part of the route's verge, or another stub's
SHRINK = 0.5  # a stub overlapping another tries again with its flares' radii this much smaller (to the minimum)
SPIKE_M = 0.01  # an open stub's flare has no point this near the road's edge past its first: its throat would double back
OPEN_RIBBON_M = 15.0  # as MIN_RIBBON_M, for an open stub: a longer one is tried instead (`pipeline.joins.JOIN_M`)
OPEN_BEND = 0.012  # a metre: an open stub's grade changes no faster where there's room, 0.2 g at 45 km/h, and there's
OPEN_SHIFT_M = 0.3  # room for it with its end this much above or below the ground (`_eased`)
OPEN_HOLD_M = 10  # and it hardly changes in this much before the joint, where the road that carries on eases it
OPEN_LEVEL = 0.8  # an open stub has only its own crown within this share of its length past its first full row
THROAT_STEP_M = 1.0  # an open stub's throat has points inside it this far apart (`_through`),
THROAT_BESIDE_M = 6  # takes its slope from this much of the road and the stub beside it,
THROAT_KEEP_M = 2.5  # and is the stub's own cross-section this near the stub's first full row
STEINER_CLEAR_M = 0.6  # the stub's own cross-section points inside the throat stay this far from its edge
FINE_ROWS_M = 20.0  # the stub's ribbon has a row every metre up to this far in (the closures stand inside it)
COARSE_STEP_M = 2.0  # and a row every this many metres beyond
MAIN_REACH_M = 300.0  # along the mainline either side of a junction, the stretch its stub is measured against
# The throat is plain surface, no lines: its texture coordinates stay inside a band of each road texture with no
# markings (sealed) or no wheel path (gravel), mirrored back and forth across it every `band` metres.
# Dirt's textures are drawn as gravel's are (`textures.dirt_road`), so their throats take the same band.
THROAT_U = {"road": (0.07, 0.43), "road_plain": (0.09, 0.43), "gravel": (0.19, 0.31), "gravel_narrow": (0.13, 0.23),
            "dirt": (0.19, 0.31), "dirt_narrow": (0.13, 0.23)}
TEXTURE_WIDTH_M = {"road": textures.ROAD_MARKED_WIDTH_M, "road_plain": textures.ROAD_PLAIN_WIDTH_M,
                   "gravel": textures.GRAVEL_WIDTH_M[2], "gravel_narrow": textures.GRAVEL_WIDTH_M[1],
                   "dirt": textures.GRAVEL_WIDTH_M[2], "dirt_narrow": textures.GRAVEL_WIDTH_M[1]}
WINDOW_M = 400.0  # stubs' meshes are packed by material per this much of the mainline, as trunk colliders are


# -- the plan ---------------------------------------------------------------------------------------------------------

class _Mainline:
    """The smoothed centreline and cross-section, and projections onto it near one junction."""

    def __init__(self, c, section):
        self.s = np.asarray(c["s"], float)
        self.xy = np.asarray(c["xy"], float)
        self.heading = np.asarray(c["heading"], float)
        self.z = np.asarray(c["z"], float)
        self.half = {"L": np.asarray(section["half_left"], float), "R": np.asarray(section["half_right"], float)}
        self.slope = {"L": np.asarray(section["slope_left"], float), "R": np.asarray(section["slope_right"], float)}
        self.style = np.asarray(section["style"]) if "style" in section else np.zeros(len(self.s), np.int8)
        self.nrm = cl.normals(self.heading)
        self.tree = cKDTree(self.xy)

    def at(self, s: float) -> np.ndarray:
        return np.array([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])])

    def to_xy(self, s: np.ndarray, o: np.ndarray) -> np.ndarray:
        """Points at stations `s`, `o` to the left of the centreline (the inverse of `_Near.project`)."""
        h = np.interp(s, self.s, self.heading)
        base = np.column_stack([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])])
        return base + np.column_stack([-np.sin(h), np.cos(h)]) * np.asarray(o, float)[:, None]

    def row(self, s: float) -> float:
        return (s - self.s[0]) / (self.s[1] - self.s[0])

    def edge(self, r: int, side: str) -> np.ndarray:
        sign = 1.0 if side == "L" else -1.0
        return self.xy[r] + self.nrm[r] * sign * self.half[side][r]

    def edge_h(self, r: int, side: str) -> float:
        return float(self.z[r] - self.slope[side][r] * self.half[side][r])

    def near(self, at: float, reach: float) -> "_Near":
        return _Near(self, np.flatnonzero(np.abs(self.s - at) <= reach))


class _Near:
    """Projections onto the mainline's stretch near a junction (not another part of the route passing by)."""

    def __init__(self, m: _Mainline, idx: np.ndarray):
        self.m, self.idx = m, idx
        self.tree = cKDTree(m.xy[idx])

    def project(self, p) -> tuple[np.ndarray, np.ndarray]:
        """Each point's station and offset (+ to the left) on the mainline."""
        p = np.atleast_2d(np.asarray(p, float))
        _, k = self.tree.query(p)
        i = self.idx[k]
        h = self.m.heading[i]
        d = p - self.m.xy[i]
        return self.m.s[i] + d[:, 0] * np.cos(h) + d[:, 1] * np.sin(h), d[:, 0] * -np.sin(h) + d[:, 1] * np.cos(h)

    def beyond(self, p, side: str) -> np.ndarray:
        """How far each point lies beyond the mainline's edge on `side` (negative: on the road, or across it)."""
        sp, o = self.project(p)
        sign = 1.0 if side == "L" else -1.0
        return sign * o - np.interp(sp, self.m.s, self.m.half[side])

    def surface(self, p, side: str) -> np.ndarray:
        """The mainline's surface carried on beyond its edge on `side`: its outer half's cross-fall."""
        sp, o = self.project(p)
        sign = 1.0 if side == "L" else -1.0
        return np.interp(sp, self.m.s, self.m.z) - np.interp(sp, self.m.s, self.m.slope[side]) * (sign * o)


def _crossing(x: np.ndarray, g: np.ndarray, start: int) -> float | None:
    """The first x from index `start` on where g rises through 0, interpolated."""
    for k in range(max(start, 1), len(g)):
        if g[k] >= 0 > g[k - 1]:
            return float(x[k - 1] + (x[k] - x[k - 1]) * (-g[k - 1]) / (g[k] - g[k - 1]))
    return None


def _interp_rows(dd: np.ndarray, at: np.ndarray, *arrays) -> list[np.ndarray]:
    out = []
    for a in arrays:
        a = np.asarray(a, float)
        out.append(np.column_stack([np.interp(dd, at, a[:, k]) for k in range(a.shape[1])]) if a.ndim == 2
                   else np.interp(dd, at, a))
    return out


def _fillet(t1: np.ndarray, corner: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, float]:
    """The circular arc rounding the corner between two lines, from `t1` on the first (the road's edge, in its own
    frame) to the second (the line from `corner` through `end`, the stub's edge), with tangents the same length
    either side of the corner; then straight on along the second line to `end`. Points at most FLARE_SAMPLE_M apart,
    and the arc's radius."""
    tangent = float(np.hypot(*(t1 - corner)))
    back = (t1 - corner) / max(tangent, 1e-9)
    out = (end - corner) / max(float(np.hypot(*(end - corner))), 1e-9)
    alpha = float(np.arccos(np.clip(back @ out, -1.0, 1.0)))
    radius = tangent * math.tan(alpha / 2)
    t2 = corner + out * tangent
    inward = np.array([-back[1], back[0]])
    if inward @ out < 0:
        inward = -inward
    centre = t1 + inward * radius
    a1 = math.atan2(*(t1 - centre)[::-1])
    sweep = (math.atan2(*(t2 - centre)[::-1]) - a1 + math.pi) % (2 * math.pi) - math.pi
    n = max(int(math.ceil(radius * abs(sweep) / FLARE_SAMPLE_M)), 1)
    a = a1 + sweep * np.linspace(0.0, 1.0, n + 1)
    arc = centre + radius * np.column_stack([np.cos(a), np.sin(a)])
    rest = float(np.hypot(*(end - t2)))
    if rest > 1e-3:
        k = max(int(math.ceil(rest / FLARE_SAMPLE_M)), 1)
        arc = np.vstack([arc, t2 + (end - t2) * (np.arange(1, k + 1) / k)[:, None]])
    return arc, radius


def _flare_shape_ok(curve: np.ndarray, corner_deg: float) -> bool:
    """Whether a flare drawn in the road's frame came out as a corner in plan: a simple curve, no point far from the
    last, turning about as much as the corner does (180 degrees less its angle). Far out on the inside of a tight bend
    the road's frame folds over itself, and a long flare drawn there can loop round instead."""
    line = shapely.LineString(curve)
    if not line.is_simple:
        return False
    step = np.hypot(*np.diff(curve, axis=0).T)
    if step.max() > 3 * FLARE_SAMPLE_M:
        return False
    d = np.diff(curve, axis=0)[step > 1e-6]
    heading = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs((np.diff(heading) + np.pi) % (2 * np.pi) - np.pi).sum()
    return bool(turn <= math.radians(180.0 - corner_deg + 35.0))


def _straight_to_end(curve: np.ndarray, corner_deg: float) -> np.ndarray:
    """A flare's points, without the last before its end where that lies just past the end and the flare turns back."""
    if math.dist(curve[-2], curve[-1]) < FLARE_BACK_M and not _flare_shape_ok(curve, corner_deg):
        return np.delete(curve, -2, axis=0)
    return curve


OUTLINE_CLOSE_M = 0.05  # a gap this small between a stub's throat and its carriageway is closed in its outline


def _paved_outline(throat: shapely.Geometry, rows_xy: np.ndarray, rows_n: np.ndarray, half: float):
    """A stub's paved area, its throat and its carriageway from its first full row (`rows_xy`, `rows_n`: exact, not as
    rounded for stubs.json), as one polygon; None if they don't make one. The two share the first row's edge, but a
    union of floats can still leave a gap a fraction of a millimetre wide there: that's closed. A part is never
    dropped: with the carriageway alone, the outline once missed the throat, and with it the closures' tape and the
    validator's samples there (Lyell Highway's Queenstown, Nov 2026)."""
    carriageway = shapely.Polygon(np.vstack([rows_xy + half * rows_n, (rows_xy - half * rows_n)[::-1]])).buffer(0)
    outline = shapely.unary_union([throat.buffer(0), carriageway])
    if outline.geom_type != "Polygon":
        outline = outline.buffer(OUTLINE_CLOSE_M, join_style="mitre").buffer(-OUTLINE_CLOSE_M, join_style="mitre")
    if outline.geom_type != "Polygon" or outline.area < throat.area + carriageway.area - 0.5:
        return None
    return shapely.Polygon(outline.exterior)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


@dataclass(eq=False)
class _Candidate:
    record: dict
    priority: tuple
    throat: shapely.Geometry  # the throat's road, beyond the mainline's edge
    rows_xy: np.ndarray  # the stub's rows from the ribbon's first on, and their headings
    rows_n: np.ndarray
    half: float
    first: int  # the ribbon's first row, of the plan's rows
    body: shapely.Geometry | None = None  # its ribbon's road and verges, once kept
    # How it was drawn, so a stub joining a cluster can be drawn again with its ribbon starting further in.
    junction: dict | None = None
    scale: dict[str, float] | None = None
    centre: np.ndarray | None = None  # every plan row's centreline point (exact), from d = 0
    flare_points: dict[str, np.ndarray] | None = None  # each flare's points (exact), from the road's edge out
    keep: int | None = None  # the plan rows it was cut short to (`_clip`), or None
    cluster: int | None = None  # the cluster it's drawn with (`_merge`): its lead stub's junction id


def _candidate(j: dict, m: _Mainline, dem_sample, width_factor: float, scale: dict[str, float] | None = None,
               min_first: int = 0) -> tuple[_Candidate | None, str | None]:
    """A junction's stub, or why there's none. `scale` shrinks each flare's radius ("upstream", "downstream");
    `min_first` starts its ribbon this many rows in or more (a stub in a cluster, `_merge`), its throat reaching out
    along its carriageway to there."""
    scale = scale or {"upstream": 1.0, "downstream": 1.0}
    side = jn.SIDE_CODE[j["side"]]
    at = jn._station(m.xy, m.s, np.asarray(j["xy"], float), float(j["at_m"]))
    line = np.asarray(j["line"], float)
    if len(line) < 2 or cl.cumulative(line)[-1] < MIN_RIBBON_M:
        return None, "short"
    ease = np.clip(1.0 - cl.cumulative(line) / START_EASE_M, 0.0, 1.0)[:, None]
    line = line + (m.at(at) - line[0]) * ease
    try:
        sm = cl.smooth(line)
    except ValueError:
        return None, "short"
    near = m.near(at, sm.s[-1] + MAIN_REACH_M)

    # The side road's first direction carried back across the mainline, so its edges can be seen to leave the road.
    u0 = np.array([math.cos(sm.heading[0]), math.sin(sm.heading[0])])
    back = np.arange(BACK_M, 0.0, -1.0)
    pe = np.vstack([sm.xy[0] - back[:, None] * u0, sm.xy])
    he = np.concatenate([np.full(len(back), sm.heading[0]), sm.heading])
    de = np.concatenate([-back, sm.s])
    d0 = _crossing(de, near.beyond(pe, side), len(back))
    if d0 is None:
        return None, "stays_on_road"

    # Width, surface and look, by the mainline's rules.
    tags = {**(j.get("tags") or {}), "highway": j.get("highway")}
    surface = sec.surface_class(tags)
    if surface is None:  # untagged: as the mainline is where it meets it
        surface = sec.surface_of_style(m.style[int(round(m.row(at)))])
    unsealed = sec.loose(surface)
    mapped, source = sec.width_from_tags(tags, unsealed=unsealed)
    width = mapped * width_factor
    w = width / 2
    style = sec.style_for(surface, sec.single_lane(tags, mapped, unsealed))
    crown = sec.CROWN_UNSEALED if unsealed else sec.CROWN

    # Where each edge leaves the mainline's edge: the corners.
    ne = cl.normals(he)
    corners = []
    for es in (1.0, -1.0):  # the stub's left edge, then its right, looking out along it
        g = near.beyond(pe + es * w * ne, side)
        within = np.flatnonzero(de <= d0 + CORNER_WITHIN_M)
        k_min = int(within[np.argmin(g[within])])
        dc = _crossing(de[:within[-1] + 1], g[:within[-1] + 1], k_min + 1)
        if dc is None:
            return None, "corner"
        pc = np.array([np.interp(dc, de, pe[:, 0]), np.interp(dc, de, pe[:, 1])]) + es * w * \
            cl.normals(np.array([np.interp(dc, de, he)]))[0]
        sc = float(near.project(pc)[0][0])
        corners.append({"es": es, "dc": dc, "pc": pc, "sc": sc, "heading": float(np.interp(dc, de, he))})
    up, down = sorted(corners, key=lambda k: k["sc"])

    # The plan's rows: every metre from the mainline's edge (d = 0) to the end.
    dd = d0 + np.arange(0.0, sm.s[-1] - d0 + 1e-9, 1.0)
    rows_xy, rows_h, rows_k = _interp_rows(dd, sm.s, sm.xy, sm.heading, sm.curvature)
    rows_n = cl.normals(rows_h)
    n_rows = len(dd)

    def edge_pt(k, es):
        return rows_xy[k] + es * w * rows_n[k]

    sign_side = 1.0 if side == "L" else -1.0
    flares, first = {}, 0
    for name, cn, toward in (("upstream", up, -1.0), ("downstream", down, 1.0)):  # along the road, away from the stub
        hm = float(np.interp(cn["sc"], m.s, m.heading))
        mdir = toward * np.array([math.cos(hm), math.sin(hm)])
        u = np.array([math.cos(cn["heading"]), math.sin(cn["heading"])])
        alpha = float(np.arccos(np.clip(u @ mdir, -1.0, 1.0)))
        half_tan = math.tan(alpha / 2)
        if half_tan < 1e-3:
            return None, "skew"
        # A kerbed town junction's flare follows its kerb return (`core.kerbs`, set by the section stage).
        radius = max(min(float(j.get("flare_radius_m", FLARE_RADIUS_M)), FLARE_MAX_M * half_tan) * scale[name],
                     float(j.get("flare_min_radius_m", FLARE_MIN_RADIUS_M)))
        tangent = radius / half_tan
        if tangent > FLARE_MAX_TANGENT_M:
            return None, "skew"
        r_t1 = m.row(cn["sc"] + toward * tangent)
        r_t1 = int(math.floor(r_t1)) if toward < 0 else int(math.ceil(r_t1))
        if r_t1 < 2 or r_t1 > len(m.s) - 3:
            return None, "road_end"
        tangent = abs(float(m.s[r_t1]) - cn["sc"])  # the tangent point on a row of the road's
        # The stub's row the flare ends on: past the arc's end, as far from the corner as the road's tangent point,
        # measured in the road's frame, where the arc is drawn (a bending side road's edge can be shorter than its
        # centreline).
        corner_so = np.array([cn["sc"], np.interp(cn["sc"], m.s, m.half[side])])
        k_t2 = max(int(math.ceil(cn["dc"] + tangent - d0 + 1e-6)), 1)
        while k_t2 < n_rows - 1:
            s_e, o_e = near.project(edge_pt(k_t2, cn["es"]))
            if np.hypot(s_e[0] - corner_so[0], sign_side * o_e[0] - corner_so[1]) >= tangent + 0.25:
                break
            k_t2 += 1
        flares[name] = {"es": cn["es"], "corner": cn["sc"], "row": r_t1, "k": k_t2, "radius": radius,
                        "tangent": tangent, "angle": math.degrees(alpha)}
        first = max(first, k_t2)
    first = max(first, int(min_first))
    if n_rows - 1 - first < (OPEN_RIBBON_M if j.get("open") else MIN_RIBBON_M):
        return None, "short"

    # Each flare is drawn in the mainline's own frame (station, offset beyond the centreline), where its edge is a
    # straight line, so the arc leaves it tangentially and never dips inside it, wherever the road bends.
    for f in flares.values():
        end = edge_pt(f["k"], f["es"])
        s_end, o_end = near.project(end)
        corner = np.array([f["corner"], np.interp(f["corner"], m.s, m.half[side])])
        so, f["radius"] = _fillet(np.array([m.s[f["row"]], m.half[side][f["row"]]]), corner,
                                  np.array([s_end[0], sign_side * o_end[0]]))
        curve = m.to_xy(so[:, 0], sign_side * so[:, 1])
        curve[0], curve[-1] = m.edge(f["row"], side), end
        if j.get("open"):
            curve = _straight_to_end(curve, f["angle"])
        f["points"] = np.vstack([curve, [edge_pt(k, f["es"]) for k in range(f["k"] + 1, first + 1)]]) \
            if f["k"] < first else curve
        f["shape_ok"] = _flare_shape_ok(curve, f["angle"])
    a, b = flares["upstream"]["row"], flares["downstream"]["row"]
    if b - a < 2:
        return None, "corner"
    across = [rows_xy[first] + o * rows_n[first] for o in (w, w / 2, 0.0, -w / 2, -w)]  # the stub's left to right
    if flares["downstream"]["es"] < 0:
        across = across[::-1]
    ring = ([m.edge(r, side) for r in range(a, b + 1)] + list(flares["downstream"]["points"][1:])
            + across[1:-1] + list(flares["upstream"]["points"][::-1][:-1]))
    throat = shapely.Polygon(ring)
    lo, hi = max(a - 20, 0), min(b + 20, len(m.s) - 1)
    # Made valid: a bend tighter than the road is wide folds its inside edge over itself, and GEOS can't overlay that.
    road = shapely.Polygon([m.edge(r, "L") for r in range(lo, hi + 1)]
                           + [m.edge(r, "R") for r in range(hi, lo - 1, -1)]).buffer(0)
    inside = [rows_xy[k] + t * w * rows_n[k] for k in range(1, first) for t in (0.0, 0.5, -0.5)] if first > 1 else []
    if (not throat.is_valid or throat.area < 1.0 or throat.intersection(road).area > 0.05
            or not all(f["shape_ok"] for f in flares.values())
            or not shapely.union(throat, road).buffer(0.01).contains(shapely.MultiPoint(inside or [rows_xy[0]]))):
        # A side road bending hard inside a long flare can leave the flare's straight run across its carriageway:
        # smaller flares follow it more closely. Its points on the mainline's own road are road already.
        if min(scale.values()) > SHRINK ** 2 - 1e-9:
            return _candidate(j, m, dem_sample, width_factor, {k: v * SHRINK for k, v in scale.items()}, min_first)
        return None, "flare"

    # Heights: the mainline's cross-fall carried on, blending into the side road's own profile and crown.
    sampled = np.vstack([rows_xy, _ahead(j)])
    own = dem_sample(sampled[:, 0], sampled[:, 1])
    if not np.isfinite(own).any():
        own = np.full(len(sampled), m.edge_h(int(round(m.row(at))), side))
    else:
        ok = np.isfinite(own)
        own = np.interp(np.arange(len(sampled)), np.flatnonzero(ok), own[ok])
    own = uniform_filter1d(own, max(int(round(DEM_SMOOTH_M)), 1), mode="nearest")[:n_rows]
    rise = float(own[0] - near.surface(rows_xy[:1], side)[0])
    blend = float(np.clip(max(BLEND_M, abs(rise) / MAX_BLEND_GRADE), BLEND_M, max(BLEND_M, 0.8 * (n_rows - 1))))
    row_tree = cKDTree(rows_xy)

    def height(p):
        p = np.atleast_2d(np.asarray(p, float))
        _, k = row_tree.query(p)
        t = np.column_stack([np.cos(rows_h[k]), np.sin(rows_h[k])])
        rel = p - rows_xy[k]
        d = np.clip(k + (rel * t).sum(axis=1), 0.0, n_rows - 1)
        lateral = (rel * rows_n[k]).sum(axis=1)
        stub_h = np.interp(d, np.arange(n_rows), own) - crown * np.abs(lateral)
        main_h = near.surface(p, side)
        wgt = _smoothstep(near.beyond(p, side) / blend)
        return main_h + wgt * (stub_h - main_h)

    z = height(rows_xy)
    if j.get("open"):  # `height` reads `own`, so its whole surface follows
        main_z, wgt = near.surface(rows_xy, side), _smoothstep(near.beyond(rows_xy, side) / blend)
        own = np.where(wgt > 0.05, main_z + (_eased(z) - main_z) / np.maximum(wgt, 0.05), own)
        z = height(rows_xy)
    z_left = height(rows_xy + w * rows_n)
    z_right = height(rows_xy - w * rows_n)
    if j.get("open"):
        # One that's driven at speed has only its own crown past its mouth, however near the mainline still is: beside a
        # bend that follows it round, it leant with the mainline's surface carried on that far, up to 3 in 10.
        level = _smoothstep((np.arange(n_rows) - first) / max(OPEN_LEVEL * (n_rows - 1 - first), 1.0))
        z_left += level * (z - crown * w - z_left)
        z_right += level * (z - crown * w - z_right)
    for f in flares.values():
        h = height(f["points"])
        h[0] = m.edge_h(f["row"], side)
        h[-1] = z_left[first] if f["es"] > 0 else z_right[first]
        f["heights"] = h

    outline = _paved_outline(throat, rows_xy[first:], rows_n[first:], w)
    if outline is None:
        return None, "outline"
    angle = math.degrees(math.atan2(math.sin(rows_h[0] - np.interp(at, m.s, m.heading)),
                                    math.cos(rows_h[0] - np.interp(at, m.s, m.heading))))

    def r2(a):
        return np.round(np.asarray(a, float), 2).tolist()

    def r3(a):
        return np.round(np.asarray(a, float), 3).tolist()

    record = {
        "junction": j["id"], "name": j.get("name"), "highway": j.get("highway"), "closure": j.get("closure"),
        "side": j["side"], "station_m": round(at, 2), "angle_deg": round(angle, 1),
        "surface": surface, "style": sec.STYLES[style], "width_m": round(width, 3), "width_mapped_m": round(mapped, 2),
        **({"bare": True} if not unsealed and (sec.unmarked_street(tags) or cobbles.kind(tags)) else {}),
        **({"paving": cobbles.kind(tags)} if not unsealed and cobbles.kind(tags) else {}),
        "width_source": source, "crown": crown, "length_m": float(n_rows - 1), "ends": j.get("ends"),
        "ribbon_from_m": float(first), "blend_m": round(blend, 1),
        "mouth": {"from_m": round(float(m.s[a]), 2), "to_m": round(float(m.s[b]), 2), "rows": [a, b]},
        "flares": {name: {"stub_side": "left" if f["es"] > 0 else "right", "radius_m": round(f["radius"], 2),
                          "tangent_m": round(f["tangent"], 2), "angle_deg": round(f["angle"], 1),
                          "mainline_row": f["row"], "stub_row": f["k"],
                          "points": [[*p, h] for p, h in zip(r2(f["points"]), r3(f["heights"]))]}
                   for name, f in flares.items()},
        "rows": {"d": list(range(n_rows)), "xy": r2(rows_xy), "z": r3(z), "z_left": r3(z_left),
                 "z_right": r3(z_right), "heading": np.round(rows_h, 5).tolist(),
                 "curvature": np.round(rows_k, 5).tolist(), "grade": np.round(np.gradient(z), 4).tolist(),
                 "half_m": [round(w, 3)] * n_rows},
        "outline": r2(np.asarray(outline.exterior.coords)[:-1]),
    }
    if j.get("open"):  # another road of a network carries on from its end (`pipeline.joins`)
        record["open"] = True
    if j.get("paired_junction") is not None:  # two arms of one road drawn as one, down the middle (`_pair`)
        record["paired_with"] = j["paired_junction"]
        record["paired_share"] = j.get("paired_share", 0.5)
    priority = (-1 if j.get("open") else 0 if j.get("closure") == "major" else 1, -(n_rows - 1), j["id"])
    return _Candidate(record, priority, throat.buffer(0), rows_xy[first:], rows_n[first:], w, first,
                      junction=j, scale=dict(scale), centre=rows_xy,
                      flare_points={name: f["points"] for name, f in flares.items()}), None


def _drawn(j: dict, m: _Mainline, dem_sample, width_factor: float, scale: dict[str, float] | None = None,
           min_first: int = 0) -> tuple[_Candidate | None, str | None]:
    """`_candidate`, with geometry GEOS can't work with left out as `geometry`: one bad stub, never the build."""
    try:
        return _candidate(j, m, dem_sample, width_factor, scale, min_first)
    except shapely.errors.GEOSException:
        return None, "geometry"


def _body(cand: _Candidate) -> np.ndarray:
    """A stub's ribbon from its first row, its road and verges, as quads from row to row."""
    off = cand.half + mesh.VERGE_M
    left, right = cand.rows_xy + off * cand.rows_n, cand.rows_xy - off * cand.rows_n
    return shapely.polygons(np.stack([left[:-1], left[1:], right[1:], right[:-1]], axis=1))


def _clip(cand: _Candidate, rows: int) -> _Candidate | None:
    """The stub cut to its first `rows` ribbon rows, or None if too little is left."""
    if rows - 1 < MIN_RIBBON_M:
        return None
    rec = cand.record
    keep = cand.first + rows  # plan rows kept
    rec["rows"] = {k: v[:keep] for k, v in rec["rows"].items()}
    rec["length_m"] = float(keep - 1)
    rec["ends"] = "clipped"
    cand.rows_xy, cand.rows_n = cand.rows_xy[:rows], cand.rows_n[:rows]
    cand.keep = keep
    if cand.centre is not None:
        cand.centre = cand.centre[:keep]
    outline = _paved_outline(cand.throat, cand.rows_xy, cand.rows_n, cand.half)  # the exact rows, as the throat's
    if outline is None:
        return None
    rec["outline"] = np.round(np.asarray(outline.exterior.coords)[:-1], 2).tolist()
    return cand


def _near_route(cand: _Candidate, m: _Mainline) -> _Candidate | None:
    """The stub cut short where it would come within a verge of another part of the route; None if too little is
    left."""
    at = cand.record["station_m"]
    dist, idx = m.tree.query(cand.rows_xy)
    # Another part: much further along the road than in a straight line, as junctions.json judges it.
    other = np.abs(m.s[idx] - at) > jn.OTHER_PART_RATIO * dist + jn.OTHER_PART_SLACK_M
    need = np.maximum(m.half["L"][idx], m.half["R"][idx]) + cand.half + 2 * mesh.VERGE_M + CLEAR_M
    close = np.flatnonzero(other & (dist < need))
    if len(close):
        return _clip(cand, int(close[0]) - 2)
    return cand


def _fit(cand: _Candidate, m: _Mainline, kept: list[_Candidate]) -> tuple[_Candidate | None, str | None]:
    """The stub cut short where it would come within a verge of another part of the route, or overlap a stub already
    kept; None, with the reason, if too little is left, or its mouth shares the road's rows with a kept stub's on
    the same side, or its throat or its flares' verges overlap a kept stub."""
    cand = _near_route(cand, m)
    if cand is None:
        return None, "near_route"
    if not kept:
        return cand, None
    a, b = cand.record["mouth"]["rows"]
    for k in kept:
        ka, kb = k.record["mouth"]["rows"]
        if k.record["side"] == cand.record["side"] and a < kb and ka < b:
            return None, "overlaps"
    kept = _beside([cand], kept)
    if not kept:
        return cand, None
    bodies = shapely.unary_union([k.body for k in kept])
    if cand.throat.intersection(shapely.union(bodies, shapely.unary_union([k.throat for k in kept]))).area > 0.01 \
            or cand.throat.buffer(mesh.VERGE_M).intersects(bodies):
        return None, "overlaps"
    hit = np.flatnonzero(shapely.intersects(_body(cand), shapely.union(
        bodies, shapely.unary_union([k.throat.buffer(mesh.VERGE_M) for k in kept]))))
    if len(hit):
        cand = _clip(cand, int(hit[0]))
        if cand is None:
            return None, "overlaps"
    return cand, None


def _beside(those: list[_Candidate], kept: list[_Candidate]) -> list[_Candidate]:
    """The kept stubs near enough to touch any of `those`, by their boxes: joining all of a city road's thousand for
    each new one took minutes."""
    if not kept:
        return []
    x0, y0, x1, y1 = shapely.total_bounds([g for k in those for g in (k.throat, *_body(k))])
    box = np.stack([shapely.bounds([k.throat for k in kept]), shapely.bounds([k.body for k in kept])])
    by = 2 * mesh.VERGE_M
    near = (np.fmin(*box[..., 0]) <= x1 + by) & (np.fmin(*box[..., 1]) <= y1 + by) \
        & (np.fmax(*box[..., 2]) >= x0 - by) & (np.fmax(*box[..., 3]) >= y0 - by)
    return [k for k, yes in zip(kept, near) if yes]


# -- clusters: stubs whose mouths share the road's rows, drawn as one patch ------------------------------------------

OVERLAP_M2 = 0.01  # pieces overlapping by less than this (square metres) only touch
CLUSTER_PUSH_M = 10  # a stub in a cluster starts its ribbon at most this many metres further in than it would alone
CLUSTER_ROUNDS = 10  # rounds of moving ribbons' starts out before a cluster is given up
SKIRT_MIN_M = 0.5  # a ribbon's skirt reaches at least this far past its verge (`mesh.build_ribbon`)
JOINS_FROM_M = 15.0  # a side road left out whose line comes within JOINS_WITHIN_M of a kept stub's centreline past
JOINS_WITHIN_M = 1.5  # this far along it joins that road (`joins`): two one-way arms of one road, or a link into one


def _body_poly(cand: _Candidate) -> shapely.Geometry:
    quads = _body(cand)
    try:
        return shapely.unary_union(quads).buffer(0)
    except shapely.errors.GEOSException:
        # On a tight bend a quad's sides can cross, which GEOS may refuse to union (21 Dec 2026, in production): make
        # each valid and union on a millimetre grid, which can't fail that way.
        return shapely.union_all(shapely.make_valid(quads), grid_size=0.001).buffer(0)


def _overlapping(quads: np.ndarray, geom: shapely.Geometry) -> np.ndarray:
    """Whether each of a ribbon's quads (`_body`) overlaps `geom` by more than OVERLAP_M2."""
    if geom is None or geom.is_empty:
        return np.zeros(len(quads), bool)
    try:
        return shapely.area(shapely.intersection(quads, geom)) > OVERLAP_M2
    except shapely.errors.GEOSException:  # crossed sides again (`_body_poly`)
        valid = shapely.make_valid(quads)
        return shapely.area(shapely.intersection(valid, shapely.make_valid(geom), grid_size=0.001)) > OVERLAP_M2


def _rest(members: list[_Candidate], k: _Candidate) -> shapely.Geometry:
    """Every other member's ribbon (road and verges) and throat, the throat with SKIRT_MIN_M round it (a ribbon's skirt
    always reaches that far past its verge): what `k`'s ribbon must keep off."""
    rest = [o for o in members if o is not k]
    return shapely.union_all([_body_poly(o) for o in rest] + [o.throat.buffer(SKIRT_MIN_M) for o in rest])


def outer_flares(records: list[dict], throat: shapely.Geometry, points) -> list[tuple[int, str]] | None:
    """A cluster's two outer flares: the upstream flare at the first row of its mouth and the downstream flare at the
    last, each lying wholly on the merged throat's outline, as (index in `records`, flare name); None if either
    doesn't. `points(index, name)` gives a flare's points. The others are inner flares, between two side roads."""
    rows = (min(r["mouth"]["rows"][0] for r in records), max(r["mouth"]["rows"][1] for r in records))
    inside = throat.buffer(-1e-3)
    shapely.prepare(inside)
    out = []
    for row, name in zip(rows, ("upstream", "downstream")):
        found = None
        for i, rec in enumerate(records):
            if rec["flares"][name]["mainline_row"] != row:
                continue
            pts = np.asarray(points(i, name), float)
            if not shapely.contains_xy(inside, pts[:, 0], pts[:, 1]).any():
                found = (i, name)
        if found is None:
            return None
        out.append(found)
    return out


def _merge(cand: _Candidate, m: _Mainline, kept: list[_Candidate], redraw, avoid: shapely.Geometry | None = None,
           ) -> tuple[list[_Candidate], list[_Candidate]] | None:
    """`cand` drawn as one cluster with the kept stubs on its side whose mouths share the road's rows with its own, and
    any stubs already drawn with them: their throats one patch, each keeping its own ribbon. Where two ribbons (road and
    verges) would overlap each other or another's throat near their start (two side roads leaving one node), each
    starts further in, by up to CLUSTER_PUSH_M, its throat following its carriageway out to there (`redraw(stub,
    first)` draws a stub again starting at row `first`); `cand` is cut short where its ribbon would reach one further
    out. None if they still don't fit: a throat over another's ribbon, a merged throat that isn't one piece without a
    hole, an outer flare (`outer_flares`) that isn't wholly on its outline or whose verge would reach another's ribbon,
    or anything `_fit` would refuse against the other kept stubs. Otherwise (the cluster's stubs, the kept stubs they
    replace)."""
    cand = _near_route(cand, m)
    if cand is None:
        return None
    side = cand.record["side"]
    a, b = cand.record["mouth"]["rows"]
    group = [k for k in kept if k.record["side"] == side and a < k.record["mouth"]["rows"][1]
             and k.record["mouth"]["rows"][0] < b]
    if not group:
        return None
    ids = {k.cluster for k in group if k.cluster is not None}
    group += [k for k in kept if k.cluster is not None and k.cluster in ids and all(k is not g for g in group)]
    others = [k for k in kept if all(k is not g for g in group)]
    members = group + [cand]
    start = [k.first for k in members]
    for _ in range(CLUSTER_ROUNDS):
        moved = False
        for i, k in enumerate(members):
            hit = _overlapping(_body(k), _rest(members, k))
            if not hit[0]:
                continue
            n = len(hit) if hit.all() else int(np.argmin(hit))
            if k.first + n - start[i] > CLUSTER_PUSH_M:
                return None
            again = redraw(k, k.first + n)
            if again is None:
                return None
            members[i], moved = again, True
        if not moved:
            break
    else:
        return None
    # The new stub cut short where its ribbon would reach another's further out; then nothing may overlap at all.
    hit = np.flatnonzero(_overlapping(_body(members[-1]), _rest(members, members[-1])))
    if len(hit):
        members[-1] = _clip(members[-1], int(hit[0]))
        if members[-1] is None:
            return None
    if any(_overlapping(_body(k), _rest(members, k)).any() for k in members):
        return None
    throat = shapely.union_all([k.throat for k in members])
    if throat.geom_type != "Polygon" or len(throat.interiors):
        return None
    outer = outer_flares([k.record for k in members], throat, lambda i, name: members[i].flare_points[name])
    if outer is None:
        return None
    for i, name in outer:  # its mown verge, about VERGE_M wide beyond it, keeps off the other side roads
        k = members[i]
        strip = shapely.LineString(k.flare_points[name]).buffer(mesh.VERGE_M).difference(throat)
        if any(_body_poly(o).intersection(strip).area > OVERLAP_M2 for o in members if o is not k):
            return None
    others = _beside(members, others)
    if others:  # against the other kept stubs, as `_fit` judges a stub on its own
        bodies = shapely.unary_union([o.body for o in others])
        pieces = shapely.union(bodies, shapely.unary_union([o.throat for o in others]))
        verges = shapely.union(bodies, shapely.unary_union([o.throat.buffer(mesh.VERGE_M) for o in others]))
        for i, k in enumerate(members):
            if k.throat.intersection(pieces).area > OVERLAP_M2 or k.throat.buffer(mesh.VERGE_M).intersects(bodies):
                return None
            hit = np.flatnonzero(shapely.intersects(_body(k), verges))
            if len(hit):
                if i < len(members) - 1:
                    return None
                members[i] = _clip(k, int(hit[0]))
                if members[i] is None:
                    return None
    if avoid is not None and any(k.throat.buffer(mesh.VERGE_M).intersects(avoid) for k in members):
        return None
    lead = min(group, key=lambda k: k.priority)
    cluster = lead.cluster if lead.cluster is not None else int(lead.record["junction"])
    for k in members:
        k.cluster = cluster
        k.record["cluster"] = cluster
    return members, group


def _split_outline(members: list[_Candidate]) -> None:
    """Each stub's paved outline in a cluster: its throat where it's nearer its own centreline than any other's, and
    its carriageway, so its closure spans its own side road and not its neighbour's. Kept as it was where that doesn't
    make one polygon holding its centreline."""
    sites = np.vstack([k.centre for k in members])
    owner = np.concatenate([np.full(len(k.centre), i) for i, k in enumerate(members)])
    extent = shapely.union_all([k.throat for k in members]).envelope.buffer(100.0)
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(sites), extend_to=extent, ordered=True))
    if len(cells) != len(sites):
        return
    for i, k in enumerate(members):
        part = k.throat.intersection(shapely.union_all(cells[owner == i]))
        line = shapely.LineString(k.centre[:k.first + 1]).buffer(0.05)
        pieces = [g for g in shapely.get_parts(part) if g.geom_type == "Polygon" and g.intersects(line)]
        if not pieces:
            continue
        outline = _paved_outline(shapely.union_all(pieces), k.rows_xy, k.rows_n, k.half)
        if outline is None:
            continue
        rounded = np.round(np.asarray(outline.exterior.coords)[:-1], 2)
        if shapely.Polygon(rounded).buffer(0.05).contains(shapely.MultiPoint(np.asarray(k.record["rows"]["xy"]))):
            k.record["outline"] = rounded.tolist()


def _joins(j: dict, kept: list[_Candidate]) -> bool:
    """Whether a side road's line comes within JOINS_WITHIN_M of a kept stub's centreline past its first JOINS_FROM_M:
    it joins that road."""
    line = np.asarray(j["line"], float)
    far = line[cl.cumulative(line) > JOINS_FROM_M]
    if not len(far) or not kept:
        return False
    other = [k for k in kept if k.record["side"] == j["side"] and len(k.centre) > 1]
    return any(float(shapely.distance(shapely.LineString(k.centre), shapely.points(far)).min()) < JOINS_WITHIN_M
               for k in other)


PAIR_MOUTHS_M = 60.0  # two arms that join are drawn as one stub (`_pair`) only if they leave this close along the road
PAIR_JOIN_M = 100.0  # and become one road within this far along each
# A pair's stub down the middle, flares full size, is kept where its mouth runs no further along the road than a square
# stub of its width would (its width and a flare's radius either side) and PAIR_MOUTH_SLACK_M. Arms that leave the
# road far apart and converge make a line down the middle that leaves the road more skewed than either arm, its mouth
# and throat long: a paved slab over the island between them (Ridge Road: a 32 m mouth for arms 26 m apart). Then the
# stub is drawn at each share of the way between the arms (`PAIR_SHARES`, from the kept arm's line at 0 to the
# other's at 1), flares full size then smaller (SHRINK), and the one whose mouth is within that length and which
# paves least within PAIR_PAVED_M of the road is kept; where none's mouth is, the shortest mouth.
PAIR_SHARES = (0.5, 0.25, 0.75, 0.0, 1.0)
PAIR_MOUTH_SLACK_M = 2.0
PAIR_PAVED_M = 30.0


def _one_way(j: dict) -> bool:
    return str((j.get("tags") or {}).get("oneway") or "").strip().lower() in ("yes", "true", "1", "-1")


def _join_point(a: np.ndarray, b: np.ndarray) -> tuple[float, float] | None:
    """Where line `b` first comes within JOINS_WITHIN_M of line `a` past its first JOINS_FROM_M, as (metres along `a`,
    metres along `b`); None if it doesn't."""
    sb = cl.cumulative(b)
    n = max(int(math.ceil(sb[-1])), 1)
    ss = np.linspace(0.0, sb[-1], n + 1)
    pts = np.column_stack([np.interp(ss, sb, b[:, 0]), np.interp(ss, sb, b[:, 1])])
    la = shapely.LineString(a)
    d = shapely.distance(la, shapely.points(pts))
    hit = np.flatnonzero((ss > JOINS_FROM_M) & (d < JOINS_WITHIN_M))
    if not len(hit):
        return None
    k = int(hit[0])
    return float(shapely.line_locate_point(la, shapely.Point(pts[k]))), float(ss[k])


def _middle(a: np.ndarray, b: np.ndarray, ta: float, tb: float, share: float = 0.5) -> np.ndarray:
    """The line between two arms that join (`a` to `ta` along it, `b` to `tb`), a point every metre or so, each
    `share` of the way from `a`'s point to `b`'s at the same share of the way to the join (the middle at 0.5); then
    `a` on from the join."""
    n = max(int(math.ceil(max(ta, tb))), 2)
    f = np.linspace(0.0, 1.0, n + 1)
    sa, sb = cl.cumulative(a), cl.cumulative(b)
    pa = np.column_stack([np.interp(f * ta, sa, a[:, 0]), np.interp(f * ta, sa, a[:, 1])])
    pb = np.column_stack([np.interp(f * tb, sb, b[:, 0]), np.interp(f * tb, sb, b[:, 1])])
    beyond = a[sa > ta + 0.5]
    return np.vstack([(1.0 - share) * pa + share * pb, beyond])


def _pair(j: dict, k: _Candidate, m: _Mainline, share: float = 0.5) -> dict | None:
    """A side road `j` that joins kept stub `k`'s road, as one junction with it when they're the two arms of one road
    (both one-way, or both the same name; `k` kept first, so its closure level stands): its line down the middle of the two arms to where they join, then on along
    the joined road; its start between theirs; its width the joined road's, the class default for a two-way road of
    `k`'s class (one-way arms are mapped by their own lanes and width). As a roundabout's paired exits are
    (`core.roundabouts`). None where they aren't a pair: a link into another road, mouths more than PAIR_MOUTHS_M
    apart, or a join further than PAIR_JOIN_M along either. `share` places the line and its start between the arms,
    from `k`'s (0) to `j`'s (1), the middle at 0.5 (`PAIR_SHARES`)."""
    kj = k.junction
    if kj is None or k.cluster is not None or k.keep is not None or kj.get("paired_junction") is not None \
            or kj.get("paired_with") is not None:
        return None
    same_name = bool(j.get("name")) and j.get("name") == kj.get("name")
    if not ((_one_way(j) and _one_way(kj)) or same_name):
        return None
    if abs(float(j["at_m"]) - float(kj["at_m"])) > PAIR_MOUTHS_M:
        return None
    a, b = np.asarray(kj["line"], float), np.asarray(j["line"], float)
    if len(a) < 2 or len(b) < 2:
        return None
    met = _join_point(a, b)
    if met is None or max(met) > PAIR_JOIN_M:
        return None
    line = _middle(a, b, *met, share)
    at = (1.0 - share) * float(kj["at_m"]) + share * float(j["at_m"])
    tags = {t: v for t, v in (kj.get("tags") or {}).items() if t not in ("oneway", "lanes", "width")}
    return {**kj, "line": np.round(line, 2).tolist(), "at_m": round(at, 1), "xy": np.round(m.at(at), 2).tolist(),
            "tags": tags, "length_m": round(float(cl.cumulative(line)[-1]), 1),
            "paired_junction": j["id"], "paired_share": share}


def _draw_pair(j: dict, m: _Mainline, kept: list[_Candidate], dem_sample, width_factor: float,
               avoid: shapely.Geometry | None) -> tuple[_Candidate, _Candidate] | None:
    """A side road that joins a kept stub's road drawn with it as one stub between the two (`_pair`), fitted against
    the other kept stubs as `_fit` fits one: (the new stub, the kept stub it replaces), or None. Down the middle with
    full-size flares where its mouth isn't too long for its width, else the share of the way between the arms and the
    flares' size that pave least near the road (`PAIR_SHARES`)."""
    line = np.asarray(j["line"], float)
    far = line[cl.cumulative(line) > JOINS_FROM_M]
    for k in kept:
        if k.record["side"] != j["side"] or len(k.centre) < 2 or not len(far) or \
                float(shapely.distance(shapely.LineString(k.centre), shapely.points(far)).min()) >= JOINS_WITHIN_M:
            continue
        if _pair(j, k, m) is None:
            continue
        rest = [o for o in kept if o is not k]

        def fitted_at(share: float, scale: dict | None, k=k, rest=rest) -> _Candidate | None:
            pj = _pair(j, k, m, share)
            cand, _ = _drawn(pj, m, dem_sample, width_factor, scale)
            if cand is not None and avoid is not None:
                cand = next(iter(_keep_off([(cand, pj)], avoid, [])[0]), (None, pj))[0]
            return _fit(cand, m, rest)[0] if cand is not None else None

        def mouth(cand: _Candidate) -> float:
            a, b = cand.record["mouth"]["rows"]
            return float(m.s[b] - m.s[a])

        shrunk = {"upstream": SHRINK, "downstream": SHRINK}
        middle = fitted_at(0.5, None)
        longest = (middle.half * 2 + 2 * FLARE_RADIUS_M + PAIR_MOUTH_SLACK_M) if middle is not None else None
        if middle is None or mouth(middle) > longest:
            drawn = [d for d in (fitted_at(share, scale) for share in PAIR_SHARES for scale in (None, shrunk))
                     if d is not None]
            if not drawn:
                continue
            if longest is None:
                longest = drawn[0].half * 2 + 2 * FLARE_RADIUS_M + PAIR_MOUTH_SLACK_M
            ats = (float(j["at_m"]), float(k.junction["at_m"]))
            lo, hi = min(ats), max(ats)
            rows = slice(max(int(m.row(lo - PAIR_MOUTHS_M)), 0), int(m.row(hi + PAIR_MOUTHS_M)) + 2)
            near = shapely.LineString(m.xy[rows]).buffer(PAIR_PAVED_M)
            short = [d for d in drawn if mouth(d) <= longest]
            if short:  # the first of the least paved, so the middle and full-size flares where it's a tie
                paved = [shapely.Polygon(d.record["outline"]).buffer(0).intersection(near).area for d in short]
                middle = short[int(np.argmin(np.round(paved, 0)))]
            else:
                middle = min(drawn, key=mouth)
        middle.body = _body_poly(middle)
        return middle, k
    return None


def plan(junctions: list[dict], c, section, dem_sample, *, width_factor: float = 1.0,
         layouts: tuple[bool, ...] = (False,), flare_scale: float = 1.0, avoid: shapely.Geometry | None = None,
         clusters: bool = True) -> dict:
    """The stubs for the junctions junctions.json lists: the content of stubs.json (without `crs`). `c` and
    `section` are the centreline's and cross-section's arrays (`centreline.npz`, `section.npz`), `dem_sample` the
    region's elevation, `layouts` whether each layout is reversed (for the timing gates). `flare_scale` draws every
    flare at that share of its radius first (a roundabout's exits, `core.roundabouts`); `avoid` is ground a stub must
    keep off (a roundabout the route drives): one whose throat or flares' verges reach it is left out (`roundabout`),
    and one whose ribbon reaches it is cut short before it. With `clusters`, a stub that doesn't fit beside the others
    even with smaller flares is drawn with those it overlaps as one cluster where it can be (`_merge`)."""
    m = _Mainline(c, section)
    cands, skipped = [], []
    for j in junctions:
        if jn.gore_only(j):  # under 15 degrees: a gore stub where it can be (`core.forks`); its mouth still counts
            skipped.append({"junction": j["id"], "name": j.get("name"), "reason": "shallow"})
            continue
        if flare_scale == 1.0:
            cand, why = _drawn(j, m, dem_sample, width_factor)
        else:
            cand, why = _drawn(j, m, dem_sample, width_factor, {"upstream": flare_scale, "downstream": flare_scale})
        if cand is None:
            skipped.append({"junction": j["id"], "name": j.get("name"), "reason": why})
        else:
            cands.append((cand, j))
    if avoid is not None:
        cands, skipped = _keep_off(cands, avoid, skipped)
    kept: list[_Candidate] = []

    def redraw(k: _Candidate, first: int) -> _Candidate | None:
        again, _ = _drawn(k.junction, m, dem_sample, width_factor, k.scale, first)
        if again is not None and k.keep is not None:
            again = _clip(again, k.keep - again.first)
        if again is not None:
            again.cluster = k.cluster
        return again

    scales = [{"upstream": flare_scale, "downstream": flare_scale}, {"upstream": SHRINK, "downstream": SHRINK}]
    for cand, j in sorted(cands, key=lambda cj: cj[0].priority):
        fitted, reason = _fit(cand, m, kept)
        if reason == "overlaps":  # with smaller flares, it may fit beside the other
            again, _ = _drawn(j, m, dem_sample, width_factor, {"upstream": SHRINK, "downstream": SHRINK})
            if again is not None:
                fitted, reason = _fit(again, m, kept)
        if reason == "overlaps" and clusters:  # drawn with those it overlaps, as one patch
            merged = None
            for scale in scales:
                fresh, _ = _drawn(j, m, dem_sample, width_factor, scale)
                if fresh is not None and avoid is not None:
                    fresh = next(iter(_keep_off([(fresh, j)], avoid, [])[0]), (None, j))[0]
                merged = _merge(fresh, m, kept, redraw, avoid) if fresh is not None else None
                if merged is not None:
                    break
            if merged is not None:
                members, replaced = merged
                for k in members:
                    k.body = _body_poly(k)
                kept = [k for k in kept if all(k is not r for r in replaced)] + members
                continue
            if _joins(j, kept):
                reason = "joins"
                paired = _draw_pair(j, m, kept, dem_sample, width_factor, avoid)
                if paired is not None:
                    fitted, k = paired
                    kept = [o for o in kept if o is not k] + [fitted]
                    skipped.append({"junction": j["id"], "name": j.get("name"), "reason": "paired",
                                    "with": k.record["junction"]})
                    continue
        if fitted is None:
            skipped.append({"junction": j["id"], "name": j.get("name"), "reason": reason})
            continue
        fitted.body = _body_poly(fitted)
        kept.append(fitted)
    kept = _clear_gates(kept, junctions, c, section, layouts, skipped)
    # The outline as written (to the centimetre) must hold the stub's whole centreline, as the closures and the checks
    # read it.
    sound = []
    for k in kept:
        outline = shapely.Polygon(k.record["outline"]).buffer(0.05)
        if outline.contains(shapely.MultiPoint(np.asarray(k.record["rows"]["xy"], float))):
            sound.append(k)
        else:
            skipped.append({"junction": k.record["junction"], "name": k.record["name"], "reason": "outline"})
    kept = sound
    # A cluster left with one stub (the others left out) is a stub on its own; the others share out their outlines.
    by_cluster: dict[int, list[_Candidate]] = {}
    for k in kept:
        if k.cluster is not None:
            by_cluster.setdefault(k.cluster, []).append(k)
    for members in by_cluster.values():
        if len(members) == 1:
            members[0].cluster = None
            members[0].record.pop("cluster", None)
        else:
            _split_outline(members)
    kept.sort(key=lambda k: (k.record["station_m"], k.record["junction"]))
    return {"version": FORMAT_VERSION,
            "rule": {"flare_radius_m": FLARE_RADIUS_M, "flare_max_m": FLARE_MAX_M,
                     "flare_min_radius_m": FLARE_MIN_RADIUS_M, "blend_m": BLEND_M, "max_blend_grade": MAX_BLEND_GRADE,
                     "width_factor": width_factor},
            "stubs": [k.record for k in kept],
            "skipped": sorted(skipped, key=lambda s: s["junction"])}


def _keep_off(cands: list, avoid: shapely.Geometry, skipped: list) -> tuple[list, list]:
    """The candidates less any whose throat comes within a verge of `avoid`, each cut short where its ribbon (road and
    verges) would reach it."""
    shapely.prepare(avoid)
    out = []
    for cand, j in cands:
        if cand.throat.buffer(mesh.VERGE_M).intersects(avoid):
            skipped.append({"junction": j["id"], "name": j.get("name"), "reason": "roundabout"})
            continue
        hit = np.flatnonzero(shapely.intersects(_body(cand), avoid))
        if len(hit):
            cand = _clip(cand, int(hit[0]))
            if cand is None:
                skipped.append({"junction": j["id"], "name": j.get("name"), "reason": "roundabout"})
                continue
        out.append((cand, j))
    return out, skipped


def _clear_gates(kept: list[_Candidate], junctions: list[dict], c, section, layouts, skipped) -> list[_Candidate]:
    """The stubs less any whose mouth would leave a timing gate nowhere clear to stand: a gate end on a stub would
    fail validation ("gate spans the road"). The track stage moves gates out of mouths (`layout.gate_distances`)."""
    s = np.asarray(c["s"], float)
    while kept:
        by_id = {k.record["junction"]: k for k in kept}
        mouths = jn.mouths(junctions, s, c["xy"], c["heading"], section["half_left"], section["half_right"],
                           stubs={i: k.record for i, k in by_id.items()})
        drop = None
        for reverse in layouts:
            road = RoadModel.from_arrays(s, c["xy"], c["z"], c["heading"], c["curvature"], c["grade"],
                                         section["half_left"], section["half_right"], section["slope_left"],
                                         section["slope_right"], reverse)
            total = float(s[-1] - s[0])
            spans = [((total - (mo.s1 - s[0]), total - (mo.s0 - s[0])) if reverse else (mo.s0 - s[0], mo.s1 - s[0]),
                      mo) for mo in mouths]
            for d in gate_distances(road, sorted(sp for sp, _ in spans)):
                blocking = [by_id[mo.junction["id"]] for (lo, hi), mo in spans
                            if lo <= d <= hi and mo.junction["id"] in by_id]
                if blocking:
                    drop = max(blocking, key=lambda k: k.priority)
                    break
            if drop is not None:
                break
        if drop is None:
            return kept
        kept = [k for k in kept if k is not drop]
        skipped.append({"junction": drop.record["junction"], "name": drop.record["name"], "reason": "timing_gate"})
    return kept


# -- reading the plan -------------------------------------------------------------------------------------------------

def by_junction(stubs: list[dict] | None) -> dict[int, dict]:
    """Stubs (stubs.json's `stubs`), by their junction's id."""
    return {s["junction"]: s for s in stubs or []}


def pose(stub: dict):
    """The stub's centreline as a function of the distance in from the mainline's edge line (d, metres), giving
    (easting, northing, height, heading): heading in radians, east = 0, counter-clockwise, pointing into the stub.
    Past the end it carries on in a straight line at the last row's grade. This is the form `core.closures` places
    its props with."""
    r = stub["rows"]
    d, xy, z, hd = (np.asarray(r[k], float) for k in ("d", "xy", "z", "heading"))

    def at(x: float) -> tuple[float, float, float, float]:
        if x <= d[-1]:
            return (float(np.interp(x, d, xy[:, 0])), float(np.interp(x, d, xy[:, 1])), float(np.interp(x, d, z)),
                    float(np.interp(x, d, hd)))
        extra = x - d[-1]
        grade = float(r["grade"][-1])
        return (float(xy[-1, 0] + extra * math.cos(hd[-1])), float(xy[-1, 1] + extra * math.sin(hd[-1])),
                float(z[-1] + grade * extra), float(hd[-1]))

    return at


def surface_height(stub: dict, d: float, lateral: float) -> float:
    """The stub's road surface `lateral` metres to the left (+) or right (-) of its centreline, `d` metres in: straight
    from the centreline's height to each edge's, as the mesh is. Beyond an edge the surface's fall carries on."""
    r = stub["rows"]
    ds = np.asarray(r["d"], float)
    z = float(np.interp(d, ds, r["z"]))
    edge = float(np.interp(d, ds, r["z_left" if lateral >= 0 else "z_right"]))
    half = float(np.interp(d, ds, r["half_m"]))
    return z + (edge - z) * abs(lateral) / half


def ground_height(stub: dict, d: float, lateral: float, dem_sample=None) -> float:
    """The ground's height at a point beside or on the stub: its surface over the carriageway; its verge, falling
    `mesh.VERGE_FALL` over `mesh.VERGE_M` from the edge, beside it; beyond that the DEM (`dem_sample(x, y)`) where
    given, or the verge's outer height."""
    half = float(np.interp(d, stub["rows"]["d"], stub["rows"]["half_m"]))
    if abs(lateral) <= half:
        return surface_height(stub, d, lateral)
    edge = surface_height(stub, d, math.copysign(half, lateral))
    if abs(lateral) <= half + mesh.VERGE_M or dem_sample is None:
        return edge - mesh.VERGE_M * mesh.VERGE_FALL * min(abs(lateral) - half, mesh.VERGE_M) / mesh.VERGE_M
    e, n, _, hd = pose(stub)(d)
    x, y = e - math.sin(hd) * lateral, n + math.cos(hd) * lateral
    h = float(np.asarray(dem_sample(np.array([x]), np.array([y])))[0])
    return h if np.isfinite(h) else edge - mesh.VERGE_M * mesh.VERGE_FALL


# -- the meshes -------------------------------------------------------------------------------------------------------

SKIRTS_APART_M = 0.1  # each of two roads' skirts stops this far short of half way between them


def _eased(z: np.ndarray) -> np.ndarray:
    """An open stub's heights every metre, with its grade changing as evenly as it can: a street that climbs at 1 in 5
    from the edge of a level road is a sharp dip at 45 km/h. It leaves the road as the road slopes, ends up to
    OPEN_SHIFT_M higher or lower than it did, and is nowhere steeper than it was. Its slope hardly changes in its last
    OPEN_HOLD_M, so there's no crest at the joint: the road that carries on eases to its own over a longer way."""
    n, bend = len(z), np.abs(np.diff(z, 2))
    if n < 6 or bend.max() <= OPEN_BEND:
        return z
    # The least fastest change (`t`, not under OPEN_BEND) and, a little, the least distance from the heights it had (`e`).
    eye, zero = np.eye(n), np.zeros
    second, first = np.diff(eye, 2, axis=0), np.diff(eye, axis=0)
    grade = np.diff(z)
    steep = max(np.abs(grade).max(), 1e-6)
    rate = np.where(np.arange(n - 2) < n - 2 - OPEN_HOLD_M, 1.0, 0.2)[:, None]
    a_ub = np.vstack([np.hstack([second, zero((n - 2, n)), -rate]), np.hstack([-second, zero((n - 2, n)), -rate]),
                      np.hstack([first, zero((n - 1, n + 1))]), np.hstack([-first, zero((n - 1, n + 1))]),
                      np.hstack([eye, -eye, zero((n, 1))]), np.hstack([-eye, -eye, zero((n, 1))])])
    b_ub = np.concatenate([zero(2 * (n - 2)), np.full(2 * (n - 1), steep), z, -z])
    a_eq = np.hstack([eye[:2], zero((2, n + 1))])
    bounds = [(None, None)] * (n - 1) + [(z[-1] - OPEN_SHIFT_M, z[-1] + OPEN_SHIFT_M)] + [(0, None)] * n \
        + [(OPEN_BEND, None)]
    got = linprog(np.concatenate([zero(n), np.full(n, 1e-4 / n), [1.0]]), a_ub, b_ub, a_eq, z[:2],
                  bounds, method="highs")
    return got.x[:n] if got.success else z


def side_caps(xy: np.ndarray, nrm: np.ndarray, others: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """How far from each centreline point its skirt may reach on each side so it stays nearer its own centreline than
    any of `others` (another road's centreline points): for a point q at distance D, off to the side by a, at most
    D^2 / 2a, less SKIRTS_APART_M. Points further than `radius` don't count. Inf where nothing is near.

    The terrain fills the strip that leaves, and shares every point of both skirts' edges. Meeting half way, the two
    edges ran along each other with their points at different places, so they were up to 5 cm apart in height: slits of
    sky a metre or two long (Dec 2026: 31 on 8 km of coast road)."""
    n = len(xy)
    cap_l, cap_r = np.full(n, np.inf), np.full(n, np.inf)
    others = np.asarray(others, float).reshape(-1, 2)
    if not len(others):
        return cap_l, cap_r
    tree = cKDTree(others)
    for i, near in enumerate(tree.query_ball_point(np.asarray(xy, float), r=radius)):
        if not near:
            continue
        dv = others[near] - xy[i]
        d2 = (dv * dv).sum(axis=1)
        a = dv @ nrm[i]
        if (a > 1e-6).any():
            cap_l[i] = float((d2[a > 1e-6] / (2 * a[a > 1e-6])).min()) - SKIRTS_APART_M
        if (a < -1e-6).any():
            cap_r[i] = float((d2[a < -1e-6] / (-2 * a[a < -1e-6])).min()) - SKIRTS_APART_M
    return cap_l, cap_r


def _ahead(j: dict) -> np.ndarray:
    """Where the side road goes in the metres after a line that's cut short for another road of a network to carry on
    from (`pipeline.joins`), every metre: its heights are smoothed with those, so it's as steep at its end as the road
    is. Without them a street of 1 in 5 eased to 1 in 10 there."""
    line = np.asarray(j.get("beyond") or np.zeros((0, 2)), float).reshape(-1, 2)
    if len(line) < 2:
        return np.zeros((0, 2))
    s = cl.cumulative(line)
    at = np.arange(1.0, min(DEM_SMOOTH_M, s[-1]) + 1e-9)
    return np.column_stack([np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])])


def _ribbon_rows(stub: dict) -> np.ndarray:
    """The plan rows the stub's own ribbon is built on: from its first, every metre to FINE_ROWS_M, then every
    COARSE_STEP_M, and its last; every metre of one that's driven at speed (`open`), as the road is."""
    first, last = int(stub["ribbon_from_m"]), len(stub["rows"]["d"]) - 1
    if stub.get("open"):
        return np.arange(first, last + 1)
    fine = np.arange(first, min(max(int(FINE_ROWS_M), first), last) + 1)
    coarse = np.arange(fine[-1] + COARSE_STEP_M, last, COARSE_STEP_M).astype(int)
    return np.unique(np.concatenate([fine, coarse, [last]]))


def _centre(stub: dict, rows: np.ndarray | None = None) -> np.ndarray:
    xy = np.asarray(stub["rows"]["xy"], float)
    return xy[_ribbon_rows(stub) if rows is None else rows]


REACH_M = 2 * (mesh.VERGE_M + mesh.SKIRT_STEPS_M[-1] + 4.0)  # skirts further apart than this never meet


def mainline_caps(stubs: list[dict], xy: np.ndarray, heading: np.ndarray,
                  extra: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The mainline's skirt caps (`mesh.build_ribbon(skirt_cap_l=, skirt_cap_r=)`): held short of every stub's ribbon,
    and of `extra` centreline points (a roundabout's ring and its exits, `core.roundabouts.centres`)."""
    pts = np.vstack([_centre(s) for s in stubs]) if stubs else np.zeros((0, 2))
    if extra is not None and len(extra):
        pts = np.vstack([pts, np.asarray(extra, float).reshape(-1, 2)])
    return side_caps(np.asarray(xy, float), cl.normals(np.asarray(heading, float)), pts, REACH_M)


@dataclass
class Built:
    """The stubs' meshes and what the mainline and terrain need to make room for them."""

    meshes: list[Mesh]  # roads (1ROAD_J / 1GRAVEL_J / 1DIRT_J) and verges (1GRASS_J), packed by material per WINDOW_M
    cut: dict[str, np.ndarray]  # the mainline's verge and skirt quads taken out, per side (`mesh.ribbon_meshes`)
    edge_break: dict[str, np.ndarray]  # the mainline's rows whose edge line breaks, per side
    footprint: mesh.Footprint  # for the terrain (`mesh.terrain_meshes(extra=)`)
    stats: dict


def _triangulate(boundary: np.ndarray, inner: np.ndarray, keep: bool = False) -> np.ndarray:
    """Triangles over a simple polygon's boundary points (in order) and points inside it, indexing
    vstack([boundary, inner]); every boundary edge is a triangle's edge, and the triangles cover the polygon exactly.
    A Delaunay triangulation of them all, kept inside the polygon; if that loses an edge, the polygon's own
    constrained triangulation, without the inner points unless `keep` (`_insert`)."""
    poly = shapely.Polygon(boundary)
    pts = np.vstack([boundary, inner]) if len(inner) else boundary
    nb = len(boundary)

    def ok(tri):
        if not len(tri):
            return False
        p = pts[tri]
        area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                            - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
        if abs(area.sum() - poly.area) > 1e-6 * max(poly.area, 1.0) + 1e-4:
            return False
        edges = {frozenset(e) for t in tri.tolist() for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
        return all(frozenset((k, (k + 1) % nb)) in edges for k in range(nb))

    # About the points' own middle, as `mesh.terrain_meshes` does: at the region's northings (5 to 7 million metres)
    # Qhull's rounding can join a point to a far one past a nearer one.
    tri = Delaunay(pts - pts.mean(axis=0)).simplices
    cen = pts[tri].mean(axis=1)
    tri = tri[shapely.contains_xy(poly, cen[:, 0], cen[:, 1])]
    if ok(tri):
        return tri
    near = boundary - boundary.mean(axis=0)  # the same for GEOS
    index = {(float(x), float(y)): i for i, (x, y) in enumerate(near.tolist())}
    out = []
    try:
        parts = shapely.get_parts(shapely.constrained_delaunay_triangles(shapely.Polygon(near)))
    except shapely.errors.GEOSException as e:  # an outline that crosses itself
        raise ValueError("throat could not be triangulated") from e
    for g in parts:
        corners = np.asarray(g.exterior.coords)[:3]
        out.append([index[(float(x), float(y))] for x, y in corners.tolist()])
    tri = np.array(out, dtype=np.int64)
    if not ok(tri):
        raise ValueError("throat could not be triangulated")
    if keep and len(inner):
        full = _insert(tri, pts - boundary.mean(axis=0), nb)
        return full if ok(full) else tri
    return tri


def _insert(tri: np.ndarray, pts: np.ndarray, nb: int) -> np.ndarray:
    """A polygon's constrained triangulation (`tri`, over its boundary, the first `nb` of `pts`) with the rest of `pts`,
    all inside it, put in one at a time: each splits its triangle, and edges are swapped until no triangle's circle
    holds a point it can see (Lawson). The boundary's edges are never swapped."""
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    xy = pts.tolist()
    apex: dict[tuple[int, int], int] = {}  # each triangle's edges, anticlockwise, and the corner facing each

    def add(a, b, c):
        apex[a, b], apex[b, c], apex[c, a] = c, a, b

    def settle(a, b, k):  # the edge facing the new point `k`
        d = apex.get((b, a))
        if d is None or (a < nb and b < nb and (b - a) % nb in (1, nb - 1)):
            return
        (ax, ay), (bx, by), (cx, cy) = ((xy[i][0] - xy[d][0], xy[i][1] - xy[d][1]) for i in (a, b, k))
        inside = ((ax * ax + ay * ay) * (bx * cy - cx * by) - (bx * bx + by * by) * (ax * cy - cx * ay)
                  + (cx * cx + cy * cy) * (ax * by - bx * ay))
        if inside > 1e-9:
            del apex[a, b], apex[b, a]
            add(a, d, k)
            add(d, b, k)
            settle(a, d, k)
            settle(d, b, k)

    for a, b, c in tri.tolist():
        add(*((a, b, c) if cross(xy[a], xy[b], xy[c]) > 0 else (a, c, b)))
    for k in range(nb, len(xy)):
        # Its triangle: the one it's furthest inside.
        a, b, c = max(((a, b, c) for (a, b), c in apex.items() if a < b and a < c),
                      key=lambda t: min(cross(xy[t[0]], xy[t[1]], xy[k]), cross(xy[t[1]], xy[t[2]], xy[k]),
                                        cross(xy[t[2]], xy[t[0]], xy[k])))
        for e in ((a, b), (b, c), (c, a)):
            add(*e, k)
        for e in ((a, b), (b, c), (c, a)):
            settle(*e, k)
    return np.array([(a, b, c) for (a, b), c in apex.items() if a < b and a < c], dtype=np.int64)


def _dedupe(points: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = np.concatenate([[True], np.hypot(*np.diff(points, axis=0).T) > 1e-6])
    return points[keep], heights[keep]


def _tri_wave(x: np.ndarray) -> np.ndarray:
    return 1.0 - np.abs(np.mod(x, 2.0) - 1.0)


@dataclass(eq=False)
class _Leg:
    """One stub as `build` draws it: its ribbon's meshes, and its throat's pieces before triangulating."""

    st: dict
    side: str
    a: int
    b: int
    sb: mesh.Ribbon
    material: str
    tile: float
    window: int
    pieces: list  # its own road, then its left and right verges and skirts: (positions, uvs or None, triangles)
    flares: dict  # by name: (side of the stub, the road's row, points, heights), from the road's edge out
    across: np.ndarray  # its ribbon's first row of road vertices (easting, northing, height), in the ring's order
    ring: np.ndarray  # its throat's outline: the road's edge vertices, the downstream flare, across, the upstream
    ring_h: np.ndarray
    inner: np.ndarray  # its own cross-section's points inside the throat, and their heights
    inner_h: np.ndarray
    heading: float  # at its first row, for the throat's texture coordinates
    kerb: dict[str, np.ndarray] | None = None  # its ribbon's kerb weight on each side row by row, where it's kerbed


class _NoCluster(Exception):
    """A cluster's throats can't be drawn as one patch."""


def _verge_cols(sb: mesh.Ribbon, skirt: bool) -> tuple[slice, slice]:
    """The columns of a stub's left and right grass: its verges, with their skirts if `skirt`."""
    return (sb.left_cols, sb.right_cols) if skirt else mesh._verge_strips(sb)


def _leg(st: dict, rb: mesh.Ribbon, dem_sample, skirt: bool, others: np.ndarray, rising: str = "") -> _Leg:
    """`rising`: its sides ("L", "R") whose kerb rises from nothing at its first row, with no return to run on from."""
    side = jn.SIDE_CODE[st["side"]]
    a, b = st["mouth"]["rows"]
    r = st["rows"]
    ribbon_rows = _ribbon_rows(st)
    xy = np.asarray(r["xy"], float)
    z, zl, zr = (np.asarray(r[key], float) for key in ("z", "z_left", "z_right"))
    heading, curv = np.asarray(r["heading"], float), np.asarray(r["curvature"], float)
    half = np.asarray(r["half_m"], float)
    sel = ribbon_rows
    cap_l, cap_r = side_caps(xy[sel], cl.normals(heading[sel]), others, REACH_M)
    # A stub leaving a kerbed stretch (`core.kerbs`): its kerb runs on up its edges past the returns, then tapers off.
    kerb = path = None
    if st.get("kerb"):
        kerb = {sd: kerbs_core.stub_weights(ribbon_rows - ribbon_rows[0], True, rising=sd in rising,
                                             runs_on=bool(st.get("open"))) for sd in "LR"}
        path = {sd: kerbs_core.stub_ribbon(k) for sd, k in kerb.items()}
    sb = mesh.build_ribbon(xy[sel], z[sel], heading[sel], curv[sel], half[sel], half[sel],
                           (z[sel] - zl[sel]) / half[sel], (z[sel] - zr[sel]) / half[sel], dem_sample,
                           skirt_cap_l=cap_l, skirt_cap_r=cap_r,
                           **({"path_l": path["L"], "path_r": path["R"]} if path else {}))
    material = st["style"]
    tile = sec.tile_m(st["surface"], textures.ROAD_TILE_M, textures.GRAVEL_TILE_M)

    # The stub's own road and verges.
    rc = sb.road_cols
    e, n, h = sb.e[:, rc], sb.n[:, rc], sb.h[:, rc]
    nr, nc = e.shape
    u = np.linspace(0, 1, nc)
    if st.get("bare"):  # a local street with no painted lines (`section.unmarked_street`)
        u = mesh.unpainted_u(u, textures.edge_line_u(mesh.ROAD_TEXTURE[material]))
    uv = np.column_stack([np.tile(u, nr), np.repeat(ribbon_rows / tile, nc)])
    pieces = [(np.column_stack([e.ravel(), n.ravel(), h.ravel()]), uv, mesh._grid_triangles(nr, nc))]
    left, right = _verge_cols(sb, skirt)
    for side_, cols in (("L", left), ("R", right)):
        e, n, h = sb.e[:, cols], sb.n[:, cols], sb.h[:, cols]
        nr, nc = e.shape
        tri = mesh._grid_triangles(nr, nc)
        kerbed = None if kerb is None else (kerb[side_][:-1] > 0) | (kerb[side_][1:] > 0)
        if kerbed is not None and kerbed.any():  # the kerb (`kerb_pieces`) in place of the verge there
            gone = np.zeros((nr - 1, nc - 1), bool)
            gone[:, nc - 2 if side_ == "L" else 0] = kerbed
            keep = ~gone.ravel()
            tri = tri[np.concatenate([keep, keep])]
        pieces.append((np.column_stack([e.ravel(), n.ravel(), h.ravel()]), None, tri))

    # The throat: the mainline's edge vertices, the flares, the ribbon's first row, and the stub's own
    # cross-section inside it.
    edge_col = rb.road_cols.start if side == "L" else rb.road_cols.stop - 1
    main_edge = np.column_stack([rb.e[a:b + 1, edge_col], rb.n[a:b + 1, edge_col]])
    main_edge_h = rb.h[a:b + 1, edge_col]
    flares = {}
    for name in ("upstream", "downstream"):
        f = st["flares"][name]
        es = 1.0 if f["stub_side"] == "left" else -1.0
        pts = np.asarray(f["points"], float)
        fxy, fh = pts[:, :2].copy(), pts[:, 2].copy()
        row = a if name == "upstream" else b
        fxy[0], fh[0] = (rb.e[row, edge_col], rb.n[row, edge_col]), rb.h[row, edge_col]
        col = rc.start if es > 0 else rc.stop - 1
        fxy[-1], fh[-1] = (sb.e[0, col], sb.n[0, col]), sb.h[0, col]
        fxy, fh = _dedupe(fxy, fh)
        if st.get("open"):
            off = shapely.distance(shapely.LineString(main_edge), shapely.points(fxy)) > SPIKE_M
            off[[0, -1]] = True
            fxy, fh = fxy[off], fh[off]
        flares[name] = (es, row, fxy, fh)
    across = [(sb.e[0, cc], sb.n[0, cc], sb.h[0, cc]) for cc in range(rc.start, rc.stop)]  # stub's left to right
    if flares["downstream"][0] < 0:
        across = across[::-1]
    across = np.array(across)
    down, up = flares["downstream"], flares["upstream"]
    ring = np.vstack([main_edge, down[2][1:], across[1:-1, :2], up[2][::-1][:-1]])
    ring_h = np.concatenate([main_edge_h, down[3][1:], across[1:-1, 2], up[3][::-1][:-1]])
    first = int(st["ribbon_from_m"])
    inner, inner_h = [], []
    poly = shapely.Polygon(ring)
    shapely.prepare(poly)
    boundary = poly.exterior
    for kk in range(1, first):
        nrm = cl.normals(np.array([heading[kk]]))[0]
        for t in (1.0, 0.5, 0.0, -0.5, -1.0):
            p = xy[kk] + nrm * t * half[kk]
            if poly.contains(shapely.Point(p)) and boundary.distance(shapely.Point(p)) >= STEINER_CLEAR_M:
                inner.append(p)
                edge = zl[kk] if t > 0 else zr[kk]
                inner_h.append(z[kk] + (edge - z[kk]) * abs(t))
    if st.get("open"):
        inner, inner_h = _through(ring, ring_h, np.array(inner).reshape(-1, 2), np.array(inner_h), rb, sb, a, b, edge_col)
    return _Leg(st, side, a, b, sb, material, tile, int(st["station_m"] // WINDOW_M), pieces, flares, across, ring,
                ring_h, np.array(inner).reshape(-1, 2), np.asarray(inner_h, float), float(heading[first]), kerb)


def _through(ring: np.ndarray, ring_h: np.ndarray, inner: np.ndarray, inner_h: np.ndarray, rb: mesh.Ribbon,
             sb: mesh.Ribbon, a: int, b: int, edge_col: int) -> tuple[np.ndarray, np.ndarray]:
    """Points inside the throat of a side road that's driven at speed, as another road of a network is
    (`pipeline.joins`), and their heights: the surface that bends the least while it keeps the throat's edge and runs
    on from the road and from the stub as they slope. `inner`, `inner_h`: the stub's own points there. Their places are
    kept, and the heights of those next to its first full row. (A closed stub's throat is the stub's own cross-section
    inside its corners' heights, with a fold where they meet: 2% in a metre in a sharp corner, a jolt of 0.7 g at 59
    km/h.)"""
    poly = shapely.Polygon(ring)
    lo, hi = np.reshape(poly.bounds, (2, 2))
    e, n = np.meshgrid(*(np.arange(p + THROAT_STEP_M / 2, q, THROAT_STEP_M) for p, q in zip(lo, hi)))
    pts = np.column_stack([e.ravel(), n.ravel()])
    pts = pts[shapely.contains_xy(poly, *pts.T)]
    pts = pts[shapely.distance(poly.exterior, shapely.points(pts)) >= STEINER_CLEAR_M]
    if len(inner):
        pts = np.vstack([inner, pts[cKDTree(inner).query(pts)[0] >= STEINER_CLEAR_M]])
    if not len(pts):
        return pts, np.zeros(0)
    inward = 1 if edge_col == rb.road_cols.start else -1
    known, height = [ring], [ring_h]
    for r, rows, cols in ((rb, slice(max(a - THROAT_BESIDE_M, 0), b + THROAT_BESIDE_M + 1),
                           range(edge_col, edge_col + 3 * inward, inward)),
                          (sb, slice(1, THROAT_BESIDE_M + 1), range(sb.road_cols.start, sb.road_cols.stop))):
        for col in cols:
            known.append(np.column_stack([r.e[rows, col], r.n[rows, col]]))
            height.append(r.h[rows, col])
    if len(inner):
        first_row = np.column_stack([sb.e[0, sb.road_cols], sb.n[0, sb.road_cols]])
        by_row = cKDTree(first_row).query(inner)[0] <= THROAT_KEEP_M
        known.append(inner[by_row])
        height.append(inner_h[by_row])
    known, height = np.vstack(known), np.concatenate(height)
    _, one = np.unique(np.round(known, 2), axis=0, return_index=True)
    middle = ring.mean(axis=0)
    surface = RBFInterpolator(known[one] - middle, height[one], kernel="thin_plate_spline")
    return pts, surface(pts - middle)


def _throat_frame(pts: np.ndarray, leg: _Leg) -> tuple[np.ndarray, np.ndarray, float]:
    """Each point's (along, lateral) in the throat's texture frame, from the stub's ribbon's first row, and the
    width of the unmarked band its lateral is mirrored inside (`_throat_uv`)."""
    u0, u1 = THROAT_U[leg.material]
    band = (u1 - u0) * TEXTURE_WIDTH_M[leg.material]
    rc = leg.sb.road_cols
    o = np.array([leg.sb.e[0, rc.start + 2], leg.sb.n[0, rc.start + 2]])
    hd = leg.heading
    along = (pts - o) @ np.array([math.cos(hd), math.sin(hd)]) + int(leg.st["ribbon_from_m"])
    lateral = (pts - o) @ np.array([-math.sin(hd), math.cos(hd)])
    return along, lateral, band


def _throat_uv(pts: np.ndarray, leg: _Leg) -> np.ndarray:
    """Plain surface: (d, lateral) from the stub's ribbon's first row, the lateral mirrored inside an unmarked band."""
    u0, u1 = THROAT_U[leg.material]
    along, lateral, band = _throat_frame(pts, leg)
    return np.column_stack([u0 + (u1 - u0) * _tri_wave(lateral / band), along / leg.tile])


FOLD_STEP_M = 1.0  # points along each fold of the throat's texture this far apart (`_fold_points`)


def _fold_points(ring: np.ndarray, pts: np.ndarray, hts: np.ndarray, tri: np.ndarray,
                 leg: _Leg) -> tuple[np.ndarray, np.ndarray]:
    """Points inside a throat on the lines where its texture's lateral folds back (`_throat_uv`: every band's width
    across the stub's frame), a FOLD_STEP_M apart and STEINER_CLEAR_M clear of its edge and its other points, each at
    the height of the throat's surface as triangulated (`pts`, `hts`, `tri`): (points, heights). A triangle across a
    fold maps its texture as if it ran straight on, squashing and mirroring it: 40-60% of a throat's area streaked
    so before these. Triangulated with them, few triangles cross a fold."""
    along, lateral, band = _throat_frame(ring, leg)
    hd = leg.heading
    u, v = np.array([math.cos(hd), math.sin(hd)]), np.array([-math.sin(hd), math.cos(hd)])
    o = ring[0] - along[0] * u - lateral[0] * v  # the frame's origin, `along` counted from it
    folds = np.arange(math.ceil(lateral.min() / band), math.floor(lateral.max() / band) + 1) * band
    steps = np.arange(math.floor(along.min()), math.ceil(along.max()) + FOLD_STEP_M, FOLD_STEP_M)
    if not len(folds) or not len(steps):
        return np.zeros((0, 2)), np.zeros(0)
    aa, ll = np.meshgrid(steps, folds)
    cand = o + aa.ravel()[:, None] * u + ll.ravel()[:, None] * v
    poly = shapely.Polygon(ring)
    inside = shapely.contains_xy(poly, cand[:, 0], cand[:, 1])
    cand = cand[inside]
    if not len(cand):
        return np.zeros((0, 2)), np.zeros(0)
    cand = cand[shapely.distance(poly.exterior, shapely.points(cand)) >= STEINER_CLEAR_M]
    if len(pts) > len(ring) and len(cand):
        near, _ = cKDTree(pts[len(ring):]).query(cand)
        cand = cand[near >= STEINER_CLEAR_M]
    if not len(cand):
        return np.zeros((0, 2)), np.zeros(0)
    # Heights on the surface as it was: each point's triangle, by barycentric weights.
    q = pts[tri]
    found = np.full(len(cand), -1)
    w = np.zeros((len(cand), 3))
    for k, p in enumerate(cand):
        d1, d2, dp = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0], p - q[:, 0]
        den = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        ok = np.abs(den) > 1e-12
        b1 = np.where(ok, (dp[:, 0] * d2[:, 1] - dp[:, 1] * d2[:, 0]) / np.where(ok, den, 1.0), -1.0)
        b2 = np.where(ok, (d1[:, 0] * dp[:, 1] - d1[:, 1] * dp[:, 0]) / np.where(ok, den, 1.0), -1.0)
        hit = np.flatnonzero((b1 >= -1e-9) & (b2 >= -1e-9) & (b1 + b2 <= 1 + 1e-9))
        if len(hit):
            found[k] = hit[0]
            w[k] = (1.0 - b1[hit[0]] - b2[hit[0]], b1[hit[0]], b2[hit[0]])
    keep = found >= 0
    h = (w[keep] * hts[tri[found[keep]]]).sum(axis=1)
    return cand[keep], h


def _flare_verge(leg: _Leg, rb: mesh.Ribbon, name: str, main_kerb: tuple[float, float] | None = None,
                 ramp_m: float | None = None):
    """A mown verge along a flare, from the mainline's verge to the stub's: (piece, its outline, its outer edge's
    points and heights, None and None). Where the flare's a kerb return (`main_kerb`: the mainline's kerb weight and
    paved footpath width at the flare's row, or the stub kerbed), the piece is None and the fourth item the kerb's
    columns (`kerbs.columns`) round it, from the mainline's kerb to the stub's: the footpath ends there (Q8), and
    behind the kerb is grass at the kerb's height. With a pram ramp on the return (`ramp_m`, its centre's distance
    along the flare, `core.pram_ramps`), the last item is its weight per point (else None), and the footpath is
    carried round the return to it (`pram_ramps.return_paved`)."""
    es, row, fxy, fh = leg.flares[name]
    edge_col = rb.road_cols.start if leg.side == "L" else rb.road_cols.stop - 1
    verge_col = edge_col - 1 if leg.side == "L" else edge_col + 1
    rc = leg.sb.road_cols
    col = (rc.start - 1) if es > 0 else rc.stop
    outer_main = np.array([rb.e[row, verge_col], rb.n[row, verge_col]])
    outer_stub = np.array([leg.sb.e[0, col], leg.sb.n[0, col]])
    w0 = float(np.hypot(*(outer_main - fxy[0])))
    w1 = float(np.hypot(*(outer_stub - fxy[-1])))
    tang = np.gradient(fxy, axis=0)
    tang /= np.maximum(np.hypot(*tang.T), 1e-9)[:, None]
    perp = np.column_stack([-tang[:, 1], tang[:, 0]])
    if perp[0] @ (outer_main - fxy[0]) < 0:
        perp = -perp
    frac = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(fxy, axis=0).T))])
    frac /= max(frac[-1], 1e-9)
    outer = fxy + perp * (w0 + (w1 - w0) * frac)[:, None]
    outer_h = fh - mesh.VERGE_M * mesh.VERGE_FALL
    k_main, paved_main = main_kerb if main_kerb is not None else (0.0, 0.0)
    k_stub = float(leg.kerb["L" if es > 0 else "R"][0]) if leg.kerb is not None else 0.0
    if k_main > 0 or k_stub > 0:
        k = k_main + (k_stub - k_main) * frac
        k[0], k[-1] = k_main, k_stub  # exactly the mainline's and the stub's own, so their vertices are shared
        w = w0 + (w1 - w0) * frac
        behind = kerbs_core.RAMP_RISE_M + kerbs_core.PATH_FALL * np.maximum(w - kerbs_core.KC_WIDTH_M, 0.0)
        outer_h = fh + k * behind - (1 - k) * w * mesh.VERGE_FALL
    outer[0], outer_h[0] = outer_main, rb.h[row, verge_col]
    outer[-1], outer_h[-1] = outer_stub, leg.sb.h[0, col]
    if k_main > 0 or k_stub > 0:
        paved = np.zeros(len(fxy))
        paved[0] = paved_main
        p = None
        if ramp_m is not None and min(k_main, k_stub) >= 0.99:
            from mapcreator.core import pram_ramps

            d = pram_ramps.along(fxy)
            c = pram_ramps.return_row(d, ramp_m)
            if c is not None:
                p = kerbs_core.pram_weights(d, [c])
                paved = pram_ramps.return_paved(d, c, paved_main)
                # Paved to within a few centimetres of the outer edge is paved to it: no sliver of grass between.
                room = np.hypot(*(outer - fxy).T) - kerbs_core.CHANNEL_M
                paved = np.where(paved > room - 0.05, np.maximum(room, paved), paved)
                paved[0] = paved_main
        cols = kerbs_core.columns(np.column_stack([fxy, fh]), np.column_stack([outer, outer_h]), k,
                                  np.zeros(len(fxy)), paved, p)
        patch = mesh.strip_patch([c[:, :2] for c in (cols.lip, cols.back, cols.paved, cols.out)])
        return None, patch, (outer, outer_h), cols, p
    strip_xy = np.stack([fxy, outer], axis=1)  # (points, 2 columns, 2)
    strip_h = np.stack([fh, outer_h], axis=1)
    piece = (np.column_stack([strip_xy.reshape(-1, 2), strip_h.ravel()]), None, mesh._grid_triangles(len(fxy), 2))
    return piece, mesh.strip_patch([fxy, outer]), (outer, outer_h), None, None


def _cluster_throat(legs: list[_Leg], rb: mesh.Ribbon):
    """A cluster's throats as one patch (the lead stub first in `legs`): the outline of their union, every vertex one
    of theirs or where two flares cross, with its heights; the cross-section points inside it (where two throats
    overlap, the earlier stub's); its two outer flares (`outer_flares`, as (index, name)); and which outline points
    face the ground between two side roads (the inner flares' parts left on the outline). Raises `_NoCluster` if the
    union isn't one piece without a hole, or loses a vertex the road's edge, a ribbon's first row or an outer flare
    shares with another mesh."""
    polys = [shapely.Polygon(leg.ring) for leg in legs]
    if not all(p.is_valid for p in polys):
        raise _NoCluster("a throat isn't a simple polygon")
    union = shapely.union_all(polys)
    if union.geom_type != "Polygon" or len(union.interiors):
        raise _NoCluster("the throats don't make one piece")
    ext = np.asarray(union.exterior.coords)[:-1]
    known = np.vstack([leg.ring for leg in legs])
    known_h = np.concatenate([leg.ring_h for leg in legs])
    dist, idx = cKDTree(known).query(ext)
    on = dist < 1e-6
    ring, ring_h = ext.copy(), np.zeros(len(ext))
    ring[on], ring_h[on] = known[idx[on]], known_h[idx[on]]
    if (~on).any():  # where two flares cross: its height along each, averaged
        seg_a, seg_b = known, np.vstack([np.roll(leg.ring, -1, axis=0) for leg in legs])
        h_a, h_b = known_h, np.concatenate([np.roll(leg.ring_h, -1) for leg in legs])
        ab = seg_b - seg_a
        for i in np.flatnonzero(~on):
            t = np.clip(((ext[i] - seg_a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
            near = np.hypot(*(seg_a + ab * t[:, None] - ext[i]).T) < 1e-6
            if not near.any():
                raise _NoCluster("an outline point on no throat's edge")
            ring_h[i] = float((h_a[near] + (h_b[near] - h_a[near]) * t[near]).mean())
    ring, ring_h = _dedupe(ring, ring_h)
    if np.hypot(*(ring[0] - ring[-1])) <= 1e-6:
        ring, ring_h = ring[:-1], ring_h[:-1]
    keys = [(x, y) for x, y in ring.tolist()]
    on_ring = set(keys)
    edge_col = rb.road_cols.start if legs[0].side == "L" else rb.road_cols.stop - 1
    lo, hi = min(leg.a for leg in legs), max(leg.b for leg in legs)
    main = {(x, y) for x, y in np.column_stack([rb.e[lo:hi + 1, edge_col], rb.n[lo:hi + 1, edge_col]]).tolist()}
    across = {(x, y) for leg in legs for x, y in leg.across[:, :2].tolist()}
    across_inside = {(x, y) for leg in legs for x, y in leg.across[1:-1, :2].tolist()}
    outer = outer_flares([leg.st for leg in legs], union, lambda i, name: legs[i].flares[name][2])
    if outer is None:
        raise _NoCluster("an outer flare isn't on the outline")
    outer_pts = {(x, y) for i, name in outer for x, y in legs[i].flares[name][2].tolist()}
    if not (main <= on_ring and across <= on_ring and outer_pts <= on_ring):
        raise _NoCluster("the outline lost a shared vertex")
    gore = np.array([key not in main and key not in outer_pts and key not in across_inside for key in keys])

    poly = shapely.Polygon(ring)
    shapely.prepare(poly)
    boundary = poly.exterior
    inner, inner_h, owned = [], [], []
    for leg, own in zip(legs, polys):
        for p, h in zip(leg.inner, leg.inner_h):
            pt = shapely.Point(p)
            if not poly.contains(pt) or boundary.distance(pt) < STEINER_CLEAR_M or any(o.contains(pt) for o in owned):
                continue
            if inner and np.hypot(*(np.asarray(inner) - p).T).min() < STEINER_CLEAR_M:
                continue
            inner.append(p)
            inner_h.append(h)
        shapely.prepare(own)
        owned.append(own)
    return ring, ring_h, np.array(inner).reshape(-1, 2), np.asarray(inner_h, float), outer, gore


CORNER_M = mesh.BANK_MAX_M  # a corner's banks take in the road's back edge this far either side of the mouth


def _corner_banks(legs: list[_Leg], returns: list, rb: mesh.Ribbon, s: np.ndarray, kerbs, cut: dict, dem_sample,
                  others: np.ndarray) -> mesh.CornerBanks | None:
    """The banks in the corners beside the side roads (`mesh.CornerBanks`), from every kerbed back edge round them:
    the road's within CORNER_M of a mouth, the kerb returns' (`returns`: their outer edges' points and heights) and
    the stubs' own. None reaches past half way to another road (`others`: centreline points) or another part of this
    one. None where no back edge stands above the ground."""
    xy, h, lift_w = [], [], []
    centre = rb.road_cols.start + 2
    line = np.column_stack([rb.e[:, centre], rb.n[:, centre]])
    away = [np.asarray(others, float).reshape(-1, 2)]
    for leg in legs:
        if kerbs is not None:
            k = np.asarray(kerbs.k[leg.side], float)
            col = rb.road_cols.start - 1 if leg.side == "L" else rb.road_cols.stop
            taken = np.concatenate([[False], cut[leg.side]]) & np.concatenate([cut[leg.side], [False]])
            near = (s >= s[leg.a] - CORNER_M) & (s <= s[leg.b] + CORNER_M) & (k > 0) & ~taken
            xy.append(np.column_stack([rb.e[near, col], rb.n[near, col]]))
            h.append(rb.h[near, col])
            lift_w.append(k[near])
        if leg.kerb is not None:
            for sd, col in (("L", leg.sb.road_cols.start - 1), ("R", leg.sb.road_cols.stop)):
                on = leg.kerb[sd] > 0
                xy.append(np.column_stack([leg.sb.e[on, col], leg.sb.n[on, col]]))
                h.append(leg.sb.h[on, col])
                lift_w.append(leg.kerb[sd][on])
        mid = (leg.a + leg.b) // 2
        apart = np.hypot(*(line - line[mid]).T)
        away.append(line[circuit.gap(s, s[mid], s[-1], rb.closed) > mesh.OTHER_PART_RATIO * apart + CORNER_M])
    for pts, heights in returns:
        xy.append(pts)
        h.append(heights)
        lift_w.append(np.ones(len(pts)))
    if not xy or not sum(len(p) for p in xy):
        return None
    xy, h = np.vstack(xy), np.concatenate(h)
    lift = (h - np.asarray(dem_sample(xy[:, 0], xy[:, 1]), dtype=float)) * np.concatenate(lift_w)
    if not (lift > 0).any():
        return None
    away = np.vstack(away)
    room = cKDTree(away).query(xy)[0] / 2 if len(away) else np.full(len(xy), np.inf)
    return mesh.CornerBanks(xy, lift, room)


def _rising(leg: _Leg, i: int, outer, leg_of, legs: list[_Leg]) -> _Leg:
    """A cluster's `i`th leg with its kerb rising from nothing on each side whose flare isn't one of the cluster's
    `outer` ones. With no return to run on from, a full kerb's end stood open there: a wedge of sky 2 m long and 10 cm
    high over the edge of the ground between the two side roads (until Dec 2026)."""
    if leg.kerb is None:
        return leg
    sides = "".join("L" if es > 0 else "R" for name, (es, *_) in leg.flares.items() if (i, name) not in outer)
    return leg_of(next(k for k, other in enumerate(legs) if other is leg), sides) if sides else leg


def _material(leg: _Leg) -> str:
    """What a side road's drawn in: its setts, blocks or bricks (`core.cobbles`), or its style's own."""
    return cobbles.MATERIALS.get(leg.st.get("paving", ""), leg.material)


def build(stubs: list[dict], rb: mesh.Ribbon, s: np.ndarray, frame: LocalFrame, dem_sample, *, skirt: bool,
          main_xy: np.ndarray, name_tag: str = "", kerbs: "kerbs_core.Kerbs | None" = None,
          pram: dict | None = None, corners: np.ndarray | None = None) -> Built:
    """The stubs' meshes, the mainline's cut and edge break, and the terrain's footprint, from the plan's stubs.

    `rb` is the mainline's ribbon (built with `mainline_caps`), `s` its stations, `main_xy` its centreline points.
    With `skirt` False (ground classes) the stubs' verge meshes are the 2 m verge alone, and their skirts go with the
    terrain, as the mainline's do. `name_tag` goes after the `_J` in their meshes' names (a roundabout's exits, whose
    road is its ring: `1ROAD_JR0_000`); `main_xy` is every other road's centreline their skirts stop short of.

    Stubs with the same `cluster` (`_merge`) are drawn as one patch: each its own ribbon, their throats one
    triangulation over the outline of their union, a mown verge along the cluster's two outer flares only, and the
    ground between two of its side roads left to the terrain, which shares the inner flares' points. A cluster whose
    throats don't make one patch here is drawn as its lead stub alone, the others left undrawn for the checks to find
    (`faults`: `not_drawn`), so `settle` leaves them out and builds again.

    With `corners` (the centreline points of roads other than `rb`'s and the stubs, or an empty array), the ground in
    the corners beside kerbed side roads eases down from their footpaths and returns (`_corner_banks`): `rb`'s skirts
    and the stubs' are raised to it in place, and `rb.corners` has it for the terrain (`mesh.Ribbon.run_out`)."""
    rows = len(s)
    cut = {"L": np.zeros(rows - 1, bool), "R": np.zeros(rows - 1, bool)}
    edge_break = {"L": np.zeros(rows, bool), "R": np.zeros(rows, bool)}
    roads: dict[tuple[str, int], list] = {}
    grass: dict[int, list] = {}
    ribbons, patches, edges = [], [], []
    kerb_pieces, returns = kerbs_core.Pieces.empty(), [0]  # the kerb returns and the stubs' own kerbs (`core.kerbs`)
    ramps_on_returns = [0]
    legs_drawn: list[_Leg] = []
    return_edges: list = []  # the kerb returns' outer edges
    centres = [_centre(st) for st in stubs]
    vertices, merged = 0, 0
    # A stub's skirt stops short of other stubs' ribbons, and of its cluster's other throats as well: their whole
    # centrelines.
    whole = [np.asarray(st["rows"]["xy"], float) if st.get("cluster") is not None else c
             for st, c in zip(stubs, centres)]

    def leg_of(k: int, rising: str = "") -> _Leg:
        st = stubs[k]
        return _leg(st, rb, dem_sample, skirt, np.vstack(
            [main_xy] + [whole[i] if st.get("cluster") is not None and other.get("cluster") == st["cluster"] else c
                         for i, (other, c) in enumerate(zip(stubs, centres)) if i != k]), rising)

    legs = [leg_of(k) for k in range(len(stubs))]
    groups: dict[tuple, list[_Leg]] = {}
    for k, leg in enumerate(legs):
        key = ("cluster", leg.st["cluster"]) if leg.st.get("cluster") is not None else ("own", k)
        groups.setdefault(key, []).append(leg)

    def drawn(leg: _Leg) -> None:
        if leg.kerb is not None:  # its kerb up its edges past the returns (`core.kerbs`)
            d = np.asarray(_ribbon_rows(leg.st), float)
            for sd, k in leg.kerb.items():
                q, zero = (k[:-1] > 0) | (k[1:] > 0), np.zeros(len(k))
                cols = kerbs_core.ribbon_columns(leg.sb, sd, k, zero, zero)
                kerbs_core.add_strip(kerb_pieces, cols, q, d, np.full(len(q), leg.window), np.zeros(len(q), bool))
        legs_drawn.append(leg)
        cut[leg.side][leg.a:leg.b] = True
        edge_break[leg.side][leg.a + 1:leg.b] = True
        ribbons.append(leg.sb)
        roads.setdefault((_material(leg), leg.window), []).append(leg.pieces[0])
        for piece in leg.pieces[1:]:
            grass.setdefault(leg.window, []).append(piece)

    def throat(lead: _Leg, ring, ring_h, inner, inner_h) -> None:
        whole = bool(lead.st.get("open"))  # driven at speed: never without its points inside
        tri = _triangulate(ring, inner, whole)
        pts = np.vstack([ring, inner]) if len(inner) else ring
        hts = np.concatenate([ring_h, inner_h])
        fold, fold_h = _fold_points(ring, pts, hts, tri, lead)  # so few triangles cross a fold of its texture
        if len(fold):
            try:
                more = _triangulate(ring, np.vstack([inner, fold]) if len(inner) else fold, whole)
            except ValueError:
                more = tri
            if len(more) and more.max() >= len(pts):  # not the fallback without inner points
                tri, pts, hts = more, np.vstack([pts, fold]), np.concatenate([hts, fold_h])
        roads.setdefault((_material(lead), lead.window), []).append(
            (np.column_stack([pts, hts]), _throat_uv(pts, lead), tri))
        patches.append(ring)

    def verge(leg: _Leg, name: str) -> None:
        row = leg.flares[name][1]
        main_kerb = (float(kerbs.k[leg.side][row]), float(kerbs.paved[leg.side][row])) if kerbs is not None else None
        ramp_m = (pram or {}).get((leg.st["junction"], name))
        piece, patch, edge, cols, p = _flare_verge(leg, rb, name, main_kerb, ramp_m)
        if cols is None:
            grass.setdefault(leg.window, []).append(piece)
        else:  # a kerb return (`core.kerbs`), its footpath the route's concrete or asphalt where it's carried round
            fxy = cols.lip[:, :2]
            along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(fxy, axis=0).T))])
            q = np.ones(len(fxy) - 1, bool)
            conc = np.full(len(q), bool(kerbs.concrete[leg.side][row]) if kerbs is not None else False)
            kerbs_core.add_strip(kerb_pieces, cols, q, along, np.full(len(q), leg.window), conc, p)
            returns[0] += 1
            return_edges.append(edge)
            ramps_on_returns[0] += int(p is not None)
        patches.append(patch)
        edges.append(edge)

    for (_, key), group in groups.items():
        if len(group) > 1:
            lead = next((leg for leg in group if leg.st["junction"] == key), group[0])
            group = [lead] + [leg for leg in group if leg is not lead]
            try:
                ring, ring_h, inner, inner_h, outer, gore = _cluster_throat(group, rb)
                _triangulate(ring, inner)
            except (_NoCluster, ValueError, shapely.errors.GEOSException):
                group = [lead]  # the others aren't drawn, and the checks leave them out
            else:
                # A side with no return, between two of the side roads: its kerb rises from nothing there.
                group = [_rising(leg, i, outer, leg_of, legs) for i, leg in enumerate(group)]
                for leg in group:
                    drawn(leg)
                throat(lead, ring, ring_h, inner, inner_h)
                for i, name in outer:
                    verge(group[i], name)
                if gore.any():
                    edges.append((ring[gore], ring_h[gore]))
                merged += 1
                continue
        (leg,) = group
        try:
            _triangulate(leg.ring, leg.inner)
        except ValueError:  # not drawn, so the checks leave it out (`settle`): a side road never fails a build
            continue
        drawn(leg)
        throat(leg, leg.ring, leg.ring_h, leg.inner, leg.inner_h)
        for name in ("upstream", "downstream"):
            verge(leg, name)

    if corners is not None:
        rb.corners = _corner_banks(legs_drawn, return_edges, rb, np.asarray(s, float), kerbs, cut, dem_sample, corners)
        if rb.corners is not None:
            rb.corners.raise_skirt(rb, dem_sample)
            for leg in legs_drawn:
                rb.corners.raise_skirt(leg.sb, dem_sample)
                for (pos, _, _), cols in zip(leg.pieces[1:], _verge_cols(leg.sb, skirt)):
                    pos[:, 2] = leg.sb.h[:, cols].ravel()

    meshes: list[Mesh] = kerbs_core.meshes(kerb_pieces, frame, tag=f"J{name_tag}")
    letter = {"road": "", "road_plain": "N", "gravel": "", "gravel_narrow": "N", "dirt": "", "dirt_narrow": "N"}
    for (material, window), pieces in sorted(roads.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        key = sec.mesh_key(sec.STYLES.index(material)) if material in letter else sec.mesh_key(0)
        name = f"{key}_J{name_tag}{window:03d}{letter.get(material, material.removeprefix('road_')[:2].upper())}"
        meshes += cobbles.lay(mesh.soup_meshes(name, material, pieces, frame))
    for window, pieces in sorted(grass.items()):
        # As the mainline's verges: AC x and z over 6 m, so they meet without a seam.
        pieces = [(p, frame.to_ac(p[:, 0], p[:, 1], p[:, 2])[:, [0, 2]] / 6.0, t) for p, _, t in pieces]
        meshes += mesh.soup_meshes(f"1GRASS_J{name_tag}{window:03d}", "grass", pieces, frame)
    for msh in meshes:
        vertices += len(msh.positions)
    stats = {"stubs": len(stubs), "meshes": len(meshes), "vertices": vertices,
             "triangles": int(sum(len(msh.triangles) for msh in meshes)),
             "length_m": round(sum(st["length_m"] - st["ribbon_from_m"] for st in stubs), 1)}
    if merged:
        stats["clusters"] = merged
    if returns[0]:
        stats["kerb_returns"] = returns[0]
    if ramps_on_returns[0]:
        stats["pram_ramps_on_returns"] = ramps_on_returns[0]
    return Built(meshes, cut, edge_break, mesh.Footprint(cut, ribbons, patches, edges), stats)


# -- checking them as built ---------------------------------------------------------------------------------------

CLOSURE_PREFIXES = ("CLOSURE_", "POLICE_", "1WALL_CLOSURE_", "1WALL_POLICE")


def faults(stubs: list[dict], ground: list[Mesh], closure_meshes: list[Mesh], c, section,
           frame: LocalFrame, extra: list | None = None) -> dict[int, list[str]]:
    """What's wrong with each stub as built, by its junction's id, for those with anything: the validator's own checks
    (`validate.stub_failures`: drawn as road along its centreline, joined to the road with no gap or step, no hole in
    the ground round it, no ground over its road) on the road, verge, stub and terrain meshes just built (`ground`);
    and `closure_off`, where a closure's or police car's vertex stands more than `validate.CLOSURE_ON_STUB_M` off every
    stub's paved outline, put down to the nearest. The mesh stage leaves out every stub listed, so the validator, which
    runs the same checks on the KN5, finds nothing to warn of. `extra`: more (key, `validate.StubCheck`) pairs checked
    alongside (a roundabout's ends, ring and exits, `core.roundabouts.checks`), whose closures count as on a stub too."""
    from mapcreator.core import validate

    checks = [(st["junction"], validate.stub_check(st, c["s"], c["xy"], c["heading"], section["half_left"],
                                                   section["half_right"], frame)) for st in stubs]
    checks += list(extra or [])
    out = {k: list(v) for k, v in validate.stub_failures(validate.mesh_nodes(ground), checks).items() if v}
    pts = [np.asarray(m.positions, float)[:, [0, 2]] for m in closure_meshes if m.name.startswith(CLOSURE_PREFIXES)]
    if pts and checks:
        xz = np.vstack(pts)
        paved = [chk.paved for _, chk in checks]
        zone = shapely.unary_union([p.buffer(validate.CLOSURE_ON_STUB_M) for p in paved])
        off = xz[~shapely.contains_xy(zone, xz[:, 0], xz[:, 1])]
        if len(off):
            near = np.argmin(np.column_stack([shapely.distance(p, shapely.points(off)) for p in paved]), axis=1)
            for k in np.unique(near):
                out.setdefault(checks[int(k)][0], []).append("closure_off")
    return out


def settle(stubs: list[dict], build, check, rebuilds: int = 3, log=None):
    """Build with `stubs`, check, and build again without any stub the check finds faulty, until none is: `build(stubs)`
    gives a result, `check(stubs, result)` the faults by junction id (`faults`). Each round leaves out at least one;
    after `rebuilds` rounds every stub goes, so a side road never fails a build. Returns the stubs kept, the last
    result, and the stubs left out as `skipped` records (reason `build_check`, with their `faults`)."""
    dropped: list[dict] = []
    for attempt in range(rebuilds + 2):
        result = build(stubs)
        found = check(stubs, result) if stubs else {}
        if not found:
            return stubs, result, dropped
        for st in stubs:
            if st["junction"] in found:
                why = found[st["junction"]]
                dropped.append({"junction": st["junction"], "name": st.get("name"), "reason": "build_check",
                                "faults": why})
                if log is not None:
                    log.warning("side-road stub left out: %s (junction %s) at %.0f m: %s",
                                st.get("name") or "an unnamed road", st["junction"], st["station_m"], ", ".join(why))
        if attempt >= rebuilds:
            if log is not None:
                log.warning("side-road stubs all left out of this build after %d tries", attempt + 1)
            dropped += [{"junction": st["junction"], "name": st.get("name"), "reason": "build_check", "faults": []}
                        for st in stubs if st["junction"] not in found]
            stubs = []
        else:
            stubs = [st for st in stubs if st["junction"] not in found]
    return stubs, build(stubs), dropped
