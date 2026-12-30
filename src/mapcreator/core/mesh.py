"""Geometry: the road ribbon, verges and skirts, and the terrain around them.

Everything is built in region coordinates (E, N, H) and only converted to AC
axes at the end. The pieces share vertices exactly where they meet, so there
are no gaps for a car to fall through:

- **Road:** a cross-section of 5 points every metre, carrying the crown and camber.
- **Verge:** 2 m of grass falling away from the road edge.
- **Skirt:** points beyond the verge that sit on the DEM, so cuttings and
  embankments form by themselves. On the inside of tight bends the skirt is
  shortened before it can fold over itself.
- **Terrain:** a Delaunay surface over nested 4 / 8 / 16 m lattices, and 32 m
  beyond 300 m, out to the corridor width. One triangulation spans every ring,
  so they join without seams. Its inner boundary is the skirt's outer edge,
  vertex for vertex: every edge of that outline is one of the terrain's
  (`_constrain`), so no triangle reaches across it.

Side roads' stubs (`core.stubs`) add more ground the road takes (`Footprint`): the mainline's verge and skirt are
cut across each mouth, and the terrain leaves room for the stubs, their flares and verges, sharing their outline
vertices as it shares the ribbon's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.spatial import Delaunay, cKDTree

from mapcreator import cpus, memory
from mapcreator.core import circuit, class_edges, classmap, cobbles, textures
from mapcreator.core.scene import MAX_VERTICES, LocalFrame, Mesh
from mapcreator.core.section import STYLES, is_unsealed, mesh_key
from mapcreator.core.textures import GRAVEL_TILE_M, ROAD_TILE_M
from mapcreator.core.unique_rows import unique_rows

VERGE_M = 2.0
LEG_REACH_M = 0.25  # the least verge and skirt beside another leg of the route (`build_ribbon`'s `leg_l`)
DECK_SKIRT_M = 0.15  # ...and the least skirt past a bridge's kerb strip there
BANK_RUN = 12.0  # a footpath standing above the ground behind it eases down to it over this many times its height...
BANK_MAX_M = 10.0  # ...and this far at most, on top of the ground's own fall (`_ease_to_path`)
BANK_TAPER = 0.5  # how fast that run may change along the road
VERGE_FALL = 0.06
VERGE_EASE_M = 10.0  # along the road, where a verge climbs to a bank (`build_ribbon`'s `verge_climb`)
SKIRT_STEPS_M = (2.0, 5.0, 10.0)  # beyond the verge
CHUNK_M = 200.0
# Terrain lattice spacing by distance from the centreline: (up to metres, spacing).
LATTICE = ((60.0, 4.0), (140.0, 8.0), (300.0, 16.0))
CUT_WITHIN_M = 50.0  # from the road's middle: its half width and `classmap.CUT_REACH_M`
# `cut_along` leaves off, or leaves on, less than this of a triangle. At 0.02 a triangle was often left whole where the one
# beside it was cut: the new point lay on its edge, and hairs of sky showed along footpaths (Dec 2026).
CUT_LEAST_M2 = 1e-4
CUT_AT_ONCE = 1 << 17  # triangles it makes shapes of at a time
POINT_CLEAR_M = 2.0
CLASS_EDGE_M = 24.0  # where two ground classes meet, longer edges than this are halved (`core.class_edges`)
OUTER_LATTICE_M = 32.0  # spacing beyond the last ring, out to the corridor's edge: distant hills, far towers
LATTICE_BLOCK_M = 512.0  # the lattice is made in blocks this size, skipping those far from the road
TOUCH_CELL_M, TOUCH_CELLS = 8.0, 1e6  # `may_touch`'s grid: its cells' size, larger where that would be more cells than this
FOLD_FRACTION = 0.8  # skirt may reach at most this share of the local radius on the inside of a bend
# Road distance over straight distance above which a nearby centreline point is another part of the route.
OTHER_PART_RATIO = 1.4
LIMITS_AT_ONCE = 5000  # stations whose neighbours are looked at together
# A corner of the terrain's re-triangulated patches (`_constrain`) this close to one of its points is that point.
SAME_POINT_M = 1e-6
PATCH_LEAST_M2 = 1e-6  # a smaller triangle of a piece takes no ground (`strip_patch`), nor is a smaller hole any
# Where two pieces' outlines cross, each piece's edge is followed on to its next point within this (`_crossings`).
CROSSING_REACH_M = 12.0
# Where two pieces' outlines cross, the terrain's point stands this far inside both their edges, or takes the nearer
# edge's end inside the footprint when that's nearer than twice the move (`_crossings`). Rounding to the KN5's 32-bit
# floats moves a point by up to about 2 mm 30 km from the track's origin, so the inset keeps well clear of that.
CROSSING_INSET_M = 0.02
# Where only one edge runs on into the footprint, its end there is taken within this.
CROSSING_TAKE_M = 2.0
# Where the two edges cross further apart in height than this, faces close the gaps the sky would show through
# (`_step_faces`). On fourteen town and country roads (Dec 2026) 6 of 275 crossings were over 3 cm, the worst 0.2 m; a
# footpath's square corner over its neighbour's skirt gives 0.1 to 0.3 m.
STEP_FACE_M = 0.02
STEP_MESH = "GROUND_STEPS"
STEP_POINT_M = 0.002  # a face's corner this near a footpath's is the footpath's (32-bit floats, as above)
# The faces under footpaths' edges that stand over other ground (`ground_hems`): this far below them, no less and no more
# (a deck's path stands higher over the ground), looked for this far outside the edge.
HEM_MIN_M, HEM_MAX_M = 0.02, 0.6
HEM_OUT_M = 0.02
# Where two levels of a road lie against each other (Jacob's Ladder, Ben Lomond), the bank between them stands upright: its
# triangles have no area in plan and are left out, 4 to 8 m of them. Up to this much is closed where the lower ground ends
# within SEAM_M of the upper's edge, at that level; a deck or a portal stands over ground that carries on.
HEM_TALL_M, SEAM_M, SEAM_LEVEL_M = 15.0, 0.05, 0.5
HEM_NEAR_M = 6.0  # a road's and a footpath's points are no further apart than this
SEAM_NEAR_M = 30.0  # and such a bank is as far from the road as its skirt is wide
HEM_UV_M = 3.0
HEM_TRIANGLES = 100_000  # looked through at a time
FOLD_LEAST_M = 0.005
# Terrain in ground classes (`terrain_meshes(ground=...)`): a class's mesh gathers its triangles from consecutive
# 400 m chunks until it holds about CLASS_MESH_TRIANGLES, or spans CLASS_MESH_CHUNKS chunks (3.2 km) with at least a
# quarter of that. So the track has about as many terrain meshes as without classes, not a mesh per class per chunk
# (33 -> 167 on Grasstree Hill, and draw calls with them), and a class found in a few small patches is one mesh.
CLASS_MESH_TRIANGLES = 24_000
CLASS_MESH_CHUNKS = 8
# Classed terrain's texture coordinates can be warped by up to about UV_WARP_M, in long, smooth waves of world
# position (`warped_uv`), so a texture's repeat doesn't line up into rows across open ground. Its wavelengths are long
# beside the lattice, and since it's a function of position alone, neighbouring meshes still meet without a seam.
UV_WARP_M = 4.0
UV_WARP_WAVES_M = (71.0, 113.0, 83.0, 127.0)
# Across a side road's mouth the edge line breaks (`ribbon_meshes(edge_break=)`): the outer road column's u moves
# this far inside the painted line's outer edge (`textures.edge_line_u`), so the quad beside it shows plain asphalt.
EDGE_BREAK_MARGIN_U = 0.012


class CornerBanks:
    """The ground's height over the DEM in the corners between a road and its side roads, where their footpaths and
    kerb returns stand above it. Beside a side road's mouth the road's skirt and the side road's are each held to
    0.5 m or so, and a kerb return has none, so a fade along any one of them (`_ease_to_path`) has no room: the whole
    difference went in a step of up to 1 in 1 (West Hobart and New Town, Dec 2026). Here the back edges round the
    corner share the ground between them: it stands over the DEM by their heights, each weighted by one over its
    distance squared, so it meets every one at its own height, and that fades out evenly with the distance to the
    nearest, as a bank on the open road does: over BANK_RUN times the height, BANK_MAX_M at most.

    `xy`, `lift`: the back edges' points and their heights over the DEM. `room`: how far each may reach."""

    def __init__(self, xy: np.ndarray, lift: np.ndarray, room: np.ndarray):
        self.xy, self.lift = np.asarray(xy, float), np.nan_to_num(np.asarray(lift, float))
        self.room = np.minimum(np.asarray(room, float), BANK_MAX_M)
        self.tree = cKDTree(self.xy)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """How far over the DEM the ground stands at `points` (n, 2): 0 where the back edges stand below it."""
        points = np.asarray(points, float)
        nearest = self.tree.query(points, distance_upper_bound=BANK_MAX_M)[0]
        near = np.flatnonzero(np.isfinite(nearest))
        out = np.zeros(len(points))
        if not len(near):
            return out
        pairs = self.tree.sparse_distance_matrix(cKDTree(points[near]), BANK_MAX_M, output_type="ndarray")
        i, j = pairs["i"], pairs["j"]
        weight = 1.0 / np.maximum(pairs["v"], 1e-3) ** 2
        total = np.bincount(j, weight, len(near))
        lift = np.maximum(np.bincount(j, weight * self.lift[i], len(near)) / total, 0.0)
        far = np.minimum(BANK_RUN * lift, np.bincount(j, weight * self.room[i], len(near)) / total)
        out[near] = lift * np.clip(1.0 - nearest[near] / np.maximum(far, 1e-9), 0.0, 1.0)
        return out

    def raise_skirt(self, rb: Ribbon, dem_sample) -> None:
        """The ribbon's skirts, past their verges' outer edges, raised to these banks where they lie lower."""
        for cols in (slice(0, rb.road_cols.start - 1), slice(rb.road_cols.stop + 1, rb.e.shape[1])):
            e, n = rb.e[:, cols], rb.n[:, cols]
            add = self(np.column_stack([e.ravel(), n.ravel()]))
            on = np.flatnonzero(add > 0)
            if len(on):
                ground = np.asarray(dem_sample(e.ravel()[on], n.ravel()[on]), dtype=float) + add[on]
                r, c = np.unravel_index(on, e.shape)
                h = rb.h[:, cols]  # a view
                h[r, c] = np.fmax(h[r, c], ground)


def beside_road(xy, z, heading, sec, paths: dict | None, dem_sample):
    """`dem_sample` with the ground beside the road as the road's ribbon raises it (`build_ribbon`): up to the verge's or
    the footpath's back edge where that stands over the elevation model, easing down to it behind (`CornerBanks`). An
    estimate for the scenery stage, which runs beside the mesh stage, of where a building's floor has to be to show.
    `paths`: `kerbs.Kerbs.ribbon()`, or None."""
    xy, z, heading = np.asarray(xy, float), np.asarray(z, float), np.asarray(heading, float)
    points, lifts = [], []
    for side, name, sign in (("l", "left", 1.0), ("r", "right", -1.0)):
        half, slope = np.asarray(sec[f"half_{name}"], float), np.asarray(sec[f"slope_{name}"], float)
        width, rise = np.full(len(xy), VERGE_M), np.full(len(xy), -VERGE_M * VERGE_FALL)
        if paths is not None:
            w, r = (np.asarray(a, float) for a in paths[f"path_{side}"][:2])
            width, rise = np.where(np.isfinite(w), w, width), np.where(np.isfinite(w), r, rise)
        out = sign * (half + width)
        p = xy + np.column_stack([-np.sin(heading), np.cos(heading)]) * out[:, None]
        points.append(p)
        lifts.append(z - slope * half + rise - np.asarray(dem_sample(p[:, 0], p[:, 1]), float))
    banks = CornerBanks(np.vstack(points), np.concatenate(lifts), np.full(2 * len(xy), BANK_MAX_M))

    def sample(e, n):
        e, n = np.asarray(e, float), np.asarray(n, float)
        return np.asarray(dem_sample(e, n), float) + banks(np.column_stack([e.ravel(), n.ravel()])).reshape(e.shape)

    return sample


@dataclass
class Ribbon:
    """A grid of points: rows are stations, columns run left to right across the corridor."""

    e: np.ndarray  # (rows, cols)
    n: np.ndarray
    h: np.ndarray
    road_cols: slice  # columns that are carriageway
    left_cols: slice  # verge + skirt on the left, ordered outside -> road edge
    right_cols: slice  # road edge -> outside
    # Where a footpath's bank runs out past the skirt (`build_ribbon(run_out=True)`), per side: each row's outer skirt
    # vertex, how high the ground there stands over the DEM, and how far past it that fades to nothing (`run_out`).
    banks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    # The banks in the corners between the road and its kerbed side roads (`core.stubs`), or None.
    corners: CornerBanks | None = None

    def run_out(self, sample):
        """`sample` (the DEM) raised past the skirt's edge where a footpath's bank runs out over it (`banks`,
        `corners`): the ground for the terrain, which meets the skirt's outer edge."""
        banks = [(xy, lift, far, cKDTree(xy)) for xy, lift, far in self.banks if (far > 0).any()]
        if not banks and self.corners is None:
            return sample

        def ground(e, n):
            h = np.array(sample(e, n), dtype=float)
            p = np.column_stack([np.ravel(e), np.ravel(n)])
            add = np.zeros(len(p))
            for _, lift, far, tree in banks:
                d, i = tree.query(p, distance_upper_bound=float(far.max()))
                near = np.flatnonzero(np.isfinite(d))
                d, i = d[near], i[near]
                on = far[i] > d
                add[near[on]] = np.maximum(add[near[on]], lift[i[on]] * (1.0 - d[on] / far[i[on]]))
            if self.corners is not None:
                add = np.maximum(add, self.corners(p))
            return h + add.reshape(h.shape)

        return ground
    # A circuit's road (`core.circuit`): its last row is its first, so it has no ends, and the ground lies inside it
    # and outside it.
    closed: bool = False


def _neighbour_limits(xy: np.ndarray, nrm: np.ndarray, reach_m: float,
                      closed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Half the distance, on each side, to another part of the route (a parallel leg of a switchback).

    Another part means a centreline point much further away along the road than in a straight line: on the
    same stretch the two are about equal, while across a hairpin the road distance is at least about 1.5
    times the gap. Two legs then share the ground between them instead of each skirt reaching over the
    other carriageway. On a circuit (`closed`) the road distance is the shorter way round.
    """
    n = len(xy)
    left, right = np.full(n, np.inf), np.full(n, np.inf)
    if n < 3:
        return left, right
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    tree = cKDTree(xy)
    for first in range(0, n, LIMITS_AT_ONCE):
        of, near = classmap._neighbours(tree, xy[first:first + LIMITS_AT_ONCE], 2 * reach_m)
        of += first
        d_vec = xy[near] - xy[of]
        d = np.hypot(d_vec[:, 0], d_vec[:, 1])
        other = (d > 1e-6) & (circuit.gap(s[near], s[of], s[-1], closed) > OTHER_PART_RATIO * d)
        of, half = of[other], d[other] / 2
        side = (d_vec[other] * nrm[of]).sum(axis=1)
        np.minimum.at(left, of[side > 0], half[side > 0])
        np.minimum.at(right, of[side < 0], half[side < 0])
    return left, right


def _side_limits(curvature: np.ndarray, full_m: float, step: float, cap_left=None,
                 cap_right=None, closed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Max lateral reach on each side so offsets never cross the bend's centre of curvature, nor (with the
    caps from `_neighbour_limits`) reach another part of the route."""
    k = curvature
    with np.errstate(divide="ignore"):
        lim_left = np.where(k > 1e-6, FOLD_FRACTION / np.abs(k), np.inf)
        lim_right = np.where(k < -1e-6, FOLD_FRACTION / np.abs(k), np.inf)
    if cap_left is not None:
        lim_left = np.minimum(lim_left, cap_left)
    if cap_right is not None:
        lim_right = np.minimum(lim_right, cap_right)
    win = max(int(round(40.0 / step)), 1)  # neighbouring stations' normals converge too
    if closed:  # round past the join; the last station is the first
        def wrapped(lim):
            lim = minimum_filter1d(np.minimum(lim[:-1], full_m), win, mode="wrap")
            lim = uniform_filter1d(lim, win, mode="wrap")
            return np.append(lim, lim[0])

        return wrapped(lim_left), wrapped(lim_right)
    lim_left = minimum_filter1d(np.minimum(lim_left, full_m), win)
    lim_right = minimum_filter1d(np.minimum(lim_right, full_m), win)
    return uniform_filter1d(lim_left, win), uniform_filter1d(lim_right, win)


def build_ribbon(xy, z, heading, curvature, half_l, half_r, slope_l, slope_r, dem_sample, *,
                 skirt_cap_l=None, skirt_cap_r=None, verge_l=None, verge_r=None, path_l=None, path_r=None,
                 run_out: bool = False, closed: bool = False, verge_climb: float | None = None,
                 leg_l=None, leg_r=None) -> Ribbon:
    """`skirt_cap_l`/`skirt_cap_r`, per station: how far from the centreline the skirt may reach on that side, where
    it shares the ground with something beside the road (a side road's stub, `core.stubs`). The skirt then stops
    there, but always reaches 0.5 m past the verge, and the verge keeps its width. Without them the ribbon is built
    as it always was.
    `verge_l`/`verge_r`: (width, rise) per station, where the width is finite: the verge's outer edge stands that far
    beyond the road's edge (never further than the verge would anyway) and that much above it (a bridge's kerb strip,
    `core.bridges`). The skirt's columns stay where they were.
    `path_l`/`path_r`: (width, rise) per station, where the width is finite: a kerbed town road's kerb and footpath
    (`core.kerbs`) in place of the verge, its outer edge that far beyond the road's edge (wider than a verge, but always
    0.5 m short of how far the skirt may reach) and that much above it; the skirt's columns then run from there out to
    where they'd reach anyway. Stations without one are built exactly as without it. A third array, if given, weights
    (0..1) how far the skirt there is eased to the footpath (`_ease_to_path`); 1 where not given.
    `run_out`: a footpath standing above the ground eases down to it over BANK_RUN times its height above it, up to
    BANK_MAX_M, past the skirt's edge where there's room (`Ribbon.run_out`, for the terrain); not where the skirt is
    held short by a bend or by something beside the road.
    `closed`: a circuit's road, whose last station is its first (`core.circuit`).
    `verge_climb`: a race track's verge meets the ground at its outer edge where that is higher than it would fall to,
    climbing by at most this much a metre. Without it a verge always falls, and a bank beside the road is a step.
    `leg_l`/`leg_r`, per station: how far from the centreline half way to another leg of the route is (`own_legs`; inf
    where there's none): the verge and skirt stop there, whatever room they'd have otherwise."""
    nrm = np.column_stack([-np.sin(heading), np.cos(heading)])  # left
    step = float(np.median(np.hypot(*np.diff(xy, axis=0).T))) if len(xy) > 1 else 1.0
    full = VERGE_M + SKIRT_STEPS_M[-1]
    # The widest road the reaches are judged by: the plain stretches', where kerbed ones (`path_l`/`path_r`) are wider,
    # so a town's kerbed width changes nothing along the rest of the road.
    plain = np.ones(len(half_l), bool)
    for path in (path_l, path_r):
        if path is not None:
            plain &= ~np.isfinite(np.asarray(path[0], dtype=float))
    widest_l = half_l[plain].max() if plain.any() else half_l.max()
    widest = max(widest_l, half_r[plain].max() if plain.any() else half_r.max())
    cap_l, cap_r = _neighbour_limits(np.asarray(xy, dtype=float), nrm, widest + full, closed)
    lim_l, lim_r = _side_limits(curvature, widest_l + full, step, cap_l, cap_r, closed)

    # How far from the centreline the ground is this road's to shape (`run_out`): further than the skirt's own limits
    # look, but no nearer a bend's centre, another leg of the route or something beside the road.
    far_l = far_r = np.zeros(len(half_l))
    if run_out:
        wide = max(float(half_l.max()), float(half_r.max())) + full + BANK_MAX_M
        caps = _neighbour_limits(np.asarray(xy, dtype=float), nrm, wide, closed)
        far_l, far_r = _side_limits(curvature, wide, step, *caps, closed)
        far_l = far_l if skirt_cap_l is None else np.minimum(far_l, skirt_cap_l)
        far_r = far_r if skirt_cap_r is None else np.minimum(far_r, skirt_cap_r)

    def side(half, slope, lim, skirt_cap, override, path, left, leg):
        edge_h = z - slope * half
        verge_h = edge_h - VERGE_M * VERGE_FALL
        reach = np.clip(lim - half, VERGE_M + 0.5, full)  # how far past the road edge we may go
        if leg is not None:
            short = np.minimum(reach, np.maximum(np.asarray(leg, dtype=float) - half, LEG_REACH_M))
            reach = short if override is None else np.where(np.isfinite(override[0]), reach, short)  # not on a deck
        verge = VERGE_M * np.minimum(1.0, reach / full)
        if verge_climb is not None:
            at = xy + left * nrm * (half + verge)[:, None]
            climb = np.nan_to_num((np.asarray(dem_sample(*at.T), dtype=float) - edge_h) / verge, nan=-np.inf)
            climb = np.clip(climb, (verge_h - edge_h) / verge, verge_climb)
            wrap = circuit.Wrap(np.arange(len(half)) * step, closed)
            climb = uniform_filter1d(wrap.out(climb), max(round(VERGE_EASE_M / step), 1), mode="nearest")
            verge_h = edge_h + wrap.back(climb) * verge
        if override is not None:
            width, rise = (np.asarray(a, dtype=float) for a in override)
            use = np.isfinite(width)
            verge = np.where(use, np.minimum(np.where(use, width, 0.0), verge), verge)
            verge_h = np.where(use, edge_h + np.where(use, rise, 0.0), verge_h)
        wide = np.zeros(len(half), bool)
        beside = np.zeros(len(half), bool)
        if leg is not None and override is not None:  # past a deck's kerb strip, no further than half way either
            beside = np.isfinite(override[0]) & np.isfinite(leg)
            room = np.where(beside, leg, half) - half
            reach = np.where(beside, np.minimum(reach, np.maximum(room, verge + DECK_SKIRT_M)), reach)
        ease = np.zeros(len(half))
        if path is not None:
            width, rise = (np.asarray(a, dtype=float) for a in path[:2])
            wide = np.isfinite(width)
            ease = np.where(wide, np.clip(np.nan_to_num(np.asarray(path[2], dtype=float)), 0.0, 1.0)
                            if len(path) > 2 else 1.0, 0.0)
            verge = np.where(wide, np.minimum(np.where(wide, width, 0.0), reach - 0.5), verge)
            verge_h = np.where(wide, edge_h + np.where(wide, rise, 0.0), verge_h)
        offs = [half + verge]
        hs = [verge_h]
        if skirt_cap is None:
            for d in SKIRT_STEPS_M:
                frac = (VERGE_M + d) / full
                plain = half + reach * frac
                if (wide | beside).any():  # from the footpath's or the kerb strip's back edge out to where the skirt reaches
                    plain = np.where(wide | beside, half + verge + (reach - verge) * (d / SKIRT_STEPS_M[-1]), plain)
                offs.append(plain)
                hs.append(None)  # from the DEM
            return offs, hs, ease
        skirt = np.minimum(reach, np.maximum(np.asarray(skirt_cap, dtype=float) - half, verge + 0.5)) - verge
        for d in SKIRT_STEPS_M:
            offs.append(half + verge + skirt * (d / SKIRT_STEPS_M[-1]))
            hs.append(None)
        return offs, hs, ease

    lo, lh, ease_l = side(half_l, slope_l, lim_l, skirt_cap_l, verge_l, path_l, 1, leg_l)
    ro, rh, ease_r = side(half_r, slope_r, lim_r, skirt_cap_r, verge_r, path_r, -1, leg_r)

    # Columns left (outermost) -> right (outermost). Offsets positive to the left.
    cols_off = [o for o in reversed(lo)] + [half_l, half_l / 2, np.zeros_like(half_l), -half_r / 2, -half_r] + \
               [-o for o in ro]
    road_h = [z - slope_l * half_l, z - slope_l * half_l / 2, z, z - slope_r * half_r / 2, z - slope_r * half_r]
    cols_h = [h for h in reversed(lh)] + road_h + rh

    off = np.column_stack(cols_off)
    e = xy[:, 0:1] + nrm[:, 0:1] * off
    n = xy[:, 1:2] + nrm[:, 1:2] * off
    h = np.empty_like(off)
    for j, hj in enumerate(cols_h):
        if hj is None:
            sampled = dem_sample(e[:, j], n[:, j])
            # Never let missing DEM punch a hole: fall back to the verge height.
            verge = cols_h[len(lo) - 1] if j < len(lo) else cols_h[len(lo) + 5]
            h[:, j] = np.where(np.isfinite(sampled), sampled, verge)
        else:
            h[:, j] = hj
    nl = len(lo)
    banks = [_ease_to_path(e, n, h, off, cols, ease, dem_sample, far - np.abs(off[:, cols[0]]), closed)
             for cols, ease, far in ((list(range(nl - 1, -1, -1)), ease_l, far_l),
                                     (list(range(nl + 5, off.shape[1])), ease_r, far_r))]
    if closed:  # the same points to the last bit, so every mesh made of them meets itself
        for a in (e, n, h):
            a[-1] = a[0]
    return Ribbon(e=e, n=n, h=h, road_cols=slice(nl, nl + 5), left_cols=slice(0, nl + 1),
                  right_cols=slice(nl + 4, off.shape[1]), closed=closed,
                  banks=[b for b in banks if b is not None])


def _ease_to_path(e: np.ndarray, n: np.ndarray, h: np.ndarray, off: np.ndarray, cols: list[int], ease: np.ndarray,
                  dem_sample, room: np.ndarray,
                  closed: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Behind a kerbed footpath (`build_ribbon(path_l=, path_r=)`), the skirt eased to the footpath's back edge, in place.
    The footpath is set from the road (its kerb's rise and its own crossfall), the skirt's columns from the DEM, so the
    back edge stands some way above or below the ground there: 0.2 to 0.4 m in town, where the road is laid on the
    DEM. Left to the skirt's first column, a fifth of the way out, that difference made a ramp of 1 in 4 or steeper
    against the 2 % footpath, which lifted a car coming off the grass onto it (in game, New Town roundabout, Dec 2026).
    So the ground keeps its own shape but takes the difference along, fading it out evenly to nothing at the skirt's
    outer edge, which still meets the terrain on the DEM. `cols`: the side's columns, the back edge first, outwards;
    `ease`: each row's weight (0 leaves the row as it was).
    A skirt behind a footpath is only 4 m wide or so, and most of the steep ground there was this difference, not the
    DEM's own (New Town and Summerleas Road, Dec 2026). So where the footpath stands above the ground, the fade runs on
    past the skirt, up to `room` metres from the back edge: BANK_RUN times the difference, BANK_MAX_M at most. A real
    bank keeps its shape under it. Returns the bank past the skirt (`Ribbon.banks`), None without one."""
    rows = np.flatnonzero(ease > 0)
    if not len(rows) or len(cols) < 3:
        return None
    back, outer = cols[0], cols[-1]
    ground = np.asarray(dem_sample(e[rows, back], n[rows, back]), dtype=float)
    lift = np.where(np.isfinite(ground), h[rows, back] - ground, 0.0) * ease[rows]
    span = np.abs(off[rows, outer] - off[rows, back])
    # How far past the skirt it runs, changing by no more than BANK_TAPER a metre along the road.
    past = np.zeros(len(e))
    past[rows] = np.maximum(np.minimum(np.minimum(BANK_RUN * lift, BANK_MAX_M), room[rows]) - span, 0.0)
    if past.any():
        gap = BANK_TAPER * np.hypot(np.diff(e[:, back]), np.diff(n[:, back]))
        for _ in range(2 if closed else 1):  # a circuit's twice round, across its join
            if closed:
                past[0] = past[-1] = min(past[0], past[-1])
            for i in range(1, len(past)):
                past[i] = min(past[i], past[i - 1] + gap[i - 1])
            for i in range(len(past) - 2, -1, -1):
                past[i] = min(past[i], past[i + 1] + gap[i])
    whole = span + past[rows]
    for j in cols[1:]:
        frac = np.abs(off[rows, j] - off[rows, back]) / np.maximum(whole, 1e-9)
        h[rows, j] += lift * (1.0 - np.clip(frac, 0.0, 1.0))
    if not past.any():
        return None
    edge = np.zeros(len(e))
    edge[rows] = lift * past[rows] / np.maximum(whole, 1e-9)
    return np.column_stack([e[:, outer], n[:, outer]]), edge, past


def _grid_triangles(rows: int, cols: int) -> np.ndarray:
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    a = (r * cols + c).ravel()
    b = a + 1
    d = a + cols
    e = d + 1
    return np.concatenate([np.column_stack([a, d, b]), np.column_stack([b, d, e])])


def _vertex_normals(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn *= np.sign(fn[:, 1:2] + 1e-30)  # orient up
    vn = np.zeros_like(pos)
    for k in range(3):
        np.add.at(vn, tri[:, k], fn)
    # A vertex whose only triangles have no area (three points in a line, which the terrain's triangulation can leave
    # along a densified edge) has no normal at all: up, as the ground's. Its summed normal is nothing but rounding
    # error, so it's judged before dividing: dividing a 6e-13 sum by a 1e-12 floor left a normal 0.64 long, which the
    # validator's unit-normal check failed (a live build, 18 Nov 2026).
    length = np.linalg.norm(vn, axis=1, keepdims=True)
    none = ~(np.isfinite(vn).all(axis=1) & (length[:, 0] > 1e-9))
    vn = np.divide(vn, length, out=np.zeros_like(vn), where=~none[:, None])
    vn[none] = (0.0, 1.0, 0.0)
    return vn


def orient_up(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Wind every triangle so its geometric normal (p1-p0)x(p2-p0) points +Y."""
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    flip = np.cross(p1 - p0, p2 - p0)[:, 1] < 0
    out = tri.copy()
    out[flip] = out[flip][:, [0, 2, 1]]
    return out


def _mesh(name, material, pos, tri, uv, normals=None) -> Mesh:
    """A mesh with its triangles wound up, and its vertex normals from its own triangles unless given."""
    tri = orient_up(pos, tri)
    normals = _vertex_normals(pos, tri) if normals is None else normals
    return Mesh(name, material, pos.astype(np.float32), normals.astype(np.float32), uv.astype(np.float32),
                tri.astype(np.int64))


# The road meshes' names start with one of these: sealed, gravel and dirt (`section.mesh_key`).
ROAD_PREFIXES = ("1ROAD", "1GRAVEL", "1DIRT")
# The texture of each road material (`section.STYLES`).
ROAD_TEXTURE = {"road": "road_marked", "road_plain": "road_plain", "gravel": "gravel_road",
                "gravel_narrow": "gravel_road_narrow", "dirt": "dirt_road", "dirt_narrow": "dirt_road_narrow",
                **{name: name for name in cobbles.MATERIALS.values()}}
# A sealed race track's material and texture, in place of `road_plain`'s (`race_road`).
RACE_ROAD = "road_race"
RACE_VERGE_TILE_M = 16.0  # pasture's (`grass.CLASSES`)


def race_road(meshes: list[Mesh]) -> None:
    """Give a race track's sealed road its own look, in place, and lay the verges' texture as pasture's is laid: the
    two then share one texture (`race_verge`) and meet without a line. A country road's verge is a mown strip, but at
    a race track the grass is cut far wider than that."""
    for m in meshes:
        if m.material in ("road", "road_plain"):
            m.material = RACE_ROAD
        elif m.material == "grass":
            m.uvs = race_verge_uv(m.positions)


def race_verge_uv(pos: np.ndarray) -> np.ndarray:
    pos = np.asarray(pos)
    return warped_uv(pos[:, 0], pos[:, 2], RACE_VERGE_TILE_M).astype(np.float32)


def race_verge(texture: str) -> str:
    """A race track's verge texture, given what a country road's would be there: pasture's in place of mown grass."""
    return "ground" if texture == "grass" else texture


def share_road_normals(meshes: list[Mesh], within_deg: float = 30.0, prefixes: tuple[str, ...] = ROAD_PREFIXES) -> int:
    """The road meshes' (`ROAD_PREFIXES`) normals made one where their vertices meet, in place: the mean of each
    vertex's normals at the same point (to the millimetre) across the meshes, where they're within `within_deg` of
    each other (a crease kept). Each mesh's normals come from its own triangles, so where two meet (a side road's
    throat on the road's edge across its mouth, a throat on its stub's ribbon, one chunk of the road on the next)
    their normals differ by a few degrees on a slope, which the sun shows as a line of a different tone. The number
    of vertices changed. `prefixes`: the meshes it's done for (`share_ground_normals`)."""
    roads = [m for m in meshes if m.name.startswith(prefixes) and len(m.positions)]
    if len(roads) < 2:
        return 0
    pos = np.vstack([m.positions for m in roads]).astype(np.float64)
    nrm = np.vstack([m.normals for m in roads]).astype(np.float64)
    key = np.round(pos * 1000.0).astype(np.int64)
    _, inv, count = unique_rows(key, return_inverse=True, return_counts=True)
    shared = count[inv] > 1
    if not shared.any():
        return 0
    total = np.zeros((len(count), 3))
    np.add.at(total, inv[shared], nrm[shared])
    mean = total[inv]
    length = np.linalg.norm(mean, axis=1, keepdims=True)
    mean = mean / np.maximum(length, 1e-12)
    close = (nrm * mean).sum(axis=1) >= math.cos(math.radians(within_deg / 2))
    # Every normal at a point is changed or none is, so the meshes still agree there.
    ok = np.ones(len(count), bool)
    np.logical_and.at(ok, inv, close | ~shared)
    change = shared & ok[inv] & (length[:, 0] > 1e-9)
    nrm[change] = mean[change]
    starts = np.cumsum([0] + [len(m.positions) for m in roads])
    for m, a, b in zip(roads, starts[:-1], starts[1:]):
        if change[a:b].any():
            m.normals = nrm[a:b].astype(np.float32)
    return int(change.sum())


GROUND_SHARE_DEG = 100.0  # the ground's normals are shared across all but a sheer edge


def share_ground_normals(meshes: list[Mesh]) -> int:
    """`share_road_normals` for the ground: the verges, the strips behind kerbs and the terrain. Where the flat strip
    behind a footpath met a steep bank, each mesh kept its own normals up to the line between them, so a low sun drew a
    hard light and dark edge along it (in game, New Town, Dec 2026). Ground has no such crease: the shading turns over
    the triangles either side."""
    return share_road_normals(meshes, GROUND_SHARE_DEG, ("1GRASS",))


SHADED_PREFIX = "TN"  # a road chunk under a tunnel's roof (`ribbon_meshes(shade=)`)


def road_chunks(style: np.ndarray, per: int, shade: np.ndarray | None = None,
                *more: np.ndarray | None) -> list[tuple[int, int]]:
    """(first row, last row) of each road chunk: a new chunk wherever the style changes, and every `per` rows
    within one style. Neighbouring chunks share their boundary row, so the road has no gap and no step there.

    The quad between rows i-1 and i belongs to the chunk ending at row i, so a change of style at row i (style[i]
    differs from style[i-1]) starts a chunk at row i. A road of one style gets the same chunks as before styles.
    `shade` (True per quad, rows - 1) starts a chunk wherever it changes too, so a chunk is all shaded or all not;
    each of `more` likewise.
    """
    rows = len(style)
    cuts = {i for i in range(1, rows - 1) if style[i] != style[i - 1]}
    for quads in (shade, *more):
        if quads is None:
            continue
        q = np.asarray(quads, bool)
        cuts |= {i for i in range(1, rows - 1) if q[i] != q[i - 1]}
    cuts = [0] + sorted(cuts) + [rows - 1]
    out = []
    for a, b in zip(cuts, cuts[1:]):
        out += [(r0, min(r0 + per, b)) for r0 in range(a, b, per)]
    return out


def _each(codes: np.ndarray | None) -> list[np.ndarray]:
    """Where each code other than 0 is, for `road_chunks`."""
    return [] if codes is None else [codes == c for c in np.unique(codes) if c]


def _verge_strips(rb: Ribbon) -> tuple[slice, slice]:
    """The columns of the mown verge alone, road edge to verge edge, on the left and the right."""
    return slice(rb.road_cols.start - 1, rb.road_cols.start + 1), slice(rb.road_cols.stop - 1, rb.road_cols.stop + 1)


def _skirts(rb: Ribbon) -> tuple[slice, slice]:
    """The columns of the skirt alone, verge edge outwards, on the left and the right."""
    return slice(0, rb.road_cols.start), slice(rb.road_cols.stop, rb.e.shape[1])


def ribbon_meshes(rb: Ribbon, s: np.ndarray, frame: LocalFrame, *, style: np.ndarray | None = None,
                  road_uv_m: float = ROAD_TILE_M, gravel_uv_m: float = GRAVEL_TILE_M,
                  grass_uv_m: float = 6.0, skirt: bool = True, cut: dict[str, np.ndarray] | None = None,
                  edge_break: dict[str, np.ndarray] | None = None, name_prefix: str = "",
                  kerb: dict[str, np.ndarray] | None = None, shade: np.ndarray | None = None,
                  lanes: np.ndarray | None = None,
                  unpainted: dict[str, np.ndarray] | None = None, paving: np.ndarray | None = None) -> list[Mesh]:
    """Road chunks named 1ROAD_### (sealed), 1GRAVEL_### or 1DIRT_### (unsealed), verge/skirt chunks named
    1GRASS_V###.

    `style` is the section's style code per station (`section.STYLES`); without it the road is all sealed and
    marked. The chunk number ### runs on across both surfaces, so every name is unique.
    With `skirt` False the verge meshes are the 2 m verge alone, and `terrain_meshes(fold_skirt=True)` draws the
    skirt with the ground beside it.
    Side roads' mouths (`core.stubs`): `cut`, per side ("L", "R"), is True for each quad between rows i and i+1 whose
    verge and skirt are taken out, where a stub's flares join the road; `edge_break`, per side, is True for each row
    whose outer road vertex takes a u inside the painted edge line, so a sealed road's line breaks across the mouth.
    `name_prefix` goes after the KEY in every name (a roundabout's ring, `core.roundabouts`: `1ROAD_RB0_000`); a side
    with no verge (a ring's island side) gets no verge mesh.
    `kerb`, per side, is True for each quad between rows i and i+1 whose verge (road edge to verge edge) isn't grass:
    a bridge's kerb strip, which `core.bridges` draws. The skirt beyond it stays.
    `shade` is True for each quad under a roof (a tunnel's box, `core.tunnels`): the road there is chunked on its own
    and named with SHADED_PREFIX after the KEY (`1ROAD_TN000`), so CSP can light it as an inside surface.
    `lanes` is True for each row whose lanes are painted on their own (`core.lane_marks`): the sealed road between two
    of them has no centre line. So has a street with no lines at all (`section.unmarked_street`). It's chunked on its
    own, its right half textured with the left half's mirror image, both short of the line down the texture's middle.
    `unpainted`, per side, is True for each row of a stretch with no painted edge line: unlike at `edge_break`, whose line
    runs out over a quad, the line ends square at the stretch's first and last rows, on chunks of their own.
    `paving` is each row's setts, blocks or bricks (`cobbles.KINDS`), drawn on chunks of their own where a sealed road is.
    """
    rows = len(s)
    step = s[1] - s[0] if rows > 1 else 1.0
    per = max(int(round(CHUNK_M / step)), 2)
    if rb.closed:  # a whole number of repeats round the lap, so the painted dashes and the grain meet at the join
        lap = float(s[-1] - s[0])
        road_uv_m = lap / max(round(lap / road_uv_m), 1)
        gravel_uv_m = lap / max(round(lap / gravel_uv_m), 1)
    style = np.zeros(rows, dtype=np.int8) if style is None else np.asarray(style)
    left, right = (rb.left_cols, rb.right_cols) if skirt else _verge_strips(rb)
    out: list[Mesh] = []
    if lanes is not None:
        lanes = np.asarray(lanes, bool)[:-1] & np.asarray(lanes, bool)[1:]
    bare = {side: np.asarray(on, bool)[:-1] & np.asarray(on, bool)[1:] for side, on in (unpainted or {}).items()}
    stones = None if paving is None else cobbles.quads(paving)
    for k, (r0, last) in enumerate(road_chunks(style, per, shade, lanes, *bare.values(), *_each(stones))):
        sl = slice(r0, last + 1)  # include the shared boundary row
        shaded = shade is not None and bool(np.asarray(shade, bool)[r0:last].all())
        material = STYLES[int(style[r0])]
        gravel = bool(is_unsealed(style[r0]))
        for kind, cols in (("road", rb.road_cols), ("verge_l", left), ("verge_r", right)):
            e, n, h = rb.e[sl, cols], rb.n[sl, cols], rb.h[sl, cols]
            nr, nc = e.shape
            pos = frame.to_ac(e, n, h).reshape(-1, 3)
            tri = _grid_triangles(nr, nc)
            if kind == "road":
                u = np.tile(np.linspace(0, 1, nc), nr)
                if edge_break is not None and not gravel:
                    inside = textures.edge_line_u(ROAD_TEXTURE[material]) + EDGE_BREAK_MARGIN_U
                    grid = u.reshape(nr, nc)
                    grid[edge_break["L"][sl], 0] = inside
                    grid[edge_break["R"][sl], nc - 1] = 1.0 - inside
                if not gravel:
                    inside = textures.edge_line_u(ROAD_TEXTURE[material]) + EDGE_BREAK_MARGIN_U
                    for side, on in bare.items():
                        if on[r0]:
                            u.reshape(nr, nc)[:, 0 if side == "L" else nc - 1] = inside if side == "L" else 1.0 - inside
                if lanes is not None and not gravel and lanes[r0:last].all():
                    u = no_centre_line(u)
                v = np.repeat(s[sl] / (gravel_uv_m if gravel else road_uv_m), nc)
                name = f"{mesh_key(style[r0])}_{name_prefix}{SHADED_PREFIX if shaded else ''}{k:03d}"
                if stones is not None and stones[r0] and not gravel:
                    out.append(_mesh(name, cobbles.MATERIALS[cobbles.KINDS[stones[r0]]], pos, tri, cobbles.uv(pos)))
                else:
                    out.append(_mesh(name, material, pos, tri, np.column_stack([u, v])))
            else:
                if nc < 2:
                    continue
                side = kind[-1].upper()
                uv = np.column_stack([pos[:, 0], pos[:, 2]]) / grass_uv_m
                gone = np.zeros((nr - 1, nc - 1), dtype=bool)  # quads left out, (row, column) as _grid_triangles
                if cut is not None:
                    gone |= np.asarray(cut[side][r0:last], dtype=bool)[:, None]
                if kerb is not None:
                    gone[:, nc - 2 if side == "L" else 0] |= np.asarray(kerb[side][r0:last], dtype=bool)
                if gone.any():
                    keep = ~gone.ravel()
                    pos, uv, tri = compact(pos, uv, tri[np.concatenate([keep, keep])])
                    if not len(tri):
                        continue
                pos, tri, uv, normals = _upright(pos, tri, uv, grass_uv_m) if skirt else (pos, tri, uv, None)
                out.append(_mesh(f"1GRASS_{name_prefix}V{k:03d}{side}", "grass", pos, tri, uv, normals))
    return out


def _upright(pos: np.ndarray, tri: np.ndarray, uv: np.ndarray, tile_m: float,
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Ground without classes, its texture `uv` laid from above every `tile_m`: on faces too steep for that it stands
    upright instead (`classmap.draped`), as it ran down the Furka Pass's banks in streaks (Dec 2026). Returns the AC
    positions, triangles and texture coordinates with a point more wherever the two meet, and the normals the points had
    before, or None where nothing is steep and all is as it was."""
    faces, uvs, added = classmap.draped(tri, pos[:, [0, 2]], pos[:, 1], tile_m)
    if not len(added):
        return pos, tri, uv, None
    normals = _vertex_normals(pos, tri)
    every = np.append(np.arange(len(pos)), added)
    used, faces = np.unique(faces, return_inverse=True)
    return pos[every[used]], faces.reshape(-1, 3), uvs[used], normals[every[used]]


def no_centre_line(u: np.ndarray) -> np.ndarray:
    """A sealed road's texture coordinates with its right half drawn as its left half's mirror image, both short of the
    line down the texture's middle."""
    return np.minimum(np.minimum(u, 1.0 - u), 0.5 - textures.CENTRE_CLEAR_U)


def unpainted_u(u: np.ndarray, edge_u: float) -> np.ndarray:
    """The texture coordinates of a sealed road with no lines at all: short of its edge lines, `edge_u` in
    (`textures.edge_line_u`), too."""
    return np.maximum(no_centre_line(u), edge_u + EDGE_BREAK_MARGIN_U)


def compact(pos: np.ndarray, uv: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A mesh's vertices and texture coordinates with only those its triangles use, and the triangles renumbered."""
    used, local = np.unique(tri, return_inverse=True)
    return pos[used], uv[used], local.reshape(tri.shape)


def soup_meshes(name: str, material: str, pieces: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                frame: LocalFrame) -> list[Mesh]:
    """Pieces of one material, each (positions (n, 3) as easting, northing, height; texture coordinates (n, 2);
    triangles (m, 3)), packed in order into meshes under the vertex limit: `name`, then `name_1` and so on. A piece's
    vertices no triangle uses are left out, and so is a piece with no triangles."""
    out, batch, held = [], [], 0
    pieces = [compact(*piece) for piece in pieces if len(piece[2])]

    def flush():
        if not batch:
            return
        pos = np.vstack([p for p, _, _ in batch])
        uv = np.vstack([u for _, u, _ in batch])
        starts = np.cumsum([0] + [len(p) for p, _, _ in batch[:-1]])
        tri = np.vstack([t + k for (_, _, t), k in zip(batch, starts)])
        suffix = f"_{len(out)}" if out else ""
        out.append(_mesh(name + suffix, material, frame.to_ac(pos[:, 0], pos[:, 1], pos[:, 2]), tri, uv))

    for piece in pieces:
        if held + len(piece[0]) > MAX_VERTICES:
            flush()
            batch, held = [], 0
        batch.append(piece)
        held += len(piece[0])
    flush()
    return out


def _lattice(region, ring_xy: np.ndarray, centre_xy: np.ndarray, reach_m: float = LATTICE[-1][0]) -> np.ndarray:
    """Nested lattice points inside `region`, densest near the road, kept clear of the skirt edge. Past the
    last LATTICE ring, out to `reach_m`, the spacing is OUTER_LATTICE_M.

    Distances come from KD-trees over the densely sampled centreline and skirt edge.
    Exact shapely distances to a 13k-vertex line took over 10 minutes for C324.

    The grid is made block by block, skipping blocks the corridor doesn't reach, so memory follows the
    corridor's area rather than the bounding box's (a long diagonal route has a huge, mostly empty box).
    """
    centre_tree = cKDTree(centre_xy)
    minx, miny, maxx, maxy = region.bounds
    pts = []
    lower = -1.0
    rings = LATTICE + (((reach_m, OUTER_LATTICE_M),) if reach_m > LATTICE[-1][0] else ())
    for reach, sp in rings:
        xs = np.arange(np.floor(minx / sp) * sp, maxx + sp, sp)
        ys = np.arange(np.floor(miny / sp) * sp, maxy + sp, sp)
        per = max(int(LATTICE_BLOCK_M // sp), 1)
        level = []
        for i in range(0, len(xs), per):
            bx = xs[i:i + per]
            for j in range(0, len(ys), per):
                by = ys[j:j + per]
                half_diag = float(np.hypot(bx[-1] - bx[0], by[-1] - by[0])) / 2
                gap, _ = centre_tree.query([(bx[0] + bx[-1]) / 2, (by[0] + by[-1]) / 2])
                if gap - half_diag > reach:
                    continue  # no point in this block is within reach of the road
                gx, gy = np.meshgrid(bx, by)
                cand = np.column_stack([gx.ravel(), gy.ravel()])
                d, _ = centre_tree.query(cand, distance_upper_bound=reach + 1.0, workers=cpus.count())
                level.append(cand[(d <= reach) & (d > lower)])
        level = np.vstack(level) if level else np.zeros((0, 2))
        pts.append(level[np.lexsort((level[:, 0], level[:, 1]))])  # row by row, as one grid would give
        lower = reach
    pts = np.vstack(pts)
    shapely.prepare(region)
    pts = pts[shapely.contains_xy(region, pts[:, 0], pts[:, 1])]
    # Keep lattice points a little away from the skirt edge, or Delaunay makes slivers.
    d_edge, _ = cKDTree(ring_xy).query(pts, distance_upper_bound=3.0, workers=cpus.count())
    return pts[d_edge > 2.5]


def _outline_index(rb: Ribbon) -> tuple[np.ndarray, np.ndarray]:
    """The (row, column) of each ribbon vertex on the footprint's outline, in `_outline`'s order."""
    rows, cols = rb.e.shape
    if rb.closed:  # its two edges, each a ring of its own; the last row is the first
        r = np.arange(rows - 1)
        return np.concatenate([r, r]), np.concatenate([np.zeros_like(r), np.full_like(r, cols - 1)])
    idx = ([(r, 0) for r in range(rows)] + [(rows - 1, c) for c in range(1, cols)]
           + [(r, cols - 1) for r in range(rows - 2, -1, -1)] + [(0, c) for c in range(cols - 2, 0, -1)])
    ri, ci = np.array(idx).T
    return ri, ci


def _outline(rb: Ribbon) -> tuple[np.ndarray, np.ndarray]:
    """Footprint outline, every ribbon vertex on it: down the left edge, across the last row, back up the
    right edge, across the first row. Including the end rows in full means the terrain meets the road's
    ends without a crack. A circuit's has no end rows: its left edge, then its right. Returns the points (easting,
    northing) and their heights."""
    ri, ci = _outline_index(rb)
    return np.column_stack([rb.e[ri, ci], rb.n[ri, ci]]), rb.h[ri, ci]


def _covered(rb: Ribbon) -> shapely.Geometry:
    """The ground a ribbon covers. A circuit's is a ring, made of two halves so each is a plain outline."""
    if not rb.closed:
        ri, ci = _outline_index(rb)
        return shapely.Polygon(np.column_stack([rb.e[ri, ci], rb.n[ri, ci]])).buffer(0)
    last = rb.e.shape[0] - 1
    halves = [np.array(_span_ring(rb, a, b)) for a, b in ((0, last // 2), (last // 2, last))]
    return shapely.unary_union([shapely.Polygon(np.column_stack([rb.e[tuple(k.T)], rb.n[tuple(k.T)]])).buffer(0)
                                for k in halves])


@dataclass
class Footprint:
    """Ground the road takes besides its own ribbon: side roads' stubs (`core.stubs`), for the terrain.

    - `cut`: per side ("L", "R"), True for each quad between rows i and i+1 of the road's ribbon whose verge and
      skirt are taken out (`ribbon_meshes(cut=)`).
    - `ribbons`: whole ribbons beside the road (the stubs). Their outlines bound the terrain, less their first row's
      road (which meets the flares), and their skirts join it as the road's does (`terrain_meshes(fold_skirt=True)`).
    - `patches`: other pieces' outlines (n, 2): the throats and the flares' verges, which the terrain stays off. Where
      a piece folds over itself it's the area its triangles cover (`strip_patch`).
    - `edges`: the points (n, 2) and heights (n,) of their outlines that face the terrain: the flares' verges' outer
      edges. Only points on the outside of all the pieces together go into the terrain's triangulation: one shared
      by two pieces could join a triangle reaching across one of them, and leave a hole where it's dropped.

    Pieces meet each other only along shared vertices, so the terrain shares the outline points they have in common.
    """

    cut: dict[str, np.ndarray]
    ribbons: list[Ribbon]
    patches: list[np.ndarray | shapely.Geometry]
    edges: list[tuple[np.ndarray, np.ndarray]]
    # A roundabout's ring (`core.roundabouts`), by ribbon: its own verge and skirt quads cut for its exits (as `cut` is
    # for the road), and whether its last row's road meets a throat too, as its first does.
    ribbon_cuts: list[dict[str, np.ndarray] | None] | None = None
    open_last: list[bool] | None = None
    # Outline points that face no terrain (a ring's road edge against its island): never in the triangulation.
    interior: set[tuple[float, float]] | None = None
    # Open spans of the road's ribbon (a bridge's open deck, `core.bridges`), each (a, b, c0, c1): its quads between
    # rows a and b leave the footprint whole, road included, so the terrain runs on under them. Rows a and b stay the
    # ground's ends; of their vertices, those in columns c0 to c1 - 1 face no terrain (an abutment's face, among the
    # `patches` and `edges`, stands there instead), and the others do.
    spans: list[tuple[int, int, int, int]] | None = None


def strip_patch(lines: list[np.ndarray]) -> np.ndarray | shapely.Geometry:
    """The ground a strip of quads takes (`Footprint.patches`) between its first line of points and its last, those in
    `lines` between them drawn too (each (rows, 2), row by row alike). That's the outline of the two. But round a corner
    tighter than the strip is wide its outer line falls back past its inner one's end and the outline crosses itself: then
    it's the area the strip's triangles cover, as an outline would leave part of it to the terrain, over the kerb."""
    ring = np.vstack([lines[0], lines[-1][::-1]])
    if shapely.Polygon(ring).is_valid:
        return ring
    corners = np.concatenate(np.stack(lines, axis=1))[_grid_triangles(len(lines[0]), len(lines))]
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    return shapely.union_all(shapely.polygons(corners[area > PATCH_LEAST_M2]))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, last + 1) of each run of True."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _cut_cells(rb: Ribbon, side: str, a: int, b: int) -> list[tuple[int, int]]:
    """The (row, column) ring of the verge and skirt cut away between rows a and b on one side, road edge included:
    the outer edge from row a to b, row b in to the road's edge, the road's edge back to row a, and row a out."""
    if side == "L":
        edge = rb.road_cols.start
        return ([(r, 0) for r in range(a, b + 1)] + [(b, c) for c in range(1, edge + 1)]
                + [(r, edge) for r in range(b - 1, a - 1, -1)] + [(a, c) for c in range(edge - 1, 0, -1)])
    edge, outer = rb.road_cols.stop - 1, rb.e.shape[1] - 1
    return ([(r, outer) for r in range(a, b + 1)] + [(b, c) for c in range(outer - 1, edge - 1, -1)]
            + [(r, edge) for r in range(b - 1, a - 1, -1)] + [(a, c) for c in range(edge + 1, outer)])


def span_quads(rows: int, spans) -> np.ndarray:
    """True for each quad between rows i and i+1 of the road's ribbon in an open span (`Footprint.spans`)."""
    out = np.zeros(max(rows - 1, 0), dtype=bool)
    for a, b, *_ in spans or ():
        out[a:b] = True
    return out


def _span_ring(rb: Ribbon, a: int, b: int) -> list[tuple[int, int]]:
    """The (row, column) ring of the ribbon's rows a to b, all its columns."""
    cols = rb.e.shape[1]
    return ([(r, 0) for r in range(a, b + 1)] + [(b, c) for c in range(1, cols)]
            + [(r, cols - 1) for r in range(b - 1, a - 1, -1)] + [(a, c) for c in range(cols - 2, 0, -1)])


# Under the route's own deck, less ground than this is where the deck meets its own approach on a bend.
UNDER_DECK_MIN_M2 = 1.0


def under_own_decks(rb: Ribbon, spans) -> shapely.Geometry:
    """The ground the ribbon covers under its own open spans, where the route comes round and passes under itself. A
    deck and the road at its end share an edge, which isn't ground: only areas count."""
    on_ground = [shapely.Polygon([(rb.e[r, c], rb.n[r, c]) for r, c in _span_ring(rb, a, b)]).buffer(0)
                 for a, b in _runs(~span_quads(rb.e.shape[0], spans))]
    decks = [shapely.Polygon([(rb.e[r, c], rb.n[r, c]) for r, c in _span_ring(rb, a, b)]).buffer(0) for a, b, *_ in spans]
    return _areas(shapely.unary_union(on_ground).intersection(shapely.unary_union(decks)))


def _areas(geom: shapely.Geometry) -> shapely.Geometry:
    """`geom` without the lines and slivers left where edges all but meet."""
    return shapely.union_all([p for p in shapely.get_parts(geom)
                              if shapely.get_dimensions(p) == 2 and p.area > UNDER_DECK_MIN_M2])


def _footprint(rb: Ribbon, fp: Footprint) -> tuple[dict, np.ndarray, np.ndarray, shapely.Geometry]:
    """The terrain's inner boundary with stubs: every outline vertex of the road's ribbon (less those cut away) and
    of each other piece, each once, as (index by (easting, northing), points, heights), and the ground they all
    cover."""
    ri, ci = _outline_index(rb)
    rows, cols = rb.e.shape
    gone = np.zeros((rows, cols), bool)  # outline vertices of the cut verge and skirt, which no mesh has now
    cells: list[tuple[int, int]] = []  # the cut's edges, rows a and b, from the road's verge outwards
    cut_rings = []
    for side, mask in fp.cut.items():
        edge = rb.road_cols.start if side == "L" else rb.road_cols.stop - 1
        for a, b in _runs(mask):  # quads a .. b-1, so rows a .. b
            ring = _cut_cells(rb, side, a, b)
            cut_rings.append(shapely.Polygon([(rb.e[r, c], rb.n[r, c]) for r, c in ring]).buffer(0))
            gone[a + 1:b, 0 if side == "L" else cols - 1] = True
            cells += [(r, c) for r, c in ring if r in (a, b) and c != edge]
    for a, b, c0, c1 in fp.spans or ():  # open decks: the ground ends at rows a and b, less the abutments' columns
        cut_rings.append(shapely.Polygon([(rb.e[r, c], rb.n[r, c]) for r, c in _span_ring(rb, a, b)]).buffer(0))
        gone[a + 1:b, 0] = gone[a + 1:b, cols - 1] = True
        cells += [(r, c) for r in (a, b) for c in range(1, cols - 1) if not c0 <= c < c1]
    cells = [(r, c) for r, c in cells if not gone[r, c]]
    index: dict[tuple[float, float], int] = {}
    xy: list[tuple[float, float]] = []
    hs: list[float] = []

    interior = fp.interior or set()

    def add(x, y, h):
        key = (float(x), float(y))
        if key not in index and key not in interior:
            index[key] = len(xy)
            xy.append(key)
            hs.append(float(h))

    for r, c in zip(ri.tolist(), ci.tolist()):
        if not gone[r, c]:
            add(rb.e[r, c], rb.n[r, c], rb.h[r, c])
    for r, c in cells:
        add(rb.e[r, c], rb.n[r, c], rb.h[r, c])
    polygons = []
    for k, other in enumerate(fp.ribbons):
        oi, oc = _outline_index(other)
        road_col = (oc >= other.road_cols.start) & (oc < other.road_cols.stop)
        first_road = (oi == 0) & road_col
        if fp.open_last is not None and fp.open_last[k]:
            first_road |= (oi == other.e.shape[0] - 1) & road_col
        own_cut = fp.ribbon_cuts[k] if fp.ribbon_cuts is not None else None
        if own_cut is None:
            for r, c in zip(oi[~first_road].tolist(), oc[~first_road].tolist()):
                add(other.e[r, c], other.n[r, c], other.h[r, c])
            polygons.append(shapely.Polygon(np.column_stack([other.e[oi, oc], other.n[oi, oc]])).buffer(0))
            continue
        # As the road's own cut above: the cut verge's outline vertices go, its end rows' come in.
        o_rows, o_cols = other.e.shape
        o_gone = np.zeros((o_rows, o_cols), bool)
        o_cells, o_rings = [], []
        for side, mask in own_cut.items():
            edge = other.road_cols.start if side == "L" else other.road_cols.stop - 1
            if (side == "L" and other.road_cols.start == 0) or (side == "R" and other.road_cols.stop == o_cols):
                continue
            for a, b in _runs(mask):
                ring = _cut_cells(other, side, a, b)
                o_rings.append(shapely.Polygon([(other.e[r, c], other.n[r, c]) for r, c in ring]).buffer(0))
                o_gone[a + 1:b, 0 if side == "L" else o_cols - 1] = True
                o_cells += [(r, c) for r, c in ring if r in (a, b) and c != edge]
        for r, c in zip(oi[~first_road].tolist(), oc[~first_road].tolist()):
            if not o_gone[r, c]:
                add(other.e[r, c], other.n[r, c], other.h[r, c])
        for r, c in o_cells:
            if not o_gone[r, c]:
                add(other.e[r, c], other.n[r, c], other.h[r, c])
        poly = shapely.Polygon(np.column_stack([other.e[oi, oc], other.n[oi, oc]])).buffer(0)
        polygons.append(poly.difference(shapely.unary_union(o_rings)) if o_rings else poly)
    for points, heights in fp.edges:
        for (x, y), h in zip(np.asarray(points, float).tolist(), np.asarray(heights, float).tolist()):
            add(x, y, h)
    polygons += [p if isinstance(p, shapely.Geometry) else shapely.Polygon(p).buffer(0) for p in fp.patches]
    road = _covered(rb)
    if cut_rings:
        road = road.difference(shapely.unary_union(cut_rings))
    if fp.spans and not (own := under_own_decks(rb, fp.spans)).is_empty:  # the route passes under its own deck, there
        road = _areas(road.union(own))
    return index, np.array(xy), np.array(hs), _no_hairs(shapely.unary_union([road, *polygons]))


def _no_hairs(footprint: shapely.Geometry) -> shapely.Geometry:
    """`footprint` without its holes smaller than PATCH_LEAST_M2: a hair between two pieces' edges on one line, where one
    has a point more on it than the other, and rounding puts that a hair off the line. The terrain would fill it, with
    a skirt of its own down over what's drawn there."""
    out = []
    for part in shapely.get_parts(footprint):
        holes = shapely.get_rings(part)[1:]
        real = shapely.area(shapely.polygons(holes)) >= PATCH_LEAST_M2
        out.append(part if real.all() else shapely.polygons(shapely.get_exterior_ring(part), holes[real]))
    return out[0] if len(out) == 1 else shapely.multipolygons(out)


def terrain_region(rb: Ribbon, corridor_m: float, extra: Footprint | None = None):
    """(corridor, footprint): the terrain covers the corridor around the road minus the ribbon's footprint, and with
    `extra` the stubs' too."""
    if extra is None:
        footprint = _covered(rb)
    else:
        footprint = _footprint(rb, extra)[3]
    centre_cols = rb.road_cols.start + 2
    centre_xy = np.column_stack([rb.e[:, centre_cols], rb.n[:, centre_cols]])
    return _corridor(centre_xy, corridor_m), footprint


def _corridor(centre_xy: np.ndarray, corridor_m: float):
    """Everything within `corridor_m` of the centreline. A wide buffer of a winding line can come back from GEOS (seen
    in 3.14.1) with a false hole of a few square metres well inside it, which would leave a hole in the ground: those
    are filled. A hole that a loop encloses out of the corridor's reach is kept."""
    line = shapely.LineString(circuit.unringed(centre_xy))
    corridor = line.buffer(corridor_m, quad_segs=16)
    out = []
    for part in shapely.get_parts(corridor):
        real = [ring for ring in part.interiors
                if line.distance(shapely.Polygon(ring).representative_point()) > 0.99 * corridor_m]
        out.append(part if len(real) == len(part.interiors) else shapely.Polygon(part.exterior, real))
    return out[0] if len(out) == 1 else shapely.unary_union(out)


def _skirt_triangles(rb: Ribbon, first: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The skirt's quads as triangles over the terrain's points: its outer edge and the ribbon's end rows are
    already there (the outline, `_outline`, numbered from 0), and its other points are added, numbered from
    `first`. Returns their (easting, northing), heights, and the triangles."""
    rows, cols = rb.e.shape
    ri, ci = _outline_index(rb)
    index = np.full((rows, cols), -1, dtype=np.int64)
    index[ri, ci] = np.arange(len(ri))
    if rb.closed:
        index = index[:-1]  # the last row is the first: numbered once
    tris, new = [], []
    for cs in _skirts(rb):
        block = index[:, cs]
        fresh = block < 0
        block[fresh] = first + sum(len(n) for n in new) + np.arange(int(fresh.sum()))  # a view: numbers `index`
        new.append(np.argwhere(fresh) + [0, cs.start])
        if rb.closed:
            block = np.vstack([block, block[:1]])
        tris.append(block.ravel()[_grid_triangles(rows, block.shape[1])])
    rc = np.vstack(new)
    return (np.column_stack([rb.e[rc[:, 0], rc[:, 1]], rb.n[rc[:, 0], rc[:, 1]]]), rb.h[rc[:, 0], rc[:, 1]],
            np.vstack(tris))


def may_touch(shapes, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Which of the boxes from `low` to `high` (n, 2) could touch one of the `shapes`: False only where none does. A few
    car parks beside a long road are near few of its two million triangles, and this finds those in a fraction of the time
    it takes to ask shapely about each. The shapes' own boxes are drawn on a coarse grid."""
    out = np.zeros(len(low), bool)
    box = shapely.bounds(shapes)
    if not len(low) or not len(box):
        return out
    start = np.fmax(np.fmin.reduce(low), np.fmin.reduce(box[:, :2]))  # what the two have in common
    size = np.fmin(np.fmax.reduce(high), np.fmax.reduce(box[:, 2:])) - start
    if not (size >= 0.0).all():
        return out
    cell = max(TOUCH_CELL_M, float(np.sqrt(size.prod() / TOUCH_CELLS)), float(size.max() / TOUCH_CELLS))
    n = np.floor(size / cell).astype(int) + 1

    def cells(low, high):
        """The first cell of each box, and the one after its last, both ways."""
        for v, more in ((low, 0.0), (high, 1.0)):
            yield np.fmax(np.fmin((v - start) / cell + more, n), 0.0).astype(np.intp).T

    near = np.zeros(n + 1, np.int32)
    for i, j, i2, j2 in np.vstack([*cells(box[:, :2], box[:, 2:])]).T:
        near[i + 1:i2 + 1, j + 1:j2 + 1] = 1
    near = near.cumsum(axis=0).cumsum(axis=1)
    (i, j), (i2, j2) = cells(low, high)
    return near[i2, j2] - near[i, j2] - near[i2, j] + near[i, j] > 0


def _shares(faces: np.ndarray, shapes: np.ndarray, least_m2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which of the triangles `faces` an edge of the `shapes` cuts, and what of each is inside them and what outside."""
    area = shapely.area(faces)
    face, k = shapely.STRtree(faces).query(shapes, predicate="intersects")[::-1]
    whole = shapely.covered_by(faces[face], shapes[k])
    some = ~np.isin(face, face[whole]) & (area[face] > least_m2)
    face, k = face[some], k[some]
    order = np.argsort(face, kind="stable")
    face, inside = face[order], shapely.intersection(faces[face[order]], shapes[k[order]])
    each, first = np.unique(face, return_index=True)
    inside = np.array([p[0] if len(p) == 1 else shapely.union_all(p) for p in np.split(inside, first[1:])] if len(each)
                      else [], dtype=object)
    got = shapely.area(inside)
    cut = (got > least_m2) & (area[each] - got > least_m2)
    each, inside = each[cut], inside[cut]
    return each, inside, shapely.difference(faces[each], inside)


def cut_along(xy: np.ndarray, tri: np.ndarray, shapes: list, *values: np.ndarray,
              least_m2: float = CUT_LEAST_M2) -> tuple[np.ndarray, ...]:
    """The triangles `tri` (m, 3) of the points `xy` (n, 2), those an edge of one of the `shapes` crosses cut in two along
    it, so what's drawn inside ends on that line. Returns `xy`, `tri` and each of `values` (one row a point), the new
    points' after the old, each new value as its triangle had it there. A triangle isn't cut for less than `least_m2`."""
    shapes = [g for g in shapes if not g.is_empty]
    if not shapes or not len(tri):
        return xy, tri, *values
    corners = xy[tri]
    close = np.flatnonzero(may_touch(shapes, corners.min(axis=1), corners.max(axis=1)))
    if not len(close):
        return xy, tri, *values
    # A few at a time: a city's million triangles as shapes of their own took a gigabyte.
    some = [_shares(shapely.polygons(corners[close[i:i + CUT_AT_ONCE]]), np.array(shapes, dtype=object), least_m2)
            for i in range(0, len(close), CUT_AT_ONCE)]
    each = np.concatenate([i * CUT_AT_ONCE + e for i, (e, _, _) in enumerate(some)])
    if not len(each):
        return xy, tri, *values
    parts = np.concatenate([p[1] for p in some] + [p[2] for p in some])
    each = close[each]
    pieces, part = shapely.get_parts(shapely.constrained_delaunay_triangles(parts), return_index=True)
    corners = shapely.get_coordinates(pieces).reshape(-1, 4, 2)[:, :3]
    x, y = np.moveaxis(corners - corners[:, :1], -1, 0)
    size = x[:, 1] * y[:, 2] - x[:, 2] * y[:, 1]
    ok = np.abs(size) > 1e-6
    corners, parent, size = corners[ok], tri[np.tile(each, 2)[part[ok]]], size[ok]
    a, b, c = np.moveaxis(xy[parent], 1, 0)
    wound = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    corners = np.where((size * wound < 0)[:, None, None], corners[:, ::-1], corners)
    # Each corner's share of its triangle's own three, and one new point for all that fall on a spot.
    at, own = corners.reshape(-1, 2), np.repeat(parent, 3, axis=0)
    a, b, c, whole = *np.moveaxis(xy[own], 1, 0), np.repeat(wound, 3)
    share_b = ((at[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (at[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / whole
    share_c = ((b[:, 0] - a[:, 0]) * (at[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (at[:, 0] - a[:, 0])) / whole
    share = np.clip(np.column_stack([1.0 - share_b - share_c, share_b, share_c]), 0.0, 1.0)
    share /= share.sum(axis=1, keepdims=True)
    corner = share.max(axis=1) > 1.0 - 1e-6  # an old point
    index = own[np.arange(len(own)), share.argmax(axis=1)]
    new = np.flatnonzero(~corner)
    _, one, where = np.unique(np.round(at[new] - xy[0], 4), axis=0, return_index=True, return_inverse=True)
    index[new] = len(xy) + where.ravel()
    one = new[one]
    out = np.vstack([np.delete(tri, each, axis=0), index.reshape(-1, 3)])
    out = out[(out[:, 0] != out[:, 1]) & (out[:, 1] != out[:, 2]) & (out[:, 0] != out[:, 2])]
    more = [np.concatenate([v, np.einsum("ij,ij...->i...", share[one], v[own[one]]).astype(v.dtype)]) for v in values]
    return np.vstack([xy, at[one]]), out, *more


def _fold_skirts(rb: Ribbon, fp: Footprint, index: dict, first: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`_skirt_triangles` with stubs: the road's skirt less its cut quads, and each stub's, over the terrain's points.
    A vertex already among them (by its easting and northing, `index`) is shared; the others are added, numbered from
    `first`. Returns their (easting, northing), heights, and the triangles."""
    new_xy: list[tuple[float, float]] = []
    new_h: list[float] = []
    tris = []
    cuts = fp.ribbon_cuts if fp.ribbon_cuts is not None else [None] * len(fp.ribbons)
    main_cut = fp.cut
    if fp.spans:  # an open deck has no skirt
        span = span_quads(rb.e.shape[0], fp.spans)
        main_cut = {k: np.asarray(fp.cut.get(k, np.zeros(len(span), bool)), dtype=bool) | span for k in "LR"}
    for ribbon, cut in [(rb, main_cut)] + list(zip(fp.ribbons, cuts)):
        rows = ribbon.e.shape[0]
        for side, cs in zip("LR", _skirts(ribbon)):
            e, n, h = ribbon.e[:, cs], ribbon.n[:, cs], ribbon.h[:, cs]
            if e.shape[1] < 2:
                continue  # no skirt on this side (a ring's island side)
            ids = np.empty(e.size, np.int64)
            for k, (x, y, z) in enumerate(zip(e.ravel().tolist(), n.ravel().tolist(), h.ravel().tolist())):
                i = index.get((x, y))
                if i is None:
                    i = index[(x, y)] = first + len(new_xy)
                    new_xy.append((x, y))
                    new_h.append(z)
                ids[k] = i
            t = ids[_grid_triangles(rows, e.shape[1])]
            if cut is not None and cut[side].any():
                keep = np.repeat(~cut[side], e.shape[1] - 1)
                t = t[np.concatenate([keep, keep])]
            tris.append(t)
    return np.array(new_xy).reshape(-1, 2), np.array(new_h), np.vstack(tris)


def _outline_segments(footprint: shapely.Geometry) -> np.ndarray:
    """Every edge of the footprint's outline, (n, 2, 2): each ring of each part, holes included."""
    out = [np.zeros((0, 2, 2))]
    for part in shapely.get_parts(footprint):
        for ring in [part.exterior, *part.interiors]:
            c = np.asarray(ring.coords)[:, :2]
            out.append(np.stack([c[:-1], c[1:]], axis=1))
    return np.concatenate(out)


def _crossings(footprint: shapely.Geometry, pts: np.ndarray, hts: np.ndarray) -> dict:
    """Where the terrain meets two pieces whose outlines cross (a stub's skirt reaching over the road's): by the
    (easting, northing) of each footprint outline vertex that isn't among `pts`, (the point of `pts` the terrain takes
    there, or None; where else its own point stands; the height at the crossing; each piece's edge there, as its height
    at the crossing, the point of `pts` the terrain follows it to, and the next one the other way, inside the footprint).

    The crossing is neither piece's vertex. A terrain point on it would meet both pieces' edges in T-junctions, and
    rounding to the KN5's 32-bit floats opens those into cracks a fraction of a millimetre wide (Esperance Coast Road,
    18 Nov 2026: one the hole check found). So the terrain goes where it overlaps the pieces instead. The outline
    reaches the crossing along one piece's edge and leaves along the other's (the next outline vertex, or the next
    crossing on the same edge, gives each edge's line), and each edge runs on beyond it to its own next point, one of
    `pts`. Where both run on into the footprint:
    - within twice the inset below of the nearer of those ends, the terrain takes that end: it shares that whole edge
      with its piece, and lies over the other by the overlap;
    - otherwise its point stands CROSSING_INSET_M inside both edges, on the line halving the angle between them.
    Where only one does (the other's outline doubles back, round a sliver of ground reaching in), the terrain takes
    its end within CROSSING_TAKE_M. A move that would turn a triangle over is undone (`_place`). The height is the mean
    of the two edges' heights at the crossing, each along its edge between its points either side. Where an edge's
    points can't be found, the point stays on the crossing, its height interpolated along the outline between the
    nearest points of `pts`."""
    tree = cKDTree(pts)
    out = {}
    for part in shapely.get_parts(footprint):
        for ring in [part.exterior, *part.interiors]:
            c = np.asarray(ring.coords)[:-1, :2]
            gap, idx = tree.query(c)
            known = gap <= SAME_POINT_M
            if known.all() or not known.any():
                continue
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
            loop = s[-1] + float(np.hypot(*(c[0] - c[-1])))
            at, h = s[known], hts[idx[known]]
            at, h = np.concatenate([at - loop, at, at + loop]), np.tile(h, 3)  # round the ring either way
            for k in np.flatnonzero(~known):
                x = c[k]
                edges = []  # (height at the crossing, the edge's next point beyond it, how far on, its direction, and
                #              its next point back, where the terrain runs along it)
                near = np.asarray(tree.query_ball_point(x, CROSSING_REACH_M), dtype=np.int64)
                v = pts[near] - x
                for nb in ((k - 1) % len(c), (k + 1) % len(c)):
                    u = (x - c[nb]) / max(float(np.hypot(*(x - c[nb]))), 1e-12)  # along the edge, towards the crossing
                    along = v @ u
                    on = np.abs(v[:, 0] * u[1] - v[:, 1] * u[0]) < SAME_POINT_M  # on the edge's line
                    ahead, behind = on & (along > 1e-9), on & (along < -1e-9)
                    if ahead.any() and behind.any():
                        j = int(np.argmin(np.where(ahead, along, np.inf)))
                        i = int(np.argmax(np.where(behind, along, -np.inf)))
                        h0, h1 = hts[near[i]], hts[near[j]]
                        edges.append((h0 + (h1 - h0) * -along[i] / (along[j] - along[i]), int(near[j]),
                                      float(along[j]), u, int(near[i])))
                height = float(np.mean([e[0] for e in edges])) if edges else float(np.interp(s[k], at, h))
                take, stand = None, x
                # The ends the terrain may take: inside the footprint, their edges running to them through it all the
                # way. Where an edge doesn't (the outline doubles back there, round a sliver of ground reaching in),
                # only the other end can be taken, and only when it's near.
                into = [e for e in edges if shapely.contains_xy(footprint, *pts[e[1]])
                        and shapely.contains(footprint, shapely.LineString([x, pts[e[1]]]))]
                if into:
                    _, j, a, *_ = min(into, key=lambda e: e[2])
                    if len(into) == 2:
                        u1, u2 = into[0][3], into[1][3]
                        half_sin = float(np.sqrt(max(0.0, (1.0 - float(u1 @ u2)) / 2)))  # sin of half their angle
                        bisector = u1 + u2
                        if half_sin > 1e-6 and np.hypot(*bisector) > 1e-6:
                            step = CROSSING_INSET_M / half_sin
                            if a <= 2 * step:
                                take = j
                            else:
                                stand = x + bisector / np.hypot(*bisector) * step
                    elif a <= CROSSING_TAKE_M:
                        take = j
                out[(float(x[0]), float(x[1]))] = (take, stand, height, [(float(e[0]), e[4], e[1]) for e in edges])
    return out


def _step_faces(at: tuple[float, float], crossing: tuple, pts: np.ndarray, hts: np.ndarray) -> list:
    """The faces that close the step where two pieces' edges cross more than STEP_FACE_M apart in height, at `at`
    (`crossing` as `_crossings` gives it). The sky shows through at two places. The terrain's point stands below one edge
    and above the other: a gap between it and each, narrowing to nothing at the edge's next point. And the upper piece
    runs on over the lower one: a gap under its edge, which a strip as deep as the step closes."""
    _, stand, height, edges = crossing
    if len(edges) != 2 or abs(edges[0][0] - edges[1][0]) <= STEP_FACE_M:
        return []
    faces = [[(*stand, height), (*at, h), (*pts[i], hts[i])] for h, i, _ in edges]
    (low, *_), (high, _, j) = sorted(edges)
    on = (*pts[j], hts[j])
    return faces + [[(*at, low), (*at, high), on], [(*at, low), on, (*pts[j], hts[j] - (high - low))]]


def _place(pts: np.ndarray, hts: np.ndarray, xy: np.ndarray, made: np.ndarray, new: np.ndarray, crossings: dict,
           cross_xy: np.ndarray, cross_tri: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The re-triangulated patches' corners that aren't points of `pts` (`new`, indices into the corners of `xy`, (n,
    3, 2), whose others `made` numbers already): placed as `crossings` says, or, for a point the triangulation made
    off the outline, left where it is at the height of the plain triangle it's in (`cross_xy`, corners `cross_tri`).
    Where two crossings on one edge take the same point (a corner of one piece poking through the other's edge), the
    triangle between them closes up and goes. A crossing whose move would turn one of its triangles over, or flatten
    it, stays on the crossing. Returns the points and heights, new ones after the others, the triangles (n, 3), and the
    faces that close the steps at crossings (n, 3, 3), easting, northing and height (`_step_faces`)."""
    flat = xy.reshape(-1, 2)
    keys = [(float(x), float(y)) for x, y in flat[new].tolist()]
    order = list(dict.fromkeys(keys))  # each once

    def plain_height(q):
        a, b, c = cross_xy[:, 0], cross_xy[:, 1], cross_xy[:, 2]
        v0, v1, v2 = c - a, b - a, q - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = np.where(np.abs(den) > 1e-12, den, np.inf)
        u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        k = int(np.argmax(np.minimum(np.minimum(u, v), 1 - u - v)))  # the triangle it's in, or nearest to it
        ha, hb, hc = hts[cross_tri[k]]
        return float(ha + u[k] * (hc - ha) + v[k] * (hb - ha))

    def signed(q):
        return ((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1])
                - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1]))

    plan = {k: crossings.get(k) or (None, np.asarray(k), plain_height(np.asarray(k)), []) for k in order}
    before = signed(xy)
    numbers = made.copy()
    while True:
        added = [k for k in order if plan[k][0] is None]
        number = {k: len(pts) + n for n, k in enumerate(added)}
        numbers[new] = [plan[k][0] if plan[k][0] is not None else number[k] for k in keys]
        at = np.vstack([pts, [plan[k][1] for k in added]]) if added else pts
        tri = numbers.reshape(-1, 3)
        closed = (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 2] == tri[:, 0])
        after = signed(at[tri])
        bad = set(np.flatnonzero(~closed & ((np.sign(after) != np.sign(before)) | (np.abs(after) < 1e-9))).tolist())
        back = {keys[n] for n in range(len(keys)) if new[n] // 3 in bad}
        back = [k for k in back if plan[k][0] is not None or not np.array_equal(plan[k][1], np.asarray(k))]
        if not back:
            break
        for k in back:  # on the crossing itself, as the triangulation drew it
            plan[k] = (None, np.asarray(k), *plan[k][2:])
    faces = [f for k in added for f in _step_faces(k, plan[k], pts, hts)]
    hts = np.concatenate([hts, [plan[k][2] for k in added]]) if added else hts
    return at, hts, tri[~closed], np.array(faces, float).reshape(-1, 3, 3)


def _may_enter(corners: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """For triangles (n, 3, 2) and segments (n, 2, 2) that meet, False where the segment can't pass through the
    triangle's inside: both its ends lie on the far side of one of the triangle's edges, or on that edge's line
    (exactly, as where they share the edge or a corner). The rest are left to the exact test."""
    a = corners[:, :, None, :]
    b = np.roll(corners, -1, axis=1)[:, :, None, :]
    p = seg[:, None, :, :]
    side = (b[..., 0] - a[..., 0]) * (p[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (p[..., 0] - a[..., 0])
    area = ((corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
            - (corners[:, 1, 1] - corners[:, 0, 1]) * (corners[:, 2, 0] - corners[:, 0, 0]))
    side = side * np.sign(area)[:, None, None]  # positive towards the triangle's inside
    outside = (side == 0.0) | (side < -1e-9)
    return ~outside.all(axis=2).any(axis=1)


def _constrain(pts: np.ndarray, hts: np.ndarray, tri: np.ndarray, keep: np.ndarray, corridor: shapely.Geometry,
               footprint: shapely.Geometry) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The terrain's triangles: those of its Delaunay triangulation it keeps (`keep`), with every edge of the
    footprint's outline one of their edges.

    Delaunay alone doesn't promise that. Where a point stands near a long outline edge (a skirt's last 5 m step, across
    a ribbon's end row) or two pieces' outlines meet at a sharp angle, triangles reach across the outline, and testing
    their centres keeps the ones over the road (a stub's skirt) and drops the ones over the ground beside it: a hole.
    Where two pieces' outlines cross, the crossing is neither's vertex, and the sliver to it was never covered.

    So every triangle the outline passes through is taken out, and the ground they covered, less the footprint, is
    triangulated again over its own outline (shapely's constrained Delaunay triangulation): no new points, except
    where two pieces' outlines cross, which the terrain meets overlapping both pieces, never in a T-junction
    (`_crossings`, `_place`). Returns the points and heights, any new ones after the others, the triangles, and the
    faces that close the steps where outlines cross. Should GEOS fail on the geometry, the triangles are left
    as Delaunay made them, and the validator's hole check (`validate.ground_holes`) has the last word."""
    try:
        return _constrained(pts, hts, tri, keep, corridor, footprint)
    except shapely.errors.GEOSException:
        return pts, hts, tri[keep], np.zeros((0, 3, 3))


def _constrained(pts, hts, tri, keep, corridor, footprint):
    faces = np.zeros((0, 3, 3))
    seg = _outline_segments(footprint)
    if not len(seg) or not len(tri):
        return pts, hts, tri[keep], faces
    corners = pts[tri]
    cen = corners.mean(axis=1)
    reach = np.hypot(*(corners - cen[:, None, :]).transpose(2, 0, 1)).max(axis=1)
    half = float(np.hypot(*(seg[:, 1] - seg[:, 0]).T).max()) / 2
    gap, _ = cKDTree(seg.mean(axis=1)).query(cen, workers=cpus.count())
    near = np.flatnonzero(gap <= reach + half)  # only these can meet an outline edge
    polys = shapely.polygons(corners[near])
    lines = shapely.linestrings(seg)
    i, j = shapely.STRtree(lines).query(polys, predicate="intersects")
    maybe = _may_enter(corners[near[i]], seg[j])
    i, j = i[maybe], j[maybe]
    through = shapely.relate_pattern(lines[j], polys[i], "T********")  # through the triangle's inside, not along it
    cross = np.zeros(len(tri), bool)
    cross[near[i[through]]] = True
    if not cross.any():
        return pts, hts, tri[keep], faces
    cavity = shapely.union_all(shapely.polygons(corners[cross])).difference(footprint)
    patches = shapely.get_parts(shapely.constrained_delaunay_triangles(cavity))
    if not len(patches):
        return pts, hts, tri[keep & ~cross], faces
    xy = shapely.get_coordinates(patches).reshape(-1, 4, 2)[:, :3]
    gap, made = cKDTree(pts).query(xy.reshape(-1, 2))
    new = np.flatnonzero(gap > SAME_POINT_M)
    if len(new):  # where two pieces' outlines cross (`_crossings`)
        pts, hts, made, faces = _place(pts, hts, xy, made, new, _crossings(footprint, pts, hts), corners[cross],
                                       tri[cross])
    made = made.reshape(-1, 3)
    c = pts[made].mean(axis=1)
    made = made[shapely.contains_xy(corridor, c[:, 0], c[:, 1])]
    return pts, hts, np.vstack([tri[keep & ~cross], made]), faces


def _step_mesh(faces: np.ndarray, frame: LocalFrame, uv_m: float) -> list[Mesh]:
    """The faces closing the steps where two pieces' outlines cross (`_step_faces`), as one mesh in the plain ground's
    material (`dress_steps` gives a footpath's its own), lit as level ground and seen from both sides. For the eye only:
    a car crosses the step as it is."""
    if not len(faces):
        return []
    pos = frame.to_ac(*faces.reshape(-1, 3).T)
    tri = np.arange(len(pos)).reshape(-1, 3)
    uvs = np.column_stack([pos[:, 0], pos[:, 2] + pos[:, 1]]) / uv_m
    return [Mesh(STEP_MESH, "terrain", pos, np.tile([0.0, 1.0, 0.0], (len(pos), 1)), uvs,
                 np.vstack([tri, tri[:, ::-1]]))]


def dress_steps(meshes: list[Mesh]) -> None:
    """The faces closing the terrain's steps (`_step_mesh`) that hang from a footpath's edge, in its own material: in the
    ground's they'd draw a line of grass across the paving. `meshes` is changed in place."""
    paths = [m for m in meshes if m.name.startswith("1FOOTWAY")]
    steps = [m for m in meshes if m.name == STEP_MESH]
    if not paths or not steps:
        return
    tree = cKDTree(np.concatenate([m.positions for m in paths]))
    whose = np.repeat(np.arange(len(paths)), [len(m.positions) for m in paths])
    for m in steps:
        gap, at = tree.query(m.positions)
        gap, at = gap.reshape(-1, 3), at.reshape(-1, 3)  # each face has three points of its own
        near = np.argmin(gap, axis=1)
        k = np.arange(len(near))
        material = np.array([paths[whose[i]].material if d < STEP_POINT_M else m.material
                             for i, d in zip(at[k, near], gap[k, near])])
        del meshes[next(i for i, other in enumerate(meshes) if other is m)]
        for name in dict.fromkeys(material.tolist()):
            mine = np.repeat(material == name, 3)
            tri = np.arange(int(mine.sum())).reshape(-1, 3)
            suffix = "" if name == m.material else "_" + name.rpartition("_")[2].upper()
            meshes.append(replace(m, name=m.name + suffix, material=name, positions=m.positions[mine],
                                  normals=m.normals[mine], uvs=m.uvs[mine], triangles=np.vstack([tri, tri[:, ::-1]])))


def _highest(ground: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The height of the highest of the triangles (n, 3, 3) at each place in plan, -inf where there's none. A long road
    has two million triangles by it: as polygons all at once they were the most memory a build took."""
    top = np.full(len(at), -np.inf)
    tree = shapely.STRtree(shapely.points(at))
    for g in np.split(ground, range(HEM_TRIANGLES, len(ground), HEM_TRIANGLES)):
        j, i = tree.query(shapely.polygons(g[:, :, [0, 2]]), predicate="intersects")
        g = g[j]
        d1, d2, dq = g[:, 1] - g[:, 0], g[:, 2] - g[:, 0], at[i] - g[:, 0][:, [0, 2]]
        den = d1[:, 0] * d2[:, 2] - d1[:, 2] * d2[:, 0]
        ok = np.abs(den) > 1e-9
        den = np.where(ok, den, 1.0)
        u, v = (dq[:, 0] * d2[:, 2] - dq[:, 1] * d2[:, 0]) / den, (d1[:, 0] * dq[:, 1] - d1[:, 2] * dq[:, 0]) / den
        np.maximum.at(top, i[ok], (g[:, 0, 1] + u * d1[:, 1] + v * d2[:, 1])[ok])
    return top


def ground_hems(meshes: list[Mesh], cut: str | None = None) -> list[Mesh]:
    """The faces under the edges of footpaths and grass that stand over other ground: where a corner's path runs on over
    the next road's, a step lower, the sky showed through the step (`_step_faces` closes the ground's own, at the
    crossing), and across the mouths of Perth's side streets as a pale line. Every edge near a road that no other piece
    of ground shares, with ground HEM_MIN_M to HEM_MAX_M below it just outside, gets a face down to it in its own
    material, seen from both sides and for the eye only. So does grass as much as HEM_TALL_M over other grass that ends right
    under it, in the `cut` material where some ground has it, and ground that folds over itself: its other side."""
    drawn = [m for m in meshes if m.renderable and m.name.startswith(("1FOOTWAY", "1GRASS", "KERB_", *ROAD_PREFIXES))]
    hemmed = [m.name.startswith(("1FOOTWAY", "1GRASS")) for m in drawn]
    roads = [m.positions[:, [0, 2]] for m in drawn if m.name.startswith(("1FOOTWAY", "KERB_", *ROAD_PREFIXES))]
    if not roads or not any(hemmed):
        return []
    out = []
    near_road, corners, beside = cKDTree(np.concatenate(roads)), [], []
    for m in drawn:  # the ground near a road or a footpath: what a car drives by
        t = np.asarray(m.positions, float)[m.triangles]
        reach = np.hypot(*(t[:, :, [0, 2]] - t[:, :, [0, 2]].mean(axis=1, keepdims=True)).transpose(2, 0, 1)).max(axis=1)
        gap, _ = near_road.query(t[:, :, [0, 2]].mean(axis=1), workers=cpus.count())
        kept = gap < reach + SEAM_NEAR_M
        corners.append(t[kept])
        beside.append((gap < reach + HEM_NEAR_M)[kept])
    cuts = np.cumsum([len(t) for t in corners])[:-1]
    ground = np.concatenate(corners)
    corners = np.split(ground, cuts)  # each piece's own share of it

    def edges(t: np.ndarray) -> np.ndarray:
        """Each triangle's edges as whole millimetres, (3 n, 6), its ends in order."""
        e = np.rint(np.stack([t, np.roll(t, -1, axis=1)], axis=2).reshape(-1, 2, 3) * 1000).astype(np.int32)
        swap = (e[:, 0, 0] > e[:, 1, 0]) | ((e[:, 0, 0] == e[:, 1, 0]) & (e[:, 0, 2] > e[:, 1, 2]))
        e[swap] = e[swap][:, ::-1]
        return e.reshape(-1, 6)

    _, edge, uses = unique_rows(np.concatenate([edges(t) for t in corners]), return_inverse=True, return_counts=True)
    single = np.split((uses[edge] == 1).reshape(-1, 3), cuts)
    # Where a verge folds over by a few centimetres (a side road's mouth), the two triangles at an edge lie on the same
    # side of it, and the one between the layers shows the road its back.
    order = np.argsort(edge, kind="stable")
    k, c = np.divmod(order[uses[edge][order] == 2].reshape(-1, 2), 3)
    a, b = ground[k[:, 0], c[:, 0]][:, [0, 2]], ground[k[:, 0], (c[:, 0] + 1) % 3][:, [0, 2]]
    along = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]
    side = [np.einsum("ij,ij->i", ground[k[:, w], (c[:, w] + 2) % 3][:, [0, 2]] - a, along[:, ::-1] * [-1.0, 1.0])
            for w in (0, 1)]
    folded = np.zeros(len(ground), bool)
    folded[k[(side[0] * side[1] > 0.0) & (np.minimum(*np.abs(side)) > FOLD_LEAST_M)]] = True
    folded = np.split(folded & np.concatenate(beside), cuts)
    grass = [m.name.startswith("1GRASS") and not m.name.startswith("1GRASS_TU") for m in drawn]  # not a tunnel's
    ends = np.concatenate([np.stack([t[k, c], t[k, (c + 1) % 3]], axis=1)
                           for t, open_, g in zip(corners, single, grass) for k, c in [np.nonzero(open_ & g)]])
    seams = shapely.STRtree(shapely.linestrings(ends[:, :, [0, 2]]))

    def ends_there(at: np.ndarray, level: np.ndarray) -> np.ndarray:
        """Whether some grass ends at each place, about at that level."""
        i, j = seams.query(shapely.points(at), predicate="dwithin", distance=SEAM_M)
        a, along = ends[j, 0], ends[j, 1] - ends[j, 0]
        f = np.einsum("ij,ij->i", at[i] - a[:, [0, 2]], along[:, [0, 2]])
        f = np.clip(f / np.maximum(np.hypot(along[:, 0], along[:, 2]) ** 2, 1e-9), 0.0, 1.0)
        found = np.zeros(len(at), bool)
        found[i[np.abs(a[:, 1] + f * along[:, 1] - level[i]) < SEAM_LEVEL_M]] = True
        return found

    edged = []  # each piece's edges: which triangle's, their ends, length, way out, and three places along each
    for t, hem, open_, grassy, close in zip(corners, hemmed, single, grass, beside):
        k, c = np.nonzero((open_ if grassy else open_ & close[:, None]) & hem)
        a, b, inner = t[k, c], t[k, (c + 1) % 3], t[k, (c + 2) % 3]
        along = b - a
        length = np.hypot(along[:, 0], along[:, 2])
        normal = np.column_stack([-along[:, 2], along[:, 0]]) / np.maximum(length, 1e-9)[:, None]
        away = np.einsum("ij,ij->i", normal, (a - inner)[:, [0, 2]])
        normal[away < 0] *= -1
        edged.append((k, a, b, length, normal, np.stack([a + f * along for f in (0.1, 0.5, 0.9)])))
    outside = np.concatenate([(at[:, :, [0, 2]] + HEM_OUT_M * normal).reshape(-1, 2) for *_, normal, at in edged])
    tops = np.split(_highest(ground, outside), np.cumsum([3 * len(k) for k, *_ in edged])[:-1])
    pieces: dict[str, list] = {}
    for m, t, hem, fold, grassy, close, (k, a, b, length, normal, at), highest in zip(
            drawn, corners, hemmed, folded, grass, beside, edged, tops):
        if hem and fold.any():
            pieces.setdefault(m.material, []).append((t[fold].reshape(-1, 3), np.tile([0.0, 1.0, 0.0], (3 * fold.sum(), 1))))
        if not len(k):
            continue
        drop, tall = np.zeros(len(a)), np.zeros(len(a), bool)
        for p, top in zip(at, highest.reshape(3, -1)):
            here = np.where(np.isfinite(top), p[:, 1] - top, 0.0)
            drop = np.maximum(drop, here)
            over = np.flatnonzero((here >= HEM_MAX_M) & (here < HEM_TALL_M) & grassy)
            tall[over[ends_there(p[over][:, [0, 2]], top[over])]] = True
        hung = (drop > HEM_MIN_M) & (drop < np.where(tall, HEM_TALL_M, HEM_MAX_M)) & (length > 0.01) & (tall | close[k])
        a, b, deep = a[hung], b[hung], np.zeros((int(hung.sum()), 3))
        deep[:, 1] = drop[hung] + HEM_MIN_M
        faces = np.stack([a, b, b - deep, a, b - deep, a - deep], axis=1)
        rock = tall[hung] & any(other.material == cut for other in drawn)
        # A low face is lit as the ground above it, or it would show as a line; a bank as what it is.
        lit = np.where(tall[hung, None], np.insert(normal[hung], 1, 0.0, axis=1), [0.0, 1.0, 0.0])
        for material, mine in ((m.material, ~rock), (cut, rock)):
            if mine.any():
                pieces.setdefault(material, []).append((faces[mine].reshape(-1, 3), np.repeat(lit[mine], 6, axis=0)))
    for material, found in pieces.items():
        pos, normals = (np.concatenate(part) for part in zip(*found))
        if len(pos):
            tri = np.arange(len(pos)).reshape(-1, 3)
            uvs = np.column_stack([pos[:, 0], pos[:, 2] + pos[:, 1]]) / HEM_UV_M
            out += [Mesh(f"GROUND_HEMS_{material.rpartition('_')[2].upper()}", material, pos.astype(np.float32),
                         normals.astype(np.float32), uvs.astype(np.float32), np.vstack([tri, tri[:, ::-1]]))]
    return out


def terrain_meshes(rb: Ribbon, corridor_m: float, dem_sample, frame: LocalFrame, *,
                   uv_m: float = 16.0, ground=None, classes: dict[str, tuple[str, float, bool]] | None = None,
                   fold_skirt: bool = False, extra: Footprint | None = None, cut: str | None = None,
                   points: np.ndarray | None = None, certain=None, edges: list[list] = (), laid=(),
                   under=None, draped=()) -> list[Mesh]:
    """Terrain from the skirt's outer edge out to `corridor_m`, chunked under the vertex limit.

    - `fold_skirt` adds the skirt (verge edge outwards) to the terrain, for verge meshes made without it
      (`ribbon_meshes(skirt=False)`). Its outer edge is the terrain's own boundary, so they share those points.
    - `ground`, if given, picks each triangle's material: called with the triangles' centres (n, 2, easting and
      northing) and their distance from the centreline, it returns a material name for each. `classes` gives each
      material's mesh-name letter, its texture's repeat in metres, and whether its texture coordinates are warped
      (`warped_uv`). Each material's triangles go in meshes of a few 400 m chunks each (`_class_groups`), named by
      their first chunk and the letter (`1GRASS_T012P`). Without it every triangle is `terrain`, in a mesh per chunk
      named `1GRASS_T###`, as before.
      - The materials are then tidied over the triangles (`classmap.tidy`): an 8 m majority, and regions under
        100 m^2 merged. With `cut` (a material in `classes`), the cut batters above the road take it, with texture
        coordinates along the road and up the face (`classmap.road_uv`).
      - Vertex normals are the whole terrain's, so two classes' meshes meet without a change of shading.
      - Where two classes meet, triangles with edges over CLASS_EDGE_M are divided first, and once tidied the edge is
        cut across the triangles in a smooth line (`core.class_edges`).
    - `points`: more points (n, 2) for the terrain, clear of the footprint: a river's banks (`water.banks`). The lattice
      keeps POINT_CLEAR_M off them.
    - `certain`: with `ground`, a function of points (n, 2) telling where its class ends on a sharp line (a petrol
      station's paving): there it isn't smoothed into its neighbours, nor they into it, but on a cut batter.
    - `laid`, `under`: the materials of `ground` that people laid (asphalt, gravel), and a function like `ground` for the
      land without them: what a bank too steep for them has instead (`classmap.too_steep`).
    - `draped`: the materials of `ground` whose texture lies on the face of a steep slope (`classmap.draped`).
    - `edges`: lists of shapes to cut the triangles along, one list after another (`cut_along`), so that such a line is one.
    - `extra`: the stubs' ground (`Footprint`). The terrain then leaves room for them too, sharing their outlines.
    """
    if extra is None:
        ring, ring_h = _outline(rb)
        corridor, footprint = terrain_region(rb, corridor_m)
    else:
        index, ring, ring_h, footprint = _footprint(rb, extra)
        corridor, _ = terrain_region(rb, corridor_m)
    centre_cols = rb.road_cols.start + 2
    centre_xy = np.column_stack([rb.e[:, centre_cols], rb.n[:, centre_cols]])
    region = corridor.difference(footprint)

    lattice = _lattice(region, ring, centre_xy, corridor_m)
    if points is not None and len(points):
        d, _ = cKDTree(points).query(lattice, distance_upper_bound=POINT_CLEAR_M, workers=cpus.count())
        lattice = np.vstack([lattice[~np.isfinite(d)], points])
    lattice_h = dem_sample(lattice[:, 0], lattice[:, 1])
    fill = np.nanmin(ring_h) if np.isfinite(ring_h).any() else 0.0
    lattice_h = np.where(np.isfinite(lattice_h), lattice_h, fill)

    pts = np.vstack([ring, lattice])
    hts = np.concatenate([ring_h, lattice_h])
    # Triangulated about the points' own middle: Qhull lifts each point to x^2 + y^2, and in the region's coordinates
    # (northings of 5 to 7 million metres) that rounds away enough to join a point to a far one past a nearer one: an
    # open deck's abutment corner, at the deck's level, to a point 3 m into the span (Springwood Road, NSW, Dec 2026).
    tri = Delaunay(pts - pts.mean(axis=0)).simplices
    memory.give_back()  # a long road's triangulation took a gigabyte
    cen = pts[tri].mean(axis=1)
    # Keep triangles in the corridor but outside the road footprint.
    shapely.prepare(corridor)
    shapely.prepare(footprint)
    keep = shapely.contains_xy(corridor, cen[:, 0], cen[:, 1]) & ~shapely.contains_xy(footprint, cen[:, 0], cen[:, 1])
    pts, hts, tri, faces = _constrain(pts, hts, tri, keep, corridor, footprint)  # every outline edge a triangle's edge
    steps = _step_mesh(faces, frame, uv_m if classes is None else classes["terrain"][1])
    if fold_skirt:
        skirt_xy, skirt_h, skirt_tri = (_skirt_triangles(rb, len(pts)) if extra is None
                                        else _fold_skirts(rb, extra, index, len(pts)))
        pts, hts, tri = np.vstack([pts, skirt_xy]), np.concatenate([hts, skirt_h]), np.vstack([tri, skirt_tri])
    for shapes in edges:
        pts, tri, hts = cut_along(pts, tri, shapes, hts)

    cxy = centre_xy
    near = cKDTree(cxy)
    if ground is not None:
        # One set of normals over the whole terrain: each mesh takes its points' own.
        normals = _vertex_normals(frame.to_ac(pts[:, 0], pts[:, 1], hts), tri)
        pts, tri, _, hts, normals = class_edges.refine(
            pts, tri, lambda at: ground(at, near.query(at, workers=cpus.count())[0]), CLASS_EDGE_M, hts, normals)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    # Chunk along the road: each triangle goes with its nearest centreline station.
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(cxy, axis=0).T))])
    cen = pts[tri].mean(axis=1)
    dist, station = near.query(cen, workers=cpus.count())
    chunk = (s[station] // (CHUNK_M * 2)).astype(int)
    if ground is not None:
        material = np.asarray(ground(cen, dist), dtype=object)
    else:
        material = None

    out: list[Mesh] = []
    if material is None:
        for k in np.unique(chunk):
            for m in _split_by_vertex_limit(f"1GRASS_T{k:03d}", tri[chunk == k], pts, hts, frame, uv_m):
                pos, faces, uv, normals = _upright(m.positions, m.triangles, m.uvs, uv_m)
                as_was = normals is None or len(pos) > MAX_VERTICES
                out.append(m if as_was else _mesh(m.name, m.material, pos, faces, uv, normals))
        return out + steps
    road = classmap.Road.from_ribbon(rb)
    loose = ~np.asarray(certain(cen), bool) if certain is not None else np.ones(len(tri), bool)
    face = np.zeros(len(tri), bool)
    if cut is not None and not loose.all():  # a driveway ends at the top of a cutting: it isn't painted down the face
        beside = np.flatnonzero(dist < CUT_WITHIN_M)
        face[beside] = classmap.on_cut(tri[beside], pts, hts, road)
        loose |= face
    bank = np.zeros(0, np.int64)
    if under is not None and len(on := np.flatnonzero(np.isin(material.astype(str), list(laid)))):
        face[on[classmap.too_steep(tri[on], pts, hts)]] = True
        bank = on[face[on]]
    if len(bank):
        material[bank] = land = np.asarray(under(cen[bank], dist[bank]), dtype=object)
        loose[bank] = True
    material[loose] = classmap.tidy(material[loose], tri[loose], pts, hts, road, cut=cut)
    if len(bank):  # one too small to be a region of its own is still no place for asphalt
        back = np.isin(material[bank].astype(str), list(laid))
        material[bank[back]] = land[back]
    rank = {n: i for i, n in enumerate(classes)}
    sharp = np.zeros(len(pts), bool)
    sharp[tri[~loose]] = True
    sharp[tri[face]] = False
    pts, tri, parent, code, hts, normals = class_edges.smooth(
        pts, tri, np.fromiter((rank[m] for m in material), np.int64, len(material)), sharp[tri].any(axis=1), hts, normals)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    material, chunk = np.array(list(classes), dtype=object)[code], chunk[parent]
    if rb.closed and cut is not None:
        # A cut's texture runs along the road, from 0 to the whole lap: a face across the join would have all of it.
        at = s[cKDTree(cxy[:-1]).query(pts, workers=cpus.count())[1]][tri]
        across = (material == cut) & (np.ptp(at, axis=1) > s[-1] / 2)
        if across.any():
            material = np.where(across, next(m for m in classes if m != cut), material)
    # Meshes of each material in `classes` order, each of a few chunks; then sorted along the road.
    code = np.fromiter((rank[m] for m in material), np.int64, len(material))
    order = np.argsort(code, kind="stable")
    meshes = []
    for idx in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
        name = material[idx[0]]
        letter, tile, warp = classes[name]
        faces, at, height, normal, uvs = tri[idx], pts, hts, normals, None
        if name == cut or name in draped:  # whole repeats off each group's, to keep them small
            used, local = np.unique(faces, return_inverse=True)
            local = local.reshape(-1, 3)
            if name == cut:  # along the road and up the face
                along = classmap.road_uv(pts[used], hts[used], road, tile)
                faces, uvs, added = classmap.unsmeared(local, pts[used], hts[used], along, tile)
            else:
                faces, uvs, added = classmap.draped(local, pts[used], hts[used], tile)
            used = np.append(used, used[added])
            at, height, normal = pts[used], hts[used], normals[used]
        for first, mine in _class_groups(chunk[idx]):
            t = faces[mine]
            group_uvs = None
            if uvs is not None:
                group_uvs = uvs - np.floor(uvs[np.unique(t)].min(axis=0))
            meshes.append((first, rank[name], _split_by_vertex_limit(
                f"1GRASS_T{first:03d}{letter}", t, at, height, frame, tile, name,
                warp=tile if warp else None, normals=normal, uvs=group_uvs)))
    for _, _, ms in sorted(meshes, key=lambda m: m[:2]):
        out.extend(ms)
    return out + steps


def warped_uv(x: np.ndarray, z: np.ndarray, tile_m: float) -> np.ndarray:
    """Texture coordinates for AC x and z (metres), repeating every `tile_m` but shifted by up to about UV_WARP_M in
    two directions by two waves each."""
    a, b, c, d = UV_WARP_WAVES_M
    wx = np.sin(2 * np.pi * z / a + 1.3) + 0.8 * np.sin(2 * np.pi * (x + z) / b + 4.1)
    wz = np.sin(2 * np.pi * x / c + 2.7) + 0.8 * np.sin(2 * np.pi * (x - z) / d + 0.6)
    return np.column_stack([x + UV_WARP_M / 1.8 * wx, z + UV_WARP_M / 1.8 * wz]) / tile_m


def _class_groups(chunk: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """One class's triangles (their 400 m chunk numbers) in meshes: consecutive chunks gathered until a mesh holds
    about CLASS_MESH_TRIANGLES, or spans CLASS_MESH_CHUNKS with a quarter of that. Returns (first chunk, triangle
    indices) per mesh."""
    order = np.argsort(chunk, kind="stable")
    ids, starts, counts = np.unique(chunk[order], return_index=True, return_counts=True)
    out, first, start, held = [], None, 0, 0
    for k, at, n in zip(ids, starts, counts):
        full = held + n > CLASS_MESH_TRIANGLES
        long = k - first >= CLASS_MESH_CHUNKS and 4 * held >= CLASS_MESH_TRIANGLES if first is not None else False
        if first is not None and (full or long):
            out.append((first, order[start:at]))
            first = None
        if first is None:
            first, start, held = int(k), int(at), 0
        held += int(n)
    if first is not None:
        out.append((first, order[start:]))
    return out


def _split_by_vertex_limit(name, tri, pts, hts, frame, uv_m, material: str = "terrain",
                           warp: float | None = None, normals=None, uvs=None) -> list[Mesh]:
    """Meshes of `tri` under the vertex limit, halved by easting until each fits. UVs repeat every `uv_m`, or with
    `warp` every `warp` metres through `warped_uv`, or are `uvs` (one per point of `pts`) where given. `normals`
    (one per point) are the vertex normals, where given; otherwise each mesh's own."""
    pieces = []
    parts = [tri]
    while parts:
        t = parts.pop()
        if len(np.unique(t)) > MAX_VERTICES:
            half = len(t) // 2
            order = np.argsort(pts[t].mean(axis=1)[:, 0])
            parts.extend([t[order[:half]], t[order[half:]]])
        else:
            pieces.append(t)
    meshes = []
    for i, t in enumerate(pieces):
        used, local = np.unique(t, return_inverse=True)  # each corner's index among the mesh's own points
        pos = frame.to_ac(pts[used, 0], pts[used, 1], hts[used])
        if uvs is not None:
            uv = uvs[used]
        else:
            uv = (np.column_stack([pos[:, 0], pos[:, 2]]) / uv_m if warp is None
                  else warped_uv(pos[:, 0], pos[:, 2], warp))
        suffix = f"_{i}" if len(pieces) > 1 else ""
        meshes.append(_mesh(name + suffix, material, pos, local.reshape(t.shape), uv,
                            None if normals is None else normals[used]))
    return meshes
