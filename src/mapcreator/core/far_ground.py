"""The country past the edge of the track's own ground: the hills on the skyline, and what tall things stand on.

The track's own ground ends `reach.TERRAIN_M` from the road. From most of a road the real skyline is farther off than
that, so a track that stopped there would show bare sky where the hills are, and a wind farm four kilometres off
(`core.landmarks`) would hang in it. This builds the land out to `OUT_M`: coarse, never touched by a car, casting no
shadow.

Heights are a national 30 m elevation model's, on a lattice of `FINE_M` near the edge and `COARSE_M` beyond `FINE_TO_M`.
Its inner edge tucks `TUCK_M` under the track's own ground, `SINK_M` lower, and another rim follows the
track's edge just under it (`EDGE_SINK_M`), so the two don't show a gap or fight over the same place. The sea isn't lowered there: the track's own water ends in an open edge, and from a road that curves
round a bay the sky showed under it, a bright line right across the water (Dec 2026). Each triangle is open country,
trees, town or water (`MATERIALS`), by whichever the land cover says, and where the elevation model has nothing it's the
sea. No trees or houses stand on it: past 700 m a forest is a dark texture, and a town one of roofs and gardens.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapely
from PIL import Image
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree

from mapcreator.core import class_edges, classmap, reach, sprites
from mapcreator.core.mesh import OUTER_LATTICE_M, warped_uv
from mapcreator.core.scene import MAX_VERTICES, LocalFrame, Material, Mesh

NAME, HORIZON_NAME = "FARGROUND_", "HORIZON_"
OPEN, TREES, TOWN, WATER = "far_open", "far_trees", "far_town", "far_water"
MATERIALS = (OPEN, TREES, TOWN, WATER)
TEXTURES = {OPEN: "ground", TREES: "ground_canopy", TOWN: TOWN, WATER: WATER}  # `textures.LIBRARY`'s, but for DRAWN
DRAWN = (TOWN, WATER)  # those drawn here (`texture`)
TILE_M = {OPEN: 16.0, TREES: 32.0, TOWN: 256.0, WATER: 60.0}
# How far out it reaches from the centreline. On four Tasmanian roads (27 Dec 2026, a view every 3 degrees from every
# 400 m), stopping at 700 m left out more than half a degree of hill in 53% to 76% of the views, stopping at 4 km in 15%
# to 22%, and stopping at 8 km in 1% to 9%, by over 2 degrees in under 2%.
OUT_M = 8000.0
FINE_M, COARSE_M, FINE_TO_M = 90.0, 220.0, 1600.0
# From a mountain road the land goes on well past that: from Hobart's Pinnacle Road the far shore was sky, up to 9 degrees
# below the horizon (Dec 2026). So the plain shape of it carries on in wider and wider steps: (as far as, the step).
HORIZON = ((16_000.0, 450.0), (40_000.0, 1000.0))
HORIZON_M = HORIZON[-1][0]
# Where two materials meet up to FINE_TO_M, longer edges than this are halved (`core.class_edges`). Doing it all the way
# out made four times the triangles, for hills too far off for it to show.
EDGE_M = 60.0
SPECK_M2 = 25_000.0  # a patch of one material smaller than this takes the one beside it
# The track's own ground is triangles between points OUTER_LATTICE_M apart, so its edge stops short of its reach by up to
# that much. Tucked 12 m under it, 17 real roads each had 3 to 19 strips of nothing between the two, up to 19 m wide
# (Dec 2026): from below, on an escarpment, a crack of sky down the hill.
TUCK_M, SINK_M = OUTER_LATTICE_M + 4.0, 3.0
SEA_M = 1.5  # water no higher than this is the sea (as `water.SEA_LEVEL_M`)
RIM_STEP_M = 20.0
# In a gorge the ground can rise 100 m in the first step past the track's edge, and a triangle straight up from under the
# edge would stand clear of the creek there, with sky under it (24 m of it near Jenolan, Dec 2026). So the last rim follows
# the edge itself, this far under the ground there. One halfway in keeps the strip between under the ground's own humps.
EDGE_SINK_M = 1.5
MESH_M, HORIZON_MESH_M = 8000.0, 40_000.0  # a mesh per square of this, so the game can skip those out of view
PROPERTIES = {OPEN: {"ksAmbient": 0.36, "ksDiffuse": 0.44, "ksSpecular": 0.0, "ksSpecularEXP": 18.0},
              TREES: {"ksAmbient": 0.33, "ksDiffuse": 0.36, "ksSpecular": 0.0, "ksSpecularEXP": 18.0},
              TOWN: {"ksAmbient": 0.36, "ksDiffuse": 0.42, "ksSpecular": 0.0, "ksSpecularEXP": 18.0},
              WATER: {"ksAmbient": 0.3, "ksDiffuse": 0.35, "ksSpecular": 0.3, "ksSpecularEXP": 60.0}}


class FarGround:
    """The far ground's triangles (region e, n, h). `height(e, n)`: its surface, NaN off it."""

    def __init__(self, pts: np.ndarray, h: np.ndarray, tri: np.ndarray, kind: np.ndarray, horizon=None):
        self.pts, self.h, self.tri, self.kind = pts, h, tri, kind
        self.horizon = np.zeros(len(tri), bool) if horizon is None else horizon  # which triangles are past `out_m`
        self._mid = pts.mean(axis=0)
        self._surface = LinearNDInterpolator(Delaunay(pts - self._mid), h)

    def height(self, e, n) -> np.ndarray:
        return self._surface(np.column_stack([np.atleast_1d(e), np.atleast_1d(n)]) - self._mid)

    def town(self, e, n) -> np.ndarray:
        """Whether each point is in a town: the nearest triangle is, within the lattice's spacing."""
        d, k = cKDTree(self.pts[self.tri].mean(axis=1)).query(np.column_stack([np.atleast_1d(e), np.atleast_1d(n)]))
        at = np.minimum(k, len(self.kind) - 1)
        return (np.asarray(self.kind)[at] == MATERIALS.index(TOWN)) & (d < COARSE_M)


def _lattice(area, step: float) -> np.ndarray:
    if area.is_empty:  # no coarse ring where the fine one reaches all the way out
        return np.zeros((0, 2))
    x0, y0, x1, y1 = area.bounds
    gx, gy = np.meshgrid(np.arange(np.floor(x0 / step) * step, x1 + step, step),
                         np.arange(np.floor(y0 / step) * step, y1 + step, step))
    p = np.column_stack([gx.ravel(), gy.ravel()])
    p[:, 0] += np.where(np.round(p[:, 1] / step) % 2 == 0, 0.0, step / 2)  # rows offset, for even triangles
    shapely.prepare(area)
    return p[shapely.contains_xy(area, p[:, 0], p[:, 1])]


def _rim(area, step: float, ground: Callable) -> tuple[np.ndarray, np.ndarray]:
    """Points along an area's outlines, and how high each may be for the lines between them to stay under `ground` (NaN
    where there's none): the ground's own height there, less the most it dips under a straight line to the next point
    either way."""
    out, high = [], []
    for poly in shapely.get_parts(area):
        for ring in (poly.exterior, *poly.interiors):
            n = max(int(ring.length / step), 3)
            at = (np.arange(n)[:, None] + np.linspace(-1.0, 1.0, 9)) * ring.length / n
            q = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.mod(at, ring.length).ravel()))
            h = np.asarray(ground(q[:, 0], q[:, 1]), float).reshape(at.shape)
            out.append(q.reshape(*at.shape, 2)[:, 4])
            line = np.hstack([h[:, :1] + (h[:, 4:5] - h[:, :1]) * np.linspace(0.0, 1.0, 5)[:4],
                              h[:, 4:5] + (h[:, 8:] - h[:, 4:5]) * np.linspace(0.0, 1.0, 5)])
            dip = np.where(np.isfinite(line - h), line - h, 0.0).max(axis=1)
            # By the edge of what the elevation model has there's no such line: the lowest there is.
            low = np.where(np.isfinite(h), h, np.inf).min(axis=1)
            high.append(np.where(np.isfinite(h[:, [0, 4, 8]]).all(axis=1), h[:, 4] - dip, low))
    high = np.concatenate(high)
    return np.vstack(out), np.where(np.isfinite(high), high, np.nan)


def nowhere(e, n) -> np.ndarray:
    return np.zeros(np.shape(e), bool)


def plan(centre_xy: np.ndarray, ground: Callable, near_ground: Callable, *, trees: Callable = nowhere,
         town: Callable = nowhere, water: Callable = nowhere, out_m: float = OUT_M, horizon_m: float = 0.0) -> FarGround:
    """The country from the edge of the track's ground out to `out_m` from the centreline, or in wider steps to
    `horizon_m`. `ground(e, n)`: the far
    elevation model, NaN over the sea; `near_ground(e, n)`: the track's own; `trees(e, n)`, `town(e, n)` and
    `water(e, n)`: whether the land cover has them there."""
    line = shapely.LineString(np.asarray(centre_xy, float)[:, :2]).simplify(2.0)
    inner, middle = line.buffer(reach.TERRAIN_M - TUCK_M), line.buffer(reach.TERRAIN_M - 0.5 * TUCK_M)
    fine_to = min(FINE_TO_M, out_m)
    fine_area = line.buffer(fine_to)
    # A strip a step wide between the rims and the lattice keeps the triangles there from being slivers.
    edge = line.buffer(reach.TERRAIN_M)
    rims = [_rim(area, RIM_STEP_M, near_ground) for area in (inner, middle, edge)]
    own = np.concatenate([h - under for (_, h), under in zip(rims, (SINK_M, SINK_M, EDGE_SINK_M))])
    pts = [*(at for at, _ in rims),
           _lattice(fine_area.difference(line.buffer(reach.TERRAIN_M + 0.4 * FINE_M)), FINE_M)]
    if out_m > fine_to:
        pts.append(_lattice(line.buffer(out_m).difference(line.buffer(fine_to + 0.4 * COARSE_M)), COARSE_M))
    at = out_m
    for to, step in HORIZON:
        if min(to, horizon_m) > at:
            pts.append(_lattice(line.buffer(min(to, horizon_m)).difference(line.buffer(at + 0.4 * step)), step))
            at = to
    rim = len(own)
    p = np.vstack(pts)

    def elevation(xy: np.ndarray) -> np.ndarray:
        h = np.asarray(ground(xy[:, 0], xy[:, 1]), float)
        return np.where(np.isfinite(h), h, 0.0)  # the sea

    h = elevation(p)
    tri = Delaunay(p - p.mean(axis=0)).simplices
    c = p[tri].mean(axis=1)
    shapely.prepare(inner)
    tri = tri[~shapely.contains_xy(inner, c[:, 0], c[:, 1])]

    def kind_at(xy: np.ndarray) -> np.ndarray:
        """Which of MATERIALS each place is, by number."""
        kind = np.zeros(len(xy), int)
        for name, there in ((TREES, trees), (TOWN, town), (WATER, water)):
            kind[np.asarray(there(xy[:, 0], xy[:, 1]), bool)] = MATERIALS.index(name)
        kind[~np.isfinite(np.asarray(ground(xy[:, 0], xy[:, 1]), float))] = MATERIALS.index(WATER)
        return kind

    sea = (kind_at(p[:rim]) == MATERIALS.index(WATER)) & (h[:rim] <= SEA_M)
    h[:rim] = np.where(sea, h[:rim], np.where(np.isfinite(own), own, h[:rim] - SINK_M))

    c = p[tri].mean(axis=1)
    shapely.prepare(fine_area)
    close = shapely.contains_xy(fine_area, c[:, 0], c[:, 1])
    p, finer, _ = class_edges.refine(p, tri[close], kind_at, EDGE_M)
    tri = np.vstack([finer, tri[~close]])
    h = np.append(h, elevation(p[len(h):]))
    corner = p[tri]
    kind = classmap.merge_small(kind_at(corner.mean(axis=1)), classmap.slopes(np.dstack([corner, h[tri]]))[1],
                                *classmap.adjacency(tri, p), min_m2=SPECK_M2)
    before = len(p)
    p, tri, _, kind, h = class_edges.smooth(p, tri, kind, np.zeros(len(tri), bool), h)
    # Water is level up to its shore, or the sea would climb towards the first point on land.
    wet = tri[kind == MATERIALS.index(WATER)]
    level = np.where(wet < before, h[wet], np.inf).min(axis=1)
    shore = np.full(len(h), np.inf)
    np.minimum.at(shore, wet.ravel(), np.repeat(level, 3))
    h = np.where(np.isfinite(shore), shore, h)
    shapely.prepare(whole := line.buffer(out_m))
    c = p[tri].mean(axis=1)
    return FarGround(p, h, tri, np.array(MATERIALS)[kind], ~shapely.contains_xy(whole, c[:, 0], c[:, 1]))


def past(centre_xy: np.ndarray, out_m: float, near: Callable, beyond: Callable) -> Callable:
    """`near(e, n)` up to `out_m` from the centreline and `beyond(e, n)` past it."""
    whole = shapely.LineString(np.asarray(centre_xy, float)[:, :2]).simplify(2.0).buffer(out_m)
    shapely.prepare(whole)

    def at(e, n) -> np.ndarray:
        return np.where(shapely.contains_xy(whole, e, n), near(e, n), beyond(e, n))

    return at


def meshes(far: FarGround, frame: LocalFrame) -> list[Mesh]:
    pos = np.asarray(frame.to_ac(far.pts[:, 0], far.pts[:, 1], far.h), float)
    t = far.tri
    face = np.cross(pos[t[:, 1]] - pos[t[:, 0]], pos[t[:, 2]] - pos[t[:, 0]])
    t = np.where((face[:, 1] < 0)[:, None], t[:, [0, 2, 1]], t)  # every face up
    face = np.where((face[:, 1] < 0)[:, None], -face, face)
    nrm = np.zeros_like(pos)
    for k in range(3):
        np.add.at(nrm, t[:, k], face)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    nrm[np.linalg.norm(nrm, axis=1) < 0.5] = (0.0, 1.0, 0.0)
    size = np.where(far.horizon, HORIZON_MESH_M, MESH_M)
    cell = np.floor(pos[t].mean(axis=1)[:, [0, 2]] / size[:, None]).astype(int)
    out = []
    for name, material in ((name, material) for name in (NAME, HORIZON_NAME) for material in MATERIALS):
        mine = np.flatnonzero((far.kind == material) & (far.horizon == (name == HORIZON_NAME)))
        if not len(mine):
            continue
        for key in np.unique(cell[mine], axis=0):
            idx = mine[(cell[mine] == key).all(axis=1)]
            for part in np.array_split(idx, len(idx) * 3 // MAX_VERTICES + 1):
                used, local = np.unique(t[part], return_inverse=True)
                out.append(Mesh(f"{name}{material.upper()}_{len(out)}", material, pos[used].astype(np.float32),
                                nrm[used].astype(np.float32), warped_uv(pos[used][:, 0], pos[used][:, 2], TILE_M[material]).astype(np.float32),
                                local.reshape(-1, 3).astype(np.int64), cast_shadows=False))
    return out


def mostly(classes: Callable, wanted: int, spread_m: float = 40.0) -> Callable:
    """Whether most of five points about each place are of a land cover class: a triangle is hundreds of times a 10 m
    cell."""
    def at(e, n) -> np.ndarray:
        e, n = np.asarray(e, float), np.asarray(n, float)
        hits = [np.asarray(classes(e + a * spread_m, n + b * spread_m)) == wanted
                for a, b in ((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))]
        return np.sum(hits, axis=0) >= 3

    return at


def texture(name: str) -> Image.Image:
    """What a material of DRAWN is drawn with."""
    return _town() if name == TOWN else sprites.plain((62, 78, 86), noise=2.0)


ROOFS = ((128, 126, 122), (104, 104, 106), (150, 144, 136), (122, 84, 70), (140, 104, 86), (178, 176, 170), (84, 88, 92))
BLOCK_M, STREET_M, LOT_M = 64.0, 14.0, 16.0  # a street every so far, its width, and a house every so far along it


def _town(px_m: float = 0.5) -> Image.Image:
    """Houses in their gardens seen from kilometres off: rows of roofs, trees between them, a street every BLOCK_M. A
    square TILE_M across, whole at its edges."""
    rng = np.random.default_rng(50)
    n = int(TILE_M[TOWN] / px_m)
    img = np.empty((n, n, 3), np.uint8)
    img[:] = (92, 98, 72)
    img[(np.arange(n) * px_m) % BLOCK_M < STREET_M] = (104, 104, 104)
    yy, xx = np.mgrid[0:n, 0:n] * px_m
    across = (BLOCK_M - STREET_M) / 2
    for row in range(int(TILE_M[TOWN] / BLOCK_M)):
        for side in range(2):
            y = row * BLOCK_M + STREET_M + side * across
            for lot in range(int(TILE_M[TOWN] / LOT_M)):
                x = lot * LOT_M
                front = 5.0 if side == 0 else across - 5.0 - 11.0
                w, d = rng.uniform(9.0, 13.0), rng.uniform(9.0, 13.0)
                at = (slice(int((y + front) / px_m), int((y + front + d) / px_m)),
                      slice(int((x + 1.5) / px_m), int((x + 1.5 + w) / px_m)))
                img[at] = ROOFS[rng.integers(len(ROOFS))]
                for _ in range(rng.integers(1, 4)):  # its trees, mostly at the back
                    tx, ty = x + rng.uniform(0, LOT_M), y + (across - 4.0 if side == 0 else 4.0) + rng.uniform(-5.0, 5.0)
                    r = rng.uniform(1.5, 4.0)
                    gx = (xx - tx + TILE_M[TOWN] / 2) % TILE_M[TOWN] - TILE_M[TOWN] / 2
                    img[gx ** 2 + (yy - ty) ** 2 < r * r] = (52, 64, 42)
    return Image.fromarray(img)


def material(name: str) -> Material:
    """Trees have the ground texture the track's own far forest does, and open country pasture's, until the track stage
    gives it the texture most of the track's ground has."""
    return Material(name, TEXTURES[name], properties=PROPERTIES[name])
