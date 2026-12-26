"""The country past the edge of the track's own ground: the hills on the skyline, and what tall things stand on.

The track's own ground ends `reach.TERRAIN_M` from the road. From most of a road the real skyline is farther off than
that, so a track that stopped there would show bare sky where the hills are, and a wind farm four kilometres off
(`core.landmarks`) would hang in it. This builds the land out to `OUT_M`: coarse, never touched by a car, casting no
shadow.

Heights are a national 30 m elevation model's, on a lattice of `FINE_M` near the edge and `COARSE_M` beyond
`FINE_TO_M`. Its inner edge tucks `TUCK_M` under the track's own ground, `SINK_M` lower, so the two don't show a gap or
fight over the same place. Each triangle is open country, trees, town or water (`MATERIALS`), by whichever the land cover
says, and where the elevation model has nothing it's the sea. No trees or houses stand on it: past 700 m a forest is a
dark texture, and a town one of roofs and gardens.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapely
from PIL import Image
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay

from mapcreator.core import reach, sprites
from mapcreator.core.mesh import warped_uv
from mapcreator.core.scene import MAX_VERTICES, LocalFrame, Material, Mesh

NAME = "FARGROUND_"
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
TUCK_M, SINK_M = 12.0, 3.0
RIM_STEP_M = 40.0
MESH_M = 8000.0  # a mesh per square of this, so the game can skip those out of view
PROPERTIES = {OPEN: {"ksAmbient": 0.36, "ksDiffuse": 0.44, "ksSpecular": 0.0, "ksSpecularEXP": 18.0},
              TREES: {"ksAmbient": 0.33, "ksDiffuse": 0.36, "ksSpecular": 0.0, "ksSpecularEXP": 18.0},
              TOWN: {"ksAmbient": 0.36, "ksDiffuse": 0.42, "ksSpecular": 0.0, "ksSpecularEXP": 18.0},
              WATER: {"ksAmbient": 0.3, "ksDiffuse": 0.35, "ksSpecular": 0.3, "ksSpecularEXP": 60.0}}


class FarGround:
    """The far ground's triangles (region e, n, h). `height(e, n)`: its surface, NaN off it."""

    def __init__(self, pts: np.ndarray, h: np.ndarray, tri: np.ndarray, kind: np.ndarray):
        self.pts, self.h, self.tri, self.kind = pts, h, tri, kind
        self._mid = pts.mean(axis=0)
        self._surface = LinearNDInterpolator(Delaunay(pts - self._mid), h)

    def height(self, e, n) -> np.ndarray:
        return self._surface(np.column_stack([np.atleast_1d(e), np.atleast_1d(n)]) - self._mid)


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


def _rim(area, step: float) -> np.ndarray:
    """Points along an area's outlines."""
    out = []
    for poly in shapely.get_parts(area):
        for ring in (poly.exterior, *poly.interiors):
            n = max(int(ring.length / step), 3)
            out.append(shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(n) * ring.length / n)))
    return np.vstack(out)


def nowhere(e, n) -> np.ndarray:
    return np.zeros(np.shape(e), bool)


def plan(centre_xy: np.ndarray, ground: Callable, near_ground: Callable, *, trees: Callable = nowhere,
         town: Callable = nowhere, water: Callable = nowhere, out_m: float = OUT_M) -> FarGround:
    """The country from the edge of the track's ground out to `out_m` from the centreline. `ground(e, n)`: the far
    elevation model, NaN over the sea; `near_ground(e, n)`: the track's own; `trees(e, n)`, `town(e, n)` and
    `water(e, n)`: whether the land cover has them there."""
    line = shapely.LineString(np.asarray(centre_xy, float)[:, :2]).simplify(2.0)
    inner = line.buffer(reach.TERRAIN_M - TUCK_M)
    fine_to = min(FINE_TO_M, out_m)
    fine_area = line.buffer(fine_to)
    # A strip a step wide between the rim and the lattice keeps the triangles there from being slivers.
    pts = [_rim(inner, RIM_STEP_M), _lattice(fine_area.difference(line.buffer(reach.TERRAIN_M + 0.4 * FINE_M)), FINE_M)]
    if out_m > fine_to:
        pts.append(_lattice(line.buffer(out_m).difference(line.buffer(fine_to + 0.4 * COARSE_M)), COARSE_M))
    rim = len(pts[0])
    p = np.vstack(pts)
    sea = 0.0
    h = np.asarray(ground(p[:, 0], p[:, 1]), float)
    h = np.where(np.isfinite(h), h, sea)
    own = np.asarray(near_ground(p[:rim, 0], p[:rim, 1]), float)
    h[:rim] = np.where(np.isfinite(own), own, h[:rim]) - SINK_M
    whole = Delaunay(p - p.mean(axis=0))
    tri, beside = whole.simplices, whole.neighbors
    c = p[tri].mean(axis=1)
    shapely.prepare(inner)
    keep = ~shapely.contains_xy(inner, c[:, 0], c[:, 1])
    now = np.append(np.where(keep, np.cumsum(keep) - 1, -1), -1)  # each kept triangle's new number, -1 for the rest
    tri, c, beside = tri[keep], c[keep], now[beside[keep]]
    kind = np.zeros(len(tri), int)  # of MATERIALS
    for name, there in ((TREES, trees), (TOWN, town), (WATER, water)):
        kind[np.asarray(there(c[:, 0], c[:, 1]), bool)] = MATERIALS.index(name)
    kind[~np.isfinite(np.asarray(ground(c[:, 0], c[:, 1]), float))] = MATERIALS.index(WATER)
    # A triangle unlike every one beside it is a speck: it takes after most of them.
    around = np.sort(np.where(beside >= 0, kind[beside], -1), axis=1)
    alone = (around != kind[:, None]).all(axis=1) & (around[:, 2] >= 0)
    kind = np.where(alone, np.where(around[:, 1] >= 0, around[:, 1], around[:, 2]), kind)
    return FarGround(p, h, tri, np.array(MATERIALS)[kind])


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
    cell = np.floor(pos[t].mean(axis=1)[:, [0, 2]] / MESH_M).astype(int)
    out = []
    for material in MATERIALS:
        mine = np.flatnonzero(far.kind == material)
        if not len(mine):
            continue
        for key in np.unique(cell[mine], axis=0):
            idx = mine[(cell[mine] == key).all(axis=1)]
            for part in np.array_split(idx, len(idx) * 3 // MAX_VERTICES + 1):
                used, local = np.unique(t[part], return_inverse=True)
                out.append(Mesh(f"{NAME}{material.upper()}_{len(out)}", material, pos[used].astype(np.float32),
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
