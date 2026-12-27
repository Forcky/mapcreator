"""Steep cuttings beside the road, made solid.

In the game a car's tyres grip the ground at any slope, so a car that runs wide drives straight up a cutting's face, tips
over and lands on its side. And there the game itself lets go of it: a car's floor meets the ground only while it's
near upright, and its body only once it's well past on its side, so in between it sinks into the ground and can fall
through the world. (Custom Shaders Patch's own settings say as much: `FIX_GROUND_COLLIDERS`, "prevents cars from
falling through ground", and `ENABLE_MESH_COLLIDER_SOONER`, "proper car-ground collisions when car is not driving
straight", in its `general.ini`.) On Lower Swamp Road a car taken too fast through a hairpin did so in 4 of 8 drives. Nor is
a car still on its wheels stopped: on Lawrence Hargrave Drive AI cars went straight through a face at speed.

A car's body meets a wall whichever way up it is. So ground too steep for a car to stand on gets an unseen wall along its
face (`1WALL_BANK_###`), which nothing goes through. With that alone no car fell through in the hairpin, but in 8 drives
of 8 the car rode up the face's slope and rolled. So an upright wall stands in the face too, at the height of a car's
bumper (`1WALL_BANK_U###`, `_upright`): the car stops against it, or slides along it, where it meets the bank it sees.

- **Too steep:** STEEP_DEG. A car tips over sideways at the slope whose tangent is its static stability factor, half its
  track over the height of its centre of gravity, about 1.2 to 1.5 for a passenger car: 50 to 56 degrees.
- **A bank, not a step:** each face, all its joined triangles together, rises RISE_M or more, and stands above the road's
  edge. A drop beside the road is a guard rail's (`core.roadside`).
- **Within reach:** REACH_M of the road's edge.
- **Never over a road:** no triangle with any of it over a road's surface, the side roads' included.
- **Just inside the face:** INSET_M, so a tyre beside it still stands on the ground.
- **The upright wall** follows the line where the bank stands BUMPER_M above the road, and goes on for ON_M past a face's ends
  where the bank is still RAMP_DEG or steeper: in the hairpin the car meets the cutting just where it begins. It reaches
  UPRIGHT_M below that line and above it. Where the bank is gentle at that height and steep only higher up there's
  none.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from mapcreator.core.scene import MAX_VERTICES, Mesh

COLLIDER = "1WALL_BANK"
MATERIAL = "rail"  # never drawn: the unseen walls' of the mesh stage (`roadside.end_walls`)
GROUND = "1GRASS"
STEEP_DEG = 50.0
RISE_M = 1.0
ABOVE_M = 0.5  # its top above the road's edge beside it
REACH_M = 20.0  # as far as a tree's trunk is solid (`scenery.TRUNK_REACH_M`)
INSET_M = 0.05
BUMPER_M = 0.4  # bumpers are tested from 16 to 20 inches up (US, 49 CFR 581.7)
UPRIGHT_M = 0.6
ON_M = 8.0
RAMP_DEG = 30.0
ONE_PLACE_M = 30.0  # the road beside a triangle's corners is one road's: not a hairpin's other leg, at its own height
CHUNK_M = 400.0  # grouped along the road, as the trunks are
SAMPLE_M = 0.5  # a triangle is looked at this often for a road under it
WELD_M = 0.01


def _grid(n: int) -> np.ndarray:
    """Points over a triangle, corners included, as weights of its corners: n parts to a side."""
    return np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)], float) / n


def _over_road(tri: np.ndarray, on_road) -> np.ndarray:
    """Whether any of each triangle is over a road."""
    out = np.zeros(len(tri), bool)
    plan = tri[:, :, [0, 2]]
    side = np.max([np.hypot(*(plan[:, k] - plan[:, k - 1]).T) for k in range(3)], axis=0)
    parts = np.maximum(np.ceil(side / SAMPLE_M).astype(int), 1)
    for n in np.unique(parts):
        mine = parts == n
        w = _grid(int(n))
        out[mine] = on_road(np.einsum("pk,tkc->tpc", w, plan[mine]).reshape(-1, 2)).reshape(-1, len(w)).any(axis=1)
    return out


def _upright(tri: np.ndarray, normal: np.ndarray, steep: np.ndarray, road: np.ndarray, beside: cKDTree, s: np.ndarray,
             on_road) -> tuple[np.ndarray, np.ndarray]:
    """The upright walls in the banks (module notes), as quads (m, 4, 3), feet first, and the station beside each. `tri`:
    the ground of RAMP_DEG or more near the road, `normal` its normals (up); `steep`: which of it are the faces made
    solid; `beside`: the stations of `road`, to look up in plan."""
    # How far each corner stands above the line: the road beside it, and BUMPER_M.
    at = beside.query(tri.reshape(-1, 3)[:, [0, 2]])[1].reshape(-1, 3)
    middle = beside.query(tri.mean(axis=1)[:, [0, 2]])[1]
    apart = (np.abs(s[at] - s[middle][:, None]) > ONE_PLACE_M).any(axis=1)
    at[apart] = middle[apart][:, None]
    over = tri[:, :, 1] - road[at, 1] - BUMPER_M
    over = np.where(over == 0.0, 1e-6, over)
    crossed = (over > 0).any(axis=1) & (over < 0).any(axis=1)
    tri, normal, steep, over, middle = tri[crossed], normal[crossed], steep[crossed], over[crossed], middle[crossed]
    if not steep.any():
        return np.zeros((0, 4, 3)), np.zeros(0, int)
    # The corner alone on its side of the line; the line cuts the two edges from it.
    lone = np.argmax((over > 0) == ((over > 0).sum(axis=1) == 1)[:, None], axis=1)
    k = np.arange(len(tri))
    ends = []
    for step in (1, 2):
        other = (lone + step) % 3
        part = over[k, lone] / (over[k, lone] - over[k, other])
        ends.append(tri[k, lone] + part[:, None] * (tri[k, other] - tri[k, lone]))
    line = np.stack(ends, axis=1)
    centre = line.mean(axis=1)
    keep = np.linalg.norm(line[:, 1] - line[:, 0], axis=1) > WELD_M
    keep &= cKDTree(centre[steep][:, [0, 2]]).query(centre[:, [0, 2]])[0] <= ON_M
    keep[keep] = ~_over_road(line[keep][:, [0, 1, 1]], on_road)
    line, normal = line[keep], normal[keep]
    # Each faces down the bank: the feet run so that it does.
    along = line[:, 1] - line[:, 0]
    away = along[:, 2] * normal[:, 0] - along[:, 0] * normal[:, 2] > 0
    line[away] = line[away][:, ::-1]
    lift = np.array([0.0, UPRIGHT_M, 0.0])
    return np.stack([line[:, 0] - lift, line[:, 1] - lift, line[:, 1] + lift, line[:, 0] + lift], axis=1), middle[keep]


def _meshes(name: str, tri: np.ndarray, normal: np.ndarray, station: np.ndarray, s: np.ndarray) -> list[Mesh]:
    """Unseen walls of the triangles `tri` (m, 3, 3), grouped along the road by the `station` beside each and joined where
    they share a corner. `normal`: each triangle's, by its size."""
    corner = np.unique(np.round(tri.reshape(-1, 3) / WELD_M).astype(np.int64), axis=0, return_inverse=True)[1]
    corner = corner.reshape(-1, 3)
    way = np.zeros((int(corner.max(initial=-1)) + 1, 3))
    for k in range(3):
        np.add.at(way, corner[:, k], normal)
    way[:, 1] = 0.0
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
    way[np.linalg.norm(way, axis=1) < 0.5] = (0.0, 1.0, 0.0)
    out = []
    chunk = (np.asarray(s, float)[station] // CHUNK_M).astype(int)
    for k in np.unique(chunk):
        idx = np.flatnonzero(chunk == k)
        parts = range(0, len(idx), MAX_VERTICES // 3)
        for p, a in enumerate(parts):
            mine = idx[a:a + MAX_VERTICES // 3]
            used, first, local = np.unique(corner[mine].ravel(), return_index=True, return_inverse=True)
            out.append(Mesh(f"{name}{k:03d}" + (f"_{p}" if len(parts) > 1 else ""), MATERIAL,
                            tri[mine].reshape(-1, 3)[first].astype(np.float32), way[used].astype(np.float32),
                            np.zeros((len(used), 2), np.float32), local.reshape(-1, 3).astype(np.int64),
                            renderable=False))
    return out


def solid(meshes: Sequence[Mesh], road: np.ndarray, half: np.ndarray, s: np.ndarray, on_road) -> tuple[list[Mesh], dict]:
    """The unseen walls on the steep banks beside the road (module notes), and what there is of them. `road`: the
    centreline in AC axes, a row for each station of `s`; `half`: to its edge, the wider side; `on_road(xz)`: whether
    each AC x/z point is over a road's surface."""
    ground = [np.asarray(m.positions, float)[np.asarray(m.triangles)] for m in meshes
              if m.name.startswith(GROUND) and len(m.triangles)]
    none = [], {"banks": 0, "length_m": 0.0, "area_m2": 0.0, "upright_m": 0.0}
    if not ground:
        return none
    road, s = np.asarray(road, float), np.asarray(s, float)
    tri = np.concatenate(ground)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(normal, axis=1)
    ramp = (size > 1e-9) & (normal[:, 1] < math.cos(math.radians(RAMP_DEG)) * size)
    tri, normal, size = tri[ramp], normal[ramp], size[ramp]
    beside = cKDTree(road[:, [0, 2]])
    if len(tri):
        gap, i = beside.query(tri.mean(axis=1)[:, [0, 2]])
        near = gap - np.asarray(half, float)[i] <= REACH_M
        tri, normal, size, i = tri[near], normal[near], size[near], i[near]
    steep = np.flatnonzero(normal[:, 1] < math.cos(math.radians(STEEP_DEG)) * size)
    if not len(steep):
        return none
    # The faces: steep triangles joined by a corner.
    corner = np.unique(np.round(tri[steep].reshape(-1, 3) / WELD_M).astype(np.int64), axis=0, return_inverse=True)[1]
    corner = corner.reshape(-1, 3)
    n = int(corner.max()) + 1
    pair = np.concatenate([corner[:, [0, 1]], corner[:, [1, 2]]])
    face = connected_components(coo_matrix((np.ones(len(pair), np.int8), pair.T), (n, n)), directed=False)[1][corner[:, 0]]
    top = tri[steep][:, :, 1].max(axis=1)
    low, high = np.full(face.max() + 1, np.inf), np.full(face.max() + 1, -np.inf)
    np.minimum.at(low, face, tri[steep][:, :, 1].min(axis=1))
    np.maximum.at(high, face, top)
    keep = ((high - low)[face] >= RISE_M) & (top >= road[i[steep], 1] + ABOVE_M)
    keep[keep] = ~_over_road(tri[steep[keep]], on_road)
    steep, corner, face = steep[keep], corner[keep], face[keep]
    if not len(steep):
        return none
    # Each corner moved into the bank, level, by the faces round it.
    into = np.zeros((n, 3))
    for k in range(3):
        np.add.at(into, corner[:, k], normal[steep])
    into[:, 1] = 0.0
    into /= np.maximum(np.linalg.norm(into, axis=1), 1e-9)[:, None]
    out = _meshes(f"{COLLIDER}_", tri[steep] - into[corner] * INSET_M, normal[steep], i[steep], s)
    solid_here = np.zeros(len(tri), bool)
    solid_here[steep] = True
    quads, station = _upright(tri, normal, solid_here, road, beside, s, on_road)
    if len(quads):
        halves = quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)
        out += _meshes(f"{COLLIDER}_U", halves, np.cross(halves[:, 1] - halves[:, 0], halves[:, 2] - halves[:, 0]),
                       np.repeat(station, 2), s)
    step = float(np.median(np.diff(s))) if len(s) > 1 else 1.0
    return out, {"banks": int(len(np.unique(face))), "length_m": round(len(np.unique(i[steep])) * step, 1),
                 "area_m2": round(float(size[steep].sum()) / 2, 1),
                 "upright_m": round(float(np.linalg.norm(quads[:, 1] - quads[:, 0], axis=1).sum()), 1)}
