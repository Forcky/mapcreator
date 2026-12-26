"""Steep cuttings beside the road, made solid.

In the game a car's tyres grip the ground at any slope, so a car that runs wide drives straight up a cutting's face, tips
over and lands on its side. And there the game itself lets go of it: a car's floor meets the ground only while it's
near upright, and its body only once it's well past on its side, so in between it sinks into the ground and can fall
through the world. (Custom Shaders Patch's own settings say as much: `FIX_GROUND_COLLIDERS`, "prevents cars from
falling through ground", and `ENABLE_MESH_COLLIDER_SOONER`, "proper car-ground collisions when car is not driving
straight", in its `general.ini`.) On Lower Swamp Road a car taken too fast through a hairpin did so in 4 of 8 drives. Nor is
a car still on its wheels stopped: on Lawrence Hargrave Drive AI cars went straight through a face at speed.

A car's body meets a wall whichever way up it is. So ground too steep for a car to stand on gets an unseen wall along its
face (`1WALL_BANK_###`): a car bumps along it, as along the rock it is.

- **Too steep:** STEEP_DEG. A car tips over sideways at the slope whose tangent is its static stability factor, half its
  track over the height of its centre of gravity, about 1.2 to 1.5 for a passenger car: 50 to 56 degrees.
- **A bank, not a step:** each face, all its joined triangles together, rises RISE_M or more, and stands above the road's
  edge. A drop beside the road is a guard rail's (`core.roadside`).
- **Within reach:** REACH_M of the road's edge.
- **Never over a road:** no triangle with any of it over a road's surface, the side roads' included.
- **Just inside the face:** INSET_M, so a tyre beside it still stands on the ground.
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


def solid(meshes: Sequence[Mesh], road: np.ndarray, half: np.ndarray, s: np.ndarray, on_road) -> tuple[list[Mesh], dict]:
    """The unseen walls on the steep banks beside the road (module notes), and what there is of them. `road`: the
    centreline in AC axes, a row for each station of `s`; `half`: to its edge, the wider side; `on_road(xz)`: whether
    each AC x/z point is over a road's surface."""
    ground = [np.asarray(m.positions, float)[np.asarray(m.triangles)] for m in meshes
              if m.name.startswith(GROUND) and len(m.triangles)]
    none = [], {"banks": 0, "length_m": 0.0, "area_m2": 0.0}
    if not ground:
        return none
    tri = np.concatenate(ground)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(normal, axis=1)
    steep = (size > 1e-9) & (normal[:, 1] < math.cos(math.radians(STEEP_DEG)) * size)
    tri, normal = tri[steep], normal[steep]
    if not len(tri):
        return none
    gap, i = cKDTree(road[:, [0, 2]]).query(tri.mean(axis=1)[:, [0, 2]])
    near = gap - np.asarray(half, float)[i] <= REACH_M
    tri, normal, i = tri[near], normal[near], i[near]
    if not len(tri):
        return none
    # The faces: triangles joined by a corner.
    corner = np.unique(np.round(tri.reshape(-1, 3) / WELD_M).astype(np.int64), axis=0, return_inverse=True)[1]
    corner = corner.reshape(-1, 3)
    n = int(corner.max()) + 1
    pair = np.concatenate([corner[:, [0, 1]], corner[:, [1, 2]]])
    face = connected_components(coo_matrix((np.ones(len(pair), np.int8), pair.T), (n, n)), directed=False)[1][corner[:, 0]]
    low, high = np.full(face.max() + 1, np.inf), np.full(face.max() + 1, -np.inf)
    np.minimum.at(low, face, tri[:, :, 1].min(axis=1))
    np.maximum.at(high, face, tri[:, :, 1].max(axis=1))
    keep = ((high - low)[face] >= RISE_M) & (tri[:, :, 1].max(axis=1) >= np.asarray(road)[i, 1] + ABOVE_M)
    keep[keep] = ~_over_road(tri[keep], on_road)
    tri, normal, i, corner, face = tri[keep], normal[keep], i[keep], corner[keep], face[keep]
    if not len(tri):
        return none
    # Each corner moved into the bank, level, by the faces round it.
    into = np.zeros((n, 3))
    for k in range(3):
        np.add.at(into, corner[:, k], normal)
    into[:, 1] = 0.0
    into /= np.maximum(np.linalg.norm(into, axis=1), 1e-9)[:, None]
    tri = tri - into[corner] * INSET_M
    out = []
    chunk = (np.asarray(s, float)[i] // CHUNK_M).astype(int)
    for k in np.unique(chunk):
        idx = np.flatnonzero(chunk == k)
        parts = range(0, len(idx), MAX_VERTICES // 3)
        for p, a in enumerate(parts):
            mine = idx[a:a + MAX_VERTICES // 3]
            used, first, local = np.unique(corner[mine].ravel(), return_index=True, return_inverse=True)
            nrm = into[used].copy()
            nrm[np.linalg.norm(nrm, axis=1) < 0.5] = (0.0, 1.0, 0.0)
            out.append(Mesh(f"{COLLIDER}_{k:03d}" + (f"_{p}" if len(parts) > 1 else ""), MATERIAL,
                            tri[mine].reshape(-1, 3)[first].astype(np.float32), nrm.astype(np.float32),
                            np.zeros((len(used), 2), np.float32), local.reshape(-1, 3).astype(np.int64),
                            renderable=False))
    step = float(np.median(np.diff(s))) if len(s) > 1 else 1.0
    return out, {"banks": int(len(np.unique(face))), "length_m": round(len(np.unique(i)) * step, 1),
                 "area_m2": round(float(np.linalg.norm(normal, axis=1).sum()) / 2, 1)}
