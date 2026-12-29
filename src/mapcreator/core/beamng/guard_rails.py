"""What a car feels of a guard rail: one smooth face from the ground to a little over its top (`docs/beamng.md`).

What's drawn is a beam half a metre up, with posts that stand out of it on both sides. Felt as it's drawn, a bumper goes under the
beam and catches on a post: three cars out of three that slid along one on Snake Pass stopped dead (December 2026). The ordinary
track has an unseen wall along the same line, as thin as paper and 1 m high. Here it's as thick as the posts are wide."""

from __future__ import annotations

import numpy as np

from mapcreator.core.beamng import formats

MATERIAL = "rail"  # a beam's and a wire rope's: a concrete barrier is smooth as it's drawn
HALF_M = 0.08  # from the rail's middle to its face
HIGH_M = 1.15  # from the unseen wall's foot, 0.3 m under the verge: the beam's top is at 1.05


def face(wall: formats.Part) -> formats.Part:
    """The solid round an unseen `wall`, a strip with a level normal a point, and so high."""
    pos, first, new = np.unique(np.round(wall.pos, 3), axis=0, return_index=True, return_inverse=True)
    nrm, tri = np.asarray(wall.nrm, float)[first], new.reshape(-1)[wall.tri]
    _, plan = np.unique(pos[:, :2], axis=0, return_inverse=True)
    foot = np.full(plan.max() + 1, np.inf)
    np.minimum.at(foot, plan.reshape(-1), pos[:, 2])
    pos[:, 2] = np.minimum(pos[:, 2], foot[plan.reshape(-1)] + HIGH_M)
    _, one = np.unique(np.sort(tri, axis=1), axis=0, return_index=True)  # it has both sides of each
    tri = tri[one]
    faces = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    away = np.einsum("ij,ij->i", faces, nrm[tri[:, 0]]) < 0
    tri[away] = tri[away][:, ::-1]
    edges = tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    n = len(pos)
    rim = edges[~np.isin(edges @ (n, 1), edges @ (1, n))]  # those that no other triangle has the other way round
    a, b = rim.T
    tri = np.concatenate([tri, tri[:, ::-1] + n, np.column_stack([b, a, a + n]), np.column_stack([b, a + n, b + n])])
    return formats.Part(wall.material, np.concatenate([pos + HALF_M * nrm, pos - HALF_M * nrm]), np.concatenate([nrm, -nrm]),
                        np.zeros((2 * n, 2)), tri)
