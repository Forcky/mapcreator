"""The ground between two roads that run close together: no higher than a slope from each road's verge can reach.

A height map often has the ground between a road and its slip road, or a side road running back beside it, a metre or
two above both: a 5 m cell takes in the bank beside them. There's little room there for a skirt (`mesh.build_ribbon`),
so its first column, on that ground, stood 0.1 to 0.5 m past the verge: a sheer wall of earth along each road's edge
(Dec 2026: on 11 of 30 roads built, 5 to 60 m of it).

So the ground itself is lowered there, before anything is built on it, and the roads' skirts and the terrain between
them all still meet. From each verge's outer edge it may climb by CLIMB where the verges are LEAST_ROOM_M apart or less,
by more the further apart they are, and as steeply as the height map says from FULL_ROOM_M on, so a real cutting's face
is left alone. Where one road stands above the other, a straight slope between their verges is always allowed. Ground
is never raised, and none is lowered under a bridge or over a tunnel.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial import cKDTree

from mapcreator import cpus

CLIMB = 1.0  # metres up a metre
LEAST_ROOM_M = 1.0
FULL_ROOM_M = 14.0
STEP_M = 0.5  # the verges' edges are held as points this far apart


def edges(xy, z_left, z_right, heading, out_left, out_right, keep=None) -> np.ndarray:
    """A road's two outer verge edges as (n, 3) points (easting, northing, height), STEP_M apart: `out_left` and
    `out_right` from its centreline, at `z_left` and `z_right`. `keep`: the rows that count, all where None."""
    xy, heading = np.asarray(xy, float), np.unwrap(np.asarray(heading, float))
    keep = np.ones(len(xy), bool) if keep is None else np.asarray(keep, bool)
    if len(xy) < 2 or not keep.any():
        return np.zeros((0, 3))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    at = np.unique(np.concatenate([np.arange(0.0, s[-1], STEP_M), s]))
    on = keep[np.clip(np.searchsorted(s, at), 0, len(s) - 1)] & keep[np.clip(np.searchsorted(s, at, "right") - 1, 0, None)]
    at = at[on]
    hd = np.interp(at, s, heading)
    mid = np.column_stack([np.interp(at, s, xy[:, k]) for k in (0, 1)])
    left = np.column_stack([-np.sin(hd), np.cos(hd)])
    out = []
    for sign, reach, z in ((1.0, out_left, z_left), (-1.0, out_right, z_right)):
        w = np.interp(at, s, np.broadcast_to(np.asarray(reach, float), s.shape))
        out.append(np.column_stack([mid + sign * left * w[:, None], np.interp(at, s, np.asarray(z, float))]))
    return np.vstack(out)


class Eased:
    """A DEM whose `sample` is held under the slopes between the route's verges (`route`) and the nearest of the other
    roads' (`others`, one array of points for each), all as `edges` gives them."""

    def __init__(self, dem, route: np.ndarray, others: Sequence[np.ndarray]):
        self._dem = dem
        others = [o for o in others if len(o)]
        beside = np.vstack(others) if others else np.zeros((0, 3))
        self._roads = [(cKDTree(p[:, :2]), p[:, 2]) for p in (route, beside)] if len(route) and len(beside) else []

    def __getattr__(self, name):
        return getattr(self._dem, name)

    def limit(self, x, y) -> np.ndarray:
        """The height the ground is held under at each point: inf where it's free."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        p = np.column_stack([x.ravel(), y.ravel()])
        out = np.full(len(p), np.inf)
        if not self._roads or not len(p):
            return out.reshape(x.shape)
        (tree, z), (other, oz) = self._roads
        d2, j = other.query(p, distance_upper_bound=FULL_ROOM_M, workers=cpus.count())
        near = np.flatnonzero(np.isfinite(d2))
        d1, i = tree.query(p[near], distance_upper_bound=FULL_ROOM_M, workers=cpus.count())
        close = np.isfinite(d1)
        near, d1, i = near[close], d1[close], i[close]
        d2, h1, h2 = d2[near], z[i], oz[j[near]]
        room = d1 + d2
        tight = np.flatnonzero(room < FULL_ROOM_M)
        near, d1, d2, h1, h2, room = (v[tight] for v in (near, d1, d2, h1, h2, room))
        free = np.clip((room - LEAST_ROOM_M) / (FULL_ROOM_M - LEAST_ROOM_M), 0.0, 1.0 - 1e-9)
        climb = np.maximum(CLIMB / (1.0 - free), np.abs(h1 - h2) / np.maximum(room, 0.1))
        out[near] = np.minimum(h1 + climb * d1, h2 + climb * d2)
        return out.reshape(x.shape)

    def sample(self, x, y):
        return np.minimum(self._dem.sample(x, y), self.limit(x, y))
