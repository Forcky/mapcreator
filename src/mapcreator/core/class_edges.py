"""Where two kinds of ground meet: finer triangles far from the road, and a line instead of teeth.

The ground's triangles grow with the distance from the road, and each is of one kind (forest, paddock, town), so a
wood's edge on a far hill was a row of teeth as long as the triangles: 32 m on the track's own ground
(`mesh.terrain_meshes`), 90 m and 220 m past it (`core.far_ground`). `refine` halves the edges of the triangles there
until they're short enough. The new points are the middles of edges, so the surface stays as it is, and so does its
shading.

Near the road the triangles are only a few metres across, but the edge of a wood was still a zigzag of their sides, and
beside the verge, where they're a metre by five, a comb. `smooth` draws the edge across them.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.sparse import coo_matrix

# `refine` divides no triangle thinner than this, and stops after this many passes whatever is left: each halves the
# longest edges, so eight take 5 km ones to 20 m.
LEAST_HEIGHT_M = 1.0
MOST_PASSES = 12
# No cut closer to an edge's end than this share of it, or it leaves a sliver.
LEAST_CUT = 0.1
_MOST_POINTS = 2**31  # so that two points' numbers make one int64
_LOT = 1 << 18  # triangles whose shares are added up at once


def _edges(tri: np.ndarray) -> np.ndarray:
    """Each triangle's edges (0-1, 1-2, 2-0) as one number each, the same from both sides; in order of their lower point,
    then their higher. `np.divmod(edge, _MOST_POINTS)` gives the two back."""
    a, b = tri.astype(np.int64), np.roll(tri, -1, axis=1)
    return np.minimum(a, b) * _MOST_POINTS + np.maximum(a, b)


def _split(tri: np.ndarray, split: np.ndarray, mid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`tri` with some edges halved: `split` (n, 3) says which of each triangle's (0-1, 1-2, 2-0), and `mid` gives each
    one's middle point. A triangle becomes two, three or four, with no point left along a neighbour's edge. Returns the
    triangles, and which of the old ones each came from."""
    count = split.sum(axis=1)
    out, parent = [tri[count == 0]], [np.flatnonzero(count == 0)]
    those = np.flatnonzero(count)  # few of them: the rest needn't be gone through seven times
    tri, split, mid, count = tri[those], split[those], mid[those], count[those]
    for n in (1, 2, 3):
        for turn in range(3 if n < 3 else 1):  # each triangle turned so that its split edges come first
            at = np.flatnonzero((count == n) & np.roll(split, -turn, axis=1)[:, :n].all(axis=1))
            a, b, c = np.roll(tri[at], -turn, axis=1).T
            ab, bc, ca = np.roll(mid[at], -turn, axis=1).T
            made = {1: ((a, ab, c), (ab, b, c)), 2: ((ab, b, bc), (a, ab, bc), (a, bc, c)),
                    3: ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))}[n]
            out += [np.column_stack(t) for t in made]
            parent += [those[at]] * len(made)
    return np.vstack(out), np.concatenate(parent)


def _height(corners: np.ndarray) -> np.ndarray:
    """How far each triangle (n, 3, 2) reaches from its longest edge."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    twice = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    return twice / np.maximum(np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2).max(axis=1), 1e-12)


def refine(pts: np.ndarray, tri: np.ndarray, kind_at: Callable[[np.ndarray], np.ndarray], longest_m: float,
           *values: np.ndarray) -> tuple:
    """Halves the edges over `longest_m` of every triangle of `tri` whose corners and middle aren't all of one kind,
    until none is left. `pts` are (n, 2) metres, `kind_at(xy)` the kind of ground at each place, and `values` arrays
    that go with the points (heights, normals), which the new points take halfway along their edges.

    An edge with a triangle on one side only is left whole, since another mesh may share it (the road's outline, a side
    road's, the edge of the ground).

    Returns the points, the triangles, which of those given each came from, and the values."""
    given, names = np.arange(len(tri)), {}

    def kinds(xy: np.ndarray) -> np.ndarray:
        if not len(xy):
            return np.zeros(0, dtype=np.int64)
        found, code = np.unique(np.asarray(kind_at(xy)).astype(str), return_inverse=True)
        return np.array([names.setdefault(k, len(names)) for k in found], dtype=np.int64)[code]

    def measured(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The triangles' edges, and which are too long."""
        return _edges(t), np.linalg.norm(pts[t] - pts[np.roll(t, -1, axis=1)], axis=2) > longest_m

    kind = kinds(pts)
    edge, long = measured(tri)
    new = np.flatnonzero(long.any(axis=1))
    # The triangles given that aren't divided for their own sake, as halving their edges would never end: those with a
    # long edge that has to stay, and those that are next to no more than a line (their corners in a row: 27 Dec 2026,
    # 20 cm high and 205 m long on the Canning Highway, whose pieces' edges only ever came nearer the limit).
    whole = np.zeros(len(tri), bool)
    _, which, sides = np.unique(edge[long], return_inverse=True, return_counts=True)
    whole[np.nonzero(long)[0][sides[which] != 2]] = True
    whole[new] |= _height(pts[tri[new]]) < LEAST_HEIGHT_M
    for _ in range(MOST_PASSES):
        # Each triangle is looked at once: one of a single kind stays so until a neighbour's edge divides it.
        new = new[~whole[given[new]]]
        mixed = new[(kind[tri[new]] != kinds(pts[tri[new]].mean(axis=1))[:, None]).any(axis=1)]
        halved = np.unique(edge[mixed][long[mixed]])
        if not len(halved):
            break
        of, side = np.nonzero(long)
        at = np.minimum(np.searchsorted(halved, edge[of, side]), len(halved) - 1)
        hit = halved[at] == edge[of, side]
        split, middle = np.zeros(tri.shape, bool), np.full(tri.shape, -1)
        split[of[hit], side[hit]], middle[of[hit], side[hit]] = True, len(pts) + at[hit]
        i, j = np.divmod(halved, _MOST_POINTS)
        pts = np.concatenate([pts, (pts[i] + pts[j]) / 2])
        values = tuple(np.concatenate([v, (v[i] + v[j]) / 2]) for v in values)
        kind = np.concatenate([kind, kinds(pts[len(kind):])])
        tri, parent = _split(tri, split, middle)
        given = given[parent]
        same = parent[:len(split) - int(split.any(axis=1).sum())]  # those left as they were come first
        more_edge, more_long = measured(tri[len(same):])
        edge, long = np.concatenate([edge[same], more_edge]), np.concatenate([long[same], more_long])
        new = len(same) + np.flatnonzero(more_long.any(axis=1))
    return pts, tri, given, *values


def smooth(pts: np.ndarray, tri: np.ndarray, code: np.ndarray, fixed: np.ndarray, *values: np.ndarray) -> tuple:
    """The line between two kinds of ground drawn across the triangles instead of along their edges.

    `code` is each triangle's kind, a small whole number. Each point's share of each kind is worked out from the
    triangles round it (by area), and evened out once with its neighbours'. An edge whose ends lean to different kinds
    is cut where the two shares are equal, and the triangles there are divided along the cuts, so a row of teeth
    becomes a line. The surface doesn't change.

    The triangles marked in `fixed` keep their shape and kind (ground that ends on a line of its own), and an edge with
    a triangle on one side only is never cut (`refine`).

    Returns the points, the triangles, which of those given each came from, each one's kind, and `values` for the
    points, those of a new point taken from its place along its edge."""
    edges, inverse, sides = np.unique(_edges(tri), return_inverse=True, return_counts=True)
    (i, j), inverse = np.divmod(edges, _MOST_POINTS), inverse.reshape(tri.shape)
    kinds, own = np.unique(code, return_inverse=True)
    a, b, c = (pts[tri[:, k]] for k in range(3))
    area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    share = np.zeros((len(pts), len(kinds)))
    np.add.at(share, (tri.ravel(), np.repeat(own, 3)), np.repeat(area, 3))
    del a, b, c, area
    share /= np.maximum(share.sum(axis=1, keepdims=True), 1e-12)
    round_it = coo_matrix((np.ones(2 * len(i)), (np.concatenate([i, j]), np.concatenate([j, i]))),
                          shape=(len(pts), len(pts))).tocsr()
    share = (share + (round_it @ share) / np.maximum(np.diff(round_it.indptr), 1)[:, None]) / 2
    del round_it
    lean = share.argmax(axis=1)

    kept = np.zeros(len(edges), bool)
    kept[inverse[fixed]] = True
    at = np.flatnonzero((lean[i] != lean[j]) & (sides == 2) & ~kept)
    u, v = i[at], j[at]
    ahead, behind = share[u, lean[u]] - share[u, lean[v]], share[v, lean[v]] - share[v, lean[u]]
    along = np.clip(ahead / np.maximum(ahead + behind, 1e-12), LEAST_CUT, 1 - LEAST_CUT)
    cut, point = np.zeros(len(edges), bool), np.full(len(edges), -1)
    cut[at], point[at] = True, len(pts) + np.arange(len(at))
    out, parent = _split(tri, cut[inverse], point[inverse])

    def with_cuts(x: np.ndarray) -> np.ndarray:
        t = along.reshape((-1,) + (1,) * (x.ndim - 1))
        return np.concatenate([x, x[u] * (1 - t) + x[v] * t])

    # A piece takes the kind its own corners of the triangle lean to. Where they don't agree, or it has none (the middle
    # of three kinds' meeting), it takes the kind with the largest share over the three.
    old = out < len(pts)
    lean, share = np.append(lean, np.full(len(at), -1)), with_cuts(share)
    low = np.where(old, lean[out], len(kinds)).min(axis=1)
    one = old.any(axis=1) & (np.where(old, lean[out], low[:, None]) == low[:, None]).all(axis=1)
    new = np.where(one, low, 0)
    rest = np.flatnonzero(~one)
    for some in np.split(rest, range(_LOT, len(rest), _LOT)):  # a city's all at once took half a gigabyte
        new[some] = share[out[some]].sum(axis=1).argmax(axis=1)
    new = np.where(fixed[parent], own[parent], new)
    return with_cuts(pts), out, parent, kinds[new], *(with_cuts(x) for x in values)
