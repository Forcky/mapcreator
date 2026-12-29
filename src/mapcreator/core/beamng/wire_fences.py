"""The paddocks' wire fences (`core.fences`), which go down when a car drives into them, in BeamNG.drive.

An ordinary track's car goes through one as if it weren't there. Here the posts on both sides of the car are laid over with the wires
between them, the wires beside slant down to them from the posts still up, and the car loses some of its speed. The level's script
does it (`core.beamng.loose`), as it does for guide posts and signs. They stand up again when the player's car is reset.

A road may have 2,000 posts and four wires between each two: too many to be objects of their own. So a fence stands in pieces of
`BAYS` bays, a shape each. Once a car reaches one, the script puts the piece away under the ground, and in its place posts and wires
that it can move, all made from three shapes (`shapes`).

- **What's there** is read back from the meshes, as `core.fences` made them: a post is upright, and a wire's ends are at two posts. Where
  a side road's opening was cut through them (`core.beamng.openings`), the bay's wires are no longer whole, and it stays as it is.
- **What never falls**: a post that something leans on, such as a stay at a fence's end or a gate's wing. The wires that it holds do.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from mapcreator.core import fences, power
from mapcreator.core.beamng import formats, loose

POSTS, WIRES = f"{fences.PREFIX}_POSTS", f"{fences.PREFIX}_WIRES"
GROUP = "fence"
BAYS = 8  # in a piece, about 40 m: as many as are changed for posts and wires at once
NEAR_M = 0.02  # a wire's corner this near a post, in plan, is at it
LEANS_M = 0.12  # what comes this near a post's middle leans on it
TALL = ((fences.TIMBER_TOP_M, fences.TIMBER_R), (fences.PICKET_TOP_M, fences.PICKET_R))  # each kind of post's top over the ground, and radius
KINDS = ("timber", "picket")
WIRE = "wire"
STAYS_UP = -1
TUBE = 6  # triangles in one wire of one bay
DOWN_M = 50.0  # how far under the first post the three shapes wait, so that the game has them loaded


@dataclass
class Fences:
    posts: np.ndarray  # (n, 3) where each meets the ground
    normals: np.ndarray  # (n, 3) the ground's there
    kinds: np.ndarray  # (n,) of `KINDS`, or STAYS_UP
    bays: np.ndarray  # (m, 2) the posts at each one's ends
    piece: np.ndarray  # (m,) the piece it's in
    holds: np.ndarray  # (n,) the piece each post is drawn in, or STAYS_UP
    parts: list[formats.Part]  # the pieces, each about its place
    at: np.ndarray  # (k, 3) and that


def found(posts: Sequence[formats.Part], wires: Sequence[formats.Part], height: Callable[[np.ndarray], np.ndarray]
          ) -> tuple[Fences | None, formats.Part | None, formats.Part | None]:
    """The fences that can go down in the meshes of posts and of wires, and what's left of both. `height`: of the ground at places in plan."""
    post, wire = _one(posts), _one(wires)
    if post is None or wire is None:
        return None, post, wire
    of = _hanging(post)
    at, kinds, flat = _uprights(post, of)
    upright = np.flatnonzero(kinds >= 0)
    if not len(upright):
        return None, post, wire
    tree = cKDTree(at[upright, :2])
    off, near = tree.query(at[:, :2])
    of = np.where(flat & (off < NEAR_M), upright[near], np.arange(len(at)))[of]  # a post's top is its own
    leaning = np.isin(of[post.tri[:, 0]], np.flatnonzero(kinds < 0))
    if leaning.any():
        off, near = tree.query(post.pos[np.unique(post.tri[leaning]), :2])
        kept = upright[np.unique(near[off < LEANS_M])]
    else:
        kept = upright[:0]

    off, near = tree.query(wire.pos[:, :2])
    end = np.where(off < NEAR_M, upright[near], -1)
    up = wire.pos[:, 2] - at[end, 2]
    line = np.abs(up[:, None] - np.array(fences.WIRES_M)).argmin(axis=1)
    e, w = end[wire.tri], line[wire.tri]
    lo, hi = e.min(axis=1), e.max(axis=1)
    whole = (lo >= 0) & (lo < hi) & ((e == lo[:, None]) | (e == hi[:, None])).all(axis=1) & (w == w[:, :1]).all(axis=1)
    bays, bay_of, count = np.unique(np.column_stack([lo, hi])[whole], axis=0, return_inverse=True, return_counts=True)
    fixed = np.isin(bays, kept).all(axis=1)
    good = (count == TUBE * len(fences.WIRES_M)) & ~fixed
    if not good.any():
        return None, post, wire
    tri_bay = np.full(len(wire.tri), -1)
    tri_bay[whole] = np.where(good, np.cumsum(good) - 1, -1)[bay_of.ravel()]
    bays = bays[good]

    along = _in_line(bays)
    piece = np.empty(len(bays), int)
    piece[along] = _numbered(bays[along])
    kinds[kept] = STAYS_UP
    holds = np.full(len(at), STAYS_UP)
    for b in along[::-1]:
        for p in bays[b]:
            if kinds[p] != STAYS_UP:
                holds[p] = piece[b]
    tri_piece = np.where(tri_bay >= 0, piece[tri_bay], -1), holds[of[post.tri[:, 0]]]
    parts, places = [], []
    for k in range(piece.max() + 1):
        mine = _one([_only(p, t == k) for p, t in ((post, tri_piece[1]), (wire, tri_piece[0])) if (t == k).any()])
        place = np.round((mine.pos.min(axis=0) + mine.pos.max(axis=0)) / 2, 2)
        parts.append(replace(mine, pos=mine.pos - place))
        places.append(place)

    used = np.unique(bays)
    new = np.full(len(at), -1)
    new[used] = np.arange(len(used))
    made = Fences(at[used], np.array([loose._normal(height, p) for p in at[used]]), kinds[used], new[bays], piece, holds[used], parts, np.array(places))
    return made, _only(post, tri_piece[1] < 0), _only(wire, tri_piece[0] < 0)


def _one(parts: Sequence[formats.Part]) -> formats.Part | None:
    parts = [p for p in parts if p is not None and len(p.tri)]
    if not parts:
        return None
    n = np.cumsum([0] + [len(p.pos) for p in parts])
    return formats.Part(parts[0].material, *(np.concatenate([getattr(p, k) for p in parts]) for k in ("pos", "nrm", "uv")),
                        np.concatenate([p.tri + k for p, k in zip(parts, n)]))


def _only(part: formats.Part, which: np.ndarray) -> formats.Part | None:
    if not which.any():
        return None
    used, tri = np.unique(part.tri[which], return_inverse=True)
    return replace(part, pos=part.pos[used], nrm=part.nrm[used], uv=part.uv[used], tri=tri.reshape(-1, 3))


def _hanging(part: formats.Part) -> np.ndarray:
    """Which thing each corner is of: those that triangles join, and those at one place."""
    _, place = np.unique(np.round(part.pos, 3), axis=0, return_inverse=True)
    t = place.ravel()[part.tri]
    n = int(place.max()) + 1
    a, b = t[:, [0, 1]].ravel(), t[:, [1, 2]].ravel()
    _, of = connected_components(sparse.coo_matrix((np.ones(len(a), bool), (a, b)), (n, n)), directed=False)
    return of[place.ravel()]


def _uprights(post: formats.Part, of: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where each thing meets the ground if it's a post, which kind it's of, or STAYS_UP, and whether it's flat."""
    n = int(of.max()) + 1
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, of, post.pos)
    np.maximum.at(hi, of, post.pos)
    foot = post.pos[:, 2] < lo[of, 2] + 0.01
    count = np.bincount(of[foot], minlength=n)
    at = np.column_stack([np.bincount(of[foot], post.pos[foot, k], n) / np.maximum(count, 1) for k in range(2)] + [lo[:, 2] + fences.SINK_M])
    kinds = np.full(n, STAYS_UP)
    for k, (top, radius) in enumerate(TALL):
        kinds[(np.abs(hi[:, 2] - lo[:, 2] - fences.SINK_M - top) < 0.01) & ((hi - lo)[:, :2] < 2 * radius + 0.005).all(axis=1)
              & ((hi - lo)[:, :2] > radius).all(axis=1)] = k
    return at, kinds, hi[:, 2] - lo[:, 2] < 0.01


def _in_line(bays: np.ndarray) -> np.ndarray:
    """The bays one after the other along each fence, from one of its ends."""
    at: dict[int, list[int]] = {}
    for b, ends in enumerate(bays.tolist()):
        for p in ends:
            at.setdefault(p, []).append(b)
    out, seen = [], np.zeros(len(bays), bool)
    for start in [p for p, its in at.items() if len(its) == 1] + list(at):
        p = start
        while (b := next((b for b in at[p] if not seen[b]), None)) is not None:
            seen[b] = True
            out.append(b)
            p = int(bays[b].sum()) - p
    return np.array(out)


def _numbered(bays: np.ndarray) -> np.ndarray:
    """Which piece each of the bays is in, given one after the other."""
    joined = (bays[1:, :, None] == bays[:-1, None, :]).any(axis=(1, 2))
    fence = np.r_[0, np.cumsum(~joined)]
    first = np.flatnonzero(np.r_[True, ~joined])
    return np.unique(np.column_stack([fence, (np.arange(len(bays)) - first[fence]) // BAYS]), axis=0, return_inverse=True)[1].ravel()


def shapes() -> dict[str, formats.Part]:
    """What the script stands in a piece's place: each kind of post about where it meets the ground, and a metre of wire straight up."""
    out = {}
    foot = np.zeros((1, 2)), np.zeros(1)
    out["timber"] = _one([formats.Part("", *g) for g in fences._uprights(*foot, *TALL[0], 5, "timber", True)])
    out["picket"] = _one([formats.Part("", *g) for g in fences._uprights(*foot, *TALL[1], 3, "picket", False)])
    out[WIRE] = formats.Part("", *fences._with_uv(power._prisms([0, 0, 0], [0, 0, 1], np.array([fences.WIRE_R]), 3), WIRE))
    return out


def objects(made: Fences, piece: Callable[[int], str], shape: Callable[[str], str]) -> list[dict]:
    """The level's objects: a fence's pieces, and one of each of the `shapes` out of sight. `piece` and `shape`: their files."""
    def put(name: str, at, path: str) -> dict:
        return {"class": "TSStatic", "name": name, "position": formats.rounded(at), "rotationMatrix": formats.turned(0), "scale": [1, 1, 1],
                "shapeName": path, "collisionType": "None", "decalType": "None", "dynamic": True, "useInstanceRenderData": True}

    waiting = made.posts[0] - [0, 0, DOWN_M]
    return [put(f"{GROUP}_{k}", at, piece(k)) for k, at in enumerate(made.at)] + [put(f"{GROUP}_{name}", waiting, shape(name)) for name in (*KINDS, WIRE)]


def listed(made: Fences, shape: Callable[[str], str]) -> dict:
    """What the script is told of them (`loose.listed`)."""
    return {"shapes": [shape(name) for name in KINDS], "wire": shape(WIRE), "wires": list(fences.WIRES_M),
            "tall": [top for top, _ in TALL], "pieces": len(made.at),
            "posts": [[*formats.rounded(p), *formats.rounded(n), int(k), int(h)] for p, n, k, h in zip(made.posts, made.normals, made.kinds, made.holds)],
            "bays": np.column_stack([made.bays, made.piece]).tolist()}
