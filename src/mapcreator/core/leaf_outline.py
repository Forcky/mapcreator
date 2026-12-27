"""Leaf cards cut to the leaves on them.

A tree's crown is a few hundred square cards, each with a picture of a spray of leaves, and most of each square is clear.
The game still works out every pixel a card covers, clear ones too, and beside a forest road the cards cover the screen 15
times over and more. So each card is cut to the picture's outline, a shape of a few straight sides round everything that
shows. Nothing that's drawn changes: a corner goes only where the picture is empty.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
from PIL import Image
from shapely.geometry import MultiPoint

# A texel with any leaf in it is kept, and in the smaller sizes of the picture the game draws from further off, where a
# leaf's edge spreads, every one that's a quarter leaf: under that nothing is drawn.
ANY_LEAF = 8
SPREAD_LEAF = 64
SPREAD_SIZES = 3  # how many of the smaller sizes: at the last a card is 32 pixels across
SIDES = 6  # 4 triangles a card instead of 2; two more sides would take off only another 2% of it


def _alphas(image: Image.Image) -> list[np.ndarray]:
    """The picture's alpha at full size and each smaller one, made as `textures.to_dds` makes them."""
    levels, cur = [np.asarray(image.convert("RGBA"))[..., 3]], image.convert("RGBA")
    for _ in range(SPREAD_SIZES):
        cur = cur.convert("RGBa").resize((cur.width // 2, cur.height // 2), Image.Resampling.LANCZOS).convert("RGBA")
        levels.append(np.asarray(cur)[..., 3])
    return levels


def _shown(levels: list[np.ndarray], rect: tuple[float, float, float, float]) -> np.ndarray:
    """The corners of every texel that shows within `rect` (u0, v0, u1, v1) of the picture, as shares of the rectangle."""
    u0, v0, u1, v1 = rect
    points = []
    for level, alpha in enumerate(levels):
        h, w = alpha.shape
        row, col = np.nonzero(alpha > (ANY_LEAF if level == 0 else SPREAD_LEAF))
        for dr in (0, 1):
            for dc in (0, 1):
                points.append(np.column_stack([(col + dc) / w, (row + dr) / h]))
        inside = ((col + 1) / w > u0) & (col / w < u1) & ((row + 1) / h > v0) & (row / h < v1)
        points[-4:] = [p[inside] for p in points[-4:]]
    out = (np.concatenate(points) - [u0, v0]) / [u1 - u0, v1 - v0]
    return np.clip(out, 0.0, 1.0)


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def outline(levels: list[np.ndarray], rect: tuple[float, float, float, float], sides: int = SIDES) -> np.ndarray | None:
    """A convex shape of at most `sides` corners round all that shows in `rect`, as shares of it, and nowhere outside it.
    None where there's no such shape smaller than the rectangle itself, or nothing shows."""
    points = _shown(levels, rect)
    if len(points) < 3:
        return None
    hull = MultiPoint(points).convex_hull
    if hull.geom_type != "Polygon":
        return None
    shape = [np.array(p) for p in list(hull.exterior.coords)[:-1]]
    # The side whose loss adds the least goes first: the two beside it run on until they meet.
    while len(shape) > sides:
        best = None
        for i in range(len(shape)):
            a, b, c, d = (shape[(i + k) % len(shape)] for k in (-1, 0, 1, 2))
            u, v = b - a, c - d
            turn = _cross(u, v)
            if abs(turn) < 1e-12:
                continue
            along, back = _cross(c - b, v) / turn, _cross(c - b, u) / turn
            meet = b + along * u
            if along < 0 or back < 0 or (meet < 0).any() or (meet > 1).any():
                continue
            more = abs(_cross(b - meet, c - meet)) / 2
            if best is None or more < best[0]:
                best = (more, i, meet)
        if best is None:
            return None
        _, i, meet = best
        shape[i] = meet
        del shape[(i + 1) % len(shape)]
    x, y = np.array(shape).T
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return np.array(shape) if area < 0.98 else None


@lru_cache(maxsize=8)
def _levels(draw) -> list[np.ndarray]:
    return _alphas(draw())


@lru_cache(maxsize=256)
def _outline(draw, rect: tuple[float, float, float, float]) -> np.ndarray | None:
    return outline(_levels(draw), rect)


def trimmed(geometry, draw):
    """`geometry` (`treefx.Geometry`) with each of its flat square cards cut to the outline of what's on it; `draw` gives
    the picture it wears. A card is four corners of its own, joined by two triangles, with a rectangle of the picture on
    it (top left, top right, bottom right, bottom left); anything else, such as a frond's strip, stays as it is."""
    pos, nrm, uv, tri = geometry.pos, geometry.nrm, geometry.uv, geometry.tri
    uses = np.bincount(tri.ravel(), minlength=len(pos))
    parts, count = [], 0
    keep = np.ones(len(tri), bool)
    for k in range(len(tri) - 1):
        first = int(tri[k:k + 2].min())
        if not keep[k] or set(tri[k:k + 2].ravel().tolist()) != set(range(first, first + 4)):
            continue
        (a, b, c, d), (ta, tb, tc, td) = pos[first:first + 4], uv[first:first + 4]
        if (uses[first:first + 4].sum() != 6 or not np.allclose(a + c, b + d, atol=1e-6)
                or not np.allclose([ta[1], tb[0], tc[1], td[0]], [tb[1], tc[0], td[1], ta[0]], atol=1e-9)):
            continue
        low, high = np.minimum(ta, tc), np.maximum(ta, tc)
        shape = _outline(draw, (*low.tolist(), *high.tolist()))
        if shape is None:
            continue
        at = low + shape * (high - low)
        across, down = ((at - ta) / (tc - ta)).T
        cut = a + across[:, None] * (b - a) + down[:, None] * (d - a)
        fan = np.column_stack([np.zeros(len(at) - 2, int), np.arange(1, len(at) - 1), np.arange(2, len(at))])
        p0, p1, p2 = pos[tri[k]]
        if np.cross(cut[1] - cut[0], cut[2] - cut[0]) @ np.cross(p1 - p0, p2 - p0) < 0:
            fan = fan[:, [0, 2, 1]]  # wound as the card was
        parts.append((cut, np.repeat(nrm[first:first + 1], len(at), axis=0), at, fan + count))
        count += len(at)
        keep[k] = keep[k + 1] = False
    if not parts:
        return geometry
    rest = tri[keep]
    used = np.unique(rest)
    number = np.zeros(len(pos), int)
    number[used] = np.arange(len(used)) + count
    parts.append((pos[used], nrm[used], uv[used], number[rest]))
    return replace(geometry, **{name: np.vstack(column)
                                for name, column in zip(("pos", "nrm", "uv", "tri"), zip(*parts, strict=True), strict=True)})
