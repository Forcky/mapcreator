"""Pictures of a tree from all round, for where it's so far off that the game draws one of them instead.

The game can take them itself, the first time it loads a shape. Then the empty part of some is drawn solid until the level is
loaded again, as dark squares on the far hills, and at the size it takes they lose a pine's needles. So they're drawn here,
without a graphics card: each surface is covered in points closer together than the picture's own dots, and the nearest point in
each dot is what's seen. How the game reads them was measured in it, on a shape with an arm of its own colour to each side."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from mapcreator.core import sprites
from mapcreator.core.beamng import dds, formats

FINE = 2  # a picture is drawn this many times its size, and made smaller
COVER = 2.2  # points for each dot of that, by the surface's own area
CUT = 128  # a leaf's edge, as `sprites.SOLID_ALPHA`
STEPS, PX, ACROSS = 16, 128, 4  # how many sides a tree is seen from, the dots along each picture, and how many are in a row

ENDINGS = (".imposter.dds", ".imposter_normals.dds", ".asset.json")  # of the files beside a shape's own


@dataclass(frozen=True)
class Points:
    """A tree as points on its surfaces."""
    pos: np.ndarray
    nrm: np.ndarray
    rgb: np.ndarray  # 0 to 255


def _spread(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`n[i]` places in each triangle i, spread evenly: which triangle, and the weights of its three corners."""
    which = np.repeat(np.arange(len(n)), n)
    k = np.arange(len(which)) - np.repeat(np.cumsum(n) - n, n) + 0.5
    # The plane's own golden ratio: any number of these leaves no bare patch. Each triangle starts elsewhere in it.
    u, v = ((k * g + which * h) % 1 for g, h in ((0.7548776662, 0.6180339887), (0.5698402910, 0.4142135624)))
    over = u + v > 1
    u, v = np.where(over, 1 - u, u), np.where(over, 1 - v, v)
    return which, np.column_stack([1 - u - v, u, v])


def points(parts: Sequence[formats.Part], pictures: Mapping[str, Image.Image], dot_m: float) -> Points:
    """The surfaces of `parts` as points about `dot_m` apart, in the colours of their `pictures` (by material), without what's
    cut out of a leaf."""
    out = []
    for p in parts:
        corners = p.pos[p.tri]
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
        which, w = _spread(np.ceil(area * COVER / dot_m**2).astype(int))
        picture = np.asarray(pictures[p.material].convert("RGBA"))
        high, wide = picture.shape[:2]
        uv = np.einsum("ij,ijk->ik", w, p.uv[p.tri][which])
        seen = picture[(uv[:, 1] * high).astype(int) % high, (uv[:, 0] * wide).astype(int) % wide]
        solid = seen[:, 3] >= CUT
        which, w = which[solid], w[solid]
        nrm = np.einsum("ij,ijk->ik", w, p.nrm[p.tri][which])
        out.append((np.einsum("ij,ijk->ik", w, corners[which]), nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9), seen[solid, :3]))
    return Points(*(np.concatenate(x).astype(np.float32) for x in zip(*out)))


def view(tree: Points, towards: float, middle: np.ndarray, half_m: float, px: int) -> tuple[np.ndarray, np.ndarray]:
    """What's seen of a tree by someone who looks level in the direction `towards` (radians, counter-clockwise from +x): its
    colours, 0 to 255 with how much of each dot it fills, and its normals (right, up and towards the eye, -1 to 1). The picture
    is `px` dots a side, `half_m` each way from `middle`."""
    ahead = np.array([np.cos(towards), np.sin(towards), 0], np.float32)
    axes = np.array([[ahead[1], -ahead[0], 0], [0, 0, 1], -ahead], np.float32)  # right, up, towards the eye
    at = (tree.pos - np.asarray(middle, np.float32)) @ axes.T
    n = px * FINE
    col, row = (np.floor((v / half_m + 1) / 2 * n).astype(np.int64) for v in (at[:, 0], -at[:, 1]))
    inside = np.flatnonzero((col >= 0) & (col < n) & (row >= 0) & (row < n))
    near = at[inside, 2]
    near = ((near - near.min(initial=0)) / max(float(np.ptp(near)) if len(near) else 0, 1e-6) * 0xFFFFFF).astype(np.uint64)
    top = np.zeros(n * n, np.uint64)
    np.maximum.at(top, row[inside] * n + col[inside], (near << np.uint64(32)) | (inside.astype(np.uint64) + np.uint64(1)))
    which = (top & np.uint64(0xFFFFFFFF)).astype(np.int64).reshape(n, n)
    solid = which > 0
    nrm = tree.nrm[which - 1] @ axes.T
    nrm *= np.where(nrm[..., 2:] < 0, -1, 1)  # a leaf is lit on the side that's seen
    dots = np.concatenate([tree.rgb[which - 1], nrm], axis=-1) * solid[..., None]

    def small(a: np.ndarray) -> np.ndarray:
        return a.reshape(px, FINE, px, FINE, -1).mean(axis=(1, 3))
    filled = small(solid[..., None].astype(np.float32))
    dots = small(dots) / np.maximum(filled, 1e-6)
    return np.concatenate([dots[..., :3], filled * 255], axis=-1), dots[..., 3:]


def sizes(dots: np.ndarray) -> list[np.ndarray]:
    """Colours or normals and whether each dot is solid (0 or 1, the last of the four), and the same at half the size, and so
    on down to two dots. Each has as much of it solid as the first: made smaller alone, a pine's needles and a gum's thin crown
    are nowhere half solid, and only the trunk is left."""
    out, filled = [dots], dots.copy()
    filled[..., :3] *= dots[..., 3:]
    share, rng = dots[..., 3].mean(), np.random.default_rng(1)
    while min(filled.shape[:2]) > 2:
        h, w = (s // 2 for s in filled.shape[:2])
        filled = filled.reshape(h, 2, w, 2, 4).mean(axis=(1, 3))
        some = np.where(filled[..., 3] > 0, filled[..., 3] + 1e-3 * rng.random((h, w)), 0)  # of equal ones, some here and there
        least = max(np.sort(some.ravel())[-int(np.ceil(share * some.size))], 1e-6)
        out.append(np.concatenate([filled[..., :3] / np.maximum(filled[..., 3:], 1e-6), (some >= least)[..., None]], axis=-1))
    return out


def drawn(parts: Sequence[formats.Part], pictures: Mapping[str, Image.Image], low: np.ndarray, high: np.ndarray,
          steps: int = STEPS, px: int = PX, across: int = ACROSS) -> tuple[np.ndarray, np.ndarray]:
    """A tree from `steps` sides, each `px` dots a side and `across` in a row, as the game draws it itself: its colours, and its
    normals, both with whether a dot is solid. `low` and `high` are the corners of the box round all of the shape: each picture
    is as wide and as high as that box is from corner to corner, with the box's middle in its own. The first is seen from +x,
    and the next from further round towards +y."""
    half_m = float(np.linalg.norm(high - low)) / 2
    tree = points(parts, pictures, 2 * half_m / px / FINE)
    colour, normal = (np.zeros((-(-steps // across) * px, across * px, 4), np.float32) for _ in range(2))
    for k in range(steps):
        dots, nrm = view(tree, 2 * np.pi * k / steps + np.pi, (low + high) / 2, half_m, px)
        solid = dots[..., 3:] * 2 >= 255
        at = np.s_[k // across * px:(k // across + 1) * px, k % across * px:(k % across + 1) * px]
        colour[at], normal[at] = (np.concatenate([a * solid, solid], axis=-1) for a in (dots[..., :3], nrm))
    return colour, normal


def files(parts: Sequence[formats.Part], pictures: Mapping[str, Image.Image], low: np.ndarray, high: np.ndarray) -> dict[str, bytes]:
    """The files the game looks for beside a shape's own, by their ending: the pictures (`drawn`), and how many there are. It
    draws its own again where these are older than the shape."""
    colour, normal = drawn(parts, pictures, low, high)
    colours = [sprites.solid_fill(Image.fromarray(_bytes(a * (1, 1, 1, 255)))) for a in sizes(colour)]
    # A normal's part to the right is in the alpha and its part upwards in the green; the game works out the rest.
    normals = [np.where(a[..., 3:] > 0, a[..., :3] * 127.5 + 127.5, 128)[..., [2, 1, 2, 0]] * (0, 1, 0, 1) for a in sizes(normal)]
    how = {"detailLevel": 1, "dimension": PX, "equatorSteps": STEPS, "includePoles": False, "polarAngle": 0, "polarSteps": 0, "size": 25}
    return dict(zip(ENDINGS, (dds.dxt(map(np.asarray, colours), "DXT3"), dds.dxt(map(_bytes, normals), "DXT5"),
                              json.dumps({"imposters": [how]}).encode()), strict=True))


def _bytes(a: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)
