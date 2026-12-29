"""Pictures as the game itself keeps them: DDS files in the kinds its documentation names (documentation.beamng.com,
"Texture Cooker", read December 2026), each with all its smaller sizes.

The game makes these from a level's PNGs the first time it loads them, and shows a stand-in on everything until it has.
So a level brings them ready made: `x.color.dds` where a material says `x.color.png`.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from mapcreator import cpus

# Each kind of picture by the word before its ending: its DXGI format and the bytes in one 4 x 4 block of it.
KINDS = {"color": (99, 16), "normal": (83, 16), "data": (80, 8)}  # BC7 (sRGB), BC5 and BC4
WEIGHTS = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.float32) / 64  # BC7's sixteen steps
CHUNK = 16_384  # blocks coded at a time, by each processor: a picture of 512 x 512


def dds(sizes: Iterable[Image.Image], kind: str) -> bytes:
    """A picture as a DDS of its `kind` (KINDS), from its sizes, the largest first. Those missing at the small end, all but
    the first where only one is given, are the last one made smaller, down to one pixel."""
    dxgi, block = KINDS[kind]
    levels = [s.convert("L" if kind == "data" else "RGB") for s in sizes]
    while max(levels[-1].size) > 1:
        levels.append(levels[-1].resize([max(1, s // 2) for s in levels[-1].size], Image.Resampling.LANCZOS))
    w, h = levels[0].size
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000  # caps, height, width, pixel format, number of sizes, bytes in the first
    head = struct.pack("<4s7I44x", b"DDS ", 124, flags, h, w, -(-w // 4) * -(-h // 4) * block, 0, len(levels))
    head += struct.pack("<2I4s20x", 32, 0x4, b"DX10") + struct.pack("<I16x", 0x401008)  # a texture with smaller sizes
    code = {"color": _bc7, "normal": _bc5, "data": _bc4}[kind]
    return head + struct.pack("<5I", dxgi, 3, 0, 1, 0) + b"".join(code(np.asarray(s)) for s in levels)


def dxt(sizes: Iterable[np.ndarray], kind: str) -> bytes:
    """A picture with alpha (rows, columns, RGBA) as an older kind of DDS, "DXT3" or "DXT5", from all of its sizes. DXT3's
    alpha is in steps of 17, so it's for what's solid or empty."""
    levels = [np.asarray(a, np.uint8) for a in sizes]
    h, w = levels[0].shape[:2]
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000
    head = struct.pack("<4s7I44x", b"DDS ", 124, flags, h, w, -(-w // 4) * -(-h // 4) * 16, 0, len(levels))
    head += struct.pack("<2I4s20x", 32, 0x4, kind.encode()) + struct.pack("<I16x", 0x401008)
    alpha = {"DXT3": _alpha4_blocks, "DXT5": _bc4_blocks}[kind]
    tiles = [_tiles(a) for a in levels]
    return head + b"".join(np.stack([alpha(t[..., 3]), _bc1_blocks(t[..., :3])], axis=1).tobytes() for t in tiles)


def _alpha4_blocks(t: np.ndarray) -> np.ndarray:
    steps = np.rint(t.astype(np.float32) / 17).astype(np.uint64)
    return np.bitwise_or.reduce(steps << (np.arange(16, dtype=np.uint64) * np.uint64(4)), axis=1).astype("<u8")


def _bc1_blocks(t: np.ndarray) -> np.ndarray:
    """Blocks of colours as two of 5, 6 and 5 bits a channel, and two bits a pixel for which of four steps it's at."""
    x, deep = t.astype(np.float32), np.array([31, 63, 31])
    ends = [np.rint(e.clip(0, 255) * deep / 255).astype(np.uint64) for e in _ends(x)]
    packed = [e[:, 0] << np.uint64(11) | e[:, 1] << np.uint64(5) | e[:, 2] for e in ends]
    turned = packed[0] < packed[1]  # the larger number goes first, which is what says that there are four steps
    first, last = np.where(turned, packed[1], packed[0]), np.where(turned, packed[0], packed[1])
    a, b = (np.where(turned[:, None], ends[1 - k], ends[k]).astype(np.float32) * 255 / deep for k in (0, 1))
    way = b - a
    step = np.rint(np.einsum("nij,nj->ni", x - a[:, None], way) * 3 / np.maximum((way * way).sum(axis=1), 1)[:, None]).clip(0, 3)
    index = np.array([0, 2, 3, 1], np.uint64)[step.astype(np.int64)]
    out = first | last << np.uint64(16)
    for k in range(16):
        out |= index[:, k] << np.uint64(32 + 2 * k)
    return out.astype("<u8")


def _tiles(a: np.ndarray) -> np.ndarray:
    """A picture as its 4 x 4 blocks, (blocks, 16) or (blocks, 16, 3), its edge repeated to fill the last ones."""
    h, w = a.shape[:2]
    a = np.pad(a, ((0, -h % 4), (0, -w % 4)) + ((0, 0),) * (a.ndim - 2), mode="edge")
    rows, cols = a.shape[0] // 4, a.shape[1] // 4
    return a.reshape(rows, 4, cols, 4, *a.shape[2:]).swapaxes(1, 2).reshape(rows * cols, 16, *a.shape[2:])


def _bc4(a: np.ndarray) -> bytes:
    return _bc4_blocks(_tiles(a)).tobytes()


def _bc5(a: np.ndarray) -> bytes:
    """A normal's x and y. The game works out its z."""
    t = _tiles(a)
    return np.stack([_bc4_blocks(t[..., 0]), _bc4_blocks(t[..., 1])], axis=1).tobytes()


def _bc4_blocks(t: np.ndarray) -> np.ndarray:
    """One number a pixel: a block's most and least, and which of the eight steps from one to the other each pixel is at."""
    most, least = t.max(axis=1).astype(np.uint64), t.min(axis=1).astype(np.uint64)
    span = np.maximum(most - least, 1).astype(np.float32)[:, None]
    step = np.rint((most[:, None].astype(np.float32) - t) * 7 / span).astype(np.uint64)
    index = np.where(step == 0, 0, np.where(step == 7, 1, step + 1)).astype(np.uint64)
    out = most | least << np.uint64(8)
    for k in range(16):
        out |= index[:, k] << np.uint64(16 + 3 * k)
    return out.astype("<u8")


def _bc7(a: np.ndarray) -> bytes:
    t = _tiles(a)
    with ThreadPoolExecutor(cpus.count()) as pool:
        return b"".join(b.tobytes() for b in pool.map(_bc7_blocks, (t[k:k + CHUNK] for k in range(0, len(t), CHUNK))))


def _bc7_blocks(t: np.ndarray) -> np.ndarray:
    """Blocks of colours in BC7's mode 6: two colours of 7 bits a channel and one more bit for all, and sixteen steps from one
    to the other. The two are the ends of the block's longest direction, moved once to where they fit its pixels best."""
    x = t.astype(np.float32)
    first = _coded(x, *_ends(x))
    u = WEIGHTS[first[2]]
    v = 1 - u
    uu, uv, vv = (u * u).sum(axis=1), (u * v).sum(axis=1), (v * v).sum(axis=1)
    apart = uu * vv - uv * uv
    fits = (apart > 1e-3)[:, None]
    apart = np.maximum(apart, 1e-3)[:, None]
    to_v, to_u = np.einsum("ni,nij->nj", v, x), np.einsum("ni,nij->nj", u, x)
    second = _coded(x, np.where(fits, (uu[:, None] * to_v - uv[:, None] * to_u) / apart, first[0]),
                    np.where(fits, (vv[:, None] * to_u - uv[:, None] * to_v) / apart, first[1]))
    better = second[3] < first[3]
    a, b, index = (np.where(better[:, None], s, f) for s, f in zip(second[:3], first[:3]))
    # The first pixel's step is stored without its top bit, so it must be one of the lower eight.
    turned = (index[:, 0] > 7)[:, None]
    a, b, index = np.where(turned, b, a), np.where(turned, a, b), np.where(turned, 15 - index, index)
    ends = [((e.astype(np.int64) - 1) // 2).astype(np.uint64) for e in (a, b)]
    low = np.full(len(t), 64 | 127 << 49 | 127 << 56 | 1 << 63, np.uint64)  # mode 6, and solid
    for channel in range(3):
        for end in range(2):
            low |= ends[end][:, channel] << np.uint64(7 + 14 * channel + 7 * end)
    index = index.astype(np.uint64)
    high = np.uint64(1) | index[:, 0] << np.uint64(1)
    for k in range(1, 16):
        high |= index[:, k] << np.uint64(4 * k)
    return np.stack([low, high], axis=1).astype("<u8")


def _ends(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ends of each block's colours, along the direction they differ in most."""
    middle = x.mean(axis=1, keepdims=True)
    off = x - middle
    spread = np.einsum("nij,nik->njk", off, off)
    along = np.take_along_axis(spread, spread.diagonal(axis1=1, axis2=2).argmax(axis=1)[:, None, None], axis=1)[:, 0]
    for _ in range(4):
        along = along / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-6)
        along = np.einsum("njk,nk->nj", spread, along)
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-6)
    at = np.einsum("nij,nj->ni", off, along)
    return middle[:, 0] + at.min(axis=1)[:, None] * along, middle[:, 0] + at.max(axis=1)[:, None] * along


def _coded(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The two end colours as they can be stored (odd numbers), each pixel's step between them, and how far off that is."""
    a, b = (np.rint((e - 1) / 2).clip(0, 127) * 2 + 1 for e in (a, b))
    way = b - a
    index = np.rint(np.einsum("nij,nj->ni", x - a[:, None], way) * 15 / np.maximum((way * way).sum(axis=1), 1)[:, None])
    index = index.clip(0, 15).astype(np.int64)
    short = x - a[:, None] - WEIGHTS[index][..., None] * way[:, None]
    return a, b, index, (short * short).sum(axis=(1, 2))
