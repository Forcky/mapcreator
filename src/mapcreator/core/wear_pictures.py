"""The pictures the wear on a road is laid with (`core.road_wear`), all on one see-through sheet: wheel tracks, sealed
cracks, skid marks, patches and filled holes. All drawn by the code below.

A picture is a box of the sheet's pixels: left, top, width, height. Along the road is down the sheet. How strongly each
covers the road is our estimate.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d

SIZE_PX = 1024
_GAP = 16  # clear pixels between two pictures, or the sheet's small sizes would blend them
TRACK_M = 0.78  # a wheel track from its lane's middle: a car's track is about 1.5 to 1.6 m
STRIP_M = 2.6  # the width of the strip that holds both
STRIP_ENDS = 0.05  # of its length at each end stays as it is at 0 and at 1, for the small sizes
STRIP = (8, 0, 128, 1024)  # down it, from no wear to the most
CRACKS = tuple((8 + 144 + k * 96, 0, 80, 1024) for k in range(4))  # 1 cm a pixel; each joins itself
SKIDS = tuple((8 + 144 + 4 * 96 + k * 144, 8, 128, 496) for k in range(2))  # from where the wheels lock to where they stop
_SQUARE = 128
_SPOTS = [(8 + 144 + 4 * 96 + i * 144, 520 + j * 144) for j in range(3) for i in range(3)] + [
    (8 + 144 + 4 * 96 + 2 * 144, 8 + j * 144) for j in range(3)]
PATCHES = tuple((x, y, _SQUARE, _SQUARE) for x, y in _SPOTS[:8])
HOLES = tuple((x, y, _SQUARE, _SQUARE) for x, y in _SPOTS[8:])
BORDER_PX, BORDER_M = 24, 0.16  # a patch's edge, which keeps its width whatever the patch's size
CRACK_M = 0.8  # the width of a crack's picture on the road
CRACK_REPEAT_M = 10.24  # and its length
SKID_W_M = 1.9
DARK, SEAL, PALE = (34.0, 34.0, 37.0), (16.0, 16.0, 18.0), (150.0, 148.0, 142.0)


def _wander(n: int, longest: float, power: float, rng: np.random.Generator) -> np.ndarray:
    """A line that wanders about 0, its standard deviation 1, and ends where it starts: `longest` waves of it at most."""
    f = np.fft.rfftfreq(n) * n
    gain = np.where(f >= 1, np.maximum(f, longest) ** -power, 0.0)
    line = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * gain, n)
    return line / line.std()


def _strip_picture() -> np.ndarray:
    _, _, w, h = STRIP
    x = np.linspace(-STRIP_M / 2, STRIP_M / 2, w)
    paths = np.exp(-(np.abs(np.abs(x) - TRACK_M) / 0.27) ** 2.6)
    drips = 0.30 * np.exp(-(np.abs(x) / 0.24) ** 2)
    streaks = gaussian_filter1d(np.random.default_rng(601).normal(size=w), 1.6)
    across = np.clip((paths + drips) * (1 + 0.10 * streaks / streaks.std()), 0, 1)
    down = np.interp((np.arange(h) + 0.5) / h, [STRIP_ENDS, 1 - STRIP_ENDS], [0, 1])
    return down[:, None] * across * 0.44


def _crack_picture(k: int) -> np.ndarray:
    _, _, w, h = CRACKS[k]
    rng = np.random.default_rng(611 + k)
    x, y = np.arange(w) + 0.5, np.arange(h)
    # Wide bends with small sharp steps on them, as a crack runs round the stones.
    line = w / 2 + 0.13 * w * _wander(h, 2, 1.6, rng) + 1.1 * _wander(h, 14, 1.0, rng)
    half = 2.5 + 0.6 * _wander(h, 12, 1.0, rng)
    alpha = np.clip(half[:, None] - np.abs(x[None] - line[:, None]) + 0.5, 0, 1)
    for _ in range((0, 1, 2, 3)[k]):  # a branch leaves it, runs beside it and comes back or dies out
        a, n = int(rng.integers(0, h)), int(rng.integers(90, 260))
        at = (a + np.arange(n)) % h
        off = rng.choice((-1, 1)) * (0.22 * w) * np.sin(np.linspace(0, math.pi * rng.uniform(0.55, 1.0), n)) ** 0.7
        side = np.clip(line[at] + off + 0.9 * _wander(n, 5, 1.0, rng), 6, w - 6)
        alpha[at] = np.maximum(alpha[at], np.clip(1.9 - np.abs(x[None] - side[:, None]) + 0.5, 0, 1))
    alpha[:, :3] = alpha[:, -3:] = 0.0
    return alpha * (0.66 + 0.08 * np.clip(_wander(h, 8, 1.0, rng), -2, 2))[y][:, None]


def _skid_picture(k: int) -> np.ndarray:
    _, _, w, h = SKIDS[k]
    rng = np.random.default_rng(621 + k)
    x = np.linspace(-SKID_W_M / 2, SKID_W_M / 2, w)
    t = (np.arange(h) + 0.5) / h
    out = np.zeros((h, w))
    for side, strength in ((-1, 1.0), (1, (0.85, 0.45)[k])):
        middle = side * 0.75 + 0.025 * _wander(h, 2, 1.8, rng)
        ribs = 1 + 0.16 * np.sin((x[None] - middle[:, None]) * 2 * math.pi / 0.055)  # the tread's grooves
        body = np.clip((0.105 - np.abs(x[None] - middle[:, None])) / 0.025, 0, 1)
        along = np.clip(t / 0.35, 0, 1) ** 1.3 * np.clip((1 - t) / 0.03, 0, 1)
        along = along * (0.8 + 0.12 * np.clip(_wander(h, 14, 0.8, rng), -2, 2))
        out = np.maximum(out, body * ribs * along[:, None] * strength)
    return np.clip(out, 0, 1) * 0.58


def _patch_picture(k: int) -> tuple[np.ndarray, np.ndarray]:
    """A square patch's colour and how much of the road it hides. By `PATCH_LOOKS`."""
    fill, seam = PATCH_LOOKS[k]
    n = _SQUARE
    rng = np.random.default_rng(631 + k)
    inset = 4 + 0.6 * np.stack([_wander(n, 3, 1.0, rng) for _ in range(4)])
    at = np.arange(n) + 0.5
    # How far inside the nearest edge each pixel is.
    deep = np.min([at[None] - inset[0][:, None], n - at[None] - inset[1][:, None],
                   at[:, None] - inset[2][None], n - at[:, None] - inset[3][None]], axis=0)
    mottle = gaussian_filter(rng.normal(size=(n, n)), 5)
    inside = np.clip(deep, 0, 1)
    alpha = inside * abs(fill) * (1 + 0.12 * mottle / mottle.std())
    band = inside * np.clip((6.5 - deep) / 2.5, 0, 1) * seam  # 40 mm of seal round it
    out = band + alpha * (1 - band)
    colour = np.array(PALE if fill < 0 else DARK)
    share = (band / np.maximum(out, 1e-6))[..., None]
    return share * np.array(SEAL) + (1 - share) * colour, out


# Each patch's fill (below 0: paler than the road) and its seal.
PATCH_LOOKS = ((0.40, 0.62), (0.30, 0.55), (0.48, 0.0), (0.24, 0.0), (0.36, 0.35), (-0.20, 0.50), (-0.15, 0.0), (0.18, 0.45))


def _hole_picture(k: int) -> np.ndarray:
    n = _SQUARE
    rng = np.random.default_rng(651 + k)
    y, x = np.mgrid[:n, :n] + 0.5 - n / 2
    turn = ((np.arctan2(y, x) / (2 * math.pi)) % 1.0 * 256).astype(int) % 256
    edge = (0.37 + 0.035 * np.clip(_wander(256, 2, 1.2, rng), -2.2, 2.2))[turn] * n
    mottle = gaussian_filter(rng.normal(size=(n, n)), 4)
    return np.clip((edge - np.hypot(x, y)) / 3 + 0.5, 0, 1) * 0.5 * (1 + 0.14 * mottle / mottle.std())


def sheet() -> Image.Image:
    """Every picture on one see-through sheet (RGBA)."""
    alpha = np.zeros((SIZE_PX, SIZE_PX))
    rgb = np.empty((SIZE_PX, SIZE_PX, 3))
    rgb[:] = DARK

    def put(box, a: np.ndarray, colour) -> None:
        # The colour runs on into the gap round it, so no edge blends into another colour at the small sizes.
        x0, y0, w, h = box
        g = _GAP // 2
        rgb[max(y0 - g, 0):y0 + h + g, max(x0 - g, 0):x0 + w + g] = np.median(np.reshape(colour, (-1, 3)), axis=0)
        rgb[y0:y0 + h, x0:x0 + w] = colour
        alpha[y0:y0 + h, x0:x0 + w] = a

    put(STRIP, _strip_picture(), (22.0, 22.0, 25.0))
    for k, box in enumerate(CRACKS):
        put(box, _crack_picture(k), SEAL)
    for k, box in enumerate(SKIDS):
        put(box, _skid_picture(k), SEAL)
    for k, box in enumerate(PATCHES):
        colour, a = _patch_picture(k)
        put(box, a, colour)
    for k, box in enumerate(HOLES):
        put(box, _hole_picture(k), DARK)
    return Image.fromarray(np.dstack([np.round(np.clip(rgb, 0, 255)), np.round(np.clip(alpha, 0, 1) * 255)]
                                     ).astype(np.uint8), "RGBA")
