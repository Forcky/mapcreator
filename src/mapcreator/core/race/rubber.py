"""The dark band of rubber cars lay along a race track's racing line. Drawn only: the grip is the road's own, and what
a session adds to it is the game's (`data/groove.ini`).

**Where.** Along the layout's own AI line, to CLEAR_M inside the road's edge. That line is worked out from the road
(`core.ai_line`), not measured from the track, so this is an estimate everywhere.

**How dark.** Tyres leave most where they work hardest, so it goes by the grip the line's speeds ask for: braking,
driving and cornering together, against GRIP_FULL. On a straight at a steady speed it's faint. The two values and the
band's width are our choices, set to look like the bands in Baskerville's 2024 aerial photo.

A hillclimb's band stops where its AI line does, rather than joining up with its start.

**How it's drawn.** A strip LIFT_M over the road, under the paint, on a see-through material. Its texture runs
across the band one way and from faint to dark the other, so each row of points picks its darkness by `v`.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from mapcreator.core.race import OVERHEAD_M, Built, Context
from mapcreator.core.scene import Material, Mesh

ITEM = "rubber"
MESH = "RUBBER"
WIDTH_M = 3.6
COLUMNS = 9
STEP_M = 2.0
LIFT_M = 0.010  # `start_line.PAINT_LIFT_M` is 0.015
CLEAR_M = 0.15
FAINT, GRIP_FULL = 0.3, 8.0  # the darkness with no grip asked for, of 1; and the m/s2 that makes it 1
SMOOTH_M = 12.0
ALPHA_MAX = 0.42
COLOUR = (20, 20, 22)
PROPERTIES = {"ksAmbient": 0.35, "ksDiffuse": 0.4, "ksSpecular": 0.06, "ksSpecularEXP": 25.0}
SIZE_PX = 256
ATTRIBUTION_NOTE = ("The dark rubber on the racing line is an estimate: it follows the line the AI cars drive, not "
                    "marks on the real track.")


def strength(speed: np.ndarray, radius: np.ndarray, step: float, closed: bool = True) -> np.ndarray:
    """How dark the band is, FAINT to 1, at points `step` metres apart round a lap (or up a run, if not `closed`), from
    the speed there and the line's radius."""
    change = (np.roll(speed, -1) - np.roll(speed, 1)) / (2 * step) if closed else np.gradient(speed, step)
    grip = np.hypot(speed * change, speed ** 2 / np.maximum(radius, 1.0))
    grip = gaussian_filter1d(grip, SMOOTH_M / step, mode="wrap" if closed else "nearest")
    return FAINT + (1 - FAINT) * np.clip(grip / GRIP_FULL, 0.0, 1.0)


def _stations(xy: np.ndarray, height: np.ndarray, ctx: Context) -> np.ndarray:
    """How far along the route each of the line's points is. Where the lap passes over itself the nearest road can be the
    other one, over or under it: those go by the points on either side."""
    d = np.array([ctx.station(*p)[0] for p in xy])
    good = np.abs(np.array([ctx.at(a)["z"] for a in d]) - height) < OVERHEAD_M
    if good.all() or not good.any():
        return d
    i = np.arange(len(d))
    turn = np.exp(2j * np.pi * d / ctx.length) if ctx.closed else None
    if turn is None:
        return np.interp(i, i[good], d[good])
    whole = np.unwrap(np.angle(turn[good])) * ctx.length / (2 * np.pi)
    return np.interp(i, i[good], whole) % ctx.length


def layout(ctx: Context, lay) -> Built:
    line = ctx.line
    if line is None or len(line.pos) < 3:
        return Built()
    closed = ctx.closed
    lap = line.lap if closed else float(line.length[-1])
    n = max(int(round(lap / STEP_M)), 3)
    u = np.arange(n) * lap / (n if closed else n - 1)

    def lapped(a: np.ndarray) -> np.ndarray:
        return np.interp(u, line.length, a, period=lap if closed else None)

    e, north, _ = ctx.frame.from_ac(np.asarray(line.pos, dtype=float))
    xy = np.column_stack([lapped(e), lapped(north)])
    way = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0) if closed else np.gradient(xy, axis=0)
    left = np.column_stack([-way[:, 1], way[:, 0]]) / np.hypot(*way.T)[:, None]
    dark = strength(lapped(line.extra[:, 0]), lapped(line.extra[:, 4]), u[1], closed)
    # The room to each edge. The route's left is the line's right where the layout is driven the other way.
    room = np.zeros((n, 2))
    height = lapped(line.pos[:, 1]) + ctx.frame.h0
    d = _stations(xy, height, ctx)
    offs, slopes = np.zeros(n), np.zeros((n, 2))
    for i, p in enumerate(xy):
        at = ctx.at(d[i])
        out = np.array([-np.sin(at["heading"]), np.cos(at["heading"])])
        offs[i] = out @ (p - (at["e"], at["n"]))
        sides = (at["half_left"] - offs[i], at["half_right"] + offs[i])
        same = left[i] @ out > 0
        room[i] = sides if same else sides[::-1]
        offs[i], slopes[i] = (offs[i] if same else -offs[i],
                              (at["slope_left"], at["slope_right"])[::1 if same else -1])
    room = np.maximum(room - CLEAR_M, 0.0)
    across = np.clip(np.linspace(WIDTH_M / 2, -WIDTH_M / 2, COLUMNS)[None], -room[:, 1:], room[:, :1])
    points = xy[:, None] + across[..., None] * left[:, None]
    h = np.asarray(ctx.ground(points[..., 0].ravel(), points[..., 1].ravel()), dtype=float)
    # Under a bridge the ground from above is its deck: the road there is as its own cross-section has it.
    off = offs[:, None] + across
    own = np.array([ctx.at(a)["z"] for a in d])[:, None] - np.where(off > 0, slopes[:, :1], slopes[:, 1:]) * np.abs(off)
    h = np.where(h > np.repeat(height, COLUMNS) + OVERHEAD_M, own.ravel(), h)
    uv = np.stack([0.5 - across / WIDTH_M, np.broadcast_to(dark[:, None], across.shape)], axis=-1)
    uv = 0.01 + 0.98 * uv  # the texture repeats: its two ends mustn't blend
    pos = np.array([ctx.frame.to_ac(a, b, z + LIFT_M) for (a, b), z in zip(points.reshape(-1, 2), h)])

    first = np.arange(n)[:, None] * COLUMNS + np.arange(COLUMNS - 1)
    first, after = (first, np.roll(first, -1, axis=0)) if closed else (first[:-1], first[1:])
    tri = np.stack([first, after + 1, first + 1, first, after, after + 1], axis=-1).reshape(-1, 3)
    tri = tri[np.isfinite(h)[tri].all(axis=1)]
    corner = pos[tri]
    up = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])[:, 1]
    tri[up < 0] = tri[up < 0][:, ::-1]
    tri = tri[np.abs(up) > 1e-4]  # columns that meet at the road's edge have nothing between them
    if not len(tri):
        return Built()
    used, tri = np.unique(tri, return_inverse=True)
    normals = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(used), 1))
    mesh = Mesh(MESH, ITEM, pos[used].astype(np.float32), normals, uv.reshape(-1, 2)[used].astype(np.float32),
                tri.reshape(-1, 3), cast_shadows=False)
    return Built([mesh], {ITEM: Material(ITEM, ITEM, kind="alpha_blend", properties=dict(PROPERTIES))},
                 {ITEM: texture()})


def texture(size: int = SIZE_PX, seed: int = 401) -> Image.Image:
    """Across it, the band: nothing at its edges, darkest where the two wheels run, in fine streaks. Down it, from
    nothing to ALPHA_MAX."""
    x = np.linspace(-1.0, 1.0, size)
    band = (1 - np.abs(x) ** 2.5) * (0.72 + 0.28 * np.exp(-((np.abs(x) - 0.42) / 0.2) ** 2))
    streaks = gaussian_filter1d(np.random.default_rng(seed).normal(size=size), 1.5)
    band = np.clip(band * (1 + 0.12 * streaks / streaks.std()), 0.0, 1.0)
    alpha = np.linspace(0.0, 1.0, size)[:, None] * band * ALPHA_MAX * 255
    rgb = np.broadcast_to(np.array(COLOUR, dtype=np.uint8), (size, size, 3))
    return Image.fromarray(np.dstack([rgb, np.round(alpha).astype(np.uint8)]), "RGBA")
