"""Playgrounds beside the road: their soft ground, and swings, slides and rockers on it.

OpenStreetMap maps 22,000 playgrounds in Australia (`leisure=playground`, 14 Dec 2026), 15,000 of them with an outline. In
the middle case that's 223 m2, four in five between 90 and 710. They were drawn as the paddock or lawn round them.

**The ground** (`settled`) is as mapped: sand, bark, rubber or grass. Nine in ten don't say, and of those that do nearly
nine in ten are sand or bark, so the rest are bark. An outline much larger than a playground's soft ground is the whole park
or yard it's in, so only a patch in the middle is drawn; so is one where only a point is mapped.

**What stands on it is made up** (`plan`): the map has where a playground is, not what's in it. Each gets what fits inside it
with room to fall round it, the largest first: two decks with a roof, a bridge, a slide and a ladder, or one deck and a slide;
a pair of swings; spring rockers. A shade sail stands over the first where the map says it's covered. Sizes are makers': a
two-seat swing 4.4 x 2.2 m and 2.6 m high, which wants 29 m2 clear; a slide 3.3 m long from a deck at 1.2 m (Safeplay's tech
sheets SW20S and FS10). The colours go by the place.

The scenery stage plans it, clear of roads, paths, buildings, trees and fences, and the track stage builds it on the ground as
drawn (`build`), none where that's too steep to be a playground's. Near the road it's solid.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
import shapely
from PIL import Image

from mapcreator.core.buildings import split
from mapcreator.core.car_parks import cells
from mapcreator.core.scene import LocalFrame, Material, Mesh

REACH_M = 150.0  # from the road
SOLID_M = 60.0
ROADSIDE_M = 8.0  # its ground keeps this far from the middle of the road
SAND, BARK, RUBBER, GRASS = "sand", "bark", "rubber", "grass"
LEAST_M2 = 30.0
# An outline larger than this is more than the soft ground: where the map doesn't say what it's of, and where it does.
WHOLE_M2, SAID_M2 = 700.0, 2500.0
PATCH_M, POINT_M = (19.0, 13.0), (14.0, 11.0)  # the made-up patch in one, and at a point
SAME_M = 15.0  # a point this near an outline is the same playground
LARGE_M2 = 450.0  # soft ground larger than this has a second lot
STEEP_M = 0.9  # the most the ground may rise under one thing: its posts reach SUNK_M under the middle

UNIT, TOWER, SWINGS, ROCKER, SHADED_UNIT, SHADED_TOWER = range(6)
# What each kind takes up with the room to fall round it, along it and across it.
ROOM_M = {UNIT: (9.6, 5.0), TOWER: (7.4, 4.2), SWINGS: (5.4, 5.6), ROCKER: (2.8, 2.4), SHADED_UNIT: (9.8, 7.0),
          SHADED_TOWER: (7.6, 6.0)}
SHADED = {UNIT: SHADED_UNIT, TOWER: SHADED_TOWER}
STEP_M, SPREAD_M = 0.5, (10.0, 16.0)  # how finely a place is looked for, and how far from the middle at most

POST, PANEL, SLIDE, ROOF, SAIL, STEEL, DARK = range(7)
SCHEMES = (  # posts, panels, slides, roofs, sails
    ((36, 92, 66), (226, 176, 38), (196, 52, 40), (36, 92, 66), (34, 72, 108)),
    ((38, 70, 128), (212, 60, 44), (232, 186, 44), (38, 70, 128), (196, 176, 140)),
    ((92, 96, 100), (122, 168, 58), (44, 122, 170), (122, 168, 58), (56, 110, 72)),
    ((120, 84, 54), (196, 160, 112), (70, 118, 74), (150, 74, 46), (176, 96, 58)),  # timber
)
GREY, BLACK = (150, 154, 156), (46, 48, 50)
KIT, KIT_MESH, COLLIDER_MESH = "playground_kit", "PLAYGROUND", "1WALL_PLAYGROUND"
TILE_PX = 16
LOD_M = 500.0
SIDES = 6
SUNK_M = 0.5  # the posts go this far into the ground

NOTE = ("Where the playgrounds are is OpenStreetMap's. The swings, slides and rockers in them are made up.",)


@dataclass(frozen=True)
class Playground:
    shape: shapely.Geometry  # its outline, or a point
    ground: str = ""  # SAND, BARK, RUBBER or GRASS; "" where the map doesn't say (`settled`)
    covered: bool = False


def _axes(shape: shapely.Geometry) -> tuple[np.ndarray, np.ndarray]:
    """The way the longer side of the box round it runs, the same whichever way it was drawn, and to the left of that."""
    c = shapely.get_coordinates(shapely.minimum_rotated_rectangle(shape))
    a, b = (c[1] - c[0], c[2] - c[1]) if len(c) > 3 else (np.array([1.0, 0.0]), np.zeros(2))
    along = max(a, b, key=lambda v: np.hypot(*v))
    along = along / max(np.hypot(*along), 1e-9) * (1.0 if along @ (1.0, 0.01) >= 0 else -1.0)
    return along, np.array([-along[1], along[0]])


def _box(middle, along, left, length: float, width: float) -> shapely.Polygon:
    return shapely.Polygon([middle + i * length / 2 * along + j * width / 2 * left
                            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _patch(middle, along, size: tuple[float, float]) -> shapely.Polygon:
    """Soft ground with round corners."""
    return _box(middle, along, np.array([-along[1], along[0]]), *size).buffer(-2.0).buffer(2.0)


def settled(found: Iterable[Playground], centre_xy: np.ndarray) -> list[Playground]:
    """The playgrounds near the road, each with the soft ground that's drawn as its shape. None the road runs over."""
    road = shapely.LineString(np.asarray(centre_xy)[:, :2])
    shapely.prepare(road)
    near = [p for p in found if p.shape.dwithin(road, REACH_M) and not p.shape.intersects(road)]
    areas = [replace(p, shape=max(shapely.get_parts(p.shape), key=lambda g: g.area)) for p in near if p.shape.area > 0]
    out: list[Playground] = []
    # The smallest first: of a playground and the one round it, that's the one with the equipment.
    for p in sorted((p for p in areas if p.shape.area >= LEAST_M2), key=lambda p: p.shape.area):
        if any(p.shape.intersects(o.shape) for o in out):
            continue
        shape = shapely.simplify(p.shape, 0.2)
        if p.ground != GRASS and shape.area > (SAID_M2 if p.ground else WHOLE_M2):
            middle = shapely.get_coordinates(shapely.maximum_inscribed_circle(shape, 1.0))[0]
            shape = _patch(middle, _axes(shape)[0], PATCH_M).intersection(shape)
        out.append(replace(p, shape=shape))
    for p in near:
        if p.shape.area == 0 and not any(p.shape.dwithin(o.shape, SAME_M) for o in [*areas, *out]):
            at = p.shape.centroid
            s = road.project(at)
            ends = shapely.get_coordinates([road.interpolate(max(s - 5.0, 0.0)), road.interpolate(s + 5.0)])
            along = (ends[1] - ends[0]) / max(np.hypot(*(ends[1] - ends[0])), 1e-9)
            out.append(replace(p, shape=_patch(np.array([at.x, at.y]), along, POINT_M)))
    kept, verge = [], road.buffer(ROADSIDE_M)
    for p in out:
        parts = [g for g in shapely.get_parts(p.shape.difference(verge)) if g.geom_type == "Polygon"]
        shape = max(parts, key=lambda g: g.area, default=shapely.Polygon())
        if shape.area >= LEAST_M2:
            kept.append(replace(p, shape=shape, ground=p.ground or BARK))
    return kept


def grounds(playgrounds: list[Playground], ground: str) -> list:
    return [p.shape for p in playgrounds if p.ground == ground]


# -- what stands on it -----------------------------------------------------------------------------------------------------

def none() -> np.ndarray:
    return np.zeros((0, 6))


def _fits(p: Playground, kind: int, along, left, middle, towards, blocked, taken: list
          ) -> tuple[np.ndarray, shapely.Polygon] | None:
    """Where in it the middle of one of that `kind` goes, the way it lies, and the room it takes: as far `towards` one corner
    as it can, so there's room for the rest, but in a large one not far from its middle."""
    reach = np.clip(np.sqrt(p.shape.area) / 2, *SPREAD_M)
    grid = np.arange(-np.floor(reach), np.floor(reach) + 1, STEP_M)
    spots = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2) @ np.array([along, left])
    spots = spots[np.hypot(*spots.T) <= reach]
    spots = middle + spots[np.argsort(-(spots @ towards), kind="stable")]
    length, width = ROOM_M[kind]
    best = None
    for way, side in ((along, left), (left, -along)):
        corner = np.array([i * length / 2 * way + j * width / 2 * side for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        rooms = shapely.polygons(spots[:, None] + corner[None])
        ok = np.flatnonzero(shapely.covers(p.shape, rooms))
        ok = ok[~shapely.intersects(shapely.union_all([blocked, *taken]), rooms[ok])]
        if len(ok) and (best is None or ok[0] < best[0]):
            best = (ok[0], way, rooms[ok[0]])
    return None if best is None else (np.array([*spots[best[0]], *best[1]]), best[2])


def plan(playgrounds: list[Playground], blocked: shapely.Geometry | None = None) -> np.ndarray:
    """What stands in the playgrounds (`settled`), clear of `blocked`: a row each of its kind, its middle (e, n), the way it
    lies (e, n), and its colours (into SCHEMES)."""
    blocked = shapely.Polygon() if blocked is None else blocked
    shapely.prepare(blocked)
    out = []
    for p in playgrounds:
        shapely.prepare(p.shape)
        along, left = _axes(p.shape)
        middle = shapely.get_coordinates(p.shape.centroid)[0]
        draw = zlib.crc32(f"{middle[0]:.0f},{middle[1]:.0f}".encode())
        near = shapely.intersection(blocked, shapely.box(*p.shape.bounds))
        lots = [((UNIT, TOWER), (SWINGS,), (ROCKER,), (ROCKER,))]
        if p.shape.area > LARGE_M2:
            lots.append(((TOWER,), (SWINGS,), (ROCKER,)))
        # The first in one corner, the next in the one across from it, then the other two.
        x, y = (1.0 if draw >> 8 & 1 else -1.0) * along, (0.7 if draw >> 9 & 1 else -0.7) * left
        corners = (x + y, -x - y, x - y, y - x)
        taken: list = []
        for lot, kinds in enumerate(lots):
            for choice in kinds:
                if p.covered and not lot:
                    choice = [k for c in choice for k in ((SHADED[c], c) if c in SHADED else (c,))]
                for kind in choice:
                    if (at := _fits(p, kind, along, left, middle, corners[len(taken) % 4], near, taken)) is not None:
                        turn = -1.0 if (draw >> (4 + len(taken))) & 1 else 1.0
                        out.append([kind, *at[0][:2], *(turn * at[0][2:]), draw % len(SCHEMES)])
                        taken.append(at[1])
                        break
    return np.array(out, float).reshape(-1, 6)


def save(path, planned: np.ndarray) -> None:
    np.savez_compressed(path, planned=planned)


def load(path) -> np.ndarray:
    with np.load(path) as p:
        return p["planned"]


# -- the models: x along, y to the left, z up from the ground --------------------------------------------------------------

class _Model:
    """Vertices, normals, which colour each has (POST to DARK) and triangles; and the boxes a car hits."""

    def __init__(self) -> None:
        self.pos, self.nrm, self.role, self.tri, self.solid = [], [], [], [], []
        self.n = 0

    def _add(self, pos, nrm, role: int, tri) -> None:
        self.pos.append(np.asarray(pos, float))
        self.nrm.append(np.asarray(nrm, float))
        self.role.append(np.full(len(pos), role))
        self.tri.append(np.asarray(tri) + self.n)
        self.n += len(pos)

    def face(self, role: int, *corners) -> None:
        """A flat one, seen from the side it goes round anticlockwise."""
        c = np.array(corners, float)
        n = np.cross(c[1] - c[0], c[2] - c[0])
        self._add(c, np.tile(n / np.linalg.norm(n), (len(c), 1)), role, [[0, k, k + 1] for k in range(1, len(c) - 1)])

    def both(self, role: int, *corners) -> None:
        self.face(role, *corners)
        self.face(role, *corners[::-1])

    def tube(self, role: int, a, b, r: float) -> None:
        a, b = np.array(a, float), np.array(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        x = np.cross(d, (1.0, 0.0, 0.0) if abs(d[2]) > 0.9 else (0.0, 0.0, 1.0))
        x /= np.linalg.norm(x)
        turn = np.arange(SIDES) * 2 * np.pi / SIDES
        out = np.cos(turn)[:, None] * x + np.sin(turn)[:, None] * np.cross(d, x)
        k = np.arange(SIDES)
        j = (k + 1) % SIDES
        self._add(np.concatenate([a + r * out, b + r * out]), np.tile(out, (2, 1)), role,
                  np.concatenate([np.column_stack([k, j, j + SIDES]), np.column_stack([k, j + SIDES, k + SIDES])]))

    def slab(self, role: int, top, thick: float) -> None:
        """A board: its `top`'s four corners, anticlockwise from above, and how thick."""
        t = np.array(top, float)
        u = t - (0.0, 0.0, thick)
        self.face(role, *t)
        self.face(role, *u[::-1])
        for k in range(4):
            self.face(role, u[k], u[(k + 1) % 4], t[(k + 1) % 4], t[k])

    def block(self, role: int, x0, y0, z0, x1, y1, z1) -> None:
        self.slab(role, [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], z1 - z0)

    def post(self, role: int, x: float, y: float, top: float, r: float) -> None:
        self.tube(role, (x, y, -SUNK_M), (x, y, top), r)


def _deck(m: _Model, x: float, high: float, roof: bool, open_ends: tuple[bool, bool]) -> None:
    """A 1.2 m square deck from `x` on, with panels at its sides, and at its ends where they aren't `open_ends`."""
    h, r = 0.6, 0.055
    top = 2.7 if roof else high + 0.95
    for px in (x, x + 1.2):
        for py in (-h, h):
            m.post(POST, px, py, top, r)
    m.block(DARK, x, -h, high - 0.06, x + 1.2, h, high)
    low, up = high + 0.1, high + 0.8
    for y in (-h, h):
        m.block(PANEL, x + r, y - 0.02, low, x + 1.2 - r, y + 0.02, up)
    for px, is_open in zip((x, x + 1.2), open_ends):
        if not is_open:
            m.block(PANEL, px - 0.02, -h + r, low, px + 0.02, h - r, up)
    if roof:
        q = [(x - 0.2, -0.8, top), (x + 1.4, -0.8, top), (x + 1.4, 0.8, top), (x - 0.2, 0.8, top)]
        for k in range(4):
            m.both(ROOF, q[k], q[(k + 1) % 4], (x + 0.6, 0.0, 3.2))
    m.solid.append((x, -h, x + 1.2, h, high + 0.8))


def _slide(m: _Model, x: float, high: float) -> None:
    """Down from a deck's end at `x` to a level run-out."""
    w, far, end = 0.25, x + 1.5 * high, x + 1.5 * high + 0.5
    for x0, z0, x1, z1 in ((x, high, far, 0.32), (far, 0.32, end, 0.28)):
        m.slab(SLIDE, [(x0, -w, z0), (x1, -w, z1), (x1, w, z1), (x0, w, z0)], 0.05)
        for y in (-w, w):
            m.slab(SLIDE, [(x0, y - 0.03, z0 + 0.16), (x1, y - 0.03, z1 + 0.16), (x1, y + 0.03, z1 + 0.16),
                           (x0, y + 0.03, z0 + 0.16)], 0.2)
    for y in (-w, w):
        m.post(STEEL, far, y, 0.3, 0.03)


def _ladder(m: _Model, x: float, high: float) -> None:
    """Up to a deck's end at `x`, its handrails a little higher."""
    foot = x - 0.45 * high - 0.1
    for y in (-0.3, 0.3):
        m.tube(POST, (foot, y, -0.2), (x, y, high + 0.75), 0.03)
    for k in range(1, int(high / 0.28) + 1):
        z = 0.28 * k
        at = foot + (z + 0.2) / (high + 0.95) * (x - foot)
        m.block(DARK, at - 0.06, -0.3, z - 0.04, at + 0.06, 0.3, z)


def _tower(m: _Model, x: float) -> None:
    _deck(m, x, 1.2, True, (True, True))
    _slide(m, x + 1.2, 1.2)
    # A wall to climb, leaning on its side.
    m.slab(PANEL, [(x + 0.15, -1.35, 0.0), (x + 1.05, -1.35, 0.0), (x + 1.05, -0.62, 1.2), (x + 0.15, -0.62, 1.2)], 0.05)


def _unit_parts(m: _Model) -> None:
    _tower(m, 0.05)
    _deck(m, -2.55, 0.9, False, (True, True))
    _ladder(m, -2.55, 0.9)
    m.slab(DARK, [(-1.35, -0.45, 0.9), (0.05, -0.45, 1.2), (0.05, 0.45, 1.2), (-1.35, 0.45, 0.9)], 0.05)
    for y in (-0.5, 0.5):
        for up in (0.4, 0.8):
            m.tube(POST, (-1.35, y, 0.9 + up), (0.05, y, 1.2 + up), 0.02)


def _tower_parts(m: _Model) -> None:
    _tower(m, -1.2)
    _ladder(m, -1.2, 1.2)


def _swing_parts(m: _Model) -> None:
    for x, foot in ((-1.85, -2.2), (1.85, 2.2)):
        for y in (-1.1, 1.1):
            m.tube(POST, (foot, 1.2 * y, -0.22), (x, 0.0, 2.4), 0.045)
        m.solid.append((min(x, foot), -1.1, max(x, foot), 1.1, 2.0))
    m.tube(POST, (-1.95, 0.0, 2.4), (1.95, 0.0, 2.4), 0.05)
    for x in (-0.8, 0.8):
        for side in (-0.22, 0.22):
            m.tube(STEEL, (x + side, 0.0, 0.45), (x + side, 0.0, 2.38), 0.012)
        m.block(DARK, x - 0.24, -0.09, 0.42, x + 0.24, 0.09, 0.46)


def _rocker_parts(m: _Model) -> None:
    m.tube(DARK, (0.0, 0.0, -0.1), (0.0, 0.0, 0.42), 0.09)
    m.block(PANEL, -0.42, -0.1, 0.4, 0.3, 0.1, 0.62)
    m.slab(PANEL, [(0.18, -0.08, 0.98), (0.52, -0.08, 0.9), (0.52, 0.08, 0.9), (0.18, 0.08, 0.98)], 0.36)
    m.block(DARK, -0.36, -0.15, 0.62, 0.02, 0.15, 0.66)
    m.tube(STEEL, (0.16, -0.24, 0.84), (0.16, 0.24, 0.84), 0.018)


def _sail(m: _Model, length: float, width: float) -> None:
    """A shade sail on four posts, two of them higher, its edges drawn in."""
    x, y = length / 2, width / 2
    corners = {(-1, -1): 4.6, (1, -1): 3.7, (1, 1): 4.6, (-1, 1): 3.7}
    for (i, j), top in corners.items():
        m.post(POST, i * x, j * y, top + 0.1, 0.07)
        m.solid.append((i * x - 0.07, j * y - 0.07, i * x + 0.07, j * y + 0.07, top))
    n = 6
    u, v = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(-1, 1, n + 1))
    p = np.stack([x * u * (1 - 0.12 * (1 - v**2) * u**2), y * v * (1 - 0.12 * (1 - u**2) * v**2), 4.15 + 0.45 * u * v], axis=-1)
    for a in range(n):
        for b in range(n):
            m.both(SAIL, p[a, b], p[a, b + 1], p[a + 1, b + 1], p[a + 1, b])


@cache
def model(kind: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One of that kind: its vertices, normals, colours (POST to DARK), triangles, and the boxes a car hits (x0, y0, x1, y1,
    how high)."""
    m = _Model()
    {UNIT: _unit_parts, SHADED_UNIT: _unit_parts, TOWER: _tower_parts, SHADED_TOWER: _tower_parts, SWINGS: _swing_parts,
     ROCKER: _rocker_parts}[kind](m)
    if kind in SHADED.values():
        _sail(m, ROOM_M[kind][0] - 0.4, ROOM_M[kind][1] - 0.4)
    return (np.concatenate(m.pos), np.concatenate(m.nrm), np.concatenate(m.role), np.concatenate(m.tri),
            np.array(m.solid, float).reshape(-1, 5))


def _placed(one: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    (e, n), (ax, ay) = one[1:3], one[3:5]
    return e + ax * x - ay * y, n + ay * x + ax * y


def build(planned: np.ndarray, centre_xy: np.ndarray, frame: LocalFrame, ground: Callable) -> tuple[list[Mesh], dict]:
    """What's planned on the ground as drawn (`ground(e, n)`: its height, NaN off it), and the colliders of what's near the
    road."""
    rows, heights = [], []
    for one in planned:
        length, width = ROOM_M[int(one[0])]
        x, y = np.array([(0, 0), (-1, -1), (1, -1), (1, 1), (-1, 1)]).T * 0.4 * np.array([[length], [width]])
        h = np.asarray(ground(*_placed(one, x, y)), float)
        if np.isfinite(h).all() and np.ptp(h) <= STEEP_M:
            downhill = -1.0 if h[2] + h[3] > h[1] + h[4] else 1.0  # so a slide doesn't end in the bank
            rows.append(one * (1.0, 1.0, 1.0, downhill, downhill, 1.0))
            heights.append(h.mean())
    kinds = [int(r[0]) for r in rows]
    stats = {"swings": kinds.count(SWINGS), "climbing_frames": len(kinds) - kinds.count(SWINGS) - kinds.count(ROCKER),
             "rockers": kinds.count(ROCKER), "shade_sails": sum(k in SHADED.values() for k in kinds),
             "too_steep": len(planned) - len(rows)}
    if not rows:
        return [], stats
    road = shapely.LineString(np.asarray(centre_xy, float)[:, :2])
    out, solids = [], []
    for name, here in cells(np.array(rows)[:, 1:3], frame):
        parts, boxes = [], []
        for k in here:
            one, h = rows[k], heights[k]
            pos, nrm, role, tri, solid = model(int(one[0]))
            turned = one[3] * nrm[:, 0] - one[4] * nrm[:, 1], one[4] * nrm[:, 0] + one[3] * nrm[:, 1]
            uv = np.column_stack([(role + 0.5) / 8, np.full(len(role), (one[5] + 0.5) / 4)])
            parts.append((frame.to_ac(*_placed(one, pos[:, 0], pos[:, 1]), h + pos[:, 2]),
                          np.column_stack([turned[0], nrm[:, 2], -turned[1]]), uv, tri))
            if road.dwithin(shapely.Point(one[1:3]), SOLID_M):
                boxes += [_collider(one, h, b, frame) for b in solid]
        out.append(_joined(f"{KIT_MESH}_{name}", KIT, parts, lod_out_m=LOD_M))
        if boxes:
            solids.append(_joined(f"{COLLIDER_MESH}_{name}", "walls", boxes, renderable=False))
    stats["solid"] = sum(len(m.triangles) for m in solids) // 8
    return split([*out, *solids]), stats


def _collider(one: np.ndarray, h: float, box: np.ndarray, frame: LocalFrame) -> tuple:
    """The four sides of a box."""
    x0, y0, x1, y1, high = box
    m = _Model()
    q = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for k in range(4):
        (ax, ay), (bx, by) = q[k], q[(k + 1) % 4]
        m.face(POST, (ax, ay, -SUNK_M), (bx, by, -SUNK_M), (bx, by, high), (ax, ay, high))
    pos, nrm = np.concatenate(m.pos), np.concatenate(m.nrm)
    turned = one[3] * nrm[:, 0] - one[4] * nrm[:, 1], one[4] * nrm[:, 0] + one[3] * nrm[:, 1]
    return (frame.to_ac(*_placed(one, pos[:, 0], pos[:, 1]), h + pos[:, 2]),
            np.column_stack([turned[0], nrm[:, 2], -turned[1]]), np.zeros((len(pos), 2)), np.concatenate(m.tri))


def _joined(name: str, material: str, parts: list[tuple], **how) -> Mesh:
    start = np.cumsum([0, *(len(p[0]) for p in parts[:-1])])
    pos, nrm, uv = (np.concatenate([p[k] for p in parts]) for k in range(3))
    return Mesh(name, material, pos, nrm, uv, np.concatenate([p[3] + s for p, s in zip(parts, start)]), **how)


def texture() -> Image.Image:
    """The colours: a column for each part, a row for each of SCHEMES."""
    img = np.zeros((4 * TILE_PX, 8 * TILE_PX, 3), np.uint8)
    for row, scheme in enumerate(SCHEMES):
        for col, colour in enumerate((*scheme, GREY, BLACK, BLACK)):
            img[row * TILE_PX:(row + 1) * TILE_PX, col * TILE_PX:(col + 1) * TILE_PX] = colour
    return Image.fromarray(img)


def materials() -> dict[str, tuple[Material, Image.Image]]:
    painted = {"ksAmbient": 0.4, "ksDiffuse": 0.48, "ksSpecular": 0.12, "ksSpecularEXP": 25.0}
    return {KIT: (Material(KIT, KIT, properties=painted), texture())}
