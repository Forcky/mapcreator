"""Retaining walls beside the road: where a council maps one holding back the ground above the road, the ground stands
up behind a wall instead of running down to the road as a bank.

**Where they come from** (`providers.councils.retaining_walls`): a line, a greatest height and a material each. The
line's place is good to about a metre, and the height is the wall's tallest, so the ground says the rest.

**Which are drawn** (`plan`, the section stage): on each side, the nearest wall running along the road (within
PARALLEL_DEG of it) no further than REACH_M past its edge, over MIN_RUN_M or more. The rest are other roads', gardens',
or hold up the road itself, where nothing shows from it.

**How the ground meets one** (`Walls.fit`, the mesh stage). The elevation model has no wall in it: a 2 or 5 m grid
smooths one into a bank that runs through it. The road's ribbon has three columns of ground past its verge or footpath
(`core.mesh`), and on a walled stretch the first moves to the wall's foot, level with the verge but for a gentle rise
(FOOT_RISE), and the second to its top, THICK_M behind. The outer one stays where it was, on the elevation model, so the
terrain beyond meets it as before. The top is the ground's own height a little behind the wall (BEHIND_M, past the
smoothing), no more than the wall's recorded height above its foot. Where that leaves less than MIN_M, the ground isn't
above the road there, and no wall is drawn. None is drawn on a bridge, in a tunnel, across a side road's mouth, or where
the ground is held short for something else beside the road.

**What is drawn** (`Walls.meshes`): the wall's face, top and ends (`RETAINING_<side><k>`), from below its foot to LIP_M
over the ground behind, in the look of its material (LOOKS), and an invisible collider on its face
(`1WALL_RETAINING_<side><k>`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.ndimage import uniform_filter1d

from mapcreator.core import crossing_roads, decks, kerbs, mesh
from mapcreator.core.scene import LocalFrame, Mesh

FORMAT_VERSION = 1
REACH_M = 9.0  # past the road's edge: the ribbon's own ground ends at 12 m (`mesh.SKIRT_STEPS_M`)
INSIDE_M = 1.5  # a wall this far inside the verge's or footpath's outer edge stands at it (its place is good to 1 m)
PARALLEL_DEG = 30.0
MIN_RUN_M = 4.0
GAP_M = 3.0  # a shorter gap between two pieces is the same wall
EVEN_M = 5.0  # its place and top are evened along the road over this
CLEAR_M = 0.15  # between the verge or footpath and the wall's foot
OUTER_M = 1.5  # of the ribbon's own ground, at least, behind the wall
THICK_M = 0.35
FOOT_RISE = 0.03
BEHIND_M = (2.0, 4.0)
MIN_M = 0.4
LIP_M = 0.06
BURY_M = 0.4
COLLIDER_OVER_M = 0.3  # over the wall's top: a wheel can't climb a knee-high one's edge
UV_M = 4.0  # the textures' tile (`textures.MASONRY_TILE_M`)

ROCK, BLOCK, SLEEPER, CONCRETE = "rock", "block", "sleeper", "concrete"
_KN5 = {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.02, "ksSpecularEXP": 8.0}
# Look: (material, texture, KN5 values); concrete is the bridges' own.
LOOKS = {ROCK: ("retaining_rock", "fieldrock_wall", _KN5), BLOCK: ("retaining_block", "blockwork_wall", _KN5),
         SLEEPER: ("retaining_sleeper", "sleeper_wall", _KN5),
         CONCRETE: (crossing_roads.CONCRETE, crossing_roads.CONCRETE_TEXTURE,
                    crossing_roads.KN5_PROPERTIES[crossing_roads.CONCRETE])}
MESH_PREFIX, COLLIDER_PREFIX = "RETAINING_", "1WALL_RETAINING_"


@dataclass(frozen=True)
class Wall:
    """A mapped retaining wall: its line in plan, its greatest height (metres) and its look."""
    line: shapely.LineString
    height_m: float
    look: str = CONCRETE


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _even(v: np.ndarray, n: int) -> np.ndarray:
    return uniform_filter1d(v, min(n, len(v)), mode="nearest") if len(v) > 1 else v


def plan(s, xy, heading, half_l, half_r, walls: list[Wall]) -> list[dict]:
    """The walled stretches: `side`, first and last station (`row0`, `row1`), `d_m` (the wall's face from the
    centreline at each), `height_m` and `look`; those of one wall apart by less than GAP_M joined."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float), np.asarray(heading, float)
    if len(s) < 2 or not walls:
        return []
    step = float(np.median(np.diff(s)))
    nrm = np.column_stack([-np.sin(heading), np.cos(heading)])
    lines = np.array([w.line for w in walls], dtype=object)
    tree = shapely.STRtree(lines)
    out = []
    for side, sign, half in (("L", 1.0, np.asarray(half_l, float)), ("R", -1.0, np.asarray(half_r, float))):
        n = sign * nrm
        d, which = np.full(len(s), np.inf), np.full(len(s), -1)
        rays = shapely.linestrings(np.stack([xy + n * half[:, None], xy + n * (half + REACH_M)[:, None]], axis=1))
        ray, wall = tree.query(rays, predicate="intersects")
        if not len(ray):
            continue
        pts, k = shapely.get_coordinates(shapely.intersection(rays[ray], lines[wall]), return_index=True)
        ray, wall = ray[k], wall[k]
        at = shapely.line_locate_point(lines[wall], shapely.points(pts))
        a = shapely.get_coordinates(shapely.line_interpolate_point(lines[wall], np.maximum(at - 0.5, 0.0)))
        b = shapely.get_coordinates(shapely.line_interpolate_point(lines[wall], at + 0.5))
        run = b - a
        along = np.abs(run[:, 0] * np.cos(heading[ray]) + run[:, 1] * np.sin(heading[ray]))
        ok = along >= np.cos(np.radians(PARALLEL_DEG)) * np.maximum(np.hypot(*run.T), 1e-9)
        off = np.hypot(*(pts - xy[ray]).T)
        for i, j, o in sorted(zip(ray[ok], wall[ok], off[ok]), key=lambda r: -r[2]):  # the nearest last
            d[i], which[i] = o, j
        for j in np.unique(which[which >= 0]):
            mine = np.flatnonzero(which == j)
            for part in np.split(mine, np.flatnonzero(np.diff(mine) * step > GAP_M) + 1):
                if (part[-1] - part[0]) * step < MIN_RUN_M:
                    continue
                rows = np.arange(part[0], part[-1] + 1)
                away = _even(np.interp(rows, part, d[part]), max(round(EVEN_M / step), 1))
                out.append({"side": side, "row0": int(rows[0]), "row1": int(rows[-1]),
                            "from_m": round(float(s[rows[0]]), 1), "to_m": round(float(s[rows[-1]]), 1),
                            "d_m": np.round(away, 2).tolist(), "height_m": float(walls[j].height_m),
                            "look": walls[j].look})
    return sorted(out, key=lambda r: (r["row0"], r["side"]))


@dataclass
class _Built:
    """A wall as the ground was fitted to it: its rows, the plan points of its face, and its foot's and top's height."""
    side: str
    rows: np.ndarray
    face: np.ndarray
    foot: np.ndarray
    top: np.ndarray
    look: str


@dataclass
class Walls:
    """The walls of a road, as planned; `keep_off`: per side, the stations where none may stand."""
    planned: list[dict]
    keep_off: dict[str, np.ndarray] | None = None
    built: list[_Built] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)  # what was drawn last (`meshes`)

    def stats(self) -> dict:
        """How many stretches were planned and drawn, how much, by look, and the tallest."""
        looks: dict[str, int] = {}
        for r in self.records:
            looks[r["look"]] = looks.get(r["look"], 0) + 1
        return {"planned": len(self.planned), "drawn": len(self.records), "looks": looks,
                "m": round(sum(float(_along(np.array(r["line"]))[-1]) for r in self.records), 1),
                "tallest_m": max((r["tallest_m"] for r in self.records), default=0.0)}

    def fit(self, rb: mesh.Ribbon, xy, heading, sample) -> None:
        """Stand the ribbon's ground up behind each wall, in place (module notes). `sample`: the elevation model."""
        self.built = []
        xy, heading = np.asarray(xy, float), np.asarray(heading, float)
        left = np.column_stack([-np.sin(heading), np.cos(heading)])
        cols = {"L": [rb.left_cols.stop - 2 - k for k in range(4)], "R": [rb.right_cols.start + 1 + k for k in range(4)]}
        step = float(np.median(np.hypot(*np.diff(xy, axis=0).T)))
        for p in self.planned:
            side = p["side"]
            edge, foot_col, top_col, outer = cols[side]
            rows = np.arange(p["row0"], p["row1"] + 1)
            nrm = left[rows] * (1.0 if side == "L" else -1.0)

            def off(col):
                return ((np.column_stack([rb.e[rows, col], rb.n[rows, col]]) - xy[rows]) * nrm).sum(axis=1)

            inner, limit = off(edge) + CLEAR_M, off(outer) - THICK_M - OUTER_M
            d = np.asarray(p["d_m"], float)
            ok = (d >= inner - INSIDE_M) & (np.maximum(d, inner) <= limit)
            if self.keep_off is not None:
                ok &= ~np.asarray(self.keep_off[side], bool)[rows]
            d = np.maximum(d, inner)
            face = xy[rows] + nrm * d[:, None]
            foot = rb.h[rows, edge] + FOOT_RISE * (d - inner)
            behind = np.max([np.nan_to_num(np.asarray(sample(*(face + nrm * (THICK_M + b)).T), float), nan=-np.inf)
                             for b in BEHIND_M], axis=0)
            rise = np.minimum(behind - foot, p["height_m"])
            ok &= rise >= MIN_M
            for a, b in _runs(ok):
                if (b - 1 - a) * step < MIN_RUN_M:
                    continue
                r = slice(a, b)
                top = foot[r] + np.maximum(_even(rise[r], max(round(EVEN_M / step), 1)), MIN_M)
                q = rows[r]
                back = face[r] + nrm[r] * THICK_M
                rb.e[q, foot_col], rb.n[q, foot_col], rb.h[q, foot_col] = face[r, 0], face[r, 1], foot[r]
                rb.e[q, top_col], rb.n[q, top_col], rb.h[q, top_col] = back[:, 0], back[:, 1], top
                self.built.append(_Built(side, q, face[r], foot[r], top, p["look"]))

    def cleared(self, cut: dict[str, np.ndarray] | None) -> list[_Built]:
        """The walls less what a side road's mouth takes (`cut`: per side, the ribbon's quads cut for one)."""
        out = []
        for w in self.built:
            gone = np.zeros(len(w.rows), bool)
            if cut is not None:
                c = np.asarray(cut[w.side], bool)
                gone = c[np.minimum(w.rows, len(c) - 1)] | c[np.maximum(w.rows - 1, 0)]
            for a, b in _runs(~gone):
                if b - a >= 2:
                    out.append(_Built(w.side, w.rows[a:b], w.face[a:b], w.foot[a:b], w.top[a:b], w.look))
        return out

    def meshes(self, frame: LocalFrame, cut: dict[str, np.ndarray] | None = None) -> tuple[list[Mesh], list[dict]]:
        """The walls and their colliders, and a record of each: `side`, its rows, its greatest height and its look."""
        out, records = [], []
        for k, w in enumerate(self.cleared(cut)):
            name = f"{w.side}{k}"
            out += decks.meshes(MESH_PREFIX + name, LOOKS[w.look][0], [_wall(w)], frame)
            solid = _faces(w.face, w.foot - BURY_M, w.top + COLLIDER_OVER_M, w.side, both=True)
            out += decks.meshes(COLLIDER_PREFIX + name, LOOKS[w.look][0], [solid], frame, renderable=False)
            records.append({"side": w.side, "row0": int(w.rows[0]), "row1": int(w.rows[-1]), "look": w.look,
                            "tallest_m": round(float((w.top - w.foot).max()), 2),
                            "line": np.round(w.face, 2).tolist()})
        return out, records


def _along(line: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])


def _faces(line: np.ndarray, low: np.ndarray, high: np.ndarray, side: str, both: bool = False) -> decks.Piece:
    """An upright strip along `line` from `low` to `high`, facing the road: a wall on the road's left faces its right."""
    k = len(line)
    _, left = decks.frames(line)
    n = left / np.maximum(np.hypot(*left.T), 1e-9)[:, None] * (-1.0 if side == "L" else 1.0)
    u = _along(line) / UV_M
    pos = np.vstack([np.column_stack([line, low]), np.column_stack([line, high])])
    uv = np.column_stack([np.concatenate([u, u]), -np.concatenate([low - low, high - low]) / UV_M])
    i = np.arange(k - 1)
    tri = np.column_stack([i, i + 1, k + i + 1, i, k + i + 1, k + i]).reshape(-1, 3)  # faces the line's right
    if side == "R":
        tri = tri[:, [0, 2, 1]]
    if both:
        tri = np.vstack([tri, tri[:, [0, 2, 1]]])
    return decks.Piece(pos, np.tile(np.column_stack([n, np.zeros(k)]), (2, 1)), uv, tri)


def _wall(w: _Built) -> decks.Piece:
    """A wall's face, its top over the ground behind, and its two ends."""
    front = _faces(w.face, w.foot - BURY_M, w.top + LIP_M, w.side)
    _, left = decks.frames(w.face)
    away = left * (1.0 if w.side == "L" else -1.0) * (THICK_M + 0.05)
    k = len(w.face)
    u = _along(w.face) / UV_M
    high = w.top + LIP_M
    cap = np.vstack([np.column_stack([w.face, high]), np.column_stack([w.face + away, high])])
    i = np.arange(k - 1)
    tri = np.column_stack([i, i + 1, k + i + 1, i, k + i + 1, k + i]).reshape(-1, 3)
    if w.side == "R":
        tri = tri[:, [0, 2, 1]]
    pieces = [front, decks.Piece(cap, np.tile([0.0, 0.0, 1.0], (2 * k, 1)),
                                 np.column_stack([np.tile(u, 2), np.repeat([0.0, THICK_M / UV_M], k)]), tri)]
    for j, other in ((0, 1), (k - 1, k - 2)):
        out = w.face[j] - w.face[other]
        out = out / max(float(np.hypot(*out)), 1e-9)
        a, b, z0, z1 = w.face[j], w.face[j] + away[j], w.foot[j] - BURY_M, high[j]
        quad = np.array([[*a, z0], [*b, z0], [*b, z1], [*a, z1]])
        t = np.array([[0, 1, 2], [0, 2, 3]])
        if np.cross(quad[1] - quad[0], quad[2] - quad[0]) @ np.array([*out, 0.0]) < 0:
            t = t[:, [0, 2, 1]]
        wide, tall = (THICK_M + 0.05) / UV_M, (z1 - z0) / UV_M
        pieces.append(decks.Piece(quad, np.tile([*out, 0.0], (4, 1)),
                                  np.array([[0.0, 0.0], [wide, 0.0], [wide, -tall], [0.0, -tall]]), t))
    return decks.merge(pieces)


def clear_zone(planned: list[dict], xy, heading, margin_m: float = 1.0) -> shapely.Geometry:
    """From the road's middle to `margin_m` behind each wall planned: where a made-up tree would stand in the wall or on
    a bank that isn't there any more."""
    xy, heading = np.asarray(xy, float), np.asarray(heading, float)
    parts = []
    for p in planned:
        rows = np.arange(p["row0"], p["row1"] + 1)
        nrm = np.column_stack([-np.sin(heading[rows]), np.cos(heading[rows])]) * (1.0 if p["side"] == "L" else -1.0)
        out = xy[rows] + nrm * (np.asarray(p["d_m"], float) + THICK_M + margin_m)[:, None]
        parts.append(shapely.Polygon(np.vstack([xy[rows], out[::-1]])).buffer(0))
    return shapely.union_all(parts) if parts else shapely.Polygon()


def stretch_boxes(xy) -> list[tuple[float, float, float, float]]:
    """The boxes to look for walls in: along the whole road."""
    return kerbs.stretch_boxes(xy, np.ones(len(xy), bool))
