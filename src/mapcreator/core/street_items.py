"""Benches, bins, post boxes, phone boxes, picnic tables and flagpoles beside the road, where they're mapped.

**Where they stand:** where OpenStreetMap has them, within REACH_M of the road's edge. The road as built is rarely as wide as
the real one to the decimetre, so one that would stand on it, or closer than KERB_M to the kerb (EDGE_M to the edge of a road
with none), is moved straight out by at most SHIFT_M, or left out. None in a building, a side road, a driveway or a car park, on a
kerb ramp, against another, or on a bridge or in a tunnel.

**Which way they face:** as mapped (`direction`). Only 1 in 50 near a road says, so the rest go by those: two benches in three
within 8 m of a road have their back to it. The others open on to the footpath the same way.

**What they look like** is an estimate, one plain shape a kind, sizes as such things usually are: a red post box (yellow in most
of Europe) and a grey phone box (red in Britain: `core.road_rules`), a slatted bench 1.8 m long (without its back where it's tagged so), a bin in a steel case, a picnic table with its two
benches, and a bare flagpole as high as it's mapped or FLAGPOLE_M. No operator's name or livery.

Not solid. Each is 12 to 84 triangles, in one mesh per CHUNK_M of road, not drawn past LOD_M.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image

from mapcreator.core import power, scenery
from mapcreator.core.scene import LocalFrame, Material, Mesh

BENCH, BIN, POST_BOX, PHONE, PICNIC, FLAGPOLE = "bench", "bin", "post_box", "phone", "picnic_table", "flagpole"
KINDS = (BENCH, BIN, POST_BOX, PHONE, PICNIC, FLAGPOLE)
REACH_M = 40.0
KERB_M, EDGE_M = 0.9, 2.0  # its middle behind the kerb's face, or past the edge of a road with no kerb
SHIFT_M = 2.5
APART_M = 0.8
CLEAR_M = 0.2  # from a wall
FLAGPOLE_M = 8.0
FLAGPOLES_M = (4.0, 20.0)
NOTE = ("The benches, bins, post boxes, phone boxes, picnic tables and flagpoles stand where OpenStreetMap has them. What they",
        "look like, and which way most of them face, are estimates.")

CHUNK_M = 250.0
LOD_M = 300.0
PREFIX = "STREET_ITEMS"
MATERIAL = TEXTURE = "street_item"
KN5_PROPERTIES = {"ksAmbient": 0.4, "ksDiffuse": 0.5, "ksSpecular": 0.1, "ksSpecularEXP": 20.0}
CELL_PX = 64
COLOURS = {"slats": (134, 110, 82), "steel": (150, 154, 156), "dark": (58, 62, 66), "red": (172, 34, 38), "green": (54, 80, 64),
           "glass": (118, 138, 144), "band": (206, 116, 44), "slot": (172, 34, 38), "white": (222, 222, 218), "phone": (58, 62, 66)}
CELLS = tuple(COLOURS)
SINK_M = 0.3


@dataclass(frozen=True)
class Item:
    """One thing as mapped: where (region CRS), its kind, the bearing it faces (degrees from grid north, or None), whether it
    has a back (benches), and its height in metres (flagpoles, or None)."""

    xy: tuple[float, float]
    kind: str
    faces: float | None = None
    back: bool = True
    height_m: float | None = None


@dataclass(frozen=True)
class Placed:
    item: Item
    xy: np.ndarray
    faces: np.ndarray  # a unit vector
    s: float


def plan(found: list[Item], s, xy, heading, half_l, half_r, kerbed: dict[str, np.ndarray] | None = None, buildings: list = (),
         zones: list = (), blocked: np.ndarray | None = None) -> tuple[list[Placed], dict]:
    """Where those `found` beside the route stand, and why the rest don't. `kerbed`: whether each side ("L", "R") has a kerb at
    each station; `zones`: ground they keep off (side roads' mouths, driveways, bus shelters, kerb ramps, other streets);
    `blocked`: stations with none beside them."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float)[:, :2], np.asarray(heading, float)
    out: list[Placed] = []
    left: Counter = Counter()
    if len(s) < 2 or not found:
        return out, {"placed": {}, "left_out": {}}
    pts = np.array([i.xy for i in found], float)
    off, at = scenery.edge_distance(pts, xy, heading, np.asarray(half_l, float), np.asarray(half_r, float))
    walls = [b for b in buildings if not b.is_empty]
    tree, keep_off = shapely.STRtree(walls), shapely.STRtree([z for z in zones if z is not None and not z.is_empty])
    stood = np.empty((0, 2))
    for i in np.argsort(at, kind="stable"):
        item, k = found[i], int(at[i])
        if off[i] > REACH_M:
            continue
        away = np.array([-np.sin(heading[k]), np.cos(heading[k])])
        side = "L" if (pts[i] - xy[k]) @ away > 0 else "R"
        away = away if side == "L" else -away
        least = KERB_M if kerbed is not None and kerbed[side][k] else EDGE_M
        move = max(least - off[i], 0.0)
        p = pts[i] + away * move
        spot = shapely.Point(p)
        why = ("off_the_ground" if blocked is not None and blocked[k] else "past_the_ends" if k in (0, len(s) - 1)
               else "on_the_road" if move > SHIFT_M else "in_a_building" if len(tree.query(spot, "dwithin", distance=CLEAR_M))
               else "in_the_way" if len(keep_off.query(spot, "intersects"))
               else "against_another" if len(stood) and np.hypot(*(stood - p).T).min() < APART_M else None)
        if why:
            left[why] += 1
            continue
        if item.faces is None:
            faces = away
        else:
            a = np.radians(item.faces)
            faces = np.array([np.sin(a), np.cos(a)])
        stood = np.vstack([stood, p])
        out.append(Placed(item, p, faces, float(s[k])))
    return out, {"placed": dict(Counter(p.item.kind for p in out)), "left_out": dict(left)}


# -- the things themselves ----------------------------------------------------------------------------------------------

FACE = np.array([(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
QUADS = np.array([(4 * k + a, 4 * k + b, 4 * k + c) for k in range(6) for a, b, c in ((0, 1, 2), (0, 2, 3))])


def _uv(cell: str, corners: np.ndarray) -> np.ndarray:
    return np.column_stack([(CELLS.index(cell) + 0.04 + 0.92 * corners[:, 0]) / len(CELLS), corners[:, 1]])


def _box(at: np.ndarray, faces: np.ndarray, across: tuple, out: tuple, z: tuple, cell: str, front: str | None = None):
    """A block from `across[0]` to `[1]` along, `out[0]` to `[1]` the way it faces, and `z[0]` to `[1]` over `at` (e, n,
    height): positions, normals, uvs, triangles. `front`: the cell its front shows."""
    axes = np.array([[-faces[1], faces[0], 0.0], [faces[0], faces[1], 0.0], [0.0, 0.0, 1.0]])
    low, high = np.array([across[0], out[0], z[0]]), np.array([across[1], out[1], z[1]])
    pos, nrm, uv = [], [], []
    for k in range(3):
        a, b = [(1, 2), (0, 2), (0, 1)][k]
        for top in (False, True):
            c = np.zeros((4, 3))
            c[:, k] = high[k] if top else low[k]
            c[:, a] = np.array([low[a], high[a], high[a], low[a]])
            c[:, b] = np.array([low[b], low[b], high[b], high[b]])
            pos.append(at + c @ axes)
            nrm.append(np.tile(axes[k] * (1.0 if top else -1.0), (4, 1)))
            uv.append(_uv(front if front is not None and k == 1 and top else cell, FACE))
    return np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv), QUADS


def pieces(p: Placed, h: float) -> list:
    """A thing standing on ground `h` high."""
    at, f, kind = np.r_[p.xy, h], p.faces, p.item.kind

    def box(across, out, z, cell, front=None):
        return _box(at, f, across, out, z, cell, front)

    if kind == BENCH:
        out = [box((-0.9, 0.9), (-0.2, 0.22), (0.42, 0.47), "slats"),
               *(box((x - 0.03, x + 0.03), (-0.2, 0.2), (-SINK_M, 0.42), "dark") for x in (-0.7, 0.7))]
        return out + ([box((-0.9, 0.9), (-0.27, -0.22), (0.5, 0.85), "slats")] if p.item.back else [])
    if kind == BIN:
        return [box((-0.3, 0.3), (-0.3, 0.3), (-SINK_M, 1.05), "green"), box((-0.33, 0.33), (-0.33, 0.33), (1.05, 1.25), "steel")]
    if kind == POST_BOX:
        return [box((-0.24, 0.24), (-0.24, 0.24), (-SINK_M, 0.12), "dark"),
                box((-0.27, 0.27), (-0.27, 0.27), (0.12, 1.2), "red", "slot"),
                box((-0.22, 0.22), (-0.22, 0.22), (1.2, 1.3), "red")]
    if kind == PHONE:
        return [box((-0.45, 0.45), (-0.45, 0.45), (-SINK_M, 0.08), "steel"),
                box((-0.45, 0.45), (-0.45, -0.4), (0.08, 2.1), "phone"),
                *(box((min(x, x * 0.9), max(x, x * 0.9)), (-0.4, 0.4), (0.3, 2.1), "glass") for x in (-0.45, 0.45)),
                box((-0.17, 0.17), (-0.4, -0.22), (0.95, 1.6), "steel"),
                box((-0.48, 0.48), (-0.48, 0.48), (2.1, 2.35), "band")]
    if kind == PICNIC:
        return [box((-0.9, 0.9), (-0.38, 0.38), (0.7, 0.75), "slats"),
                *(box((-0.9, 0.9), (min(y, y * 1.5), max(y, y * 1.5)), (0.42, 0.46), "slats") for y in (-0.55, 0.55)),
                *(box((x - 0.04, x + 0.04), (-0.8, 0.8), (0.34, 0.42), "steel") for x in (-0.6, 0.6)),
                *(box((x - 0.04, x + 0.04), (-0.3, 0.3), (-SINK_M, 0.7), "steel") for x in (-0.6, 0.6))]
    top = float(np.clip(p.item.height_m or FLAGPOLE_M, *FLAGPOLES_M))
    pos, nrm, uv, tri = power._prisms(at - (0, 0, SINK_M), at + (0, 0, top), np.array([0.045]), 6)
    return [(pos, nrm, _uv("white", np.clip(uv, 0.0, 1.0)), tri)]


@dataclass
class Built:
    meshes: list[Mesh] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    paints: dict[str, tuple[int, int, int]] = field(default_factory=dict)  # a country's own, by cell

    @property
    def materials(self) -> dict[str, Material]:
        return {MATERIAL: Material(MATERIAL, TEXTURE, properties=dict(KN5_PROPERTIES))} if self.meshes else {}

    @property
    def textures(self) -> dict[str, Image.Image]:
        return {TEXTURE: atlas(self.paints)} if self.meshes else {}


def build(placed: list[Placed], frame: LocalFrame, ground) -> Built:
    """The things on the ground and footpaths as built: `ground` gives the height at points, NaN where there's none, and
    nothing stands there."""
    if not placed:
        return Built()
    xy = np.array([p.xy for p in placed])
    h = np.asarray(ground(xy[:, 0], xy[:, 1]), float)
    parts: dict[int, list] = {}
    for p, z in zip(placed, h):
        if np.isfinite(z):
            parts.setdefault(int(p.s // CHUNK_M), []).extend(pieces(p, float(z)))
    meshes = [m for k, geoms in sorted(parts.items()) for m in power._meshes(f"{PREFIX}_{k:03d}", MATERIAL, True, geoms, frame)]
    for m in meshes:
        m.lod_out_m = LOD_M
    return Built(meshes, {"built": int(np.isfinite(h).sum()), "triangles": int(sum(len(m.triangles) for m in meshes))})


def atlas(paints: Mapping[str, tuple[int, int, int]] = {}) -> Image.Image:  # noqa: B006 - only read
    """Their texture: a cell for each paint and material, the bench's slats, and a post box's front with its slot."""
    colours = COLOURS | dict(paints)
    rng = np.random.default_rng(31)
    img = np.zeros((CELL_PX, CELL_PX * len(CELLS), 3))
    for k, name in enumerate(CELLS):
        cell = np.array(colours[name], float) + rng.normal(0.0, 4.0, (CELL_PX, CELL_PX, 1))
        if name == "slats":  # five boards with a gap between
            cell += np.repeat(rng.normal(0.0, 8.0, 5), 13)[:CELL_PX, None, None]
            cell[np.arange(CELL_PX) % 13 >= 11] = 40.0
        if name == "slot":
            cell[10:15, 12:52] = 18.0
            cell[24:44, 14:50] = (216, 214, 206)  # the clearance times' label
        img[:, k * CELL_PX:(k + 1) * CELL_PX] = cell
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
