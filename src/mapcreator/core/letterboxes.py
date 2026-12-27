"""Letterboxes: one at the front of each house along a kerbed street, and one where a farm's driveway meets a country road.

No open data has them, so they're made up, but where they stand is laid down. Australia Post's rules for mail delivery points
(Appendix 2 of its terms, read 27 Dec 2026) want "one box on the property boundary with the footpath or road", facing it; "at
the junction of the driveway with the road" where there's a driveway; the slot 900 to 1200 mm above the ground; and room inside
for 230 x 330 x 160 mm.

**In town** (`plan`), a house facing the route (`yard_fences._homes`: detached, no other street about as near) has its box just
inside the front boundary, which is the back of the footpath as built, beside its driveway, mapped or made up, on the side
nearer the front door; or before the house's middle where it has none. None where the house stands within ROOM_M of that
boundary: a terrace has a slot in its door. Nor where a car park or a side street is drawn (`off`).

**In the country**, a mapped driveway (`junctions.driveway_kind`) that leaves an unkerbed stretch has its box beside it,
ROADSIDE_M off the road's edge, where the mail van pulls up.

SHARE and COUNTRY_SHARE of them have one, which and of what look drawn by the house's own place, so it's the same from every
road: in town a brick or rendered pillar or a steel box on a post; in the country a drum or a bigger box on a timber post. The
shares and the looks are estimates.

Not solid. Each is 16 to 60 triangles, in one mesh per CHUNK_M of road.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image
from scipy.spatial import cKDTree

from mapcreator.core import kerbs as kc
from mapcreator.core import power, scenery
from mapcreator.core import streets as streets_core
from mapcreator.core import yard_fences
from mapcreator.core.scene import LocalFrame, Material, Mesh

SHARE, COUNTRY_SHARE = 0.95, 0.8
INSIDE_M = 0.3  # from the boundary to the box's middle
BESIDE_M = 0.55  # and from the driveway's edge
ROOM_M = 1.5
REACH_M = 8.0  # a driveway past the end of the house by more than this isn't its own
NEAR_M = 2.0  # a mapped driveway ends this near its house
APART_M = 1.2
ROADSIDE_M = 2.7
CLEAR_M = 0.3
FORMAT_VERSION = 1
NOTE = ("The letterboxes are made up: one for each house, where Australia Post wants it.",)

PILLAR, POST, DRUM, BIG = "pillar", "post", "drum", "big"
LOOKS = {False: ((0.45, PILLAR), (0.55, POST)), True: ((0.45, DRUM), (0.55, BIG))}  # by whether it's in the country

CHUNK_M = 250.0
LOD_M = 300.0
PREFIX = "LETTERBOX"
MATERIAL = TEXTURE = "letterbox"
KN5_PROPERTIES = {"ksAmbient": 0.4, "ksDiffuse": 0.5, "ksSpecular": 0.1, "ksSpecularEXP": 20.0}
CELL_PX = 64
CELLS = ("brick", "render", "stone", "charcoal", "white", "green", "timber", "slot", "steel")
COLOURS = {"brick": (142, 84, 66), "render": (206, 196, 174), "stone": (142, 140, 134), "charcoal": (58, 62, 66),
           "white": (214, 214, 208), "green": (62, 88, 70), "timber": (122, 112, 98), "slot": (150, 152, 152),
           "steel": (150, 154, 156)}
WALLS, PAINTS = ("brick", "render", "stone"), ("charcoal", "white", "green")
SINK_M = 0.3


@dataclass
class Box:
    """One letterbox: where (region CRS), the way it faces (a unit vector, towards the road), its look and its colour."""

    xy: np.ndarray
    faces: np.ndarray
    look: str
    colour: str
    s: float

    def record(self) -> dict:
        return {"at_m": round(self.s, 1), "xy": np.round(self.xy, 2).tolist(), "faces": np.round(self.faces, 4).tolist(),
                "look": self.look, "colour": self.colour}


def from_record(r: dict) -> Box:
    return Box(np.array(r["xy"]), np.array(r["faces"]), r["look"], r["colour"], r["at_m"])


def _drawn(xy, country: bool) -> tuple[bool, float, str, str]:
    """Whether the house at `xy` has one, a draw from 0 to 1, and its box's look and colour."""
    given, spare, look, colour = np.random.default_rng([5, *(round(abs(float(v)) * 10) for v in xy)]).random(4)
    kind = LOOKS[country][0][1] if look < LOOKS[country][0][0] else LOOKS[country][1][1]
    colours = WALLS if kind == PILLAR else ("steel", "green") if kind == DRUM else PAINTS
    return given < (COUNTRY_SHARE if country else SHARE), spare, kind, colours[int(colour * len(colours))]


def plan(s, xy, heading, half_l, half_r, kerbs: kc.Kerbs | None, buildings: list, ways: list = (), drives: list = (),
         country: list = (), blocked: np.ndarray | None = None) -> tuple[list[Box], dict]:
    """The letterboxes along a route, and how many of each kind. `ways`: the streets and driveways mapped beside it
    (`streets.Street`s); `drives`: the ground of the made-up driveways (`house_drives.Drive.shape`); `country`: the driveways
    leaving it (driveways.json's); `blocked`: the stations with none beside them (bridges and tunnels)."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float)[:, :2], np.asarray(heading, float)
    out: list[Box] = []
    if len(s) < 2:
        return out, {"town": 0, "country": 0}
    away = np.column_stack([-np.sin(heading), np.cos(heading)])  # to the left
    along = np.column_stack([np.cos(heading), np.sin(heading)])
    half = {"L": np.asarray(half_l, float), "R": np.asarray(half_r, float)}
    solid = [b for b in buildings if b.geom_type == "Polygon" and not b.is_empty]
    walls = shapely.STRtree(solid)
    kerbed = {side: kerbs.k[side] >= 0.99 if kerbs is not None else np.zeros(len(s), bool) for side in "LR"}
    if solid and any(k.any() for k in kerbed.values()):
        route = cKDTree(xy)
        roads = shapely.STRtree([p for w in ways if w.kind == streets_core.ROAD
                                 for p in streets_core.beside(w.line, route, along)])
        own = [w.line.buffer(w.width_m / 2, cap_style="flat") for w in ways
               if w.kind in (streets_core.DRIVEWAY, streets_core.SERVICE)]
        own += list(drives)
        lanes = shapely.STRtree(own)
        for side, homes in yard_fences._homes(s, xy, away, half, solid, roads).items():
            sign = 1.0 if side == "L" else -1.0
            path = kerbs.path[side] + np.where(kerbs.paved[side] > 0, 0.0, kc.USUAL_PATH_M)
            bound = half[side] + kc.CHANNEL_M + path  # the front boundary, from the route's line
            for h in homes:
                has, spare, look, colour = _drawn(h.shape.centroid.coords[0], False)
                if h.corner or not has:
                    continue
                a, b = np.searchsorted(s, [h.lo - REACH_M, h.hi + REACH_M])
                b = min(b, len(s) - 1)
                mid = (h.lo + h.hi) / 2
                m = int(np.clip(np.searchsorted(s, mid), 0, len(s) - 1))
                front = shapely.LineString(xy[a:b + 1] + sign * away[a:b + 1] * (bound[a:b + 1] + INSIDE_M)[:, None])
                if not kerbed[side][a:b + 1].all() or front.distance(h.shape) < ROOM_M - INSIDE_M:
                    continue
                at = mid + (spare - 0.5) * 5.0
                spans = []
                for k in lanes.query(h.shape, "dwithin", distance=NEAR_M):
                    across = shapely.get_coordinates(own[k].intersection(front))
                    if len(across) > 1:
                        near = a + np.argmin(np.hypot(*(across[:, None] - xy[None, a:b + 1]).transpose(2, 0, 1)), axis=1)
                        t = s[near] + ((across - xy[near]) * along[near]).sum(axis=1)
                        spans.append((t.min(), t.max()))
                if spans:
                    lo, hi = min(spans, key=lambda v: abs((v[0] + v[1]) / 2 - mid))
                    at = hi + BESIDE_M if (lo + hi) / 2 < mid else lo - BESIDE_M
                i = int(np.clip(np.searchsorted(s, at), 0, len(s) - 1))
                p = xy[i] + along[i] * (at - s[i]) + sign * away[i] * (bound[i] + INSIDE_M)
                spot = shapely.Point(p)
                if (len(lanes.query(spot, "dwithin", distance=CLEAR_M)) or len(walls.query(spot, "dwithin", distance=CLEAR_M))
                        or len(roads.query(spot, "dwithin", distance=4.0)) or any(np.hypot(*(o.xy - p)) < APART_M for o in out[-4:])
                        or (blocked is not None and blocked[m])):
                    continue
                out.append(Box(p, -sign * away[i], look, colour, float(s[i])))
    town = len(out)
    for d in country:
        if d["kind"] != "driveway":
            continue
        side = "L" if d["side"] == "left" else "R"
        line = shapely.LineString(d["line"])
        t = np.arange(1.0, min(line.length, 20.0), 0.25)
        pts = shapely.get_coordinates(line.interpolate(t))
        off, at = scenery.edge_distance(pts, xy, heading, half["L"], half["R"])
        beyond = np.flatnonzero(off >= ROADSIDE_M)
        has, spare, look, colour = _drawn(d["xy"], True)
        if not has or not len(beyond):
            continue
        k, i = int(beyond[0]), int(at[beyond[0]])
        if kerbed[side][i] or (kerbs is not None and kerbs.k[side][i] > 0) or (blocked is not None and blocked[i]):
            continue
        sign = 1.0 if side == "L" else -1.0
        way = pts[min(k + 2, len(pts) - 1)] - pts[max(k - 2, 0)]
        lean = float(way @ along[i]) / max(abs(float(way @ away[i])), 0.3)  # along the road for each metre out
        reach = (float(d["width_m"]) / 2) * np.hypot(1.0, lean) + BESIDE_M
        p = pts[k] + along[i] * reach * (1.0 if spare < 0.5 else -1.0)
        if len(walls.query(shapely.Point(p), "dwithin", distance=CLEAR_M)):
            continue
        out.append(Box(p, -sign * away[i], look, colour, float(s[i])))
    return out, {"town": town, "country": len(out) - town}


# -- the letterbox itself -----------------------------------------------------------------------------------------------

def _uv(cell: str, corners: np.ndarray) -> np.ndarray:
    """A face's texture coordinates (from 0 to 1) put in one cell of the atlas."""
    return np.column_stack([(CELLS.index(cell) + 0.04 + 0.92 * corners[:, 0]) / len(CELLS), corners[:, 1]])


FACE = np.array([(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])


def _block(at: np.ndarray, faces: np.ndarray, wide: float, deep: float, z0: float, z1: float, cell: str,
           front: str | None = None):
    """An upright block about `at` (e, n, the ground's height), its front `faces` the road: positions, normals, uvs and
    triangles of its four sides and top. `front`: the cell its front face shows."""
    out, right = np.r_[faces, 0.0], np.array([-faces[1], faces[0], 0.0])
    up = np.array([0.0, 0.0, 1.0])
    pos, nrm, uv, tri = [], [], [], []
    for n, across, d, w in ((out, right, deep, wide), (-out, -right, deep, wide), (right, -out, wide, deep),
                            (-right, out, wide, deep)):
        c = at + n * d / 2
        corners = np.array([c - across * w / 2 + up * z0, c + across * w / 2 + up * z0, c + across * w / 2 + up * z1,
                            c - across * w / 2 + up * z1])
        pos.append(corners)
        nrm.append(np.tile(n, (4, 1)))
        uv.append(_uv(front if front is not None and n is out else cell, FACE))
    top = at + up * z1
    pos.append(np.array([top + a * right * wide / 2 + b * out * deep / 2 for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]))
    nrm.append(np.tile(up, (4, 1)))
    uv.append(_uv(cell, FACE))
    for k in range(5):
        tri += [(4 * k, 4 * k + 1, 4 * k + 2), (4 * k, 4 * k + 2, 4 * k + 3)]
    return np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv), np.array(tri)


def _drum(at: np.ndarray, faces: np.ndarray, radius: float, long: float, mid: float, cell: str, sides: int = 8) -> list:
    """A drum lying on its side `mid` above the ground, one end facing the road."""
    out, right, up = np.r_[faces, 0.0], np.array([-faces[1], faces[0], 0.0]), np.array([0.0, 0.0, 1.0])
    c = at + up * mid
    pos, nrm, uv, tri = power._prisms(c - out * long / 2, c + out * long / 2, np.array([radius]), sides)
    pieces = [(pos, nrm, _uv(cell, np.column_stack([uv[:, 0], np.tile([0.1, 0.9], (sides, 1)).T.ravel()])), tri)]
    ang = np.arange(sides) * 2 * np.pi / sides
    for n, show in ((out, "slot"), (-out, cell)):
        across = right if n is out else -right
        ring = c + n * long / 2 + radius * (np.cos(ang)[:, None] * across + np.sin(ang)[:, None] * up)
        fan = np.column_stack([np.zeros(sides - 2, int), np.arange(1, sides - 1), np.arange(2, sides)])
        pieces.append((ring, np.tile(n, (sides, 1)), _uv(show, 0.5 + 0.5 * np.column_stack([np.cos(ang), -np.sin(ang)])), fan))
    return pieces


def pieces(b: Box, h: float) -> list:
    """A letterbox standing on ground `h` high."""
    at = np.r_[b.xy, h]
    if b.look == PILLAR:
        plate = at + np.r_[b.faces, 0.0] * 0.21
        return [_block(at, b.faces, 0.42, 0.42, -SINK_M, 1.12, b.colour), _block(at, b.faces, 0.5, 0.5, 1.12, 1.18, "stone"),
                _block(plate, b.faces, 0.3, 0.03, 0.82, 1.04, "steel", "slot")]
    if b.look == POST:
        return [_block(at, b.faces, 0.06, 0.06, -SINK_M, 0.84, "charcoal"),
                _block(at, b.faces, 0.27, 0.38, 0.84, 1.12, b.colour, "slot")]
    post = _block(at, b.faces, 0.11, 0.11, -SINK_M, 0.94, "timber")
    if b.look == DRUM:
        return [post, *_drum(at, b.faces, 0.18, 0.55, 1.11, b.colour)]
    return [post, _block(at, b.faces, 0.36, 0.5, 0.94, 1.28, b.colour, "slot")]


@dataclass
class Built:
    meshes: list[Mesh] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def materials(self) -> dict[str, Material]:
        return {MATERIAL: Material(MATERIAL, TEXTURE, properties=dict(KN5_PROPERTIES))} if self.meshes else {}

    @property
    def textures(self) -> dict[str, Image.Image]:
        return {TEXTURE: atlas()} if self.meshes else {}


def off(boxes: list[Box], streets: shapely.Geometry | None) -> list[Box]:
    """Those not standing in `streets`: a house behind a car park had its box in one of the bays (Belair Road, Adelaide)."""
    if not boxes or streets is None or streets.is_empty:
        return boxes
    in_one = shapely.contains_xy(streets, np.array([b.xy for b in boxes]))
    return [b for b, inside in zip(boxes, in_one) if not inside]


def build(boxes: list[Box], frame: LocalFrame, ground) -> Built:
    """The letterboxes on the ground as built: `ground` gives its height at points, NaN where there's none, and none
    stands there."""
    if not boxes:
        return Built()
    xy = np.array([b.xy for b in boxes])
    h = np.asarray(ground(xy[:, 0], xy[:, 1]), float)
    parts: dict[int, list] = {}
    for b, z in zip(boxes, h):
        if np.isfinite(z):
            parts.setdefault(int(b.s // CHUNK_M), []).extend(pieces(b, float(z)))
    meshes = [m for k, geoms in sorted(parts.items()) for m in power._meshes(f"{PREFIX}_{k:03d}", MATERIAL, True, geoms, frame)]
    for m in meshes:
        m.lod_out_m = LOD_M
    return Built(meshes, {"built": int(np.isfinite(h).sum()), "triangles": int(sum(len(m.triangles) for m in meshes))})


def atlas() -> Image.Image:
    """The letterboxes' texture: a cell each of their walls, paints and posts, and a front with its slot."""
    rng = np.random.default_rng(23)
    img = np.zeros((CELL_PX, CELL_PX * len(CELLS), 3))
    for k, name in enumerate(CELLS):
        cell = np.array(COLOURS[name], float) + rng.normal(0.0, 5.0, (CELL_PX, CELL_PX, 1))
        if name == "brick":  # courses of 86 mm up a pillar 1.4 m tall, bonds broken
            rows = np.arange(CELL_PX) // 4
            joint = np.zeros((CELL_PX, CELL_PX), bool)
            joint[np.arange(CELL_PX) % 4 == 3] = True
            for r in range(rows.max() + 1):
                joint[rows == r, (r % 2) * 16::32] = True
            tint = rng.normal(0.0, 10.0, (rows.max() + 1, 2)).repeat(32, axis=1)[rows][..., None]
            cell = np.where(joint[..., None], (178, 170, 156), cell + tint)
        if name == "slot":
            cell[12:20, 8:56] = 22.0
            cell[20:22, 8:56] = 196.0
            cell[30:58, 6:58] -= 16.0  # the door it's emptied by
        img[:, k * CELL_PX:(k + 1) * CELL_PX] = cell
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
