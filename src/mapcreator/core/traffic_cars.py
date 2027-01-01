"""Cars for the trial of two-way traffic (docs/traffic.md), in the form CSP's traffic reads.

CSP ships its traffic code without car models, and downloads two the first time, unless its data folder already has some.
These are our own instead: the parked cars' four shapes in seven colours (`core.parked_cars`), with wheels that turn and
lights that come on, and shares as on the road. No badge, name or number plate.

What a car needs is read from CSP's own source (acc-lua-internal, `included-tools/traffic`, MIT): a JSON file, a model
with the nodes `BODY` and `WHEEL_LF` to `WHEEL_RR`, one to see from beyond 80 m, and a solid shape. All three stand with
the origin on the ground under the car's middle, z forward. x goes to a car's left there and to its right in
`core.parked_cars`, which is no matter, since both sides are the same.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull

from mapcreator.core import parked_cars as pc
from mapcreator.core.kn5 import Kn5Material, Kn5Mesh, write
from mapcreator.core.textures import to_dds

DATA = "extension/lua/tools/csp-traffic-tool/data"  # in the game's folder: where CSP's traffic looks for cars
PREFIX = "mapcreator"
PAINTS = ("white", "silver", "grey", "black", "blue", "red", "green")  # `parked_cars.COLOURS`
MASS_KG = {"sedan": 1500, "hatch": 1200, "suv": 1800, "ute": 2000}  # about what such a car weighs
TOP_KMH = 130

# A car's own texture, 1024 x 512: its side across the top, its front, its rear and its plain colours under that.
SIZE = (1024, 512)
CELLS = {"side": (0, 0, 1024, 368), "front": (0, 368, 384, 512), "rear": (384, 368, 768, 512),
         "wheel": (768, 368, 912, 512), "paint": (912, 368, 1024, 416), "glass": (912, 416, 1024, 464),
         "dark": (912, 464, 1024, 512)}
_DRAWN = 6  # drawn at this many times the parked cars' size, then scaled down
LIGHT_OUT_M = 0.012  # the lights stand this far out of the body's ends
WHEEL_SIDES = 20
CLEAR_M = 0.25  # under the solid shape, so that a crest doesn't catch it
LIGHTS = {"front": "LIGHTS_FRONT", "rear": "LIGHTS_REAR"}
WHEELS = (("WHEEL_LF", 1, 0), ("WHEEL_RF", -1, 0), ("WHEEL_LR", 1, 1), ("WHEEL_RR", -1, 1))  # name, side, axle

README = """Cars for traffic, made by mapcreator (https://github.com/Forcky/mapcreator).

Unpack the zip in Assetto Corsa's own folder. CSP's traffic then uses these cars, and doesn't download its own. With
them comes a game mode, "Country traffic", for tracks with a layout "with traffic".
To go back, delete every file here whose name starts with "mapcreator", and the folder
extension/lua/new-modes/mapcreator-country-traffic.

How common each colour is comes from "Registered Vehicles by Colour", Department for Infrastructure and Transport,
South Australia, CC BY 4.0.
"""


def names() -> list[tuple[str, int, int]]:
    """Every car: its files' stem, body and colour."""
    return [(f"{PREFIX}_{body.name}_{paint}", b, c) for b, body in enumerate(pc.BODIES) for c, paint in enumerate(PAINTS)]


def _source(name: str, b: int, c: int) -> tuple[int, int, int, int]:
    return pc._cell(f"paint{c}" if name == "paint" else name, b, c)


def _uv(b: int, c: int, uv: np.ndarray) -> np.ndarray:
    """Places on the texture all parked cars share, moved to one car's own."""
    px = np.asarray(uv, float) * pc.SIZE
    out = np.full_like(px, np.nan)
    for name, (x0, y0, x1, y1) in CELLS.items():
        a0, b0, a1, b1 = _source(name, b, c)
        here = (px[:, 0] >= a0) & (px[:, 0] <= a1) & (px[:, 1] >= b0) & (px[:, 1] <= b1) & np.isnan(out[:, 0])
        out[here] = np.column_stack([(x0 + (px[here, 0] - a0) * (x1 - x0) / (a1 - a0)) / SIZE[0],
                                     (y0 + (px[here, 1] - b0) * (y1 - y0) / (b1 - b0)) / SIZE[1]])
    if np.isnan(out).any():
        raise ValueError("a corner is off the car's own part of the texture")
    return out


def texture(sheet: Image.Image, b: int, c: int) -> Image.Image:
    """One car's texture, cut from the sheet of them all (`parked_cars.drawn`)."""
    k = sheet.width // pc.SIZE
    out = Image.new("RGB", SIZE, pc.DARK)
    for name, (x0, y0, x1, y1) in CELLS.items():
        cell = sheet.crop(tuple(v * k for v in _source(name, b, c)))
        out.paste(cell.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS), (x0, y0))
    return out


def _wheel(b: int, side: int, axle: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A round wheel in its place: its face, its tread and its dark back."""
    body = pc.BODIES[b]
    r, out = body.wheel_r, side * (body.width / 2 + 0.005)
    inner = out - side * body.tyre_w
    a = np.arange(WHEEL_SIDES) * 2 * np.pi / WHEEL_SIDES
    ring = np.column_stack([r + r * np.sin(a), body.axles[axle] + r * np.cos(a)])  # y and z
    x0, y0, x1, y1 = CELLS["wheel"]
    face_uv = np.column_stack([(x0 + x1) / 2 + np.cos(a) * 0.48 * (x1 - x0), (y0 + y1) / 2 - np.sin(a) * 0.48 * (y1 - y0)])
    dark = np.array([(CELLS["dark"][0] + CELLS["dark"][2]) / 2, (CELLS["dark"][1] + CELLS["dark"][3]) / 2])
    n = WHEEL_SIDES
    tread = np.column_stack([np.zeros(n), np.sin(a), np.cos(a)])
    across = np.tile([float(side), 0.0, 0.0], (n, 1))

    def at(x: float) -> np.ndarray:
        return np.column_stack([np.full(n, x), ring])

    pos = np.concatenate([at(out), at(inner), at(out), at(inner)])
    nrm = np.concatenate([across, -across, tread, tread])
    uv = np.concatenate([face_uv, np.tile(dark, (3 * n, 1))]) / SIZE
    k = np.arange(1, n - 1)
    fan = np.column_stack([np.zeros_like(k), k, k + 1])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    tri = np.concatenate([fan, fan + n, np.column_stack([2 * n + i, 2 * n + j, 3 * n + j]),
                          np.column_stack([2 * n + i, 3 * n + j, 3 * n + i])])
    return pos, nrm, uv, _outward(pos, nrm, tri)


def _outward(pos: np.ndarray, nrm: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """The triangles, each wound to face the way its corners' normals point."""
    p = pos[tri]
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    back = (face * nrm[tri].sum(axis=1)).sum(axis=1) < 0
    return np.where(back[:, None], tri[:, ::-1], tri)


def _lights(b: int, c: int, end: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The pair of lights at one end, over those painted there."""
    st = pc.BODIES[b].stations[0 if end == "front" else -1]
    ahead = 1.0 if end == "front" else -1.0
    z = st.z + ahead * LIGHT_OUT_M
    pos, tri = [], []
    for side in (-1, 1):
        k = len(pos)
        xa, xb = side * (st.half_w - 0.33), side * (st.half_w - 0.06)
        pos += [(xa, st.belt - 0.15, z), (xb, st.belt - 0.15, z), (xb, st.belt - 0.04, z), (xa, st.belt - 0.04, z)]
        tri += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    p = np.array(pos)
    nrm = np.tile([0.0, 0.0, ahead], (len(p), 1))
    return p, nrm, _uv(b, c, pc._end_uv(b, c, end, p[:, 0], p[:, 1]) / pc.SIZE), _outward(p, nrm, np.array(tri))


def collider(b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The car's solid shape, closed and without a hollow: positions, normals and triangles."""
    body = pc.BODIES[b]
    pts = []
    for s in body.stations:
        for side in (-1, 1):
            pts += [(side * s.half_w, CLEAR_M, s.z), (side * s.half_w, s.belt, s.z)]
            if s.roof is not None:
                pts.append((side * s.roof_half_w, s.roof, s.z))
    pts = np.array(pts, float)
    corners, tri = np.unique(ConvexHull(pts).simplices, return_inverse=True)
    p, tri = pts[corners], tri.reshape(-1, 3)
    mid = p.mean(axis=0)
    nrm = (p - mid) / np.linalg.norm(p - mid, axis=1, keepdims=True)
    return p, nrm, _outward(p, nrm, tri)


def definition(stem: str, b: int, c: int) -> dict:
    """What CSP's traffic is told of a car (its `CarsList.lua`). It steers a point half a metre behind the car's front,
    and the car trails it as if fixed at `turningOffset` behind that: its rear axle."""
    body = pc.BODIES[b]
    front, half = 0.5, body.length / 2
    shares = [s for _, s in pc.COLOURS]
    return {
        "main": f"{stem}.kn5", "lod": f"{stem}_lod.kn5", "collider": f"{stem}_collider.kn5",
        "color": "modern",  # not used: the paint is in the texture
        "maxSpeed": TOP_KMH, "dynamic": 0.8,
        "chance": round(100 * pc.BODY_SHARES[b] * shares[c] / sum(shares), 2),
        "lights": {"headlights": [LIGHTS["front"]], "rearCombined": [LIGHTS["rear"]]},
        "dimensions": {"front": front, "rear": round(body.length - front, 2),
                       "turningOffset": round(half - front - body.axles[1], 2), "width": round(body.width, 2),
                       "wheelRadius": body.wheel_r, "fakeShadowX": round(body.width / 2 + 0.3, 2),
                       "fakeShadowZ": round(half + 0.15, 2)},
        "physics": {"mass": MASS_KG[body.name], "width": 1.5, "length": round(body.axles[0] - body.axles[1], 2)},
    }


def files(sheet: Image.Image, stem: str, b: int, c: int, out: Path) -> list[Path]:
    """Write one car's four files to `out`."""
    picture = texture(sheet, b, c)
    name = f"{stem}.dds"
    paint = Kn5Material("car", properties=dict(pc.PROPS), textures={"txDiffuse": name})
    lamp = Kn5Material("lights", properties={**pc.PROPS, "ksEmissive": (0.0, 0.0, 0.0)}, textures={"txDiffuse": name})
    paths = [out / f"{stem}{end}" for end in (".kn5", "_lod.kn5", "_collider.kn5", ".json")]

    p, n, uv, t = pc.model(b, c, wheels=False)
    meshes = [Kn5Mesh("BODY", 0, p, n, _uv(b, c, uv), t, pivot=(0.0, 0.0, 0.0))]
    for end, mesh in LIGHTS.items():
        meshes.append(Kn5Mesh(mesh, 1, *_lights(b, c, end), beside="BODY", cast_shadows=False))
    body = pc.BODIES[b]
    for wheel, side, axle in WHEELS:
        middle = side * (body.width / 2 + 0.005 - body.tyre_w / 2)
        meshes.append(Kn5Mesh(wheel, 0, *_wheel(b, side, axle), pivot=(middle, body.wheel_r, body.axles[axle])))
    write(paths[0], root=stem, textures={name: to_dds(picture)}, materials=[paint, lamp], meshes=meshes, dummies=[])

    p, n, uv, t = pc.model(b, c)
    small = picture.resize((SIZE[0] // 4, SIZE[1] // 4), Image.Resampling.LANCZOS)
    write(paths[1], root=f"{stem}_lod", textures={name: to_dds(small)}, materials=[paint],
          meshes=[Kn5Mesh("CAR", 0, p, n, _uv(b, c, uv), t)], dummies=[])

    p, n, t = collider(b)
    write(paths[2], root=f"{stem}_collider", textures={name: to_dds(Image.new("RGB", (4, 4), pc.DARK))},
          materials=[paint], meshes=[Kn5Mesh("COLLIDER", 0, p, n, np.zeros((len(p), 2)), t)], dummies=[])
    paths[3].write_bytes((json.dumps(definition(stem, b, c), indent=2) + "\n").encode("ascii"))
    return paths


def make(out: Path) -> list[Path]:
    """Write every car, and what they are, to the folder `out`."""
    out.mkdir(parents=True, exist_ok=True)
    sheet = pc.drawn(_DRAWN)
    paths = [p for stem, b, c in names() for p in files(sheet, stem, b, c, out)]
    about = out / f"{PREFIX}_traffic_cars.txt"
    about.write_bytes(README.encode("ascii"))
    return [*paths, about]
