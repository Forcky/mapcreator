"""Parked cars: four plain shapes in seven colours, for car parks (`core.car_parks`).

Nobody's car: the shapes are about the size of a mid-size sedan, a small hatch, an SUV and a dual-cab ute, with no badge,
name or number plate. The shares are South Australia's, from "Registered Vehicles by Colour"
at 30 June 2026 (Department for Infrastructure and Transport, CC BY 4.0), 1.46 million cars. White is 35% of them, silver
16%, grey 15%, blue and black 10% each, red 8% and green 2%; wagons, SUVs among them, are 42%, sedans 41% and utes 17%. It
counts hatches as sedans, so how those split is an estimate.

A car is at most 200 vertices in one material (`MATERIAL`), its paint, glass and lights drawn on one texture that
every car shares. It's lofted through cross-sections as the police cars are (`core.police_car.Body`), with fewer points. Its
own frame is theirs too: x to its right, y up, z forward, the origin on the ground under its middle.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from mapcreator.core.police_car import SEDAN, SUV, Body, Station

MATERIAL = "parked_car"
PROPS = {"ksAmbient": 0.45, "ksDiffuse": 0.5, "ksSpecular": 0.15, "ksSpecularEXP": 40.0}

_BAR = {"bar": (0.0, 0.0, 0.0), "bar_z": 0.0}
HATCH = Body(
    "hatch",
    (Station(2.18, 0.76, 0.30, 0.68), Station(2.08, 0.86, 0.26, 0.76), Station(1.80, 0.89, 0.22, 0.84),
     Station(1.05, 0.895, 0.20, 0.95), Station(0.20, 0.895, 0.20, 0.97, 1.44, 0.62),
     Station(-1.35, 0.895, 0.20, 1.02, 1.41, 0.60), Station(-1.95, 0.88, 0.24, 1.05), Station(-2.18, 0.80, 0.32, 0.92)),
    axles=(1.32, -1.32), wheel_r=0.32, tyre_w=0.21, **_BAR)
UTE = Body(
    "ute",
    (Station(2.62, 0.82, 0.42, 0.86), Station(2.50, 0.91, 0.38, 0.98), Station(2.15, 0.925, 0.36, 1.08),
     Station(1.25, 0.925, 0.36, 1.14), Station(0.55, 0.925, 0.36, 1.16, 1.80, 0.70),
     Station(-0.75, 0.925, 0.36, 1.18, 1.79, 0.68), Station(-1.00, 0.925, 0.36, 1.18), Station(-2.55, 0.925, 0.42, 1.18),
     Station(-2.65, 0.90, 0.46, 1.16)),
    axles=(1.72, -1.36), wheel_r=0.39, tyre_w=0.25, **_BAR)
BODIES = (SEDAN, HATCH, SUV, UTE)
BODY_SHARES = (0.16, 0.25, 0.42, 0.17)
TRAY = {"ute": (-1.0, -2.55)}  # an open tray's floor is dark

# (paint, share).
COLOURS = (((226, 226, 223), 0.37), ((168, 172, 176), 0.17), ((96, 100, 106), 0.15), ((34, 36, 40), 0.10),
           ((38, 66, 118), 0.10), ((142, 28, 30), 0.08), ((46, 78, 58), 0.03))
GLASS, DARK, TRIM, LAMP, TAIL = (30, 36, 42), (22, 23, 25), (44, 46, 48), (222, 226, 228), (150, 22, 24)

SIZE = 1024
_SIDE = (SIZE // len(BODIES), 92)  # a side view's cell in pixels, one a body across and one a colour down
_END = (SIZE // (2 * len(BODIES)), 48)  # and a front's or a rear's
_SWATCH_Y = len(COLOURS) * (_SIDE[1] + _END[1])
_SWATCH = 40
_FLAT = ("glass", "dark", "wheel", *(f"paint{k}" for k in range(len(COLOURS))))
_MARGIN = 0.06
WHEEL_SIDES = 8
TALLEST_M = 1.8


def _cell(name: str, body: int = 0, colour: int = 0) -> tuple[int, int, int, int]:
    if name == "side":
        x, y = body * _SIDE[0], colour * _SIDE[1]
        return x, y, x + _SIDE[0], y + _SIDE[1]
    if name in ("front", "rear"):
        x, y = (2 * body + (name == "rear")) * _END[0], len(COLOURS) * _SIDE[1] + colour * _END[1]
        return x, y, x + _END[0], y + _END[1]
    x = _FLAT.index(name) * _SWATCH
    return x, _SWATCH_Y, x + _SWATCH, _SWATCH_Y + _SWATCH


def _side_uv(b: int, c: int, y, z) -> np.ndarray:
    """A side view's pixel for a height and a distance forward: the front is on the right."""
    body, (x0, y0, x1, y1) = BODIES[b], _cell("side", b, c)
    half = body.length / 2 + _MARGIN
    return np.stack([x0 + (np.asarray(z) + half) / (2 * half) * (x1 - x0),
                     y1 - (np.asarray(y) + _MARGIN) / (body.roof + 2 * _MARGIN) * (y1 - y0)], axis=-1)


def _end_uv(b: int, c: int, end: str, x, y) -> np.ndarray:
    body, (x0, y0, x1, y1) = BODIES[b], _cell(end, b, c)
    half = body.width / 2 + _MARGIN
    top = max(s.belt for s in body.stations) + _MARGIN
    return np.stack([x0 + (np.asarray(x) + half) / (2 * half) * (x1 - x0),
                     y1 - np.asarray(y) / top * (y1 - y0)], axis=-1)


@lru_cache(maxsize=None)
def model(b: int, c: int, far: bool = False,
          wheels: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A car of body `b` in colour `c`: positions, normals, texture coordinates and triangles, in its own frame. `far`: with
    about a third of the triangles, for one that's never seen from near by. `wheels`: False leaves them out, for a car
    whose wheels turn."""
    body = BODIES[b]
    st = body.stations
    if far:
        roofed = [s.roof is not None for s in st]
        st = [s for k, s in enumerate(st) if k in (0, len(st) - 1) or any(roofed[max(0, k - 1):k + 2])]
    pos, uv, faces, groups = [], [], [], []
    above = []  # the faces of the bonnet, roof, boot and glass

    def quad(pts, uvs, group=None) -> None:
        k = len(pos)
        pos.extend(pts)
        uv.extend(uvs)
        faces.extend([(k, k + 1, k + 2), (k, k + 2, k + 3)] if len(pts) == 4 else [(k, k + 1, k + 2)])
        groups.extend([group] * len(pts))

    def flat(name: str, n: int):
        x0, y0, x1, y1 = _cell(name)
        return [((x0 + x1) / 2, (y0 + y1) / 2)] * n

    def ring(s: Station) -> list[tuple[float, float]]:  # half a cross-section, from the sill up: (x, y)
        waist = s.sill + 0.62 * (s.belt - s.sill)
        out = [(s.half_w - 0.05, s.sill), (s.half_w, waist), (s.half_w - 0.05, s.belt)]
        out = out[::2] if far else out
        return out + [(s.roof_half_w, s.roof) if s.roof is not None else out[-1]]

    for k, (f, r) in enumerate(zip(st[:-1], st[1:])):
        rf, rr = ring(f), ring(r)
        for side in (1.0, -1.0):
            for j in range(len(rf) - 1):
                pts = [(side * rf[j][0], rf[j][1], f.z), (side * rr[j][0], rr[j][1], r.z),
                       (side * rr[j + 1][0], rr[j + 1][1], r.z), (side * rf[j + 1][0], rf[j + 1][1], f.z)]
                keep = [p for i, p in enumerate(pts) if p not in pts[:i]]
                if len(keep) >= 3:
                    part = "low" if j < len(rf) - 2 else "top"
                    quad(keep, [_side_uv(b, c, p[1], p[2]) for p in keep], f"side{side:+.0f}{part}")
        (xf, yf), (xr, yr) = rf[-1], rr[-1]
        top = [(xf, yf, f.z), (-xf, yf, f.z), (-xr, yr, r.z), (xr, yr, r.z)]
        glass = (f.roof is None) != (r.roof is None)
        tray = body.name in TRAY and f.z <= TRAY[body.name][0] and r.z >= TRAY[body.name][1]
        quad(top, flat("glass" if glass else "dark" if tray else f"paint{c}", 4), None if glass else "top")
        above.extend((len(faces) - 2, len(faces) - 1))
    for s, end in ((st[0], "front"), (st[-1], "rear")):
        half = ring(s)[:-1]
        for (xa, ya), (xb, yb) in zip(half[:-1], half[1:]):
            pts = [(-xa, ya, s.z), (xa, ya, s.z), (xb, yb, s.z), (-xb, yb, s.z)]
            quad(pts, [_end_uv(b, c, end, p[0], p[1]) for p in pts])
    # The floor pan's sides and ends, dark, so the far wheels and the light behind don't show under the sills.
    low, half = min(s.sill for s in st) - 0.02, body.width / 2 - 0.16
    z0, z1 = st[0].z - 0.12, st[-1].z + 0.12
    pan = [(half, z0), (half, z1), (-half, z1), (-half, z0)]
    for (xa, za), (xb, zb), high in zip(pan, pan[1:] + pan[:1], (0.12, st[-1].sill - low, 0.12, st[0].sill - low)):
        quad([(xa, low - 0.06, za), (xb, low - 0.06, zb), (xb, low + high, zb), (xa, low + high, za)], flat("dark", 4))
    sides = 5 if far else WHEEL_SIDES
    theta = np.linspace(0, 2 * np.pi, sides + 1)[:-1] - np.pi / 2 + (0 if far else np.pi / sides)
    x0, y0, x1, y1 = _cell("wheel")
    for z in body.axles if wheels else ():
        for side in (1.0, -1.0):
            at = len(pos)
            out = side * (body.width / 2 + 0.005)
            rim = np.column_stack([np.sin(theta), np.cos(theta)])
            for q in rim:
                pos.append((out, body.wheel_r + q[0] * body.wheel_r, z + q[1] * body.wheel_r))
                uv.append(((x0 + x1) / 2 + q[1] * 0.46 * (x1 - x0), (y0 + y1) / 2 - q[0] * 0.46 * (y1 - y0)))
                groups.append(None)
            faces.extend((at, at + i, at + i + 1) for i in range(1, sides - 1))
            for ang in () if far else (0.0, np.pi):  # the tread seen from in front and from behind
                zt = z + np.cos(ang) * body.wheel_r * 0.93
                inner, high = out - side * body.tyre_w, 2 * body.wheel_r * 0.8
                quad([(out, 0.0, zt), (inner, 0.0, zt), (inner, high, zt), (out, high, zt)], flat("dark", 4))
    p, t = np.array(pos, float), np.array(faces, np.int64)
    middle = np.array([0.0, 0.55 * body.roof, 0.0])
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    out = p[t].mean(axis=1) - middle
    out[:, 2] *= 0.35  # a car is longer than it's wide: a side's outward is sideways, not to its end
    ends = np.abs(n[:, 2]) > 0.8 * np.linalg.norm(n, axis=1)
    towards = np.where(ends, n[:, 2] * out[:, 2], n[:, 0] * out[:, 0] + n[:, 1] * out[:, 1])
    towards[above] = n[above, 1]  # a low nose is under the car's middle, and still faces up
    n[towards < 0] *= -1
    t[towards < 0] = t[towards < 0][:, ::-1]
    # Smooth over each group's shared corners; flat elsewhere.
    summed: dict = {}
    for tri, normal in zip(t, n):
        for v in tri:
            key = (groups[v], *np.round(p[v], 4)) if groups[v] is not None else int(v)
            summed[key] = summed.get(key, np.zeros(3)) + normal
    normals = np.array([summed.get((g, *np.round(q, 4)) if g is not None else k, np.array([0.0, 1.0, 0.0]))
                        for k, (g, q) in enumerate(zip(groups, p))])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    # One vertex for corners alike in every way.
    every = np.column_stack([p, normals, np.array(uv, float) / SIZE])
    _, first, same = np.unique(np.round(every, 5), axis=0, return_index=True, return_inverse=True)
    every = every[first]
    return every[:, :3], every[:, 3:6], every[:, 6:], same.ravel()[t]


def collider(b: int) -> tuple[np.ndarray, np.ndarray]:
    """A car's solid shape: a box to its belt and one round its cabin. Positions and triangles, in its own frame."""
    body = BODIES[b]
    belt = min(s.belt for s in body.stations[1:-1])
    roof = [s for s in body.stations if s.roof is not None]
    pos, tri = [], []
    for hw, y0, y1, za, zb in ((body.width / 2, 0.15, belt, body.stations[0].z, body.stations[-1].z),
                               (roof[0].roof_half_w, belt, body.roof, roof[0].z, roof[-1].z)):
        k = len(pos)
        pos += [(x, y, z) for y in (y0, y1) for x, z in ((-hw, za), (hw, za), (hw, zb), (-hw, zb))]
        for i in range(4):
            j = (i + 1) % 4
            tri += [(k + i, k + j, k + 4 + j), (k + i, k + 4 + j, k + 4 + i)]
        tri += [(k + 4, k + 5, k + 6), (k + 4, k + 6, k + 7)]
    return np.array(pos, float), np.array(tri, np.int64)


def pick(u: np.ndarray, shares) -> np.ndarray:
    """Which share each of the numbers `u` (0 to 1) falls in."""
    edges = np.cumsum(shares) / np.sum(shares)
    return np.minimum(np.searchsorted(edges, u, side="right"), len(shares) - 1)


# -- the texture -------------------------------------------------------------------------------------------------------

def texture() -> Image.Image:
    return drawn(2).resize((SIZE, SIZE), Image.Resampling.LANCZOS)  # drawn at twice the size, then scaled down


def drawn(k: int) -> Image.Image:
    """Every car's sides, ends, paint, glass and wheels, at `k` times the texture's size."""
    img = Image.new("RGB", (SIZE * k, SIZE * k), DARK)
    d = ImageDraw.Draw(img)
    for c, (paint, _) in enumerate(COLOURS):
        for b in range(len(BODIES)):
            _draw_side(d, b, c, paint, k)
            for end in ("front", "rear"):
                _draw_end(d, b, c, end, paint, k)
        x0, y0, x1, y1 = (v * k for v in _cell(f"paint{c}"))
        d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=paint)
    x0, y0, x1, y1 = (v * k for v in _cell("glass"))
    d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=GLASS)
    x0, y0, x1, y1 = (v * k for v in _cell("wheel"))
    m, r = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), (x1 - x0) / 2
    for share, fill in ((1.0, DARK), (0.68, (136, 140, 144)), (0.58, (92, 96, 100)), (0.2, (150, 154, 158))):
        d.ellipse((*(m - r * share), *(m + r * share)), fill=fill)
    for a in np.arange(5) * 2 * np.pi / 5:
        d.line((*m, *(m + 0.6 * r * np.array([np.cos(a), np.sin(a)]))), fill=(150, 154, 158), width=int(0.18 * r))
    return img


def _shade(colour, by: float):
    return tuple(int(np.clip(v * by, 0, 255)) for v in colour)


def _draw_side(d: ImageDraw.ImageDraw, b: int, c: int, paint, k: int) -> None:
    body = BODIES[b]
    x0, y0, x1, y1 = (v * k for v in _cell("side", b, c))
    d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=paint)

    def at(y, z):
        return tuple((_side_uv(b, c, y, z) * k).tolist())

    roof = [s for s in body.stations if s.roof is not None]
    before = body.stations[body.stations.index(roof[0]) - 1]
    after = body.stations[body.stations.index(roof[-1]) + 1]
    # The windows, between the pillars, under the roof's edge.
    front = (at(before.belt + 0.03, before.z - 0.28), at(roof[0].roof - 0.09, roof[0].z - 0.10))
    back = (at(roof[-1].roof - 0.09, roof[-1].z + 0.10), at(after.belt + 0.03, after.z + (0.10 if b == 3 else 0.30)))
    d.polygon([front[0], front[1], back[0], back[1]], fill=GLASS)
    middle = (roof[0].z + roof[-1].z) / 2 - 0.05
    d.line((*at(body.roof - 0.06, middle), *at(roof[0].belt, middle)), fill=_shade(paint, 0.5), width=3 * k)
    for z in (before.z - 0.12, middle, roof[-1].z - 0.08):  # the doors
        d.line((*at(roof[0].belt - 0.02, z), *at(roof[0].sill + 0.10, z)), fill=_shade(paint, 0.62), width=k)
    for z in (middle + 0.16, roof[-1].z + 0.10):  # their handles
        d.line((*at(roof[0].belt - 0.12, z), *at(roof[0].belt - 0.12, z + 0.16)), fill=_shade(paint, 0.55), width=2 * k)
    low = [at(float(body.along("sill", z)) - 0.04, z) for z in np.linspace(-body.length / 2, body.length / 2, 9)]
    high = [at(float(body.along("sill", z)) + 0.09, z) for z in np.linspace(body.length / 2, -body.length / 2, 9)]
    d.polygon(low + high, fill=TRIM)
    for z in body.axles:  # the wheels' arches
        (xa, ya), (xb, yb) = at(2 * body.wheel_r + 0.07, z - body.wheel_r - 0.07), at(-0.07, z + body.wheel_r + 0.07)
        d.ellipse((xa, ya, xb, yb), fill=DARK)
    nose, tail = body.stations[0], body.stations[-1]
    d.polygon([at(nose.belt - 0.02, nose.z), at(nose.belt + 0.04, nose.z - 0.42), at(nose.belt - 0.14, nose.z - 0.10),
               at(nose.belt - 0.15, nose.z)], fill=LAMP)
    d.polygon([at(tail.belt - 0.02, tail.z), at(tail.belt - 0.02, tail.z + 0.20), at(tail.belt - 0.20, tail.z + 0.14),
               at(tail.belt - 0.24, tail.z)], fill=TAIL)


def _draw_end(d: ImageDraw.ImageDraw, b: int, c: int, end: str, paint, k: int) -> None:
    x0, y0, x1, y1 = (v * k for v in _cell(end, b, c))
    d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=paint)
    s = BODIES[b].stations[0 if end == "front" else -1]

    def box(xa, ya, xb, yb, fill) -> None:
        (p, q), (r, t) = (_end_uv(b, c, end, x, y) * k for x, y in ((xa, yb), (xb, ya)))
        d.rectangle((min(p, r), min(q, t), max(p, r), max(q, t)), fill=fill)

    w = s.half_w
    box(-w, 0.0, w, s.sill + 0.10, TRIM)
    for side in (-1, 1):
        box(side * (w - 0.34), s.belt - 0.16, side * w, s.belt - 0.03, LAMP if end == "front" else TAIL)
    if end == "front":
        box(-w + 0.36, s.belt - 0.17, w - 0.36, s.belt - 0.05, DARK)  # the grille
        box(-w * 0.6, s.sill + 0.10, w * 0.6, s.sill + 0.20, DARK)
    else:
        box(-0.20, s.belt - 0.36, 0.20, s.belt - 0.25, (206, 206, 200))  # a blank number plate
