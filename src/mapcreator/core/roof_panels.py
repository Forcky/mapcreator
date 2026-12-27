"""Solar panels on the roofs of houses.

More than a third of Australian homes have them, over half in Queensland, South Australia and Western Australia, and hardly any
of it is mapped: OpenStreetMap has 8,000 buildings' (14 Dec 2026). So they're made up, from what those show:

- **How many** (`ARRAY_SHARES`, `AREA_M2`) and **which way they face** (`FACING`) are measured on the 6,511 mapped ones of 90 to
  500 m2, a house's size: six in ten have one array and a quarter two, 22 m2 of panels seen from above in the middle case, and
  58 in 100 arrays are on the north, north-east or north-west of the house.
- **Which houses:** a share by state (`SHARES`), drawn by the house's own place, so it's the same from every road and takes no
  draw from the build's. It's the share of homes with them (from 58% in South Australia to 27% in Tasmania: the Clean Energy
  Regulator's counts of systems, as Solar Calculator listed them in Nov 2026), over the share of homes that are houses (2021
  Census), less a tenth for systems that replaced another or are on a business. Around Camira, near Ipswich, where OSM has
  nearly every one, it's 8 in 10.

An array is whole panels, one to three rows of them, upright on the slope, in the widest place clear of the roof's edges. A roof
too steep, too flat or too small for MIN_PANELS has none. Each array is ten triangles, RAISED_M off the roof.
"""

from __future__ import annotations

import numpy as np
import shapely
from PIL import Image, ImageDraw

SHARES = {"qld": 0.67, "sa": 0.67, "wa": 0.58, "act": 0.53, "nsw": 0.49, "vic": 0.40, "nt": 0.36, "tas": 0.27}
ARRAY_SHARES = (0.62, 0.25, 0.13)
AREA_AT = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
AREA_M2 = (5.6, 8.4, 12.3, 22.1, 33.1, 48.1, 64.9)  # a house's panels in all, from above, at those shares of the houses
FACING = (0.23, 0.17, 0.12, 0.06, 0.05, 0.07, 0.13, 0.18)  # N, NE, E, SE, S, SW, W, NW

PANEL_M = (1.13, 1.76)  # across and down the slope: the usual 440 W panel, 1134 x 1762 mm
EDGE_M = 0.3  # clear of the ridge, the hips and the gutter
RAISED_M = 0.12
MOST_ROWS = 3
MIN_PANELS = 3
SLOPE = (np.tan(np.radians(5.0)), np.tan(np.radians(45.0)))
STEP_M = 0.4
SHORT = 0.5  # what didn't fit goes on another face, if it's more than this share of them
WITHIN_M = 250.0  # of the route: further off they're a few pixels

ATTRIBUTION_NOTE = ("The solar panels on houses' roofs are made up: about as many houses have them as in this state, and which "
                    "ones do is a guess.")
MATERIAL = "solar_panel"
KN5_PROPERTIES = {"ksAmbient": 0.3, "ksDiffuse": 0.4, "ksSpecular": 0.7, "ksSpecularEXP": 80.0}


def share(jurisdiction: str) -> float:
    return SHARES.get(jurisdiction, 0.0)


def draws(poly: shapely.Polygon) -> np.ndarray:
    """A house's own draws, by where it stands: whether it has any, how much, how many arrays, then a face's each."""
    c = poly.centroid
    return np.random.default_rng([11, round(abs(c.x) * 10), round(abs(c.y) * 10)]).random(3 + 24)


def _faces(tri: np.ndarray) -> list[tuple[shapely.Polygon, np.ndarray, np.ndarray]]:
    """The roof's sloping faces: each one's outline from above, the way it falls (a unit vector) and its plane (h = a e + b n
    + c), largest first."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ok = np.abs(n[:, 2]) > 1e-6
    tri, n = tri[ok], n[ok]
    grade = -n[:, :2] / n[:, 2:]
    level = tri[:, 0, 2] - (grade * tri[:, 0, :2]).sum(axis=1)
    out = []
    left = np.ones(len(tri), bool)
    for k in np.argsort(-np.abs(n[:, 2])).tolist():
        steep = np.hypot(*grade[k])
        if not left[k] or not SLOPE[0] <= steep <= SLOPE[1]:
            continue
        same = left & (np.hypot(*(grade - grade[k]).T) < 0.02)
        same &= np.abs(tri[:, 0] @ np.append(grade[k], -1.0) + level[k]) < 0.05
        left &= ~same
        whole = shapely.union_all(shapely.polygons(tri[same][:, :, :2]))
        out += [(p, -grade[k] / steep, np.append(grade[k], level[k])) for p in shapely.get_parts(whole)
                if p.geom_type == "Polygon"]
    return sorted(out, key=lambda f: -f[0].area)


def _best(face: shapely.Polygon, down: np.ndarray, steep: float, most: int) -> tuple[int, int, float, float] | None:
    """The array that suits a face: its rows and columns, and its middle across the slope and its top down it (metres in plan,
    in the slope's own axes). As many panels as fit up to `most`, in the fewest rows, near the ridge."""
    across = np.array([-down[1], down[0]])
    turned = shapely.transform(face, lambda p: np.column_stack([p @ across, p @ down])).buffer(-EDGE_M, join_style="mitre")
    if turned.is_empty:
        return None
    u0, v0, u1, v1 = turned.bounds
    wide, deep = PANEL_M[0], PANEL_M[1] / np.hypot(1.0, steep)
    found = None
    for rows in range(1, MOST_ROWS + 1):
        for v in np.arange(v0, v1 - rows * deep + 1e-6, STEP_M):
            band = shapely.box(u0 - 1.0, v, u1 + 1.0, v + rows * deep)
            shut = sorted((b[0], b[2]) for b in shapely.bounds(shapely.get_parts(band.difference(turned))).tolist())
            at, room = u0 - 1.0, (0.0, 0.0)
            for a, b in shut:
                if a - at > room[1] - room[0]:
                    room = (at, a)
                at = max(at, b)
            columns = min(int((room[1] - room[0]) / wide + 1e-6), -(-most // rows))
            if columns < 2 or rows * columns < MIN_PANELS:
                continue
            if found is None or min(rows * columns, most) > min(found[0] * found[1], most):
                found = (rows, columns, (room[0] + room[1]) / 2, float(v))
    return found


def arrays(tri: np.ndarray, drawn: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, int, int]]:
    """The arrays on a roof of triangles (n, 3, 3) (easting, northing, height), for a house's `draws`: each one's corners (top
    left, top right, bottom right, bottom left, seen up the slope), the slope's normal, its columns and its rows."""
    faces = _faces(np.asarray(tri, float).reshape(-1, 3, 3))[:len(drawn) - 3]
    if not faces:
        return []
    want = whole = float(np.interp(drawn[1], AREA_AT, AREA_M2))
    count = 1 + int(np.searchsorted(np.cumsum(ARRAY_SHARES)[:-1], drawn[2], side="right"))
    # A face's chance is its way's share: taken in the order of u ** (1 / weight), as a draw without putting back.
    turn = [int(np.round(np.degrees(np.arctan2(*f[1])) / 45.0)) % 8 for f in faces]
    order = np.argsort([-u ** (1.0 / FACING[t]) for u, t in zip(drawn[3:], turn)])
    out = []
    for k in order.tolist():
        face, down, plane = faces[k]
        steep = float(np.hypot(*plane[:2]))
        each = PANEL_M[0] * PANEL_M[1] / np.hypot(1.0, steep)
        got = _best(face, down, steep, max(int(round(want / each / max(count - len(out), 1))), MIN_PANELS))
        if got is None:
            continue
        rows, columns, mid, top = got
        across = np.array([-down[1], down[0]])
        half, deep = columns * PANEL_M[0] / 2, rows * PANEL_M[1] / np.hypot(1.0, steep)
        flat = np.array([across * u + down * v for u, v in ((mid + half, top), (mid - half, top), (mid - half, top + deep),
                                                           (mid + half, top + deep))])
        up = np.append(-plane[:2], 1.0) / np.hypot(1.0, steep)
        out.append((np.column_stack([flat, flat @ plane[:2] + plane[2]]), up, columns, rows))
        want -= rows * columns * each
        if want < MIN_PANELS * each or len(out) == len(ARRAY_SHARES) or len(out) >= count and want < SHORT * whole:
            break
    return out


def draw(builder, tri: np.ndarray, drawn: np.ndarray, ac, ac_dir) -> int:
    """Put a roof's arrays into a mesh (`buildings._Builder`); how many."""
    made = arrays(tri, drawn)
    for corners, up, columns, rows in made:
        top = corners + up * RAISED_M
        a, b, c, d = (ac(*p) for p in top)
        builder.quad(a, b, c, d, ac_dir(*up), [(0, 0), (columns, 0), (columns, rows), (0, rows)])
        for i in range(4):  # the edges, down to the roof, on the frame's strip of the texture
            j = (i + 1) % 4
            out = np.cross(up, corners[i] - corners[j])
            out = out / np.linalg.norm(out)
            if out @ (corners[i] - corners.mean(axis=0)) < 0:
                out = -out
            builder.quad(ac(*corners[i]), ac(*corners[j]), ac(*top[j]), ac(*top[i]), ac_dir(*out), [(0, 0)] * 4)
    return len(made)


def texture() -> Image.Image:
    """One panel: black cells under glass, a hair of light between them, in a thin dark frame."""
    w, h = 128, 256
    im = Image.new("RGB", (w, h), (20, 24, 34))
    d = ImageDraw.Draw(im)
    for i in range(1, 6):
        d.line([(round(i * w / 6), 0), (round(i * w / 6), h)], fill=(40, 46, 60))
    for i in range(1, 12):
        d.line([(0, round(i * h / 12)), (w, round(i * h / 12))], fill=(34, 40, 53), width=2 if i == 6 else 1)
    d.rectangle([0, 0, w - 1, h - 1], outline=(96, 100, 106), width=3)
    return im
