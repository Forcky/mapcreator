"""A circuit's start/finish line: a chequered band painted across the road at its first timing gate.

Drawn only, with no surface of its own, PAINT_LIFT_M over the road it follows. Each layout's line is at its own gate
(`layout.gate_distances`), so it goes in that layout's KN5 alone, as the rally stage boards of a road with two ends do
(`core.stage_boards`).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from mapcreator.core.layout import RoadModel
from mapcreator.core.scene import LocalFrame, Material, Mesh

MESH = "STARTLINE_0"
MATERIAL = "startline"
TEXTURE = "startline"
SQUARE_M = 0.5
ROWS = 2  # of squares, along the road
EDGE_M = 0.2  # the paint stops this far inside each edge of the road
PAINT_LIFT_M = 0.015
WHITE, BLACK = (226, 226, 220), (38, 38, 40)  # worn road paint, not pure white and black
PROPERTIES = {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.06, "ksSpecularEXP": 28.0}  # as the road's
TEXTURE_PX = 256


def texture() -> Image.Image:
    """Two squares by two, which repeat across the road."""
    half = TEXTURE_PX // 2
    im = Image.new("RGB", (TEXTURE_PX, TEXTURE_PX), WHITE)
    im.paste(BLACK, (half, 0, TEXTURE_PX, half))
    im.paste(BLACK, (0, half, half, TEXTURE_PX))
    return im


def materials() -> dict[str, Material]:
    return {MATERIAL: Material(MATERIAL, TEXTURE, properties=dict(PROPERTIES))}


def mesh(road: RoadModel, frame: LocalFrame, d: float) -> Mesh:
    """The band across `road`, its middle `d` metres along the layout."""
    half = ROWS * SQUARE_M / 2
    # A row at every station of the road between its ends too, where the road's own surface can bend.
    along = np.unique(np.concatenate([[d - half, d + half], np.arange(np.ceil(d - half), d + half)]))
    pos, uv, nrm = [], [], []
    for x in along:
        p = road.at(float(x))
        left = np.array([-np.sin(p["heading"]), np.cos(p["heading"])])
        for off in (p["half_left"] - EDGE_M, 0.0, -(p["half_right"] - EDGE_M)):
            e, n = np.array([p["e"], p["n"]]) + left * off
            slope = p["slope_left"] if off >= 0 else p["slope_right"]
            pos.append(frame.to_ac(e, n, p["z"] - slope * abs(off) + PAINT_LIFT_M))
            uv.append((off / (2 * SQUARE_M), (x - d + half) / (2 * SQUARE_M)))
            nrm.append((0.0, 1.0, 0.0))
    pos = np.array(pos, dtype=float)
    tri = []
    for r in range(len(along) - 1):
        for c in range(2):
            a = 3 * r + c
            tri += [(a, a + 1, a + 4), (a, a + 4, a + 3)]
    tri = np.array(tri, dtype=np.int64)
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    down = np.cross(p1 - p0, p2 - p0)[:, 1] < 0
    tri[down] = tri[down][:, ::-1]
    return Mesh(MESH, MATERIAL, pos.astype(np.float32), np.array(nrm, np.float32), np.array(uv, np.float32), tri)
