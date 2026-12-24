"""Lips: the steep edge up to the grass on the inside of a corner, which keeps cars from cutting it.

Only where the venue's facts say so (`inside_lips`); no rule adds one. The seal turns up steeply past the road's edge
line, `width_m` wide and `rise_m` high, with a pale worn edge at its back. The grass behind climbs on by `bank_rise_m`
over `bank_m`, then eases down to the ground, or runs into it where the ground is as high. Elevation data 2 m to a cell
can't show an edge this narrow, so its shape is an estimate. The ends come up over TAPER_M.

What's drawn is what's driven: the seal is run-off (`1RUNOFF_LIP_##`, not valid track) and the bank is grass
(`1GRASS_LIP_##`).
"""

from __future__ import annotations

import numpy as np
import shapely
from PIL import Image

from mapcreator.core.mesh import _grid_triangles, _mesh, _vertex_normals, race_verge_uv
from mapcreator.core.race import Built, Context, Venue
from mapcreator.core.race.ripple_strips import CONCRETE, PAINT, TUCK_M, TUCK_SINK_M, _edge, _rows
from mapcreator.core.scene import Material
from mapcreator.core.textures import tileable_noise

SHAPE = {"width_m": 0.4, "rise_m": 0.18, "bank_m": 1.6, "bank_rise_m": 0.25}  # estimates
TAPER_M = 5.0
BACK_RUN = 4.0  # the back of the bank falls by one in this many...
BACK_MIN_M, BACK_MAX_M = 0.5, 4.0
INSIDE_SHARE = 0.8  # ...and stops within this much of the way to the bend's centre
SINK_M = 0.02
LOOK = "kerb_lip"
SEAL = (74, 74, 76)
WORN = 0.86  # from here to the back of the seal is its worn edge
TILE_M = 2.0


def plan(venue: Venue, ctx: Context) -> list[dict]:
    records = []
    for f in venue.facts.get("inside_lips") or []:
        i = int(np.argmin(np.hypot(*(ctx.xy - np.asarray(f["xy"], dtype=float).reshape(2)).T)))
        records.append({"side": "L" if ctx.curvature[i] > 0 else "R", "from_m": float(ctx.s[i] - f["before_m"]),
                        "to_m": float(ctx.s[i] + f["after_m"]), **{k: f.get(k, v) for k, v in SHAPE.items()},
                        "source": f["source"], "licence": f["licence"], "estimated": f["estimated"]})
    return records


def _lip(r: dict, i: int, ctx: Context):
    """The seal's mesh, the bank's mesh, and the ground they cover."""
    d = _rows(r, ctx)
    e, n, h, out = _edge(r["side"], d, ctx)
    along = d - d[0]
    full = np.clip(np.minimum(along, along[-1] - along) / min(TAPER_M, along[-1] / 2), 0.0, 1.0)

    def ground(off):
        g = np.asarray(ctx.ground(e + out[:, 0] * off, n + out[:, 1] * off), dtype=float)
        return np.where(np.isfinite(g), g, h)

    at = np.mod(d, ctx.length)
    half = ctx.half_left if r["side"] == "L" else ctx.half_right
    bend = np.interp(at, ctx.s, ctx.curvature) * (1.0 if r["side"] == "L" else -1.0)
    room = INSIDE_SHARE * (1.0 / np.maximum(bend, 1e-3) - np.interp(at, ctx.s, half))  # the rows meet at the centre

    width = r["width_m"] * np.maximum(full, 0.25)
    crest = np.minimum(width + r["bank_m"] * np.maximum(full, 0.25), room)
    lip = np.maximum(h + r["rise_m"] * full, ground(width))
    top = np.maximum(lip + r["bank_rise_m"] * full, ground(crest))
    back = np.full(len(d), BACK_MIN_M)
    for _ in range(8):
        back = np.clip(BACK_RUN * (top + SINK_M - ground(crest + back)), BACK_MIN_M, BACK_MAX_M)
        back = np.minimum(back, np.maximum(room - crest, 0.05))
    foot = crest + back
    offs = np.column_stack([np.full(len(d), -TUCK_M), np.zeros(len(d)), width, crest, foot])
    hs = np.column_stack([h - TUCK_SINK_M, h, lip, top, ground(foot) - SINK_M])
    es, ns = e[:, None] + out[:, :1] * offs, n[:, None] + out[:, 1:] * offs
    ac = ctx.frame.to_ac(es, ns, hs)

    seal = _mesh(f"1RUNOFF_LIP_{i:02d}", LOOK, ac[:, :3].reshape(-1, 3), _grid_triangles(len(d), 3),
                 np.column_stack([np.repeat(along / TILE_M, 3), np.tile([0.0, 0.0, 1.0], len(d))]))
    grass, tri = ac[:, 2:].reshape(-1, 3), _grid_triangles(len(d), 3)
    normals = np.array(_vertex_normals(grass, tri), dtype=float)
    normals[2::3] = _ground_normals(ground, foot, out)  # lit as the ground it runs into, or its foot shows as a line
    bank = _mesh(f"1GRASS_LIP_{i:02d}", "grass", grass, tri, race_verge_uv(grass), normals)
    ring = np.concatenate([np.column_stack([es[:, 1], ns[:, 1]]), np.column_stack([es[:, 4], ns[:, 4]])[::-1]])
    return [seal, bank], shapely.make_valid(shapely.Polygon(ring))


def _ground_normals(ground, off, out, step: float = 0.5) -> np.ndarray:
    """The ground's own normals at `off` metres out from each row, in the game's axes."""
    slope = (ground(off + step) - ground(off - step)) / (2 * step)
    up = np.column_stack([-slope * out[:, 0], np.ones(len(out)), slope * out[:, 1]])
    return up / np.linalg.norm(up, axis=1)[:, None]


def texture(size: int = 256, seed: int = 173) -> Image.Image:
    """Worn seal, and across the top of the picture's end a pale broken edge."""
    grain = tileable_noise(size, 0.4, seed)[..., None]
    a = np.array(SEAL) * (0.85 + 0.3 * grain)
    edge = round(WORN * size)
    a[edge:] = np.array(CONCRETE) * 1.35 * (0.85 + 0.2 * grain[edge:])
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def build(records: list[dict], ctx: Context) -> Built:
    built, zones = Built(records=records), []
    for i, r in enumerate(records, 1):
        meshes, zone = _lip(r, i, ctx)
        built.meshes += meshes
        zones.append(zone)
    if records:
        built.materials[LOOK] = Material(LOOK, texture=LOOK, properties=PAINT)
        built.textures[LOOK] = texture()
        built.zones = shapely.union_all(zones)
    return built
