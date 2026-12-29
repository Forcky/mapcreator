"""Streets paved in stone setts, concrete blocks or bricks, where OpenStreetMap's `surface` says so.

They have no painted lines (`section.RunSection`), and none of an asphalt road's wear (`core.road_wear`). They're as smooth
and as grippy as asphalt to drive on: only their look is different. The pictures (`textures`) are laid on the ground as a
map is, metre for metre, so a side road's setts meet the main road's without a join.

Round and unsquared stones (`unhewn_cobblestone`) are drawn as setts too.
"""

from __future__ import annotations

import numpy as np

from mapcreator.core.scene import Mesh
from mapcreator.core.usual_roads import PAVING

TILE_M = 2.0  # of each picture, both ways
KINDS = ("", "setts", "blocks", "bricks")  # a station's or a road's paving; "" for asphalt or a loose road
MATERIALS = {k: f"road_{k}" for k in KINDS if k}  # each kind's material, and its picture's name
SURFACES = {"sett": "setts", "cobblestone": "setts", "unhewn_cobblestone": "setts", "paving_stones": "blocks",
            "bricks": "bricks", "brick": "bricks"}
MIN_RUN_M = 8.0  # a shorter stretch is as the longer one beside it


def kind(tags: dict) -> str:
    """How a road is paved, of KINDS. A `surface` may carry a size (`paving_stones:30`), as OSM's wiki has it."""
    return tags.get(PAVING) or SURFACES.get(str(tags.get("surface") or "").strip().lower().partition(":")[0], "")


def quads(paving: np.ndarray) -> np.ndarray:
    """The paving (an index into KINDS) between each row and the next, from each row's: 0 where the two differ."""
    paving = np.asarray(paving)
    return np.where(paving[:-1] == paving[1:], paving[:-1], 0)


def uv(positions: np.ndarray) -> np.ndarray:
    return (np.asarray(positions, float)[:, [0, 2]] / TILE_M).astype(np.float32)


def lay(meshes: list[Mesh]) -> list[Mesh]:
    """The meshes in MATERIALS with their picture laid metre for metre, in place."""
    for m in meshes:
        if m.material in MATERIALS.values():
            m.uvs = uv(m.positions)
    return meshes
