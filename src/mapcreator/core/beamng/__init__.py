"""BeamNG.drive's level format: a trial of a second game (`docs/beamng.md`).

Nothing here is used by an ordinary build. `pipeline.beamng_level` turns a finished track's work folder into a level.

A level is Z up in metres. Its x is ours, its y is north and its z is height, so the turn from AC's axes is a rotation
and every triangle keeps its winding.
"""

from __future__ import annotations

import uuid

import numpy as np


def from_ac(p) -> np.ndarray:
    """AC axes (x east, y up, z south) to a level's (x east, y north, z up). Points or directions."""
    p = np.asarray(p, dtype=float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1)


def persistent_id(*parts: str) -> str:
    """The id an object or a material carries, always the same for the same names."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "/".join(("mapcreator", *parts))))
