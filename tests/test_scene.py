"""Meshes in pieces the game can take (`core.scene.in_pieces`)."""

from __future__ import annotations

import numpy as np

from mapcreator.core.scene import Mesh, in_pieces


def strip(rows: int, columns: int = 9) -> Mesh:
    """A band along a road: `columns` points across at each metre, joined up from one row to the next."""
    x, z = np.meshgrid(np.arange(columns), np.arange(rows))
    pos = np.column_stack([x.ravel(), 0 * x.ravel(), z.ravel()]).astype(np.float32)
    a = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).ravel()
    tri = np.stack([a, a + columns, a + 1, a + 1, a + columns, a + columns + 1], axis=-1).reshape(-1, 3)
    up = np.tile(np.float32([0, 1, 0]), (len(pos), 1))
    return Mesh("BAND", "band", pos, up, pos[:, [0, 2]], tri, cast_shadows=False)


def corners(m: Mesh) -> np.ndarray:
    return m.positions[m.triangles]


def test_a_mesh_within_the_limit_is_left_as_it_is():
    m = strip(20)
    assert in_pieces([m]) == [m] and in_pieces([m], len(m.positions)) == [m]


def test_a_long_band_comes_apart_across_it_with_every_face_kept():
    m = strip(1000)
    pieces = in_pieces([m], 700)
    assert [p.name for p in pieces] == [f"BAND_{i}" for i in range(len(pieces))] and len(pieces) == 14
    for p in pieces:
        p.validate()
        assert len(p.positions) <= 700 and not p.cast_shadows and p.material == "band"
        assert np.allclose(p.uvs, p.positions[:, [0, 2]])
    assert np.array_equal(np.concatenate([corners(p) for p in pieces]), corners(m))
