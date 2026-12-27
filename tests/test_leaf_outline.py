"""Leaf cards cut to the leaves on them: nothing that shows goes, and what's left lies where it did."""

import numpy as np
import pytest
import shapely
from PIL import Image

from mapcreator.core import leaf_outline, sprites, treefx


def _area(g) -> float:
    p = g.pos[g.tri]
    return float(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2)


def _card(uv=(0.0, 0.0, 1.0, 1.0)):
    u0, v0, u1, v1 = uv
    return treefx.Geometry(np.array([[0.0, 2, 0], [2, 2, 0], [2, 0, 0], [0, 0, 0]]), np.tile([0.0, 0, 1], (4, 1)),
                           np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]]), np.array([[0, 2, 1], [0, 3, 2]]))


@pytest.mark.parametrize("cell", range(sprites.LEAF_GRID ** 2))
def test_every_leaf_on_a_card_is_inside_its_outline(cell):
    rect = sprites.leaf_uv_cell(cell)
    levels = leaf_outline._alphas(sprites.leaf_sprays())
    shape = leaf_outline.outline(levels, rect)
    assert len(shape) <= leaf_outline.SIDES and shape.min() >= 0 and shape.max() <= 1
    outline = shapely.Polygon(shape)
    assert outline.is_valid and outline.area < 0.75
    u0, v0, u1, v1 = rect
    for level, alpha in enumerate(levels):
        h, w = alpha.shape
        row, col = np.nonzero(alpha > (leaf_outline.ANY_LEAF if level == 0 else leaf_outline.SPREAD_LEAF))
        x, y = ((col + 0.5) / w - u0) / (u1 - u0), ((row + 0.5) / h - v0) / (v1 - v0)
        here = (x > 0) & (x < 1) & (y > 0) & (y < 1)
        assert here.any() and shapely.contains_xy(outline.buffer(1e-9), x[here], y[here]).all(), level


@pytest.mark.parametrize("name", ["euc_tall", "wattle", "myrtle", "pine", "orchard_tree"])
def test_a_tree_loses_a_third_of_its_card_area_and_nothing_else(name):
    model = treefx.model(name)
    before = model.box, treefx.trunk_radius(model)
    cut = treefx.written(model)
    for lod, (old, new) in enumerate(zip(model.lods, cut, strict=True)):
        assert new["bark"] is old["bark"]
        if lod == len(cut) - 1:
            assert new["leaves"] is old["leaves"]
            continue
        assert _area(new["leaves"]) < 0.72 * _area(old["leaves"])
        assert len(new["leaves"].tri) == 2 * len(old["leaves"].tri)
        assert len(new["leaves"].pos) <= 1.5 * len(old["leaves"].pos)
        assert np.allclose(np.linalg.norm(new["leaves"].nrm, axis=1), 1)
    # The trees' sizes and places go by the model, which keeps its square cards.
    assert (model.box, treefx.trunk_radius(model)) == before


def test_a_cut_card_wears_its_picture_as_before():
    """Every new corner has the place and the piece of the picture it had on the square card, and faces the same way."""
    rect = sprites.leaf_uv_cell(5)
    g = _card(rect)
    new = leaf_outline.trimmed(g, sprites.leaf_sprays)
    u0, v0, u1, v1 = rect
    x, y = (new.uv[:, 0] - u0) / (u1 - u0), (new.uv[:, 1] - v0) / (v1 - v0)
    assert np.allclose(new.pos, np.column_stack([2 * x, 2 - 2 * y, np.zeros(len(x))]), atol=1e-9)
    facing = np.cross(new.pos[new.tri[:, 1]] - new.pos[new.tri[:, 0]], new.pos[new.tri[:, 2]] - new.pos[new.tri[:, 0]])
    assert (facing[:, 2] > 0).all() and np.array_equal(new.nrm, np.tile([0.0, 0, 1], (len(x), 1)))
    # Drawn mirrored, the picture is cut on the other side.
    mirrored = leaf_outline.trimmed(_card((u1, v0, u0, v1)), sprites.leaf_sprays)
    assert np.isclose(_area(mirrored), _area(new)) and np.allclose(sorted(mirrored.pos[:, 0]), sorted(2 - new.pos[:, 0]))


def test_what_isnt_a_square_card_stays():
    strip = treefx.model(treefx.TREE_FERN).lods[0]["fronds"]
    assert leaf_outline.trimmed(strip, sprites.frond) is strip
    full = Image.new("RGBA", (64, 64), (60, 90, 40, 255))
    whole = _card()
    assert leaf_outline.trimmed(whole, lambda: full) is whole
    empty = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    assert leaf_outline.trimmed(whole, lambda: empty) is whole
    # A strip beside a card: the card is cut, the strip keeps its corners.
    dot = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    dot.paste((60, 90, 40, 255), (16, 16, 48, 48))
    spare = np.array([[5.0, 0, 0], [6, 0, 0], [6, 1, 0]])
    mixed = treefx.Geometry(np.vstack([spare, whole.pos]), np.tile([0.0, 0, 1], (7, 1)),
                            np.vstack([np.zeros((3, 2)), whole.uv]), np.vstack([[[0, 1, 2]], whole.tri + 3]))
    new = leaf_outline.trimmed(mixed, lambda: dot)
    assert np.isclose(_area(new), 0.5 + 1.0, atol=0.15)
    assert {tuple(p) for p in spare} <= {tuple(p) for p in new.pos[new.tri[-1]]}
