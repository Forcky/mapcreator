"""Pictures of far trees for BeamNG.drive, drawn from all round (`core/beamng/billboards.py`)."""
import io
import json
import struct

import numpy as np
import pytest
from PIL import Image

from mapcreator.core.beamng import billboards, formats

COLOURS = {"pole": (255, 255, 255), "red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}
PICTURES = {k: Image.new("RGB", (4, 4), c) for k, c in COLOURS.items()}
PARTS = [formats.boxes("pole", [((0, 0, 5), (0.4, 0.4, 10))]), formats.boxes("red", [((2, 0, 8), (4, 0.4, 0.4))]),
         formats.boxes("green", [((0, 2, 6), (0.4, 4, 0.4))]), formats.boxes("blue", [((-2, 0, 4), (4, 0.4, 0.4))])]


@pytest.fixture(scope="module")
def signpost():
    """A white pole 10 m high, a red arm to +x at 8 m, a green one to +y at 6 m and a blue one to -x at 4 m."""
    return billboards.points(PARTS, PICTURES, 10 / 64 / billboards.FINE)


def _seen(picture, colour):
    """Which columns and rows of a picture have a colour in them."""
    on = (np.abs(picture[..., :3] - COLOURS[colour]) < 40).all(axis=-1) & (picture[..., 3] > 128)
    return np.flatnonzero(on.any(axis=0)), np.flatnonzero(on.any(axis=1))


def test_a_tree_is_seen_from_where_one_stands(signpost):
    middle = np.array([0, 0, 5.0])
    north, _ = billboards.view(signpost, np.pi / 2, middle, 5, 64)  # looking along +y, with +x on the right
    cols, rows = _seen(north, "red")
    assert cols.min() > 31 and cols.max() > 55 and rows.max() < 16  # at 8 m of 10, from the pole to the right
    assert _seen(north, "blue")[0].max() < 32
    assert len(_seen(north, "green")[0]) == 0  # behind the pole
    south, _ = billboards.view(signpost, -np.pi / 2, middle, 5, 64)
    assert _seen(south, "red")[0].max() < 32 and len(_seen(south, "green")[0]) in (2, 3, 4)  # pointing at the eye
    east, nrm = billboards.view(signpost, 0, middle, 5, 64)  # +y is on the left
    assert _seen(east, "green")[0].max() < 32
    solid = east[..., 3] > 200
    assert np.median(nrm[solid][:, 2]) > 0.99  # what's seen faces the eye


def test_no_bare_patches_and_nothing_where_there_s_nothing(signpost):
    seen, _ = billboards.view(signpost, np.pi / 2, np.array([0, 0, 5.0]), 5, 64)
    assert (seen[2:-2, 31:33, 3] == 255).all()  # the pole, all the way up
    assert (seen[:, :5, 3] == 0).all()


def test_the_empty_part_of_a_leaf_isn_t_drawn():
    leaf = np.zeros((8, 8, 4), np.uint8) + np.array([10, 200, 10, 0], np.uint8)
    leaf[:, :4, 3] = 255
    pos = np.array([[-1, 0, 0], [1, 0, 0], [1, 0, 2], [-1, 0, 2.0]])
    part = formats.Part("leaf", pos, np.tile([0, -1.0, 0], (4, 1)), np.array([[0, 1], [1, 1], [1, 0], [0, 0.0]]), np.array([[0, 1, 2], [0, 2, 3]]))
    tree = billboards.points([part], {"leaf": Image.fromarray(leaf)}, 2 / 32 / billboards.FINE)
    assert tree.pos[:, 0].max() <= 0 and (tree.rgb == [10, 200, 10]).all()
    for towards, faces in ((np.pi / 2, 1), (-np.pi / 2, -1)):  # its normal is its own from behind too, as in the game's pictures
        dots, nrm = billboards.view(tree, towards, np.array([0, 0, 1.0]), 1, 32)
        assert (nrm[dots[..., 3] > 200][:, 2] * faces > 0.99).all()


def test_smaller_sizes_keep_as_much_of_a_thin_tree():
    rng = np.random.default_rng(1)
    a = np.zeros((64, 64, 4), np.float32)
    a[rng.integers(0, 64, 300), rng.integers(0, 64, 300)] = (40, 90, 40, 1)  # needles
    made = billboards.sizes(a)
    share = [x[..., 3].mean() for x in made]
    assert [len(x) for x in made] == [64, 32, 16, 8, 4, 2] and share[0] < 0.08
    assert all(s >= share[0] for s in share) and max(share[:4]) < 1.3 * share[0]
    assert np.abs(made[2][made[2][..., 3] > 0][:, :3] - (40, 90, 40)).max() < 0.1  # nothing of the empty part's black


def test_the_game_s_own_layout():
    """As measured in the game: pictures left to right, then down, the first seen from +x and the next from further round
    towards +y. The box round the shape sets the size and the middle of each."""
    low, high = np.array([-4, -4, 0.0]), np.array([4, 4, 10.0])
    colour, normal = billboards.drawn(PARTS, PICTURES, low, high)
    assert colour.shape == normal.shape == (512, 512, 4)
    colour = colour * (1, 1, 1, 255)
    a_metre, mid = 128 / np.sqrt(8**2 + 8**2 + 10**2), 64

    def cell(k):
        return colour[k // 4 * 128:(k // 4 + 1) * 128, k % 4 * 128:(k % 4 + 1) * 128]
    for k, to_right in enumerate(((-0.0, 1.0, 0.0), (-0.38, 0.92, 0.38), (-0.71, 0.71, 0.71), (-0.92, 0.38, 0.92), (-1.0, 0.0, 1.0))):
        for name, share in zip(("red", "green", "blue"), to_right):
            cols = _seen(cell(k), name)[0]
            if abs(share) > 0.3:
                end = cols.max() + 1 if share > 0 else cols.min()
                assert end == pytest.approx(mid + 4 * share * a_metre, abs=3), (k, name)
    rows = np.flatnonzero((cell(0)[..., 3] > 0).any(axis=1))
    assert rows.min() == pytest.approx(mid - 5 * a_metre, abs=1) and rows.max() + 1 == pytest.approx(mid + 5 * a_metre, abs=1)
    assert (normal[normal[..., 3] == 0] == 0).all()


def test_the_files_beside_a_tree():
    made = billboards.files(PARTS, PICTURES, np.array([-4, -4, 0.0]), np.array([4, 4, 10.0]))
    (how,), = json.loads(made[".asset.json"]).values()
    assert how["dimension"] == 128 and how["equatorSteps"] == 16 and how["polarSteps"] == 0 and not how["includePoles"]
    for ending, fmt in ((".imposter.dds", b"DXT3"), (".imposter_normals.dds", b"DXT5")):
        data = made[ending]
        assert data[84:88] == fmt and struct.unpack_from("<2I", data, 12) == (512, 512) and struct.unpack_from("<I", data, 28) == (9,)
        assert len(data) == 128 + sum(max(1, s // 4) ** 2 * 16 for s in (512, 256, 128, 64, 32, 16, 8, 4, 2))
    seen, lit = (np.asarray(Image.open(io.BytesIO(made[e])).convert("RGBA")) for e in (".imposter.dds", ".imposter_normals.dds"))
    assert set(np.unique(seen[..., 3])) == {0, 255} and set(np.unique(lit[..., [0, 2]])) == {0}
    drawn, _ = billboards.drawn(PARTS, PICTURES, np.array([-4, -4, 0.0]), np.array([4, 4, 10.0]))
    empty = seen[..., 3] == 0
    assert np.array_equal(empty, drawn[..., 3] == 0)
    assert np.abs(seen[~empty][:, :3] - drawn[~empty][:, :3]).mean() < 6
    assert np.abs(lit[empty][:, [1, 3]].astype(int) - 128).mean() < 2  # flat, where there's nothing
    assert seen[empty][:, :3].max() > 200  # and the colour runs on past an edge
