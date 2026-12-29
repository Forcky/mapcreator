"""The street trees' own Tree FX models (`core.street_models`), and which council tree is drawn by which."""

import io
import zipfile

import numpy as np
import pytest

from mapcreator.core import leaf_outline, scenery, species, sprites, street_models, treefx
from mapcreator.core import street_trees as st

NAMES = treefx.STREET_MODELS
BUSH = [*treefx.KINDS, *treefx.VARIANTS]


@pytest.fixture(scope="module")
def lib():
    return treefx.library(names=NAMES)


@pytest.fixture(scope="module")
def tex():
    return treefx.texture_files() | treefx.street_textures()


def _card_area(model, height: float) -> float:
    """The leaf cards' area at the nearest LOD, m², as written and drawn `height` tall: what costs frame rate (overdraw)."""
    total = 0.0
    for material, g in treefx.written(model)[0].items():
        if material != "bark":
            p = g.pos[g.tri]
            total += np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2
    return total * (height / model.box[0]) ** 2


def test_the_models_are_light(lib):
    for name, model in lib.items():
        tris = model.triangles
        assert tris[0] <= 850 and tris == sorted(tris, reverse=True) and tris[-1] < tris[0] / 3, (name, tris)
        assert _card_area(model, 12.0) <= 400, name
    # Lighter than what drew the same tree before: a young street tree was a small wattle crown, 2,120 triangles.
    small = treefx.model("deciduous_small")
    for name in ("plane_tree", "shade_tree", "evergreen_tree", "jacaranda", "she_oak_tree"):
        assert lib[name].triangles[0] < small.triangles[0] / 2.5, name
        assert _card_area(lib[name], 7.0) < 0.3 * _card_area(small, 7.0), name


def test_leaves_are_cut_from_their_cards_and_none_that_shows_is_lost(lib):
    levels = leaf_outline._alphas(street_models.atlas())
    for cell in (street_models.SHADE, street_models.EVERGREEN, street_models.FERNY, street_models.NEEDLES):
        shape = leaf_outline.outline(levels, street_models.uv_cell(cell))
        assert shape is not None and len(shape) <= leaf_outline.SIDES, cell  # a clump too near its cell's edge can't be cut
    for name in street_models.CROWNS:
        whole, cut = lib[name].lods, treefx.written(lib[name])
        for lod in (0, 1):
            assert len(cut[lod]["street"].tri) == 2 * len(whole[lod]["street"].tri), name
        assert cut[2]["street"] is whole[2]["street"] and cut[0]["bark"] is whole[0]["bark"]
    palm = lib["palm_feather"]  # its fronds are strips, not cards
    assert treefx.written(palm)[0]["street"] is palm.lods[0]["street"]


def test_a_crown_has_no_gap_through_it_and_little_drawn_twice(lib):
    """Dec 2026: with a leaf card on every side of every clump, planes cost 3.9% of the frame rate on Lygon Street. The ones
    inside the crown are left out, and from the ground a crown must look as full as with them."""
    atlas = np.asarray(street_models.atlas())[..., 3] > 127
    grid = (np.arange(24) + 0.5) / 24
    across, down = (v.reshape(1, -1, 1) for v in np.meshgrid(grid, grid))
    for name in street_models.CROWNS:
        g = lib[name].lods[0]["street"]
        height = lib[name].box[0]
        (a, b, _, d), (ta, tb, _, td) = (v.reshape(-1, 4, v.shape[1]).transpose(1, 0, 2)[:, :, None] for v in (g.pos, g.uv))
        uv = ta + across * (tb - ta) + down * (td - ta)
        leaf = atlas[(uv[..., 1] * atlas.shape[0]).astype(int), (uv[..., 0] * atlas.shape[1]).astype(int)]
        at = a + across * (b - a) + down * (d - a)
        card = np.broadcast_to(np.arange(len(at))[:, None], leaf.shape)[leaf]
        for turn in np.arange(0, np.pi, np.pi / 6):  # from the side, in squares a sixtieth of the height across
            side = at[leaf] @ [np.cos(turn), 0, np.sin(turn)]
            pixel = np.column_stack([side, at[leaf][:, 1]]) // (height / 60)
            seen = np.unique(pixel, axis=0)
            layers = len(np.unique(np.column_stack([pixel, card]), axis=0)) / len(seen)
            middle = np.abs(seen[:, 0]) <= 5  # up the crown's middle: a gap there shows the sky through the whole tree
            low, high = np.percentile(seen[middle][:, 1], (5, 95))
            here = seen[middle & (seen[:, 1] >= low) & (seen[:, 1] <= high)]
            assert len(here) > 0.85 * 11 * (high - low + 1), (name, turn)
            assert layers < 4.2, (name, turn, layers)


def test_every_lod_keeps_the_outline(lib):
    for name, model in lib.items():
        tops = [max(g.pos[:, 1].max() for g in lod.values()) for lod in model.lods]
        wide = [np.percentile(np.hypot(*lod["street"].pos[:, [0, 2]].T), 98) for lod in model.lods]
        assert max(tops) - min(tops) < 0.09 * max(tops), (name, tops)
        assert max(wide) < 1.25 * min(wide), (name, wide)


def test_each_shape_is_its_own(lib):
    ratio = {name: 2 * m.box[1] / m.box[0] for name, m in lib.items()}  # crown width to height
    assert ratio["palm_fan"] < ratio["palm_feather"] < ratio["palm_date"] < 0.75
    assert ratio["norfolk_pine"] < 0.5 and ratio["she_oak_tree"] < 0.7 < ratio["evergreen_tree"] < ratio["plane_tree"]
    for name in treefx.PALMS:  # nothing but trunk below the crown
        leaves = lib[name].lods[0]["street"].pos
        assert leaves[:, 1].min() > 0.45 * lib[name].box[0], name
    # A Norfolk Island pine is a cone, in whorls with gaps between.
    leaves = lib["norfolk_pine"].lods[0]["street"].pos
    r, y = np.hypot(leaves[:, 0], leaves[:, 2]), leaves[:, 1] / lib["norfolk_pine"].box[0]
    assert r[y < 0.35].max() > 2.5 * r[y > 0.8].max()


def test_the_leaves_are_green_to_the_mask_and_keep_to_their_cells(lib):
    atlas = np.asarray(street_models.atlas()).astype(int)
    assert atlas.shape == (512, 1024, 4)
    for name, (x0, y0, x1, y1) in street_models.CELLS.items():
        cell = atlas[y0:y1, x0:x1]
        solid = cell[..., 3] > 200
        assert solid.mean() > 0.12, name
        assert ((cell[..., 1] - cell[..., 0])[solid] >= sprites.MIN_LEAF_GREEN - 2).mean() > 0.88, name  # stalks aside
        # Clear at its edges but where a stalk leaves by the top, or a neighbour's leaves show as specks beside a crown.
        edge = np.concatenate([cell[-3:].reshape(-1, 4), cell[:, :3].reshape(-1, 4), cell[:, -3:].reshape(-1, 4)])
        assert (edge[:, 3] > 60).mean() < 0.02, name
    boxes = [street_models.uv_cell(n) for n in street_models.CELLS]
    for name, model in lib.items():
        for lod in model.lods:
            uv = lod["street"].uv
            assert np.any([(uv[:, 0] >= a - 1e-9) & (uv[:, 0] <= c + 1e-9) & (uv[:, 1] >= b - 1e-9) & (uv[:, 1] <= d + 1e-9)
                           for a, b, c, d in boxes], axis=0).all(), name


def test_only_these_models_carry_their_texture(lib, tex):
    def files(model, textures):
        with zipfile.ZipFile(io.BytesIO(treefx.model_bin(model, textures))) as z:
            return {n: z.read(n) for n in z.namelist() if n.endswith(".dds")}

    palm = files(lib["palm_fan"], tex)
    assert set(palm) == {"bark.dds", "bark_nm.dds", "street.dds", "leaves_nm.dds"}
    assert palm["bark.dds"] == tex["bark.dds"]
    gum = treefx.model("euc_tall")  # as it was, whether or not a track has palms
    assert treefx.model_bin(gum, tex) == treefx.model_bin(gum, treefx.texture_files())
    assert treefx.model_bin(lib["palm_fan"], tex) == treefx.model_bin(treefx.model("palm_fan"), tex)


# -- which tree is drawn by which ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, look, model", [
    ("Archontophoenix cunninghamiana", species.PALM_FEATHER, "palm_feather"),
    ("SYAGRUS ROMANZOFFIANA", species.PALM_FEATHER, "palm_feather"), ("Palm spp.", species.PALM_FEATHER, "palm_feather"),
    ("Phoenix roebelenii", species.PALM_FEATHER, "palm_feather"), ("Bangalow Palm", species.PALM_FEATHER, "palm_feather"),
    ("Phoenix canariensis", species.PALM_DATE, "palm_date"), ("Canary Island Date Palm", species.PALM_DATE, "palm_date"),
    ("Livistona australis", species.PALM_FAN, "palm_fan"), ("Cabbage Tree Palm", species.PALM_FAN, "palm_fan"),
    ("Washingtonia robusta", species.PALM_FAN, "palm_fan"),
    ("Araucaria heterophylla", species.NORFOLK_PINE, "norfolk_pine"),
    ("Norfolk Island Pine", species.NORFOLK_PINE, "norfolk_pine"),
    ("Platanus x acerifolia", species.PLANE, "plane_tree"), ("London plane", species.PLANE, "plane_tree"),
    ("Quercus palustris", species.SHADE_TREE, "shade_tree"), ("Pyrus calleryana", species.UPRIGHT, "shade_tree"),
    ("Manchurian pear", species.UPRIGHT, "shade_tree"), ("Ficus macrophylla", species.FIG, "evergreen_tree"),
    ("Moreton Bay Fig", species.FIG, "evergreen_tree"), ("Lophostemon confertus", species.EVERGREEN, "evergreen_tree"),
    ("Jacaranda mimosifolia", species.JACARANDA, "jacaranda"), ("Delonix regia", species.POINCIANA, "jacaranda"),
    ("Casuarina equisetifolia", species.STREET_SHE_OAK, "she_oak_tree")])
def test_a_named_tree_takes_its_own_look(name, look, model):
    assert species.street_look(name) == look
    assert treefx.FAMILY_BANDS[look] == ((np.inf, {model: 1.0}),)


@pytest.mark.parametrize("name", [
    None, "", " ", "Unknown", "evergreen, unnamed", "Xylomelum occidentale",  # no species, or none we know
    "Eucalyptus viminalis", "Spotted gum", "Callistemon viminalis", "Acacia melanoxylon", "Blackwood", "Pinus radiata",
    "Cupressus sempervirens", "Agathis robusta", "Pine", "Weeping willow", "Banksia integrifolia",
    "Cycas revoluta", "Sago Palm", "Pandanus tectorius", "Cordyline australis"])
def test_every_other_tree_keeps_its_look(name):
    assert species.street_look(name) == species.street_family(name)
    assert species.street_look(name) not in species.STREET_LOOKS


def test_a_street_tree_of_any_height_is_drawn_at_that_height_and_fits_the_kerb_s_band(lib):
    height = np.linspace(st.MIN_HEIGHT_M, st.MAX_HEIGHT_M, 60)
    for look in species.STREET_LOOKS:
        (_, shares), = treefx.FAMILY_BANDS[look]
        (name,) = shares
        size = height / lib[name].box[0]
        assert treefx.SIZE_CLIP[0] <= size.min() and size.max() <= treefx.SIZE_CLIP[1], look
        # Stood back as `min_behind` has it, the widest trunk stays off the kerb's hidden ramp.
        trunk = np.minimum(treefx.street_trunks(np.full(60, look, dtype=object), height, 1.15),
                           st.TRUNK_PER_M * st.MAX_HEIGHT_M)
        stout = np.minimum(np.maximum(height, trunk / st.TRUNK_PER_M), st.MAX_HEIGHT_M)
        assert (st.min_behind(stout) - trunk >= st.KERB_BACK_M + st.TRUNK_SLACK_M - 1e-9).all(), look
        if look not in (species.PALM_DATE, species.FIG):  # and no place moves for its trunk
            assert np.allclose(st.min_behind(stout), st.min_behind(height)), look


def test_a_palm_s_crown_hardly_grows_with_its_height(lib):
    looks = np.full(2, species.PALM_FEATHER, dtype=object)
    size = np.array([4.0, 16.0]) / lib["palm_feather"].box[0]
    crown = 2 * lib["palm_feather"].box[1] * size * treefx.street_width(looks, size)
    assert 2.5 < crown[0] < 4.0 and crown[1] / crown[0] == pytest.approx(2.0)
    bush = np.array([species.DRY_SMOOTH, species.STREET], dtype=object)
    assert treefx.street_width(bush, size).tolist() == [1.0, 1.0] and not treefx.street_trunks(bush, size).any()


def _fold(counts: dict, height: float = 10.0):
    names = list(treefx.MODEL_NAMES)
    model = np.concatenate([np.full(n, names.index(m)) for m, n in counts.items()])
    return treefx.fold_rare(model, np.full(len(model), height), names)[1]


def test_a_handful_of_palms_folds_only_into_other_palms():
    assert _fold({"euc_tall": 3000, "palm_feather": 40, "palm_fan": 3, "palm_date": 2}) == {
        "palm_fan": "palm_feather", "palm_date": "palm_feather"}
    assert _fold({"euc_tall": 3000, "palm_fan": 3, "norfolk_pine": 2}) == {}
    assert _fold({"myrtle": 3000, "plane_tree": 3, "shade_tree": 40, "evergreen_tree": 2}) == {
        "plane_tree": "shade_tree", "evergreen_tree": "myrtle"}
    for name in treefx.STREET_MODELS:  # one that turns in autumn never folds into one that doesn't
        if name in treefx.DECIDUOUS:
            assert set(treefx.FOLD_INTO[name]) <= set(treefx.DECIDUOUS)


def test_planes_and_shade_trees_turn_in_autumn_and_the_rest_stay_green():
    sections, keys = treefx.seasons(["palm_fan", "jacaranda", "plane_tree", "shade_tree"])
    assert sections and sorted(keys.values()) == [treefx.AUTUMN, "jacaranda.bin, 0", "palm_fan.bin, 0"]


def _stage(tmp_path, families, height, keep=None):
    from mapcreator.core.scene import LocalFrame
    from mapcreator.pipeline import scenery_stage

    rng = np.random.default_rng(3)
    n = 300
    trees = scenery.Trees(np.vstack([rng.uniform(0, 500, (n, 2)), rng.uniform(0, 500, (len(families), 2))]),
                          np.r_[rng.uniform(5, 30, n), height])
    street = np.r_[np.full(n, None, dtype=object), np.array(families, dtype=object)]
    tmp_path.mkdir(exist_ok=True)
    names, trunk, *_ = scenery_stage._tree_fx(trees, np.zeros(len(trees)), LocalFrame(0.0, 0.0, 0.0),
                                              np.random.default_rng(9), tmp_path, None, keep, street,
                                              np.random.default_rng(11))
    with np.load(tmp_path / "treefx" / "placement.npz") as f:
        return names, trunk, dict(f), n


def test_the_stage_draws_each_look_at_its_width_and_leaves_the_bush_alone(tmp_path):
    looks = [species.PALM_FEATHER] * 20 + [species.FIG] * 20 + [species.UPRIGHT] * 20 + [species.EVERGREEN] * 20
    names, trunk, p, n = _stage(tmp_path / "a", looks, np.full(80, 14.0))
    model = np.array(names)[p["model"]]
    assert set(model[n:n + 20]) == {"palm_feather"} and set(model[n + 20:n + 40]) == {"evergreen_tree"}
    width = p["width"][n:].reshape(4, 20)
    assert (width[0] < 1).all()  # taller than its model, so narrower for its height
    assert 1.45 * 0.85 <= width[1].min() and width[1].max() <= 1.45 * 1.15 and width[2].max() <= 0.55 * 1.15
    assert np.allclose(p["size"][n:] * np.array([treefx.model_height(m) for m in model[n:]]), 14.0)
    assert (trunk[n:] <= st.TRUNK_PER_M * st.MAX_HEIGHT_M + 1e-9).all()
    # The bush's trees are drawn just as they are beside street trees of unknown species, and so is one of those.
    _, _, q, _ = _stage(tmp_path / "b", [species.STREET] * 80, np.full(80, 14.0))
    for key in ("pos", "size", "angle", "width"):
        assert np.array_equal(p[key][:n], q[key][:n])
    assert ((q["width"][n:] >= 0.85) & (q["width"][n:] <= 1.15)).all()
    # One left out on a side road takes its look with it.
    keep = np.ones(n + 80, bool)
    keep[[5, n + 3]] = False
    _, _, k, _ = _stage(tmp_path / "c", looks, np.full(80, 14.0), keep)
    assert np.array_equal(k["width"], p["width"][keep]) and np.array_equal(k["size"], p["size"][keep])


def test_a_thick_trunk_stands_clear_as_a_taller_tree_s_does_and_a_mapped_tall_tree_keeps_its_width(tmp_path):
    from mapcreator.pipeline import scenery_stage

    kinds = np.array([species.FIG, species.PALM_DATE, species.PALM_FEATHER, species.DRY_SMOOTH, None, species.FIG], dtype=object)
    height = np.array([14.0, 9.0, 9.0, 40.0, 14.0, 40.0])
    tall = scenery_stage._trunk_heights(height, kinds)
    assert tall[0] > 14 and tall[1] > 9 and tall[2:].tolist() == [9.0, 40.0, 14.0, 40.0]
    assert tall[:2].max() <= st.MAX_HEIGHT_M and scenery_stage._trunk_heights(height, None) is height
    # A map's trees may be taller than a council's (`providers.osm.trees`): no trunk is thicker than its height allows.
    looks = [species.FIG] * 20 + [species.DRY_SMOOTH] * 20
    _, trunk, p, n = _stage(tmp_path / "a", looks, np.full(40, 40.0))
    assert (trunk[n:] <= st.TRUNK_PER_M * 40.0 + 1e-9).all()
    assert (p["width"][n + 20:] >= 0.85).all()
