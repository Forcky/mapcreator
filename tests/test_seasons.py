"""Autumn colour on the deciduous trees, by the game's date (`treefx.seasons`), and which trees are deciduous."""

import numpy as np
import shapely

from mapcreator.core import package, scenery, species, treefx, validate
from mapcreator.pipeline import scenery_stage


def _colour(year_day: float) -> float:
    x, y = zip(*treefx.AUTUMN_LUT)
    return float(np.interp(year_day / 365, x, y))


def _config(names):
    return package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t",
                                  tree_list="trees/trees.txt", tree_seasons=treefx.seasons(names))


def test_the_colour_follows_the_southern_year():
    assert [_colour(d) for d in (1, 32, 60)] == [0, 0, 0]  # January to 1 March: green
    assert _colour(120) == _colour(182) == 0.75  # 30 April and 1 July: turned
    assert _colour(288) == _colour(365) == 0  # mid-October on: green
    assert np.interp(-1, *zip(*treefx.AUTUMN_LUT)) == 0  # CSP's example gives -1 its own value, no colour
    assert list(treefx.AUTUMN_LUT) == sorted(treefx.AUTUMN_LUT)


def test_only_the_deciduous_models_take_the_colour():
    names = ["euc_tall", "myrtle", "deciduous", "wattle", "deciduous_small", "some_later_model"]
    text = _config(names)
    trees = dict(validate.ini_sections(text))["TREES"]
    assert trees["SEASON_AUTUMN_0"] == treefx.AUTUMN
    # One evergreen a key: CSP 0.2.11 reads only the first model of a list.
    assert [trees[f"SEASON_AUTUMN_{i}"] for i in range(1, 5)] == [
        "euc_tall.bin, 0", "myrtle.bin, 0", "wattle.bin, 0", "some_later_model.bin, 0"]
    assert "SEASON_AUTUMN_5" not in trees
    assert "SEASON_WINTER" not in text  # that's snow
    assert "INPUT=YEAR_PROGRESS" in text and "LUT=(|-1=0|0=0|0.2=0|0.3=0.75|0.66=0.75|0.75=0|1=0|)" in text
    assert text.index(f"NAME={treefx.AUTUMN}") < text.index("[TREES]")
    assert "SEASON_AUTUMN_1" not in _config(["deciduous"])


def test_a_track_without_deciduous_trees_is_configured_as_before():
    names = ["euc_tall", "myrtle"]
    assert _config(names) == package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t",
                                                    tree_list="trees/trees.txt")


def test_a_few_deciduous_trees_never_fold_into_an_evergreen():
    names = list(treefx.MODEL_NAMES)
    counts = {"myrtle": 20_000, "wattle": 10_000, "deciduous": 12, "deciduous_small": 3}
    model = np.concatenate([np.full(n, names.index(m)) for m, n in counts.items()])
    out, folded = treefx.fold_rare(model, np.full(len(model), 9.0), names)
    assert folded == {} and np.array_equal(out, model)


def _town():
    box = shapely.box
    return species.VegetationMap([species.Community(box(0, 0, 1000, 1000), "FUR"),
                                  species.Community(box(1000, 0, 2000, 1000), "FAL"),
                                  species.Community(box(2000, 0, 3000, 1000), "FUR", notable="EG", notable_name="gum"),
                                  species.Community(box(0, 5000, 1000, 6000), "DVG")])


def test_a_share_of_a_town_s_garden_trees_is_deciduous():
    vmap, rng = _town(), np.random.default_rng(3)
    xy = np.column_stack([rng.uniform(0, 3000, 6000), rng.uniform(0, 1000, 6000)])
    xy[-1] = [-500, -500]  # not mapped
    height = rng.uniform(4, 30, len(xy))
    where = vmap.at(xy)
    urban = vmap.gardens(where)
    assert np.array_equal(urban, (xy[:, 0] < 1000) & (xy[:, 0] >= 0))  # not the paddock, nor where the map names a gum
    got = species.garden_trees(urban, vmap.families(xy, height, where), height, np.random.default_rng(1))
    could = urban & (height <= species.GARDEN_MAX_M)
    assert not got[~could].any()
    assert abs(got[could].mean() - species.GARDEN_DECIDUOUS_SHARE) < 0.05


def test_garden_trees_change_no_other_tree(tmp_path):
    n = 400
    pos = np.random.default_rng(0).uniform(0, 500, (n, 2))
    trees = scenery.Trees(pos, np.full(n, 14.0))
    families = np.full(n, species.DRY_SMOOTH, dtype=object)
    gardens = np.zeros(n, bool)
    gardens[::4] = True

    class Frame:
        def to_ac(self, x, y, z):
            return np.column_stack([x, z, -y])

    def place(name, **kw):
        out = tmp_path / name
        out.mkdir()
        names, _, _, _ = scenery_stage._tree_fx(trees, np.zeros(n), Frame(), np.random.default_rng(5), out, families, **kw)
        p = np.load(out / "treefx" / "placement.npz")
        return np.array(names)[p["model"]], p["angle"], p["width"]

    before = place("before")
    after = place("after", gardens=gardens, garden_rng=np.random.default_rng(6))
    assert (after[0][gardens] == "deciduous").all()
    assert np.array_equal(after[0][~gardens], before[0][~gardens])
    assert np.array_equal(after[1], before[1]) and np.array_equal(after[2], before[2])
