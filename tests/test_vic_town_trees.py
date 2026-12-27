"""Victoria's mapped town trees (`providers.vic.town_trees`) and how they stand among made-up ones (`core.scenery`)."""

import types

import numpy as np
import pytest

from mapcreator.core import scenery, treefx
from mapcreator.pipeline import scenery_stage
from mapcreator.providers.vic import town_trees as tt

SASSAFRAS = np.array([[355000.0, 5807200.0], [355900.0, 5807200.0]])


def _feature(x, y, height=9.0, radius=3.0, dense="N"):
    return {"properties": {"ufi": f"{x},{y}", "height_m": height, "canopy_radius_m": radius, "dense_canopy": dense},
            "geometry": {"type": "Point", "coordinates": [x, y]}}


def _settings(tmp_path):
    return types.SimpleNamespace(cache_dir=tmp_path, user_agent="test")


def test_only_tiles_with_trees_near_the_road_are_asked_for():
    keys = tt.tiles(SASSAFRAS, 100.0, tt.EPSG)
    assert keys == [(354, 5807), (355, 5807), (356, 5807)] or keys == [(354, 5807), (355, 5807)]
    away = SASSAFRAS + [60000.0, 60000.0]  # the ranges north-east of the Yarra Valley
    assert tt.tiles(away, 600.0, tt.EPSG) == []
    assert tt.trees(away, 600.0, tt.EPSG, None) is None


def test_a_road_worked_in_zone_54_gets_its_trees_in_zone_54(tmp_path, monkeypatch):
    ballarat = np.array([[222000.0, 5838000.0], [222500.0, 5838000.0]])
    monkeypatch.setattr(tt.parcels, "wfs_features", lambda url, layer, box, *a, **k: [_feature(box[0] + 5, box[1] + 5)])
    in_54 = tt._to(tt.EPSG, 28354)(ballarat)
    a = tt.trees(ballarat, 600.0, tt.EPSG, _settings(tmp_path))
    b = tt.trees(in_54, 600.0, 28354, _settings(tmp_path))
    assert len(a) == len(b) > 0
    assert np.abs(tt._to(tt.EPSG, 28354)(a.xy) - b.xy).max() < 0.01


def test_a_tile_is_fetched_once_and_a_tree_on_an_edge_counted_once(tmp_path, monkeypatch):
    asked = []

    def features(url, layer, box, *a, **k):
        asked.append(box)
        return [_feature(355000.0, 5807200.0), _feature(box[0] + 500, box[1] + 500)]

    monkeypatch.setattr(tt.parcels, "wfs_features", features)
    first = tt.trees(SASSAFRAS, 50.0, tt.EPSG, _settings(tmp_path))
    n = len(asked)
    again = tt.trees(SASSAFRAS, 50.0, tt.EPSG, _settings(tmp_path))
    assert n == 2 and len(asked) == n
    assert len(first) == len(again) == 3
    assert (first.xy == [355000.0, 5807200.0]).all(axis=1).sum() == 1


def test_a_failed_tile_raises_and_caches_nothing(tmp_path, monkeypatch):
    def down(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(tt.parcels, "wfs_features", down)
    with pytest.raises(RuntimeError):
        tt.trees(SASSAFRAS, 50.0, tt.EPSG, _settings(tmp_path))
    assert not list(tmp_path.rglob("*.npy"))


def test_a_towers_height_is_not_the_trees_and_the_lowest_are_left_out():
    rows = tt.rows_from([_feature(0, 0, 124.5, 3.0), _feature(1, 0, 60.0, 4.0, "Y"), _feature(2, 0, 2.0),
                         _feature(3, 0, 11.0, 1.0), _feature(4, 0, None)])
    got = tt.tree_heights(rows[:, :2], rows[:, 2], rows[:, 3], rows[:, 4] > 0)
    assert got.height.tolist() == [24.0, 60.0, 11.0]  # a mountain ash in the forest keeps its own


def test_mapped_trees_replace_the_made_up_ones_around_them():
    made_up = scenery.Trees(np.array([[10.0, 0.0], [59.0, 0.0], [200.0, 0.0]]), np.array([18.0, 18.0, 18.0]))
    mapped = scenery.MappedTrees(np.array([[0.0, 0.0], [55.0, 0.0]]), np.array([7.0, 7.0]), np.array([False, False]))
    out, filled = scenery.with_mapped(made_up, mapped, np.random.default_rng(1))
    assert out.xy.tolist() == [[200.0, 0.0], [0.0, 0.0], [55.0, 0.0]] and out.height.tolist() == [18.0, 7.0, 7.0]
    assert filled == 0 and out.is_measured.tolist() == [False, True, True]


def test_a_wide_gap_the_map_leaves_in_tree_cover_is_filled():
    made_up = scenery.Trees(np.array([[10.0, 0.0], [20.0, 0.0]]), np.array([18.0, 18.0]))
    mapped = scenery.MappedTrees(np.array([[0.0, 0.0]]), np.array([20.0]), np.array([False]))
    out, filled = scenery.with_mapped(made_up, mapped, np.random.default_rng(1))
    assert filled == 1 and out.xy[:, 0].tolist() == [20.0, 0.0] and 11.0 <= out.height[0] <= 20.0


def test_mapped_trees_are_thinned_to_a_made_up_forest_but_an_open_suburb_isn_t():
    line = np.column_stack([np.arange(0.0, 1000.0, 2.0), np.zeros(500)])
    gx, gy = np.meshgrid(np.arange(0.0, 1000.0, 5.0), np.r_[np.arange(5.0, 50.0, 5.0), np.arange(400.0, 500.0, 5.0)])
    xy = np.column_stack([gx.ravel(), gy.ravel()])

    def kept(height, xy=xy):
        trees = scenery.Trees(xy, np.full(len(xy), height), np.ones(len(xy), bool))
        k = scenery.as_a_forest(trees, line, np.random.default_rng(1))
        return [k[xy[:, 1] < 100].mean(), k[xy[:, 1] > 100].mean()]

    low, tall = kept(10.0), kept(34.0)
    assert low[0] > 0.5 and low[1] == pytest.approx(0.12 * (5 / 7) ** 2, rel=0.2)
    assert tall[0] < 0.6 * low[0] and tall[1] < 0.6 * low[1]
    assert kept(8.0, xy[(gx.ravel() % 25 == 0) & (gy.ravel() % 25 == 0)])[0] == 1.0
    made_up = scenery.Trees(xy, np.full(len(xy), 18.0))
    assert scenery.as_a_forest(made_up, line, np.random.default_rng(1)).all()


def test_a_crown_at_a_car_s_height_is_drawn_narrower_or_left_out():
    names = ["euc_tall"]
    high = treefx.model("euc_tall").box[0]
    n = 4
    height, width, model = np.full(n, high), np.ones(n), np.zeros(n, np.int64)
    # A road 0.75 of the tree's height above its base passes through its crown; one level with its base, under it.
    above = np.array([0.75, 0.75, 0.0, 0.75]) * high
    reach = treefx.reach_between(treefx.model("euc_tall"), 1.0, above[0], above[0] + scenery.LANE_CLEAR_M[0])
    assert reach > 3.0
    gap = np.array([0.8 * reach, 0.3 * reach, 3.0, 0.3 * reach])
    out, wide = scenery_stage._off_the_lanes(height, model, width, names, np.array([True, True, True, False]), gap, above)
    assert out.tolist() == [False, True, False, False]
    assert wide[0] == pytest.approx(0.8) and wide[[2, 3]].tolist() == [1.0, 1.0]


def test_made_up_trees_fill_closed_canopy_at_its_own_heights():
    made_up = scenery.Trees(np.array([[1.0, 0.0], [10.0, 0.0], [500.0, 0.0]]), np.array([18.0, 18.0, 18.0]))
    mapped = scenery.MappedTrees(np.array([[0.0, 0.0]]), np.array([60.0]), np.array([True]))
    out, filled = scenery.with_mapped(made_up, mapped, np.random.default_rng(1))
    assert filled == 1 and out.xy[:, 0].tolist() == [10.0, 500.0, 0.0]
    assert 33.0 <= out.height[0] <= 60.0 and out.height[1] == 18.0
    assert out.is_measured.tolist() == [True, False, True]


def test_no_mapped_trees_change_nothing():
    made_up = scenery.Trees(np.zeros((3, 2)), np.ones(3))
    none = scenery.MappedTrees(np.zeros((0, 2)), np.zeros(0), np.zeros(0, bool))
    assert scenery.with_mapped(made_up, none, np.random.default_rng(1)) == (made_up, 0)


def test_a_source_that_fails_leaves_the_trees_as_they_were():
    import shapely

    from mapcreator.pipeline import scenery_stage

    def down(*a):
        raise RuntimeError("down")

    trees, credits = scenery.Trees(np.zeros((3, 2)), np.ones(3)), []
    for source, told in ((down, {"source": "unavailable"}), (lambda *a: None, None), (None, None)):
        out, summary = scenery_stage._town_trees(types.SimpleNamespace(town_trees=source), None, trees, SASSAFRAS,
                                                 shapely.box(0, 0, 1, 1), None, credits, np.random.default_rng(1))
        assert out is trees and summary == told and credits == []
