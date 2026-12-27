"""What the scenery stage asks only about the buildings nearby, against asking about them all."""

import numpy as np
import shapely

from mapcreator.pipeline import scenery_stage


def _town(rng, n=400):
    x, y = rng.uniform(0, 600, (2, n))
    return list(shapely.box(x, y, x + rng.uniform(4, 25, n), y + rng.uniform(4, 25, n)))


def test_trees_at_buildings_are_found_as_with_every_building_joined():
    rng = np.random.default_rng(6)
    town, xy = _town(rng), rng.uniform(-20, 640, (5000, 2))
    every = shapely.union_all([b.buffer(scenery_stage.STREET_BUILDING_CLEAR_M) for b in town])
    want = shapely.contains_xy(every, xy[:, 0], xy[:, 1])
    assert 500 < want.sum() < 4500
    assert np.array_equal(scenery_stage._at_buildings(xy, town), want)
    assert not scenery_stage._at_buildings(np.array([[-500.0, -500.0]]), town).any()  # near none of them


def test_what_blocks_a_car_park_is_all_there_is_beside_it():
    rng = np.random.default_rng(7)
    town = _town(rng)
    road = shapely.LineString([(-900, 300), (1500, 310)]).buffer(6)
    parks = [shapely.box(100, 100, 160, 140), shapely.box(400, 420, 440, 520)]
    got = scenery_stage._beside(parks, [road, *town])
    within = shapely.union_all(parks).buffer(scenery_stage.BESIDE_M - 1)
    every = shapely.union_all([road, *town])
    assert got.intersection(within).symmetric_difference(every.intersection(within)).area < 1e-6
    assert got.area < 0.5 * every.area
    assert scenery_stage._beside([shapely.box(5000, 5000, 5010, 5010)], town).is_empty
    assert scenery_stage._beside(parks, []).is_empty
