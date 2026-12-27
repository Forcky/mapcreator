"""Finding which triangle is over a point (`validate._Cover`), which the validator, the pits, the crowds and the side roads'
checks all ask, and the corners matched for the holes in the ground."""

import numpy as np
import pytest

from mapcreator.core import validate


def _by_hand(tri, p):
    """The highest triangle over a point, one at a time."""
    best = np.nan
    for a, b, c in tri:
        m = np.array([[b[0] - a[0], c[0] - a[0]], [b[2] - a[2], c[2] - a[2]]])
        if abs(np.linalg.det(m)) < 1e-12:
            continue
        v, u = np.linalg.solve(m, [p[0] - a[0], p[1] - a[2]])
        if u >= -1e-6 and v >= -1e-6 and u + v <= 1 + 1e-6:
            best = np.fmax(best, a[1] + v * (b[1] - a[1]) + u * (c[1] - a[1]))
    return best


@pytest.fixture
def heap():
    """Triangles of all sizes over one another, one standing upright, and points on, beside and far from them."""
    rng = np.random.default_rng(3)
    tri = rng.uniform(-40, 40, (60, 1, 3)) + rng.normal(0, 1, (60, 3, 3)) * rng.choice([0.5, 4.0, 25.0], (60, 1, 1))
    tri[7] = [[0, 0, 0], [5, 0, 0], [2, 9, 0]]
    points = np.vstack([rng.uniform(-60, 60, (300, 2)), tri[:, 0][:, [0, 2]], [[1e6, -1e6], [-1e6, 0.0]]])
    return tri, points


def test_the_highest_triangle_over_each_point_is_found(heap, monkeypatch):
    tri, points = heap
    want = np.array([_by_hand(tri, p) for p in points])
    assert np.isfinite(want).sum() > 100 and np.isnan(want).sum() > 20
    assert np.allclose(validate._Cover(tri).top(points), want, equal_nan=True)
    monkeypatch.setattr(validate._Cover, "PAIRS", 7)  # a few at a time, a cell's triangles more than one batch holds
    assert np.allclose(validate._Cover(tri).top(points), want, equal_nan=True)


def test_an_enormous_triangle_takes_no_more_memory_than_a_small_one(heap):
    tri, points = heap
    slab = np.array([[[-1e5, -90.0, -1e5], [3e5, -90.0, -1e5], [-1e5, -90.0, 3e5]]])
    both = validate._Cover(np.vstack([tri, slab]))
    assert len(both.members) <= 2 * both.CELLS
    alone = validate._Cover(tri).top(points)
    want = np.where(np.isfinite(alone), np.fmax(alone, -90.0), -90.0)
    want[-2:] = np.nan  # past the slab too
    assert np.allclose(both.top(points), want, equal_nan=True)


def test_nothing_covers_a_point_where_there_are_no_triangles(heap):
    assert np.isnan(validate._Cover(np.zeros((0, 3, 3))).top([[0.0, 0.0]])).all()
    assert validate._Cover(heap[0]).top(np.zeros((0, 2))).shape == (0,)
    assert validate.RoadSurface([]).covers([[0.0, 0.0]]).tolist() == [False]


def test_the_road_covers_a_point_exactly_where_it_has_a_height_there(heap):
    tri, points = heap
    road = validate.RoadSurface([{"class": 2, "name": "1ROAD_000", "vertices": {"pos": tri.reshape(-1, 3)},
                                  "indices": np.arange(tri.size // 3)}])
    assert road.covers(points).tolist() == [road.height(*p) is not None for p in points]


def test_corners_at_one_place_get_one_number_and_no_others():
    rng = np.random.default_rng(1)
    corners = rng.integers(-3, 3, (400, 3)) * [1, 50_000_000, 1000]
    number = validate._same_corners(corners)
    same = (corners[:, None] == corners[None]).all(axis=2)
    assert np.array_equal(number[:, None] == number[None], same)
    assert validate._same_corners(np.zeros((0, 3), dtype=np.int64)).shape == (0,)
