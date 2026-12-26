"""The corners of a race track laid over streets (`core.rounded`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import rounded

# An L-shaped block, anticlockwise, from the middle of its south side.
BLOCK = np.array([[100, 0], [200, 0], [200, 150], [120, 150], [120, 80], [0, 80], [0, 0], [100, 0]], dtype=float)


def tightest(xy):
    """The least radius of the circle through each three points 6 m apart along the closed line."""
    line = shapely.LineString(xy)
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(0, line.length, 6.0)))
    a, b, c = p, np.roll(p, -1, axis=0), np.roll(p, -2, axis=0)
    area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2
    sides = np.hypot(*(b - a).T) * np.hypot(*(c - b).T) * np.hypot(*(a - c).T)
    return float(np.min(sides[5:-5] / np.maximum(4 * area[5:-5], 1e-9)))


@pytest.mark.parametrize("way_round", [1, -1])
def test_each_corner_is_rounded_and_the_rest_is_left(way_round):
    block = BLOCK[::way_round]
    xy, seg = rounded.corners(block, 16.0)
    assert np.allclose(xy[0], block[0]) and np.allclose(xy[-1], block[0])
    assert shapely.is_ccw(shapely.LineString(xy)) == (way_round == 1)
    assert tightest(xy) == pytest.approx(16.0, rel=0.1) and tightest(block) < 6.0
    off = shapely.distance(shapely.LineString(block), shapely.points(xy))
    assert off.max() == pytest.approx(16 * (1 - 0.5 ** 0.5), abs=0.1)  # at the middle of a right angle
    assert len(seg) == len(xy) - 1 and (np.diff(seg) >= 0).all() and set(seg) == set(range(len(block) - 1))


def test_a_line_that_cannot_be_rounded_is_left_alone():
    eight = np.array([[0, 0], [100, 100], [100, 0], [0, 100], [0, 0]], dtype=float)
    assert np.array_equal(rounded.corners(eight, 16.0)[0], eight)
    assert np.array_equal(rounded.corners(BLOCK, 0.0)[0], BLOCK)
