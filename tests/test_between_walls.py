"""A race track's road kept between the walls mapped beside it (`core.between_walls`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import between_walls

LOOP = np.array([[0, 0], [600, 0], [600, 400], [0, 400], [0, 0]], dtype=float)  # driven anticlockwise
HALF = np.full(4, 5.0)


def moved(xy, x=300.0):
    """How far left of the south straight the line runs at `x`."""
    cut = shapely.LineString(xy).intersection(shapely.LineString([(x, -50), (x, 50)]))
    return shapely.get_coordinates(cut)[0, 1]


def wall(y, a=100.0, b=500.0):
    return np.array([[a, y], [b, y]])


def test_no_wall_near_leaves_the_line_alone():
    for walls in ([], [wall(9.0), wall(-8.0)]):
        xy, seg, width = between_walls.fit(LOOP, walls, HALF)
        assert np.array_equal(xy, LOOP) and seg.tolist() == [0, 1, 2, 3] and width == pytest.approx([10.0] * 4)


def test_the_line_moves_off_a_wall_no_further_than_it_must():
    xy, seg, width = between_walls.fit(LOOP, [wall(4.7), wall(-10.3)], HALF)
    assert moved(xy) == pytest.approx(4.7 - 5.75, abs=0.02)
    assert moved(xy, 30.0) == pytest.approx(0.0, abs=0.02)
    assert np.array_equal(xy[0], xy[-1]) and len(seg) == len(width) == len(xy) - 1
    assert width == pytest.approx(np.full(len(width), 10.0))


def test_between_two_close_walls_the_road_takes_the_middle_and_is_as_narrow():
    xy, seg, width = between_walls.fit(LOOP, [wall(4.5), wall(-6.0)], HALF)
    assert moved(xy) == pytest.approx(-0.75, abs=0.02)
    x = (xy[:-1, 0] + xy[1:, 0]) / 2
    middle = (seg == 0) & (x > 150) & (x < 450)
    assert width[middle] == pytest.approx(np.full(middle.sum(), 9.0), abs=0.01)
    assert width[seg == 2] == pytest.approx(np.full((seg == 2).sum(), 10.0))


def test_a_wall_across_the_line_or_a_road_with_its_own_width_moves_nothing():
    across = np.array([[300.0, -20.0], [301.0, 20.0]])
    assert between_walls.fit(LOOP, [across], HALF)[2].min() == pytest.approx(10.0)
    xy, _, width = between_walls.fit(LOOP, [wall(4.5)], np.array([np.nan, 5.0, 5.0, 5.0]))
    assert abs(moved(xy)) < 0.02 and np.isnan(width[0])
