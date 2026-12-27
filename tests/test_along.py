import numpy as np
import pytest
import shapely

from mapcreator.core.along import Along


@pytest.mark.parametrize("east", [0.0, 5.3e5])
def test_places_along_a_line_are_shapelys_to_the_last_bit(east):
    rng = np.random.default_rng(4)
    way = np.cumsum(rng.normal(0, 0.1, 800))
    xy = np.cumsum(np.column_stack([np.cos(way), np.sin(way)]), axis=0) + east
    points = np.vstack([xy[rng.integers(0, len(xy), 500)] + rng.normal(0, 30, (500, 2)),  # beside it
                        xy[::50], (xy[:-1:50] + xy[1::50]) / 2,  # on its points, and between them
                        xy[[0, -1]] + rng.normal(0, 400, (2, 2))])  # and past its ends
    want = shapely.line_locate_point(shapely.LineString(xy), shapely.points(points))
    np.testing.assert_array_equal(Along(xy)(points), want)


def test_the_first_of_two_places_as_near():
    square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])  # one point twice
    points = np.array([[5.0, 5.0], [0.0, 0.0], [12.0, -2.0], [8.0, 8.0]])
    np.testing.assert_array_equal(Along(square)(points), [5.0, 0.0, 10.0, 18.0])
    assert Along(square)(np.zeros((0, 2))).shape == (0,)
