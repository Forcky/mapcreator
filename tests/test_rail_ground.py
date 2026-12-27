"""The ground made level under railways (`core.rail_ground`)."""

import numpy as np
import pytest

from mapcreator.core import rail_ground

ROUTE = np.column_stack([np.arange(0, 601.0, 5.0), np.zeros(121)])
HALF = np.full(len(ROUTE), 5.0)


class Slope:
    """Ground that climbs away from the road at y = 0, `grade` to the metre."""

    resolution_m = 5.0

    def __init__(self, grade=0.2, bank=0.0):
        self.grade, self.bank = grade, bank

    def sample(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        return 50.0 + self.grade * y + self.bank * (y > 43.0)


def line(y, way=1, railway="rail", bridge=False, x0=0.0, x1=600.0):
    return {"way_id": way, "railway": railway, "gauge_m": 1.435, "bridge": bridge, "xy": [[x0, y], [x1, y]]}


def levelled(*lines, dem=None):
    return rail_ground.level(dem or Slope(), {"lines": [ln if isinstance(ln, list) else [ln] for ln in lines], "meets": []},
                             ROUTE, HALF, 700.0)


def test_tracks_side_by_side_stand_on_one_level():
    ground = levelled(line(40.0, 1), line(44.0, 2), line(48.0, 3))
    x = np.linspace(100.0, 500.0, 81)
    under = np.array([ground.sample(x, np.full(81, y)) for y in np.arange(37.5, 50.6, 0.5)])
    assert under == pytest.approx(50.0 + 0.2 * 44.0, abs=0.05)  # the middle track's height, where they were 1.6 m apart
    assert ground.resolution_m == 5.0


def test_a_yard_of_eight_tracks_across_a_hill_has_one_level():
    class Hill(Slope):  # Elimbah's: 1 m over the road under the nearest track, 7 m under the sixth, 4 m under the last
        def sample(self, x, y):
            x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
            # and a dip across one place that puts two neighbours further apart there than APART_M
            return np.interp(y, [25.2, 36.4, 47.5, 53.1, 58.7, 64.3], [51.1, 52.6, 56.4, 57.1, 55.9, 53.9]) - 1.5 * (
                np.abs(x - 300.0) < 5.0) * (y > 62.0)

    rows = 25.2 + 5.59 * np.arange(8)
    ground = levelled(*(line(y, k + 1) for k, y in enumerate(rows)), dem=Hill())
    tops = np.array([ground.sample(np.arange(100.0, 501.0, 5.0), y) for y in rows])
    assert np.ptp(tops, axis=0).max() < 0.1  # each stood up to 2 m from the next, and 1.1 m after the first rule
    assert 53.0 < tops.mean() < 56.0


def test_past_the_bank_it_is_the_dem_s_again():
    ground, dem = levelled(line(40.0)), Slope()
    y = np.arange(0.0, 100.0, 0.25)
    change = ground.sample(np.full(len(y), 300.0), y) - dem.sample(300.0, y)
    assert np.abs(change[np.abs(y - 40.0) > rail_ground.REACH_M]).max() == 0.0
    assert np.abs(change).max() == pytest.approx(0.2 * rail_ground.HALF_M, abs=0.06)
    steep = np.abs(np.diff(ground.sample(np.full(len(y), 300.0), y))) / 0.25
    assert steep.max() <= 0.2 + rail_ground.SLOPE + 0.01


def test_the_ground_beside_the_road_stays():
    ground, dem = levelled(line(9.0)), Slope()
    y = np.linspace(-7.0, 7.0, 29)
    assert np.array_equal(ground.sample(np.full(29, 300.0), y), dem.sample(300.0, y))


def test_a_line_on_its_own_bank_keeps_its_height():
    ground = levelled(line(40.0, 1), line(46.0, 2), dem=Slope(grade=0.0, bank=4.0))
    assert ground.sample(300.0, 40.0) == pytest.approx(50.0, abs=0.05)
    assert ground.sample(300.0, 46.0) == pytest.approx(54.0, abs=0.05)


def test_a_bridge_and_a_tram_s_ground_stay():
    dem = Slope()
    assert levelled(line(40.0, railway="tram"), dem=dem) is dem and rail_ground.level(dem, None, ROUTE, HALF, 700.0) is dem
    ground = levelled([line(40.0, 1, x1=200.0), line(40.0, 2, bridge=True, x0=200.0, x1=400.0), line(40.0, 3, x0=400.0)],
                      dem=dem)
    assert np.array_equal(ground.sample(np.full(9, 300.0), np.arange(36.0, 45.0)), dem.sample(300.0, np.arange(36.0, 45.0)))
    assert np.ptp(ground.sample(np.full(5, 100.0), np.arange(38.0, 43.0))) < 0.05
