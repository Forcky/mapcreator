"""The ground between two roads close together (`core.between_roads`)."""

import numpy as np
import pytest

from mapcreator.core import between_roads as br

OUT = 5.0  # a verge's outer edge, from the centreline


class Flat:
    corridor = "as it was"

    def __init__(self, h):
        self.h = h

    def sample(self, x, y):
        return np.full(np.shape(x), float(self.h))


def road(y, z, keep=None):
    """A straight road eastwards along northing `y`, its verges' edges at height `z`."""
    x = np.arange(0.0, 101.0, 2.0)
    zs = np.full(len(x), float(z))
    return br.edges(np.column_stack([x, np.full(len(x), float(y))]), zs, zs, np.zeros(len(x)), OUT, OUT, keep)


def heights(dem, ys, x=50.0):
    ys = np.asarray(ys, float)
    return dem.sample(np.full(len(ys), x), ys)


def test_edges_are_both_verges_every_half_metre():
    e = road(20.0, 3.0)
    assert set(np.round(e[:, 1], 6)) == {15.0, 25.0} and (e[:, 2] == 3.0).all()
    left = np.sort(e[e[:, 1] > 20.0, 0])
    assert left[0] == 0.0 and left[-1] == 100.0 and np.diff(left).max() <= br.STEP_M + 1e-9
    keep = np.arange(51) < 25  # the rest of it is on a bridge
    assert road(20.0, 3.0, keep)[:, 0].max() <= 50.0
    assert len(road(20.0, 3.0, np.zeros(51, bool))) == 0


def test_ground_over_both_roads_is_held_to_a_slope_from_each_verge():
    # Verges 1 m apart, the height map 1.5 m over both.
    dem = br.Eased(Flat(1.5), road(0.0, 0.0), [road(11.0, 0.0)])
    ys = np.array([5.0, 5.25, 5.5, 5.75, 6.0])
    assert heights(dem, ys) == pytest.approx([0.0, 0.25, 0.5, 0.25, 0.0], abs=0.02)
    # 4 m apart there's room for a bank, no steeper than 1.4 in 1.
    h = heights(br.Eased(Flat(9.0), road(0.0, 0.0), [road(14.0, 0.0)]), np.linspace(5.0, 9.0, 41))
    slope = np.abs(np.diff(h)).max() / 0.1
    assert br.CLIMB < slope < 1.4 and 2.0 < h.max() < 2.8


def test_ground_with_room_and_ground_beside_one_road_stay_the_height_map_s():
    dem = br.Eased(Flat(6.0), road(0.0, 0.0), [road(2 * OUT + br.FULL_ROOM_M + 1.0, 0.0)])
    assert (heights(dem, np.linspace(5.1, 18.9, 30)) == 6.0).all()  # a cutting's face as steep as it was
    near = br.Eased(Flat(6.0), road(0.0, 0.0), [road(12.0, 0.0)])
    assert (heights(near, [-5.5 - br.FULL_ROOM_M, 17.5 + br.FULL_ROOM_M]) == 6.0).all()
    assert (heights(near, [6.0], x=140.0) == 6.0).all()  # past both roads' ends
    alone = br.Eased(Flat(6.0), road(0.0, 0.0), [])
    assert (heights(alone, [5.1, 6.0]) == 6.0).all()


def test_a_road_above_the_other_keeps_its_verge_and_ground_is_never_raised():
    dem = br.Eased(Flat(9.0), road(0.0, 0.0), [road(12.0, 5.0)])  # 5 m up, 2 m away
    h = heights(dem, [5.0, 6.0, 7.0])
    assert h == pytest.approx([0.0, 2.5, 5.0], abs=0.02)  # the straight slope between the two
    low = br.Eased(Flat(-3.0), road(0.0, 0.0), [road(12.0, 5.0)])
    assert (heights(low, [5.0, 6.0, 7.0]) == -3.0).all()


def test_the_rest_of_the_height_map_is_still_there():
    dem = br.Eased(Flat(1.0), road(0.0, 0.0), [road(11.0, 0.0)])
    assert dem.corridor == "as it was"
    assert dem.sample(np.full((2, 3), 50.0), np.full((2, 3), 5.5)).shape == (2, 3)
    assert float(dem.sample(50.0, 5.5)) == pytest.approx(0.5, abs=0.02)
