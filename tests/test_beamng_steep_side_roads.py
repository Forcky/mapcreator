"""A BeamNG level's side roads where they'd go down a wall or a bank in the ground (`core/beamng/beds.py`)."""

import numpy as np
import pytest

from mapcreator.core.beamng import beds


def _climbs(side: beds.Beds, road: int = 0) -> np.ndarray:
    on = side.road == road
    return np.diff(side.z[on]) / np.linalg.norm(np.diff(side.xy[on], axis=0), axis=1)


def _road(*points) -> tuple[np.ndarray, float]:
    return np.array(points, float), 6.0


def test_a_road_down_a_wall_is_a_ramp():
    def wall(p):
        return np.where(p[:, 0] < 0, 8.0, 0.0)

    side = beds.Beds.of([_road((-150, 0), (150, 0))]).standing(wall)
    assert np.abs(_climbs(side)).max() < beds.STEEP + 0.03
    at = side.xy[:, 0]
    assert np.interp(0, at, side.z) == pytest.approx(4, abs=0.2)  # as much is cut as filled
    assert np.abs(side.z - wall(side.xy))[np.abs(at) > 60].max() < 0.1  # and the rest of it stays


def test_a_wall_where_one_road_goes_on_as_another():
    side = beds.Beds.of([_road((-150, 0), (-5, 0)), _road((-5, 0), (12, 0)), _road((12, 0), (150, 0))]).standing(lambda p: np.clip(-p[:, 0], 0, 8))
    assert max(np.abs(_climbs(side, k)).max() for k in range(3)) < beds.STEEP + 0.03


def test_a_steep_street_stays_as_steep_as_its_hill(monkeypatch):
    def hill(p):
        return 0.35 * np.clip(p[:, 0], 0, 160)

    side = beds.Beds.of([_road((-100, 0), (260, 0))]).standing(hill)
    assert _climbs(side).max() == pytest.approx(0.35, abs=0.02)  # its foot and its brow are rounded, as before
    monkeypatch.setattr(beds, "STEEP", 9.0)
    assert np.abs(side.z - beds.Beds.of([_road((-100, 0), (260, 0))]).standing(hill).z).max() < 0.05


def test_what_a_road_comes_to_stays_where_it_is():
    """A road that starts on something laid stays on it, and what's left of the way gives in."""
    def step(p):
        return np.where(p[:, 0] < 10, 6.0, 0.0)

    side = beds.Beds.of([_road((0, 0), (150, 0))]).standing(step, lambda p: np.maximum(p[:, 0], 0))
    assert side.z[0] == pytest.approx(6, abs=0.05)
    assert np.abs(_climbs(side)).max() < beds.STEEP + 0.05


def test_a_ramp_beside_a_street_is_as_high_as_it_until_they_part():
    """The map's middle lines are nearer to each other than both roads are wide where a ramp leaves a street."""
    def bank(p):  # the ground climbs across them
        return 0.12 * p[:, 1]

    street, ramp = _road((0, 0), (200, 0)), (np.array([(0, 0), (100, 5), (200, 25)], float), 4.0)
    side = beds.Beds.of([street, ramp]).standing(bank)
    z = [np.interp((60, 180), side.xy[side.road == k][:, 0], side.z[side.road == k]) for k in (0, 1)]
    assert abs(z[1][0] - z[0][0]) < 0.12  # 3 m apart: it was 0.36
    assert z[1][1] - z[0][1] == pytest.approx(0.12 * 21, abs=0.05)  # and clear of each other
    alone = beds.Beds.of([street]).standing(bank)
    assert np.abs(alone.z).max() < 0.01


def test_a_road_far_over_the_next_is_left_there():
    def wall(p):
        return np.where(p[:, 1] > 2, 3.0, 0.0)

    side = beds.Beds.of([_road((0, 0), (200, 0)), _road((0, 4), (200, 4))]).standing(wall)
    assert np.abs(side.z - 3 * side.road).max() < 0.01
