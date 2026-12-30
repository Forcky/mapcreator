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
