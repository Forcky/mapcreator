"""The foot of a house's walls in a BeamNG level (`pipeline.beamng_level._feet_down`)."""

import numpy as np
import pytest

from mapcreator.core import buildings
from mapcreator.core.scene import Mesh
from mapcreator.pipeline import beamng_level


def _house(x: float, foot: float, name: str = "BUILDING_WALL_RENDER_W0N0") -> Mesh:
    """Four walls 10 m long and 5 m high, in the game's axes: up is y."""
    ring = np.array([[x, 0], [x + 10, 0], [x + 10, 10], [x, 10]], float)
    pos = np.array([[*p, h] for a, b in zip(ring, np.roll(ring, -1, axis=0)) for p, h in ((a, foot), (b, foot), (b, foot + 5), (a, foot + 5))])
    tri = np.concatenate([np.array([[0, 1, 2], [0, 2, 3]]) + 4 * k for k in range(4)])
    n = len(pos)
    return Mesh(name, "wall", np.column_stack([pos[:, 0], pos[:, 2], -pos[:, 1]]).astype(np.float32), np.zeros((n, 3), np.float32), np.zeros((n, 2), np.float32), tri)


def test_a_house_that_hangs_over_the_ground_stands_in_it():
    def ground(xy):  # flat, and lower from x = 25 on; nothing is known of it past 200 m
        return np.where(xy[:, 0] > 200, np.nan, np.where(xy[:, 0] > 25, 7.0, 10.0))
    stands, hangs, far = _house(0, 9.6), _house(20, 9.6), _house(300, 9.6)
    roof, chimney = _house(20, 14.6, "BUILDING_ROOF_RED_W0N0"), _house(22, 13.0)
    chimney.positions = (chimney.positions - (22, 0, 0)) * (0.1, 1, 0.1) + (22, 0, -4)
    gable = _house(40, 12.6)
    gable.positions = gable.positions * (1, 0.45, 1) + (0, 8, 0)  # both ends of an open roof on posts, 2.25 m high
    end = _house(60, 13.6)
    end.positions = end.positions * (1, 1, 0)  # and one end of a wider one
    assert beamng_level._feet_down([stands, hangs, far, roof, chimney, gable, end], ground) == 1
    assert hangs.positions[:, 1].min() == pytest.approx(7 - buildings.SINK_M) and hangs.positions[:, 1].max() == pytest.approx(14.6)
    assert np.ptp(hangs.positions[hangs.positions[:, 1] < 12, 1]) == 0  # its foot is level
    for other, foot in ((stands, 9.6), (far, 9.6), (roof, 14.6), (chimney, 13.0), (gable, 13.67), (end, 13.6)):
        assert other.positions[:, 1].min() == pytest.approx(foot)
    assert beamng_level._feet_down([stands, hangs, roof, chimney], ground) == 0 == beamng_level._feet_down([roof], ground)


def test_the_bricks_of_a_wall_that_goes_down_stay_as_big_as_they_were():
    bricks, plain, stands = _house(0, 10.0), _house(100, 10.0), _house(200, 10.0)
    for house in (bricks, stands):
        house.uvs = np.column_stack([house.positions[:, 0], (15 - house.positions[:, 1]) / 2.4]).astype(np.float32)
    plain.uvs = np.where(plain.positions[:, 1:2] < 12, buildings.PLINTH_V[1], buildings.PLINTH_V[0]) * np.ones((1, 2), np.float32)
    was = plain.uvs.copy(), stands.uvs.copy()
    assert beamng_level._feet_down([bricks, plain, stands], lambda xy: np.where(xy[:, 0] > 150, 12.0, 7.0)) == 2
    assert np.allclose(bricks.uvs[:, 1], (15 - bricks.positions[:, 1]) / 2.4) and np.allclose(bricks.uvs[:, 0], bricks.positions[:, 0])
    assert (plain.uvs == was[0]).all() and (stands.uvs == was[1]).all()  # past the plain band at a storey's foot is another storey
