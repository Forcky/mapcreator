"""What the game makes of a level's roads (`core.beamng.road_map`)."""

import numpy as np
import pytest

from mapcreator.core.beamng import road_map
from mapcreator.pipeline import beamng_level


def a_road(points, z, width):
    p = np.array(points, float)
    return np.column_stack([p, np.broadcast_to(z, len(p)), np.full(len(p), float(width))])


def made_one(a, b):
    apart = np.linalg.norm(a[:, None, :3] - b[None, :, :3], axis=2)
    return (apart < np.maximum(a[:, None, 3], b[None, :, 3]) / 2).any()


def test_a_road_is_not_joined_to_the_one_it_goes_over():
    """The Southern Motorway in Auckland, 14 m wide and 5.5 m over a street: a car left it for the street, over the side of the bridge."""
    motorway = a_road([(x, 0) for x in range(-40, 41, 10)], 65.0, 14)
    street = a_road([(1, y) for y in range(-42, 43, 12)] + [(1, 60)], 59.5, 7)
    street = np.insert(street, 4, [1.0, 1.0, 59.5, 7.0], axis=0)
    assert made_one(motorway, street)
    over, under = road_map.over_each_other([motorway, street])
    assert not made_one(over, under) and np.array_equal(under, street)
    assert len(over) == len(motorway) - 1 and np.array_equal(over[[0, -1]], motorway[[0, -1]])


def test_a_road_that_bends_there_has_its_point_further_along():
    ramp = a_road([(-30, 0), (0, 0), (0, 30)], 6.0, 14)
    street = a_road([(-20, -20), (1, -1), (20, 20)], 0.0, 7)
    over, under = road_map.over_each_other([ramp, street])
    assert len(over) == 3 and not made_one(over, under)
    # Its end stays where it is, and the street gives.
    ramp = a_road([(0, 0), (0, 30)], 6.0, 14)
    over, under = road_map.over_each_other([ramp, street])
    assert np.array_equal(over, ramp) and not made_one(over, under)


def test_a_point_moved_clear_of_one_road_is_clear_of_the_next_too():
    ramp = a_road([(-30, 0), (0, 0), (0, 40)], 6.0, 14)
    streets = [a_road([(-20, -20), (1, -1), (20, 20)], 0.0, 7), a_road([(-20, 9), (0, 9), (20, 9)], 0.0, 7), a_road([(-9, 20), (-9, 1), (-9, -20)], 0.0, 7)]
    over, *under = road_map.over_each_other([ramp, *streets])
    assert not any(made_one(over, s) for s in under)


@pytest.mark.parametrize("z", [0.0, 1.0, 9.0])
def test_roads_that_meet_or_have_room_stay_as_they_are(z):
    a, b = a_road([(-30, 0), (0, 0), (30, 0)], z, 14), a_road([(0, -30), (0, 1), (0, 30)], 0.0, 7)
    assert all(map(np.array_equal, road_map.over_each_other([a, b]), (a, b)))
    a[:, 2] = 6.0  # a third road meets it at that point
    kept = road_map.over_each_other([a, b, a_road([(0, 0), (-20, 20)], 6.0, 7)])
    assert np.array_equal(kept[0], a) and not made_one(kept[0], kept[1])


def test_a_road_closed_to_traffic_is_left_out():
    def road(name, nodes, drivability):
        return {"name": name, "nodes": nodes.tolist(), "drivability": drivability, "useSubdivisions": False}
    a, b = a_road([(-30, 0), (0, 0), (30, 0)], 6.0, 14), a_road([(0, -30), (0, 1), (0, 30)], 0.0, 7)
    roads = [road("road_1_0", a, 1.0), road("road_2_0", b, -1.0)]
    assert beamng_level._one_over_another(roads) == roads
    roads[1]["drivability"] = 1.0
    assert [len(o["nodes"]) for o in beamng_level._one_over_another(roads)] == [2, 3]
