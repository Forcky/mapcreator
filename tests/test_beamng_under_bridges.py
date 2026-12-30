"""Streets that a low bridge stands in are off the BeamNG level's traffic map (`pipeline.beamng_level._under_bridges`)."""

import numpy as np
import shapely

from mapcreator.core import railways
from mapcreator.core.beamng.side_bridges import Bridge
from mapcreator.core.scene import Mesh
from mapcreator.pipeline import beamng_level


def _road(name: str, x: float, material: str = "side_road", width: float = 7.0, lanes=(1, 1)) -> dict:
    return {"name": name, "material": material, "drivability": 1.0, "nodes": [[x, y, 0.0, width] for y in (-50.0, 0.0, 50.0)],
            "lanesLeft": lanes[0], "lanesRight": lanes[1]}


def _slab(name: str, x: tuple[float, float], z: float, material: str = "bridge_concrete") -> Mesh:
    """A bridge's underside, 10 m wide, across roads that run along y. In the game's axes, where up is y."""
    a, b = x
    pos = np.array([[a, z, -5], [b, z, -5], [b, z, 5], [a, z, 5]], np.float32)
    return Mesh(name, material, pos, np.zeros((4, 3), np.float32), np.zeros((4, 2), np.float32), np.array([[0, 1, 2], [0, 2, 3]]))


def test_the_traffic_keeps_off_a_street_that_a_bridge_is_too_low_over():
    no = shapely.Polygon()
    roads = [_road("road_1_0", 0), _road("road_2_0", 40), _road("road_3_0", 0, "side_road_unseen"), _road("route_1", 0)]
    low, high = _slab("SIDE_BRIDGE_BRIDGE_CONCRETE_2", (-10, 10), 1.4), _slab("BRIDGE_1_U", (-10, 10), 1.8)
    assert beamng_level._under_bridges(roads, [low], no) == {"road_1_0": None}  # not one on a deck of its own, nor the track itself
    assert not beamng_level._under_bridges(roads, [high], no)  # a car fits under it
    assert not beamng_level._under_bridges(roads, [_slab("SIDE_BRIDGE_ROAD", (-10, 10), 0.4, "road_side_bridge"), _slab("SHED_1", (-10, 10), 1.4)], no)
    assert not beamng_level._under_bridges(roads, [low], shapely.box(-12, -6, 12, 6))  # it's cut open there
    assert not beamng_level._under_bridges(roads, [], no)


def test_a_wide_street_beside_a_low_deck_has_fewer_lanes():
    beside = _slab("SIDE_BRIDGE_BRIDGE_CONCRETE", (3.7, 20), 0.6)  # its edge is 3.7 m from the middle of a street 9.6 m wide
    assert beamng_level._under_bridges([_road("road_1_0", 0, width=9.6, lanes=(3, 0))], [beside], shapely.Polygon()) == {"road_1_0": (2, 0)}


def test_a_railway_that_stands_up_through_a_deck_is_left_out_there():
    y = np.arange(-50.0, 51, 2)
    line, no = np.column_stack([np.zeros(len(y)), y]), np.zeros(len(y))
    deck = Bridge(line, np.full(len(y), 6.0), 7.0, no, [0], [], (False, False), no)
    def track(z: float, material: str = "ballast") -> list[Mesh]:
        return [_slab("RAILWAY_0", (x, x + 4.0), z, material) for x in range(-20, 20, 4)]
    cut = beamng_level._through_decks(track(6.5), [deck])
    assert cut.contains(shapely.Point(3.4, 0)) and not cut.intersects(shapely.Point(4.5, 0)) and cut.area > 7 * 99
    assert beamng_level._through_decks(track(5.0), [deck]).is_empty and beamng_level._through_decks(track(11.0), [deck]).is_empty  # under it or over it
    assert beamng_level._through_decks(track(6.5, railways.FLUSH), [deck]).is_empty  # a tram's rails are in the road
    assert beamng_level._through_decks([], [deck]).is_empty and beamng_level._through_decks(track(6.5), []).is_empty


def test_the_traffic_keeps_off_streets_that_lead_only_to_a_closed_one():
    def street(name, *along, one=True, open_=1.0):
        return {"name": name, "drivability": open_, "oneWay": one, "nodes": [[*p, 7.0] for p in along]}
    shut = street("road_9_0", (100, 0, 0), (130, 0, 0), one=False, open_=-1.0)
    lane, stub = street("road_1_0", (0, 0, 0), (84, 0, 0)), street("road_2_0", (84, 0, 0), (100, 0, 0), one=False)
    before, back = {"road_9_0", "road_1_0", "road_2_0", "road_3_0"}, street("road_3_0", (84, 0, 0), (0, 4, 0))
    ahead = beamng_level._ahead_of
    assert ahead(before, [shut, lane, stub]) == {"road_1_0", "road_2_0"}  # no room to turn round in the 16 m before it
    assert ahead(before, [shut, lane, stub, back]) == {"road_1_0", "road_2_0"}  # nor on the spot into the lanes that come back
    assert ahead(before, [shut, lane, stub, street("route", (84, -50, 0), (84, 50, 0))]) == {"road_2_0"}  # there's a way off it here
    assert ahead(before, [shut, lane, stub, street("route", (84, -50, 6), (84, 50, 6))]) == {"road_1_0", "road_2_0"}  # that one's on a bridge
    assert ahead(before, [shut, lane, stub, street("road_4_0", (84, 60, 0), (84, 0, 0))]) == {"road_1_0", "road_2_0", "road_4_0"}  # this comes in too
    assert not ahead(before - {"road_9_0"}, [shut, lane, stub])  # it never had any traffic: the street's own end
    long = street("road_2_0", (50, 0, 0), (100, 0, 0), one=False)
    assert not ahead(before, [shut, long]) and not ahead(before, [lane, stub])  # a long street's cars turn round
