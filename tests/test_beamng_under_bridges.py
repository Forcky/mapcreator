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


def _parapet(name: str, *line, foot: float = 0.0, top: float = 0.8, material: str = "bridge_concrete") -> Mesh:
    """A barrier along a line, a metre a piece."""
    xy = shapely.get_coordinates(shapely.segmentize(shapely.LineString(line), 1.0))
    pos = np.array([[x, z, -y] for z in (foot, top) for x, y in xy], np.float32)
    k, n = np.arange(len(xy) - 1), len(xy)
    return Mesh(name, material, pos, np.zeros_like(pos), np.zeros((len(pos), 2), np.float32), np.concatenate([np.column_stack([k, k + 1, k + n]), np.column_stack([k + 1, k + n + 1, k + n])]))


def test_a_barrier_is_open_where_a_link_goes_through_it():
    """Newton Road in Auckland: two links between its halves left the route's bridge through its barrier, and cars hit it."""
    no = shapely.Polygon()
    link, beside = _road("road_1_0", 0, "x_unseen", 4.0), _road("road_2_0", 40)
    across, along = _parapet("BRIDGE_3", (-30, 0), (30, 0)), _parapet("RAIL_001", (43, -50), (43, 50))
    away = beamng_level._across([link, beside], [across, along], no)
    assert away.contains(shapely.box(-2.5, -0.4, 2.5, 0.4)) and away.area < 6 * 3 and not away.intersects(shapely.box(30, -50, 50, 50))
    flat = beamng_level._across([link], [_parapet("RAIL_001", (-4, -20), (4, 20))], no)  # it's in both lanes for longer
    assert flat.contains(shapely.box(-1.9, -9, 1.9, 9)) and flat.area < 6 * 30
    # The end of one that comes 1 m into the lane of the road beside it, as at Upper Queen Street: 4 cars scraped along it. And two places.
    wide = _road("road_3_0", 0, "x_unseen", 7.0)
    into, clear = _parapet("BRIDGE_3", (3.7, -30), (3.7, -5), (2.4, 5)), _parapet("BRIDGE_4", (3.3, 20), (3.3, 40))
    side = beamng_level._across([wide], [into, clear], no)
    assert side.contains(shapely.box(2.3, 0, 3.4, 5)) and not side.intersects(shapely.box(-9, 18, 9, 45)) and not side.intersects(shapely.box(-9, -45, 9, -20))
    two = beamng_level._across([link], [_parapet("RAIL_1", (-9, -40), (9, -40)), _parapet("RAIL_2", (-9, 40), (9, 40))], no)
    assert len(shapely.get_parts(two)) == 2 and two.area < 2 * 6 * 3
    for road, some, through in (([link], [_parapet("BRIDGE_3", (-30, 0), (30, 0), foot=3, top=4)], no), ([link], [across], shapely.box(-31, -1, 31, 1)),
                                ([link | {"drivability": -1.0}], [across], no), ([_road("route_1", 0)], [across], no), ([link], [], no), ([], [across], no)):
        assert beamng_level._across(road, some, through).is_empty
    assert all(beamng_level.BARRIERS.match(n) for n in ("BRIDGE_3", "FURNITURE_BRIDGE_3_RAIL", "RAIL_001", "1WALL_RAIL_001"))
    assert not any(beamng_level.BARRIERS.match(n) for n in ("BRIDGE_3_U", "RAILWAY_1", "SIDE_BRIDGE_STEEL"))


def test_the_traffic_keeps_off_a_bridge_that_runs_into_the_next():
    def into(*edges, up: float = 0.0) -> dict:
        y = np.arange(-50.0, 51)
        lanes = {name: np.column_stack([np.full(len(y), x), y, up * np.cos(np.pi * y / 100)]) for name, x in (("road_1_0", 0.0), ("road_2_0", 40.0))}
        roads = [_road("road_1_0", 0, "x_unseen"), _road("road_2_0", 40, "x_unseen"), _road("road_3_0", 0), _road("route_1", 0, "x_unseen")]
        return beamng_level._into_a_bridge(roads, [_parapet("SIDE_BRIDGE_BRIDGE_CONCRETE", *line, foot=foot, top=top) for line, foot, top in edges], lanes)
    across = (-20, 10), (20, 10)
    assert into((across, -0.4, 0.5)) == {"road_1_0": None} and not into()
    assert not into((across, -0.4, 0.35)) and not into((((3, -50), (3, 50)), -0.4, 0.8))  # it gets over that, and drives beside this
    assert not into((((0, -5), (0, 5)), 0.7, 0.9), up=0.9)  # its own deck, in the middle of a hump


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
    under = street("road_9_0", (100, 0, -4), (130, 0, -4), one=False, open_=-1.0)
    assert ahead(before, [under, lane, stub]) == {"road_1_0", "road_2_0"}  # it's closed as it's 4 m lower where they meet: they end in the air
    assert not ahead(before, [street("road_9_0", (100, -20, -4), (100, 20, -4), open_=-1.0), lane, stub])  # that one goes under the end of it
    assert not ahead(before - {"road_9_0"}, [shut, lane, stub])  # it never had any traffic: the street's own end
    long = street("road_2_0", (50, 0, 0), (100, 0, 0), one=False)
    assert not ahead(before, [shut, long]) and not ahead(before, [lane, stub])  # a long street's cars turn round
