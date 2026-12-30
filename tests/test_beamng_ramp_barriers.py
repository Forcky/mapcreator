"""The barriers of a BeamNG level's side bridges, where two of them part (`core.beamng.side_bridges.falls`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core.beamng import side_bridges


def _deck(a, b, width: float, others: list, z=(10.0, 10.0)) -> side_bridges.Bridge:
    """A straight deck, open to the lanes of the `others` as a level's are."""
    n = int(np.hypot(b[0] - a[0], b[1] - a[1])) + 1
    line = np.linspace(a, b, n)
    lanes = shapely.union_all([shapely.LineString(ends).buffer(w / 2 + side_bridges.OFF_LANES_M, cap_style="flat") for ends, w in others])
    top = np.linspace(*z, n)
    return side_bridges.Bridge(line, top, width, top, [0], [], lanes, np.zeros(n))


def _pieces(found: list[side_bridges.Bridge], ground: float = 0.0, also=(), wider=None) -> list[tuple]:
    wider = wider or side_bridges.tapers(found, [np.column_stack(road) for road in also])
    asphalt = side_bridges.Asphalt([*map(side_bridges.tapered, found, wider), *also])
    return [side_bridges.pieces(b, None, (asphalt, lambda xy: np.full(len(xy), ground)), more)
            for b, more in zip(side_bridges.opened(found, wider), wider)]


def _rails(found: list[side_bridges.Bridge], ground: float = 0.0, also=(), wider=None) -> list[np.ndarray]:
    return [np.concatenate([p.pos for p in made[2]]) for made in _pieces(found, ground, also, wider)]


def test_two_decks_that_part_at_a_flat_angle_have_a_barrier_all_along_their_outside():
    """In Brisbane there was none for up to 13 m of a ramp's outer edge, with 12 m to fall."""
    road, ramp = ([(0, 0), (120, 0)], 8.0), ([(20, 0), (120, -6)], 5.0)
    found = [_deck(*road[0], road[1], [ramp]), _deck(*ramp[0], ramp[1], [road])]
    lanes = [shapely.LineString(line).buffer(width / 2, cap_style="flat") for line, width in (road, ramp)]
    outside = [p for p in shapely.points(shapely.get_coordinates(shapely.segmentize(shapely.union_all(lanes).exterior, 1.0))) if 2 < p.x < 118 and p.y < -3.9]
    assert len(outside) > 100

    def furthest(rails) -> float:
        near = shapely.MultiPoint(np.concatenate(rails)[:, :2])
        return max(near.distance(p) for p in outside)
    assert furthest([np.concatenate([p.pos for p in side_bridges.pieces(b)[2]]) for b in found]) > 4  # as it was: a gap of 12 m
    rails = _rails(found)
    assert furthest(rails) < 1.6
    for mine, other in zip(rails, reversed(lanes)):
        assert not shapely.contains_xy(other, *mine[:, :2].T).any()  # and none in the other's lanes


@pytest.mark.parametrize(("up", "has"), [(0.0, False), (0.4, False), (-1.2, True)])
def test_a_road_across_a_deck_s_end_keeps_it_open_where_it_s_level(up, has):
    cross = [(40, -20), (40, 20)]
    b = _deck((0, 0), (60, 0), 6.0, [(cross, 6.0)])
    line = np.linspace(*cross, 41)
    rails, = _rails([b], also=[(line, np.full(41, 10.0 + up), np.full(41, 6.0))])
    assert (np.abs(rails[:, 0] - 40) < 2.5).any() == has  # one that goes under it at a car's height has the barrier over it


def test_a_deck_s_edge_that_is_no_higher_than_the_ground_stays_as_open_as_it_was():
    b = _deck((0, 0), (60, 0), 6.0, [([(40, -20), (40, 20)], 6.0)])
    assert (np.abs(_rails([b])[0][:, 0] - 40) < 2.5).any() and not (np.abs(_rails([b], ground=9.5)[0][:, 0] - 40) < 2.5).any()


def test_a_deck_s_edge_over_a_steep_bank_has_a_barrier():
    """Where Newton Road in Auckland leaves its bridge there's 0.8 m to the ground, and then a bank down to the motorway."""
    b = _deck((0, 0), (60, 0), 6.0, [([(40, -20), (40, 20)], 6.0)])
    asphalt = side_bridges.Asphalt([side_bridges.tapered(b, np.zeros((61, 2)))])
    for down, has in ((0.5, True), (0.1, False)):
        rail = np.concatenate([p.pos for p in side_bridges.pieces(b, None, (asphalt, lambda xy: 9.2 - down * np.maximum(np.abs(xy[:, 1]) - 3.75, 0)))[2]])  # noqa: B023
        assert (np.abs(rail[:, 0] - 40) < 2.5).any() == has


def test_a_deck_narrows_from_the_width_of_the_road_that_goes_on_to_it():
    """At Coronation Drive in Brisbane three lanes part into a deck of two and a ramp of one. The deck's barrier started in the third lane."""
    road, deck, ramp = ([(-100, 0), (0, 0)], 10.5), ([(0, 0), (120, 8)], 7.0), ([(0, 0), (120, -10)], 4.0)
    all_ = (road, deck, ramp)
    found = [_deck(*line, width, [o for o in all_ if o[0] is not line]) for line, width in all_]
    wider = side_bridges.tapers(found, [])
    assert not wider[0].any() and wider[1].max(0).tolist() == [1.75, 0.0] and wider[2].max(0).tolist() == [0.0, 3.25]  # each on its outer side
    assert (wider[1][22:] == 0).all() and (np.diff(wider[2][:, 1]) <= 0).all()
    into_the_ramp = shapely.LineString([(-10, -3.5), (0, -3.5), (20, -2.6), (60, -5.0)]).buffer(1.2)  # from the third lane
    ahead = shapely.LineString([(-10, 3.5), (0, 3.5), (20, 3.1), (60, 5.75)]).buffer(1.2)  # and from the first

    def in_the_way(rails) -> bool:
        return any(shapely.contains_xy(lane, *r[:, :2].T).any() for r in rails for lane in (into_the_ramp, ahead))
    assert in_the_way(_rails(found, wider=[np.zeros_like(w) for w in wider]))  # as it was
    made = _pieces(found)
    rails, seal = (np.concatenate([p.pos[p.tri.ravel()] for m in made for p in m[k]]) for k in (2, 0))
    assert not in_the_way([rails])
    on = shapely.union_all(shapely.polygons(seal[:, :2].reshape(-1, 3, 2)))
    assert on.buffer(0.01).contains(into_the_ramp) and on.buffer(0.01).contains(ahead)  # there's a deck under it
    for side in (1, -1):  # and no gap in its barrier that a car would fall through
        edge = [p for p in shapely.points(shapely.get_coordinates(shapely.segmentize(on.exterior, 1.0))) if -98 < p.x < 118 and p.y * side > 1.9 + max(p.x, 0) / 16]
        assert len(edge) > 200 and max(shapely.MultiPoint(rails[:, :2]).distance(p) for p in edge) < 1.6


def test_a_deck_as_wide_as_the_road_before_it_or_at_another_height_stays_as_it_is():
    one = _deck((0, 0), (60, 0), 7.0, [])
    before = np.linspace((-50, 0), (0, 0), 51)
    for up, width, line in ((0.0, 7.0, before), (3.0, 10.5, before), (0.0, 10.5, before[:, ::-1])):  # that last one comes in from the side
        assert not side_bridges.tapers([one], [np.column_stack([line, np.full(51, 10.0 + up), np.full(51, width)])])[0].any()
    assert side_bridges.tapers([one], [np.column_stack([before, np.full(51, 10.0), np.full(51, 10.5)])])[0].max() == 1.75


def test_a_barrier_ends_where_the_route_s_footway_begins_and_a_short_one_is_left_out():
    """Where a link leaves Newton Road's bridge its wall went on for a metre into the road's footway, and the game's driver hit its end each
    time it turned there. A metre of wall stood by itself further on."""
    link, route = _deck((0, 0), (40, 0), 4.0, []), (np.array([[0.0, -20], [0, 20]]), np.array([10.0, 10]))
    ends = {wide: _rails([link], also=[(*route, np.array([wide, wide]))])[0][:, 0].min() for wide in (10.0, 12.0)}
    assert 4 < ends[10.0] < 6 and ends[12.0] == pytest.approx(ends[10.0] + 1, abs=0.1)
    beside = [(np.array([[a, 3.0], [z, 3.0]], float), np.array([10.0, 10]), np.array([3.0, 3.0])) for a, z in ((5, 20), (22.5, 35))]
    left = _rails([link], also=beside)[0]
    assert not ((left[:, 1] > 0) & (left[:, 0] > 5) & (left[:, 0] < 34)).any()
    assert ((left[:, 1] > 0) & (left[:, 0] < 4)).any() and ((left[:, 1] < 0) & (np.abs(left[:, 0] - 21) < 2)).any()


def test_two_decks_that_meet_at_an_angle_have_no_gap_at_their_outer_edge():
    """Each is as square at its end as a box. On Newton Road's bridge a slit of 25 cm was left, with 13 m under it."""
    turn = np.radians(6)
    one, other = _deck((-60, 0), (0, 0), 10.0, []), _deck((0, 0), (60 * np.cos(turn), 60 * np.sin(turn)), 10.0, [])
    laps = side_bridges.laps([one, other, _deck((0, 0), (0, 60), 10.0, []), _deck((-60, 40), (0, 40), 10.0, [])])
    assert laps[0] == pytest.approx((0, 5 * np.tan(turn) + side_bridges.LAP_M), abs=1e-3) and laps[1] == pytest.approx(laps[0][::-1]) and laps[2:] == [(0, 0)] * 2

    def covered(lap) -> bool:
        tops = [p.pos[p.tri][:, :, :] for b, by in zip((one, other), lap) for p in side_bridges.pieces(b, lap=by)[1]]
        flat = [t for t in np.concatenate(tops) if np.ptp(t[:, 2]) < 0.02 and t[0, 2] > 9.9]
        return shapely.union_all([shapely.Polygon(t[:, :2]).buffer(1e-6) for t in flat]).contains(shapely.Point(0.2, -4.9))
    assert covered(laps) and not covered([(0, 0), (0, 0)])
