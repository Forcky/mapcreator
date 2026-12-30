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
