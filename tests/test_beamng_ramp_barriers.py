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


def _rails(found: list[side_bridges.Bridge], ground: float = 0.0, also=()) -> list[np.ndarray]:
    asphalt = side_bridges.Asphalt([*((b.line, b.top, np.full(len(b.line), b.width)) for b in found), *also])
    return [np.concatenate([p.pos for p in side_bridges.pieces(b, None, lambda b, side: side_bridges.falls(b, side, asphalt, lambda xy: np.full(len(xy), ground)))[2]])
            for b in found]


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
