"""Room for a car on the bridges of a BeamNG level's side roads (`core.beamng.headroom`)."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core.beamng import headroom, side_bridges
from mapcreator.core.scene import Mesh
from mapcreator.pipeline import beamng_level

S = np.arange(0, 201.0)


def _deck(xy, z, width: float = 7.0, over: float = 5.0) -> side_bridges.Bridge:
    z = np.broadcast_to(z, (len(xy),)).astype(float).copy()
    return side_bridges.Bridge(xy, z, width, np.full(len(xy), over), [0], [], shapely.Polygon(), z - over)


def _ramp(z: tuple[float, float] = (10, 4)) -> side_bridges.Bridge:
    """One that leaves a road along x at its start, a metre further from it for every twelve from there on."""
    return _deck(np.column_stack([S, np.where(S < 10, 0.3 * S, 3 + 0.08 * (S - 10))]), np.interp(S, [0, 200], z), 4.0)


def _motorway(z: float = 10.0) -> side_bridges.Bridge:
    return _deck(np.column_stack([S, 0 * S]), z, 10.5)


def test_two_decks_side_by_side_keep_their_barriers_out_of_each_other_s_lanes():
    one, other = headroom.apart([_motorway(), _deck(np.column_stack([S, 0 * S + 8.8]), 10.3, 10.5)], [], lambda b: 3)
    room = 8.8 - one.width / 2 - other.width / 2
    assert room == pytest.approx(side_bridges.BESIDE_M + headroom.BARRIER_M) and one.width >= 3 * headroom.LANE_M


def test_the_wider_of_two_gives_what_the_other_has_none_of():
    """On Auckland's motorway one half was as narrow as its lanes let it be, and had the other's barrier 0.8 m inside its edge for 700 m."""
    one, other = headroom.apart([_deck(np.column_stack([S, 0 * S]), 10.0, 7.9), _deck(np.column_stack([S, 0 * S + 8.8]), 10.0, 12.3)], [], lambda b: 3)
    assert one.width == pytest.approx(3 * headroom.LANE_M) and other.width >= 3 * headroom.LANE_M
    assert 8.8 - one.width / 2 - other.width / 2 == pytest.approx(side_bridges.BESIDE_M + headroom.BARRIER_M, abs=0.1)


def test_two_halves_of_a_road_each_as_wide_as_both_get_room_too():
    """The map had five lanes for each half of a bridge in Auckland that had three, and the edge of one stood in the middle of the other."""
    one, other = headroom.apart([_deck(np.column_stack([S, 0 * S + y]), 10.0, 17.5) for y in (0, 10.5)], [], lambda b: 3)
    assert one.width == other.width and 3 * headroom.LANE_M < one.width <= 10.5 - side_bridges.BESIDE_M - headroom.BARRIER_M + 0.01


@pytest.mark.parametrize("other", [_ramp(), _deck(np.column_stack([0 * S + 50, S - 100]), 10.0), _deck(np.column_stack([S, 0 * S + 8.8]), 16.0)])
def test_a_deck_is_as_wide_as_before_beside_a_ramp_that_leaves_it_and_one_that_crosses_it_or_is_far_over_it(other):
    first = _motorway()
    assert headroom.apart([first, other], [], lambda b: 3) == [first, other]


def test_a_deck_beside_the_route_s_own_bridge_clears_its_barrier():
    route = headroom.Road(np.column_stack([S, 0 * S]), 0 * S + 10, 6.8, 8.15)
    (one,) = headroom.apart([_deck(np.column_stack([S, 0 * S + 13]), 10.0, 14.0)], [route], lambda b: 3)
    assert one.width == pytest.approx(2 * (13 - 8.15)) and one.width < 14


def test_a_ramp_is_as_high_as_the_road_it_leaves_until_it_s_clear_of_its_lanes():
    road, ramp = _motorway(), _ramp()
    (still, made), through, shut = headroom.level_with([road, ramp], [], lambda b: [])
    off = ramp.line[:, 1]
    on = off < (road.width + ramp.width) / 2
    assert ramp.top[on].min() < 8.4  # it had fallen this far below the road's edge
    assert np.allclose(made.top[on][1:-8], 10 - headroom.OVER_SEAL_M) and made.top[-1] == pytest.approx(4)
    assert np.abs(np.diff(made.top)).max() <= side_bridges.STEEPEST and through.is_empty and not shut
    assert np.allclose(still.top, road.top) and still.open_to.contains(shapely.Point(40, 5.4))  # and no barrier across it


def test_a_ramp_that_ends_beside_the_other_s_end_is_level_with_it_too():
    """Where a ramp of Auckland's motorway merges, each deck went on half a metre past the point they share, and the ramp's lay 32 cm
    higher in the other's lane: a car was damaged there, and one of four traffic cars hit the wall."""
    ramp = _ramp((10, 13))
    ramp = replace(ramp, line=ramp.line + (0, 0.6))
    _, made = headroom.level_with([_motorway(), ramp], [], lambda b: [])[0]
    on = ramp.line[:, 1] < 7.2
    assert ramp.top[on].max() > 10.35 and np.allclose(made.top[on][1:-8], 10 - headroom.OVER_SEAL_M)


def test_a_ramp_stays_as_it_was_where_it_would_take_the_room_under_or_over_it():
    under = headroom.level_with([_motorway(), _ramp((10, 16))], [], lambda b: [(60.0, 5.0, 8.0)])[0][1]  # a road 3 m under its own height there
    assert np.allclose(under.top, _ramp((10, 16)).top)
    assert not np.allclose(headroom.level_with([_motorway(), _ramp((10, 16))], [], lambda b: [])[0][1].top, under.top)


def test_a_ramp_with_no_length_to_come_down_past_the_road_it_leaves_is_shut():
    ramp = _ramp((10, 4))
    part = slice(0, 75)  # its lanes are clear of the other's only after 61 m
    short = side_bridges.Bridge(ramp.line[part], np.interp(S[part], [0, 74], [10, 4]), 4.0, ramp.gap[part], [7], [], ramp.open_to, ramp.floor[part] - 5)
    (_, same), _, shut = headroom.level_with([_motorway(), short], [], lambda b: [])
    assert shut == {7} and same.top is short.top


def test_a_ramp_off_the_route_s_bridge_goes_through_its_barrier_and_lies_under_its_slope():
    line = np.column_stack([S, 0 * S])
    route = headroom.Road(line, 0 * S + 10, 5.0, 6.35, 3.0, lambda xy: np.where(np.abs(xy[:, 1]) < 5, 10 - 0.03 * xy[:, 1], np.nan))
    (ramp,), through, _ = headroom.level_with([_ramp()], [route], lambda b: [])
    assert through.contains(shapely.Point(40, 5.2)) and not through.contains(shapely.Point(40, -5.2))
    assert ramp.top[20] == pytest.approx(10 - 0.03 * 4.99 - headroom.OVER_SEAL_M, abs=0.05)
    assert ramp.top[0] < 10 - 0.03 * 1.9  # its end too, which came up through the lane beside the middle


def test_a_ramp_lies_under_the_route_s_lanes_before_its_bridge_too():
    """In Sydney the last 12 m of one lay along the route just before the route's own bridge, up to 59 cm over a lane: a car that hit its end
    at 41 km/h was wrecked."""
    x = np.arange(-200.0, 101)
    road = Mesh("1ROAD_000", "road", np.array([[e, 10, n] for n in (-4, 4) for e in (-200, 100)], np.float32), np.zeros((4, 3)), np.zeros((4, 2)), np.array([[0, 1, 2], [1, 3, 2]]))
    r = SimpleNamespace(c={"bridge": x >= 0}, sec={"half_left": 0 * x + 4, "half_right": 0 * x + 4}, scene=SimpleNamespace(meshes=[road]),
                        route=SimpleNamespace(xy=np.column_stack([x, 0 * x]), z=0 * x + 10))
    ramp = _deck(np.column_stack([-S, 0.1 * S]), np.interp(S, [0, 200], [10, 16]), 4.0)
    (was,), _, _ = headroom.level_with([ramp], beamng_level._decks_of(r), lambda b: [])
    (made,), _, shut = headroom.level_with([ramp], [beamng_level._all_of(r)], lambda b: [])
    on = S < 60  # its edge is off the route's lanes from there on
    assert was.top[on].max() > 11.5 and made.top[on].max() < 10 and made.top[-1] == 16 and not shut


def test_a_short_ramp_lies_under_the_route_s_lanes_as_well():
    """Two in Sydney were too short for the rule: one of 7 m that lies on the lanes as a whole, and one of 17 m that's down on its bank at the
    other end and has no room for a car under it."""
    route = headroom.Road(np.column_stack([S - 100, 0 * S]), 0 * S + 10, 4.0, 5.35, 3.0)
    x = np.arange(0.0, 8)
    (short,), _, shut = headroom.level_with([_deck(np.column_stack([x, 0.1 * x]), 10 + 0.015 * x, 4.0)], [route], lambda b: [])
    assert short.top[:-1].max() < 10 and not shut
    steep = _deck(np.column_stack([x, 0.1 * x]), 10 - 0.1 * x, 4.0)  # its far end is as high as the next road, which the route's lanes aren't
    (same,), _, shut = headroom.level_with([steep], [route], lambda b: [])
    assert same.top is steep.top and not shut
    x = np.arange(0.0, 18)
    ramp = _deck(np.column_stack([x, 0.6 * x]), 10 + 0.05 * x, 4.0)
    ramp.floor[-4:] = ramp.top[-4:] - 0.05
    low = [(9.0, 4.0, 8.2)]  # how far along, how wide, and how high the road under it is: 1.4 m of room
    (made,), _, shut = headroom.level_with([ramp], [route], lambda b: low)
    on = ramp.line[:, 1] < 5.5
    assert made.top[on].max() < 10.02 and made.top[-1] == ramp.top[-1] and (made.top >= ramp.floor - 0.02).all() and not shut
    (kept,), _, shut = headroom.level_with([ramp], [route], lambda b: [(9.0, 4.0, 7.2)])  # a car fits under this one, and still has to
    assert shut and kept.top[on].max() < 10 and (kept.top[-6:] == ramp.top[-6:]).all()  # so it's shut, and no slab across the lanes


def test_a_ramp_too_steep_for_a_street_is_still_better_than_a_slab_across_the_route():
    """In Sydney the end of one, 7 m past the lanes, is 1.2 m over them: that's 1 in 5.6."""
    route = headroom.Road(np.column_stack([S - 100, 0 * S]), 0 * S + 10, 4.0, 5.35, 3.0)
    x = np.arange(0.0, 18)
    ramp = _deck(np.column_stack([x, 0.6 * x]), 10 + 0.09 * x, 4.0)
    ramp.floor[-3:] = ramp.top[-3:] - 0.05
    (made,), _, shut = headroom.level_with([ramp], [route], lambda b: [])
    on = ramp.line[:, 1] < 5.5
    assert made.top[on].max() < 10.05 and made.top[-1] == ramp.top[-1] and not shut
    assert 1 / 6 < np.diff(made.top).max() / np.hypot(1, 0.6) < 0.26


def test_the_other_half_of_a_road_beside_the_route_s_bridge_is_no_ramp_of_it():
    """Newton Road in Auckland parts into two halves on its bridge. The route's is wide where they part, and with that width all along it the
    other half was on its lanes to the end, and should have been as low as the motorway under them both: no traffic had it."""
    line = np.column_stack([S, 0 * S])

    def surface(xy):
        return np.where(np.abs(xy[:, 1]) < 3.4, 10.0, 0.0)  # the motorway is what's under it past its edge
    route = headroom.Road(line, 0 * S + 10, 5.8, 7.15, 3.0, surface, np.where(S < 15, 0, 2.4))
    half = _deck(np.column_stack([S, np.minimum(0.5 * S, 8.5)]), np.interp(S, [0, 40, 200], [10, 10, 13]), 6.8)
    (kept,), _, shut = headroom.level_with([half], [route], lambda b: [])
    assert not shut and kept.top[60:] == pytest.approx(half.top[60:]) and np.abs(kept.top - half.top).max() < 0.1
    assert headroom.apart([half], [route], lambda b: 2)[0].width == pytest.approx(6.8)


def test_a_footbridge_too_low_over_a_deck_is_lifted_and_comes_down_again_at_its_ramps_grade():
    corners = np.array([[90, -40], [93, -40], [93, 40], [90, 40]], float)
    soffit = np.array([[[*corners[k], 11.5] for k in tri] for tri in ((0, 1, 2), (0, 2, 3))])
    up = headroom.raised(soffit, [_motorway()])
    lifted = up(np.array([[91.5, 0], [91.5, 5.25 + 16], [91.5, 40]]))
    assert lifted == pytest.approx([headroom.CLEAR_M - 1.5, headroom.CLEAR_M - 1.5 - 2, 0], abs=0.05)
    column = np.array([[91.5, 0, 11.5], [91.5, 0, 5.0], [91.5, 0, 8.225]])
    assert headroom.lift(column, soffit, up, lambda xy: np.full(len(xy), 5.0)) == pytest.approx([3.1, 0, 1.55], abs=0.05)
    assert headroom.raised(soffit + [0, 0, 4], [_motorway()]) is None and headroom.raised(soffit - [0, 0, 6], [_motorway()]) is None


def _box(x: float, y: float, wide: float, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    ring = np.array([[x, y], [x + wide, y], [x + wide, y + wide], [x, y + wide]], float)
    walls = [[[*a, low], [*b, low], [*b, high]] for a, b in zip(ring, np.roll(ring, -1, axis=0))] + [
        [[*a, low], [*b, high], [*a, high]] for a, b in zip(ring, np.roll(ring, -1, axis=0))]
    return np.array(walls), np.array([[[*ring[k], high] for k in tri] for tri in ((0, 1, 2), (0, 2, 3))])


@pytest.mark.parametrize("foot, top", [(5.0, 10 - side_bridges.DEPTH_M - headroom.ROOF_M), (7.5, None)])
def test_a_shed_under_a_deck_is_as_high_as_the_room_there_or_left_out(foot, top):
    walls, roof = _box(100, -3, 5, foot, foot + 6)
    low = headroom.lowered(walls, roof, [_motorway()])
    tri = np.arange(3 * len(walls)).reshape(-1, 3)
    z, keep = headroom.under(walls.reshape(-1, 3), tri, low)
    assert (z.min(), z.max()) == pytest.approx((foot, top)) and keep.all() if top else not keep.any()


def test_a_building_that_a_deck_goes_over_is_under_it_however_high_it_s_said_to_be():
    """Four-storey buildings under Sydney's elevated freeway stood 4 to 18 m up through it, and 1.4 km of it had no traffic."""
    room = pytest.approx(10 - side_bridges.DEPTH_M - headroom.ROOF_M)
    assert headroom.lowered(*_box(100, -3, 5, 5.0, 30.0), [_motorway()])[0][3] == room  # all of it
    beside = _box(100, 0, 20, 5.0, 18.0)  # a third of it
    assert headroom.lowered(*beside, [_motorway()])[0][3] == room and not headroom.lowered(*_box(100, 0, 20, 5.0, 21.0), [_motorway()])
    # With the route's own bridge over the rest of it, more than half is.
    route = headroom.Road(np.array([(0, 14), (200, 14)], float), np.full(2, 10.0), 6.0, 7.0)
    assert headroom.lowered(*_box(100, 0, 20, 5.0, 21.0), [_motorway()], [route])


def test_a_building_round_a_yard_isn_t_under_the_deck_over_the_yard():
    ring = np.array([(90, -20), (120, -20), (120, 20), (90, 20), (90, 10), (115, 10), (115, -10), (90, -10)], float)
    walls = np.array([t for a, b in zip(ring, np.roll(ring, -1, axis=0)) for t in ([[*a, 5], [*b, 5], [*b, 13]], [[*a, 5], [*b, 13], [*a, 13]])], float)
    assert headroom._outline(walls).equals(shapely.Polygon(ring))
    assert headroom.lowered(walls, np.zeros((0, 3, 3)), [_motorway()]) == []


@pytest.mark.parametrize("place", [(100, 40, 5, 5.0, 11.0), (100, 4, 12, 5.0, 11.0), (100, 0, 20, 5.0, 21.0), (100, -3, 5, 5.0, 8.0)])
def test_a_building_beside_a_deck_a_tower_and_one_with_room_stay_as_they_are(place):
    assert headroom.lowered(*_box(*place), [_motorway()]) == []
