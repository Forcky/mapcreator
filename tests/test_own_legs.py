"""A route down one side of a divided road and up the other: neither side is built over the other (`core.own_legs`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import centreline as cl
from mapcreator.core import mesh, own_legs


def out_and_back(apart: float, length: float = 400.0) -> np.ndarray:
    """East along y = 0, round a half circle 40 m across the wide end, and back west, narrowing to `apart` metres from
    the way out between x = 100 and 200. A station every metre."""
    x = np.arange(0.0, length + 0.5)
    y = apart + (40.0 - apart) * np.clip(np.maximum(100.0 - x, x - 200.0) / 200.0, 0.0, 1.0)
    t = np.linspace(-np.pi / 2, np.pi / 2, 60)[1:-1]
    r = y[-1] / 2
    turn = np.column_stack([length + r * np.cos(t), r + r * np.sin(t)])
    line = np.vstack([np.column_stack([x, 0 * x]), turn, np.column_stack([x, y])[::-1]])
    s = cl.cumulative(line)
    at = np.arange(0.0, s[-1])
    return np.column_stack([np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])])


def road(xy: np.ndarray):
    s = cl.cumulative(xy)
    return s, np.unwrap(np.arctan2(*np.gradient(xy, axis=0).T[::-1])), np.zeros(len(s))


@pytest.mark.parametrize("apart", [5.5, 6.7, 8.0])
def test_two_legs_closer_than_their_widths_keep_off_each_other(apart):
    xy = out_and_back(apart)
    s, heading, z = road(xy)
    half = np.full(len(s), 3.7)
    legs = own_legs.half_way(s, xy, heading, z, 9.7)
    assert not np.isfinite(legs["R"]).any()  # the other leg is on the left both ways
    assert legs["L"].min() == pytest.approx(apart / 2, abs=0.05)
    left = own_legs.narrowed(half, legs["L"], 1.0)
    assert np.all(left <= legs["L"] - own_legs.NOSE_M + 1e-9) and np.abs(np.diff(left)).max() < 0.1
    assert left.max() == 3.7 and own_legs.no_kerb(half, legs["L"])[150]
    kw = dict(slope_l=np.full(len(s), 0.03), slope_r=np.full(len(s), 0.03), dem_sample=lambda e, n: np.zeros(len(e)))
    straight = np.zeros(len(s))

    def over(ribbon) -> float:
        """How much of one leg's road the other's ground covers, m2."""
        def strip(rows, cols):
            e, n = ribbon.e[rows][:, cols], ribbon.n[rows][:, cols]
            return shapely.Polygon(np.vstack([np.column_stack([e[:, 0], n[:, 0]]),
                                              np.column_stack([e[:, -1], n[:, -1]])[::-1]])).buffer(0)
        out, back = np.flatnonzero(s < 380), np.flatnonzero(s > s[-1] - 380)
        return strip(out, ribbon.road_cols).intersection(strip(back, slice(None))).area

    plain = mesh.build_ribbon(xy, z, heading, straight, half, half, **kw)
    beside = dict(leg_l=legs["L"], leg_r=legs["R"])
    kept = mesh.build_ribbon(xy, z, heading, straight, left, half, **kw, **beside)
    assert over(plain) > 50.0 and over(kept) < 0.01


def test_a_bridge_s_skirt_and_the_guard_rails_stop_half_way_to_the_other_leg_too():
    # The City West Link in Sydney, up one side and back down the other (Dec 2026): grass covered 2 m of the other
    # leg's lane along a bridge, and its guard rails stood half a metre in the lane.
    xy = out_and_back(7.4)
    s, heading, z = road(xy)
    legs = own_legs.half_way(s, xy, heading, z, 9.7)
    half = np.full(len(s), 3.7)
    left = own_legs.narrowed(half, legs["L"], 1.0)
    straight, slope = np.zeros(len(s)), np.full(len(s), 0.03)
    strip = (np.where((s > 80) & (s < 220), 1.0, np.nan), np.zeros(len(s)))  # its kerb strip, under the parapet
    rb = mesh.build_ribbon(xy, z, heading, straight, left, half, slope, slope, lambda e, n: np.zeros(len(e)),
                           verge_l=strip, leg_l=legs["L"], leg_r=legs["R"])
    on = (s > 90) & (s < 210)
    past = np.hypot(rb.e[:, 0] - xy[:, 0], rb.n[:, 0] - xy[:, 1])[on]  # the skirt's outer edge
    assert np.all(past < (2 * legs["L"] - left)[on])  # short of the other leg's road
    across = np.hypot(rb.e - xy[:, :1], rb.n - xy[:, 1:])[on][:, :rb.road_cols.start + 1]
    assert np.all(np.diff(across, axis=1) < 0)  # its columns still in order

    beyond = own_legs.barrier_beyond(left, legs["L"], 1.0)
    assert np.all((left + beyond)[on] < legs["L"][on]) and beyond.min() >= own_legs.BARRIER_CLEAR_M
    assert np.all(own_legs.barrier_beyond(half, legs["R"], 1.0) == 1.0)  # where nothing's beside, as it was


def test_a_hairpin_a_crossing_and_legs_that_meet_are_left_alone():
    t = np.linspace(-np.pi / 2, np.pi / 2, 20)
    hairpin = np.vstack([np.column_stack([np.arange(-40.0, 0), np.full(40, -5.0)]), np.column_stack([5 * np.cos(t), 5 * np.sin(t)]),
                         np.column_stack([-np.arange(1.0, 12), np.full(11, 5.0)])])
    s, heading, z = road(hairpin)
    assert not any(np.isfinite(d[(s > 35) & (s < 60)]).any() for d in own_legs.half_way(s, hairpin, heading, z, 4.0).values())
    a = np.arange(0.0, 200.0)
    loop = np.vstack([np.column_stack([a, 0 * a]), np.column_stack([200 + 0 * a, a]),
                      np.column_stack([200 - a / 2, 200 + 0 * a]), np.column_stack([100 + 0 * a, 200 - 2 * a])])
    s, heading, z = road(loop)  # crosses its way out at a right angle
    assert not np.isfinite(np.concatenate(list(own_legs.half_way(s, loop, heading, z, 9.7).values()))).any()
    joining = out_and_back(2.0)
    s, heading, z = road(joining)
    assert not np.isfinite(own_legs.half_way(s, joining, heading, z, 9.7)["L"]).any()
    # And a leg far above the other, as over a bridge, isn't beside it.
    apart = out_and_back(6.7)
    s, heading, z = road(apart)
    assert not np.isfinite(own_legs.half_way(s, apart, heading, np.where(s > s[-1] / 2, 6.0, 0.0), 9.7)["L"]).any()


def test_a_hairpin_s_legs_keep_to_their_own_half_however_far_one_is_above_the_other():
    # The Furka Pass (Dec 2026): 6.9 m apart and 5.2 m in height, and the bank below the upper one lay over the lower lane.
    xy = out_and_back(6.7)
    s, heading, _ = road(xy)
    z = np.interp(s, [s[-1] / 2 - 25, s[-1] / 2 + 25], [0.0, 6.0])
    ground = np.ones(len(s), bool)
    legs = own_legs.half_way(s, xy, heading, z, 9.7, grounded=ground)
    assert legs["L"].min() == pytest.approx(6.7 / 2, abs=0.05) and np.isfinite(legs["L"][110:190]).all()
    # One on a bridge there, or in a tunnel, goes over or under the other.
    bridge = ground & ~((s > 80) & (s < 220))
    assert not np.isfinite(own_legs.half_way(s, xy, heading, z, 9.7, grounded=bridge)["L"][100:200]).any()

    half, flat = np.full(len(s), 3.5), np.zeros(len(s))
    slope = np.full(len(s), 0.03)
    # The bank between them, from the upper one's edge to the lower one's.
    dem = lambda e, n: 6.0 * np.clip((np.asarray(n) - 1.0) / 4.7, 0.0, 1.0)  # noqa: E731
    lower = np.column_stack([xy[110:190, 0], xy[110:190, 1] + 2.4])  # in the lower one's lane, a metre from its edge

    def over(**kw) -> int:
        left = own_legs.narrowed(half, legs["L"], 1.0) if kw else half
        rb = mesh.build_ribbon(xy, z, heading, flat, left, half, slope, slope, dem, **kw)
        up = np.arange(len(s)) > len(s) / 2
        outline = np.vstack([np.column_stack([rb.e[up, 0], rb.n[up, 0]]), np.column_stack([rb.e[up, -1], rb.n[up, -1]])[::-1]])
        return int(shapely.contains_xy(shapely.Polygon(outline).buffer(0), *lower.T).sum())

    assert over() > 50 and over(leg_l=legs["L"], leg_r=legs["R"]) == 0


def test_no_kerb_runs_across_a_leg_that_crosses_or_meets_this_one():
    a = np.arange(0.0, 200.0)
    loop = np.vstack([np.column_stack([a, 0 * a]), np.column_stack([200 + 0 * a, a]),
                      np.column_stack([200 - a / 2, 200 + 0 * a]), np.column_stack([100 + 0 * a, 200 - 2 * a])])
    for line in (loop, loop[loop[:, 1] >= 0]):  # over its way out at a right angle, or finishing on it
        s, heading, z = road(line)
        half = np.full(len(s), 3.7)
        met = own_legs.met(s, line, heading, z, half)
        near = np.hypot(line[:, 0] - 100, line[:, 1])
        assert met[near <= 8.0].all() and not met[near > 9.0].any()
        # Not where one goes over the other.
        assert not own_legs.met(s, line, heading, np.where(s > s[-1] / 2, 6.0, 0.0), half).any()
    # Two sides of a divided road have their own rule (`no_kerb`), and a bend doesn't meet itself.
    beside = out_and_back(6.7)
    s, heading, z = road(beside)
    assert not own_legs.met(s, beside, heading, z, np.full(len(s), 3.7)).any()


def test_legs_that_come_a_little_nearer_for_a_few_metres_are_still_two_legs():
    # A divided street in Ballarat (Dec 2026): 5.4 m apart, and 4.85 m for a few metres. One leg's grass covered half the
    # other's lane for 70 m, as neither knew of the other.
    xy = out_and_back(5.4)
    s, heading, z = road(xy)
    near = np.exp(-((s - 100.0) / 6.0) ** 2)
    xy = xy + np.column_stack([0 * s, np.sign(xy[len(xy) // 2, 1] - xy[0, 1]) * 0.55 * near])
    legs = own_legs.half_way(s, xy, heading, z, 9.7)["L"]
    assert np.isfinite(legs[(s > 20) & (s < 280)]).all()
    assert legs.min() == pytest.approx(4.85 / 2, abs=0.02)
    half = own_legs.narrowed(np.full(len(s), 2.0), legs, 1.0)
    assert np.all(half < legs) and half.min() > 1.9  # its verge has room, and the lane keeps nearly all its width


def test_a_road_with_one_leg_is_as_it_was():
    half = np.full(50, 3.2)
    assert own_legs.narrowed(half, np.full(50, np.inf), 1.0) is half
