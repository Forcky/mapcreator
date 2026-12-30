import numpy as np
import pytest

from mapcreator.core import section as sec


@pytest.mark.parametrize("tags,expected,source", [
    ({"highway": "secondary", "width": "7.5"}, 7.5, "width"),
    ({"highway": "secondary", "width": "7.5 m"}, 7.5, "width"),
    ({"highway": "secondary", "width": "75"}, 6.4, "class"),  # implausible tag ignored
    ({"highway": "secondary", "lanes": "2"}, 6.4, "lanes"),
    ({"highway": "secondary"}, 6.4, "class"),
    ({"highway": "residential"}, 5.8, "class"),
    ({"highway": "primary_link", "oneway": "yes"}, 4.0, "class"),
    ({"highway": "secondary", "lanes": "1", "oneway": "yes"}, 4.0, "lanes"),
])
def test_width_from_tags(tags, expected, source):
    w, src = sec.width_from_tags(tags)
    assert w == pytest.approx(expected)
    assert src == source


def test_crown_on_straights_and_plane_in_bends():
    left, right = sec.half_slopes(np.array([0.0, 0.0125, 0.025, 0.05, -0.05, 0.2]))
    assert (left[0], right[0]) == pytest.approx((sec.CROWN, sec.CROWN))
    # Halfway to the crown, the high (left) side is flat and the low side keeps the crown.
    assert (left[1], right[1]) == pytest.approx((0.0, sec.CROWN))
    assert (left[2], right[2]) == pytest.approx((-sec.CROWN, sec.CROWN))  # first full plane
    assert (left[3], right[3]) == pytest.approx((-0.05, 0.05))
    assert (left[4], right[4]) == pytest.approx((0.05, -0.05))
    assert (left[5], right[5]) == pytest.approx((-sec.MAX_SUPERELEVATION, sec.MAX_SUPERELEVATION))


def test_width_changes_are_eased_not_stepped():
    s = np.arange(0, 400.0)
    w = np.where(s < 200, 6.0, 7.0)
    e = sec.eased(s, w)
    assert np.abs(np.diff(e)).max() < 0.05
    assert e[0] == pytest.approx(6.0) and e[-1] == pytest.approx(7.0)


@pytest.mark.parametrize("width,limit,kept", [
    (3.0, 0.04, 0.005), (4.0, 0.04, 0.005), (5.0, 0.04, 0.005), (5.7, 0.055, 0.0025), (6.4, 0.07, 0.0),
    (7.0, 0.07, 0.0),
])
def test_the_camber_limit_and_the_crown_kept_follow_the_width(width, limit, kept):
    assert float(sec.camber_limit(width)) == pytest.approx(limit)
    assert float(sec.crown_kept(width)) == pytest.approx(kept)


def test_the_camber_limit_changes_smoothly_with_an_eased_width():
    s = np.arange(0, 400.0)
    width = sec.eased(s, np.where(s < 200, 4.0, 6.4))  # a single-lane seal widening to two lanes
    limit = sec.camber_limit(width)
    assert limit[0] == pytest.approx(0.04) and limit[-1] == pytest.approx(0.07)
    assert np.abs(np.diff(limit)).max() < 0.002


@pytest.mark.parametrize("crown", [sec.CROWN, sec.CROWN_UNSEALED])
def test_a_narrow_road_keeps_a_crown_at_any_camber(crown):
    width = np.full(201, 4.0)
    limit, keep = sec.camber_limit(width), sec.crown_kept(width)
    e = np.clip(np.linspace(-0.12, 0.12, 201), -limit, limit)  # the DEM reads up to 12%; the limit holds it at 4%
    left, right = sec.half_slopes(e, crown, keep=keep)
    assert np.abs(e).max() == pytest.approx(0.04)
    assert ((left + right) / 2 >= keep - 1e-12).all()  # never one tilted plane: a break of at least 1% at the centre
    # Seal or gravel, at the limit it's the same section: the low side falls 4.5%, the high side rises 3.5%.
    assert (left[-1], right[-1]) == pytest.approx((-0.035, 0.045))
    # The camber, measured edge to edge, is the e asked for.
    assert ((right - left) / 2) == pytest.approx(e)
    # On a straight the crown is as before.
    flat_l, flat_r = sec.half_slopes(np.zeros(1), crown, keep=sec.crown_kept(4.0))
    assert (flat_l[0], flat_r[0]) == pytest.approx((crown, crown))


def test_a_wide_road_still_becomes_one_plane_in_a_banked_bend():
    left, right = sec.half_slopes(np.array([0.06]), sec.CROWN, keep=sec.crown_kept(6.4))
    assert (left[0], right[0]) == pytest.approx((-0.06, 0.06))
    assert float(sec.camber_limit(6.4)) == pytest.approx(sec.MAX_SUPERELEVATION)


def test_a_race_track_may_bank_as_steeply_as_the_ground_shows():
    e = np.array([0.15, -0.15, 0.3])
    limit = sec.camber_limit(np.full(3, 10.0), sec.RACE_SUPERELEVATION)
    left, right = sec.half_slopes(np.clip(e, -limit, limit), most=sec.RACE_SUPERELEVATION)
    assert left == pytest.approx([-0.15, 0.15, -0.18]) and right == pytest.approx([0.15, -0.15, 0.18])
    assert sec.half_slopes(e)[1] == pytest.approx([0.07, -0.07, 0.07]), "any other road's stays as it was"
    assert float(sec.camber_limit(4.0, sec.RACE_SUPERELEVATION)) == pytest.approx(sec.NARROW_CAMBER)


def test_a_circuit_that_is_not_built_yet_does_not_lean_as_the_hillside_it_will_lie_on():
    s = np.arange(0.0, 600.0)
    straight, left = np.zeros(600), np.full(600, 1 / 100)
    for ground in (0.09, -0.09):  # Adelaide's from 2027: a straight across a slope in a park
        assert np.abs(sec.planned_camber(s, np.full(600, ground), straight)).max() == pytest.approx(0.03)
    assert sec.planned_camber(s, np.full(600, 0.02), straight) == pytest.approx(0.02), "what a straight may have is kept"
    assert sec.planned_camber(s, np.full(600, -0.09), left) == pytest.approx(-0.09), "it may be banked into a bend"
    assert sec.planned_camber(s, np.full(600, -0.15), left) == pytest.approx(-0.10)
    assert sec.planned_camber(s, np.full(600, 0.09), left) == pytest.approx(0.03), "but not lean out of it"


# -- the bank beside the road ---------------------------------------------------------------------------------

def _across(fall, wobble=0.0, n=400):
    x = np.tile(np.linspace(-3.0, 3.0, sec.ROAD_READ_ACROSS), (n, 1))
    return x, 50.0 + fall * x + wobble * np.abs(x)


@pytest.mark.parametrize("fall, wobble, read", [
    (0.02, 0.025, True),  # a crown
    (0.07, 0.0, True), (0.10, 0.0, True), (-0.10, 0.01, True),  # real banking, flat across
    (0.03, 0.08, True),  # hardly leaning: whatever it is, it's read
    (0.07, 0.08, False), (-0.07, 0.08, False),  # half road, half bank
    (0.15, 0.0, False), (-0.6, 0.0, False),  # steeper than a road
])
def test_a_bank_s_slope_is_not_read_as_a_road_s_camber(fall, wobble, read):
    s = np.arange(400.0)
    assert np.all(sec.not_the_road(s, *_across(fall, wobble), np.zeros(400)) == (not read))


@pytest.mark.parametrize("fall, wobble, curvature, read", [
    (-0.15, 0.0, 1 / 200, True), (0.15, 0.0, -1 / 200, True),  # into the bend, and flat across
    (0.15, 0.0, 1 / 200, False), (-0.15, 0.0, -1 / 200, False),  # out of it
    (-0.15, 0.08, 1 / 200, False), (-0.18, 0.0, 1 / 200, False),  # not flat; steeper than any road
    (-0.15, 0.0, 1 / 900, False),  # hardly a bend
])
def test_a_steep_reading_is_the_road_s_only_where_it_leans_into_a_bend(fall, wobble, curvature, read):
    s = np.arange(400.0)
    unread = sec.not_the_road(s, *_across(fall, wobble), np.full(400, curvature))
    assert np.all(unread == (not read))


@pytest.mark.parametrize("radius, reads, taken", [
    (-100.0, 0.06, 0.06), (100.0, -0.06, -0.06),  # into the bend: a camber a road may well have there
    (-100.0, 0.12, 0.068), (-400.0, 0.12, 0.045), (1e9, 0.06, 0.03), (1e9, -0.06, -0.03),  # more than any has
    (-100.0, -0.02, 0.0), (100.0, 0.09, 0.0),  # out of it: the bank beside the road, however little it leans
    (1e9, 0.025, 0.025), (-1000.0, -0.025, -0.019),  # hardly a bend: a crossfall either way
])
def test_coarse_heights_tell_only_so_much_of_a_road_s_camber(radius, reads, taken):
    s, e, curvature = np.arange(400.0), np.full(400, reads), np.full(400, 1.0 / radius)
    road = [sec.coarse_camber(s, e, curvature, np.full(400, w), raceway=False) for w in (4.0, 14.0)]
    assert np.allclose(road, taken, atol=0.001)
    # A race track of its own is wide enough to be seen, unless it's as narrow as a lane.
    for width, share in ((10.0, 0.0), (7.0, 0.5), (5.0, 1.0)):
        track = sec.coarse_camber(s, e, curvature, np.full(400, width), raceway=True)
        assert np.allclose(track, reads + share * (taken - reads), atol=0.001)


def test_the_readings_next_to_a_bank_are_left_out_too():
    s = np.arange(400.0)
    x, h = _across(0.05)
    h[200:210] = 50.0 + 0.5 * x[200:210]
    assert np.flatnonzero(sec.not_the_road(s, x, h, np.zeros(400))).tolist() == list(range(195, 215))


def _beside(height, stations, n=400, curvature=-1 / 200):
    """`road_beside` on ground whose height is height(row, metres left of the line)."""
    s = np.arange(float(n))
    mask = np.zeros(n, bool)
    mask[stations] = True
    return sec.road_beside(s, mask, np.full(n, 2.7), np.full(n, curvature),
                           lambda rows, off: height(rows[:, None], off)), mask


def test_the_camber_is_read_off_the_road_beside_a_line_that_is_on_the_bank():
    # The road's edge is 0.5 m right of the line, and a 50% bank rises left of it: the road itself falls 6%.
    def height(row, x):
        return 0.06 * x + np.where(x > -0.5, 0.5 * (x + 0.5), 0.0)

    fall, mask = _beside(height, slice(100, 200))
    assert np.allclose(fall[mask], 0.06, atol=0.02) and np.isnan(fall[~mask]).all()
    for curvature in (1 / 200, 0.0, -1 / 900):  # out of the bend, on a straight and in hardly a bend: not taken
        assert np.isnan(_beside(height, slice(100, 200), curvature=curvature)[0]).all()


def test_no_camber_is_read_beside_a_line_with_only_bank_about_it():
    fall, _ = _beside(lambda row, x: 0.5 * x, slice(100, 200))
    assert np.isnan(fall).all()
    fall, _ = _beside(lambda row, x: 0.2 * np.sin(2.5 * x) + 0.0 * row, slice(0, 400))  # rough ground
    assert np.isnan(fall).all()


def test_one_bend_s_banking_is_not_carried_on_into_the_next_which_turns_the_other_way():
    s, e = np.arange(400.0), np.full(400, -0.06)  # leaning into a left bend all along
    bend = np.where(s < 200, 1 / 200, -1 / 200)  # which turns right half way
    unread = (s >= 180) & (s < 260)
    out = sec.no_outward_guess(s, e, unread, bend)
    assert np.allclose(out[:150], -0.06) and np.all(out[200:260] == 0.0)
    assert np.allclose(out[320:], -0.06)  # read there: a road can lean the wrong way
    assert np.abs(np.diff(out)).max() < 0.005
    assert sec.no_outward_guess(s, e, unread, np.full(400, 1 / 200)) is e
    unread[:] = False
    unread[220:240] = unread[270:300] = True  # 30 m read between two banks goes with them, 100 m wouldn't
    assert np.all(sec.no_outward_guess(s, e, unread, bend)[220:300] == 0.0)
    unread[270:300], unread[340:360] = False, True
    assert sec.no_outward_guess(s, e, unread, bend)[290] == pytest.approx(-0.06)


@pytest.mark.parametrize("kmh, rate", [(100.0, 0.0018), (80.0, 0.00225), (40.0, 0.0035)])
def test_the_camber_changes_no_faster_than_the_road_s_speed_allows(kmh, rate):
    s = np.arange(1000.0)
    e = np.where((s > 480) & (s < 500), 0.07, np.where(s >= 500, -0.07, 0.0))  # a flip half way along
    out = sec.steady_camber(s, e, np.full(1000, kmh / 3.6))
    assert np.abs(np.diff(out)).max() <= rate * 1.001
    assert np.allclose(out[:250], 0.0, atol=1e-9) and np.allclose(out[750:], -0.07)
    bend = 0.06 * np.clip((s - 300) / 100, 0, 1)  # one that changes slowly is left as it is, but for the rounding
    assert np.abs(sec.steady_camber(s, bend, np.full(1000, kmh / 3.6)) - bend).max() < 0.002


@pytest.mark.parametrize("ends", [(0.07, -0.07), (0.0, 0.07), (0.0, -0.07), (0.05, 0.0)])
def test_neither_half_of_the_road_turns_faster_than_the_camber_may(ends):
    s, slow = np.arange(400.0), np.full(400, 40 / 3.6)
    metres = abs(ends[1] - ends[0]) / 0.0033  # as quickly as the camber may go over
    e = np.interp(s, [200 - metres / 2, 200 + metres / 2], ends)
    crown = np.full(400, sec.CROWN)

    def turning(slopes):
        return max(np.abs(half[20:] - half[:-20]).max() for half in slopes)  # in 20 m

    assert turning(sec.half_slopes(e, crown)) > 0.0749  # the crown folding over in the same few metres
    left, right = sec.half_slopes(e, sec.steady_crown(s, e, crown, slow))
    assert turning((left, right)) <= sec.TURN_MOST * 20 * 1.001
    assert np.allclose((left - right) / 2, -e)  # the lean itself stays
    before = sec.half_slopes(e, crown)
    for now, was in zip((left, right), before):  # as it was away from there, crown and all
        assert np.allclose(now[:120], was[:120], atol=2e-4) and np.allclose(now[280:], was[280:], atol=2e-4)


def test_only_the_stretches_longer_than_the_length_are_kept():
    s, mask = np.arange(0.0, 400.0, 2.0), np.zeros(200, bool)
    mask[:20] = mask[50:81] = mask[100:140] = mask[199] = True  # 38, 60, 78 and 0 m
    assert np.flatnonzero(sec.longer_than(s, mask, 60.0)).tolist() == list(range(100, 140))
    assert not sec.longer_than(s, np.zeros(200, bool), 60.0).any()


# -- a motorway's camber ----------------------------------------------------------------------------------------------

def test_a_motorway_s_camber_is_held_to_its_design_rules_and_other_roads_are_left_alone():
    s = np.arange(0, 2000.0)
    e = np.where(s < 1000, -0.07, -0.013)  # the Bruce Highway's, at 26.37 km: 7% on a straight, gone in a few metres
    motorway = s < 1500
    out = sec.motorway_camber(s, e, np.zeros(2000), motorway)
    assert np.allclose(out[:900], -0.03) and np.allclose(out[1100:1400], -0.013)
    assert np.abs(np.diff(out[:1400])).max() <= sec.MOTORWAY_TURN + 1e-9
    assert np.array_equal(out[1540:], e[1540:])
    assert sec.motorway_camber(s, e, np.zeros(2000), np.zeros(2000, bool)) is e


def test_a_motorway_leans_into_its_bends_and_out_of_gentle_ones_only():
    s = np.arange(0, 1000.0)
    everywhere = np.ones(1000, bool)
    for radius, most, least in ((900.0, 0.06, 0.0), (1500.0, 0.045, 0.0), (2400.0, 0.03375, 0.015),
                                (4000.0, 0.03, 0.03)):
        for turn in (1.0, -1.0):  # left, then right: into a left-hand bend the right edge is higher, so e < 0
            bend = np.full(1000, turn / radius)
            into = sec.motorway_camber(s, np.full(1000, -turn * 0.07), bend, everywhere)
            out_of = sec.motorway_camber(s, np.full(1000, turn * 0.07), bend, everywhere)
            assert np.allclose(into, -turn * most, atol=1e-6) and np.allclose(out_of, turn * least, atol=1e-6)
    gentle = 0.02 * np.sin(2 * np.pi * s / 800)  # within the rules: kept
    kept = sec.motorway_camber(s, gentle, np.zeros(1000), everywhere)
    assert np.allclose(kept[20:-20], gentle[20:-20], atol=1e-4)


def test_a_race_tracks_own_crown_is_read_across_it():
    across = np.tile(np.linspace(-4.0, 4.0, sec.RACE_ACROSS), (5, 1))
    fall = np.array([0.0, 0.06, -0.06, 0.03, 0.0])
    crown = np.array([0.018, 0.018, 0.004, 0.0, 0.06])
    heights = 700.0 + fall[:, None] * across - crown[:, None] * np.abs(across)
    found = sec.middle_fall(across, heights)
    assert found == pytest.approx(fall, abs=1e-6)
    assert sec.middle_crown(across, heights, found) == pytest.approx([0.018, 0.018, 0.004, 0.0, sec.CROWN], abs=1e-6)


def test_a_walls_foot_or_a_gap_doesnt_make_a_crown():
    across = np.tile(np.linspace(-4.0, 4.0, sec.RACE_ACROSS), (2, 1))
    heights = 700.0 + 0.02 * across - 0.01 * np.abs(across)
    heights[0, -1] += 0.6  # a wall's foot under the left edge
    heights[1, 3] = np.nan
    crown = sec.middle_crown(across, heights, np.array([0.02, 0.02]))
    assert crown[0] == pytest.approx(0.01, abs=0.005)
    assert crown[1] == sec.CROWN


def test_a_crown_that_was_read_never_turns_faster_than_the_camber():
    e = np.linspace(0.06, -0.06, 41)
    for slopes in sec.half_slopes(e, 0.012, keep=0.012, most=sec.RACE_SUPERELEVATION):
        assert np.abs(np.diff(slopes)).max() == pytest.approx(0.003)
