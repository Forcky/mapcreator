"""A mapped line that runs up a cutting beside the road: the profile takes the road's own strip.
And the validator's warning for crests and sags too tight for the AI's planned speed."""

import numpy as np
import pytest

from mapcreator.core import ai_line, profile, validate

S = np.arange(0.0, 400.0)
XY = np.column_stack([S, np.zeros_like(S)])  # the mapped line: east along y = 0
HEADING = np.zeros_like(S)


def batter(strip_at: float | None, steep=(150.0, 250.0), road_width: float = 8.0):
    """Ground climbing 7% along x. Across, between x = 150 and 250 the mapped line sits on a 40% side slope, with
    the real road a flat strip `road_width` across, centred `strip_at` metres to its left (None: no strip, just
    the slope)."""

    def sample(x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        road = 0.07 * x
        on = (x >= steep[0]) & (x <= steep[1])
        if strip_at is None:
            return np.where(on, road + 0.4 * y, road)
        # Flat across the road; rising 40% away from it beyond, towards the line.
        across = np.abs(y - strip_at)
        return np.where(on, road + 0.4 * np.maximum(across - road_width / 2, 0.0), road)

    return sample


def test_the_road_strip_beside_a_line_on_a_cutting_gives_the_heights():
    sample = batter(10.0)
    z_raw = sample(XY[:, 0], XY[:, 1])
    got = profile.road_strip_heights(S, XY, HEADING, sample, z_raw, np.ones(len(S), bool))
    on = (S > 160) & (S < 240)
    assert got.off_road[on].all() and not got.off_road[S < 100].any()
    assert np.allclose(got.z[on], 0.07 * S[on], atol=0.05)  # the strip, not the batter 2.4 m above it
    assert (z_raw[on] - 0.07 * S[on]).min() > 2.0  # the line's own reading is on the batter, 2.4 m up
    assert np.nanmedian(got.strip_offset[on]) > 4  # to the left
    assert not got.coarse.any()


def across(profiles):
    """Ground whose cross-section, (offset, height) corners with + to the left, changes along the line: `profiles` maps
    stations to cross-sections with the same number of corners, blended between them."""
    at = np.array(sorted(profiles), float)
    corners = np.array([profiles[a] for a in sorted(profiles)], float)

    def sample(x, y):
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        out = np.empty(len(x))
        for k in range(len(x)):
            off, z = (np.array([np.interp(x[k], at, corners[:, c, i]) for c in range(corners.shape[1])]) for i in (0, 1))
            out[k] = np.interp(y[k], off, z)
        return out
    return sample


def strip_of(sample, **kw):
    z_raw = sample(XY[:, 0], XY[:, 1])
    return z_raw, profile.road_strip_heights(S, XY, HEADING, sample, z_raw, np.ones(len(S), bool), **kw)


def test_the_road_at_a_cutting_s_foot_is_taken_not_the_nearer_terrace_above_it():
    # The road curves up to 10 m right of the line through a 9 m cutting; the line climbs the batter, 1 m from the flat
    # ground on top. That's the nearest strip, and a road there would climb 9 m and fall back.
    on = [(-20.0, 3.0), (-14.0, 0.0), (-6.0, 0.0), (6.0, 0.0), (20.0, 0.5)]
    cut = [(-20.0, 9.0), (-14.0, 0.0), (-6.0, 0.0), (1.0, 9.0), (20.0, 9.0)]
    z_raw, got = strip_of(across({0.0: on, 130.0: on, 160.0: cut, 240.0: cut, 270.0: on, 400.0: on}))
    mid = (S > 165) & (S < 235)
    assert z_raw[mid].min() > 6.0 and got.off_road[mid].all()
    assert np.abs(got.z).max() < 0.7 and not got.coarse.any()
    assert np.nanmax(got.strip_offset[mid]) < -7.0


@pytest.mark.parametrize("starts", [0.0, 130.0])  # with the road's own height to start from, and at the route's start
def test_a_sunken_road_s_even_climb_isn_t_left_for_the_terrace_beside_it(starts):
    # A lane 4 m across, sunk between two banks, climbs an even 7%; the line keeps to its left edge, and its floor is too
    # narrow for a strip as wide as it's mapped. A terrace 12 m to the right lies level, 4 m above it at first and met by
    # the lane 60 m on, so going over it climbs no further in all. At Schelingen in the Kaiserstuhl the road went up
    # onto it at 24%.
    def lane(above):
        return [(-20.0, above), (-9.0, above), (-4.3, 0.0), (-0.3, 0.0), (6.0, 5.0), (20.0, 9.0)]

    shape = across({0.0: [(o, 0.0) for o, _ in lane(0.0)], 125.0: [(o, 0.0) for o, _ in lane(0.0)], 130.0: lane(4.2),
                    190.0: lane(0.1), 195.0: [(o, 0.0) for o, _ in lane(0.0)], 400.0: [(o, 0.0) for o, _ in lane(0.0)]})
    s, on = S[S >= starts], S >= starts
    z_raw = shape(XY[on, 0], XY[on, 1]) + 0.07 * s
    got = profile.road_strip_heights(s, XY[on], HEADING[on], lambda x, y: shape(x, y) + 0.07 * np.asarray(x), z_raw,
                                     np.ones(len(s), bool), width=np.full(len(s), 6.0))
    assert got.off_road[(s > 135) & (s < 180)].all() and got.coarse[(s > 135) & (s < 180)].all()
    assert np.abs(got.z - 0.07 * s).max() < 0.5


def test_a_river_beside_a_road_on_a_slope_isn_t_the_road():
    # A 4 m bench on a 25% slope, too narrow for a strip its width, with a river 3 m below it 10 m to the right.
    flat = [(-20.0, 3.0), (-9.0, 3.0), (-3.0, 3.0), (3.0, 3.0), (20.0, 3.0)]
    bank = [(-20.0, 0.0), (-9.0, 0.0), (-3.0, 2.2), (3.0, 3.8), (20.0, 12.0)]
    z_raw, got = strip_of(across({0.0: flat, 140.0: flat, 160.0: bank, 240.0: bank, 260.0: flat, 400.0: flat}))
    mid = (S > 165) & (S < 235)
    assert got.off_road[mid].all() and np.abs(got.z - 3.0).max() < 0.5


def test_a_line_that_crosses_its_road_finds_it_on_one_side_then_the_other():
    # The road runs level; the line starts 10 m to its left, up a batter, crosses it at 200 m and ends 10 m to its
    # right, down the bank. Until Dec 2026 only the side with more strips was used.
    left = [(-25.0, 4.0), (-14.0, 4.0), (-7.0, 4.0), (6.0, 12.0), (25.0, 14.0)]  # the road is at 14 to 7 m right
    right = [(-25.0, -4.0), (-6.0, -4.0), (7.0, 4.0), (14.0, 4.0), (25.0, 10.0)]
    level = [(-25.0, 4.0), (-14.0, 4.0), (-3.5, 4.0), (3.5, 4.0), (25.0, 4.0)]
    z_raw, got = strip_of(across({0.0: level, 60.0: level, 90.0: left, 160.0: left, 200.0: level, 240.0: right,
                                  310.0: right, 340.0: level, 400.0: level}))
    assert np.ptp(z_raw) > 7.0 and np.abs(got.z - 4.0).max() < 1.0 and not got.coarse.any()
    assert np.nanmin(got.strip_offset) < -8 and np.nanmax(got.strip_offset) > 8


def test_a_narrow_road_s_strip_is_found_when_its_width_is_known():
    # A single-lane road, 4.5 m across, 8 m to the left of a line on a cutting. A 7-sample strip (6 m between
    # its outer samples) can't lie flat on it, so without the width the stretch is profiled as coarse; with it,
    # the strip is 5 samples (4 m) and fits.
    sample = batter(8.0, road_width=4.5)
    z_raw = sample(XY[:, 0], XY[:, 1])
    fine = np.ones(len(S), bool)
    on = (S > 160) & (S < 240)
    blind = profile.road_strip_heights(S, XY, HEADING, sample, z_raw, fine)
    assert blind.coarse[on].all()
    got = profile.road_strip_heights(S, XY, HEADING, sample, z_raw, fine, width=np.full(len(S), 4.5))
    assert got.off_road[on].all() and not got.coarse.any()
    assert np.allclose(got.z[on], 0.07 * S[on], atol=0.05)  # the road, not the batter
    assert (z_raw[on] - 0.07 * S[on]).min() > 2.0
    assert np.nanmedian(got.strip_offset[on]) == pytest.approx(8.0, abs=1.0)


@pytest.mark.parametrize("width,half", [(3.0, 2), (4.0, 2), (4.5, 2), (5.9, 2), (6.0, 3), (6.4, 3), (8.0, 4)])
def test_the_strip_follows_the_road_s_width(width, half):
    assert int(profile.strip_half(width)) == half  # 6.4 m: +-3 m, as before widths were known


def test_a_line_on_a_narrow_road_on_a_hillside_isn_t_taken_for_off_road():
    # The line is on a 4.5 m road cut into a 40% hillside: within +-3 m of the line, the old window reached
    # over the batter at both edges and read it as steep.
    sample = batter(0.0, road_width=4.5)
    z_raw = sample(XY[:, 0], XY[:, 1])
    got = profile.road_strip_heights(S, XY, HEADING, sample, z_raw, np.ones(len(S), bool), width=np.full(len(S), 4.5))
    assert not got.off_road.any() and np.array_equal(got.z, z_raw)


def test_with_no_strip_the_stretch_is_profiled_as_coarse():
    sample = batter(None)
    z_raw = sample(XY[:, 0], XY[:, 1])
    got = profile.road_strip_heights(S, XY, HEADING, sample, z_raw, np.ones(len(S), bool))
    on = (S > 160) & (S < 240)
    assert got.coarse[on].all() and np.array_equal(got.z, z_raw)


def test_a_long_bank_with_no_road_in_reach_is_coarse_even_beside_one_where_the_road_is_found():
    # The road is a flat strip 10 m left of the line at first, then there's only a 25% slope. With enough strips in the
    # first part, the second kept the bank's own heights, lumps and all.
    found = [(-20.0, 0.0), (6.0, 0.0), (14.0, 0.0), (20.0, 2.4)]
    bank = [(-20.0, -5.0), (6.0, 1.5), (14.0, 3.5), (20.0, 5.0)]
    beside = [(-20.0, 10.4), (6.0, 0.0), (14.0, 0.0), (20.0, 2.4)]
    z_raw, got = strip_of(across({0.0: found, 60.0: found, 80.0: beside, 200.0: beside, 220.0: bank, 320.0: bank,
                                  340.0: found, 400.0: found}))
    assert not got.coarse[S < 180].any() and np.abs(got.z[(S > 90) & (S < 180)]).max() < 0.5
    assert got.coarse[(S > 235) & (S < 305)].all()


LEVEL = [(-20.0, 0.0), (-3.5, 0.0), (6.0, 0.0), (20.0, 0.5)]
CLIPPED = [(-20.0, 0.0), (-3.5, 0.0), (6.0, 4.0), (20.0, 4.5)]  # the line is 1.5 m up the bank beside its road
CLIP = across({0.0: LEVEL, 190.0: LEVEL, 197.0: CLIPPED, 203.0: CLIPPED, 210.0: LEVEL, 400.0: LEVEL})


def test_a_line_that_clips_a_bank_for_a_few_metres_keeps_to_its_road():
    z_raw, got = strip_of(CLIP)
    assert z_raw.max() > 1.4 and np.abs(got.z).max() < 0.2  # a false hump of 1.5 m
    assert np.nanmin(got.strip_offset) < -5 and not got.coarse.any()


def test_a_short_steep_place_is_left_alone_on_a_bridge_or_where_the_road_beside_it_is_no_smoother():
    z_raw, got = strip_of(CLIP, bridge=np.abs(S - 200) < 8)  # the ground there is the gully's
    assert np.array_equal(got.z, z_raw)
    # The line stays level along a bank; there's a ledge 2 m below it, which it would have to drop to.
    ledge = [(-20.0, -2.0), (-8.0, -2.0), (6.0, 1.5), (20.0, 5.0)]
    z_raw, got = strip_of(across({0.0: LEVEL, 190.0: LEVEL, 197.0: ledge, 203.0: ledge, 210.0: LEVEL, 400.0: LEVEL}))
    assert np.array_equal(got.z, z_raw) and not got.coarse.any()


def test_a_street_that_climbs_to_the_route_s_end_isn_t_held_down_to_a_terrace_beside_it():
    # It cuts across a slope for a few metres, above a terrace that stops short of the route's end.
    slope = [(-20.0, 0.0), (-8.0, 0.0), (6.0, 4.0), (20.0, 8.0)]
    top = [(-20.0, 9.0), (-8.0, 9.0), (6.0, 9.0), (20.0, 9.0)]
    z_raw, got = strip_of(across({0.0: LEVEL, 340.0: LEVEL, 352.0: slope, 368.0: slope, 380.0: top, 400.0: top}))
    assert np.array_equal(got.z, z_raw)  # it ended level, 3.6 m under the street


def test_what_a_longer_stretch_leaves_of_a_clip_is_judged_too():
    # What's left of one beside a longer stretch can be a single cross-section, which has no bank to be cleared of.
    assert profile._unevenness(np.array([5.0])) == 0.0
    assert profile._unevenness(np.array([0.0, 1.0, 0.0])) == pytest.approx(2.0)  # twice a hump's height


def test_a_steep_street_beside_its_line_isn_t_level_at_the_ends_of_the_stretch():
    def street(x, y):  # down at 28%, the road 10 m left of the line between 150 and 250 m
        return batter(10.0)(x, y) - 0.35 * np.asarray(x, float)

    _, got = strip_of(street)
    away = (S < 145) | (S > 255) | ((S > 155) & (S < 245))
    assert np.abs(got.z + 0.28 * S)[away].max() < 0.3


def test_a_road_down_to_a_tunnel_doesn_t_climb_to_the_street_over_it():
    # A ramp in a cutting, the road 4 m right of the line. Towards the portal the DEM has rounded its floor too narrow
    # for a strip; past it there's only the flat street, 18 m up.
    floor = [(-20.0, 11.0), (-9.0, 2.0), (-7.5, 2.0), (-0.5, 2.0), (6.0, 7.0), (20.0, 11.0)]
    round_ = [(-20.0, 13.0), (-9.0, 9.0), (-4.0, 1.5), (0.0, 3.0), (6.0, 9.0), (20.0, 13.0)]
    street = [(o, 20.0) for o, _ in floor]
    z_raw, got = strip_of(across({0.0: floor, 140.0: floor, 160.0: round_, 250.0: round_, 252.0: street, 400.0: street}),
                          roofed=S >= 255.0)
    assert got.z[S < 245].max() < 3.5  # it climbed all the way from 90 m before the portal
    assert np.array_equal(got.z[S >= 255], z_raw[S >= 255]) and not got.off_road[S >= 255].any()
def test_the_road_goes_down_into_a_valley_and_not_straight_over_it():
    # Shands Road in Victoria's hills on a 5 m DEM: the line comes down a hillside beside its road, through a valley 13 m deep
    # that's level across, and climbs a hillside again. The road went from one side to the other, 8 m in the air.
    side = [(-20.0, 0.0), (-13.0, 0.0), (-7.0, 0.0), (0.0, 3.0), (20.0, 11.0)]
    down = [(o, z - 13.0) for o, z in ((-20.0, 0.0), (-13.0, 0.0), (-7.0, 0.0), (0.0, 0.0), (20.0, 0.0))]
    ground = across({0.0: side, 110.0: side, 165.0: down, 185.0: down, 240.0: side, 400.0: side})
    z_raw, got = strip_of(ground)
    valley = (S > 167) & (S < 183)
    assert np.allclose(got.z[valley], -13.0, atol=0.3)
    assert np.allclose(got.z[(S > 60) & (S < 105)], 0.0, atol=0.3) and z_raw[80] == 3.0
    assert (got.z - z_raw).max() < 0.5  # nowhere is it over the line's own ground
    # Over a gully that the DEM has under the route's own bridge it does go straight on.
    z_raw, got = strip_of(ground, bridge=(S > 105) & (S < 245))
    assert np.allclose(got.z[valley], 0.0, atol=0.3)


def test_a_few_metres_between_two_stretches_off_the_road_are_coarse_too():
    # Macquarie Pass on a 5 m DEM: the line crosses the road for 10 m between two stretches on the hillside. Pinned to
    # the readings there, the coarse profile either side bent to 36%.
    first, second = batter(None, steep=(100.0, 180.0)), batter(None, steep=(220.0, 300.0))

    def sample(x, y):
        return np.where(np.asarray(x) < 200, first(x, y), second(x, y))

    z_raw = sample(XY[:, 0], XY[:, 1])
    got = profile.road_strip_heights(S, XY, HEADING, sample, z_raw, np.ones(len(S), bool))
    assert got.coarse[(S > 100) & (S < 300)].all()
    assert not got.coarse[S < 80].any() and not got.coarse[S > 320].any()  # a longer stretch on its road stays fine


def test_a_line_on_its_road_and_coarse_dem_stretches_are_left_alone():
    flat = batter(0.0)  # the strip is under the line: it's on the road
    z_raw = flat(XY[:, 0], XY[:, 1])
    got = profile.road_strip_heights(S, XY, HEADING, flat, z_raw, np.ones(len(S), bool))
    assert not got.off_road.any() and np.array_equal(got.z, z_raw)
    steep = batter(10.0)
    z_raw = steep(XY[:, 0], XY[:, 1])
    got = profile.road_strip_heights(S, XY, HEADING, steep, z_raw, np.zeros(len(S), bool))
    assert not got.off_road.any()  # not on LiDAR: the coarse handling already applies


def line_with(heights, speed):
    """A straight AI line along x with these heights, every metre, at a constant planned speed (m/s)."""
    n = len(heights)
    extra = np.zeros((n, 18))
    extra[:, 0] = speed
    return ai_line.AiLine(np.column_stack([np.arange(n, dtype=float), heights, np.zeros(n)]),
                          np.arange(n, dtype=float), extra)


def test_a_sag_too_tight_for_the_ai_s_speed_is_a_warning_not_a_failure():
    x = np.arange(600.0)
    sag = np.where(np.abs(x - 300) < 40, (x - 300) ** 2 / (2 * 60.0), 40 ** 2 / (2 * 60.0) + 40 / 60.0 * (np.abs(x - 300) - 40))
    rep = validate.Report()
    validate.vertical_checks(rep, "t", line_with(sag, 30.0))  # 60 m at 108 km/h: about 1.5 g
    assert rep.ok and len(rep.warnings) == 1 and "sag" in rep.warnings[0]
    gentle = validate.Report()
    validate.vertical_checks(gentle, "t", line_with(sag / 10, 30.0))  # 600 m
    assert not gentle.warnings


def evened(sample, speed_kmh=100.0, where=None, width=6.4):
    """The heights along the line and what `even_beside` makes of them, with the pull (g) of each one's profile."""
    n = len(S)
    where = np.ones(n, bool) if where is None else where
    speed, none = np.full(n, speed_kmh / 3.6), np.zeros(n, bool)
    ground = sample(XY[:, 0], XY[:, 1])
    prof = profile.mixed_profile(S, ground, none, where)
    got = profile.even_beside(S, XY, HEADING, sample, ground, prof, speed, where, np.full(n, width))
    pull = [np.abs(profile.vertical_g(S, profile.mixed_profile(S, z, none, where).z, speed)).max() for z in (ground, got)]
    return ground, got, pull


def slumped_edge(x, y):
    """A road falling 2%, level across from 10 m right of the line to 2 m right of it. The line keeps to its edge, which
    has slumped by up to 0.9 m between x = 180 and 230."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return 50.0 - 0.02 * x - 0.9 * np.interp(x, [180, 200, 210, 230], [0, 1, 1, 0]) * np.clip((y + 3.0) / 3.0, 0, 1)


def test_a_line_on_its_road_s_slumped_edge_takes_the_road_s_shape():
    ground, got, (before, after) = evened(slumped_edge)
    assert before > 0.2 and after < 0.05
    assert np.abs(got - (50.0 - 0.02 * S)).max() < 0.15 < 0.8 < np.abs(ground - (50.0 - 0.02 * S)).max()
    assert np.array_equal(got[:120], ground[:120]) and np.array_equal(got[290:], ground[290:])


def test_a_real_dip_a_slow_street_and_a_road_with_nothing_level_beside_it_keep_their_heights():
    def dip(x, y):  # right across the road
        return slumped_edge(x, np.zeros_like(np.asarray(y, float)))

    def bank(x, y):  # the ground falls away at 1 in 3 from the line
        return slumped_edge(x, 0.0) - np.abs(np.asarray(y, float)) / 3

    for sample in (dip, bank):
        ground, got, _ = evened(sample)
        assert np.array_equal(got, ground)
    for kw in ({"speed_kmh": 40.0}, {"where": np.zeros(len(S), bool)}, {"where": S > 190}):
        ground, got, _ = evened(slumped_edge, **kw)
        assert np.array_equal(got, ground)


@pytest.mark.parametrize("at_start", [False, True])
def test_a_route_that_ends_over_a_culvert_s_gully_doesn_t_run_down_into_it(at_start):
    # State Highway 2 on the Remutaka Hill: level to 8 m from its end, then 2.4 m down in 4 m.
    z = 100.0 + 0.03 * S - 2.4 * np.clip((S - 391.0) / 4.0, 0, 1)
    want = 100.0 + 0.03 * S
    if at_start:
        z, want = z[::-1], want[::-1]
    everywhere = np.ones(len(S), bool)
    got = profile.level_ends(S, z, everywhere)
    assert np.abs(got - want).max() < 0.15
    on = S > 30 if at_start else S < 370
    assert np.array_equal(got[on], z[on])
    assert np.array_equal(profile.level_ends(S, z, ~everywhere), z)  # a coarse DEM, or a bridge there


def test_a_steep_street_keeps_its_ends():
    # Baldwin Street in Dunedin climbs at 35%, and a street may end on a crest or in a sag.
    ones = np.ones(len(S), bool)
    for z in (0.35 * S, 0.35 * np.maximum(S - 300.0, 0.0), -((S - 200.0) ** 2) / 1500.0):
        assert np.array_equal(profile.level_ends(S, z, ones), z)
    assert np.array_equal(profile.level_ends(S[:20], z[:20], ones[:20]), z[:20])  # too short to tell
