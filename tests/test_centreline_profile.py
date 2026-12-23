import numpy as np
import pytest

from mapcreator.core import centreline as cl
from mapcreator.core import profile as pf


def _arc(radius: float, sweep_deg: float, node_spacing: float) -> np.ndarray:
    n = max(int(np.radians(sweep_deg) * radius / node_spacing), 2)
    t = np.linspace(0, np.radians(sweep_deg), n + 1)
    return np.column_stack([radius * np.sin(t), radius * (1 - np.cos(t))])


def test_arc_keeps_its_radius_and_is_sampled_every_metre():
    line = cl.smooth(_arc(60.0, 120.0, 12.0))
    mid = slice(len(line.s) // 4, 3 * len(line.s) // 4)
    assert np.median(line.curvature[mid]) == pytest.approx(1 / 60.0, rel=0.08)
    assert np.allclose(np.diff(line.s), 1.0)
    assert line.max_deviation_m < 1.5


def test_a_junction_corner_is_rounded_to_a_drivable_turn():
    # Richmond, Nov 2026: Bridge Street into Wellington Street, 108 degrees at one node, nodes 5-7 m either side.
    a = np.array([[-60.0, 0.0], [-5.3, 0.0], [0.0, 0.0]])
    turn = np.radians(108.0)
    out = np.array([np.cos(turn), np.sin(turn)])
    line = cl.smooth(np.vstack([a, out * 7.0, out * 15.7, out * 60.0]))
    radius = 1 / np.abs(line.curvature).max()
    assert radius == pytest.approx(cl.CORNER_RADIUS_M, rel=0.25)
    # It passes r (1 - cos(turn / 2)) inside the two roads, about 3.3 m here, and no more.
    assert line.max_deviation_m == pytest.approx(cl.CORNER_RADIUS_M * (1 - np.cos(turn / 2)), abs=0.5)


def test_fillet_keeps_the_source_segments_and_leaves_reversals_alone():
    corner = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 50.0], [100.0, 50.0]])
    pts, src = cl.fillet(corner)
    assert len(src) == len(pts) - 1 and set(src) == {0, 1, 2}
    assert (np.diff(src) >= 0).all()
    assert np.allclose(pts[0], corner[0]) and np.allclose(pts[-1], corner[-1])
    # Both corners are 90 degrees with 50 m between them: each gets the full 8 m radius, 8 m either side.
    assert np.allclose(pts[1], [42.0, 0.0]) and len(pts) > 20
    back = np.array([[0.0, 0.0], [50.0, 0.0], [0.0, 2.0]])  # 177 degrees: going back the way it came
    pts, src = cl.fillet(back)
    assert np.allclose(pts, back) and list(src) == [0, 1]


def test_gentle_bends_are_not_filleted():
    line = _arc(60.0, 120.0, 12.0)
    pts, _ = cl.fillet(line)
    assert np.allclose(pts, line)


def _grid_dem(cell: float, rough: float, seed: int = 0):
    """A hillside rising 30% to the north, on a grid of `cell` metres, bilinear between cells, with
    `rough` metres of noise per cell: LiDAR-like at 2 m with noise, coarse at 25 m without."""
    rng = np.random.default_rng(seed)
    n = int(1200 / cell) + 2
    xs = np.arange(n) * cell - 100.0
    zz = 0.3 * xs[:, None] + 0.0 * xs[None, :] + rng.normal(0, rough, (n, n))
    from scipy.interpolate import RegularGridInterpolator

    f = RegularGridInterpolator((xs, xs), zz, method="linear", bounds_error=False, fill_value=np.nan)
    return lambda x, y: f(np.column_stack([np.ravel(y), np.ravel(x)]))


def test_lidar_ground_is_fine_and_a_resampled_coarse_model_is_not():
    s = np.arange(0.0, 1000.0)
    xy = np.column_stack([s, np.full(s.size, 500.0)])
    heading = np.zeros(s.size)
    assert pf.fine_stations(s, xy, heading, _grid_dem(2.0, 0.08)).all()
    assert not pf.fine_stations(s, xy, heading, _grid_dem(25.0, 0.0)).any()


def test_a_coarse_stretch_is_capped_and_pinned_while_fine_stretches_keep_their_heights():
    s = np.arange(0.0, 3000.0)
    road = 100 + 0.04 * s  # a steady 4% climb
    bump = np.where((s > 1450) & (s < 1580), 34.0 * np.sin(np.pi * (s - 1450) / 130), 0.0)  # a hillside read
    z_raw = road + bump
    fine = (s < 1200) | (s > 1800)
    prof = pf.mixed_profile(s, z_raw, np.zeros(s.size, bool), fine)
    # The final light smoothing rounds the cap's corners, overshooting it a little.
    assert np.abs(prof.grade).max() <= pf.COARSE_MAX_GRADE + 0.015
    far = (s < 1000) | (s > 2000)
    assert np.abs(prof.z[far] - pf.smooth_profile(s, z_raw, np.zeros(s.size, bool)).z[far]).max() < 0.05
    every_fine = pf.mixed_profile(s, road, np.zeros(s.size, bool), np.ones(s.size, bool))
    assert np.allclose(every_fine.z, pf.smooth_profile(s, road, np.zeros(s.size, bool)).z)


def _pinched_climb(length_m: float = 20000.0):
    """A steady 6% climb read off a coarse DEM: every 400 m the line samples the hillside beside the road, a
    10 m bump 60 m long (grades to 58%), as the Great Alpine Road does on Vicmap's 10 m DEM."""
    s = np.arange(0.0, length_m)
    road = 400 + 0.06 * s
    phase = np.mod(s, 400.0)
    bump = np.where(phase < 60, 10.0 * np.sin(np.pi * phase / 60) ** 2, 0.0)
    return s, road, road + bump


def test_the_grade_cap_stays_on_the_dem_along_a_long_climb():
    # Spreading the height each pinch loses over the whole road put the Great Alpine Road 64 m off its DEM.
    s, road, z = _pinched_climb()
    capped = pf.limit_grade(s, z)
    assert np.abs(np.diff(capped)).max() <= pf.COARSE_MAX_GRADE + 1e-9
    assert np.abs(capped - z).max() <= 10.0  # never further off than a bump is high
    assert np.abs(capped - road).max() <= 10.0
    between = (np.mod(s, 400.0) > 100) & (np.mod(s, 400.0) < 350)  # clear of the bumps it is back on the DEM
    assert np.abs(capped - z)[between].max() < 1e-6


def test_the_grade_cap_leaves_a_profile_within_it_alone():
    s = np.arange(0.0, 2000.0)
    z = 100 + 0.08 * s + 5 * np.sin(s / 200)
    assert np.allclose(pf.limit_grade(s, z), z)
    assert np.allclose(pf.limit_grade(s, z, keep_ends=True), z)


def test_the_grade_cap_is_the_nearest_capped_profile():
    from scipy.optimize import linprog

    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(2, 30))
        s = np.cumsum(rng.uniform(0.5, 3.0, n))
        z = np.cumsum(rng.normal(0.0, 1.0, n))
        cap = float(rng.uniform(0.05, 0.8))
        rise = cap * np.diff(s)
        out = pf.limit_grade(s, z, cap)
        assert np.all(np.abs(np.diff(out)) <= rise + 1e-9)
        # Least total |difference| subject to the cap, as a linear program over heights and differences.
        eye, step = np.eye(n), np.diff(np.eye(n), axis=0)
        a_ub = np.block([[eye, -eye], [-eye, -eye], [step, np.zeros((n - 1, n))], [-step, np.zeros((n - 1, n))]])
        b_ub = np.r_[z, -z, rise, rise]
        best = linprog(np.r_[np.zeros(n), np.ones(n)], A_ub=a_ub, b_ub=b_ub,
                       bounds=[(None, None)] * n + [(0, None)] * n).fun
        assert np.abs(out - z).sum() == pytest.approx(best, abs=1e-6)


def test_the_caps_corners_are_rounded_where_it_bit_and_nowhere_else():
    s, road, z = _pinched_climb(4000.0)
    capped = pf.limit_grade(s, z)
    sharp = pf.smooth_profile(s, capped, np.zeros(s.size, bool))
    rounded = pf.smooth_profile(s, pf.round_cap(s, z, capped), np.zeros(s.size, bool))
    tightest = lambda p: 1 / np.abs(p.vertical_curvature[100:-100]).max()  # noqa: E731
    assert tightest(sharp) < 100 < 150 < tightest(rounded)
    assert np.abs(rounded.grade).max() <= pf.COARSE_MAX_GRADE + 0.01
    assert np.abs(rounded.z - z).max() <= 10.0
    # Untouched by the cap, or outside `within`, a profile is left exactly as it is.
    gentle = 100 + 0.05 * s
    assert np.array_equal(pf.round_cap(s, gentle, pf.limit_grade(s, gentle)), pf.limit_grade(s, gentle))
    assert np.array_equal(pf.round_cap(s, z, capped, within=np.zeros(s.size, bool)), capped)
    # `cap_grade` caps the rounded profile again, keeping the corners round.
    for keep_ends in (False, True):
        out = pf.cap_grade(s, z, keep_ends=keep_ends)
        assert np.abs(np.diff(out)).max() <= pf.COARSE_MAX_GRADE + 1e-9
        assert tightest(pf.smooth_profile(s, out, np.zeros(s.size, bool))) > 150
    assert pf.cap_grade(s, z, keep_ends=True)[0] == z[0]
    assert np.array_equal(pf.cap_grade(s, gentle), gentle)


def test_the_grade_cap_can_keep_its_ends():
    s, road, z = _pinched_climb(2000.0)
    z = z.copy()
    z[:30] += np.linspace(8.0, 0.0, 30)  # a pinch at the very start
    kept = pf.limit_grade(s, z, keep_ends=True)
    assert kept[0] == z[0] and kept[-1] == pytest.approx(z[-1])
    assert np.abs(np.diff(kept)).max() <= pf.COARSE_MAX_GRADE + 1e-9
    assert pf.limit_grade(s, z)[0] != z[0]  # free ends run through the pinch instead
    # An end out of reach of the cap is brought as near as it allows.
    steep = np.array([0.0, 100.0])
    assert pf.limit_grade(np.array([0.0, 10.0]), steep, keep_ends=True).tolist() == [0.0, 1.5]


def test_straight_line_has_no_curvature():
    line = cl.smooth(np.array([[0, 0], [300, 0], [600, 0.0]]))
    assert np.abs(line.curvature).max() < 1e-4


def test_heading_left_normal():
    n = cl.normals(np.array([0.0, np.pi / 2]))
    assert n[0] == pytest.approx([0, 1])
    assert n[1] == pytest.approx([-1, 0])


def test_profile_smoothing_removes_dem_speckle_but_keeps_hills():
    s = np.arange(0, 2000.0)
    hill = 30 * np.sin(2 * np.pi * s / 1000)
    rng = np.random.default_rng(0)
    p = pf.smooth_profile(s, hill + rng.normal(0, 0.05, s.size), np.zeros(s.size, bool))
    assert np.sqrt(np.mean((p.z - hill) ** 2)) < 0.03
    assert np.gradient(p.z, s).max() == pytest.approx(30 * 2 * np.pi / 1000, rel=0.05)


def test_narrow_dip_under_a_bridge_is_filled_but_a_valley_is_not():
    s = np.arange(0, 600.0)
    z = np.full(s.size, 20.0)
    z[300:306] -= 0.9  # 6 m creek bridge on a bare-earth DEM
    z[100:180] -= 3 * np.sin(np.linspace(0, np.pi, 80))  # 80 m wide real dip
    mask = pf.narrow_dips(s, z)
    assert mask[300:306].all()
    assert not mask[100:180].any()
    p = pf.smooth_profile(s, z, np.zeros(s.size, bool))
    assert abs(p.z[303] - 20.0) < 0.05


def test_nan_runs_are_bridged_linearly():
    s = np.arange(0, 100.0)
    z = s * 0.05
    z[40:50] = np.nan
    filled, mask = pf.fill_runs(s, z, np.zeros(s.size, bool), pad_m=0)
    assert np.allclose(filled, s * 0.05)
    assert mask[40:50].all() and mask.sum() == 10


def test_cross_slope_sign_and_clamp():
    s = np.arange(0, 500.0)
    cs = pf.cross_slope(s, np.full(s.size, 10.3), np.full(s.size, 10.0), np.full(s.size, 3.0))
    assert cs.mean() == pytest.approx(0.05, abs=1e-3)  # left edge 0.3 m higher over 6 m
    steep = pf.cross_slope(s, np.full(s.size, 12.0), np.full(s.size, 10.0), np.full(s.size, 3.0))
    assert steep.max() == pytest.approx(0.08)


# -- ground no road could follow, and the batters at a bridge's ends ------------------------------------------------

def _mend(z, kmh=100.0, bridge=None):
    s = np.arange(len(z), dtype=float)
    prof = pf.smooth_profile(s, z, np.zeros(len(z), bool) if bridge is None else bridge)
    speed = np.full(len(z), kmh / 3.6)
    out, moved = pf.mend(s, prof, z, speed, np.ones(len(z), bool))
    return s, prof, out, moved, np.abs(pf.vertical_g(s, out.z, speed)).max()


def _bump(s, at, height, width):
    x = np.clip((s - at) / (width / 2), -1, 1)
    return height * 0.5 * (1 + np.cos(np.pi * x))


def test_a_step_in_the_ground_becomes_a_ramp_between_its_two_levels():
    s = np.arange(0, 1000.0)
    z = 60.0 + 4.5 * np.clip((s - 500) / 20, 0, 1)  # the Kingston Bypass past Spring Farm Road
    _, before, out, moved, g = _mend(z)
    assert np.abs(pf.vertical_g(s, before.z, np.full(1000, 100 / 3.6))).max() > 0.8
    assert g < 0.3 and np.abs(out.grade).max() < 0.12
    assert np.allclose(out.z[:400], 60.0, atol=0.02) and np.allclose(out.z[620:], 64.5, atol=0.02)
    assert not moved[:300].any() and not moved[720:].any()


def test_a_hump_with_no_crossing_near_is_left_out_whichever_way_the_road_climbs():
    s = np.arange(0, 1000.0)
    for grade in (-0.06, 0.0, 0.06):
        road = 80.0 + grade * s
        _, _, out, _, g = _mend(road + _bump(s, 500, 4.0, 50.0))
        assert np.abs(out.z - road).max() < 1.0 and g < 0.3
        _, _, out, _, g = _mend(road - _bump(s, 500, 4.0, 50.0))  # and a hole
        assert np.abs(out.z - road).max() < 1.0 and g < 0.3


@pytest.mark.parametrize("kmh, radius", [(100.0, 250.0), (60.0, 90.0)])
def test_real_crests_and_dips_stay_to_the_bit(kmh, radius):
    s = np.arange(0, 1000.0)
    wave = 200.0
    amp = (wave / (2 * np.pi)) ** 2 / radius  # crests and sags of this vertical radius: 0.3 g at 100 km/h
    _, before, out, moved, _ = _mend(50.0 + amp * np.sin(2 * np.pi * s / wave), kmh)
    assert out is before and not moved.any()


def test_a_real_crest_beside_a_mended_step_keeps_its_height():
    s = np.arange(0, 1200.0)
    crest = _bump(s, 650, 4.0, 150.0)  # up to 0.28 g at 100 km/h, its top 160 m past the step
    z = 60.0 + crest + 4.5 * np.clip((s - 480) / 20, 0, 1)
    _, before, out, moved, _ = _mend(z)
    assert np.abs(moved).max() > 0.5
    assert np.allclose(out.z[620:], before.z[620:], atol=0.05)


def test_the_same_step_stays_where_the_ground_is_coarse_and_on_a_slow_street():
    s = np.arange(0, 1000.0)
    z = 60.0 + 2.0 * np.clip((s - 500) / 40, 0, 1)
    prof = pf.smooth_profile(s, z, np.zeros(1000, bool))
    fast, slow = np.full(1000, 110 / 3.6), np.full(1000, 40 / 3.6)
    assert pf.mend(s, prof, z, fast, np.zeros(1000, bool))[0] is prof
    assert pf.mend(s, prof, z, slow, np.ones(1000, bool))[0] is prof


def test_mend_speed_trusts_a_highway_s_limit_and_not_a_back_road_s():
    kmh = {k: round(pf.mend_speed(*k) * 3.6) for k in [
        ("trunk", 100.0), ("secondary", 100.0), ("residential", 100.0), ("trunk", 60.0), ("trunk", 80.0), ("trunk_link", 80.0), ("motorway_link", None),
        ("motorway", None), ("track", None), (None, None)]}
    assert list(kmh.values()) == [100, 80, 60, 60, 100, 80, 60, 100, 50, 50]


def test_a_bridge_mapped_short_is_bridged_from_the_top_of_its_batters():
    s = np.arange(0, 600.0)
    road = 40.0 - 0.05 * s
    gully = 6.0 * np.clip(np.minimum((s - 280) / 12, (330 - s) / 12), 0, 1)  # 1 in 2 batters, 280-292 and 318-330
    z = road - gully
    bridge = (s >= 290) & (s <= 320)
    ends = pf.abutments(s, z, bridge)
    assert ends[282:290].all() and ends[321:328].all() and not ends[bridge].any()
    assert not ends[:276].any() and not ends[334:].any()
    assert np.abs(pf.smooth_profile(s, z, bridge | ends).z - road).max() < 0.1
    assert np.abs(pf.smooth_profile(s, z, bridge).z - road).max() > 2.0
    assert not pf.abutments(s, z, bridge, np.zeros(600, bool)).any()  # not on a coarse DEM
    assert not pf.abutments(s, 40.0 + 0.18 * np.abs(s - 305), bridge).any()  # a steep road down to its bridge
