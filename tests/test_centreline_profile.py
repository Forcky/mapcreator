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


def test_a_coarse_stretch_is_as_steep_as_the_heights_of_its_ends_ask():
    """Neill Road in Queensland climbs 28 m in 157 m of forest that the finer heights have a hole in. Held to 15% there, it lay 6 m under
    the ground, and rose at 42% at the far end to be as high as the road goes on from there."""
    s = np.arange(0.0, 900.0, 2.0)
    road = np.interp(s, [0, 360, 520, 899], [0, 7.2, 35.2, 42.8])  # 17.5% for 160 m
    coarse = (s > 360) & (s < 520)
    z = pf.mixed_profile(s, road, np.zeros(s.size, bool), ~coarse).z
    grade = np.abs(np.diff(z) / 2.0)
    assert grade.max() < 0.215 and np.abs(z - road).max() < 0.8
    assert np.abs(np.diff(z, 2) / 4.0).max() * (60 / 3.6) ** 2 / 9.81 < 0.25  # g at 60 km/h
    flat = np.interp(s, [0, 360, 400, 480, 520, 899], [0, 7.2, 7.2, 23.2, 23.2, 30.8])  # a pinch of 20%, 10% from end to end
    grade = np.abs(np.diff(pf.mixed_profile(s, flat, np.zeros(s.size, bool), ~coarse).z) / 2.0)
    assert grade.max() < 0.165  # it's held to the cap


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


def test_a_road_along_a_bank_on_coarse_cells_is_smoothed_harder_the_steeper_the_bank():
    s = np.arange(0, 3000.0)
    fall = np.select([s < 1000, s < 2000], [0.0, -0.05], 0.2)  # flat ground, down to the right, up to the left
    xy, heading = np.column_stack([s, np.zeros(s.size)]), np.zeros(s.size)
    seen = []

    def sample(x, y):
        seen.append(y)
        return np.interp(x, s, fall) * y

    harder = pf.along_a_bank(s, xy, heading, sample, np.full(s.size, 7.0), np.full(s.size, 1.5))
    assert [harder[i] for i in (500, 1500, 2500)] == pytest.approx([1.25, 1.625, 3.0])
    assert np.abs(np.diff(harder)).max() < 0.15  # it changes little by little
    assert (np.min(seen), np.max(seen)) == (-1.5, 4.5)  # read on the strip the heights are from, within the road's edges
    # Bumps of 10 cm every 60 m go where the bank is steep, and a hill stays.
    hill, bumps, none = 20 * np.sin(2 * np.pi * s / 1500), 0.1 * np.sin(2 * np.pi * s / 60), np.zeros(s.size, bool)
    left = [np.abs(pf.smooth_profile(s, hill + bumps, none, harder=h).z - hill) for h in (None, harder)]
    assert [round(float(off[a:a + 600].max()), 2) for off in left for a in (200, 2200)] == [0.08, 0.08, 0.07, 0.01]


def test_ground_that_is_not_known_is_no_bank():
    s = np.arange(0, 100.0)
    harder = pf.along_a_bank(s, np.column_stack([s, np.zeros(100)]), np.zeros(100), lambda x, y: np.full(np.shape(x), np.nan),
                             np.full(100, 7.0), np.zeros(100))
    assert (harder == pf.BANK_HARDER[0]).all()


def test_a_30_m_models_wander_does_not_become_pitches():
    # A steady 6% climb read 4 m high and low every 350 m, as DEM-S reads a road cut into a hillside.
    s = np.arange(0, 5000, 2.0)
    z = 0.06 * s + 4.0 * np.sin(2 * np.pi * s / 350)
    none = np.zeros(len(s), dtype=bool)
    middle = (s > 500) & (s < 4500)
    prof = pf.smooth_profile(s, z, none, cutoff_m=pf.coarse_cutoff(30.0))
    assert np.abs(prof.grade[middle] - 0.06).max() < 0.03  # the ground's own is over 0.07 off
    # A valley 2 km wide is still there.
    valley = pf.smooth_profile(s, -40.0 * np.exp(-((s - 2500) / 500) ** 2), none, cutoff_m=pf.coarse_cutoff(30.0))
    assert valley.z[middle].min() < -39.0
    # A 10 m model still sees most of the road's bench, and a fine one keeps the usual filter.
    assert (pf.coarse_cutoff(30.0), pf.coarse_cutoff(10.0), pf.coarse_cutoff(2.0)) == (480.0, 80.0, pf.DEFAULT_CUTOFF_M)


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


def _polyline(cm: list[int]) -> np.ndarray:
    # At a region's real coordinates: the easing's solver once gave up early on numbers this large (Dec 2026).
    return np.cumsum(np.array(cm, dtype=float).reshape(-1, 2), axis=0) / 100 + [336205.0, 6249762.0]


def _tightest(line: cl.Centreline) -> float:
    return float(1 / np.abs(line.curvature).max())


# Real roads from the survey of Dec 2026, as centimetre steps between OSM nodes: each was refused at the end of its
# build for a bend our own smoothing made. The first two are partway round a turning circle, the third crosses a
# roundabout.
TIGHTENED = {
    "adelaide": [0, 0, 110, 202, 219, 207, 294, 135, 324, 31, 316, -78, 267, -175, 196, -253, 101, -301, 3, -282, -80,
                 -271, -154, -235, -217, -181, 733, -7969, 78, -925, 503, -5972, -14, -320, -381, -770, 287, -2811, 275,
                 -2705, 494, -1944, 90, -1101, 108, -1334, 2827, 229, 3218, 261, 6753, 486, 4298, 309, 2050, -100, 3627,
                 -289, 3954, -316, 2266, -197, 3750, -272, 7927, -575, 2042, -198, 7939, -769],
    "melbourne": [0, 0, -1113, 2667, -412, 1404, -97, 2023, 496, 3589, 276, 1996, -143, 1600, -132, 106, -105, 132, -75,
                  153, -44, 233, 29, 235, 99, 215, 120, 141, 151, 109, 172, 69, 196, 27, 197, -23, 184, -74, 163, -119,
                  126, -158, 81, -185, 29, -204, -26, -204, -78, -189, -122, -159, -159, -122, -185, -77, -94, -296],
    "margaret_river": [0, 0, 2534, -54, 6268, -690, 795, -79, 5410, -539, 2760, -71, 57, 298, 146, 266, 223, 206, 277,
                       127, 302, 35, 294, -75, 87, -23, 310, -241, 186, -344, 34, -390, 1956, 45, 6778, 154, 9997, 228],
}


@pytest.mark.parametrize("name", sorted(TIGHTENED))
def test_a_bend_our_smoothing_made_too_tight_is_eased(name):
    xy = _polyline(TIGHTENED[name])
    plain, eased = cl.smooth(xy), cl.smooth(xy, ease=True)
    assert _tightest(plain) < 5.5 and _tightest(eased) > 5.5
    assert cl.distance_to_polyline(eased.xy, plain.xy).max() < 0.6  # it hardly moves
    assert np.allclose(np.hypot(*np.diff(eased.xy, axis=0).T), 1.0, atol=0.02)
    assert len(eased.source_index) == len(eased.s) and (np.diff(eased.source_index) >= 0).all()
    assert eased.source_index[0] <= 1 and eased.source_index[-1] >= len(xy) - 3


def test_an_eased_bend_stays_eased_on_a_long_route():
    # The final spline's allowance grows with the route, and all of it can go to the one tight place: Dec 2026, two
    # eased bends came back at 4.4 and 4.5 m on routes of a few kilometres.
    xy = _polyline([0, 0, -5973, 2868, -4592, 2204, -867, 430, -107, -180, -164, -129, -356, -63, -250, 97, -197, 234,
                    -54, 227, 29, 196, 35, 65, 59, 110, 102, 102, 146, 83, 226, 38, 159, -34, 536, 1007, 68, 128, 1850,
                    3470, 1389, 2701, 1206, 2459, 138, 257, 3090, 5768, 960, 1802, 654, 1254, 4622, 8868])
    heading = np.arctan2(8868, 4622) + 0.3 * np.sin(np.arange(1, 600) * 0.05)
    road = xy[-1] + 15.0 * np.cumsum(np.column_stack([np.cos(heading), np.sin(heading)]), axis=0)
    assert _tightest(cl.smooth(np.vstack([xy, road]), ease=True)) > 5.8


def test_a_sharp_corner_is_eased_as_far_as_it_can_be():
    # The Northern Highway, Dec 2026: a 134 degree corner at one node. 6 m would move it over 2 m; 5.4 m doesn't.
    xy = _polyline([0, 0, 1365, -6945, 529, -2874, 874, -4754, 1280, -3585, 241, -1337, 1768, -9842, 85, -475, 322, -1872,
                    506, -2758, -127, -1622, -215, -394, -162, 521, -446, 2284, -1830, 9696, -1091, 5775])
    plain, eased = cl.smooth(xy), cl.smooth(xy, ease=True)
    assert _tightest(plain) < 3.0 and 5.2 < _tightest(eased) < 6.0
    assert cl.distance_to_polyline(eased.xy, plain.xy).max() < cl.EASE_SHIFT_M + 0.1


def test_a_bend_that_really_is_too_tight_stays_for_validation_to_judge():
    # A 2.5 m hairpin: widening it to a drivable one would move the road further than the map can be wrong.
    arc = [[2.5 * np.sin(a), 2.5 * np.cos(a)] for a in np.radians(np.arange(0, 181, 30))]
    xy = np.array([[-80.0, 2.5], [-40.0, 2.5], *arc, [-40.0, -2.5], [-80.0, -2.5]])
    plain, eased = cl.smooth(xy), cl.smooth(xy, ease=True)
    assert _tightest(eased) == pytest.approx(_tightest(plain)) and _tightest(eased) < 5.0


def test_a_line_with_no_tight_bend_is_the_same_with_easing():
    xy = _arc(60.0, 120.0, 12.0)
    assert np.array_equal(cl.smooth(xy).xy, cl.smooth(xy, ease=True).xy)


def test_a_circuits_tight_bend_is_eased_and_its_ends_still_meet():
    # A block with one corner cut into two bends close together, started on a straight.
    xy = np.array([[100.0, 0.0], [200.0, 0.0], [200.0, 150.0], [40.0, 150.0], [34.0, 141.0], [40.0, 134.0],
                   [0.0, 134.0], [0.0, 0.0], [100.0, 0.0]])
    plain, eased = cl.smooth(xy, closed=True), cl.smooth(xy, closed=True, ease=True)
    assert _tightest(eased) > _tightest(plain)
    assert np.array_equal(eased.xy[0], eased.xy[-1]) and eased.s[-1] == len(eased.s) - 1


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


# The 5 m LiDAR grid's heights every 2 m along the Bruce Highway, up to and over Bli Bli Road (25 Dec 2026): two steps
# of 1.1 m, 25 m apart, then the gap under the bridge.
BRUCE_HIGHWAY = [
    10.14, 10.15, 10.06, 9.97, 9.95, 9.95, 10.00, 10.15, 10.30, 10.43, 10.49, 10.56, 10.63, 10.62, 10.54, 10.46,
    10.41, 10.42, 10.36, 10.25, 10.41, 10.75, 11.20, 11.39, 11.53, 11.57, 11.59, 11.59, 11.64, 11.70, 11.57, 11.53,
    11.59, 11.69, 11.89, 12.25, 12.47, 12.59, 12.70, 12.70, 12.56, 12.43, 12.32, 12.36, 12.35, 12.38, 12.42, 12.47,
    12.51, 12.52, 12.51, 12.51, 12.53, 12.58, 12.57, 12.55, 12.59, 12.70, 12.88, 12.93, 12.93, 12.93, 12.90, 12.68,
    12.36, 11.94, 11.38, 10.67, 9.83, 8.70, 7.79, 7.12, 7.08, 7.17, 7.25, 7.27, 7.28, 7.35, 7.68, 8.76, 9.83, 10.90,
    11.68, 12.42, 13.13, 13.44, 13.53, 13.61, 13.68, 13.75, 13.81, 13.80, 13.78, 13.81, 13.88, 13.90, 13.87, 13.87,
    13.85, 13.84, 13.83]


def test_a_motorway_s_small_steps_go_and_the_same_ground_on_another_road_stays():
    s = np.arange(0, 601.0)
    z = np.interp(s, 200.0 + 2.0 * np.arange(len(BRUCE_HIGHWAY)), BRUCE_HIGHWAY)
    prof = pf.smooth_profile(s, z, (s >= 326) & (s <= 383))
    speed, everywhere = np.full(len(s), 110 / 3.6), np.ones(len(s), bool)
    assert np.abs(pf.vertical_g(s, prof.z, speed)).max() > 0.3
    assert pf.mend(s, prof, z, speed, everywhere, pf.mend_limit("trunk"))[0] is prof
    assert pf.mend(s, prof, z, speed, everywhere, pf.mend_limit("motorway_link"))[0] is prof
    out, moved = pf.mend(s, prof, z, speed, everywhere, pf.mend_limit("motorway"))
    assert np.abs(pf.vertical_g(s, out.z, speed)).max() < 0.15
    assert 0.1 < np.abs(moved).max() < 0.5  # a ramp through both steps, never far from the ground
    assert np.allclose(out.z[[0, -1]], prof.z[[0, -1]])


def test_a_race_track_keeps_a_deep_hollow_and_loses_a_bridge_kept_as_ground():
    s = np.arange(0, 601.0)
    speed, everywhere = np.full(len(s), pf.mend_speed("raceway", None)), np.ones(len(s), bool)
    hollow = -3.5 * np.exp(-((s - 300) / 30) ** 2)
    prof = pf.smooth_profile(s, hollow, np.zeros(len(s), bool))
    assert pf.MEND_G < np.abs(pf.vertical_g(s, prof.z, speed)).max() < pf.MEND_RACE_G
    assert pf.mend(s, prof, hollow, speed, everywhere, pf.mend_limit("raceway"))[0] is prof
    assert np.abs(pf.mend(s, prof, hollow, speed, everywhere, pf.mend_limit("trunk"))[1]).max() > 0.5
    bridge = np.where(np.abs(s - 300) < 6, 3.4, 0.0)
    prof = pf.mixed_profile(s, bridge, np.zeros(len(s), bool), everywhere)
    out, _ = pf.mend(s, prof, bridge, speed, everywhere, pf.mend_limit("raceway"))
    assert np.abs(pf.vertical_g(s, out.z, speed)).max() < 0.25 and np.abs(out.z).max() < 1.0


def test_a_mended_motorway_comes_up_to_its_bridge_and_never_lowers_it():
    # Ground older than an overpass: level, with the bridge's two abutments standing up out of it, so the profile climbs
    # sharply to the bridge (Bruce Highway over the Sunshine Motorway, 25 Dec 2026).
    s = np.arange(0, 1000.0)
    bridge = (s >= 480) & (s <= 520)
    z = 20.0 + 5.0 * np.clip((80.0 - np.abs(s - 500)) / 60, 0, 1)
    prof = pf.smooth_profile(s, z, bridge)
    speed, everywhere, limit = np.full(1000, 110 / 3.6), np.ones(1000, bool), pf.mend_limit("motorway")
    loose, _ = pf.mend(s, prof, z, speed, everywhere, limit)
    held, moved = pf.mend(s, prof, z, speed, everywhere, limit, hold=bridge)
    assert (loose.z - prof.z)[bridge].min() < -1.0  # as a hump in the ground would be
    assert (held.z - prof.z)[bridge].min() > -0.1
    assert moved.max() > 0.3  # the approaches come up
    assert np.abs(pf.vertical_g(s, held.z, speed)).max() < 0.2
    assert not moved[:180].any() and not moved[820:].any()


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
