"""The racing line's solver (core/racing_line.py): its derivatives against finite differences, each round's minimum
against the projected Newton method on its own (the solver before the interior point phase), and convergence."""

import numpy as np
import pytest
from scipy.linalg import solveh_banded

from mapcreator.core import racing_line as rl


def road(curvature, half=4.0):
    """Centreline arrays every metre for `racing_line.offsets`, turning as `curvature` (1/m, + left) says."""
    k = np.asarray(curvature, dtype=float)
    d = np.arange(len(k), dtype=float)
    heading = np.concatenate([[0.0], np.cumsum((k[1:] + k[:-1]) / 2)])
    mid = (heading[1:] + heading[:-1]) / 2
    e = np.concatenate([[0.0], np.cumsum(np.cos(mid))]) + 500_000.0
    n = np.concatenate([[0.0], np.cumsum(np.sin(mid))]) + 5_200_000.0
    return d, e, n, heading, k, np.full(len(k), half), np.full(len(k), half)


def bends(*parts):
    """Curvature every metre from (metres, radius) pieces: radius 0 is straight, + turns left, - right."""
    return np.concatenate([np.full(int(m), 0.0 if r == 0 else 1.0 / r) for m, r in parts])


def random_bends(seed, metres):
    rng = np.random.default_rng(seed)
    parts = [(150, 0)]
    while sum(m for m, _ in parts) < metres:
        parts += [(rng.uniform(15, 150), rng.choice([-1, 1]) * rng.uniform(12, 300)), (rng.uniform(0, 200), 0)]
    return bends(*parts, (150, 0))


ROADS = {
    "hairpin": bends((200, 0), (60, 15), (200, 0)),
    "chicane": bends((200, 0), (40, 40), (40, -40), (200, 0)),
    "esses": bends((150, 0), *[(50, r) for r in (60, -50, 45, -70, 35)], (150, 0)),
    "random": random_bends(3, 3_000),
}


def solve(curvature, *, margin=1.2, start=None, half=4.0):
    d, e, n, heading, k, hl, hr = road(curvature, half)
    return rl.offsets(d, e, n, heading, k, hl, hr, hold_until=rl.HOLD_START_M, hold_from=d[-1] - 100.0,
                      margin=margin, start=start)


@pytest.fixture
def projected_newton_alone(monkeypatch):
    """The solver as it was before the interior point phase: each round by the projected Newton method alone."""
    def newton(problem, lo, hi, x0, far=False):
        return rl._projected_newton(problem, lo, hi, x0)
    monkeypatch.setattr(rl, "_newton", newton)


def first_round(curvature):
    """The first round of a solve (from the centreline, no multipliers yet) and its bounds, as `offsets` sets it up."""
    seen = {}

    def newton(problem, lo, hi, x0, far=False):
        seen.update(problem=problem, lo=lo, hi=hi, x0=x0)
        raise StopIteration

    original = rl._newton
    rl._newton = newton
    try:
        solve(curvature)
    except StopIteration:
        pass
    finally:
        rl._newton = original
    return seen["problem"], seen["lo"], seen["hi"], seen["x0"]


def a_round_with_limits_acting():
    """A round of the hairpin with multipliers on its curvature limits, at a point inside the bounds where some of
    the limits' penalties act and others don't."""
    problem, lo, hi, _ = first_round(ROADS["hairpin"])
    x = rl._projected_newton(problem, lo, hi, np.zeros(len(lo)))[0]
    k, over, under = problem.parts(x)
    problem.lam_hi, problem.lam_lo = over * 0.5, under * 0.5
    rng = np.random.default_rng(1)
    x = np.clip(x + rng.normal(0, 0.05, len(x)), lo, hi)
    _, over, under = problem.parts(x)
    assert ((over > 0) | (under > 0)).sum() > 3 and ((over == 0) & (under == 0)).sum() > 3
    return problem, x


def test_the_gradient_matches_finite_differences():
    problem, x = a_round_with_limits_acting()
    g = problem.gradient_and_hessian(x)[0]
    h = 1e-6
    rng = np.random.default_rng(2)
    for i in rng.choice(np.flatnonzero(np.abs(g) > 1e-6), 25, replace=False):
        e = np.zeros(len(x))
        e[i] = h
        fd = (problem.value(x + e) - problem.value(x - e)) / (2 * h)
        assert fd == pytest.approx(g[i], rel=1e-4, abs=1e-9)


def test_the_banded_hessian_matches_finite_differences_of_the_gradient():
    problem, x = a_round_with_limits_acting()
    g, d0, d1, d2 = problem.gradient_and_hessian(x)
    rng = np.random.default_rng(3)
    v = rng.normal(0, 1, len(x))
    hv = d0 * v
    hv[:-1] += d1 * v[1:]
    hv[1:] += d1 * v[:-1]
    hv[:-2] += d2 * v[2:]
    hv[2:] += d2 * v[:-2]
    # The penalties switch at kinks, so the step is small enough that none does.
    h = 1e-7
    fd = (problem.gradient_and_hessian(x + h * v)[0] - problem.gradient_and_hessian(x - h * v)[0]) / (2 * h)
    assert np.allclose(fd, hv, rtol=1e-4, atol=1e-8 * np.abs(hv).max())


def test_the_curvature_rows_match_finite_differences_of_the_curvature():
    d, e, n, heading, k, _, _ = road(ROADS["esses"])
    s = np.arange(0.0, d[-1], rl.STEP_M)
    h = np.interp(s, d, heading)
    p = np.column_stack([np.interp(s, d, e - e[0]), np.interp(s, d, n - n[0])])
    nrm = np.column_stack([-np.sin(h), np.cos(h)])
    x = np.random.default_rng(4).uniform(-1.5, 1.5, len(s))
    k0, A, B, C = rl._curvature_rows(p, nrm, x)
    assert np.allclose(k0 + rl._rows_times(A, B, C, x), rl._menger(p + nrm * x[:, None]), atol=1e-12)
    for j in (1, 40, 200, len(s) - 2):
        for col, row in ((j - 1, A), (j, B), (j + 1, C)):
            step = np.zeros(len(s))
            step[col] = 1e-5
            fd = (rl._menger(p + nrm * (x + step)[:, None])[j] - rl._menger(p + nrm * (x - step)[:, None])[j]) / 2e-5
            assert fd == pytest.approx(row[j], rel=1e-5, abs=1e-12)


def test_a_banded_solve_on_some_stations_matches_a_dense_one():
    problem, x = a_round_with_limits_acting()
    _, d0, d1, d2 = problem.gradient_and_hessian(x)
    m = len(x)
    dense = np.diag(d0) + np.diag(d1, 1) + np.diag(d1, -1) + np.diag(d2, 2) + np.diag(d2, -2)
    idx = np.sort(np.random.default_rng(5).choice(m, m // 2, replace=False))
    rhs = np.random.default_rng(6).normal(0, 1, len(idx))
    want = np.linalg.solve(dense[np.ix_(idx, idx)], rhs)
    assert np.allclose(rl._solve_free(d0, d1, d2, idx, rhs), want, rtol=1e-8, atol=1e-10)
    ab = rl._banded(d0, d1, d2, idx)
    assert np.allclose(solveh_banded(ab, rhs), want, rtol=1e-8, atol=1e-10)


def test_the_value_is_the_round_objective():
    problem, x = a_round_with_limits_acting()
    k, over, under = problem.parts(x)
    want = 0.5 * (np.sum(k * k) + problem.eps * np.sum(x * x)) + (np.sum(over**2) + np.sum(under**2)) / (2 * problem.mu)
    assert problem.value(x) == pytest.approx(want, rel=1e-12)


def projected_gradient_step(problem, lo, hi, x):
    """The projected Newton method's own stopping measure: 0 exactly at the minimum within the bounds."""
    g, d0, _, _ = problem.gradient_and_hessian(x)
    return float(np.abs(x - np.clip(x - g / d0, lo, hi)).max())


@pytest.mark.parametrize("name", sorted(ROADS))
def test_a_round_from_far_converges_to_the_projected_newton_minimum(name):
    problem, lo, hi, x0 = first_round(ROADS[name])
    want, slow = rl._projected_newton(problem, lo, hi, x0)
    got, fast = rl._newton(problem, lo, hi, x0, far=True)
    assert np.all(got >= lo) and np.all(got <= hi)
    assert projected_gradient_step(problem, lo, hi, got) < rl.NEWTON_TOL_M
    assert np.abs(got - want).max() < 1e-6
    print(f"{name}: {slow} projected Newton steps alone, {fast} with the interior point phase")


def test_the_interior_point_phase_closes_its_gap_and_finds_the_stations_on_a_bound():
    problem, lo, hi, x0 = first_round(ROADS["random"])
    fixed = hi - lo < 1e-12
    x, steps = rl._interior(problem, lo, hi, x0, fixed)
    assert steps < rl.INTERIOR_STEPS
    assert np.all(x >= lo) and np.all(x <= hi)
    want = rl._projected_newton(problem, lo, hi, x0)[0]
    on_want = ((want <= lo + 1e-9) | (want >= hi - 1e-9)) & ~fixed
    on_got = ((x == lo) | (x == hi)) & ~fixed
    print(f"{on_want.sum()} stations end on a bound; the interior point phase put {on_got.sum()} there, "
          f"{(on_want ^ on_got).sum()} wrongly")
    assert on_want.sum() > 20
    assert (on_want ^ on_got).sum() <= 0.1 * on_want.sum()


def test_a_round_with_nothing_free_is_left_where_it_is():
    problem, lo, hi, x0 = first_round(ROADS["hairpin"])
    pinned = np.zeros(len(lo))
    x, steps = rl._newton(problem, pinned, pinned, x0, far=True)
    assert np.all(x == 0.0)


@pytest.mark.parametrize("name", sorted(ROADS))
def test_the_line_is_the_one_the_projected_newton_method_alone_found(name, request):
    new = solve(ROADS[name])
    request.getfixturevalue("projected_newton_alone")
    old = solve(ROADS[name])
    assert np.abs(new.n - old.n).max() < 1e-6
    assert np.abs(new.lam_hi - old.lam_hi).max() < 1e-6 and np.abs(new.lam_lo - old.lam_lo).max() < 1e-6
    assert new.n.std() > 0.1  # the line does move off the centreline


def test_a_re_solve_from_a_line_found_with_narrower_margins_is_the_same_line_too(request):
    curvature = ROADS["random"]
    first = solve(curvature, margin=1.6)
    new = solve(curvature, margin=1.2, start=first)
    request.getfixturevalue("projected_newton_alone")
    old = solve(curvature, margin=1.2, start=first)
    assert np.abs(new.n - old.n).max() < 1e-6


def test_a_long_road_takes_far_fewer_steps(request):
    curvature = random_bends(9, 20_000)
    new = solve(curvature)
    request.getfixturevalue("projected_newton_alone")
    old = solve(curvature)
    assert np.abs(new.n - old.n).max() < 1e-6
    print(f"20 km: {old.steps} steps by the projected Newton method alone, {new.steps} now")
    assert new.steps < 0.75 * old.steps
