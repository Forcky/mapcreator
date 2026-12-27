"""Sealed shoulders (`core.shoulders`): how wide a survey makes them, and that they take the verge's place exactly."""

import numpy as np
import pytest
import shapely

from mapcreator.core import bus_stops, furniture, mesh, shoulders, signals
from mapcreator.core import road_survey as rs
from mapcreator.core.road_survey import Side, Stretch, Survey
from mapcreator.core.scene import LocalFrame

N = 301
HALF = 3.5
S = np.arange(N, dtype=float)
XY = np.column_stack([S, np.zeros(N)])
FLAT = np.zeros(N)
FRAME = LocalFrame(0.0, 0.0, 0.0)


def survey(left, right=(0.0, 0.0)):
    st = Stretch(shapely.LineString([(0, 0), (150, 0)]), Side(None, None, left), Side(None, None, right), length_m=150.0)
    half = np.full(N, HALF)
    return rs.project(S, XY, FLAT, half, half, Survey([st]))


def ribbon():
    half, slope = np.full(N, HALF), np.full(N, 0.03)
    return mesh.build_ribbon(XY, FLAT, FLAT, FLAT, half, half, slope, slope, lambda e, n: np.zeros(np.shape(e)))


def area(m):
    p = m.positions[m.triangles][:, :, [0, 2]].astype(float)
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    return float(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2)


def build(width, style=None, **blocked):
    rb = ribbon()
    style = np.zeros(N, np.int8) if style is None else style
    off = {k: blocked.get(k, np.zeros(N - 1, bool)) for k in "LR"}
    drawn, on = shoulders.seal(rb, S, width, style, off)
    return rb, style, drawn, on, shoulders.meshes(rb, S, FRAME, style, drawn, on)


def test_a_shoulder_is_the_middle_of_its_band_and_nothing_where_none_was_surveyed():
    w = shoulders.widths(S, survey((1.0, 2.4)))
    assert w["L"][70] == pytest.approx(1.7) and w["L"][250] == 0.0 and not w["R"].any()
    assert 0.0 < w["L"][150] < 1.7  # it eases out


def test_a_shoulder_measured_to_one_figure_is_drawn_at_it():
    w = shoulders.widths(S, survey((1.2, 1.2)))
    assert w["L"][70] == pytest.approx(1.2) and not w["R"].any()  # and one measured as 0 isn't drawn


def test_seal_and_grass_together_are_the_verge_that_was_there():
    w = shoulders.widths(S, survey((1.0, 2.4)))
    rb, style, drawn, on, new = build(w)
    before = mesh.ribbon_meshes(rb, S, FRAME, style=style, skirt=False)
    after = mesh.ribbon_meshes(rb, S, FRAME, style=style, skirt=False, kerb=on) + new
    assert sum(map(area, after)) == pytest.approx(sum(map(area, before)), rel=1e-5)
    seal = [m for m in new if m.name.startswith("1ROAD_SH")]
    assert seal and {m.material for m in seal} == {"road"}
    assert sum(map(area, seal)) == pytest.approx(np.trapezoid(drawn["L"]), rel=0.01)
    assert all((m.normals[:, 1] > 0.99).all() for m in new)
    # It starts at the road's edge, on the left (AC's -z), and leaves the outer grass alone.
    z = np.concatenate([m.positions[:, 2] for m in seal])
    assert z.max() == pytest.approx(-HALF, abs=1e-3) and z.min() == pytest.approx(-HALF - 1.7, abs=1e-3)


def test_a_wide_shoulder_leaves_some_grass():
    _, _, drawn, _, _ = build(shoulders.widths(S, survey((2.4, 2.4))))
    assert drawn["L"].max() == pytest.approx(mesh.VERGE_M - shoulders.GRASS_M)


def test_none_on_gravel_or_where_the_verge_is_something_else():
    w = shoulders.widths(S, survey((1.0, 2.4)))
    style = np.where(S < 50, 2, 0).astype(np.int8)
    mouth = (S[:-1] >= 80) & (S[:-1] < 100)
    _, _, drawn, on, new = build(w, style, L=mouth)
    assert not drawn["L"][:50].any() and not on["L"][:50].any() and not on["L"][80:100].any()
    assert on["L"][50:80].all() and on["L"][100:140].all()
    assert drawn["L"][80] == drawn["L"][100] == 0.0 and drawn["L"][115] == pytest.approx(1.7, abs=0.01)  # tapered
    x = np.concatenate([m.positions[:, 0] for m in new])
    assert x.min() >= 50 and not ((x > 80.5) & (x < 99.5)).any()


def test_a_barrier_that_comes_in_round_a_bank_stays_off_the_seal():
    least = shoulders.behind(np.array([0.0, 0.5, 1.7, 2.4]))
    assert least == pytest.approx([1.0, 1.0, 1.9, 1.9])
    off = rs.on_level(S, np.arange(N), np.full(N, 5.0), np.zeros(N, bool), lambda at, d: np.full(len(at), 9.0),
                      np.full(N, 1.9))
    assert off == pytest.approx(np.full(N, 1.9))


def test_guide_posts_stand_behind_a_shoulder():
    half = np.full(N, HALF)

    def out(shoulder):
        built, _, _ = furniture.furniture(S, XY, FLAT, FLAT, FLAT, half, half, FLAT, FLAT, FLAT, np.full(N, np.nan), FRAME,
                                          shoulder=shoulder)
        z = np.concatenate([m.positions[:, 2] for m in built])
        return -z[z < 0].max() - HALF  # the near face of the left side's posts

    assert out(None) < 0.8 and out({"L": np.full(N, 1.7), "R": np.zeros(N)}) > 1.7


def test_signal_sign_and_bus_stop_posts_stand_behind_a_shoulder():
    """A road into Ballarat, Dec 2026: seven signal posts, a sign and a bus stop's post stood on the seal."""
    half, slope = np.full(N, HALF), np.full(N, 0.03)
    width = {"L": np.where(S < 100, 1.2, 0.0), "R": np.full(N, 2.4)}
    clear = shoulders.posts(width)
    road, bare = (signals._Road(S, XY, FLAT, FLAT, half, half, slope, slope, None, c) for c in (clear, None))
    seal = {"L": 1.2, "R": mesh.VERGE_M - shoulders.GRASS_M}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        _, n, h = road.place(50, side, signals.POST_OFFSET_M)
        assert sign * n == pytest.approx(HALF + seal[side] + shoulders.POST_BEHIND_M)
        assert h < bare.place(50, side, signals.POST_OFFSET_M)[2]  # further down the verge
        assert sign * bus_stops._post_xy(road, side, 50)[1] == pytest.approx(HALF + seal[side] + shoulders.POST_BEHIND_M)
    # No shoulder, or a post that stands further out anyway: where it was.
    assert road.place(150, "L", signals.POST_OFFSET_M) == bare.place(150, "L", signals.POST_OFFSET_M)
    assert road.place(50, "L", 3.0) == bare.place(50, "L", 3.0)


def test_a_gate_reaches_past_the_shoulder_whichever_way_the_layout_runs():
    w = {"L": np.where((S >= 100) & (S <= 200), 2.4, 0.0), "R": np.where((S >= 150) & (S <= 220), 0.5, 0.0)}
    assert shoulders.intervals(S, w, False) == [(99.0, 221.0, pytest.approx(1.7))]
    assert shoulders.intervals(S, w, True) == [(79.0, 201.0, pytest.approx(1.7))]
