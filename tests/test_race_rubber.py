"""The rubbered racing line (`core.race.rubber`)."""

import types

import numpy as np
import pytest
import shapely

from mapcreator.core import race, start_line
from mapcreator.core.race import rubber
from mapcreator.core.scene import LocalFrame

R, HALF_M = 200.0, 5.0
LAP = 2 * np.pi * R


def context(offset=0.0, reverse=False, speed=30.0):
    """A round track driven anticlockwise with 3% of fall to each edge, and an AI line `offset` metres outside its
    middle."""
    s = np.linspace(0, LAP, 1257)
    a = s / R
    flat = np.zeros(len(s))
    xy = R * np.column_stack([np.cos(a), np.sin(a)])
    ring = shapely.Point(0, 0).buffer(R + HALF_M, 128) - shapely.Point(0, 0).buffer(R - HALF_M, 128)
    ctx = race.Context(s, xy, flat, a + np.pi / 2, flat + 1 / R, flat + HALF_M, flat + HALF_M, flat, flat,
                       LocalFrame(0, 0, 0), lambda e, n: -0.03 * np.abs(np.hypot(e, n) - R), 0.0, ring)
    n = 1000
    u = np.arange(n) * (LAP / n) * (R + offset) / R
    b = (-1 if reverse else 1) * np.arange(n) * 2 * np.pi / n
    extra = np.zeros((n, 18))
    extra[:, 0], extra[:, 4] = speed, R + offset
    ctx.line = types.SimpleNamespace(pos=np.column_stack([(R + offset) * np.cos(b), 0 * b, -(R + offset) * np.sin(b)]),
                                     length=u, lap=2 * np.pi * (R + offset), extra=extra)
    return ctx


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("offset", [0.0, 3.6, -3.6])
def test_the_band_lies_on_the_road_under_the_paint_and_faces_up(offset, reverse):
    ctx = context(offset, reverse)
    built = rubber.layout(ctx, None)
    m, = built.meshes
    m.validate()
    e, n, z = ctx.frame.from_ac(m.positions.astype(float))
    out = np.hypot(e, n) - R
    assert (np.abs(out) <= HALF_M - rubber.CLEAR_M + 0.01).all()
    assert out.max() == pytest.approx(min(offset + rubber.WIDTH_M / 2, HALF_M - rubber.CLEAR_M), abs=0.02)
    assert out.min() == pytest.approx(max(offset - rubber.WIDTH_M / 2, rubber.CLEAR_M - HALF_M), abs=0.02)
    lift = z - ctx.ground(e, n)
    assert lift == pytest.approx(rubber.LIFT_M, abs=1e-3) and rubber.LIFT_M < start_line.PAINT_LIFT_M
    t = m.positions.astype(float)[m.triangles]
    assert (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 1] > 0).all()
    assert m.uvs.min() > 0 and m.uvs.max() < 1 and not m.cast_shadows and not m.name.startswith("1")
    assert built.materials[m.material].kind == "alpha_blend"
    # All the way round, its last row joined to its first.
    area = np.pi * ((R + out.max()) ** 2 - (R + out.min()) ** 2)
    assert np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 1].sum() / 2 == pytest.approx(area, rel=0.01)


def test_it_is_darkest_where_cars_brake_and_corner():
    step, n = 2.0, 600
    straight = np.full(n, 1000.0)
    even = rubber.strength(np.full(n, 40.0), straight, step)
    assert even == pytest.approx(rubber.FAINT, abs=0.2) and np.ptp(even) < 1e-9
    slowing = 40.0 - 15.0 * np.exp(-((np.arange(n) - 300) / 25.0) ** 2)
    braking = rubber.strength(slowing, straight, step)
    assert braking[285] > even[0] + 0.3 and braking[50] == pytest.approx(even[0], abs=0.01)
    bend = np.where(np.abs(np.arange(n) - 300) < 30, 50.0, 1000.0)
    assert rubber.strength(np.full(n, 20.0), bend, step)[300] == pytest.approx(1.0, abs=0.02)


def test_no_line_no_rubber():
    ctx = context()
    ctx.line = None
    assert rubber.layout(ctx, None).meshes == []


def test_the_texture_fades_to_nothing_at_the_band_s_edges():
    a = np.asarray(rubber.texture())[..., 3]
    assert a[:, 0].max() == a[:, -1].max() == 0 and a[0].max() == 0
    assert 0.3 * 255 < a.max() <= rubber.ALPHA_MAX * 255 + 1
