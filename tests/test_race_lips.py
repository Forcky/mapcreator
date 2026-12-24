"""The steep edge up to the grass inside a corner (`core.race.lips`)."""

import numpy as np
import pytest
from test_race_ripple_strips import HALF, oval, venue

from mapcreator.core import package
from mapcreator.core.race import lips


def fact(at, **more):
    return {"xy": np.asarray(at), "before_m": 20.0, "after_m": 30.0, "source": "x", "licence": "x", "estimated": True,
            **more}


def built(ctx, **more):
    records = lips.plan(venue(inside_lips=[fact(ctx.beside(ctx.corners[0].apex_m, 0), **more)]), ctx)
    return records, lips.build(records, ctx)


def test_only_a_venues_own_facts_make_one():
    assert lips.plan(venue(), oval()) == []
    none = lips.build([], oval())
    assert not none.meshes and none.zones is None


def test_it_runs_along_the_inside_and_rises_from_the_roads_edge():
    ctx = oval()
    records, out = built(ctx)
    apex = ctx.corners[0].apex_m
    r = records[0]
    assert (r["side"], r["from_m"], r["to_m"]) == ("L", pytest.approx(apex - 20, abs=1), pytest.approx(apex + 30, abs=1))
    seal, bank = out.meshes
    p = np.asarray(seal.positions, float).reshape(-1, 3, 3)
    q = np.asarray(bank.positions, float).reshape(-1, 3, 3)
    mid = slice(8, -8)
    assert p[mid, 2, 1] - p[mid, 1, 1] == pytest.approx(lips.SHAPE["rise_m"], abs=1e-3)
    assert np.hypot(*(p[mid, 2] - p[mid, 1])[:, [0, 2]].T) == pytest.approx(lips.SHAPE["width_m"], abs=1e-3)
    assert q[mid, 1, 1] - q[mid, 0, 1] == pytest.approx(lips.SHAPE["bank_rise_m"], abs=1e-3)
    assert abs(p[[0, -1], 2, 1] - p[[0, -1], 1, 1]).max() < 0.03, "no step at its ends"
    assert p[:, 0, 1] == pytest.approx(p[:, 1, 1] - 0.005, abs=1e-3), "tucked under the road's edge"
    assert (p[:, 2] == q[:, 0]).all(), "and the bank carries on from the seal"
    assert out.zones.distance(ctx.tarmac.buffer(-0.01)) < 0.1 and out.zones.intersection(ctx.tarmac).area < 1.0
    assert out.meshes[0].material in out.materials and lips.LOOK in out.textures


def test_the_bank_ends_in_the_ground_short_of_the_bends_centre():
    ctx = oval(radius=9.0)  # 4 m from the road's inner edge to the centre
    records, out = built(ctx)
    q = np.asarray(out.meshes[1].positions, float).reshape(-1, 3, 3)
    p = np.asarray(out.meshes[0].positions, float).reshape(-1, 3, 3)
    d = np.linspace(records[0]["from_m"], records[0]["to_m"], len(p)) % ctx.length
    bend = np.interp(d, ctx.s, ctx.curvature) > 0.1
    assert bend.sum() > 10
    reach = np.hypot(*(q[:, 2] - p[:, 1])[:, [0, 2]].T)
    assert reach[bend].max() <= lips.INSIDE_SHARE * (9.0 - HALF) + 0.1
    foot = q[:, 2]
    ground = ctx.ground(foot[:, 0], -foot[:, 2]) - 100
    assert (foot[:, 1] <= ground).all() and np.isfinite(ground).all()


def test_the_foot_is_lit_as_the_ground_it_runs_into():
    ctx = oval()
    bank = built(ctx)[1].meshes[1]
    q = np.asarray(bank.positions, float).reshape(-1, 3, 3)
    n = np.asarray(bank.normals, float).reshape(-1, 3, 3)
    assert np.linalg.norm(n, axis=2) == pytest.approx(1.0, abs=1e-5)
    out = q[:, 2] - q[:, 1]
    out[:, 1] = 0
    out /= np.linalg.norm(out, axis=1)[:, None]
    foot = q[:, 2]

    def ground(p):
        return ctx.ground(p[:, 0], -p[:, 2])

    slope = (ground(foot + out) - ground(foot - out)) / 2
    along = -(n[:, 2] * out).sum(axis=1) / n[:, 2, 1]
    assert along[8:-8] == pytest.approx(slope[8:-8], abs=0.03)


def test_its_meshes_are_run_off_and_grass():
    names = [m.name for m in built(oval())[1].meshes]
    assert names == ["1RUNOFF_LIP_01", "1GRASS_LIP_01"]
    for name, key in zip(names, ("RUNOFF", "GRASS"), strict=True):
        assert [k for k in package.SURFACE_KEYS if k in name] == [key]
    assert package.RACE_SURFACES["RUNOFF"]["IS_VALID_TRACK"] == "0"
