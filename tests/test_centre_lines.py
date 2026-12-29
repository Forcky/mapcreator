"""A country's own centre lines (`core.centre_lines`): how far a driver sees, which line that calls for, and the paint."""

import numpy as np
import pytest

from mapcreator.core import centre_lines as cl
from mapcreator.core import mesh
from mapcreator.core.road_rules import AUSTRALIA, BRITAIN
from mapcreator.core.scene import LocalFrame

RULES = BRITAIN.centre
STEP = 2.0


def straight(length=1200.0):
    s = np.arange(0.0, length + 1, STEP)
    return s, np.column_stack([s, np.zeros(len(s))]), np.full(len(s), 50.0)


def bend(radius, turn=np.pi / 2, lead=600.0):
    """A straight, a bend to the left and a straight."""
    s = np.arange(0.0, 2 * lead + radius * turn + 1, STEP)
    heading = np.clip((s - lead) / radius, 0.0, turn)
    xy = np.cumsum(np.column_stack([np.cos(heading), np.sin(heading)]) * STEP, axis=0)
    return s, xy, np.full(len(s), 50.0)


def crest(height=12.0, half_m=150.0, length=1600.0):
    s, xy, z = straight(length)
    return s, xy, z + height * np.clip(1 - ((s - length / 2) / half_m) ** 2, 0.0, None)


def planned(road, *, half=3.35, limit=60 * 1.609344, major=True, marked=True, **kw):
    s, xy, z = road
    n = len(s)
    return cl.plan(s, xy, z, np.full(n, half), np.full(n, limit), np.full(n, marked), np.full(n, major), RULES, **kw)


def kinds(kind):
    return [cl.NAMES[k] for _, _, k in cl._runs(kind)]


def test_a_driver_sees_along_a_straight_and_neither_through_a_hill_nor_round_a_hedge():
    s, xy, z = straight()
    far = np.full(len(s), 200.0)
    assert all(way.all() for way in cl.sight(s, xy, z, np.full(len(s), 3.0), far))
    s, xy, z = crest()
    ahead, back = cl.sight(s, xy, z, np.full(len(s), 3.0), np.full(len(s), 200.0))
    assert ahead[s < 400].all() and not ahead[(s > 640) & (s < 760)].any() and ahead[s > 1000].all()
    assert np.array_equal(ahead, back[::-1])  # the same hill from the other side
    s, xy, z = bend(120.0)
    ahead, _ = cl.sight(s, xy, z, np.full(len(s), 3.0), np.full(len(s), 200.0))
    assert ahead[s < 380].all() and not ahead[(s > 500) & (s < 700)].any()


def test_a_straight_has_the_ordinary_line_and_a_crest_two():
    assert kinds(planned(straight())) == ["ordinary"]
    got = kinds(planned(crest()))
    other = {"left_solid": "right_solid", "right_solid": "left_solid"}
    assert got[0] == got[-1] == "ordinary" and got == [other.get(k, k) for k in got[::-1]]  # the same from either side
    assert got.index("left_solid") < got.index("solid") < got.index("right_solid")  # first those going up it


def test_a_narrow_slow_or_minor_road_has_long_dashes_instead_of_two_lines():
    for kw in ({"half": 2.9}, {"limit": 30 * 1.609344}, {"major": False}):
        assert set(kinds(planned(crest(24.0), **kw))) == {"ordinary", "warning"}, kw
    assert "solid" in kinds(planned(crest(), limit=np.nan))  # no limit mapped: as fast as any


def test_side_roads_have_long_dashes_and_one_way_roads_lane_lines():
    s, *_ = road = straight()
    got = planned(road, mouths=(s > 500) & (s < 560))
    assert kinds(got) == ["ordinary", "warning", "ordinary"]
    assert kinds(planned(road, lane=np.ones(len(s), bool))) == ["lane"]
    assert not planned(road, marked=False).any()


def test_a_line_doesn_t_flicker():
    mask = np.zeros(200, bool)
    mask[50:55] = True  # 10 m
    assert not cl._settled(mask, STEP).any()
    mask[100:140] = mask[150:180] = True  # 20 m between them
    assert np.flatnonzero(np.diff(cl._settled(mask, STEP).astype(int))).tolist() == [99, 179]


def built(road, kind, limit=60 * 1.609344, half=3.35):
    s, xy, z = road
    n = len(s)
    flat, h, crown = np.zeros(n), np.full(n, half), np.full(n, 0.025)
    rb = mesh.build_ribbon(xy, z, flat, flat, h, h, crown, crown, lambda e, q: np.full(np.shape(e), 40.0))
    frame = LocalFrame(0.0, 0.0, 0.0)
    out = cl.build(kind, np.full(n, limit), rb, s, frame, RULES)
    e, q, up = frame.from_ac(np.concatenate([m.positions for m in out.meshes]).astype(float))
    return out, np.column_stack([e, q, up])


@pytest.mark.parametrize("limit, mark, gap", [(30, 2.0, 4.0), (60, 3.0, 6.0)])
def test_dashes_are_as_long_as_the_limit_says(limit, mark, gap):
    s, *_ = road = straight(300.0)
    out, p = built(road, np.full(len(s), cl.ORDINARY), limit * 1.609344)
    starts = np.unique(np.round(p[:, 0], 2))
    assert {0.0, mark, mark + gap} <= set(starts) and not ((starts > mark) & (starts < mark + gap)).any()
    assert np.abs(p[:, 1]).max() == pytest.approx(RULES.width_m / 2, abs=1e-3)
    assert ((p[:, 2] > 50.0) & (p[:, 2] < 50.15)).all()  # on the crown, not under it
    assert out.stats == {"ordinary": 300} and out.records == [{"from_m": 0.0, "to_m": 300.0, "kind": "ordinary"}]


def test_of_two_lines_the_unbroken_one_is_on_the_side_that_can_t_see():
    s, *_ = road = straight(300.0)  # east, so left is north
    _, p = built(road, np.full(len(s), cl.LEFT_SOLID))
    left, right = p[p[:, 1] > 0][:, 0], p[p[:, 1] < 0][:, 0]
    assert np.diff(np.unique(left)).max() <= STEP + 0.01 and np.diff(np.unique(right.round(2))).max() == pytest.approx(3.0)
    out, p = built(road, np.full(len(s), cl.SOLID))
    assert np.abs(p[:, 1]).min() == pytest.approx(RULES.apart_m - RULES.width_m / 2, abs=1e-3)
    assert out.stats == {"solid": 300}


def test_main_roads_take_two_lines_and_australia_has_none_of_this():
    assert cl.major(["trunk_link", "secondary", "tertiary", ""]).tolist() == [True, True, False, False]
    assert AUSTRALIA.centre is None
