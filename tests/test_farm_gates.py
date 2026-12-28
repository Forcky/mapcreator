"""Farm gates in the paddock fences' gaps, and the ones mapped on tracks (`core.farm_gates`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import farm_gates, fences, grass, junctions
from mapcreator.core.scene import LocalFrame

FRAME = LocalFrame(500.0, 0.0, 0.0)
HALF = 3.0
LOT = [shapely.box(-50, 10, 1050, 400)]


def route(length=1000.0):
    s = np.arange(0.0, length + 1.0)
    c = {"s": s, "xy": np.column_stack([s, np.zeros(len(s))]), "heading": np.zeros(len(s))}
    return c, {"half_left": np.full(len(s), HALF), "half_right": np.full(len(s), HALF)}


def way(x=300.0, kind="track", width=4.0, lean=0.0, k=0, **more):
    """A way leaving the road to the left at `x`, `lean` metres along the road for each metre out."""
    n = 30.0 / np.hypot(1.0, lean)
    return {"id": k, "node": 1000 + k, "way_id": 7, "kind": kind, "name": None, "side": "left", "at_m": x, "xy": [x, 0.0],
            "width_m": width, "length_m": 30.0, "line": [[x, 0.0], [x + lean * n, n]], **more}


def planned(drives, **kw):
    c, sec = route()
    ms = junctions.mouths(drives, c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"])
    p = fences.plan(c, sec, LOT, lambda xy: np.full(len(np.asarray(xy).reshape(-1, 2)), grass.PASTURE, dtype=object),
                    keep_out=junctions.zone(ms, c["s"], c["xy"], fences.DRIVE_CLEAR_M), **kw)
    return farm_gates.in_fences(p, drives, c)


def flat(h=20.0):
    return lambda e, n: np.full(np.shape(e), h)


@pytest.mark.parametrize("kind,width,opening", [("track", 4.0, 4.2), ("driveway", 3.5, 3.6), ("service", 6.0, 6.1),
                                                ("private_road", 7.0, 7.2)])
def test_a_way_through_a_fence_has_a_gate_and_the_fence_runs_up_to_it(kind, width, opening):
    p, gates = planned([way(kind=kind, width=width)])
    (g,) = gates
    assert g.width_m == pytest.approx(opening) and g.open == (kind != "track") and g.node is None
    assert (g.a + g.b) / 2 == pytest.approx([300.0, 10.0], abs=1.0)
    assert g.inward == pytest.approx([0.0, 1.0]) and g.side == "L" and g.s == pytest.approx(300.0)
    ends = np.array(sorted(tuple(r.xy[e]) for r in p.runs for e in (0, -1)))[1:3]
    assert ends == pytest.approx(np.array(sorted([tuple(g.a), tuple(g.b)])), abs=0.06)
    assert all(len(r.s) == len(r.xy) for r in p.runs)


def test_the_gate_leaves_the_whole_way_clear_where_it_leaves_at_a_slant():
    drive = way(lean=1.0, kind="driveway", width=3.5)
    _, (g,) = planned([drive])
    assert g.width_m == pytest.approx(6.1)  # 3.5 m across is 4.95 m along the fence
    carriageway = shapely.LineString(drive["line"]).buffer(1.75 - 0.1, cap_style="flat")
    assert not shapely.intersects(carriageway, shapely.points([g.a, g.b])).any()


@pytest.mark.parametrize("drive", [
    way(name="Boundary Road"),  # a road of its own
    way(width=9.9),  # wider than two leaves
    way(gates=[{"node": 5, "kind": "gate", "at_m": 25.0}]),  # its real one is further in
    way(gates=[{"node": 5, "kind": "cattle_grid", "at_m": 10.0}]),  # a grid needs none
])
def test_where_a_gap_keeps_no_gate(drive):
    before, _ = planned([way(x=2000.0)])
    p, gates = planned([drive])
    assert not gates and len(p.runs) == 2 == len(before.runs) + 1


def test_a_fence_on_one_side_of_the_way_only_has_no_gate():
    blocked = np.zeros(1001, bool)
    blocked[310:] = True
    p, gates = planned([way()], blocked=blocked)
    assert len(p.runs) == 1 and not gates


def test_a_mapped_gate_at_the_fence_is_the_fences_own():
    _, (g,) = planned([way(gates=[{"node": 5, "kind": "gate", "at_m": 12.0}])])
    assert g.node == 5 and g.a[1] == pytest.approx(10.0)


def test_the_ways_a_shut_gate_closes_are_told_by_their_ids():
    _, gates = planned([way(k=4), way(x=600.0, kind="driveway", k=5)])
    c, sec = route()
    gates += farm_gates.mapped([way(x=800.0, k=6, gates=[{"node": 5, "kind": "gate", "at_m": 18.0}])], c, sec)
    _, records = farm_gates.build(gates, flat())
    assert [r["driveway"] for r in records] == [4, 5, 6] and farm_gates.shut_ways(records) == {4, 6}
    # One that isn't built, as where its ground is too steep for it, closes nothing.
    assert farm_gates.shut_ways(farm_gates.build(gates, lambda e, n: 0.5 * np.asarray(e))[1]) == set()


def test_the_gates_mapped_on_a_way_are_found_on_its_line():
    nodes = [{"id": 1, "xy": (300.2, 18.0), "tags": {"barrier": "gate"}},
             {"id": 2, "xy": (300.0, 9.0), "tags": {"barrier": "cattle_grid"}},
             {"id": 3, "xy": (300.0, 5.0), "tags": {"barrier": "bollard"}},
             {"id": 4, "xy": (350.0, 18.0), "tags": {"barrier": "gate"}}, {"id": 5, "xy": (300.0, 6.0), "tags": {}}]
    a, b = farm_gates.on_ways([way(), way(x=600.0, k=1)], nodes)
    assert a["gates"] == [{"node": 2, "kind": "cattle_grid", "at_m": 9.0}, {"node": 1, "kind": "gate", "at_m": 18.0}]
    assert b == way(x=600.0, k=1)
    assert farm_gates.on_ways([way()], []) == [way()]


def test_a_mapped_gate_stands_across_its_track_with_no_fence():
    c, sec = route()
    on = [{"node": 5, "kind": "gate", "at_m": 18.0}]
    (g,) = farm_gates.mapped([way(gates=on), way(kind="service", gates=on), way()], c, sec)
    assert (g.a + g.b) / 2 == pytest.approx([300.0, 18.0]) and g.a[1] == pytest.approx(g.b[1])
    assert g.node == 5 and not g.open and g.width_m == pytest.approx(4.2)
    blocked = np.zeros(len(c["s"]), bool)
    blocked[290:310] = True
    assert not farm_gates.mapped([way(gates=on)], c, sec, blocked)
    assert not farm_gates.mapped([way(gates=[{"node": 5, "kind": "gate", "at_m": 4.0}])], c, sec)  # on the verge



@pytest.mark.parametrize("kind", ["track", "driveway"])
def test_a_shut_gate_closes_its_opening_and_an_open_one_lies_along_the_way(kind):
    _, gates = planned([way(kind=kind)])
    ((s, pieces),), (rec,) = farm_gates.build(gates, flat())
    pos = np.concatenate([q[0] for q in pieces[2:]])  # after the two posts and their caps
    assert s == 300.0 and rec["estimate"] and rec["open"] == (kind == "driveway")
    assert pos[:, 2].min() == pytest.approx(20.0 + farm_gates.UNDER_M, abs=0.05)
    assert pos[:, 2].max() == pytest.approx(20.0 + farm_gates.UNDER_M + farm_gates.LEAF_TOP_M, abs=0.05)
    if kind == "track":
        assert np.ptp(pos[:, 0]) == pytest.approx(4.2, abs=0.1) and np.ptp(pos[:, 1]) < 0.1
    else:
        assert np.ptp(pos[:, 1]) == pytest.approx(4.1, abs=0.2) and pos[:, 1].min() > 9.9  # inward
        assert np.abs(pos[:, 0] - 300.0).min() > 1.9  # and off the way


def test_a_gate_lies_with_the_ground_and_one_with_a_bank_behind_it_stays_shut():
    _, gates = planned([way(kind="driveway")])
    pieces, (rec,) = farm_gates.build(gates, lambda e, n: 20.0 + 0.1 * np.asarray(e))
    pos = np.concatenate([q[0] for q in pieces[0][1][2:]])
    assert (pos[:, 2] - 20.0 - 0.1 * pos[:, 0]).min() > 0.0 and rec["open"]
    _, (rec,) = farm_gates.build(gates, lambda e, n: 20.0 + np.maximum(np.asarray(n) - 10.5, 0.0))
    assert not rec["open"]
    assert farm_gates.build(gates, lambda e, n: np.full(np.shape(e), np.nan)) == ([], [])


def test_the_gates_go_in_with_the_fences_posts():
    p, gates = planned([way()])
    pieces, _ = farm_gates.build(gates, flat())
    bare, built = fences.build(p, FRAME, flat()), fences.build(p, FRAME, flat(), None, pieces)
    assert [m.name for m in built.meshes] == [m.name for m in bare.meshes]
    assert 100 < built.stats["triangles"] - bare.stats["triangles"] < 300
    alone = fences.build(fences.Plan([], {}), FRAME, flat(), None, pieces)
    assert [m.name for m in alone.meshes] == ["FENCE_POSTS_001_0"] and alone.textures
