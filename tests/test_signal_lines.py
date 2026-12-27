"""Stop lines and crossing lines at traffic signals (`core.signal_lines`)."""

import math

import numpy as np
import pytest
import shapely

from mapcreator.core import junctions, mesh, signal_lines
from mapcreator.core.scene import LocalFrame

N = 401
AT = 200.0
FRAME = LocalFrame(0.0, 0.0, 0.0)
S = np.arange(N, dtype=float)
EAST = np.zeros(N)


def _ribbon(half=5.0, crown=0.03):
    xy = np.column_stack([S, np.zeros(N)])  # east, so left is north
    flat, h, c = np.zeros(N), np.full(N, half), np.full(N, crown)
    return mesh.build_ribbon(xy, 50.0 + 0.02 * S, flat, flat, h, h, c, c, lambda e, n: np.full(np.shape(e), 40.0))


def _leg(route=None, side=None, heading=0.0, **kw):
    return {"route": route, "side": side, "heading": heading, "inbound": True, "outbound": True, "lanes": 1,
            "crossing": True, "crossing_m": None, "stop_m": None, **kw}


def _site(before=None, after=None, north=None, kind="junction", mapped=True):
    legs = [_leg("before", heading=math.pi, **(before or {})), _leg("after", heading=0.0, **(after or {}))]
    if kind == "junction":
        legs.append(_leg(side="L", heading=math.pi / 2, **(north or {})))
    return {"id": 0, "node": 7, "kind": kind, "at_m": AT, "xy": [AT, 0.0], "legs": legs, "crossings_mapped": mapped}


def _mouth(s0=196.0, s1=204.0, outline=None, at=AT):
    line = np.column_stack([np.full(41, at), np.arange(41, dtype=float)])
    return junctions.Mouth({"node": 7, "id": 3}, "L", at, s0, s1, line, (s1 - s0) / 2, outline)


def _plan(site, mouths=None, heading=EAST, **kw):
    return signal_lines.plan([site], S, heading, [_mouth()] if mouths is None else mouths, lambda r: r["at_m"], **kw)


def _boxes(built, name="LANES_S0"):
    """Each separate piece of paint as (e0, n0, e1, n1)."""
    faces = []
    for m in built.meshes:
        if m.name == name:
            p = np.column_stack(FRAME.from_ac(np.asarray(m.positions, float)))[:, :2]
            faces += [shapely.Polygon(p[t]) for t in np.asarray(m.triangles)]
    joined = shapely.union_all(shapely.buffer(faces, 0.003, join_style="mitre"))
    return [tuple(round(v, 1) for v in g.bounds) for g in shapely.get_parts(joined)]


def test_the_lines_stand_round_the_mapped_crossing_with_the_stop_line_before_it():
    rec = _plan(_site(), crossings=[190.0, 209.0])[0]
    assert (rec["before"]["crosswalk_m"], rec["after"]["crosswalk_m"]) == (190.0, 209.0)
    # Half the crossing and its line, 1 m, and half the stop line.
    assert rec["before"]["stop_m"] == pytest.approx(190 - 1.425 - 1 - 0.225, abs=0.01)
    assert rec["after"]["stop_m"] == pytest.approx(209 + 1.425 + 1 + 0.225, abs=0.01)
    assert rec["before"]["end_m"] == pytest.approx(rec["before"]["stop_m"] - 0.225, abs=0.01)


def test_with_none_mapped_or_one_in_the_side_road_the_crossing_keeps_clear_of_it():
    for crossings in ([], [197.0, 203.0]):
        rec = _plan(_site(), crossings=crossings)[0]
        assert rec["before"]["crosswalk_m"] == pytest.approx(196 - 0.5 - 1.425, abs=0.01)
        assert rec["after"]["crosswalk_m"] == pytest.approx(204 + 0.5 + 1.425, abs=0.01)
    # A second side road just past the first (a divided road's other carriageway) is kept off too.
    rec = _plan(_site(), [_mouth(), _mouth(207.0, 215.0, at=211.0)])[0]
    assert rec["after"]["crosswalk_m"] == pytest.approx(215 + 0.5 + 1.425, abs=0.01)
    # But a road running beside the route for a long way isn't a corner.
    rec = _plan(_site(), [_mouth(), _mouth(150.0, 240.0, at=211.0)])[0]
    assert rec["before"]["crosswalk_m"] == pytest.approx(194.07, abs=0.01)


def test_a_stop_line_mapped_further_back_is_taken_and_a_leg_out_has_none():
    site = _site(before={"stop_m": 14.0}, after={"inbound": False})
    rec = _plan(site, crossings=[190.0, 209.0])[0]
    assert rec["before"]["stop_m"] == 186.0
    assert rec["after"]["stop_m"] is None and rec["after"]["crosswalk_m"] == 209.0
    # Not one at the crossing itself, nor one far up the road.
    for stop_m in (10.0, 39.0):
        assert _plan(_site(before={"stop_m": stop_m}), crossings=[190.0])[0]["before"]["stop_m"] == pytest.approx(187.35)
    # No crossing on the leg: the stop line alone.
    rec = _plan(_site(before={"crossing": False}))[0]
    assert rec["before"]["crosswalk_m"] is None and rec["before"]["stop_m"] == pytest.approx(196 - 0.5 - 0.225, abs=0.01)


def test_where_the_route_turns_the_lines_move_out_to_the_straight():
    turning = np.interp(S, [180.0, 200.0], [0.0, math.pi / 2])
    rec = _plan(_site(), heading=turning)[0]
    assert 175.0 < rec["before"]["crosswalk_m"] < 183.0 and rec["after"]["crosswalk_m"] == pytest.approx(205.93, abs=0.01)
    assert _plan(_site(), heading=S / 20.0) == []  # it never runs straight


def test_no_paint_on_an_unsealed_road():
    assert _plan(_site(), unsealed=np.ones(N, bool)) == []


def test_the_road_has_no_centre_line_between_the_lines():
    planned = _plan(_site(), crossings=[190.0, 209.0])
    marked = signal_lines.rows(planned, S)
    assert np.flatnonzero(marked)[[0, -1]].tolist() == [187, 212]
    assert marked[187:213].all()


def test_mapped_lanes_run_up_to_the_lines_but_not_through_another_mouth():
    planned = _plan(_site(), crossings=[190.0, 209.0])
    mouth = (S >= 178) & (S <= 225)
    blocked = signal_lines.lane_ends(planned, S, mouth, np.zeros(N, bool))
    assert np.flatnonzero(blocked)[[0, -1]].tolist() == [188, 211]
    others = (S >= 170) & (S <= 183)
    blocked = signal_lines.lane_ends(planned, S, mouth | others, others)
    assert blocked[170:184].all() and not blocked[184:188].any()


def test_the_stop_line_covers_the_half_that_keeps_left_and_all_of_a_one_way_road():
    rb, crossings = _ribbon(), [190.0, 209.0]
    two_way = _site(before={"crossing": False}, after={"crossing": False}, north={"crossing": True})
    built = signal_lines.build(_plan(two_way), [two_way], rb, S, FRAME)
    assert built.stats["stop_lines"] == 2 and built.stats["crosswalks"] == 0
    west, east = sorted(_boxes(built))
    assert (west[1], west[3]) == (0.0, 4.6)  # eastbound: the north half, to 0.45 m from the edge
    assert (east[1], east[3]) == (-4.6, 0.0)
    one_way = _site(before={"outbound": False}, after={"inbound": False})
    built = signal_lines.build(_plan(one_way, crossings=crossings), [one_way], rb, S, FRAME)
    boxes = sorted(_boxes(built))
    stop = [b for b in boxes if b[3] - b[1] > 2]
    assert stop == [(pytest.approx(187.1, abs=0.11), -4.6, pytest.approx(187.6, abs=0.11), 4.6)]
    # Two crossings of two lines, each of 7 segments a metre long in the 9.1 m between the channels.
    assert len(boxes) - 1 == 4 * 7 and all(b[3] - b[1] == pytest.approx(1.0, abs=0.11) for b in boxes if b not in stop)


def test_the_paint_lies_on_the_road():
    site, rb = _site(), _ribbon()
    built = signal_lines.build(_plan(site), [site], rb, S, FRAME)
    e, n, h = FRAME.from_ac(np.vstack([np.asarray(m.positions, float) for m in built.meshes]))
    assert np.abs(h - (50.0 + 0.02 * e - 0.03 * np.abs(n)) - 0.015).max() < 0.02
    up = [np.asarray(m.normals, float)[:, 1].min() for m in built.meshes]
    assert min(up) > 0.9


def test_a_side_road_has_its_own_lines_on_its_stub():
    outline = shapely.union(shapely.box(196, 0, 204, 40), shapely.Polygon([(190, 5), (210, 5), (204, 11), (196, 11)]))
    site = _site(north={"crossing_m": 9.0, "stop_m": 9.0})
    built = signal_lines.build(_plan(site), [site], _ribbon(), S, FRAME, mouths=[_mouth(outline=outline)],
                               road_height=lambda e, n: np.full(np.shape(e), 54.0))
    side = built.records[0]["sides"][0]
    assert side["junction"] == 3 and side["crosswalk_m"] == 9.0 and side["stop_m"] == pytest.approx(11.65)
    # Driving south to the junction keeps left: the east half.
    stop = max(_boxes(built, "LANES_S1"), key=lambda b: b[1])
    assert (stop[0], stop[2]) == (200.0, pytest.approx(203.5, abs=0.11))
    # A road the surface under it isn't at (a deck above) gets none.
    built = signal_lines.build(_plan(site), [site], _ribbon(), S, FRAME, mouths=[_mouth(outline=outline)],
                               road_height=lambda e, n: np.full(np.shape(e), 61.0))
    assert built.records[0]["sides"] == [] and not [m for m in built.meshes if m.name == "LANES_S1"]
