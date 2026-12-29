"""Give way and stop lines away from traffic signals (`core.hold_lines`)."""

import math

import numpy as np
import pytest
import shapely

from mapcreator.core import hold_lines, junctions
from mapcreator.core.road_rules import AUSTRALIA, BRITAIN
from mapcreator.core.scene import LocalFrame

FRAME = LocalFrame(0.0, 0.0, 0.0)
S = np.arange(201.0)
XY = np.column_stack([S, np.zeros(201)])  # east, so left is north
HALF = np.full(201, 3.5)
YES, NO = np.ones(201, bool), np.zeros(201, bool)
NORTH = np.column_stack([np.full(41, 100.0), np.arange(41.0)])  # a side road from the middle of the route


def _flat(e, n):
    return np.full(np.shape(e), 20.0)


def _road(at_m):
    return hold_lines.paving(XY + [0.0, 3.5], XY - [0.0, 3.5], S, at_m)


def _mouth(tags=None, jid=5, surface="sealed"):
    outline = shapely.box(97.0, 3.0, 103.0, 40.0)
    return junctions.Mouth({"id": jid, "node": 9, "xy": [100.0, 0.0], "surface_class": surface, "tags": tags or {}}, "L",
                           100.0, 97.0, 103.0, NORTH, 3.0, outline)


def _boxes(built):
    """Each separate piece of paint as (e0, n0, e1, n1), in plan."""
    faces = [shapely.Polygon(np.asarray(m.positions)[t][:, [0, 2]] * [1.0, -1.0]) for m in built.meshes
             for t in m.triangles]
    return sorted(tuple(round(float(v), 2) for v in p.bounds)
                  for p in shapely.get_parts(shapely.union_all(shapely.buffer(faces, 0.001))))


def _signed(kind="give_way", tags=None, **kw):
    sign = {"kind": kind, "on": "side_road", "junction": 5, "at_m": 100.0, "xy": [100.0, 8.0], "travel": -math.pi / 2}
    where = {"two_way": YES, "sealed": YES, **kw}
    return hold_lines.build(hold_lines.sign_legs([sign], [_mouth(tags)], XY, S, np.zeros(201), HALF, HALF, _road, **where),
                            _flat, FRAME)


def test_a_side_road_with_a_give_way_sign_has_a_broken_line_across_its_incoming_half():
    built = _signed()
    boxes = _boxes(built)
    # 0.6 m outside the route's edge at 3.5 m north, 0.3 m wide. Traffic coming in, southwards, keeps to the east half.
    assert all(b[1] == pytest.approx(4.1, abs=0.12) and b[3] - b[1] == pytest.approx(0.3, abs=0.02) for b in boxes)
    assert all(100.0 <= b[0] and b[2] <= 103.0 - hold_lines.EDGE_M + 0.01 for b in boxes)
    assert len(boxes) == 2 and all(b[2] - b[0] == pytest.approx(0.6, abs=0.02) for b in boxes)
    assert boxes[1][0] - boxes[0][2] == pytest.approx(0.6, abs=0.02)
    assert built.stats == {"give_way_lines": 1, "stop_lines": 0, "left_out": 0}
    assert not any(m.name.startswith("1") for m in built.meshes)  # paint only: nothing to drive on


def test_a_stop_sign_s_line_is_unbroken_and_a_one_way_road_s_goes_all_the_way_across():
    (one,) = _boxes(_signed("stop"))
    assert one[0] == pytest.approx(100.0, abs=0.01) and one[2] == pytest.approx(103.0 - hold_lines.EDGE_M, abs=0.01)
    (whole,) = _boxes(_signed("stop", {"oneway": "yes"}))
    assert whole[0] == pytest.approx(97.0 + hold_lines.EDGE_M, abs=0.01) and whole[2] == one[2]


def test_a_side_road_with_no_stub_or_no_seal_or_already_lined_has_none():
    sign = {"kind": "give_way", "on": "side_road", "junction": 5, "at_m": 100.0, "xy": [100.0, 8.0], "travel": 0.0}

    def legs(mouth, **kw):
        return hold_lines.sign_legs([sign], [mouth], XY, S, np.zeros(201), HALF, HALF, _road, two_way=YES, sealed=YES, **kw)

    bare = _mouth()
    bare.outline = None
    assert legs(bare) == [] and legs(_mouth(surface="unsealed")) == [] and legs(_mouth(), taken={5}) == []
    assert len(legs(_mouth())) == 1


@pytest.mark.parametrize("travel, at, north", [(0.0, 96.0, True), (math.pi, 104.0, False)])
def test_a_sign_on_the_route_has_its_line_before_the_side_road_s_mouth(travel, at, north):
    # Mapped in the mouth itself (97 to 103 m): the line backs out of it, towards where its traffic comes from.
    sign = {"kind": "stop", "on": "route", "junction": 5, "at_m": 99.0, "xy": [99.0, 0.0], "travel": travel}
    legs = hold_lines.sign_legs([sign], [_mouth()], XY, S, np.zeros(201), HALF, HALF, _road, two_way=YES, sealed=YES)
    (box,) = _boxes(hold_lines.build(legs, _flat, FRAME))
    assert (box[0] + box[2]) / 2 == pytest.approx(at, abs=0.3)
    assert (box[1] >= -0.01) == north and (box[3] <= 0.01) == (not north)  # each keeps left


# A ring of 8 m radius round (100, 8), which the route arrives at along y = 0 and drives the south side of.
RING = {"id": 3, "ring": [[100 + 8 * math.sin(a), 8 - 8 * math.cos(a)] for a in np.linspace(-math.pi, math.pi, 33)],
        "route_ring_index": [12, 20]}
DRAWN = {"id": 3, "width_m": [6.0, 6.0], "mouth": {"from_m": 94.0, "to_m": 106.0, "rows": [94, 106]},
         "outline": shapely.get_coordinates(shapely.Point(100, 8).buffer(11.0).exterior).tolist(),
         "exits": [{"junction": 300, "surface": "sealed", "width_m": 6.0,
                    "outline": [[97, 18], [103, 18], [103, 60], [97, 60]]}],
         "exit_junctions": [{"id": 300, "line": [[100.0, 16.0 + k] for k in range(40)], "tags": {}}], "splitters": []}


def _ring(two_way=YES, sealed=YES, drawn=DRAWN, **kw):
    legs = hold_lines.ring_legs(RING, drawn, XY, S, HALF, HALF, _road, two_way=two_way, sealed=sealed, **kw)
    return hold_lines.build(legs, _flat, FRAME)


def test_every_road_into_a_roundabout_gives_way_outside_its_ring():
    built = _ring()
    assert [r.get("leg", r["on"]) for r in built.records] == ["arriving", "leaving", "exit"]
    assert built.stats["give_way_lines"] == 3
    for x0, y0, x1, y1 in _boxes(built):
        assert shapely.distance(shapely.box(x0, y0, x1, y1), shapely.Point(100, 8)) > 11.0  # none in the ring
    west = [b for b in _boxes(built) if b[2] < 95]
    east = [b for b in _boxes(built) if b[0] > 105]
    assert west and all(b[1] >= -0.01 for b in west)  # coming in eastwards, on the left: the north half
    assert east and all(b[3] <= 0.01 for b in east)


def test_a_one_way_road_out_of_a_roundabout_has_no_line_and_nor_has_a_gravel_one_or_a_ring_with_signals():
    assert [r["leg"] for r in _ring(two_way=NO).records if r["on"] == "route"] == ["arriving"]
    assert [r["on"] for r in _ring(sealed=NO).records] == ["exit"]
    one_way = {**DRAWN, "exit_junctions": [{**DRAWN["exit_junctions"][0], "tags": {"oneway": "yes"}}]}
    assert [r["on"] for r in _ring(drawn=one_way).records] == ["route", "route"]
    assert _ring(signals=[[100.0, 24.0]]).records == []


def test_a_line_on_ground_with_no_road_under_it_isn_t_painted():
    legs = hold_lines.ring_legs(RING, DRAWN, XY, S, HALF, HALF, _road, two_way=YES, sealed=YES)
    built = hold_lines.build(legs, lambda e, n: np.where(np.asarray(e) < 95, 20.0, np.nan), FRAME)
    assert [r["leg"] for r in built.records] == ["arriving"] and built.stats["left_out"] == 2


def test_another_country_s_give_way_line_is_two_rows_of_short_dashes():
    sign = {"kind": "give_way", "on": "side_road", "junction": 5, "at_m": 100.0, "xy": [100.0, 8.0], "travel": -math.pi / 2}
    legs = hold_lines.sign_legs([sign], [_mouth()], XY, S, np.zeros(201), HALF, HALF, _road, two_way=YES, sealed=YES)
    boxes = _boxes(hold_lines.build(legs, _flat, FRAME, BRITAIN.give_way))
    rows = sorted({b[1] for b in boxes})
    assert len(rows) == 2 and rows[1] - rows[0] == pytest.approx(0.5, abs=0.02)  # 0.2 m wide, 0.3 m apart
    assert rows[0] == pytest.approx(min(b[1] for b in _boxes(_signed())), abs=0.06)  # the first where any other's is
    near = [b for b in boxes if b[1] == rows[0]]
    assert len(near) == 3 and all(b[3] - b[1] == pytest.approx(0.2, abs=0.02) for b in boxes)
    assert near[1][0] - near[0][2] == pytest.approx(0.3, abs=0.02)


def test_every_public_side_road_gives_way_but_one_the_route_joins():
    runs = [{"tags": {"highway": "tertiary"}}, {"tags": {"highway": "service"}}]
    found = [{"id": k, "at_m": at, "tags": {"highway": h}} for k, at, h in (
        (1, 10.0, "residential"), (2, 20.0, "service"), (3, 30.0, "primary"), (4, 40.0, "tertiary"), (5, 50.0, "residential"),
        (6, 150.0, "primary"))]
    signs = [{"kind": "stop", "on": "side_road", "junction": 5}, {"kind": "give_way", "on": "route", "junction": 4}]
    got = hold_lines.unsigned(found, signs, runs, lambda at: int(at > 100))
    assert [g["junction"] for g in got] == [1, 4, 6] and {(g["kind"], g["on"]) for g in got} == {("give_way", "side_road")}
    assert BRITAIN.give_way.everywhere and not AUSTRALIA.give_way.everywhere
