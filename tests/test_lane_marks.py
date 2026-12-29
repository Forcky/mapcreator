"""Painted lane arrows (`core.lane_marks`): the lanes read from the tags, which way they lie, and the paint on the road."""

import numpy as np
import pytest
import shapely

from mapcreator.core import lane_marks as lm
from mapcreator.core import mesh
from mapcreator.core.scene import LocalFrame

N = 201


def _ribbon(half=5.0, crown=0.03):
    s = np.arange(N, dtype=float)
    xy = np.column_stack([s, np.zeros(N)])  # east, so left is north
    z = 50.0 + 0.02 * s
    flat = np.zeros(N)
    h = np.full(N, half)
    c = np.full(N, crown)
    return mesh.build_ribbon(xy, z, flat, flat, h, h, c, c, lambda e, n: np.full(np.shape(e), 40.0)), s


def _plan(tags, half=5.0, reversed_=False, unsealed=False):
    s = np.arange(N, dtype=float)
    return lm.plan(s, np.zeros(N, int), [{"way_id": 7, "tags": tags, "reversed": reversed_}], np.full(N, half),
                   np.full(N, half), np.full(N, unsealed))


def _points(built, frame):
    m = built.meshes[0]
    e, n, h = frame.from_ac(np.asarray(m.positions, float))
    return np.column_stack([e, n, h]), np.asarray(m.triangles)


ONE_WAY = {"highway": "primary", "oneway": "yes", "lanes": "3", "turn:lanes": "left|through|through;right"}
TWO_WAY = {"highway": "secondary", "lanes": "3", "lanes:forward": "2", "lanes:backward": "1",
           "turn:lanes:forward": "through;left|right"}


def test_the_lanes_are_read_left_to_right():
    assert lm.turns("left|through;slight_right||merge_to_left") == [("left",), ("slight_right", "through"), (), ()]
    assert lm.turns(None) is None and lm.turns("left|sideways") is None
    assert lm.lanes_of(ONE_WAY, False)[0] == [(1, ("left",)), (1, ("through",)), (1, ("right", "through"))]
    # Traffic keeps left: the lanes running with the route on its left, the other way's on its right.
    assert lm.lanes_of(TWO_WAY, False)[0] == [(1, ("left", "through")), (1, ("right",)), (-1, ())]
    # Driven against the way: its forward lanes are the oncoming ones, their left lane at the route's right edge.
    assert lm.lanes_of(TWO_WAY, True)[0] == [(1, ()), (-1, ("right",)), (-1, ("left", "through"))]
    back = {"lanes": "4", "lanes:both_ways": "1", "lanes:forward": "1", "turn:lanes:backward": "left|through"}
    assert lm.lanes_of(back, False)[0] == [(1, ()), (0, ()), (-1, ("through",)), (-1, ("left",))]


@pytest.mark.parametrize("tags, why", [
    ({"lanes": "2"}, None),
    ({"oneway": "yes", "lanes": "2"}, None),
    ({"lanes": "3"}, "odd_lane_unknown"),
    ({"lanes": "4", "lanes:forward": "1", "lanes:backward": "1"}, "lane_counts_disagree"),
    ({"lanes": "3", "junction": "roundabout"}, None),
    ({**ONE_WAY, "lanes": "2"}, "lane_counts_disagree"),
    ({**TWO_WAY, "lanes": "4"}, "lane_counts_disagree"),
    ({"turn:lanes:forward": "left|through"}, "lane_count_unknown"),
    ({"lanes": "2", "turn:lanes": "left|through"}, "no_direction"),
    ({**ONE_WAY, "turn:lanes": "left|through|sideways"}, "unreadable"),
    ({"oneway": "yes", "lanes": "2", "turn:lanes": "none|none"}, "all_blank"),
    ({**ONE_WAY, "oneway": "-1"}, "oneway_against_its_way"),
])
def test_tags_that_dont_add_up_give_no_lanes(tags, why):
    assert lm.lanes_of(tags, False) == (None, why)


@pytest.mark.parametrize("tags, reversed_, ways", [
    ({"oneway": "yes", "lanes": "3"}, False, [1, 1, 1]),
    ({"oneway": "-1", "lanes": "3"}, True, [1, 1, 1]),
    ({"oneway": "yes", "lanes": "3", "turn:lanes": "none|none|none"}, False, [1, 1, 1]),
    ({"lanes": "4"}, False, [1, 1, -1, -1]),
    ({"lanes": "3", "lanes:forward": "2"}, False, [1, 1, -1]),
    ({"lanes": "3", "lanes:forward": "2"}, True, [1, -1, -1]),
    ({"lanes:forward": "1", "lanes:backward": "2"}, False, [1, -1, -1]),
    ({"lanes": "5", "lanes:both_ways": "1"}, False, [1, 1, 0, -1, -1]),
])
def test_three_lanes_or_more_are_read_from_how_many_there_are(tags, reversed_, ways):
    assert lm.lanes_of(tags, reversed_) == ([(d, ()) for d in ways], None)


def _lines(built, frame):
    """Each painted line's offset (left of the route) and the ends of its unbroken pieces."""
    p, tri = _points(built, frame)
    boxes = shapely.union_all([shapely.Polygon(p[t][:, :2]).buffer(1e-6) for t in tri])
    out = {}
    for x0, y0, x1, y1 in (g.bounds for g in shapely.get_parts(boxes)):
        out.setdefault(round((y0 + y1) / 2, 2), []).append((round(x0, 2), round(x1, 2)))
    return {y: sorted(ends) for y, ends in out.items()}


def test_lanes_with_no_arrows_have_dashes_to_the_end_and_run_on_past_a_side_road():
    rb, s = _ribbon()
    frame = LocalFrame(e0=0.0, n0=0.0, h0=0.0)
    mouth = (s >= 185) | (s <= 12)
    built = lm.build(_plan({"oneway": "yes", "lanes": "3"}), rb, s, frame, blocked=mouth)
    dashes = [(12.0 * k, 12.0 * k + lm.DASH_M) for k in range(17)]
    assert _lines(built, frame) == {1.67: dashes, -1.67: dashes}
    assert built.stats["arrows"] == 0
    # Two each way: dashes either side of an unbroken line down the middle.
    both = _lines(lm.build(_plan({"lanes": "4"}), rb, s, frame, blocked=mouth), frame)
    assert both == {2.5: dashes, 0.0: [(0.0, 200.0)], -2.5: dashes}
    # A roundabout ends them.
    ring = _lines(lm.build(_plan({"lanes": "4"}), rb, s, frame, blocked=mouth, ring=s >= 185), frame)
    assert ring[0.0] == [(0.0, 184.0)] and ring[2.5] == dashes[:16]
    on_the_way = _lines(lm.build(_plan({"lanes": "4"}), rb, s, frame, ring=(s >= 90) & (s <= 110)), frame)
    assert on_the_way[0.0] == [(0.0, 89.0), (111.0, 200.0)]


def test_the_line_between_opposing_lanes_can_be_yellow():
    rb, s = _ribbon()
    frame = LocalFrame(e0=0.0, n0=0.0, h0=0.0)
    built = lm.build(_plan({"lanes": "4"}), rb, s, frame, middle_paint=lm.YELLOW)
    across = {m.material: np.abs(m.positions[:, 2]) for m in built.meshes}
    assert set(across) == {lm.MATERIAL, lm.YELLOW} and len({m.name for m in built.meshes}) == 2
    assert across[lm.YELLOW].max() < 0.1 and across[lm.MATERIAL].min() > 2.0


def test_two_lines_between_the_ways_and_dashes_beside_a_lane_both_turn_from():
    rb, s = _ribbon(half=8.0)
    frame = LocalFrame(e0=0.0, n0=0.0, h0=0.0)

    def yellow(tags):
        built = lm.build(_plan(tags, half=8.0), rb, s, frame, middle_paint=lm.YELLOW, twin_m=0.1)
        found = {}
        for m in (m for m in built.meshes if m.material == lm.YELLOW):
            for tri in m.positions[m.triangles]:
                (x0, _, z0), (x1, _, z1) = tri.min(axis=0), tri.max(axis=0)
                found[round((z0 + z1) / 2, 1)] = found.get(round((z0 + z1) / 2, 1), 0.0) + (x1 - x0) * (z1 - z0) / 2
        return {at: area / lm.LINE_W_M for at, area in sorted(found.items())}

    four = yellow({"lanes": "4"})
    assert list(four) == [-0.1, 0.1] and all(m == pytest.approx(200.0, abs=1.0) for m in four.values())
    five = yellow({"lanes": "5", "lanes:forward": "2", "lanes:backward": "2", "lanes:both_ways": "1"})
    outer_left, inner_left, inner_right, outer_right = five.values()
    assert outer_left == outer_right == pytest.approx(200.0, abs=1.0)
    assert inner_left == inner_right == pytest.approx(51.0, abs=2.0)  # 3 m in 12


def test_no_lines_cross_a_junction_that_an_approach_with_arrows_ends_at():
    rb, s = _ribbon()
    frame = LocalFrame(e0=0.0, n0=0.0, h0=0.0)
    runs = [{"way_id": 1, "tags": ONE_WAY}, {"way_id": 2, "tags": {"oneway": "yes", "lanes": "4"}}]
    found = lm.plan(s, (s >= 100).astype(int), runs, np.full(N, 5.0), np.full(N, 5.0), np.zeros(N, bool))
    built = lm.build(found, rb, s, frame, blocked=((s >= 90) & (s <= 110)) | (s >= 190))
    ends = [e for pieces in _lines(built, frame).values() for e in pieces]
    assert not [e for e in ends if e[1] > 89 and e[0] < 111]
    assert max(e[1] for e in ends) == 195.0  # and on past the side road at the far end


def test_unsealed_unmarked_or_narrow_roads_are_left_out():
    assert _plan(ONE_WAY)["stretches"][0]["to_m"] == 200.0
    for kw, why in (({"half": 3.0}, "too_narrow"), ({"unsealed": True}, "unmarked_road")):
        found = _plan(ONE_WAY, **kw)
        assert found["stretches"] == [] and found["skipped"][0]["reason"] == why
    assert _plan({**ONE_WAY, "lane_markings": "no"})["skipped"][0]["reason"] == "unmarked_road"


def test_lanes_end_where_the_road_narrows_to_its_neighbours_width():
    s = np.arange(N, dtype=float)
    half = np.interp(s, [0, 20, 180, 200], [3.0, 5.0, 5.0, 4.0])  # 10 m, eased to 6 and to 8 m
    found = lm.plan(s, np.zeros(N, int), [{"way_id": 7, "tags": ONE_WAY}], half, half, np.zeros(N, bool))
    assert [(st["from_m"], st["to_m"]) for st in found["stretches"]] == [(8.0, 200.0)]
    for x in ([0, 90, 110, 200], [0, 40, 41, 200]):  # narrow in the middle, or for longer than a width is eased over
        half = np.interp(s, x, [5.0, 3.0, 3.0, 5.0] if x[1] == 90 else [3.0, 3.0, 5.0, 5.0])
        found = lm.plan(s, np.zeros(N, int), [{"way_id": 7, "tags": ONE_WAY}], half, half, np.zeros(N, bool))
        assert not found["stretches"] and found["skipped"][0]["reason"] == "too_narrow"


def test_neighbouring_ways_with_the_same_lanes_are_one_stretch():
    s = np.arange(N, dtype=float)
    run = (s >= 80).astype(int) + (s >= 150)
    runs = [{"way_id": 1, "tags": ONE_WAY}, {"way_id": 2, "tags": dict(ONE_WAY)}, {"way_id": 3, "tags": {}}]
    found = lm.plan(s, run, runs, np.full(N, 5.0), np.full(N, 5.0), np.zeros(N, bool))
    assert [(st["from_m"], st["to_m"], st["way_ids"]) for st in found["stretches"]] == [(0.0, 150.0, [1, 2])]
    # Where a side road leaves between them, each is an approach of its own.
    two = lm.plan(s, run, runs, np.full(N, 5.0), np.full(N, 5.0), np.zeros(N, bool), junctions=[81.5])
    assert [(st["from_m"], st["to_m"]) for st in two["stretches"]] == [(0.0, 80.0), (80.0, 150.0)]
    on = lm.rows(found, s)
    assert on[:151].all() and not on[151:].any()


def _arrow_tris(p, tri):
    """Triangles of arrows, not of lines: a line's are LINE_W_M wide."""
    t = p[tri]
    return t[(np.ptp(t[:, :, 1], axis=1) > lm.LINE_W_M + 0.01)]


def test_arrows_lie_in_their_lanes_short_of_the_end_and_on_the_road():
    rb, s = _ribbon()
    frame = LocalFrame(e0=0.0, n0=0.0, h0=0.0)
    built = lm.build(_plan(ONE_WAY), rb, s, frame, blocked=s > 180)
    assert built.stats["arrows"] == 9 and len(built.meshes) == 1 and not built.meshes[0].name[0].isdigit()
    p, tri = _points(built, frame)
    # On the road's surface, LIFT_M up, everywhere: its corners and the middle of every triangle.
    for q in (p, p[tri].mean(axis=1)):
        assert np.allclose(q[:, 2], 50.0 + 0.02 * q[:, 0] - 0.03 * np.abs(q[:, 1]) + lm.LIFT_M, atol=2e-3)
    assert p[:, 0].max() <= 180.0 + 1e-3  # nothing in the mouth
    arrows = _arrow_tris(p, tri)
    assert arrows[:, :, 0].max() == pytest.approx(180.0 - lm.HOLD_M, abs=0.01)
    # The left lane (north) turns left (further north), the right lane's arm goes south; the middle one is symmetric.
    lane = 10.0 / 3
    for k, (lo, hi) in enumerate([(-0.11, 1.0), (-0.45, 0.45), (-1.0, 0.45)]):
        mid = 5.0 - (k + 0.5) * lane
        y = arrows[np.abs(arrows[:, :, 1].mean(axis=1) - mid) < lane / 2][:, :, 1] - mid
        assert (y.min(), y.max()) == (pytest.approx(lo, abs=0.02), pytest.approx(hi, abs=0.02))


def test_oncoming_lanes_arrows_point_their_own_way():
    rb, s = _ribbon()
    frame = LocalFrame(e0=0.0, n0=0.0, h0=0.0)
    built = lm.build(_plan({**TWO_WAY, "turn:lanes:forward": "left|through"}, reversed_=True), rb, s, frame)
    p, tri = _points(built, frame)
    arrows = _arrow_tris(p, tri)
    assert arrows[:, :, 0].min() == pytest.approx(lm.HOLD_M, abs=0.01)
    y = arrows[:, :, 1]
    assert y.max() < 5.0 / 3 and y.min() == pytest.approx(-10.0 / 3 - 1.0, abs=0.02)  # their left is south


def test_arrows_keep_off_a_pedestrian_crossing_and_short_stretches_have_none():
    rb, s = _ribbon()
    frame = LocalFrame(e0=0.0, n0=0.0, h0=0.0)
    built = lm.build(_plan(ONE_WAY), rb, s, frame, crossings=[188.0])
    arrows = _arrow_tris(*_points(built, frame))
    x = arrows[:, :, 0]
    assert not ((x > 188.0 - lm.CROSSING_CLEAR_M) & (x < 188.0 + lm.CROSSING_CLEAR_M)).any()
    assert lm.build(_plan(ONE_WAY), rb, s, frame, blocked=s > 10).stats["arrows"] == 0


def test_marked_bays_push_the_lanes_over_only_where_they_still_fit():
    st = {"from_m": 0.0, "to_m": 100.0, "lanes": [[1, []]] * 3}
    bay = [{"side": "L", "from_m": 20.0, "to_m": 60.0, "lined": True}]
    assert lm._margins(st, bay, 11.0) == (lm.BAY_M, 0.0) and lm._margins(st, bay, 9.0) == (0.0, 0.0)


@pytest.mark.parametrize("arrows", [("left",), ("right",), ("through",), ("left", "right"), ("left", "through"),
                                    ("left", "right", "through"), ("reverse",), ("reverse", "through"),
                                    ("slight_left", "through")])
def test_every_arrow_is_one_shape_that_fits_a_lane(arrows):
    outline, length = lm.shape(arrows)
    assert outline.geom_type == "Polygon" and outline.is_valid
    x0, y0, x1, y1 = outline.bounds
    assert x0 >= 0 and x1 <= length and max(-y0, y1) <= lm.MIN_LANE_M / 2 - 0.15


def test_the_road_has_no_centre_line_where_its_lanes_are_painted():
    rb, s = _ribbon()
    frame = LocalFrame(e0=0.0, n0=0.0, h0=0.0)
    on = (s >= 60) & (s <= 130)
    roads = [m for m in mesh.ribbon_meshes(rb, s, frame, lanes=on) if m.name.startswith("1ROAD")]
    seen = 0
    for m in roads:
        e, _, _ = frame.from_ac(np.asarray(m.positions, float))
        u = np.asarray(m.uvs)[:, 0][np.asarray(m.triangles)]
        crosses = (u.min(axis=1) < 0.5) & (u.max(axis=1) > 0.5) | np.isclose(u, 0.5).any(axis=1)
        if e.min() >= 60 and e.max() <= 130:
            assert not crosses.any()
            seen += 1
        else:
            assert crosses.any()
    assert seen
    plain = [m for m in mesh.ribbon_meshes(rb, s, frame) if m.name.startswith("1ROAD")]
    same = [m for m in mesh.ribbon_meshes(rb, s, frame, lanes=np.zeros(N, bool)) if m.name.startswith("1ROAD")]
    assert all(np.array_equal(a.uvs, b.uvs) for a, b in zip(plain, same)) and len(plain) == len(same)


def test_the_route_keeps_a_ways_lane_tags_and_which_way_it_drives_it():
    from pyproj import Transformer

    from mapcreator.pipeline import route_stage
    from mapcreator.providers.base import LONLAT_CRS
    from mapcreator.providers.osm import graph

    to_xy = Transformer.from_crs(LONLAT_CRS, 28355, always_xy=True)
    data = {"elements": [{"type": "node", "id": i, "lon": 147.3 + i * 0.002, "lat": -42.8} for i in (1, 2, 3)]
            + [{"type": "way", "id": 9, "nodes": [1, 2, 3], "tags": TWO_WAY}]}
    g = graph.build(data, to_xy)
    for ends, reversed_ in (([147.3021, 147.3059], False), ([147.3059, 147.3021], True)):
        route = graph.route(g, np.column_stack(to_xy.transform(ends, [-42.8, -42.8])))
        run = route_stage.runs(route, g)[0]
        assert run["reversed"] is reversed_ and run["tags"]["turn:lanes:forward"] == "through;left|right"
