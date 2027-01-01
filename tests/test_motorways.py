"""A German motorway (`core.motorways`) and its blue signs (`core.motorway_signs`): its lanes, shoulder and lines, where the
signs at its exits and service areas stand, and what they say."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import furniture, keep_right, lane_marks, mesh, motorway_signs, motorways, road_rules, section, sign_boards, signals
from mapcreator.core.scene import LocalFrame
from mapcreator.providers.osm import graph, index

N = 3001
S = np.arange(N, dtype=float)
XY = np.column_stack([S, np.zeros(N)])  # heading east, so the driver's own side is north
RULES = motorways.GERMANY
HALF = {k: np.full(N, 8.0) for k in "LR"}
MAIN = {"highway": "motorway", "oneway": "yes", "ref": "A 5", "lanes": "3"}
LEAVING = {**MAIN, "lanes": "4", "turn:lanes": "slight_left|none|none|none"}


def _plan(*runs, lengths=None):
    run = np.repeat(np.arange(len(runs)), lengths or [N // len(runs) + (k < N % len(runs)) for k in range(len(runs))])
    return motorways.plan(run, [{"tags": t, "way_id": k} for k, t in enumerate(runs)], np.full(N, 5.0), RULES, lambda a: a,
                          np.zeros(N, bool)), run


# -- lanes, shoulder, lines ----------------------------------------------------------------------------------------------

def test_lanes_and_shoulder_are_as_wide_as_the_standard_has_them():
    two, three, four = (motorways.carriageway({**MAIN, "lanes": n}, RULES) for n in "234")
    assert (two.lane_m, two.shoulder, two.left, two.right) == (3.75, 3.0, 4.5, 4.5)  # 12 m in all, as in an RQ 31
    assert three.lane_m * 3 == pytest.approx(10.75) and three.shoulder == 2.5
    assert four.lane_m * 4 == pytest.approx(14.25)
    assert motorways.carriageway({**MAIN, "shoulder": "no"}, RULES).shoulder == 0.0
    for other in ({**MAIN, "highway": "trunk"}, {**MAIN, "lanes": "1"}, {**MAIN, "oneway": "no"}, {"highway": "motorway"}):
        assert motorways.carriageway(other, RULES) is None


def test_a_lane_that_leaves_is_beside_the_others_and_the_mapped_line_stays_in_its_lane():
    plain = motorways.carriageway({**MAIN, "placement": "middle_of:2"}, RULES)
    leaving = motorways.carriageway({**LEAVING, "placement": "middle_of:3"}, RULES)
    assert (plain.aside, leaving.aside) == (0, 1)
    assert leaving.from_m - plain.from_m == pytest.approx(leaving.lane_m)  # a lane more on the outside, the others where they were
    assert leaving.right == pytest.approx(plain.right)


def test_only_a_motorway_is_widened():
    plan, run = _plan({"highway": "primary"}, MAIN)
    assert not plan.on[run == 0].any() and plan.on[run == 1].all()
    assert (plan.more_left[run == 0] == 0).all() and (plan.shoulder[run == 1] == 2.5).all()
    assert _plan({"highway": "primary"})[0] is None
    assert motorways.plan(run, [{"tags": MAIN}] * 2, np.full(N, 5.0), None, lambda a: a, np.zeros(N, bool)) is None


def test_its_lines_are_six_metre_dashes_blocks_beside_a_lane_that_leaves_and_broad_edges():
    plan, run = _plan(LEAVING)
    left, right = (np.full(N, 5.0) + m for m in (plan.more_left, plan.more_right))
    found = lane_marks.plan(S, run, [{"way_id": 1, "tags": LEAVING}], left, right, np.zeros(N, bool), motorway=plan)
    assert lane_marks.rows(found, S, edged=True).all()
    flat = np.zeros(N)
    ribbon = mesh.build_ribbon(XY, flat + 50, flat, flat, left, right, flat, flat, lambda e, n: np.full(np.shape(e), 50.0))
    frame = LocalFrame(0.0, 0.0, 0.0)
    off = {"L": np.zeros(N, bool), "R": np.zeros(N, bool)}
    off["L"][1000:1100] = True  # a mouth
    built = lane_marks.build(found, ribbon, S, frame, aside=plan.shoulder, edges_off=off)
    got = []
    for m in built.meshes:
        e, n, _ = frame.from_ac(np.asarray(m.positions, float))
        p = np.column_stack([e, n])
        got += [shapely.Polygon(p[t]) for t in np.asarray(m.triangles)]
    paint = shapely.union_all(got)

    def share(y, x0, x1):
        line = shapely.LineString([(x0, y), (x1, y)])
        return paint.intersection(line).length / line.length

    c = plan.runs[0]
    assert share(c.from_m - 2 * c.lane_m, 180, 540) == pytest.approx(1 / 3, abs=0.02)  # 6 m in 18
    assert share(c.from_m - c.lane_m, 180, 540) == pytest.approx(1 / 2, abs=0.02)  # beside the lane that leaves
    for y in (c.from_m + 0.15, c.from_m - 4 * c.lane_m - 0.15):  # broad lines just outside the lanes
        assert share(y, 180, 540) == pytest.approx(1.0, abs=0.01)
    assert share(c.from_m + 0.15, 1010, 1090) == 0.0  # none across the mouth
    assert share(c.from_m + 1.5, 180, 540) == 0.0  # nor on the shoulder


def test_the_median_is_where_the_other_carriageway_runs_beside_it_and_trees_keep_off_both():
    plan, run = _plan(MAIN)
    runs = [{"tags": MAIN, "other_carriageway": [[[0.0, -20.0], [1000.0, -20.0], [1500.0, -90.0], [3000.0, -90.0]]]}]
    got = motorways.medians(XY, np.zeros(N), run, runs, plan.on)
    assert got[:1000].all() and not got[1600:].any()
    wrong = [{**runs[0], "other_carriageway": [[[0.0, 20.0], [3000.0, 20.0]]]}]
    assert not motorways.medians(XY, np.zeros(N), run, wrong, plan.on).any()
    clear = motorways.cleared(XY, run, runs, plan.on, 8.0)
    assert clear.contains(shapely.Point(500, 16)) and clear.contains(shapely.Point(500, -36)) and not clear.contains(shapely.Point(500, 20))


def test_a_building_stands_as_near_a_slip_road_as_that_road_is_narrow():
    half = np.where(S < 1000, 12.0, 2.0)
    zone = motorways.beside(XY, half, 2.0)
    assert zone.contains(shapely.Point(500, 13.5)) and zone.contains(shapely.Point(2000, 3.5)) and zone.contains(shapely.Point(3000, 0))
    assert not zone.contains(shapely.Point(2000, 4.5)) and not zone.contains(shapely.Point(500, 14.5))


def test_placement_counts_from_the_other_edge_in_a_mirror():
    said = {"highway": "motorway", "lanes": "4", "placement": "left_of:1"}
    assert keep_right.tags(said)["placement"] == "right_of:4"
    assert keep_right.tags(keep_right.tags(said)) == said


def test_a_one_way_service_road_has_no_centre_line():
    road = {"highway": "service", "surface": "asphalt", "oneway": "yes"}
    assert section.single_lane(road, 6.0, False)
    assert not section.single_lane({**road, "lanes": "2"}, 6.0, False) and not section.single_lane({**road, "oneway": "no"}, 6.0, False)


def test_only_germany_has_them():
    rules = {k: v.motorway for k, v in vars(road_rules).items() if isinstance(v, road_rules.RoadRules)}
    assert {k for k, v in rules.items() if v is not None} == {"GERMANY"}
    assert rules["GERMANY"].blue_signs and [k for k, v in vars(road_rules).items() if getattr(v, "no_limit", False)] == ["GERMANY"]


# -- limits --------------------------------------------------------------------------------------------------------------

def test_a_limit_s_end_has_its_own_sign_and_the_next_limit_one_too():
    runs = [{"tags": {"maxspeed": v}} for v in ("none", "120", "none")]
    run = np.repeat([0, 1, 2], 1000)
    s, flat, half = np.arange(3000.0), np.zeros(3000), np.full(3000, 5.0)
    limits = furniture.speed_limits(run, runs)

    def signs(**kw):
        _, stats, atlas = furniture.furniture(s, np.column_stack([s, flat]), flat, flat, flat, half, half, flat, flat, flat, limits,
                                              LocalFrame(0, 0, 0), limits_reverse=np.full(3000, np.nan),
                                              rules=road_rules.GERMANY, **kw)
        return [round(x / 10) * 10 for x, _ in stats["sign_posts"]], stats["speed_limits"], atlas

    at, known, atlas = signs(unlimited=furniture.no_limit(run, runs))
    assert at == [1000, 2000] and known == [furniture.NATIONAL, 120]
    assert signs()[0] == []
    x0, y0, x1, y1 = atlas.cells["speed_0"]
    w, h = atlas.image.size
    face = np.asarray(atlas.image.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h))).convert("L"))
    across = np.diagonal(face) < 128  # from the upper left to the lower right, over the stripes
    assert np.count_nonzero(np.diff(across.astype(int)) == 1) == 5


# -- the map's exits -----------------------------------------------------------------------------------------------------

def _graph(extra_link=None, lanes=LEAVING, node=None):
    """A motorway along y = 0 with an exit at 2,000 m, its lane from 1,800 m, and the route along it."""
    ways = [MAIN, lanes, {**MAIN, "destination": "Basel;Karlsruhe"}, {"highway": "motorway_link", "oneway": "yes", **(extra_link or {})},
            {"highway": "motorway_link", "oneway": "yes", "destination": "Weiterstadt;Darmstadt", "destination:ref": "B 42"}]
    at = {1: (0, 0), 2: (1800, 0), 3: (2000, 0), 4: (3000, 0), 5: (2100, 30), 6: (2200, 80)}
    nodes = [(1, 2, 0), (2, 3, 1), (3, 4, 2), (3, 5, 3), (5, 6, 4)]
    data = {"elements": [{"type": "node", "id": k, "lon": x, "lat": y} for k, (x, y) in at.items()]
            + [{"type": "way", "id": 100 + w, "nodes": [a, b], "tags": ways[w]} for a, b, w in nodes]}
    g = graph.build(data, SimpleNamespace(transform=lambda x, y: (x, y)))
    place = {int(k): i for i, k in enumerate(g.osm_node)}
    by_id = {w["id"]: i for i, w in enumerate(g.ways)}
    route = graph.Route(g.xy[[place[k] for k in (1, 2, 3, 4)]], np.array([by_id[100], by_id[101], by_id[102]]), g.ways, 0.0)
    tagged = [{"id": 3, "xy": [2000, 0], "tags": {"highway": "motorway_junction", **(node or {"ref": "25", "name": "Weiterstadt"})}}]
    return g, route, tagged, np.array([0.0, 1800.0, 2000.0, 3000.0])


def test_an_exit_is_read_from_its_node_its_link_and_the_lane_that_leaves():
    e, = motorway_signs.find(*_graph())
    assert (e["kind"], e["name"], e["number"], e["at_m"], e["starts_m"], e["taken"]) == ("exit", "Weiterstadt", "25", 2000.0, 1800.0, False)
    assert e["to"] == ["Weiterstadt", "Darmstadt"] and e["refs"] == ["B 42"]  # said by the link's second way
    assert e["ahead"] == ["Basel", "Karlsruhe"] and e["ahead_refs"] == ["A 5"]


def test_without_the_node_the_signs_have_what_the_ways_say():
    g, route, _, along = _graph()
    e, = motorway_signs.find(g, route, [], along)
    assert e["name"] == e["number"] == "" and e["to"] == ["Weiterstadt", "Darmstadt"]


def test_a_service_area_and_a_crossing_are_told_from_an_exit():
    rest, = motorway_signs.find(*_graph(node={"name": "Raststätte Gräfenhausen-West"}))
    assert (rest["kind"], rest["name"], rest["symbols"], rest["to"]) == ("rest", "Gräfenhausen-West", ["fuel", "food"], [])
    park, = motorway_signs.find(*_graph({"destination:symbol": "parking;toilets"}, node={"name": "Parkplatz Brühlgraben"}))
    assert (park["kind"], park["name"], park["symbols"]) == ("rest", "Brühlgraben", ["toilets"])
    unnamed, = motorway_signs.find(*_graph({"destination": "Steigerwald", "destination:symbol": "fuel;food"}, node={"note": "x"}))
    assert (unnamed["kind"], unnamed["name"], unnamed["symbols"]) == ("rest", "Steigerwald", ["fuel", "food"])
    numbered, = motorway_signs.find(*_graph({"destination": "Bergen", "destination:symbol": "fuel"}))  # a truck stop by an exit
    assert numbered["kind"] == "exit"
    assert motorway_signs.find(*_graph(node={"ref": "26", "name": "Darmstädter Kreuz"}))[0]["kind"] == "crossing"
    assert motorway_signs.find(*_graph({"destination": "Köln", "destination:ref": "A 67"}))[0]["kind"] == "crossing"


def test_words_that_are_not_names_are_left_out():
    e, = motorway_signs.find(*_graph({"destination": "Köln;<b>x</b>;" + "x" * 60, "destination:ref": "A 67;L 3113"}))
    assert e["to"] == ["Köln"] and e["refs"] == ["A 67"]


# -- the signs -----------------------------------------------------------------------------------------------------------

def _signs(blocked=None, on=None, walls=(), **kw):
    e, = motorway_signs.find(*_graph(**kw))
    placed = motorway_signs.plan([e], S, XY, np.ones(N, bool) if on is None else on, blocked, HALF, walls)
    return [(q.station, q.side, json.loads(q.sign.text)) for q in placed]


def test_the_signs_stand_where_the_law_has_them():
    got = [(at, side, says["sign"]) for at, side, says in _signs()]
    assert got == [(800, "L", "announce"), (1300, "L", "ways"), (1500, "L", "board"), (1600, "L", "board"), (1700, "L", "board"),
                   (1800, "L", "exit"), (2062, "L", "part")]
    rest = [(at, says["sign"]) for at, _, says in _signs(node={"name": "Rasthof Steigerwald"})]
    assert rest == [(800, "rest"), (1500, "board"), (1600, "board"), (1700, "board"), (1800, "rest"), (2062, "part")]
    park = [(at, says["sign"]) for at, _, says in _signs(node={"name": "Parkplatz Brühlgraben"})]
    assert park == [(1300, "park"), (1800, "park"), (2062, "part")]


def test_they_keep_off_mouths_each_other_and_other_roads():
    shut = {k: np.zeros(N, bool) for k in "LR"}
    shut["L"][1285:1321] = True
    shut["L"][1990:2100] = True
    got = {says["sign"]: at for at, _, says in _signs(shut)}
    assert got["ways"] == 1284 and got["part"] == 2100
    fence = [shapely.LineString([(1250, 11), (1310, 11)]), shapely.LineString([(1900, 9), (2400, 9)])]
    assert [(at, says["sign"]) for at, _, says in _signs(walls=fence)][1] == (1311, "ways")  # not through a wall
    assert "part" not in [says["sign"] for _, _, says in _signs(walls=fence)]
    on = S > 1550
    assert [says["sign"] for _, _, says in _signs(on=on)] == ["board", "board", "exit", "part"]


def test_leaving_the_motorway_the_last_sign_is_between_it_and_the_ramp():
    g, route, tagged, _ = _graph()
    place, by_id = {int(k): i for i, k in enumerate(g.osm_node)}, {w["id"]: i for i, w in enumerate(g.ways)}
    off = graph.Route(g.xy[[place[k] for k in (1, 2, 3, 5, 6)]], np.array([by_id[100 + w] for w in (0, 1, 3, 4)]), g.ways, 0.0)
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(off.xy, axis=0).T))])
    e, = motorway_signs.find(g, off, tagged, along)
    assert e["taken"] and e["other"][0] == [2000.0, 0.0] and e["other"][-1] == [3000.0, 0.0]
    s = np.arange(0.0, along[-1])
    xy = np.column_stack([np.interp(s, along, off.xy[:, k]) for k in (0, 1)])
    last = motorway_signs.plan([e], s, xy, s < 2000, None, {k: np.full(len(s), 4.0) for k in "LR"})[-1]
    assert (last.side, json.loads(last.sign.text)["sign"]) == ("R", "part")
    y = xy[last.station][1]
    assert y - 4.0 - motorway_signs.OFFSET_M > e["other_half_m"] and last.station < len(s) - 1


def test_what_they_say_and_how_big_they_are():
    for _, _, says in _signs() + _signs(node={"name": "Rasthof Steigerwald"}) + _signs(node={"name": "Parkplatz X-Berg"}):
        (w, h), draw = motorway_signs.layout(json.dumps(says))
        assert 0.9 < w <= 7.0 and 0.6 < h < 5.5
        face = np.asarray(draw(round(w * 80), round(h * 80)))
        blue, white = ((np.abs(face.astype(int) - c).sum(2) < 40).mean() for c in (motorway_signs.BLUE, motorway_signs.WHITE))
        assert blue > 0.4 and white > 0.04, says
    wide = json.dumps({"sign": "exit", "to": ["Sehr-Lange-Ortschaft an der Sowieso"], "refs": []})
    assert motorway_signs.layout(wide)[0][0] == motorway_signs.MOST_M


def test_they_go_up_on_two_posts_clear_of_a_rail_and_read_the_right_way_in_a_mirror():
    e, = motorway_signs.find(*_graph())
    placed = motorway_signs.plan([e], S, XY, np.ones(N, bool), None, HALF)
    half, flat = np.full(N, 8.0), np.zeros(N)
    road = signals._Road(S, XY, flat, flat, half, half, flat, flat, None, None)
    built = sign_boards.build(sign_boards.named(placed), road, LocalFrame(0, 0, 0), height=lambda e, n: np.full(len(e), 1.5))
    assert built.stats["left_out"] == 0 and built.stats["boards"] == 7
    assert all(r["n"] == pytest.approx(8.0 + motorway_signs.OFFSET_M, abs=0.3) for r in built.records)
    top = max(float(np.max(m.positions[:, 1])) for m in built.meshes)
    assert top > 1.5 + 1.5 + motorway_signs.layout(placed[1].sign.text)[0][1]  # on the ground given, whole
    turned = keep_right.drawn(SimpleNamespace(mirrored=True), sign_boards.TEXTURE, built.atlas.image, built.atlas.cells)
    x0, y0, x1, y1 = next(v for k, v in built.atlas.cells.items() if '"exit"' in k)
    w, h = built.atlas.image.size
    box = (round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h))
    a, b = (np.asarray(i.crop(box)) for i in (built.atlas.image, turned))
    assert (a[:, ::-1] == b).all() and not (a == b).all()


# -- the index -----------------------------------------------------------------------------------------------------------

def test_the_index_keeps_a_motorway_s_exits_with_their_names():
    tags = {"highway": "motorway_junction", "ref": "25", "name": "Weiterstadt", "note": "x"}
    assert index.is_road_node(tags) and index.road_node_tags(tags) == {k: tags[k] for k in ("highway", "ref", "name")}
    assert index.road_node_tags({"highway": "crossing", "name": "x"}) == {"highway": "crossing"}
