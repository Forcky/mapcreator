"""Links mapped in several pieces (`pipeline.race_links`), and their edge lines and cones (`core.race.layouts`)."""

import dataclasses

import numpy as np
import pytest
import shapely

from mapcreator.core.race import layouts, markings
from mapcreator.pipeline import race_links
from mapcreator.pipeline.race_track import MEETS_M
from tests.test_race_layouts import E0, N0, context, ground, loop_xy, venue

# Across the loop from its south side to its north, against and then along it, in two halves that meet at node 3; and a
# way on from there to the west side, below its far corner.
LOOP = loop_xy()


def way(i, nodes, xy, role="raceway", **tags):
    xy = np.asarray(xy, float) + [E0, N0]
    lap = shapely.LineString(LOOP)
    meets = [{"node": n, "at_m": lap.project(shapely.Point(p))} for n, p in zip(nodes, xy)
             if lap.distance(shapely.Point(p)) <= MEETS_M]
    return {"id": i, "role": role, "tags": tags, "xy": xy.tolist(), "meets": meets}, (i, nodes)


SOUTH = way(11, [1, 2, 3], [[350, 0], [400, 30], [430, 100]], oneway="yes", name="A")
NORTH = way(12, [3, 4, 5], [[430, 100], [430, 230], [380, 300]], name="A", surface="asphalt")
WEST = way(13, [4, 6, 7], [[430, 230], [350, 262], [250, 300]])


def chained(*ways, named=()):
    return race_links.chained([w for w, _ in ways], dict(n for _, n in ways), LOOP, named)


def test_two_ways_end_to_end_make_a_link():
    [link] = chained(SOUTH, NORTH)
    assert link["pieces"] == [11, 12] and link["role"] == "link" and link["id"] == 12  # the longer
    assert link["tags"] == {"name": "A"}  # what both say
    assert [m["node"] for m in link["meets"]] == [1, 5]
    [walk] = layouts.walks(venue(link), context())[1:]
    assert walk.swap.way == 12


def test_a_road_ends_at_a_gap_a_sharp_turn_or_a_oneway_against_it():
    apart = way(12, [30, 4, 5], [[431, 100], [430, 230], [380, 300]])
    assert chained(SOUTH, apart) == []
    back = way(12, [3, 4, 5], [[430, 100], [340, 60], [250, 0]])
    assert chained(SOUTH, back) == []
    against = way(12, [5, 4, 3], [[380, 300], [430, 230], [430, 100]], oneway="yes")
    assert chained(SOUTH, against) == []


def test_part_of_a_way_goes_on_along_another_and_each_road_has_its_own_id():
    found = {tuple(w["pieces"]): w["id"] for w in chained(SOUTH, NORTH, WEST)}
    assert set(found) == {(11, 12), (11, 12, 13)} and len(set(found.values())) == 2


def test_a_link_can_end_on_a_way_the_loop_drives_the_end_of():
    # North goes on along the loop to its corner, so the loop drives its last stretch. The rest of it is the link's.
    north = way(12, [3, 4, 5, 6], [[430, 100], [430, 230], [380, 300], [200, 300]], role="circuit")
    [link] = chained(SOUTH, north, named=[[11, 12]])
    assert link["pieces"] == [11, 12] and [m["node"] for m in link["meets"]] == [1, 5]
    alone = way(12, [5, 6], [[380, 300], [200, 300]], role="circuit")
    assert chained(alone, named=[[12]]) == []  # the loop itself


def test_the_facts_name_a_link_by_its_ways_and_are_served_first():
    links = chained(SOUTH, NORTH, WEST, named=[[13, 12, 11]])
    assert links[0]["pieces"] == [11, 12, 13]
    facts = [{"ways": [13, 12, 11], "key": "west", "name": "West"}, {"way": links[1]["id"], "built": False}]
    found = layouts.walks(venue(*links, layouts=facts), context())
    assert [w.name for w in found] == ["Main circuit", "West"]


def test_a_whole_link_is_not_made_twice():
    link = way(20, [1, 2, 5], [[350, 0], [430, 150], [380, 300]], role="link")
    assert chained(link) == []


def test_links_that_share_ground_keep_their_cones_off_each_other_s_road():
    ctx, v = context(), venue(*chained(SOUTH, NORTH, WEST))
    records = layouts.plan(v, ctx)
    assert len(records) == 3
    for walk, r in zip(layouts.walks(v, ctx), records):
        at = layouts.line(walk, ctx)
        away = shapely.distance(shapely.LineString(at.xy), shapely.points(r["cones"]))
        assert r["cones"] and away.min() > at.half_left.max() - 0.5


def test_a_link_s_edge_lines_run_from_the_loop_s_to_the_loop_s():
    ctx, v = context(), venue(*chained(SOUTH, NORTH, WEST))
    first, second = layouts.walks(v, ctx)[1:]
    lines = layouts.edges(first, [], ctx)
    assert len(lines) == 2  # one down each side
    for xy in lines:
        off = shapely.distance(shapely.LineString(ctx.xy), shapely.points(xy[[0, -1]]))
        assert off == pytest.approx(5.0 - 0.15, abs=0.35)  # to the loop's own line
        middle = shapely.distance(shapely.LineString(layouts.line(first, ctx).xy), shapely.points(xy[20:-20]))
        assert middle == pytest.approx(5.0 - 0.15, abs=0.1)
    drawn = [r for r in markings.plan(v, ctx) if r["kind"] == "edge_line"]
    for walk in (first, second):  # no other link's line is on the road a layout drives
        own = [r for r in drawn if r["layout"] == walk.key]
        assert {r["link"] for r in own} == {first.key, second.key}
        road = shapely.LineString(layouts.line(walk, ctx).xy).buffer(4.5)
        assert not any(shapely.LineString(r["xy"]).intersects(road) for r in own)
    assert {r["layout"] for r in drawn} == {"main", first.key, second.key}


def test_links_that_share_ground_have_it_once_and_meet_with_no_step():
    def rough(e, n):  # bumps 60 cm high, so that no two links smooth them alike
        return ground(e, n) + 0.3 * np.sin(np.asarray(e) / 9.0) * np.cos(np.asarray(n) / 7.0)

    ctx, v = dataclasses.replace(context(), ground=rough), venue(*chained(SOUTH, NORTH, WEST))
    first, *rest = layouts.patches(v, ctx)
    for other in rest:
        assert first.outline.intersection(other.outline).area < 0.01
        seam = shapely.intersection(first.outline.buffer(0.01).boundary, other.outline)
        p = shapely.get_coordinates(shapely.segmentize(seam, 1.0))
        if len(p):
            assert np.abs(first.height(*p.T) - other.height(*p.T)).max() < 0.01
    assert len(rest)


def test_a_link_that_is_one_way_owns_its_ground_before_the_ones_that_turn_off_it():
    whole = way(20, [1, 3, 4, 5], [[350, 0], [430, 100], [430, 230], [380, 300]], role="link")
    links = [whole[0], *chained(whole, WEST)]
    v = venue(*links)
    found = layouts._by_ground(v, layouts.walks(v, context()))
    assert [w.swap.way for w in found][0] == 20 and len(found) == 2


def test_a_link_s_tarmac_starts_at_the_loop_s_own_edges():
    ctx, v = context(), venue(*chained(SOUTH, NORTH, WEST))
    for walk in layouts.walks(v, ctx)[1:]:
        xy, left, half_left, half_right = layouts._band(walk, ctx)
        for sign, half, own in ((1.0, half_left, ctx.half_left), (-1.0, half_right, ctx.half_right)):
            way = np.column_stack([-np.sin(ctx.heading), np.cos(ctx.heading)])
            loop = shapely.LineString(ctx.xy + way * (sign * own)[:, None])
            edge = (xy + left * (sign * half)[:, None])[[0, -1]]
            assert shapely.distance(loop, shapely.points(edge)).max() < layouts.MOUTH_IN_M
