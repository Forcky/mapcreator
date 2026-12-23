"""A race track's paint and brake boards (`core.race.markings`)."""

import logging

import numpy as np
import pytest
import shapely

from mapcreator.core import race
from mapcreator.core.layout import Layout
from mapcreator.core.race import Venue, markings
from mapcreator.core.scene import LocalFrame

FORWARD, REVERSE = Layout("forward", False, "forward"), Layout("reverse", True, "reverse")
START = 50.0


def oval(half=6.0, straight=600.0, radius=50.0):
    """An oval driven anticlockwise from the middle of its southern straight, on ground that climbs to the east."""
    bend = np.pi * radius
    lap = int(round(2 * (straight + bend)))
    s = np.linspace(0, 2 * (straight + bend), lap + 1)
    at = (s + straight / 2) % (straight + bend)
    k = np.where(at >= straight, 1 / radius, 0.0)
    half_lap = straight + bend
    turn = np.clip(at - straight, 0, bend) / radius  # into the bend, radians
    far = (s + straight / 2) % (2 * half_lap) >= half_lap  # the northern straight and the western bend
    x = np.where(at < straight, at - straight / 2, straight / 2 + radius * np.sin(turn))
    y = np.where(at < straight, -radius, -radius * np.cos(turn))
    sign = np.where(far, -1.0, 1.0)
    xy = np.column_stack([sign * x, sign * y + radius])
    xy[-1] = xy[0]
    heading = np.unwrap(turn + np.pi * far)
    flat = np.zeros(len(s))
    ctx = race.Context(s, xy, 0.01 * xy[:, 0], heading, k, flat + half, flat + half, flat, flat,
                       LocalFrame(0, 0, 0), lambda e, n: 0.01 * np.asarray(e), START,
                       shapely.LineString(xy).buffer(half), race.corners(s, k, START))
    return ctx


def venue(**facts):
    return Venue(1, "Test", facts=facts)


def line_fact(raced=1):
    ends = [[START, 6.0], [START, -6.0]]  # the driver's left is north, driving east
    return {"xy": ends[::raced], "width_m": 0.3, "source": "a photo", "estimated": False}


def planned(ctx, v):
    records = markings.plan(v, ctx)
    ctx.records["markings"] = records
    return records


def of(records, kind):
    return [r for r in records if r["kind"] == kind]


def mesh(built, name):
    return next(m for m in built.meshes if m.name == name)


def spans(m):
    """A mesh's extent along and across the straight: metres past the start line, and north."""
    p = m.positions
    return p[:, 0].min() - START, p[:, 0].max() - START, -p[:, 2].max(), -p[:, 2].min()


def test_without_facts_everything_is_an_estimate():
    ctx = oval()
    records = planned(ctx, venue())
    assert len(of(records, "car_box")) == 26 and not of(records, "motorcycle_box") and not of(records, "dash")
    assert all(r["estimated"] for r in records)


def test_the_paint_lies_on_the_ground_and_faces_up():
    ctx = oval()
    planned(ctx, venue(start_line=line_fact()))
    for m in markings.layout(ctx, FORWARD).meshes:
        m.validate()
        if m.name == markings.BOARD_MESH:
            continue
        assert m.positions[:, 1] == pytest.approx(0.01 * m.positions[:, 0] + markings.LIFT_M, abs=1e-4)
        a, b, c = (m.positions[m.triangles[:, k]] for k in range(3))
        assert (np.cross(b - a, c - a)[:, 1] > 0).all()


def test_boxes_stand_behind_the_line_the_way_the_track_is_raced():
    for raced, lay, other in ((1, FORWARD, REVERSE), (-1, REVERSE, FORWARD)):
        ctx = oval()
        records = planned(ctx, venue(start_line=line_fact(raced)))
        assert records[0]["raced"] == raced
        built = markings.layout(ctx, lay)
        lo, hi, south, north = spans(mesh(built, "RACEPAINT_GRID"))
        near, far = (-hi, -lo) if raced == 1 else (lo, hi)
        assert near == pytest.approx(0.7, abs=0.01) and far == pytest.approx(0.7 + 12 * 15.93 + 0.4, abs=0.02)
        assert (south, north) == (pytest.approx(-3.9, abs=0.01), pytest.approx(3.9, abs=0.01))
        lo, hi, south, north = spans(mesh(built, "RACEPAINT_LINE"))
        assert hi - lo == pytest.approx(0.3, abs=0.01) and north == pytest.approx(5.9, abs=0.01)
        assert [m.name for m in markings.layout(ctx, other).meshes] == ["RACEPAINT_LINE"]


def test_the_ways_oneway_says_which_way_its_raced():
    ctx = oval()
    way = {"id": 1, "role": "circuit", "tags": {"oneway": "yes"}, "xy": ctx.xy[::-20]}
    assert markings.racing_direction(Venue(1, None, ways=[way]), ctx) == -1
    way["tags"]["oneway"] = "-1"
    assert markings.racing_direction(Venue(1, None, ways=[way]), ctx) == 1


def test_a_road_too_narrow_for_two_columns_has_no_boxes():
    ctx = oval(half=3.0)
    planned(ctx, venue())
    assert "RACEPAINT_GRID" not in [m.name for m in markings.layout(ctx, FORWARD).meshes]


def test_motorcycle_rows_step_back_and_take_turns():
    ctx = oval()
    records = planned(ctx, venue(motorcycle_grid={"behind_line_m": [1.0, 10.0, 17.0], "step_back_m": 2.0,
                                                  "offsets_m": [[3.7, 0.8], [2.3, -0.6]]}))
    got = [(r["row"], r["behind_line_m"], r["offset_m"]) for r in of(records, "motorcycle_box")]
    assert got == [(1, 1.0, 3.7), (1, 3.0, 0.8), (2, 10.0, 2.3), (2, 12.0, -0.6), (3, 17.0, 3.7), (3, 19.0, 0.8)]


def test_the_edge_line_is_broken_across_a_gap():
    ctx = oval()
    records = planned(ctx, venue(edge_gaps=[{"xy": [[113.0, 6.0], [100.0, 6.0]]}]))
    dashes = of(records, "dash")
    assert len(dashes) == 4 and {r["side"] for r in dashes} == {"L"}
    assert all(r["to_m"] - r["from_m"] == pytest.approx(2.0) for r in dashes)
    assert dashes[0]["from_m"] - 100 == pytest.approx(113 - dashes[-1]["to_m"], abs=0.01)
    built = markings.build(records, ctx)
    _, _, south, north = spans(built.meshes[0])
    assert 5.7 < south < north < 6.0


def test_a_gap_over_the_laps_join():
    ctx = oval()
    records = planned(ctx, venue(edge_gaps=[{"xy": [[-7.0, -6.0], [6.0, -6.0]]}]))
    dashes = of(records, "dash")
    assert len(dashes) == 4 and {r["side"] for r in dashes} == {"R"}
    assert dashes[0]["from_m"] < ctx.length < dashes[-1]["to_m"]
    built = markings.build(records, ctx)
    assert np.ptp(built.meshes[0].positions[:, 0]) < 13


def test_boards_by_rule_stand_outside_before_the_corners():
    ctx = oval()
    for raced in (1, -1):
        boards = of(planned(ctx, venue(start_line=line_fact(raced))), "brake_board")
        assert [r["text"] for r in boards] == ["150", "100", "50"] * 2
        assert all(r["offset_m"] == pytest.approx(-8.0) for r in boards)
        for r in boards:
            c = ctx.corners[r["corner"] - 1]
            gap = c.from_m - r["at_m"] if raced == 1 else r["at_m"] - c.to_m
            assert gap % ctx.length == pytest.approx(float(r["text"]), abs=0.01)


def test_a_boards_face_looks_at_the_cars_coming():
    ctx = oval()
    for raced, lay in ((1, FORWARD), (-1, REVERSE)):
        planned(ctx, venue(start_line=line_fact(raced), brake_boards=[{"xy": [100.0, -8.0], "text": "100"}]))
        m = mesh(markings.layout(ctx, lay), markings.BOARD_MESH)
        assert m.normals[0] == pytest.approx([-raced, 0, 0], abs=1e-5)
        # Read from the front, the number runs from the driver's left to their right.
        u = m.uvs[:4, 0]
        assert (m.positions[:4, 2][u > u.mean()].mean() - m.positions[:4, 2][u < u.mean()].mean()) * raced > 0
        a, b, c = (m.positions[m.triangles[:, k]] for k in range(3))
        assert (np.einsum("ij,ij->i", np.cross(b - a, c - a), m.normals[m.triangles[:, 0]]) > 0).all()


def test_no_board_stands_on_tarmac():
    ctx = oval()
    records = planned(ctx, venue(brake_boards=[{"xy": [100.0, 0.0], "text": "100"}]))
    assert markings.build(records, ctx).zones is None
    assert markings.BOARD_MESH not in [m.name for m in markings.layout(ctx, FORWARD).meshes]


def test_a_car_outside_its_box_is_said(caplog):
    ctx = oval()
    planned(ctx, venue(start_line=line_fact()))
    ctx.grid = [(START - 4.0, 2.55), (START - 4.0, -2.55), (START - 20.0, 2.55)]
    with caplog.at_level(logging.WARNING):
        markings.layout(ctx, FORWARD)
        assert not caplog.records
        ctx.grid = [(START - 8.0, 0.0)]
        markings.layout(ctx, FORWARD)
    assert len(caplog.records) == 1


def pits(ctx):
    """A pit lane planned 12 m north of the straight, as `core.race.pit_lane` records one."""
    ctx.records["pit_lane"] = [
        {"item": "lane", "xy": [[-100, 12], [100, 12]]},
        {"item": "line", "kind": "limit_start", "xy": [[-80, 10], [-80, 18]], "width_m": 0.1},
        {"item": "line", "kind": "limit_end", "xy": [[80, 10], [80, 18]], "width_m": 0.1},
        {"item": "line", "kind": "fast_lane", "xy": [[-70, 14.25], [70, 14.25]], "width_m": 0.1}]


def test_a_pit_lanes_lines_are_painted_as_planned():
    ctx = oval()
    pits(ctx)
    records = planned(ctx, venue())
    assert [r["line"] for r in of(records, "pit_line")] == ["limit_start", "limit_end", "fast_lane"]
    assert all(r["estimated"] for r in of(records, "pit_line"))
    m = markings.build(records, ctx).meshes[0]
    m.validate()
    east, north = m.positions[:, 0], -m.positions[:, 2]
    assert (east.min(), east.max()) == (pytest.approx(-80.05), pytest.approx(80.05))
    assert (north.min(), north.max()) == (pytest.approx(10.0), pytest.approx(18.0))
    assert m.positions[:, 1] == pytest.approx(0.01 * east + markings.LIFT_M, abs=1e-4)
    a, b, c = (m.positions[m.triangles[:, k]] for k in range(3))
    assert (np.cross(b - a, c - a)[:, 1] > 0).all()


def test_a_venues_own_pit_lines_replace_the_rules():
    ctx = oval()
    given = [{"xy": [[-60, 15.0], [60, 15.0]], "width_m": 0.12, "source": "a photo", "estimated": False}]
    assert not of(planned(ctx, venue(pit_lines=given)), "pit_line")  # no pit lane is built
    pits(ctx)
    lines = of(planned(ctx, venue(pit_lines=given)), "pit_line")
    assert [r["line"] for r in lines] == ["limit_start", "limit_end", "painted"]
    assert not lines[-1]["estimated"] and lines[-1]["width_m"] == 0.12


def test_a_limit_line_reaches_the_edges_of_the_lanes_ground():
    ctx = oval()
    pits(ctx)
    lane = ctx.records["pit_lane"][0]
    lane["outline"] = [[-100, 7.4], [0, 7.4], [0, 8.5], [100, 8.5], [100, 18], [-100, 18]]
    ctx.records["pit_lane"].append({"item": "wall", "xy": [[20, 9.0], [100, 9.0]]})
    start, end, fast = (r["xy"] for r in of(planned(ctx, venue()), "pit_line"))
    assert start == [[-80, pytest.approx(7.5)], [-80, 18]]
    assert end == [[80, pytest.approx(9.3)], [80, 18]]  # up to the wall, not past it
    assert fast == [[-70, 14.25], [70, 14.25]]
