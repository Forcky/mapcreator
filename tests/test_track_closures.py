"""Tape and a sign across the side tracks' mouths (`stub_closures.place_tracks`, the forestry tracks research's
phase 3): which ways get them, where the tape stands, and that a house's driveway never does."""

import numpy as np
import pytest
import shapely

from mapcreator.core import closures, stub_closures
from tests.test_stub_closures import FRAME, GROUND, HALF, flat_top, road, xy_of


def side(x, deg, *, kind="track", did=0, width=3.7, length=30.0):
    a = np.radians(deg)
    line = [[x + d * np.cos(a), d * np.sin(a)] for d in np.linspace(0, length, 16)]
    return {"id": did, "node": 2000 + did, "way_id": 6000 + did, "at_m": x, "xy": [x, 0.0],
            "side": "left" if deg > 0 else "right", "angle_deg": deg, "kind": kind, "highway": kind,
            "name": None, "line": line, "length_m": length, "width_m": width}


def tape_of(p):
    return [m for m in p.meshes if m.name.startswith(stub_closures.TRACK_PREFIX)]


def mouth_of(p):
    return [m for m in p.meshes if m.name.startswith(stub_closures.MOUTH_PREFIX)]


def test_a_square_track_gets_tape_4_m_past_the_road_edge_and_a_sign_behind_it():
    c, sec = road()
    p = stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, flat_top)
    (rec,) = p.records
    assert rec["level"] == "limited" and rec["origin_m"] == 0.0
    tape, sign = rec["elements"]["tape"], rec["elements"]["sign"]
    assert (tape["d_m"], sign["d_m"]) == (closures.TAPE_M, closures.OBSTACLE_M)
    # The tape spans the track and a metre of ground either side.
    assert tape["width_m"] == pytest.approx(3.7 + 2 * stub_closures.VERGE_SPAN_M, abs=0.05)
    kit = tape_of(p)
    assert kit and {m.name.split("_")[0] for m in p.meshes} == {stub_closures.TRACK_PREFIX, stub_closures.MOUTH_PREFIX}
    assert not any(m.name.startswith("CLOSURE_") for m in p.meshes)  # the validator's stub closures are apart
    assert p.stats["tracks"] == 1 and p.stats["mouths"] == 1 and closures.TEXTURE in p.textures
    # Everything stands across the track, beside the road and clear of it: from 3.5 m past the edge, within the
    # track's width and its tape's stakes.
    xy = xy_of(kit)
    assert xy[:, 1].min() >= HALF + stub_closures.TAPE_CLEAR_M - 0.6
    assert np.abs(xy[:, 0] - 300.0).max() <= 3.7 / 2 + stub_closures.VERGE_SPAN_M + 1.0
    lo = min(float(np.asarray(m.positions)[:, 1].min()) for m in kit)
    assert lo == pytest.approx(GROUND, abs=0.5)


def test_a_skewed_track_s_tape_moves_in_to_keep_off_the_road():
    c, sec = road()
    p = stub_closures.place_tracks([side(300.0, -25.0)], c, sec, FRAME, flat_top)
    (rec,) = p.records
    assert rec["origin_m"] > 0.0
    road_poly = shapely.box(0.0, -HALF, 1200.0, HALF)
    pts = shapely.points(xy_of(tape_of(p)))
    assert float(shapely.distance(road_poly, pts).min()) >= stub_closures.LINE_CLEAR_M - 0.05


@pytest.mark.parametrize(("deg", "length", "taped"), [(-16.0, 30.0, True), (-7.0, 38.0, False)])
def test_a_track_that_runs_along_beside_the_road_never_has_its_tape_in_it(deg, length, taped):
    """On Schauinsland a tape stood 1.7 m into the road (Dec 2026): it goes where it's clear of it, or nowhere."""
    c, sec = road()
    p = stub_closures.place_tracks([side(300.0, deg, length=length)], c, sec, FRAME, flat_top)
    (rec,) = p.records
    assert rec.get("left_out") == (None if taped else "beside_road") and bool(tape_of(p)) == taped
    if taped:
        assert rec["elements"]["tape"]["cut_by_road"]
        pts = shapely.points(xy_of(tape_of(p)))
        assert float(shapely.distance(shapely.box(0.0, -HALF, 1200.0, HALF), pts).min()) >= stub_closures.LINE_CLEAR_M - 0.1


def test_only_tracks_are_taped_never_driveways_service_roads_or_private_roads():
    c, sec = road()
    ways = [side(200.0, 90.0, kind="driveway", did=1), side(400.0, 90.0, kind="service", did=2),
            side(600.0, -90.0, kind="private_road", did=3), side(800.0, -90.0, did=4)]
    p = stub_closures.place_tracks(ways, c, sec, FRAME, flat_top)
    assert [r["driveway"] for r in p.records] == [4]


def test_a_skipped_track_and_a_track_too_short_for_its_tape_get_nothing():
    c, sec = road()
    p = stub_closures.place_tracks([side(300.0, 90.0, did=1), side(500.0, 90.0, did=2, length=7.0)], c, sec, FRAME,
                                   flat_top, skip=lambda d: d["id"] == 1)
    (rec,) = p.records
    assert rec["driveway"] == 2 and rec["left_out"] == "too_short"
    assert p.meshes == [] and p.stats == {"tracks": 0, "left_out": 1, "vertices": 0}


def test_a_track_a_shut_gate_closes_has_no_tape_or_sign_but_keeps_its_strip():
    c, sec = road()
    tracks = [side(300.0, 90.0, did=1), side(500.0, 90.0, did=2)]
    p = stub_closures.place_tracks(tracks, c, sec, FRAME, flat_top, gated={1})
    assert [r.get("left_out") for r in p.records] == ["shut_gate", None] and len(mouth_of(p)) == 2
    assert p.stats["tracks"] == 1 and p.stats["left_out"] == 1
    alone = stub_closures.place_tracks(tracks[1:], c, sec, FRAME, flat_top)
    assert sum(len(m.positions) for m in tape_of(p)) == sum(len(m.positions) for m in tape_of(alone))
    p = stub_closures.place_tracks(tracks[:1], c, sec, FRAME, flat_top, gated={1})
    assert not tape_of(p) and len(mouth_of(p)) == 1 and set(p.materials) == {stub_closures.MOUTH_MATERIAL}


def test_a_taped_track_s_first_metres_are_drawn_as_a_dirt_strip_over_the_ground():
    c, sec = road()
    p = stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, flat_top)
    (m,) = mouth_of(p)
    assert m.material == stub_closures.MOUTH_MATERIAL and m.renderable
    assert p.materials[m.material].kind == "alpha_test" and p.materials[m.material].texture == "track_mouth"
    assert not m.name[0].isdigit()  # no surface: the car drives on the ground under it
    xy = xy_of([m])
    # From the road's edge up the track, MOUTH_M at most, its width wide.
    assert xy[:, 1].min() == pytest.approx(HALF, abs=0.3)
    assert xy[:, 1].max() == pytest.approx(HALF + stub_closures.MOUTH_M, abs=0.3)
    assert np.abs(xy[:, 0] - 300.0).max() == pytest.approx(3.7 / 2, abs=0.05)
    h = np.asarray(m.positions)[:, 1]
    assert np.allclose(h, GROUND + stub_closures.MOUTH_LIFT_M, atol=0.01)
    # The texture runs once from the road's edge (v = 0) to its far end (v = 1).
    v = np.asarray(m.uvs)[:, 1]
    assert v.min() == 0.0 and v.max() == pytest.approx(1.0)


def test_a_skewed_track_s_strip_meets_the_road_edge_and_never_lies_on_the_road():
    c, sec = road()
    p = stub_closures.place_tracks([side(300.0, -25.0)], c, sec, FRAME, flat_top)
    (m,) = mouth_of(p)
    road_poly = shapely.box(0.0, -HALF, 1200.0, HALF)
    pts = shapely.points(xy_of([m]))
    inside = shapely.contains(road_poly.buffer(-0.3), pts)
    assert not inside.any()
    near = np.asarray(m.uvs)[:, 1] == 0.0  # its near end, from one side of the track to the other
    gap = shapely.distance(road_poly, pts[near])
    assert float(gap.max()) <= stub_closures.MOUTH_STEP_M + 0.05  # it meets the edge all along, no wedge of ground


def test_a_track_too_short_or_skipped_gets_no_strip_either():
    c, sec = road()
    p = stub_closures.place_tracks([side(500.0, 90.0, length=7.0)], c, sec, FRAME, flat_top)
    assert mouth_of(p) == [] and "mouths" not in p.stats and stub_closures.MOUTH_MATERIAL not in p.materials


def test_the_strip_clears_a_ridge_between_its_rows_and_lies_on_an_even_slope():
    c, sec = road()
    peak = HALF + 3.0 + stub_closures.MOUTH_ROW_M / 2  # a 0.2 m ridge between two of its rows, not under one

    def ridged(e, n):
        n = np.asarray(n, float)
        return np.asarray(flat_top(e, n), float) + np.clip(0.2 - 0.8 * np.abs(n - peak), 0.0, None)

    (m,) = mouth_of(stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, ridged))
    xy, h = xy_of([m]), np.asarray(m.positions)[:, 1]
    either_side = np.abs(xy[:, 1] - peak) < stub_closures.MOUTH_ROW_M * 0.6
    assert float(h[either_side].min()) >= GROUND + 0.2  # so the ridge doesn't come through between them
    away = np.abs(xy[:, 1] - peak) > 1.5
    assert np.allclose(h[away], GROUND + stub_closures.MOUTH_LIFT_M, atol=0.01)

    def sloped(e, n):  # a steady climb, 1 in 5, straight up the track
        return np.asarray(flat_top(e, n), float) + 0.2 * np.clip(np.asarray(n, float) - HALF, 0.0, None)

    (m,) = mouth_of(stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, sloped))
    xy, h = xy_of([m]), np.asarray(m.positions)[:, 1]
    assert np.allclose(h - sloped(xy[:, 0], xy[:, 1]), stub_closures.MOUTH_LIFT_M, atol=0.01)  # on it, not over it


def test_the_strip_stops_at_the_foot_of_a_cutting_s_batter():
    c, sec = road()
    foot = HALF + 6.0

    def cutting(e, n):  # flat to 6 m from the edge, then a 1 in 1 batter up the track
        return np.asarray(flat_top(e, n), float) + np.clip(np.asarray(n, float) - foot, 0.0, None)

    (m,) = mouth_of(stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, cutting))
    xy = xy_of([m])
    assert xy[:, 1].max() <= foot + 0.05 and xy[:, 1].max() >= foot - stub_closures.MOUTH_GRADE_OVER_M - 0.05

    def wall(e, n):  # the batter starts at the road's edge: no strip at all
        return np.asarray(flat_top(e, n), float) + np.clip(np.asarray(n, float) - HALF, 0.0, None)

    p = stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, wall)
    assert mouth_of(p) == [] and tape_of(p) == []  # nor tape: it would stand up the batter, out of sight
    (rec,) = p.records
    assert rec["left_out"] == "batter"


def batter_at(foot, rise=1.0):
    def ground(e, n):  # flat to `foot` from the edge, then 1 in 1 up the track (down, with a negative rise)
        return np.asarray(flat_top(e, n), float) + rise * np.clip(np.asarray(n, float) - (HALF + foot), 0.0, None)
    return ground


def test_a_batter_beyond_the_sign_changes_nothing_but_is_recorded():
    c, sec = road()
    (rec,) = stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, batter_at(16.0)).records
    assert rec["batter_m"] == pytest.approx(15.0, abs=0.6)  # found a little early
    assert (rec["elements"]["tape"]["d_m"], rec["elements"]["sign"]["d_m"]) == (closures.TAPE_M, closures.OBSTACLE_M)
    (rec,) = stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, flat_top).records
    assert "batter_m" not in rec


@pytest.mark.parametrize("rise", [1.0, -1.0])  # a cutting's batter, and a fill falling away from the road
def test_the_kit_stays_at_the_foot_of_a_batter_where_it_can_be_seen(rise):
    c, sec = road()
    for foot in (10.0, 6.0):  # the sign pulled in to fit; then no room for it, so the tape alone
        p = stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, batter_at(foot, rise))
        (rec,) = p.records
        assert rec["elements"]["tape"]["d_m"] == closures.TAPE_M
        xy = xy_of(tape_of(p))
        assert xy[:, 1].max() <= HALF + foot + 0.05  # nothing up (or down) the batter
        lo = min(float(np.asarray(m.positions)[:, 1].min()) for m in tape_of(p))
        assert lo == pytest.approx(GROUND, abs=0.5)
        if foot == 6.0:
            assert set(rec["elements"]) == {"tape"}
        else:
            assert rec["elements"]["sign"]["d_m"] < closures.OBSTACLE_M


def test_a_batter_close_to_the_road_brings_the_tape_in_but_never_within_line_clear_of_it():
    c, sec = road()
    p = stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, batter_at(4.0))
    (rec,) = p.records
    assert set(rec["elements"]) == {"tape"} and rec["elements"]["tape"]["d_m"] == pytest.approx(2.0, abs=0.3)
    xy = xy_of(tape_of(p))
    assert xy[:, 1].min() >= HALF + stub_closures.LINE_CLEAR_M - 0.05 and xy[:, 1].max() <= HALF + 4.05
    p = stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, batter_at(3.0))
    assert tape_of(p) == [] and p.records[0]["left_out"] == "batter"


def blocked(lines, *pts, height=0.0):
    xy = np.array(pts, float)
    return stub_closures.sight_blocked(lines, xy, np.full(len(xy), height))


def test_trees_between_a_car_on_its_way_and_the_tape_are_cleared_from_either_direction():
    c, sec = road()
    lines = stub_closures.sight_lines([side(300.0, 90.0), side(600.0, 90.0, kind="driveway", did=1)], c, sec)
    # A tree at the verge 10 m before the mouth, on the track's side, hides the tape from 20-50 m back; so does one
    # 10 m past it, coming the other way.
    assert blocked(lines, (290.0, HALF + 2.0), (310.0, HALF + 2.0)).all()
    # Well off the road on the far side, or 60 m away, it hides nothing.
    assert not blocked(lines, (300.0, -HALF - 10.0), (240.0, 9.0)).any()
    # A house's driveway has no tape to see.
    assert not lines.intersects(shapely.box(580.0, -50.0, 620.0, 50.0))
    assert stub_closures.sight_lines([side(600.0, 90.0, kind="driveway")], c, sec) is None


def test_a_tree_s_crown_counts_towards_hiding_the_tape():
    c, sec = road()
    lines = stub_closures.sight_lines([side(300.0, 90.0)], c, sec)
    near = (320.0, 14.0)  # past the sign, beyond the bare clearance, but a 20 m tree's crown reaches across
    gap = float(shapely.distance(lines, shapely.Point(near)))
    assert stub_closures.SIGHT_CLEAR_M < gap < stub_closures.SIGHT_CLEAR_M + stub_closures.SIGHT_CROWN_MAX_M
    assert not blocked(lines, near, height=0.0).any() and blocked(lines, near, height=20.0).all()


def test_sight_lines_aim_where_a_batter_puts_the_kit_and_skip_a_track_left_out():
    c, sec = road()

    def ground(foot):
        return lambda e, n: np.full(np.shape(np.asarray(e)), GROUND) + np.clip(np.asarray(n, float) - (HALF + foot),
                                                                                0.0, None)

    track = side(300.0, 90.0)
    assert len(stub_closures.sight_targets(track, HALF)) == 2  # the tape and sign at 4 m and 12 m
    (tape,) = stub_closures.sight_targets(track, HALF, ground(6.0))  # the sign stays out
    assert tape[1] == pytest.approx(HALF + closures.TAPE_M, abs=0.05)
    assert stub_closures.sight_targets(track, HALF, ground(3.0)) == []  # left out, as `place_tracks` leaves it
    assert stub_closures.sight_lines([track], c, sec, ground(3.0)) is None


def test_on_a_bend_the_inside_is_cleared_towards_the_tape():
    # A left-hand bend of radius 60 m, the track off its inside: a tree inside the arc, between a car 40 m back and the
    # track's mouth, hides the tape on a real road.
    r, n = 60.0, 200
    a = np.linspace(-np.pi / 2, np.pi / 2, n)
    xy = np.column_stack([r * np.cos(a), r * np.sin(a)])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    c = {"s": s, "xy": xy, "heading": a + np.pi / 2, "z": np.full(n, GROUND)}
    sec = {"half_left": np.full(n, HALF), "half_right": np.full(n, HALF)}
    mid = float(s[n // 2])
    track = {"id": 0, "kind": "track", "side": "left", "at_m": mid, "line": [[r, 0.0], [r - 30.0, 0.0]]}
    lines = stub_closures.sight_lines([track], c, sec)
    eye = np.array([r * np.cos(-0.67), r * np.sin(-0.67)])  # 40 m back along the arc
    tape = np.array([r - HALF - closures.TAPE_M, 0.0])
    assert blocked(lines, 0.5 * (eye + tape)).all()
    assert not blocked(lines, (r + 15.0, 0.0)).any()  # the bend's outside stays as it was
