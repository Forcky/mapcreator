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
    assert mouth_of(p) == [] and tape_of(p)
