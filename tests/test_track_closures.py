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


def test_a_square_track_gets_tape_4_m_past_the_road_edge_and_a_sign_behind_it():
    c, sec = road()
    p = stub_closures.place_tracks([side(300.0, 90.0)], c, sec, FRAME, flat_top)
    (rec,) = p.records
    assert rec["level"] == "limited" and rec["origin_m"] == 0.0
    tape, sign = rec["elements"]["tape"], rec["elements"]["sign"]
    assert (tape["d_m"], sign["d_m"]) == (closures.TAPE_M, closures.OBSTACLE_M)
    # The tape spans the track and a metre of ground either side.
    assert tape["width_m"] == pytest.approx(3.7 + 2 * stub_closures.VERGE_SPAN_M, abs=0.05)
    assert p.meshes and all(m.name.startswith(stub_closures.TRACK_PREFIX) for m in p.meshes)
    assert not any(m.name.startswith("CLOSURE_") for m in p.meshes)  # the validator's stub closures are apart
    assert p.stats["tracks"] == 1 and closures.TEXTURE in p.textures
    # Everything stands across the track, beside the road and clear of it: from 3.5 m past the edge, within the
    # track's width and its tape's stakes.
    xy = xy_of(p.meshes)
    assert xy[:, 1].min() >= HALF + stub_closures.TAPE_CLEAR_M - 0.6
    assert np.abs(xy[:, 0] - 300.0).max() <= 3.7 / 2 + stub_closures.VERGE_SPAN_M + 1.0
    lo = min(float(np.asarray(m.positions)[:, 1].min()) for m in p.meshes)
    assert lo == pytest.approx(GROUND, abs=0.5)


def test_a_skewed_track_s_tape_moves_in_to_keep_off_the_road():
    c, sec = road()
    p = stub_closures.place_tracks([side(300.0, -25.0)], c, sec, FRAME, flat_top)
    (rec,) = p.records
    assert rec["origin_m"] > 0.0
    road_poly = shapely.box(0.0, -HALF, 1200.0, HALF)
    pts = shapely.points(xy_of(p.meshes))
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
