"""Trackside replay cameras (`core.race.cameras`)."""

import configparser
import types

import numpy as np
import pytest
import shapely

from mapcreator.core import race
from mapcreator.core.race import cameras
from mapcreator.core.scene import LocalFrame

R = 200.0
LAP = 2 * np.pi * R
FORWARD, REVERSE = (types.SimpleNamespace(key=k, reverse=r) for k, r in (("main", False), ("main_rev", True)))


def context(ground=None, corners=()):
    """A round track driven anticlockwise, its start line a quarter of the way round."""
    s = np.linspace(0, LAP, 1257)
    a = s / R
    flat = np.zeros(len(s))
    xy = R * np.column_stack([np.cos(a), np.sin(a)])
    ring = shapely.Point(0, 0).buffer(R + 5, 128) - shapely.Point(0, 0).buffer(R - 5, 128)
    return race.Context(s, xy, flat, a + np.pi / 2, flat + 1 / R, flat + 5, flat + 5, flat, flat, LocalFrame(0, 0, 0),
                        ground or (lambda e, n: np.zeros(np.shape(e))), LAP / 4, ring, corners=list(corners))


def venue(buildings=()):
    return race.Venue(1, "Made up", [], [], [], list(buildings), {})


def with_line(ctx, reverse=False, lead=0.0):
    """`ctx` with an AI line from the start line round, or from `lead` metres before it, as one layout drives it."""
    n = 400
    u = np.arange(n) * LAP / n
    a = np.pi / 2 + (lead - u if reverse else u - lead) / R
    pos = np.column_stack([R * np.cos(a), np.zeros(n), -R * np.sin(a)])
    ctx.line = types.SimpleNamespace(pos=pos, length=u, lap=LAP)
    return ctx


def read(text):
    ini = configparser.ConfigParser()
    ini.optionxform = str
    ini.read_string(text)
    return ini


def vector(text):
    return np.array([float(v) for v in text.split(",")])


@pytest.mark.parametrize("lead", [0.0, 160.0])  # an AI line that begins before the start line (`ai_line.lap_lead`)
@pytest.mark.parametrize("lay", [FORWARD, REVERSE])
def test_the_stretches_run_end_to_end_round_the_lap(lay, lead):
    ctx = with_line(context(), lay.reverse, lead)
    ctx.records["cameras"] = cameras.plan(venue(), ctx)
    ini = read(cameras.layout(ctx, lay).data["cameras.ini"])
    n = int(ini["HEADER"]["CAMERA_COUNT"])
    assert ini["HEADER"]["VERSION"] == "3" and ini.sections() == ["HEADER", *(f"CAMERA_{k}" for k in range(n))]
    views = [ini[f"CAMERA_{k}"] for k in range(n)]
    assert float(views[0]["IN_POINT"]) == 0.0 and float(views[-1]["OUT_POINT"]) == 1.0
    for v, after in zip(views, views[1:]):
        assert v["OUT_POINT"] == after["IN_POINT"]
    assert views[0]["POSITION"] == views[-1]["POSITION"]  # the one over the start line
    for v in views:
        a, b = float(v["IN_POINT"]), float(v["OUT_POINT"])
        assert 0 < (b - a) * LAP <= cameras.MAX_GAP_M + cameras.AFTER_M
        # It stands by the road it shows, and looks at it.
        angle = np.pi / 2 + (-1 if lay.reverse else 1) * ((a + b) / 2 * LAP - lead) / R
        middle = np.array([R * np.cos(angle), 0.0, -R * np.sin(angle)])
        look = middle - vector(v["POSITION"])
        assert np.linalg.norm(look) < cameras.MAX_GAP_M
        assert vector(v["FORWARD"]) @ look / np.linalg.norm(look) > (0.99 if not lead else 0.8)  # a stretch cut in two
        assert abs(vector(v["FORWARD"]) @ vector(v["UP"])) < 1e-3
        assert float(v["MIN_FOV"]) < float(v["MAX_FOV"])


def test_cameras_keep_off_the_tarmac():
    ctx = context()
    for r in cameras.plan(venue(), ctx):
        assert ctx.tarmac.distance(shapely.Point(r["at"][:2])) >= cameras.TARMAC_CLEAR_M
        assert r["at"][2] in cameras.UP_M and r["estimated"]


def test_a_corner_gets_a_camera():
    corner = race.Corner(1, 480.0, 500.0, 520.0, "L", 50.0, 90.0)
    ctx = context(corners=[corner])
    found = [ctx.station(*r["at"][:2])[0] for r in cameras.plan(venue(), ctx)]
    assert min(abs(d - 500.0) for d in found) <= max(cameras.ALONG_M) + 1


def test_a_bank_in_the_way_hides_the_cars():
    ctx = context(ground=lambda e, n: np.where((e > 10) & (e < 20), 8.0, 0.0))
    cars = np.array([[40.0, 0.0, 0.8], [5.0, 0.0, 0.8]])
    assert cameras._seen(ctx, np.array([0.0, 0.0, 3.0]), cars, None) == 0.5
    assert cameras._seen(ctx, np.array([0.0, 0.0, 30.0]), cars, None) == 1.0
    # Ground that isn't known hides nothing.
    ctx = context(ground=lambda e, n: np.full(np.shape(e), np.nan))
    assert cameras._seen(ctx, np.array([0.0, 0.0, 3.0]), cars, None) == 1.0


def test_no_camera_stands_in_a_building_or_behind_one():
    hut = {"id": "w1", "tags": {}, "xy": [[206, -400], [260, -400], [260, 400], [206, 400]]}
    ctx = context()
    records = cameras.plan(venue([hut]), ctx)
    inside = shapely.Polygon(hut["xy"])
    assert records and not any(inside.contains(shapely.Point(r["at"][:2])) for r in records)
    assert min(r["seen"] for r in records) > 0.9


def test_a_hillclimb_is_left_to_any_road_s_cameras():
    ctx = context()
    half = len(ctx.s) // 2
    ctx.s, ctx.xy = ctx.s[:half], ctx.xy[:half]
    assert cameras.plan(venue(), ctx) == []
