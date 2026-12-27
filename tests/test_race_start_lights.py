"""The start lights (`core.race.start_lights`)."""

import types

import numpy as np
import pytest
import shapely

from mapcreator.core import race
from mapcreator.core.race import start_lights
from mapcreator.core.scene import LocalFrame

FORWARD, REVERSE = types.SimpleNamespace(reverse=False), types.SimpleNamespace(reverse=True)


def context(half=5.0, tarmac=None, zones=None, height=100.0, lap=600.0):
    """A lap on level ground: a straight road east along n = 0, its start line at 300 m, and back well to the south."""
    out = np.arange(0.0, lap + 1)
    down = np.arange(1.0, 200.0)
    xy = np.concatenate([np.column_stack([out, out * 0]), np.column_stack([down * 0 + lap, -down]),
                         np.column_stack([out[::-1], out * 0 - 200]), np.column_stack([down * 0, down - 200]), [[0, 0]]])
    s = np.arange(len(xy), dtype=float)
    flat = np.zeros(len(s))
    return race.Context(
        s, xy, flat + height, flat, flat, flat + half, flat + half, flat, flat,
        LocalFrame(0, 0, 0), lambda e, n: np.full(np.shape(e), height), 300.0,
        tarmac if tarmac is not None else shapely.box(0, -half, lap, half), zones=zones or {})


def venue(**facts):
    return race.Venue(1, "Made up", [], [], [], [], facts)


def built(ctx, lay=FORWARD, **facts):
    ctx.records["start_lights"] = start_lights.plan(venue(**facts), ctx)
    return ctx.records["start_lights"], start_lights.layout(ctx, lay)


def lamps(out):
    return {m.name: m for m in out.meshes if m.name.startswith("KS_START_LIGHT_")}


@pytest.mark.parametrize(("lay", "x", "facing"), [(FORWARD, 325.0, -1.0), (REVERSE, 275.0, 1.0)])
def test_a_gantry_stands_past_the_line_and_faces_the_grid(lay, x, facing):
    records, out = built(context(), lay)
    assert [r["kind"] for r in records] == ["gantry", "gantry"] and all(r["estimated"] for r in records)
    found = lamps(out)
    assert sorted(found) == [f"KS_START_LIGHT_{k}" for k in range(5)]
    for m in found.values():
        assert np.allclose(m.normals, [facing, 0, 0])
        assert np.abs(m.positions[:, 0] - x).max() < 1.0
        tri = m.positions[m.triangles[0]]
        assert np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ m.normals[0] > 0
    # From the driver's left to the right.
    across = [found[f"KS_START_LIGHT_{k}"].positions[:, 2].mean() * -facing for k in range(5)]
    assert across == sorted(across)


def test_a_hillclimb_has_none():
    ctx = context()
    ctx.xy = ctx.xy[:601]
    assert start_lights.plan(venue(), ctx) == []


def test_nothing_hangs_lower_than_the_rule_over_the_road():
    _, out = built(context())
    for m in out.meshes:
        over = np.abs(m.positions[:, 2]) < 5.0
        assert not over.any() or m.positions[over, 1].min() >= 104.5


def test_every_lamp_has_a_material_of_its_own():
    _, out = built(context())
    used = [m.material for m in lamps(out).values()]
    assert len(set(used)) == 5
    assert {m.material for m in out.meshes} <= set(out.materials)
    assert {m.texture for m in out.materials.values()} <= set(out.textures)


def test_posts_keep_off_the_pit_lane_and_other_items():
    pits = shapely.box(0, 5, 600, 12)
    ctx = context(tarmac=shapely.box(0, -5, 600, 12), zones={"barriers": shapely.box(0, -8, 600, -6)})
    records, out = built(ctx)
    taken = shapely.union_all([ctx.tarmac, pits, *ctx.zones.values()])
    for at in records[0]["posts"]:
        assert taken.distance(shapely.Point(at)) >= start_lights.POST_CLEAR_M
    assert any(m.name.startswith("1WALL_STARTLIGHT") for m in out.meshes)


def test_with_room_on_one_side_it_is_a_mast():
    records, out = built(context(tarmac=shapely.box(0, -5, 600, 60)))
    assert records[0]["kind"] == "mast" and records[0]["posts"][0][1] < -5
    assert len(lamps(out)) == 5
    # Its head hangs over the road.
    assert np.abs(lamps(out)["KS_START_LIGHT_2"].positions[:, 2]).min() < 5.0


def test_with_no_room_there_are_none():
    records, out = built(context(tarmac=shapely.box(0, -60, 600, 60)))
    assert records == [] and out.meshes == [] and out.data == {}


def test_a_measured_mast_stays_where_it_is_and_only_forward():
    fact = {"xy": [328.8, 7.0], "arm_m": 1.7, "source": "made up", "estimated": False}
    records, out = built(context(), start_lights=fact)
    assert records[0]["posts"] == [[328.8, 7.0]] and not records[0]["estimated"]
    assert records[0]["after_line_m"] == pytest.approx(28.8)
    assert records[1]["kind"] == "gantry"
    # One red lamp to be seen: the others are shut inside the head.
    head = next(m for m in out.meshes if m.name.startswith("STARTLIGHT_HEADS"))
    for name, m in lamps(out).items():
        assert (m.positions[:, 0].min() < head.positions[:, 0].min()) == (name == "KS_START_LIGHT_2")


def test_the_data_file():
    _, out = built(context())
    text = out.data["startinglights.ini"]
    assert text.startswith("[SETTINGS]\r\nEMISSIVE=155,0,0,255\r\n") and text.isascii()
