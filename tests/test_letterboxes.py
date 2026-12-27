"""Letterboxes at the front of houses along a kerbed street and at farms' driveways (`core.letterboxes`)."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import config
from mapcreator.core import kerbs as kc
from mapcreator.core import letterboxes as lb
from mapcreator.core.scene import LocalFrame
from mapcreator.core.streets import DRIVEWAY, ROAD, Street
from mapcreator.pipeline import route_stage, section_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.regions import TASMANIA, australia

N = 801
S = np.arange(N, dtype=float)
XY, HEADING, HALF = np.column_stack([S, np.zeros(N)]), np.zeros(N), np.full(N, 3.5)
PATH_M = 4.4
BOUND = 3.5 + kc.CHANNEL_M + PATH_M  # the back of the footpath, from the road's middle


def kerbs(on=1.0):
    each = {side: np.full(N, v) for side, v in (("L", on), ("R", on))}
    return kc.Kerbs(each, {side: np.full(N, PATH_M) for side in "LR"}, {side: np.full(N, 1.2) for side in "LR"},
                    {side: np.ones(N, bool) for side in "LR"})


def houses(front=16.0, count=30, sides=(1,)):
    return [shapely.box(30 + 19 * k, min(y * front, y * (front + 12)), 45 + 19 * k, max(y * front, y * (front + 12)))
            for y in sides for k in range(count)]


def plan(buildings, kerb="town", **kw):
    return lb.plan(S, XY, HEADING, HALF, HALF, kerbs() if kerb == "town" else kerb, buildings, **kw)


def farm(x=300.0, kind="driveway", side="left", k=0):
    y = 30.0 if side == "left" else -30.0
    return {"id": k, "kind": kind, "side": side, "xy": [x, 0.0], "at_m": x, "width_m": 3.5, "line": [[x, 0.0], [x, y]]}


def test_nearly_every_house_has_one_just_inside_its_front_boundary_facing_the_road():
    built = houses(sides=(1, -1))
    boxes, stats = plan(built)
    assert stats == {"town": len(boxes), "country": 0} and 52 <= len(boxes) <= 60
    for b in boxes:
        assert abs(b.xy[1]) == pytest.approx(BOUND + lb.INSIDE_M) and b.faces == pytest.approx([0.0, -np.sign(b.xy[1])])
        assert b.look in (lb.PILLAR, lb.POST)
    assert {b.look for b in boxes} == {lb.PILLAR, lb.POST}
    assert [b.record() for b in plan(built)[0]] == [b.record() for b in boxes]
    assert lb.from_record(boxes[0].record()).record() == boxes[0].record()


def test_it_stands_beside_the_houses_own_driveway_on_the_side_of_the_front_door():
    home = houses(count=1)  # from 30 to 45
    made = shapely.box(31.4, 4.0, 34.6, 16.2)
    other = shapely.box(48.0, 4.0, 51.0, 30.0)  # the next house's, past the end of this one
    (b,), _ = plan(home, drives=[made, other])
    assert b.xy[0] == pytest.approx(34.6 + lb.BESIDE_M)
    mapped = [Street(shapely.LineString([(43.0, 0.0), (43.0, 16.0)]), 3.0, DRIVEWAY)]
    (b,), _ = plan(home, ways=mapped)
    assert b.xy[0] == pytest.approx(41.5 - lb.BESIDE_M)


@pytest.mark.parametrize("home,more", [
    (houses(front=BOUND + 0.8, count=1), {}),  # a terrace has a slot in its door
    (houses(count=1), {"kerb": None}),
    (houses(count=1), {"ways": [Street(shapely.LineString([(52.0, -50.0), (52.0, 100.0)]), 6.0, ROAD)]}),  # on a corner
    (houses(count=1), {"blocked": np.ones(N, bool)}),
])
def test_where_a_house_has_none(home, more):
    assert plan(houses(count=1))[0] and not plan(home, **more)[0]


@pytest.mark.parametrize("side,sign", [("left", 1.0), ("right", -1.0)])
def test_a_farms_stands_beside_its_driveway_off_the_edge_of_an_unkerbed_road(side, sign):
    drives = [farm(50.0 + 20.0 * k, side=side, k=k) for k in range(35)]
    boxes, stats = plan([], kerb=None, country=drives)
    assert 20 <= stats["country"] == len(boxes) < 35  # not everyone's
    for b in boxes:
        assert sign * b.xy[1] == pytest.approx(3.5 + lb.ROADSIDE_M, abs=0.3) and b.faces == pytest.approx([0.0, -sign])
        assert min(abs(abs(b.xy[0] - d["at_m"]) - 1.75 - lb.BESIDE_M) for d in drives) < 1e-6
        assert b.look in (lb.DRUM, lb.BIG)
    assert not plan([], kerb=None, country=[{**d, "kind": "track"} for d in drives])[0]
    assert not plan([], country=drives)[0]  # kerbed: the houses' own rule
    assert not plan([], kerb=None, country=drives, blocked=np.ones(N, bool))[0]


@pytest.mark.parametrize("look,low,high", [(lb.PILLAR, 1.1, 1.25), (lb.POST, 1.05, 1.2), (lb.DRUM, 1.2, 1.35), (lb.BIG, 1.2, 1.35)])
def test_each_stands_on_the_ground_with_its_slot_at_australia_posts_height(look, low, high):
    box = lb.Box(np.array([500.0, 10.0]), np.array([0.0, -1.0]), look, lb.PAINTS[0], 500.0)
    pieces = lb.pieces(box, 20.0)
    pos, nrm = np.concatenate([p[0] for p in pieces]), np.concatenate([p[1] for p in pieces])
    assert 20.0 + low < pos[:, 2].max() < 20.0 + high and pos[:, 2].min() == pytest.approx(20.0 - lb.SINK_M)
    assert np.hypot(*nrm.T[:2]).max() == pytest.approx(1.0) and np.linalg.norm(nrm, axis=1) == pytest.approx(1.0)
    k = lb.CELLS.index("slot")
    uv = np.concatenate([p[2] for p in pieces])
    slot = (uv[:, 0] * len(lb.CELLS) >= k) & (uv[:, 0] * len(lb.CELLS) <= k + 1)
    assert slot.any() and pos[slot][:, 1].max() < 10.0  # on the front, towards the road
    # The slot is a quarter of the way down the front.
    top, bottom = pos[slot][:, 2].max(), pos[slot][:, 2].min()
    assert 20.9 <= top - 0.25 * (top - bottom) <= 21.2


def test_they_are_one_small_mesh_a_stretch_and_none_stands_where_there_is_no_ground():
    boxes, _ = plan(houses())
    built = lb.build(boxes, LocalFrame(0.0, 0.0, 0.0), lambda e, n: np.where(np.asarray(e) < 500, 20.0, np.nan))
    assert [m.name for m in built.meshes] == ["LETTERBOX_000_0", "LETTERBOX_001_0"]
    assert built.stats["built"] == sum(b.xy[0] < 500 for b in boxes) and built.stats["triangles"] < 40 * len(boxes)
    assert set(built.materials) == set(built.textures) == {"letterbox"}
    assert not lb.build([], LocalFrame(0.0, 0.0, 0.0), None).meshes


def test_none_stands_in_a_car_park_or_a_side_street():
    boxes, _ = plan(houses())
    park = shapely.box(100.0, 5.0, 200.0, 20.0)
    kept = lb.off(boxes, park)
    assert [b.xy[0] for b in kept] == [b.xy[0] for b in boxes if not 100.0 < b.xy[0] < 200.0] and len(kept) < len(boxes)
    assert lb.off(boxes, None) == lb.off(boxes, shapely.Polygon()) == boxes and lb.off([], park) == []


# -- the stages --------------------------------------------------------------------------------------------------------

JOB = SimpleNamespace(junctions=route_stage.Junctions.CLOSED)
C = {"s": S, "xy": XY, "heading": HEADING}


def test_the_section_stage_writes_them_and_removes_a_stale_file(tmp_path):
    work = WorkDir(tmp_path)
    work.write_json(route_stage.STAGE, route_stage.DRIVEWAYS, {"driveways": [farm(100.0 * k, k=k) for k in range(1, 8)]})
    region = SimpleNamespace(epsg=28355, letterboxes=True)
    stats = section_stage._letterboxes(work, JOB, config.load(), region, C, HALF, HALF, None, [], [])
    boxes = section_stage.letterboxes(work)
    assert stats == {"town": 0, "country": len(boxes)} and len(boxes) >= 3
    off = SimpleNamespace(epsg=28355, letterboxes=False)
    assert section_stage._letterboxes(work, JOB, config.load(), off, C, HALF, HALF, None, [], []) is None
    assert section_stage.letterboxes(work) == []


def test_what_cant_be_read_costs_the_letterboxes_not_the_road(tmp_path):
    def down(bbox, settings):
        raise OSError("down")

    region = SimpleNamespace(epsg=28355, letterboxes=True, buildings=down, streets=down)
    kerbed = kerbs()
    assert section_stage._letterboxes(WorkDir(tmp_path), JOB, config.load(), region, C, HALF, HALF, kerbed, [], []) == {
        "town": 0, "country": 0}


def test_every_state_has_them():
    assert australia(55).letterboxes and TASMANIA.letterboxes
