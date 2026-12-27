"""Fences made up between neighbouring houses and behind them (`core.yard_fences`)."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import config
from mapcreator.core import mapped_fences as mf
from mapcreator.core import yard_fences
from mapcreator.core.scene import LocalFrame
from mapcreator.core.streets import DRIVEWAY, ROAD, Street
from mapcreator.pipeline import mesh_stage, section_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.regions import TASMANIA, australia

N = 801
S = np.arange(N, dtype=float)
XY, HEADING, HALF = np.column_stack([S, np.zeros(N)]), np.zeros(N), np.full(N, 3.5)


def houses(gap=4.0, width=15.0, front=12.0, deep=12.0, x0=30.0, count=30, sides=(1,), turn=0.0):
    out = []
    for y in sides:
        for k in range(count):
            x = x0 + k * (width + gap)
            home = shapely.box(x, min(y * front, y * (front + deep)), x + width, max(y * front, y * (front + deep)))
            out.append(shapely.affinity.rotate(home, turn) if turn else home)
    return out


def plan(buildings, **kw):
    return yard_fences.plan(S, XY, HEADING, HALF, HALF, buildings, **kw)


def split(lines):
    """Those down the gaps, and those along the backs."""
    run = [np.abs(np.subtract(f.coords[-1], f.coords[0])) for f in lines]
    return [f for f, d in zip(lines, run) if d[1] > d[0]], [f for f, d in zip(lines, run) if d[0] >= d[1]]


@pytest.mark.parametrize("sides", [(1,), (-1,)])
def test_one_stands_in_the_middle_of_nearly_every_gap_and_runs_back_to_the_back_fence(sides):
    built = houses(sides=sides) + houses(front=54.0, sides=sides)  # and a row behind, its backs 30 m from these
    lines, stats = plan(built)
    assert stats["gaps"] == 29 and stats["mapped"] == 0 and 25 <= stats["made_up"] <= 29
    down, across = split(lines)
    assert len(down) == stats["made_up"]
    for f in down:
        (x, y), (x1, y1) = f.coords[0], f.coords[-1]
        assert x == pytest.approx(x1) and (x - 47) % 19 == pytest.approx(0, abs=1e-6)  # between the walls at 45 and 49
        assert abs(y) == pytest.approx(12.0) and abs(y1) == pytest.approx(24 + 30 / 2)
    assert across and not any(f.intersects(b) for f in lines for b in built)
    # The back fence joins up along the row.
    assert shapely.line_merge(shapely.union_all(across)).length == pytest.approx(shapely.union_all(across).length)


def test_with_nothing_behind_the_back_fence_is_a_usual_distance_back():
    down, _ = split(plan(houses())[0])
    assert {round(abs(f.coords[-1][1]), 1) for f in down} == {24.0 + yard_fences.BACK_M}


def test_a_back_fence_on_the_street_behind_keeps_clear_of_it():
    street = Street(shapely.LineString([(0, 50), (800, 50)]), 7.0, ROAD)
    down, _ = split(plan(houses(), ways=[street])[0])
    assert {round(f.coords[-1][1], 1) for f in down} == {50.0 - yard_fences.STREET_M}


@pytest.mark.parametrize("change", [
    dict(gap=0.3),  # against each other
    dict(gap=20.0),  # a lot between them, or a street
    dict(front=6.0),  # shops on the footpath
    dict(front=45.0),
    dict(width=6.0),  # a terrace
    dict(width=40.0, deep=30.0, count=15),  # a school
])
def test_other_buildings_get_none(change):
    lines, stats = plan(houses(**change))
    assert lines == [] and stats["gaps"] == 0


def test_it_follows_the_houses_where_they_stand_askew():
    down, _ = split(plan(houses(turn=12.0, gap=6.0))[0])
    assert down
    for f in down:
        d = np.subtract(f.coords[-1], f.coords[0])
        assert np.degrees(np.arctan2(-d[0], d[1])) == pytest.approx(12.0, abs=0.5)


def test_a_mapped_fence_is_kept_and_a_street_with_most_of_its_own_gets_no_more():
    built = houses()
    own = [shapely.LineString([(47.5 + 19 * k, 8), (47.5 + 19 * k, 36)]) for k in range(29)]
    lines, stats = plan(built, fences=own[:10])
    assert stats["mapped"] == 10 and lines
    assert not any(f.distance(o) < 1.0 for f in split(lines)[0] for o in own[:10])
    assert plan(built, fences=own[:22]) == ([], {"gaps": 29, "mapped": 22, "made_up": 0})


def test_it_keeps_clear_of_a_driveway_down_the_gap():
    built = houses(gap=6.0)
    drives = [shapely.box(45 + 21 * k, 4, 45 + 21 * k + 3.6, 17) for k in range(29)]
    lines, _ = plan(built, drives=drives)
    down, _ = split(lines)
    assert down and all(f.distance(d) > 1.0 for f in down for d in drives)
    # One that fills the gap leaves no room.
    assert plan(built, drives=[shapely.box(45 + 21 * k, 4, 51 + 21 * k, 17) for k in range(29)])[1]["gaps"] == 0
    mapped = [Street(shapely.LineString([(46.8 + 21 * k, 3), (46.8 + 21 * k, 30)]), 3.0, DRIVEWAY) for k in range(29)]
    down, _ = split(plan(built, ways=mapped)[0])
    assert down and all(f.distance(w.line) > yard_fences.DRIVE_M for f in down for w in mapped)


def test_none_crosses_a_sports_ground_or_a_car_park():
    court = shapely.box(200, 30, 260, 60)
    lines, _ = plan(houses(), grounds=[court])
    down, _ = split(lines)
    assert not any(f.intersects(court.buffer(-0.3)) for f in lines)
    assert [round(f.coords[-1][1], 1) for f in down if 210 < f.coords[0][0] < 250] == [30.0, 30.0]
    assert {round(f.coords[-1][1], 1) for f in down if f.coords[0][0] > 300} == {36.0}


def test_a_house_on_a_corner_has_one_beside_its_neighbour_but_not_across_the_side_street():
    built = houses(count=2)  # 30-45 and 49-64
    side = Street(shapely.LineString([(22, 3), (22, 100)]), 7.0, ROAD)
    assert plan(built, ways=[side])[1]["gaps"] == 1
    both = [side, Street(shapely.LineString([(72, 3), (72, 100)]), 7.0, ROAD)]
    assert plan(built, ways=both)[1]["gaps"] == 0


def test_it_s_the_same_whichever_way_the_route_runs():
    built = houses(sides=(1, -1))
    one = plan(built)[0]
    other = yard_fences.plan(S, XY[::-1], HEADING + np.pi, HALF, HALF, built)[0]
    assert len(one) == len(other)
    a, b = shapely.union_all(one), shapely.union_all(other)
    assert a.hausdorff_distance(b) < 0.01


# -- the stages --------------------------------------------------------------------------------------------------------

FLAT = dict(epsg=28355, key="t", yard_fences=True)


def test_the_section_stage_writes_them_and_the_mesh_stage_builds_them(tmp_path):
    work = WorkDir(tmp_path)
    c = {"s": S, "xy": XY, "heading": HEADING}
    region = SimpleNamespace(**FLAT, buildings=lambda bbox, settings: houses())
    stats = section_stage._yard_fences(work, config.load(), region, c, HALF, HALF)
    lines = section_stage.yard_fences(work)
    assert stats["made_up"] > 20 and len(lines) > stats["made_up"]

    flat = shapely.box(-100, -200, 900, 200)
    frame = LocalFrame(0.0, 0.0, 0.0)
    placed, count = mf.placed([mf.made_up(f, "vic") for f in lines], c, {"half_left": HALF, "half_right": HALF},
                              {side: np.full(N, 2.0) for side in "LR"})
    assert count["mapped"] == 0 and {f.look for f in placed} == {mf.SHEET, mf.TIMBER} and all(f.made_up for f in placed)
    built = mf.build(placed, frame, lambda e, n: np.where(shapely.contains_xy(flat, e, n), 0.0, np.nan))
    assert built.meshes and built.stats["made_up_m"] == built.stats["built_m"] > 500
    assert built.lines == []  # not the map's, so not published as the map's

    # A stale file goes.
    off = SimpleNamespace(**(FLAT | {"yard_fences": False}))
    assert section_stage._yard_fences(work, config.load(), off, c, HALF, HALF) is None
    assert section_stage.yard_fences(work) == []


def test_what_cant_be_read_costs_the_fences_not_the_road(tmp_path):
    def down(bbox, settings):
        raise OSError("down")

    region = SimpleNamespace(**FLAT, buildings=down)
    c = {"s": S, "xy": XY, "heading": HEADING}
    assert section_stage._yard_fences(WorkDir(tmp_path), config.load(), region, c, HALF, HALF) is None
    region = SimpleNamespace(**FLAT, buildings=lambda bbox, settings: houses(), streets=down, fences=down)
    assert section_stage._yard_fences(WorkDir(tmp_path), config.load(), region, c, HALF, HALF)["made_up"] > 20


def test_they_re_made_up_in_every_state():
    assert australia(55).yard_fences and TASMANIA.yard_fences


def test_the_mesh_stage_takes_them_without_any_mapped():
    region = SimpleNamespace(buildings=None, fences=None)
    c, sec = {"s": S, "xy": XY, "heading": HEADING}, {"half_left": HALF, "half_right": HALF}
    built, wires = mesh_stage._mapped_fences(region, None, c, sec, None, LocalFrame(0.0, 0.0, 0.0), "vic", [], zones=[],
                                             blocked=np.zeros(N, bool), yards=[shapely.LineString([(50, 12), (50, 30)])])
    assert built.stats["mapped"] == 0 and wires == []
