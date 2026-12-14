"""Grid spots for AI opponents: pairs behind the start where the road is wide enough, single file where not."""

import json

import numpy as np
import pytest

from mapcreator.core import layout, package
from mapcreator.core.layout import RoadModel, grid, logic_dummies
from mapcreator.core.scene import LocalFrame


def straight(half: float, length: float = 1000.0, crown: float = 0.03) -> RoadModel:
    s = np.arange(0.0, length)
    flat = np.zeros(s.size)
    return RoadModel.from_arrays(s, np.column_stack([s, flat]), np.full(s.size, 100.0), flat, flat, flat,
                                 np.full(s.size, half), np.full(s.size, half), np.full(s.size, crown),
                                 np.full(s.size, crown), False)


def test_a_wide_road_gets_eight_spots_in_pairs_behind_spot_zero():
    spots = grid(straight(3.2))
    front = layout.GATE_FROM_END_M - layout.SPAWN_BEFORE_GATE_M
    assert len(spots) == layout.GRID_MAX
    assert spots[0] == (front, 0.0)  # where M3 checked the spawn
    assert spots[1:3] == [(front - 8, 2.0), (front - 8, -2.0)]
    assert all(d >= layout.GRID_CLEAR_OF_START_M for d, _ in spots)


def test_a_narrow_road_gets_single_file_and_fewer_spots():
    spots = grid(straight(2.5))
    assert all(off == 0.0 for _, off in spots)
    assert [d for d, _ in spots] == [42.0, 34.0, 26.0, 18.0, 10.0]  # until the road's start is too close


def test_each_spot_gets_a_pit_and_a_start_at_the_crowned_road_height():
    road = straight(3.2, crown=0.03)
    dummies = {d.name: d for d in logic_dummies(road, LocalFrame(0.0, 0.0, 0.0))}
    n = len(grid(road))
    assert sorted(k for k in dummies if k.startswith("AC_PIT_")) == sorted(f"AC_PIT_{k}" for k in range(n))
    for k in range(n):
        assert dummies[f"AC_PIT_{k}"].position == dummies[f"AC_START_{k}"].position
    centre, side = dummies["AC_START_0"].position, dummies["AC_START_1"].position
    nudge = layout.SPAWN_NUDGE_ACROSS_M
    assert centre[1] == pytest.approx(100.0 - 0.03 * nudge + layout.SPAWN_HEIGHT_M)  # just off the crown
    assert side[1] == pytest.approx(100.0 - 0.03 * (2.0 + nudge) + layout.SPAWN_HEIGHT_M)  # 2 m down the crown
    assert side[2] == pytest.approx(-2.0 - nudge)  # left of an eastbound road is north, which is -z in AC


def test_no_spawn_stands_on_a_road_mesh_vertex():
    # The mesh has a row every metre along and a vertex on the crown: Lyell Highway forward's pole, on that vertex
    # on a bridge, fell through the deck at every start (15 Dec 2026).
    for _, d, offset in layout.spawn_spots(straight(3.2)) + layout.spawn_spots(straight(2.5)):
        assert abs(d - round(d)) >= 0.1
        assert abs(offset) >= 0.05


def test_pitboxes_matches_the_spots():
    text = package.ui_track_json(name="x", description="y", tags=[], lat=-42.0, lon=147.0, country="Australia",
                                 city="Tasmania", length_m=1000.0, width_m=(6.4, 6.4), run="point-to-point",
                                 version="t", year=2026, pitboxes=8)
    assert json.loads(text)["pitboxes"] == "8"


def test_spawn_xy_is_where_every_spawn_dummy_stands():
    road = straight(3.2)
    spawns = {d.name: d.position for d in logic_dummies(road, LocalFrame(0.0, 0.0, 0.0))
              if d.name.startswith(("AC_PIT_", "AC_START_", "AC_HOTLAP_"))}
    names = [n for n, _, _ in layout.spawn_spots(road)]
    assert sorted(names) == sorted(spawns)
    xy = layout.spawn_xy(road)
    for name, (e, n) in zip(names, xy):
        x, _, z = spawns[name]
        assert (x, -z) == pytest.approx((e, n))  # AC's x is east and z is -north


def test_trees_too_near_a_spawn_of_either_layout_are_left_out():
    from types import SimpleNamespace

    from mapcreator.pipeline import scenery_stage

    s = np.arange(0.0, 400.0)
    flat = np.zeros(s.size)
    c = {"s": s, "xy": np.column_stack([s, flat]), "heading": flat}
    sec = {"half_left": np.full(s.size, 3.2), "half_right": np.full(s.size, 3.2)}
    job = SimpleNamespace(layouts=SimpleNamespace(value="both"))
    front = layout.GATE_FROM_END_M - layout.SPAWN_BEFORE_GATE_M - layout.GRID_ROW_M  # a pair's row, 2 m off centre
    trees = np.array([[front, 5.0], [front, 5.6], [400 - 1 - front, -5.0], [200.0, 4.0]])
    keep = scenery_stage._clear_of_spawns(trees, np.full(4, 0.2), job, c, sec)
    # 3 m from the left spot: out; 3.6 - 0.2 m: in; the reverse layout's spot near the far end: out; mid-route: in.
    assert keep.tolist() == [False, True, False, True]
