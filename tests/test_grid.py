"""Grid spots, for AI opponents and an online server's players: pairs behind the start where the road is wide enough, single
file where not, and more of them on a road with room to move its start gate further in."""

import json

import numpy as np
import pytest

from mapcreator.core import kn5, layout, online, package, stage_boards, validate
from mapcreator.core.layout import RoadModel, grid, logic_dummies
from mapcreator.core.scene import LocalFrame


SHORT_M = layout.GRID_LONG_ROAD_M - 50  # a road too short to move its start gate


def straight(half: float, length: float = SHORT_M, crown: float = 0.03) -> RoadModel:
    s = np.arange(0.0, length)
    flat = np.zeros(s.size)
    return RoadModel.from_arrays(s, np.column_stack([s, flat]), np.full(s.size, 100.0), flat, flat, flat,
                                 np.full(s.size, half), np.full(s.size, half), np.full(s.size, crown),
                                 np.full(s.size, crown), False)


def test_a_short_wide_road_gets_eight_spots_in_pairs_behind_spot_zero():
    spots = grid(straight(3.2))
    front = layout.GATE_FROM_END_M - layout.SPAWN_BEFORE_GATE_M
    assert len(spots) == layout.GRID_MAX
    assert spots[0] == (front, 0.0)  # where M3 checked the spawn
    assert spots[1:3] == [(front - 8, 2.0), (front - 8, -2.0)]
    assert all(d >= layout.GRID_CLEAR_OF_START_M for d, _ in spots)


def test_a_short_narrow_road_gets_single_file_and_fewer_spots():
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


def _wheels(road: RoadModel) -> list[float]:
    """How far over the road the lowest wheel of each car on the grid is, on a road drawn as two flat sides."""
    frame = LocalFrame(0.0, 0.0, 0.0)
    edges = [np.array([frame.to_ac(e, side * 6.0, z - slope * 6.0 * abs(side)) for e, z, slope in zip(road.e, road.z, slopes)])
             for side, slopes in ((1, road.slope_left), (0, road.slope_left), (-1, road.slope_right))]
    pos = np.concatenate(edges)
    n = len(road.e)
    k = np.arange(n - 1)
    tri = np.concatenate([np.stack([k + a, k + b, k + 1 + a], 1) for a, b in ((0, n), (n, 2 * n))]
                         + [np.stack([k + 1 + a, k + b, k + 1 + b], 1) for a, b in ((0, n), (n, 2 * n))])
    built = validate.RoadSurface([{"class": 2, "name": "1ROAD_0", "vertices": {"pos": pos}, "indices": tri.ravel()}])
    return [validate.wheel_height(built, kn5.dummy_matrix(d.position, d.forward, d.up))
            for d in logic_dummies(road, frame) if d.name.startswith("AC_START_")]


def test_no_car_on_a_steep_bank_or_hill_starts_with_a_wheel_under_the_road():
    # Bristol Motor Speedway, 30 Dec 2026: a level car on 25 degrees of bank had one side 15 cm under it.
    flat = straight(6.0)
    assert min(_wheels(flat)) > 0.25
    assert logic_dummies(flat, LocalFrame(0.0, 0.0, 0.0))[4].position[1] < 100.0 + layout.SPAWN_HEIGHT_M  # as ever
    bank = np.tan(np.radians(25))
    banked = straight(6.0)
    banked.slope_left, banked.slope_right = np.full(banked.d.size, bank), np.full(banked.d.size, -bank)
    assert min(_wheels(banked)) == pytest.approx(layout.SPAWN_WHEEL_CLEAR_M, abs=0.01)
    hill = straight(6.0)
    hill.z = 100.0 + 0.3 * hill.d
    assert min(_wheels(hill)) == pytest.approx(layout.SPAWN_WHEEL_CLEAR_M, abs=0.02)


def test_a_wheel_under_the_road_is_found():
    # The same bank with the car only as high over the road under its middle as on a flat one.
    bank = np.tan(np.radians(25))
    pos = np.array([[x, 100.0 + bank * z, z] for x in (-20.0, 20.0) for z in (-6.0, 6.0)])
    road = validate.RoadSurface([{"class": 2, "name": "1ROAD_0", "vertices": {"pos": pos},
                                  "indices": np.array([0, 1, 2, 1, 3, 2])}])
    m = kn5.dummy_matrix([0.0, 100.0 + layout.SPAWN_HEIGHT_M, 0.0], [1.0, 0.0, 0.0])
    assert validate.wheel_height(road, m) == pytest.approx(0.3 - bank * layout.SPAWN_WHEEL_ACROSS_M, abs=0.001)
    assert validate.wheel_height(road, m) < validate.SPAWN_WHEEL_HEIGHT[0]


def test_no_spawn_stands_on_a_road_mesh_vertex():
    # The mesh has a row every metre along and a vertex on the crown: Lyell Highway forward's pole, on that vertex
    # on a bridge, fell through the deck at every start (15 Dec 2026).
    for _, d, offset in [spot for half in (3.2, 2.5) for length in (SHORT_M, 5000.0)
                         for spot in layout.spawn_spots(straight(half, length))]:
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
    c = {"s": s, "xy": np.column_stack([s, flat]), "heading": flat, "curvature": flat}
    sec = {"half_left": np.full(s.size, 3.2), "half_right": np.full(s.size, 3.2)}
    job = SimpleNamespace(layouts=SimpleNamespace(value="both"))
    front = layout.GATE_FROM_END_M - layout.SPAWN_BEFORE_GATE_M - layout.GRID_ROW_M  # a pair's row, 2 m off centre
    trees = np.array([[front, 5.0], [front, 5.6], [400 - 1 - front, -5.0], [200.0, 4.0]])
    keep = scenery_stage._clear_of_spawns(trees, np.full(4, 0.2), job, c, sec)
    # 3 m from the left spot: out; 3.6 - 0.2 m: in; the reverse layout's spot near the far end: out; mid-route: in.
    assert keep.tolist() == [False, True, False, True]


def test_a_long_road_s_start_moves_in_until_24_cars_stand_behind_it_two_abreast():
    road = straight(3.2, 3000.0)
    spots = grid(road)
    assert len(spots) == layout.CARS_MAX == 24
    assert spots[0][0] == road.start_m - layout.SPAWN_BEFORE_GATE_M  # as far behind the gate as ever
    assert spots[-1][0] >= layout.GRID_CLEAR_OF_START_M and spots[-1][0] - layout.GRID_ROW_M < layout.GRID_CLEAR_OF_START_M
    assert {off for _, off in spots} == {2.2, -2.2}  # all of each car on the road, and a car's width free down the middle
    assert layout.gate_distances(road)[0] == road.start_m
    assert road.start_m - layout.GATE_FROM_END_M <= layout.GRID_LONG_SHARE * road.length
    wide = grid(straight(6.0, 3000.0))
    assert {off for _, off in wide} == {layout.GRID_WIDE_SIDE_M, -layout.GRID_WIDE_SIDE_M}


@pytest.mark.parametrize("half, length, cars", [(3.2, 600.0, 16), (3.2, 1000.0, 22), (2.0, 600.0, 8), (2.0, 1000.0, 11),
                                                (2.0, 4000.0, 24)])
def test_a_shorter_or_narrower_road_has_as_many_as_its_start_can_move_for(half, length, cars):
    assert len(grid(straight(half, length))) == cars


def test_a_narrow_road_s_line_of_cars_leaves_the_way_out_on_its_right():
    spots = grid(straight(2.0, 4000.0))
    assert {off for _, off in spots} == {1.0}  # left of the middle: Australians park on the left


def test_no_car_of_a_long_grid_stands_on_a_street_corner():
    road = straight(3.2, 3000.0)
    road.curvature = np.where((road.d > 60) & (road.d < 75), 1 / 10, 0.0)
    road.start_m = layout.start_place(road)
    assert min(d for d, _ in grid(road)) > 75 and len(grid(road)) == 24
    road.curvature = np.where(road.d < 160, 1 / 10, 0.0)  # nowhere clear in reach: as before
    road.start_m = layout.start_place(road)
    assert road.start_m == layout.GATE_FROM_END_M and len(grid(road)) == 8


def test_a_place_with_a_post_beside_it_is_left_out_and_the_numbers_close_up():
    road, frame = straight(3.2, 3000.0), LocalFrame(0.0, 0.0, 0.0)
    whole = grid(road)
    post = np.array([whole[4][0], whole[4][1] + 1.5])  # beside the third row's left car: x east, and y north
    assert layout.leave_out_taken(road, frame, lambda at: np.hypot(at[0] - post[0], -at[2] - post[1]) > 3.0) == 1
    assert grid(road) == whole[:4] + whole[5:]
    names = {d.name for d in logic_dummies(road, frame)}
    assert {n for n in names if n.startswith("AC_PIT_")} == {f"AC_PIT_{k}" for k in range(23)}
    assert layout.leave_out_taken(road, frame, lambda at: False) == 23  # never none at all
    short = straight(3.2)
    assert layout.leave_out_taken(short, frame, lambda at: False) == 0 and len(grid(short)) == 8


def ring_road(radius: float, half: float = 3.2) -> RoadModel:
    n = int(2 * np.pi * radius)
    a = 2 * np.pi * np.arange(n + 1) / n
    s = a * radius
    xy = radius * np.column_stack([np.cos(a), np.sin(a)])
    xy[-1] = xy[0]
    flat = np.zeros(n + 1)
    return RoadModel.from_arrays(s, xy, flat, a + np.pi / 2, np.full(n + 1, 1 / radius), flat, np.full(n + 1, half),
                                 np.full(n + 1, half), flat, flat, False)


def test_a_circuit_s_grid_goes_on_behind_its_eighth_car():
    road = ring_road(200.0)
    assert road.closed and road.start_m == layout.GATE_FROM_END_M  # its line stays where it is
    spots = grid(road)
    assert len(spots) == 24 and spots[0][1] == 0.0
    assert [d for d, _ in spots[:8]] == [42.0, 34.0, 34.0, 26.0, 26.0, 18.0, 18.0, 10.0]
    small = grid(ring_road(40.0))  # no further round than a third of the lap
    assert 8 < len(small) < 24 and spots[0][0] - small[-1][0] <= ring_road(40.0).length / 3
    road.curvature = np.where(np.abs(road.d - road.length + 20) < 5, 1 / 10, road.curvature)  # a corner behind the line
    assert 8 <= len(grid(road)) < 24 and min(d for d, _ in grid(road)) > -15


def test_the_ai_line_stays_in_the_middle_until_past_a_long_grid_s_start_gate():
    from mapcreator.core import ai_line

    s = np.arange(0.0, 2001.0)
    k = np.where((s > 130) & (s < 330), 1 / 150, 0.0)
    heading = np.concatenate([[0.0], np.cumsum(k[:-1])])
    xy = np.column_stack([np.concatenate([[0.0], np.cumsum(f(heading[:-1]))]) for f in (np.cos, np.sin)])
    flat, half = np.zeros(s.size), np.full(s.size, 3.5)
    road = RoadModel.from_arrays(s, xy, flat, heading, k, flat, half, half, flat, flat, False)
    assert road.start_m > 100
    line = ai_line.build(road, LocalFrame(0.0, 0.0, 0.0))
    off = np.abs(line.extra[:, 5] - line.extra[:, 6]) / 2  # from the middle: what's left of the road on either side
    assert off[line.station < road.start_m + 5].max() < 0.02 < off[line.station > road.start_m + 40].max()


def test_the_validator_wants_no_number_missing():
    from mapcreator.core import validate

    rep = validate.Report()
    validate.numbering_checks(rep, "main", [f"AC_{kind}_{k}" for kind in ("PIT", "START") for k in range(10)])
    assert rep.ok
    validate.numbering_checks(rep, "main", ["AC_PIT_0", "AC_PIT_1", "AC_PIT_3", "AC_START_0"])
    assert any("AC_PIT_" in f for f in rep.failed)


def test_online_txt_names_the_folders_the_most_cars_and_the_files_a_server_needs():
    two = [online.Host("Hill Road (north)", "forward", 24), online.Host("Hill Road (south)", "reverse", 9)]
    text = online.notes("Hill Road", "hill_road", two)
    assert "Hill Road (north): 24" in text and "Hill Road (south): 9" in text
    assert "TRACK=hill_road\r\n    CONFIG_TRACK=reverse\r\n    MAX_CLIENTS=9\r\n" in text
    assert "content/tracks/hill_road/models_reverse.ini" in text
    assert "content/tracks/hill_road/reverse/data/surfaces.ini" in text and "down the middle" in text
    one = online.notes("Hill Road", "hill_road", [online.Host("Hill Road", "", 24)], off_road=True)
    assert "CONFIG_TRACK=\r\n" in one and "content/tracks/hill_road/data/surfaces.ini" in one and "models" not in one
    assert "down the middle" not in one


def test_a_start_gate_further_in_moves_out_of_a_side_road_s_mouth_and_stays_ahead_of_the_front_row():
    road = straight(3.2, 3000.0)
    usual, spots = road.start_m, grid(road)
    # Back to 5.5 m would be nearer, but it would put the front row less than 4 m behind the line.
    assert layout.gate_distances(road, [(usual - 5.0, usual + 20.0)])[0] == usual + 20.5
    assert grid(road) == spots and usual + 20.5 - max(d for d, _ in spots) >= 4.0


def board(road: RoadModel) -> tuple[float, float]:
    """The finish gate's place, and how far past it the STOP board stands."""
    start, finish = layout.gate_distances(road)
    at = {x.kind: x.d_m for x in stage_boards.plan(road.length, start, finish, (), layout.queue_m(road))}
    return finish, at["stop"] - finish


def test_a_narrow_road_has_room_for_all_its_cars_between_the_finish_and_the_stop_board():
    # Blackfish Road, in game, 27 Dec 2026: fifteen cars filled the 124 m, and the last six of 24 never finished.
    road = straight(2.2, 4075.0)
    finish, room = board(road)
    assert len(grid(road)) == 24 and room == pytest.approx(24 * layout.QUEUE_CAR_M)
    assert road.length - finish == pytest.approx(room + layout.RUNOFF_AFTER_BOARD_M)
    for length in (1000.0, 2000.0, 3000.0):
        road = straight(2.2, length)
        assert board(road)[1] >= len(grid(road)) * layout.QUEUE_CAR_M - 0.5


def test_a_wide_or_a_short_road_s_finish_stays_where_it_was():
    for half, length in ((3.2, 450.0), (3.2, 1200.0), (3.2, 4075.0), (2.2, 450.0)):
        road = straight(half, length)
        assert road.finish == layout.finish_distance(road.length) and layout.queue_m(road) == 0
    assert board(straight(3.2, 4075.0))[1] == pytest.approx(125.0)
