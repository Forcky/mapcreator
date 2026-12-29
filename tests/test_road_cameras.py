"""The replay cameras of ordinary roads (`core.road_cameras`): where they stand, what they see, and the file."""

import configparser
import dataclasses
import tracemalloc

import numpy as np
import pytest

from mapcreator.core import ai_line, road_cameras, treefx
from mapcreator.core.layout import AI_END_SHORT_M, RoadModel, gate_distances
from mapcreator.core.scene import LocalFrame

FRAME = LocalFrame(0.0, 0.0, 0.0)
FLAT = road_cameras.Surroundings(ground=lambda e, n: np.zeros(np.shape(e)))


def road(kappa, reverse=False):
    """A 6 m road on flat ground, a station a metre, with curvature `kappa` at each."""
    kappa = np.asarray(kappa, float)
    s = np.arange(len(kappa), dtype=float)
    hd = np.concatenate([[0.0], np.cumsum(kappa[:-1])])
    xy = np.column_stack([np.concatenate([[0.0], np.cumsum(np.cos(hd[:-1]))]),
                          np.concatenate([[0.0], np.cumsum(np.sin(hd[:-1]))])])
    flat, half = np.zeros(len(s)), np.full(len(s), 3.0)
    return RoadModel.from_arrays(s, xy, flat, hd, kappa, flat, half, half, flat, flat, reverse)


def straight(length=1000):
    return road(np.zeros(length + 1))


def ring(radius=200.0):
    """A round circuit, its last station its first."""
    n = int(round(2 * np.pi * radius))
    a = np.linspace(0.0, 2 * np.pi, n + 1)
    xy = radius * np.column_stack([np.cos(a), np.sin(a)])
    xy[-1] = xy[0]
    flat, half = np.zeros(n + 1), np.full(n + 1, 3.0)
    return RoadModel.from_arrays(a * radius, xy, flat, a + np.pi / 2, flat + 1 / radius, flat, half, half, flat, flat,
                                 False)


def shoot(r, near=FLAT):
    """The cameras of `r`, and its AI line."""
    gates = gate_distances(r)
    line = ai_line.build(r, FRAME, end_short_m=AI_END_SHORT_M, start=gates[0] if r.closed else None)
    return road_cameras.plan(r, line, gates, near, FRAME), line


def read(text):
    ini = configparser.ConfigParser()
    ini.optionxform = str
    ini.read_string(text)
    return ini, [ini[k] for k in ini.sections()[1:]]


def beside(r, view):
    """How far along the road a camera stands, and how far from its middle (+ to the left)."""
    e, n, _ = view["at"]
    i = int(np.argmin(np.hypot(r.e - e, r.n - n)))
    return i, float(-np.sin(r.heading[i]) * (e - r.e[i]) + np.cos(r.heading[i]) * (n - r.n[i]))


@pytest.mark.parametrize("reverse", [False, True])
def test_the_stretches_run_end_to_end_along_the_line(reverse):
    kappa = np.zeros(1500)
    kappa[600:660] = 1 / 40
    r = road(kappa, reverse)
    views, line = shoot(r)
    ini, written = read(road_cameras.write(views, line, False, FRAME))
    assert ini["HEADER"]["VERSION"] == "3" and int(ini["HEADER"]["CAMERA_COUNT"]) == len(written) == len(views)
    assert float(written[0]["IN_POINT"]) == 0.0 and float(written[-1]["OUT_POINT"]) == 1.0
    for v, after in zip(written, written[1:]):
        assert v["OUT_POINT"] == after["IN_POINT"]
    for v in written:
        a, b = float(v["IN_POINT"]), float(v["OUT_POINT"])
        assert 0 < (b - a) * line.length[-1] <= road_cameras.MAX_GAP_M + road_cameras.AFTER_M
        assert float(v["MIN_FOV"]) < float(v["MAX_FOV"])
        cam, look = (np.array([float(x) for x in v[k].split(",")]) for k in ("POSITION", "FORWARD"))
        mid = [np.interp((a + b) / 2 * line.length[-1], line.length, line.pos[:, i]) for i in range(3)]
        assert look @ (mid - cam) / np.linalg.norm(mid - cam) > 0.99


def test_the_start_the_finish_and_a_bend_each_get_a_camera():
    kappa = np.zeros(1500)
    kappa[600:660] = np.sin(np.linspace(0, np.pi, 60)) / 40  # tightest at 630 m
    r = road(kappa)
    views, _ = shoot(r)
    at = [beside(r, v)[0] for v in views]
    for d in (*gate_distances(r), 630.0):
        assert min(abs(a - d) for a in at) <= max(road_cameras.ALONG_M) + 1
    assert all(v["seen"] == 1.0 for v in views)


def test_no_camera_stands_on_the_road_where_a_hairpin_comes_back():
    kappa = np.zeros(1200)
    kappa[500:500 + int(np.pi * 11)] = 1 / 11  # the two legs are 22 m apart, 16 m between their edges
    r = road(kappa)
    for v in shoot(r)[0]:
        assert np.hypot(r.e - v["at"][0], r.n - v["at"][1]).min() - 3.0 >= road_cameras.ROAD_CLEAR_M - 0.1


def trees(xy, size=1.0):
    """Trees at `xy` on flat ground, 10 m tall with their leaves from 6 m up, 2 m out."""
    foot = np.column_stack([xy, np.zeros(len(xy))])
    return road_cameras.plants(foot, np.tile([6.0, 10.0, 2.0], (len(xy), 1)), np.full(len(xy), size), np.ones(len(xy)))


def test_a_tree_hides_what_is_behind_its_trunk_and_behind_its_leaves():
    near = road_cameras._Trees(trees(np.array([[10.0, 0.0]])))
    cars = np.array([[20.0, 0.0, 0.5], [20.0, 3.0, 0.5], [20.0, 40.0, 0.5]])
    low, high = np.array([[0.0, 0.0, 3.0]]), np.array([[0.0, 0.0, 15.0]])
    assert road_cameras._seen(low, cars, FLAT, near) == pytest.approx(2 / 3)  # 1.5 m beside the trunk, under the leaves
    assert road_cameras._seen(high, cars, FLAT, near) == pytest.approx(1 / 3)  # from up there the leaves are in the way
    assert near.beside(np.array([[11.0, 0.0, 3.0], [14.0, 0.0, 3.0], [14.0, 0.0, 6.0], [14.0, 0.0, 14.0]])).tolist() == [
        True, False, True, False]


def test_a_long_view_through_a_wood_is_worked_out_in_parts(monkeypatch):
    # One camera had the cars of 10 km, past a tunnel in a city with 7,800 trees near: 13 GB at once (Sydney's M4).
    rng = np.random.default_rng(3)
    near = road_cameras._Trees(trees(rng.uniform([0.0, -200.0], [4000.0, 200.0], (3000, 2)), size=0.5))
    cars = np.column_stack([np.linspace(0.0, 4000.0, 300), np.zeros(300), np.full(300, 0.6)])
    cams = np.column_stack([rng.uniform(0.0, 4000.0, 40), rng.uniform(4.0, 15.0, 40), np.full(40, 4.0)])
    tracemalloc.start()
    seen = road_cameras._seen(cams, cars, FLAT, near)
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert most < 400e6  # all at once: over 3 GB
    assert 0.0 < seen.mean() < 0.5 and len(np.unique(seen)) > 5
    monkeypatch.setattr(road_cameras, "VIEWS_AT_ONCE", 50_000)
    few = road_cameras._seen(cams[:9], cars[:70], FLAT, near)
    monkeypatch.setattr(road_cameras, "VIEWS_AT_ONCE", 10 ** 9)
    assert np.array_equal(few, road_cameras._seen(cams[:9], cars[:70], FLAT, near))


def test_a_crown_is_where_the_leaves_are():
    low, high, reach = road_cameras.crown(treefx.model("euc_tall"))
    assert 10 < low < high and 2 < reach < 8  # a tall gum's trunk is bare
    low, high, reach = road_cameras.crown(treefx.model("pine_young"))
    assert low < 1.5
    bush = next(iter(treefx.SHRUBS))
    assert road_cameras.crown(treefx.model(bush))[1] == pytest.approx(treefx.SHRUBS[bush][1], abs=0.5)


def test_a_camera_stands_on_the_side_that_sees_past_the_trees():
    r = straight()
    x = np.arange(0.0, 1000.0, 2.0)
    rows = np.vstack([np.column_stack([x, np.full(len(x), y)]) for y in (5.0, 7.0, 9.0, 12.0)])  # all along the left
    views, _ = shoot(r, dataclasses.replace(FLAT, plants=trees(rows)))
    assert all(beside(r, v)[1] < 0 and v["seen"] == 1.0 for v in views)
    # With both sides as thick, it stands on the verge before the first trunks, not behind them all.
    rows[:, 1] += 4.5
    views, _ = shoot(r, dataclasses.replace(FLAT, plants=trees(np.vstack([rows, rows * [1, -1]]))))
    assert all(abs(beside(r, v)[1]) == pytest.approx(3.0 + road_cameras.OUT_M[0]) and v["seen"] == 1.0 for v in views)


def test_where_trees_hide_the_cars_the_cameras_stand_closer():
    kappa = np.zeros(2000)
    for k in range(300, 1700, 400):
        kappa[k:k + 100] = 1 / 60
        kappa[k + 200:k + 300] = -1 / 60
    r = road(kappa)
    open_, _ = shoot(r)
    rng = np.random.default_rng(1)
    lo, hi = np.array([r.e.min(), r.n.min()]) - 30, np.array([r.e.max(), r.n.max()]) + 30
    trunks = rng.uniform(lo, hi, (int(np.prod(hi - lo) / 12), 2))
    off = np.min(np.hypot(trunks[:, :1] - r.e[::4], trunks[:, 1:] - r.n[::4]), axis=1)
    forest, _ = shoot(r, dataclasses.replace(FLAT, plants=trees(trunks[off > 5.0])))
    assert len(forest) > len(open_)


def test_a_bank_and_a_building_hide_the_cars_and_no_camera_stands_in_a_building():
    r = straight()

    def bank(e, n):  # 8 m high from 5 m left of the road's edge to 9 m
        return np.where((n > 8) & (n < 12), 8.0, 0.0)

    def roof(e, n):  # a row of houses on the right, their fronts 5 m off the edge
        return np.where((n < -8) & (n > -40), 6.0, np.nan)

    views, _ = shoot(r, road_cameras.Surroundings(ground=bank, roofs=roof))
    for v in views:
        assert -8 <= beside(r, v)[1] <= 12  # before the bank or on it, not behind it, nor among the houses
        assert v["seen"] == 1.0


def test_beside_a_bridge_a_camera_stays_at_the_road_s_height():
    r = straight()

    def valley(e, n):  # 30 m down under the whole road, but for its own deck
        return np.where(np.abs(n) <= 4, 0.0, -30.0)

    views, _ = shoot(r, road_cameras.Surroundings(ground=valley))
    assert all(v["at"][2] >= road_cameras.UP_M[0] - road_cameras.BELOW_M and v["seen"] == 1.0 for v in views)


def test_no_camera_stands_on_the_hill_over_a_tunnel():
    r = straight(2000)

    def hill(e, n):  # over the road from 800 m to 1,200 m, and beside it there
        return np.where((e > 800) & (e < 1200), 20.0, 0.0)

    views, line = shoot(r, road_cameras.Surroundings(ground=hill))
    at = [beside(r, v)[0] for v in views]
    assert not any(800 < a < 1200 for a in at)
    assert any(600 < a <= 800 for a in at) and any(1200 <= a < 1400 for a in at)  # those before and after it stay
    assert all(v["seen"] > 0 for v in views)
    assert views[0]["from"] == 0.0 and views[-1]["to"] == pytest.approx(line.length[-1])
    assert all(v["to"] == after["from"] for v, after in zip(views, views[1:]))
    # With nothing to see from anywhere, the cameras stand as they are.
    assert shoot(r, road_cameras.Surroundings(ground=lambda e, n: np.where(np.abs(n) < 60, 20.0, 0.0)))[0]


def test_a_circuit_s_camera_over_the_start_line_comes_first_and_last():
    r = ring()
    views, line = shoot(r)
    _, written = read(road_cameras.write(views, line, True, FRAME))
    assert float(written[0]["IN_POINT"]) == 0.0 and float(written[-1]["OUT_POINT"]) == 1.0
    assert written[0]["POSITION"] == written[-1]["POSITION"] and len(written) == len(views) + 1
    for v, after in zip(written, written[1:]):
        assert v["OUT_POINT"] == after["IN_POINT"]


def test_a_long_winding_road_has_a_limited_number():
    k = np.arange(40_000)
    r = road(np.where((k // 60) % 2, 1 / 80, -1 / 80))
    gates = gate_distances(r)
    d = np.arange(0.0, r.length, 5.0)
    line = ai_line.AiLine(pos=FRAME.to_ac(np.interp(d, r.d, r.e), np.interp(d, r.d, r.n), 0 * d), length=d,
                          extra=np.zeros((len(d), ai_line.EXTRA_FIELDS)), station=d)
    at = road_cameras.places(road_cameras._Drive(r, line, FRAME), gates)
    assert road_cameras.CAMERAS_MAX / 2 < len(at) <= road_cameras.CAMERAS_MAX + 2


def test_a_road_with_no_room_beside_it_has_no_file():
    assert road_cameras.write([], None, False, FRAME) is None
