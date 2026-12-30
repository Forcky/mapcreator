"""What's heard in a BeamNG.drive level: the names of the game's own sounds, and where they are."""

import json

import numpy as np
import pytest
import shapely

from mapcreator.core.beamng import ground, sounds, turn_over, water


@pytest.mark.parametrize("look, trees, is_", [
    ("tasmania", {"euc_spread": 900, "wattle": 100}, sounds.DRY_WOODS),
    ("tasmania", {"euc_spread": 600, "euc_wet": 300, "myrtle": 100}, sounds.WET_WOODS),
    ("europe", {"spruce": 900}, sounds.WET_WOODS),
    ("temperate_straw", {"euc_spread": 100}, sounds.OPEN),
    ("savanna", {"euc_young": 5000}, sounds.TROPICAL),
    ("arid_town", {"euc_young": 10}, sounds.DESERT),
])
def test_a_country_sounds_like_its_trees(look, trees, is_):
    assert sounds.country(look, trees, 100.0) == is_
    (meta,) = map(json.loads, sounds.forest(is_).splitlines())
    assert meta["mainEvent"].endswith(f"Wind_{is_}") and meta["roomtoneEvent"].endswith(f"Roomtone_{is_}") and meta["roomtoneEnabled"]


def test_a_river_is_heard_along_both_its_banks_and_a_pond_isn_t():
    line = np.array([[0, 0, 5, 8], [0, 30, 4, 8], [0, 44, 3, 12.0]])
    objects = [*water.river("water_1", line, water.RIVER), *water.river("water_2", line, water.POND), {"class": "WaterPlane", "name": "sea"}]
    text = sounds.waters("here", objects)
    river, = map(json.loads, text.splitlines())
    at = np.array([[n["x"], n["y"], n["z"]] for n in river["nodes"]])
    assert at[:2].tolist() == [[-4, 0, 5], [4, 0, 5]] and at[-2:].tolist() == [[-6, 44, 3], [6, 44, 3]]
    assert np.diff(at[::2, 1]).max() <= 11 and river["eventNameA"] == sounds.RIVER and river["name"] == "water_1_0"
    assert sounds.waters("here", objects[-1:]) == ""
    over, = map(json.loads, turn_over.turned("dynamicAudioEmitters/ribbonData.audioSFX.json", text).splitlines())
    assert [n["x"] for n in over["nodes"]] == [-n["x"] for n in river["nodes"]] and over["nodes"][0]["depth"] == 10


@pytest.mark.parametrize("cell", [1, 4])
def test_the_open_sea_is_heard_along_its_shore_and_not_up_a_dock_or_round_a_rock(cell):
    grid = ground.Grid(-1000.0, -500.0, cell, 2000 // cell)
    x, y = grid.points()
    top = np.where((y < 0) | (np.abs(x) < 40) & (y < 600), -3.0, 2.0)  # the sea to the south, with a dock 80 m wide
    top[(np.abs(x + 300) < 50) & (np.abs(y + 100) < 50)] = 1.0  # a rock
    line, = sounds.shores(grid, top, -0.5, shapely.LineString([(-600, 100), (600, 100)]).buffer(sounds.HEARD_M))  # on past the dock's mouth
    assert -10 < line[:, 1].min() and 90 < line[:, 1].max() < sounds.COVE_M + 10 and sorted(line[[0, -1], 0]) == pytest.approx([-990, 990], abs=30)
    assert not sounds.shores(grid, top, -0.5, shapely.LineString([(-600, 1000), (600, 1000)]).buffer(sounds.HEARD_M))
    top[(np.abs(x) < 80) & (y < 600)] = -3.0  # one twice as wide is two shores
    assert len(sounds.shores(grid, top, -0.5, shapely.LineString([(-600, 100), (600, 100)]).buffer(sounds.HEARD_M))) == 2
    assert not sounds.shores(grid, top + 9, -0.5, shapely.box(-1000, -500, 1000, 1500))
    _, heard = map(json.loads, sounds.waters("here", water.river("water_1", np.array([[0, 0, 5, 8], [0, 30, 4, 8]]), water.RIVER), [line], -0.5).splitlines())
    n = np.array([[p["x"], p["y"], p["z"]] for p in heard["nodes"]])
    assert {heard[f"eventName{k}"] for k in "AFBRL"} == {sounds.WAVES} and (n[:, 2] == -0.5).all()
    assert np.hypot(*(n[::2] - n[1::2])[:, :2].T) == pytest.approx(sounds.SHORE_WIDE_M, abs=0.1) and np.hypot(*np.diff(n[::2, :2], axis=0).T).max() < 30


def test_a_town_hums_where_its_roofs_stand_close_together_and_a_shopping_centre_doesn_t():
    def roof(x, y, size):
        a, b, c, d = np.array([[x, y, 4], [x + size, y, 4], [x + size, y + size, 4], [x, y + size, 4.0]])
        return [[a, b, c], [a, c, d]]
    assert not sounds.towns(np.array(roof(0, 0, 150))) and not sounds.towns(np.zeros((0, 3, 3)))
    dense = [t for i in range(3) for j in range(3) for t in roof(1000 + 200 * i + 20, 200 * j + 20, 120)]
    boxes = sounds.towns(np.array(dense + roof(-3000, -3000, 150)))
    assert [(o["position"][:2], o["scale"][:2]) for o in boxes] == [([1100 + 200 * i, 300], [200, 600]) for i in range(3)]
    assert {o["soundAmbience"] for o in boxes} == {sounds.TOWN}
