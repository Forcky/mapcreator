"""The pictures of a level from above (`core.beamng.from_above`, `pipeline.beamng_pictures`)."""

import io

import numpy as np
import pytest
from PIL import Image

from mapcreator.core.beamng import from_above, ground
from mapcreator.pipeline import beamng_pictures

GREEN = 120.0, 150.0, 90.0


@pytest.fixture
def land():
    """Level ground 1 km square, a lake in its north-east quarter and a road along y = 250."""
    grid = ground.Grid(-500.0, -500.0, 2.0, 500)
    layers = np.zeros((500, 500), np.uint8)
    layers[250:, 250:] = 1
    road = np.array([[-500.0, 250], [500, 250]])
    return from_above.Land(grid, np.zeros((500, 500), np.float32), layers, np.array([GREEN, from_above.WATER]), [(road, 8.0, True)],
                           np.array([[-300.0, -300, 1.0]]), np.array([[[-100, -100, 5], [-60, -100, 5], [-60, -60, 5.0]]]), np.array([[200.0, 60, 50]]))


def at(im, window, x, y):
    px, py = window.dots(np.array([x, y])).astype(int)
    return np.array(im.getpixel((int(px), int(py))), float)


def test_north_is_up_and_everything_is_where_it_stands(land):
    window = from_above.whole(land.grid, 500)
    im = from_above.marked(from_above.drawn(land, window), window)
    assert im.size == (500, 500)
    assert at(im, window, 300, 100) == pytest.approx(from_above.WATER, abs=2)
    assert at(im, window, -300, 100) == pytest.approx(GREEN, abs=2)
    assert at(im, window, -300, 250) == pytest.approx(from_above.SEALED, abs=12)
    assert at(im, window, -65, -90) == pytest.approx((200, 60, 50), abs=3)
    assert at(im, window, -300, -300).sum() < 300


def test_a_hill_has_its_light_from_the_north_west(land):
    x, y = land.grid.points()
    land.z = np.maximum(0, 60 - 0.4 * np.hypot(x + 250, y + 250)).astype(np.float32)
    window = from_above.whole(land.grid, 500)
    im = from_above.marked(from_above.drawn(land, window), window)
    assert at(im, window, -300, -200).sum() > at(im, window, -400, 200).sum() > at(im, window, -200, -300).sum()


def test_a_window_holds_the_road_and_stays_on_the_land(land):
    line = np.array([[-480.0, -100], [-300, 100]])
    window = from_above.around(line, (400, 300), 100.0, within=land.grid)
    assert window.west == -500 and window.size == (400, 300)
    dots = window.dots(line)
    assert (dots > 0).all() and (dots < (400, 300)).all()
    assert from_above.around(line[:1], (400, 300), 330.0).metres == pytest.approx(1.1)
    wide = from_above.around(np.array([[-500.0, -500], [500, 500]]), (400, 300), within=land.grid)  # it can't
    im = from_above.drawn(land, wide)
    assert im.getpixel((3, im.height // 2)) == from_above.NOTHING and im.getpixel((im.width // 4 + 40, im.height // 2)) != from_above.NOTHING


def test_a_run_is_drawn_with_its_start_and_its_end_and_a_lap_leaves_its_middle(land):
    window = from_above.around(np.array([[-200.0, -200], [200, 200]]), (600, 600))
    base = from_above.drawn(land, window)
    im = from_above.marked(base, window, [np.array([[-150.0, -150], [150, -150]])], (-150, -150), (150, -150))
    assert at(im, window, 0, -150) == pytest.approx(from_above.AMBER, abs=3)
    assert at(im, window, -150, -150) == pytest.approx(from_above.START, abs=3) and at(im, window, 150, -150) == pytest.approx(from_above.FINISH, abs=3)
    lap = np.array([[-150.0, -150], [150, -150], [150, 150], [-150, 150], [-150, -150]])
    im = from_above.marked(base, window, [lap])
    assert at(im, window, -30, 0) == pytest.approx(GREEN, abs=3) and at(im, window, -150, 0) == pytest.approx(from_above.AMBER, abs=3)
    north, east = (from_above.marked(base, window, start=(-50, 0), faces=d) for d in ((0, 1), (1, 0)))
    assert at(north, window, -50, 12) == pytest.approx(from_above.START, abs=20) and at(east, window, -38, 0) == pytest.approx(from_above.START, abs=20)
    assert at(east, window, -50, 12) == pytest.approx(GREEN, abs=3)


def test_pictures_of_land_that_s_turned_over_are_turned_back(land):
    line = np.array([[-400.0, 0], [400, 100]])
    plain, turned = (Image.open(io.BytesIO(beamng_pictures.Pictures(land, [line], m).navigation())).convert("RGB") for m in (False, True))
    assert plain.size == (beamng_pictures.MAP_PX,) * 2
    assert np.abs(np.asarray(plain, int) - np.asarray(turned, int)[:, ::-1]).max() <= 3
    assert np.asarray(plain).mean() < 80  # it's dark, for the game's own lines over it


def test_a_picture_that_s_given_is_every_picture():
    pictures = beamng_pictures.Pictures(None, [np.zeros((2, 2))], given=Image.new("RGB", (640, 480), (10, 200, 30)))
    for made in (pictures.level(), pictures.start(np.zeros(3), np.ones(2)), *pictures.run(np.zeros((2, 2))).values()):
        with Image.open(io.BytesIO(made)) as im:
            assert np.asarray(im).reshape(-1, 3).mean(axis=0) == pytest.approx((10, 200, 30), abs=3)
