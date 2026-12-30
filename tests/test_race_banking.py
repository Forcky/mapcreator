"""An oval's banking, from its venue's facts (`core.banking`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import ai_line, banking
from mapcreator.core.layout import RoadModel
from mapcreator.core.scene import LocalFrame
from mapcreator.providers import venues

STEP = 1.0


def oval(straight=400.0, radius=120.0):
    """An oval driven anticlockwise from half way along its south straight: stations, points and headings."""
    lap = 2 * straight + 2 * np.pi * radius
    s = np.linspace(0.0, lap, int(lap / STEP) + 1)
    at, half = (s + straight / 2) % (lap / 2), ((s + straight / 2) // (lap / 2)).astype(int) % 2
    turn = np.clip(at - straight, 0.0, None) / radius
    x = np.where(at < straight, at - straight / 2, straight / 2 + radius * np.sin(turn))
    y = -radius * np.cos(turn)
    sign = np.where(half == 0, 1.0, -1.0)
    xy = np.column_stack([x * sign, y * sign])
    xy[-1] = xy[0]
    return s, xy, half * np.pi + turn


FACT = [{"xy": [(-150, -120), (150, -120)], "deg": 4.0}, {"xy": [(270, -80), (270, 80)], "deg": 24.0},
        {"xy": [(150, 120), (-150, 120)], "deg": 6.0}, {"xy": [(-270, 80), (-270, -80)], "deg": 24.0}]


def test_an_oval_leans_to_its_inside_as_much_as_its_facts_say():
    s, xy, _ = oval()
    lean = banking.camber(s, xy, FACT)
    assert (lean < 0).all()  # driven anticlockwise its inside is on the left, so it falls that way
    deg = np.degrees(np.arctan(-lean))
    for x, y, want in ((0, -120, 4), (320, 0, 24), (0, 120, 6), (-320, 0, 24)):
        assert deg[np.argmin(np.hypot(*(xy - (x, y)).T))] == pytest.approx(want)
    assert deg.min() >= 4 - 1e-9 and deg.max() <= 24 + 1e-9
    assert np.abs(np.diff(lean)).max() < 0.4 / 50  # turned over tens of metres, not at once
    # Driven the other way its inside is on the right, and the same places lean as much.
    back = banking.camber(s, xy[::-1], FACT)
    assert back == pytest.approx(-lean[::-1], abs=0.01)


def test_an_oval_s_heights_are_read_on_the_flat_inside_it():
    s, xy, heading = oval()
    lean = banking.camber(s, xy, FACT)
    half = np.full(len(s), 9.0)

    def ground(e, n):  # flat at 100 m inside, and a bank of half a metre a metre from 7 m in from the road's middle
        beyond = np.hypot(np.maximum(np.abs(e) - 200.0, 0.0), n) - (120.0 - 7.0)
        return 100.0 + 0.5 * np.clip(beyond, 0.0, None)

    assert banking.level_beside(xy, heading, lean, half, ground) == pytest.approx(np.full(len(s), 100.0))


def test_the_thunderdome_has_its_banks_and_a_wall_all_the_way_round():
    facts = venues.load(295452676)
    assert [p["deg"] for p in facts["banking"]["stretches"]] == [4.0, 24.0, 6.0, 24.0]
    wall = facts["barriers"][0]["line"]
    assert wall[0] == wall[-1] and len(wall) > 60


def ring():
    s, xy, _ = oval()
    return banking.Oval.of(9, xy[::25] if len(xy[::25]) and np.allclose(xy[::25][-1], xy[-1])
                           else np.vstack([xy[::25], xy[-1]]), 18.0, FACT)


FLAT = 100.0


def test_a_road_goes_on_to_an_oval_round_it_and_off_again():
    o = ring()
    # Up to the north straight from outside, round clockwise, and off it 60 m before it would be back.
    s, xy, _ = oval()
    way = xy[::-1][::25]
    way = np.roll(way, -int(np.argmin(np.hypot(*(way - (30, 120)).T))), axis=0)
    way = way[:int(np.argmin(np.hypot(*(way - (-30, 120)).T))) + 1]
    road = np.vstack([[(30, 220), (30, 170)], way, [(-30, 170), (-30, 220)]])
    got = o.onto(road)
    assert got is not None and got[0] == pytest.approx((30, 220)) and got[-1] == pytest.approx((-30, 220))
    line = shapely.LineString(got)
    assert line.is_simple and line.length == pytest.approx(o.s[-1] - 60 + 200 - 4 * 16 + np.pi * 16, abs=12)
    # On the oval's own line but near the turns, and no turn tighter than a race car can take.
    off = shapely.distance(o.line, shapely.points(got))
    assert off[(np.abs(got[:, 0]) > 60) | (got[:, 1] < 0)].max() < 0.05
    even = shapely.get_coordinates(line.interpolate(np.arange(0, line.length, 4.0)))
    way = np.unwrap(np.arctan2(*np.diff(even, axis=0).T[::-1]))
    assert 1 / np.abs(np.diff(way) / 4.0).max() == pytest.approx(banking.TURN_RADIUS_M, rel=0.15)
    # A road that only crosses it, or never comes near, isn't taken round it.
    assert o.onto(np.array([(0, 300), (0, -300)])) is None
    assert o.onto(np.array([(0, 300), (300, 300), (400, 300)])) is None


def test_an_oval_s_surface_stands_up_from_the_flat_inside_it():
    o = ring()
    height = o.surface(lambda e, n: np.full(np.shape(e), FLAT))
    for (x, y), deg in (((0, -120), 4), ((320, 0), 24), ((0, 120), 6), ((-320, 0), 24)):
        i = int(np.argmin(np.hypot(*(o.xy - (x, y)).T)))
        way = o.xy[i] / np.hypot(*o.xy[i]) if deg == 24 else np.array([0.0, np.sign(y)])
        inner, middle, outer = (o.xy[i] + way * k for k in (-9.0, 0.0, 9.0))
        lean = np.tan(np.radians(deg))
        assert height(*inner) == pytest.approx(FLAT, abs=0.1)
        assert height(*middle) == pytest.approx(FLAT + 9 * lean, abs=0.1)
        assert height(*outer) == pytest.approx(FLAT + 18 * lean, abs=0.1)
    outline = o.outline
    assert outline.area == pytest.approx(18 * o.s[-1], rel=0.01) and len(outline.interiors) == 1
    assert all(outline.buffer(0.1).covers(f) for f in o.folds())


def test_calder_park_s_longest_layout_goes_round_the_thunderdome():
    facts = venues.load(295452674)
    assert facts["ovals"][0]["banking"] == venues.load(295452676)["banking"]
    assert {"ways": [405585803, 295452676, 45249213], "key": "oval"}.items() <= facts["layouts"][-1].items()


def test_the_ai_keeps_further_from_the_edge_of_a_bend_on_a_steep_bank():
    """Bristol's: held to the file's 105 km/h its line came within 2.4 m of the top edge, where cars do 145 (in game, 30
    December 2026)."""
    s, xy, *_ = oval(straight=150.0, radius=60.0)
    heading = np.unwrap(np.arctan2(*np.gradient(xy, axis=0).T[::-1]))
    curvature = np.gradient(heading, s)
    flat, half = np.zeros(len(s)), np.full(len(s), 6.0)

    def least(lean):
        """The line's least room to the right, the outside, with the road rising to it by `lean` a metre."""
        road = RoadModel.from_arrays(s, xy, flat, heading, curvature, flat, half, half, np.full(len(s), lean),
                                     np.full(len(s), -lean), False)
        return ai_line.build(road, LocalFrame(0.0, 0.0, 0.0), start=0.0).extra[:, 6].min()

    level = least(0.0)
    assert least(0.15) == pytest.approx(level, abs=1e-6)  # any other circuit's camber: as before
    assert least(0.45) > level + 0.4
