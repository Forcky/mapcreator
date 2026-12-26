"""An oval's banking, from its venue's facts (`core.race.banking`)."""

import numpy as np
import pytest

from mapcreator.core.race import banking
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
