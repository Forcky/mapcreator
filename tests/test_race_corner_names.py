"""The corners' names in `data/sections.ini` (`core.race.corner_names`)."""

import configparser
import types

import numpy as np
import pytest
import shapely

from mapcreator.core import race
from mapcreator.core.race import corner_names
from mapcreator.core.scene import LocalFrame

R = 200.0
LAP = 2 * np.pi * R
FORWARD, REVERSE = types.SimpleNamespace(reverse=False), types.SimpleNamespace(reverse=True)
FACT = {"source": "a club's manual", "licence": "none needed: a fact", "estimated": True}


def place(d):
    return [R * np.cos(d / R), R * np.sin(d / R)]


def sections(names, corners=(), lay=FORWARD, start=0.25):
    """What a round track driven anticlockwise gets, its start line `start` of the way round and its AI line from it."""
    s = np.linspace(0, LAP, 1257)
    flat = np.zeros(len(s))
    ctx = race.Context(s, np.array([place(d) for d in s]), flat, s / R + np.pi / 2, flat + 1 / R, flat + 5, flat + 5,
                       flat, flat, LocalFrame(0, 0, 0), lambda e, n: np.zeros(np.shape(e)), start * LAP,
                       shapely.Polygon(), corners=[race.Corner(1, *c, "L", R, 90.0) for c in corners])
    u = np.arange(400) * LAP / 400
    a = start * 2 * np.pi + (-u if lay.reverse else u) / R
    ctx.line = types.SimpleNamespace(pos=np.column_stack([R * np.cos(a), 0 * a, -R * np.sin(a)]), length=u, lap=LAP)
    venue = race.Venue(1, "Made up", facts={"corner_names": [{"name": n, "xy": place(d), **FACT} for n, d in names]})
    ctx.records["corner_names"] = corner_names.plan(venue, ctx)
    text = corner_names.layout(ctx, lay).data.get("sections.ini")
    if text is None:
        return None
    assert text.count("\n") == text.count("\r\n")
    ini = configparser.ConfigParser()
    ini.optionxform = str
    ini.read_string(text)
    assert ini.sections() == [f"SECTION_{k}" for k in range(len(names))]
    return [(ini[k]["TEXT"], float(ini[k]["IN"]), float(ini[k]["OUT"])) for k in ini.sections()]


def test_a_track_with_no_names_has_no_file():
    assert sections([]) is None


def test_a_name_covers_its_corner_or_a_little_road_both_ways_round():
    corner = (0.5 * LAP, 0.55 * LAP, 0.6 * LAP)
    names = [("Kink", 0.8 * LAP), ("Skyline", 0.6 * LAP + 30)]
    reach = corner_names.REACH_M / LAP
    got = sections(names, [corner])
    assert [g[0] for g in got] == ["Skyline", "Kink"]  # in the order they're driven
    assert got[0][1:] == pytest.approx((0.25, 0.35), abs=1e-3)
    assert got[1][1:] == pytest.approx((0.55 - reach, 0.55 + reach), abs=1e-3)
    back = dict((n, (a, b)) for n, a, b in sections(names, [corner], REVERSE))
    assert back["Skyline"] == pytest.approx((0.65, 0.75), abs=1e-3)


@pytest.mark.parametrize("corner, want", [((0.23, 0.3, 0.35), (0.0, 0.1)), ((0.1, 0.2, 0.27), (0.85, 1.0))])
def test_a_corner_over_the_start_line_keeps_its_longer_part(corner, want):
    (_, a, b), = sections([("Turn 1", corner[1] * LAP)], [tuple(c * LAP for c in corner)])
    assert (a, b) == pytest.approx(want, abs=1e-3)


def test_a_corner_over_the_route_s_join_is_found_from_either_side():
    corner = (0.95 * LAP, 1.0 * LAP, 1.05 * LAP)
    for d in (0.97, 0.03):
        assert sections([("Turn 7", d * LAP)], [corner])[0][1:] == pytest.approx((0.7, 0.8), abs=1e-3)


def test_a_name_the_file_can_t_hold_is_refused():
    with pytest.raises(ValueError, match="ASCII"):
        sections([("Two\nlines", 10.0)])
