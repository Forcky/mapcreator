"""The score that ranks roads by their bends, on lines whose bends are known."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from mapcreator.core.twistiness import BEND_DEG, MOST_DEG, bends, best_stretch, stretches

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import find_twisty_roads as finder  # noqa: E402


def drive(*parts, step=5.0):
    """A line made of straights (metres) and bends (radius in metres, degrees to the left)."""
    xy, heading = [np.zeros(2)], 0.0
    for part in parts:
        radius, deg = part if isinstance(part, tuple) else (None, None)
        length = part if radius is None else radius * abs(np.radians(deg))
        n = max(int(round(length / step)), 1)
        for _ in range(n):
            turn = 0.0 if radius is None else np.radians(deg) / n
            xy.append(xy[-1] + length / n * np.array([np.cos(heading + turn / 2), np.sin(heading + turn / 2)]))
            heading += turn
    return np.array(xy)


def test_a_straight_and_a_gentle_curve_have_no_bends():
    assert bends(drive(3000)).per_km == 0
    assert len(bends(drive(500, (600, 60), 500)).turn_deg) == 0


def test_each_bend_is_counted_with_how_far_and_which_way_it_turns():
    b = bends(drive(400, (60, 90), 300, (80, -45), 300, (100, 12), 400))
    assert b.turn_deg == pytest.approx([90, -45], abs=6)  # the last turns less than BEND_DEG
    assert BEND_DEG > 12
    assert b.per_km == pytest.approx(135 / (b.length_m / 1000), rel=0.05)
    assert b.start_m[0] == pytest.approx(400, abs=30) and b.end_m[0] == pytest.approx(400 + 60 * np.pi / 2, abs=30)


def test_bend_after_bend_beats_a_few_hairpins_that_turn_as_far():
    hairpins = drive(1000, (20, 180), 1000, (20, -180), 1000)
    flowing = drive(*[p for _ in range(4) for p in (320, (60, 45), 320, (60, -45))])
    a, b = bends(hairpins), bends(flowing)
    assert np.abs(a.turn_deg).sum() == pytest.approx(np.abs(b.turn_deg).sum(), rel=0.1)
    assert b.per_km > 1.3 * a.per_km and a.per_km == pytest.approx(2 * MOST_DEG / (a.length_m / 1000), rel=0.01)


def test_a_wobbly_line_on_a_straight_is_not_a_twisty_road():
    x = np.arange(0, 4000, 25.0)
    y = np.random.default_rng(1).uniform(-1.0, 1.0, len(x))
    assert bends(np.column_stack([x, y])).per_km < 10


def test_the_score_is_the_same_in_either_direction_and_at_any_spacing():
    road = [300, (50, 80), 100, (90, -70), 200, (40, 130), 300]
    there = bends(drive(*road)).per_km
    assert bends(drive(*road)[::-1]).per_km == pytest.approx(there, rel=0.03)
    assert bends(drive(*road, step=14.0)).per_km == pytest.approx(there, rel=0.05)


def test_the_best_stretch_of_a_long_road_is_where_its_bends_are():
    twisty = [p for _ in range(8) for p in (60, (50, 70), 60, (50, -70))]
    b = bends(drive(6000, *twisty, 6000))
    start, end = best_stretch(b, 3000)
    assert end - start == 3000 and start < 6500 and end > 7300
    assert b.between(start, end).per_km > 2 * b.per_km
    assert best_stretch(b, 1e6) == (0.0, b.length_m)


def test_a_long_road_is_cut_into_its_twistiest_stretch_and_what_is_left_on_either_side():
    twisty = [p for _ in range(8) for p in (60, (50, 70), 60, (50, -70))]  # 2.9 km
    b = bends(drive(6000, *twisty, 6000))
    assert stretches(b, (8000.0,), 3000.0) == [(0.0, 8000.0), (8000.0, b.length_m)]
    assert stretches(b, (1e6,), 3000.0) == [(0.0, b.length_m)]
    assert stretches(b, (8000.0,), 7000.0) == [(0.0, 8000.0)]  # what's left is too short to keep
    assert stretches(b, (8000.0,), 1e6) == []
    # The bends alone are far twistier than 8 km with them in, so where a shorter stretch may be taken it is.
    cut = stretches(b, (8000.0, 3000.0), 3000.0, gain=1.5)
    assert cut == [(0.0, 5000.0), (5000.0, 8000.0), (8000.0, b.length_m)]
    assert [round(b.between(*s).per_km) for s in cut] == [0, pytest.approx(355, abs=20), 0]


def _way(osm_id, nodes, at, **tags):
    lon0, lat0 = 146.0, -37.0
    e = finder.EARTH_M * np.cos(np.radians(lat0))
    return osm_id, {"highway": "tertiary", "name": "Bend Road", "surface": "asphalt", **tags}, nodes, \
        np.array([(lon0 + x / e, lat0 + y / finder.EARTH_M) for x, y in at])


@pytest.fixture
def twisty():
    """A 6.7 km road in two ways, with a branch that shares its name."""
    at = drive(*[p for _ in range(15) for p in (90, (70, 70), 90, (70, -70))], step=20.0)
    half = len(at) // 2
    nodes = list(range(len(at)))
    return [_way(1, nodes[:half + 1], at[:half + 1]), _way(2, nodes[half:], at[half:]),
            _way(3, [half, 9001], [at[half], at[half] + [0, 300]])]


def test_a_road_is_followed_from_end_to_end_through_its_ways(twisty):
    (road,) = finder._roads(twisty)
    got = finder.measure(road, Counter())
    assert got["name"] == "Bend Road" and got["km"] > 5 and got["ways"] == [1, 2] and finder.fits(got)
    assert len(got["points"]) == 3 and got["bends"] >= 29
    json.dumps(got)


@pytest.mark.parametrize("tags", [{"access": "private"}, {"motor_vehicle": "permit"}, {"access": "yes;customers"},
                                  {"surface": "gravel"}, {"surface": None}, {"oneway": "yes"}, {"disused": "yes"}])
def test_a_road_closed_unsealed_or_one_way_for_part_of_its_length_does_not_fit(twisty, tags):
    osm_id, was, nodes, at = twisty[1]
    twisty[1] = osm_id, {k: v for k, v in (was | tags).items() if v}, nodes, at
    (road,) = finder._roads(twisty)
    assert not finder.fits(finder.measure(road, Counter()))


def test_a_street_of_houses_does_not_fit(twisty):
    (road,) = finder._roads(twisty)
    assert not finder.fits(finder.measure(road, Counter({n: 1 for n in range(0, 300, 10)})))


@pytest.mark.parametrize("east, north", [(-21.0, 27.5), (-25.7, 26.9), (0.0, 30.0)])  # Timor, Sumba, New Guinea
def test_a_road_outside_australia_is_left_out(twisty, east, north):
    away = [(k, tags, nodes, at + [east, north]) for k, tags, nodes, at in twisty]
    (road,) = finder._roads(away)
    assert finder.measure(road, Counter()) is None
