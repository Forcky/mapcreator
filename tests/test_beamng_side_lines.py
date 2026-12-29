"""The lines on the side roads of a BeamNG.drive level: which ones, and where they stop."""

import numpy as np
import pytest

from mapcreator.core import usual_roads
from mapcreator.core.beamng import side_lines
from mapcreator.core.beamng.side_lines import DASHES, SOLID, Paint, Road, across, beside, kept, meetings, stops
from mapcreator.core.road_rules import BRITAIN, USA


def road(*points, nodes, width=6.0, rank=4, name=""):
    return Road(np.array(points, float), tuple(nodes), width, rank, name)


def at(roads, r, i):
    return stops(roads, meetings(roads).get(roads[r].nodes[i], []), r, i)


def test_a_main_road_has_a_broken_line_down_its_middle_and_a_local_street_none():
    assert across({"highway": "tertiary"}, 6.0, (1, 1), None) == [(0.0, Paint(*DASHES))]
    assert across({"highway": "residential"}, 6.0, (1, 1), None) == []
    assert across({"highway": "tertiary", "lanes": "1"}, 3.5, (1, 1), None) == []
    assert across({"highway": "tertiary", "junction": "roundabout", "oneway": "yes"}, 6.0, (2, 0), None) == []


def test_edge_lines_are_for_the_bigger_roads_out_of_town():
    lines = across({"highway": "secondary", "maxspeed": "100"}, 7.0, (1, 1), None)
    assert [round(off, 2) for off, _ in lines] == [0.0, 3.35, -3.35]
    assert [(how.mark, how.gap) for _, how in lines] == [DASHES, SOLID, SOLID]
    assert len(across({"highway": "secondary", "maxspeed": "50"}, 7.0, (1, 1), None)) == 1


def test_lanes_have_lines_between_them_and_the_two_ways_an_unbroken_one():
    lines = dict(across({"highway": "primary", "maxspeed": "60", "lit": "yes"}, 12.0, (2, 2), None))
    assert {off: (how.mark, how.gap) for off, how in lines.items()} == {3.0: DASHES, 0.0: SOLID, -3.0: DASHES}
    assert dict(across({"highway": "primary", "maxspeed": "60", "lit": "yes"}, 9.0, (2, 1), None))[-1.5] == Paint(*SOLID)
    assert [off for off, _ in across({"highway": "primary", "oneway": "yes", "maxspeed": "60", "lit": "yes"}, 7.0, (2, 0), None)] == [0.0]


def test_a_country_s_own_lines_are_painted_its_own_way():
    tags = usual_roads.with_usual({"highway": "tertiary", "lanes": "2", "maxspeed": "30 mph"}, BRITAIN.usual)
    (off, how), = across(tags, 6.0, (1, 1), BRITAIN.centre)
    assert off == 0 and (how.mark, how.gap) == BRITAIN.centre.ordinary[0]
    assert across({"highway": "secondary", "mapcreator:lines": "centre"}, 7.0, (1, 1), USA.centre)[0][1].colour == "yellow"
    assert across({"highway": "tertiary", "mapcreator:lines": "none"}, 6.0, (1, 1), BRITAIN.centre) == []


def test_a_road_past_a_side_street_keeps_its_middle_line_and_opens_its_edge_line_on_that_side():
    roads = [road((-50, 0), (0, 0), (50, 0), nodes=(1, 2, 3)), road((0, 0), (0, 40), nodes=(2, 4), width=5.0, rank=6)]
    left, middle, right = at(roads, 0, 1)
    assert left == pytest.approx(2.5 + side_lines.MOUTH_M) and middle == right == 0
    # The street stops short of the road, by half of what that is wide.
    assert at(roads, 1, 0) == (pytest.approx(3.0 + side_lines.SHORT_M),) * 3
    assert at(roads, 0, 0) == (0, 0, 0)  # nobody else is there


def test_a_road_that_goes_on_under_another_number_on_the_map_keeps_its_lines():
    roads = [road((-50, 0), (0, 0), nodes=(1, 2)), road((0, 0), (50, 10), nodes=(2, 3))]
    assert at(roads, 0, 1) == at(roads, 1, 0) == (0, 0, 0)
    # So it does where a third road ends there, which stops.
    roads.append(road((0, 0), (5, -40), nodes=(2, 4)))
    assert at(roads, 0, 1)[1] == at(roads, 1, 0)[1] == 0 and at(roads, 0, 1)[2] > 0 and at(roads, 0, 1)[0] == 0
    assert at(roads, 2, 0)[1] > 3


def test_the_middle_line_stops_where_a_bigger_road_crosses_and_at_a_crossroads_of_equals():
    across_ = road((0, -50), (0, 0), (0, 50), nodes=(4, 2, 5), width=8.0, rank=2)
    main = road((-50, 0), (0, 0), (50, 0), nodes=(1, 2, 3))
    assert at([main, across_], 0, 1)[1] == pytest.approx(4.0 + side_lines.SHORT_M)
    assert at([main, across_], 1, 1)[1] == 0
    equal = road((0, -50), (0, 0), (0, 50), nodes=(4, 2, 5))
    assert at([main, equal], 0, 1)[1] > 0 and at([main, equal], 1, 1)[1] > 0


def test_lines_are_what_the_gaps_leave():
    assert kept(100, [(40, 50), (45, 60), (97, 120), (-5, 2)]) == [(2, 40), (60, 97)]
    assert kept(3, []) == []


def test_a_line_beside_a_bend_keeps_its_distance():
    bend = np.array([(0, 0), (10, 0), (10, 10)], float)
    assert beside(bend, 1.0).tolist() == [[0, 1], [9, 1], [9, 10]]
