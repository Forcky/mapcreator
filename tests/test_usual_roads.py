"""A country's usual road widths and lines (`core.usual_roads`), and what the stages make of them."""

import numpy as np
import pytest

from mapcreator.core import section, usual_roads
from mapcreator.core.road_rules import AUSTRALIA, BRITAIN, FRANCE, GERMANY
from mapcreator.core.usual_roads import BROKEN, CENTRE, EDGED, LINES, NONE, WIDTH
from mapcreator.pipeline import mesh_stage

UK = usual_roads.BRITAIN


def usual(**tags):
    return usual_roads.with_usual({k.replace("__", ":"): v for k, v in tags.items()}, UK)


@pytest.mark.parametrize("tags, width, lines", [
    ({"highway": "trunk"}, "7.3", EDGED),
    ({"highway": "primary", "maxspeed": "60 mph"}, "6.7", EDGED),
    ({"highway": "primary", "maxspeed": "30 mph"}, "6.7", CENTRE),
    ({"highway": "secondary", "lit": "yes"}, "6.1", CENTRE),
    ({"highway": "secondary", "sidewalk": "both"}, "6.1", CENTRE),
    ({"highway": "tertiary"}, "5", NONE),
    ({"highway": "tertiary", "lanes": "2"}, "5.6", CENTRE),
    ({"highway": "unclassified"}, "3.5", NONE),
    ({"highway": "unclassified", "lanes": "1"}, "3", NONE),
    ({"highway": "residential"}, "5.5", NONE),
    ({"highway": "residential", "lane_markings": "yes"}, "5.5", CENTRE),
    ({"highway": "primary", "lane_markings": "no"}, "6.7", NONE),
    ({"highway": "primary", "oneway": "yes", "maxspeed": "70 mph"}, "6.7", EDGED),
    ({"highway": "motorway_link", "oneway": "yes"}, "4.15", None)])
def test_a_road_with_no_width_gets_its_class_s(tags, width, lines):
    got = usual_roads.with_usual(tags, UK)
    assert got[WIDTH] == width and {k: v for k, v in got.items() if k not in usual_roads.TAGS} == tags
    assert lines is None or got[LINES] == lines


def test_a_mapped_width_stays_and_says_which_lines_there_are():
    got = usual(highway="unclassified", width="6")
    assert WIDTH not in got and got[LINES] == CENTRE and section.width_from_tags(got) == (6.0, "width")
    assert usual(highway="primary", width="4.8")[LINES] == NONE
    assert WIDTH in usual(highway="primary", width="yes")  # which is no width


@pytest.mark.parametrize("tags", [{"highway": "track"}, {"highway": "service"}, {"highway": "raceway"}, {"railway": "rail"},
                                  {"highway": "unclassified", "surface": "gravel"}])
def test_the_rest_keep_the_builders_own_rules(tags):
    assert usual_roads.with_usual(tags, UK) == tags


def test_australia_has_none():
    road = {"highway": "tertiary"}
    data = {"elements": [{"type": "way", "tags": road}, {"type": "node", "id": 1}]}
    assert AUSTRALIA.usual is None and usual_roads.with_usual(road, None) is road and usual_roads.on(data, None) is data
    got = usual_roads.on(data, BRITAIN.usual)
    assert got["elements"][0]["tags"][WIDTH] == "5" and got["elements"][1] == {"type": "node", "id": 1}
    assert data["elements"][0]["tags"] == {"highway": "tertiary"}


def test_a_narrow_road_is_one_lane_with_no_lines_and_a_wide_one_has_its_own():
    tags = [usual(highway="unclassified"), usual(highway="primary"), usual(highway="tertiary", surface="gravel"),
            {"highway": "tertiary"}]
    narrow, wide, loose, australian = (section.run_sections([t], [5000.0])[0] for t in tags)
    assert (narrow.width_m, narrow.lines, narrow.bare) == (3.5, NONE, True)
    assert (wide.width_m, wide.lines, wide.bare) == (6.7, EDGED, False)
    assert loose.lines == australian.lines == ""
    # Not Australia's lane widths, so no Australian road survey may set them.
    assert np.isnan(section.lane_width(tags[1], "class", False)) and section.lane_width(tags[3], "class", False) > 2


def codes(*lines):
    return np.array([usual_roads.KINDS.index(k) for k in lines])


def test_edge_lines_are_painted_where_the_country_has_them():
    sec = {"half_left": np.ones(5), "own_lines": codes("", NONE, CENTRE, EDGED, BROKEN)}
    assert mesh_stage._no_edges(sec, BRITAIN).tolist() == [False, True, True, False, True]
    assert mesh_stage._no_edges(sec | {"bare": np.arange(5) == 0}, BRITAIN).tolist() == [True, True, True, False, True]
    assert not mesh_stage._no_edges({"half_left": np.ones(4)}, AUSTRALIA).any()
    # France's are broken lines, which `core.centre_lines` paints, so the road's texture has none.
    assert mesh_stage._no_edges(sec, FRANCE).tolist() == [False, True, True, True, True]
    assert EDGED in mesh_stage._broken_edges(FRANCE) and mesh_stage._broken_edges(GERMANY) == (BROKEN,)


def test_no_curve_markers_on_a_lane_with_no_lines():
    sec, c = {"own_lines": codes(NONE, CENTRE)}, {"s": np.arange(2.0)}
    assert mesh_stage._no_cams([], c, sec, BRITAIN)["no_cams"].tolist() == [True, False]
    assert mesh_stage._no_cams([], c, sec, AUSTRALIA) == {} == mesh_stage._no_cams([], c, {}, BRITAIN)


def test_limits_in_either_unit():
    assert usual_roads.limit_kmh({"maxspeed": "50"}) == 50.0
    assert usual_roads.limit_kmh({"maxspeed": "50 mph"}) == pytest.approx(80.4672)
    assert usual_roads.limit_kmh({"maxspeed": "national"}) is None is usual_roads.limit_kmh({})
    assert usual_roads.out_of_town({"maxspeed": "50 mph"}) and not usual_roads.out_of_town({"maxspeed": "40 mph"})



def test_a_60_km_h_road_is_out_of_town_where_it_has_no_lights_or_footpaths():
    pass_road = {"highway": "primary", "maxspeed": "60", "sidewalk": "no"}
    assert usual_roads.out_of_town(pass_road)
    assert not usual_roads.out_of_town(pass_road | {"lit": "yes"}) and not usual_roads.out_of_town(pass_road | {"sidewalk": "right"})
    assert not usual_roads.out_of_town(pass_road | {"maxspeed": "50"}) and usual_roads.out_of_town(pass_road | {"maxspeed": "70", "lit": "yes"})
