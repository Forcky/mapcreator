"""The ACT's own road signs (`providers.act.road_signs`): their codes, which way they face, and the mirror."""

from dataclasses import replace

import pytest
import shapely

from mapcreator import config
from mapcreator.providers.act import assets
from mapcreator.providers.act import road_signs as rs
from mapcreator.regions import australia

X, Y = 693000.0, 6090000.0  # Canberra, in the layers' own CRS
E, N = assets.to_road_frame([(X, Y)])[0]


def at(x, y):
    """A place `x` east and `y` north of (X, Y), in the mirror's CRS."""
    return tuple(assets.to_road_frame([(X + x, Y + y)])[0])


def line(*pts):
    return shapely.LineString([at(*p) for p in pts])


# A main road heading east, a side road joining it from the south at 500 m, and one that bends left at its east end.
ROADS = rs.Roads([line((0, 0), (500, 0)), line((500, 0), (1000, 0)), line((500, -300), (500, 0)),
                  line((1000, 0), (1100, 0), (1150, 50), (1160, 150))])


def post(codes, x, y, where="MAIN ROAD VERGE", state="ACTIVE", oid=1):
    return {"attributes": {"OBJECTID": oid, "SIGN_BLADE_CODES": codes, "LOCATION": where, "OPERATIONAL_STATE": state},
            "geometry": {"x": X + x, "y": Y + y}}


def signs(*features):
    return rs.signs_from(features, ROADS)


def test_codes_are_read_with_what_their_signs_say():
    assert rs.blades("W5-10, W8-2(20),R2-6(L)") == [("W5-10", ""), ("W8-2", "20"), ("R2-6(L)", "")]
    assert rs.blades("R5-23/1,G5-1(SS)") == [("R5-23/1", ""), ("G5-1", "SS")] and rs.blades(None) == []


def test_a_sign_faces_the_traffic_that_has_it_on_the_left():
    (a,), (b,) = signs(post("R4-1(80)", 200, 6)), signs(post("R4-1(80)", 200, -6))
    assert (a.kind, a.value) == ("speed", 80)
    assert a.faces == pytest.approx(270, abs=1.5) and b.faces == pytest.approx(90, abs=1.5)  # eastbound, westbound
    assert signs(post("R4-1(80)", 200, 0.5))[0].faces is None and signs(post("R4-1(80)", 200, 40))[0].faces is None


def test_a_sign_to_give_way_faces_the_road_with_a_junction_ahead():
    (s,) = signs(post("R1-2", 494, -8))  # nearer the side road; on the left of the main road's westbound traffic too
    assert s.kind == "R1-2" and s.faces == pytest.approx(180, abs=1.5)
    (s,) = signs(post("R1-2", 491, -6))  # nearer the main road, whose traffic has passed the junction
    assert s.faces == pytest.approx(180, abs=1.5)
    assert signs(post("R1-2", 200, 6), post("R1-1", 494, -8, "MAIN ROAD MEDIAN")) == []  # whose they are can't be told


def test_a_median_s_sign_is_on_its_reader_s_right():
    (s,) = signs(post("R4-1(60)", 200, -6, "MAIN ROAD MEDIAN"))
    assert (s.side, s.faces) == ("right", None)


def test_a_curve_sign_bends_as_the_road_ahead_does():
    assert [s.kind for s in signs(post("W1-3, W8-2(45)", 1020, 6))] == ["W1-3(L)", "W8-2"]
    assert signs(post("W8-2(45)", 1020, 6))[0].text == "45 km/h"
    assert signs(post("W1-3", 200, 6)) == []  # straight ahead


def test_two_limits_on_one_post_face_opposite_ways_and_take_the_road_s():
    a, b = signs(post("R4-1(60),R4-1(80)", 200, 6))
    assert a.value is None and b.value is None and abs(a.faces - b.faces) == pytest.approx(180, abs=0.2)


def test_part_time_limits_and_signs_that_arent_the_road_s_are_left_out():
    assert signs(post("R4-8(40), R4-1(40)", 200, 6), post("R4-1(60), R9-1", 200, 6), post("G5-1, R5-35", 200, 6),
                 post("R4-1(60)", 200, 6, state="REMOVED"), post("W8-2", 200, 6), post(None, 200, 6)) == []


def test_the_region_reads_and_credits_them(tmp_path):
    path = tmp_path / "act.sqlite"
    assets.write_mirror(path, signs=signs(post("R4-1(80), W8-2(45)", 200, 6), post("R1-1", 494, -8, oid=2)))
    s = replace(config.load(), act_assets=str(path), vic_speed_signs="", wa_road_signs="")
    region = australia(55)
    got = region.posted_signs([(E, N - 50, E + 300, N + 50)], s)
    assert [(r.kind, r.value, r.text, r.source) for r in got.signs] == [("speed", 80, None, "ACT"),
                                                                        ("W8-2", None, "45 km/h", "ACT")]
    assert got.signs[0].xy == pytest.approx(at(200, 6)) and got.complete is None and got.complete_rules is None
    a = region.posted_signs_attributions["ACT"]
    assert a.licence == "CC BY 4.0" and a.redistributable and a.holder == "© Australian Capital Territory"
    assert region.posted_signs([(E, N - 50, E + 300, N + 50)], replace(s, act_assets="")) is None
