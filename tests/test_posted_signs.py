"""A road authority's own signs (`core.posted_signs`), their mirror, and Victoria's speed signs."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import config, regions
from mapcreator.core import combined, furniture, posted_signs
from mapcreator.core.posted_signs import Board, Posted, Sign
from mapcreator.pipeline import mesh_stage
from mapcreator.providers import posted_signs as mirror
from mapcreator.providers.vic import speed_signs as vic
from tests.test_furniture import FRAME, road

N = 1001
R = road(np.zeros(N))  # heading east from the origin
S, XY, H = R["s"], R["xy"], R["heading"]
EAST, WEST, NORTH = 90.0, 270.0, 0.0


def sign(x, y, faces=WEST, *, value=60, side=None, kind="speed", oid="1", **kw):
    return Sign(oid, (x, y), kind, value, faces, side, **kw)


def placed(*signs, others=()):
    return [(q.station, q.side, q.facing) for q in posted_signs.match(signs, S, XY, H, others)]


# -- matching --------------------------------------------------------------------------------------------------------

def test_a_sign_is_read_by_the_traffic_coming_at_its_face_and_stands_on_its_own_side():
    assert placed(sign(300, 6)) == [(300, "L", 1)]  # facing west: read by eastbound traffic, on their left
    assert placed(sign(300, -6, EAST)) == [(300, "R", -1)]
    assert placed(sign(300, -6)) == [(300, "R", 1)]  # on the eastbound traffic's right


def test_the_side_recorded_is_the_reader_s_and_wins_over_the_point():
    assert placed(sign(300, 1, side="right")) == [(300, "R", 1)]
    assert placed(sign(300, 1, EAST, side="left")) == [(300, "R", -1)]
    assert placed(sign(300, 1, EAST, side="right")) == [(300, "L", -1)]
    assert placed(sign(300, 5, side="both")) == [(300, "L", 1), (300, "R", 1)]


def test_a_sign_across_the_road_too_far_off_or_past_an_end_isn_t_the_route_s():
    assert placed(sign(300, 6, NORTH), sign(300, posted_signs.MATCH_M + 1), sign(-3, 5), sign(1005, 5)) == []
    assert placed(sign(300, 6, WEST + 40)) == [(300, "L", 1)]  # bearings are rounded to 45 degrees


def test_without_a_bearing_the_side_of_the_road_says_whom_it_faces_unless_another_road_is_nearer():
    assert placed(sign(300, 6, None), sign(400, -6, None)) == [(300, "L", 1), (400, "R", -1)]
    assert placed(sign(300, 0.5, None)) == []
    side_road = shapely.LineString([(300, 0), (300, 80)])
    assert placed(sign(303, 9, None), others=[side_road]) == []
    assert placed(sign(303, 9, WEST), others=[side_road]) == [(303, "L", 1)]  # its face says which road


def test_one_known_to_be_on_its_reader_s_right_stands_only_beside_a_one_way_road():
    median = [sign(300, -6, None, side="right"), sign(400, 6, None, side="right")]
    assert placed(*median) == []  # whose it is can't be told
    got = posted_signs.match(median, S, XY, H, oneway=np.ones(N, bool))
    assert [(q.station, q.side, q.facing) for q in got] == [(300, "R", 1)]  # the other is the other carriageway's


# -- speed signs -----------------------------------------------------------------------------------------------------

def boards(*signs, limits=None, back=None):
    fwd = np.full(N, 60.0) if limits is None else limits
    return posted_signs.speed_boards(posted_signs.match(signs, S, XY, H), S, fwd, fwd if back is None else back)


def test_a_sign_without_a_value_takes_the_zone_s_limit_for_its_own_traffic_or_is_left_out():
    out, count = boards(sign(300, 6, value=None), sign(400, -6, EAST, value=None, oid="2"), back=np.full(N, 80.0))
    assert [(b.station, b.value) for b in out] == [(300, 60), (400, 80)]
    out, count = boards(sign(300, 6, value=None), limits=np.full(N, np.nan))
    assert out == [] and count["no_value"] == 1


def test_signs_at_the_ends_other_kinds_and_repeats_are_left_out_and_differing_ones_counted():
    out, count = boards(sign(30, 6), sign(980, 6, oid="2"), sign(300, 6, oid="3"), sign(303, 5, oid="4"),
                        sign(500, 6, value=80, oid="5", board=(0.9, 1.2)), sign(600, 6, kind="stop", oid="6"))
    assert [(b.station, b.value, b.size) for b in out] == [(300, 60, (0.6, 0.8)), (500, 80, (0.9, 1.2))]
    assert count == {"signs": 2, "at_ends": 2, "no_value": 0, "repeated": 1, "differ": 1, "undecided": 0}


def draw(limits, posted=None):
    return furniture.furniture(S, XY, R["z"], H, R["curvature"], R["half_l"], R["half_r"], R["slope_l"], R["slope_r"],
                               R["superelevation"], limits, FRAME, posted=posted)


def test_real_signs_replace_the_made_up_ones_near_them_facing_the_same_way():
    limits = np.where(S < 500, 60.0, 80.0)  # made up: two at the change, one near each start
    assert draw(limits)[1]["speed_signs"] == 4
    none = np.zeros(N, bool)
    real = [Board(520, "L", 1, "speed", 80, (0.6, 0.8))]
    assert draw(limits, (real, none))[1]["speed_signs"] == 4  # the forward one at 500 m gives way to it
    assert draw(limits, ([], none))[1]["speed_signs"] == 4
    # Each sign's place is given, for what's put up after it to keep clear of.
    posts = np.array(draw(limits, (real, none))[1]["sign_posts"])
    assert posts.shape == (4, 2) and np.abs(posts[:, 0] - S[520]).min() < 1.0


def test_where_the_record_is_complete_no_sign_is_made_up():
    limits = np.where(S < 500, 60.0, 80.0)
    _, info, tex = draw(limits, ([Board(200, "L", 1, "area", 40, (0.6, 1.0))], np.ones(N, bool)))
    assert info["speed_signs"] == 1 and "area_40" in tex.cells and info["speed_limits"] == [60, 80]
    assert draw(limits, ([], S < 600))[1]["speed_signs"] == 1  # only the one near the far end is outside it


def test_without_real_signs_nothing_changes():
    limits = np.where(S < 500, 60.0, 80.0)
    a, b = draw(limits), draw(limits, None)
    assert all(np.array_equal(p.positions, q.positions) for p, q in zip(a[0], b[0])) and a[1] == b[1]


# -- the mirror and Victoria's file -----------------------------------------------------------------------------------

def feature(oid=1, x=145.0, y=-37.8, **kw):
    p = {"speed_sign_id": str(oid), "sign_type": "Standard Speed Limit", "speed": "60", "bearing": "270",
         "side_of_road": "Left", "sign_size": "R4-1B (600 x 800)", "speed_sign_change_request_status": "Closed",
         "date_sign_removed": None, "variable_time_1_from": None, "variable_calendar_type": None} | kw
    return {"type": "Feature", "properties": p, "geometry": {"type": "Point", "coordinates": [x, y]}}


def text(*features):
    return ["{", '"type": "FeatureCollection",', '"features": [', *(json.dumps(f) + "," for f in features), "]", "}"]


def test_a_feature_is_read_as_a_sign_and_part_time_ones_are_left_out():
    assert vic.sign_from(feature()) == Sign("1", (145.0, -37.8), "speed", 60, 270.0, "left", (0.6, 0.8))
    area = vic.sign_from(feature(sign_type="Speed Limit AREA", sign_size=None, bearing=None, side_of_road="Both"))
    assert (area.kind, area.board, area.faces, area.side) == ("area", None, None, "both")
    for change in ({"sign_type": "Electronic Speed Limit Sign"}, {"variable_calendar_type": "School"},
                   {"variable_time_1_from": "08:00"}, {"date_sign_removed": "2020-01-01"}, {"speed": None},
                   {"speed_sign_change_request_status": "Installation Pending"}, {"sign_type": "END Speed Limit AREA"}):
        assert vic.sign_from(feature(**change)) is None
    assert vic.sign_from(feature() | {"geometry": None}) is None


def test_a_file_cut_short_or_in_another_form_leaves_the_old_mirror(tmp_path):
    path = tmp_path / "signs.sqlite"
    path.write_text("old")
    for lines in (text(feature())[:-1], ["{", "}"]):
        with pytest.raises(ValueError):
            mirror.write_mirror(path, vic.signs(lines), {}, epsg=4326, source=vic.SOURCE)
        assert path.read_text() == "old"


def test_the_newest_file_is_the_one_changed_last():
    files = [{"format": "GeoJSON", "name": "October", "last_modified": "2026-11-09"},
             {"format": "GeoJSON", "name": "November", "last_modified": "2026-12-10"},
             {"format": "PDF", "name": "notes", "last_modified": "2026-12-24"}]
    assert vic.newest({"result": {"resources": files}})["name"] == "November"


@pytest.fixture
def mirrored(tmp_path):
    path = tmp_path / "signs.sqlite"
    n = mirror.write_mirror(path, vic.signs(text(feature(), feature(2, 145.3), feature(3, sign_type="Shared Zone"))),
                            {"url": vic.PORTAL}, epsg=vic.MIRROR_EPSG, source=vic.SOURCE)
    assert n == 2
    return str(path)


def settings(**kw):
    return SimpleNamespace(**{**vars(config.load()), "vic_speed_signs": "", **kw})


def test_the_mirror_is_read_by_box_in_the_route_s_crs_with_victoria_complete(mirrored):
    x, y = regions.australia(55).to_xy().transform(145.0, -37.8)
    got = regions.australia(55).posted_signs([(x - 50, y - 50, x + 50, y + 50)], settings(vic_speed_signs=mirrored))
    (one,) = got.signs
    assert one.source == "VICTORIA" and one.xy == pytest.approx((x, y), abs=0.01) and one.board == (0.6, 0.8)
    assert posted_signs.complete_at([(x, y), (x, y + 500_000)], got.complete).tolist() == [True, False]
    assert got.complete_rules is None  # its stop and give way signs stay OpenStreetMap's


def test_no_mirror_or_another_state_gives_none(mirrored):
    x, y = regions.australia(55).to_xy().transform(145.0, -37.8)
    assert regions.australia(55).posted_signs([(x, y, x + 1, y + 1)], settings()) is None
    x, y = regions.australia(56).to_xy().transform(153.0, -27.5)
    assert regions.australia(56).posted_signs([(x, y, x + 1, y + 1)], settings(vic_speed_signs=mirrored)) is None


def test_the_build_credits_the_signs_it_draws_and_a_mirror_it_can_t_read_leaves_the_made_up_ones(caplog):
    c, limits = {"s": S, "xy": XY, "heading": H}, np.full(N, 60.0)

    def region(source):
        return SimpleNamespace(posted_signs=source, posted_signs_attributions={"VICTORIA": vic.ATTRIBUTION})

    def down(boxes, settings):
        raise OSError("no file")

    got = Posted([sign(300, 6, source="VICTORIA")], shapely.box(-10, -10, 2000, 10))
    (drawn, complete), stats, credits = mesh_stage._posted_signs(region(lambda *a: got), None, c, [], limits, limits)
    assert len(drawn) == 1 and complete.all() and stats["signs"] == 1 and credits == [vic.ATTRIBUTION]
    assert mesh_stage._posted_signs(region(down), None, c, [], limits, limits) == (None, {"state": "unavailable"}, [])
    assert "unavailable" in caplog.text
    assert mesh_stage._posted_signs(region(lambda *a: None), None, c, [], limits, limits) == (None, None, [])


def test_own_signs_beside_ones_made_up_from_osm_s_limits_go_in_the_track_s_combined_data(tmp_path):
    limits, none = np.where(S < 500, 60.0, 80.0), np.zeros(N, bool)
    drawn, _ = posted_signs.speed_boards(
        posted_signs.match([sign(520, 6, value=80, source="VICTORIA")], S, XY, H), S, limits, limits)
    info = draw(limits, (drawn, none))[1]
    assert len(info["made_up_speed_signs"]) == info["speed_signs"] - 1 == 3
    c = {"s": S, "xy": XY}
    here = SimpleNamespace(posted_signs_attributions={"VICTORIA": vic.ATTRIBUTION})

    def written(boards, made_up):
        items = mesh_stage._combined_signs(here, c, boards, made_up, [])
        return combined.write(tmp_path, "speed_signs", items, regions.australia(55).to_lonlat())

    assert written(drawn, info["made_up_speed_signs"])
    assert not written(drawn, [])  # the authority's alone owe OSM nothing
    drawn = [replace(drawn[0], borrowed=True)]  # but one that reads OSM's limit does
    assert written(drawn, [])
