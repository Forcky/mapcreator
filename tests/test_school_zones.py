"""The signs at school zones (`core.school_zones`): which tags are one, where its signs stand, what they say, and how they
reach a build."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from mapcreator import regions
from mapcreator.core import posted_signs, school_zones, sign_boards
from mapcreator.core.posted_signs import Sign
from mapcreator.core.scene import LocalFrame
from mapcreator.core.school_zones import BEGIN, END, LIMIT
from mapcreator.core.signals import _Road
from mapcreator.pipeline import mesh_stage, route_stage, track_stage

NSW = "40 @ (Mo-Fr 08:00-09:30,14:30-16:00; PH off; SH off)"
N = 2001
S = np.arange(N, dtype=float)
XY = np.column_stack([S, np.zeros(N)])  # heading east


def ways(*parts):
    """The runs (their tags) and each station's: `parts` are the first station and the tags of each."""
    runs = [{"tags": t} for _, t in parts]
    run = np.zeros(N, int)
    for k, (at, _) in enumerate(parts):
        run[at:] = k
    return runs, run


ZONE = ways((0, {}), (800, {school_zones.TAG: NSW}), (1200, {}))


def plan(zone=ZONE, limit=50.0, back=None, **kw):
    limits = np.full(N, limit) if np.ndim(limit) == 0 else limit
    return [(p.sign.kind, p.station, p.side, p.facing, p.sign.value)
            for p in school_zones.plan(*zone, S, XY, limits, back, **kw)]


# -- the tag -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tag, limit, lines", [
    (NSW, 40, ["8-9:30 AM", "2:30-4 PM"]),
    ("40 @ (Mo-Fr 07:00-09:00, 14:00-16:00; PH off; SH off)", 40, ["7-9 AM", "2-4 PM"]),
    ("40 @ (Mo-Fr 07:00-09:00,14:00-16:00; SH,PH off)", 40, ["7-9 AM", "2-4 PM"]),
    ("60 @ (Mo-Fr 08:00-09:30,14:30-16:00)", 60, ["8-9:30 AM", "2:30-4 PM"]),
    ("40@(Mo-Fr 7:00-17:00; PH off; SH off)", 40, ["7 AM-5 PM"])])
def test_a_limit_for_the_school_day_s_hours_is_a_school_zone(tag, limit, lines):
    got = school_zones.read(tag)
    assert (got.limit, got.lines) == (limit, lines)


@pytest.mark.parametrize("tag", [
    None, "", "40", "40 @ (07:00-19:00)", "80 @ (Jun-Oct)", "40 @ (Mo-Fr 08:00-21:00; Sa,Su 08:00-17:00)",
    "40 @ (Mo-Fr 07:00-19:00; PH off)", "60 @ (Mo-Fr 15:00-15:30; PH off; SH off)", "40 @ (Mo-Sa 08:00-16:00)",
    "40 @ (Mo-Fr 08:00-09:30,09:00-16:00)", "40 @ (Mo-Fr 08:00-09:30,14:30-16:00", "40 @ (Mo-Fr)",
    "100 @ (Mo-Fr 08:00-16:00)", "40 @ (Mo-Fr 08:00-09:30,14:30-16:00; SH Mo-Fr off)", "none @ (wet)"])
def test_another_limit_for_some_hours_isn_t(tag):
    assert school_zones.read(tag) is None


def test_the_route_stage_keeps_the_tag():
    assert school_zones.TAG in route_stage.KEEP_TAGS


# -- where the signs stand ---------------------------------------------------------------------------------------------

def test_each_way_has_a_sign_where_the_zone_begins_and_the_usual_limit_where_it_ends():
    assert plan() == [(BEGIN, 800, "L", 1, 40), (LIMIT, 1199, "L", 1, 50), (BEGIN, 1199, "R", -1, 40), (LIMIT, 800, "R", -1, 50)]
    p = school_zones.plan(*ZONE, S, XY, np.full(N, 50.0))[0]
    assert p.sign.text == "8-9:30 AM|2:30-4 PM" and p.sign.board == school_zones.SMALL_M
    assert school_zones.plan(*ZONE, S, XY, np.full(N, 80.0))[0].sign.board == school_zones.LARGE_M


def test_in_new_south_wales_it_ends_with_its_own_sign():
    assert [q for q in plan(end_signs=lambda xy: True) if q[3] > 0] == [(BEGIN, 800, "L", 1, 40), (END, 1199, "L", 1, 50)]
    assert plan(limit=np.nan, end_signs=lambda xy: True)[1] == (END, 1199, "L", 1, None)
    assert school_zones.plan(*ZONE, S, XY, np.full(N, np.nan), end_signs=lambda xy: True)[1].sign.board == school_zones.BARE_M


def test_the_limit_past_the_zone_is_the_one_there_and_none_is_put_up_beside_a_speed_sign():
    limits = np.where(S >= 1200, 80.0, 60.0)
    assert plan(limit=limits)[1] == (LIMIT, 1199, "L", 1, 80)
    kinds = [q[0] for q in plan(limit=limits, speed=[(1210, "L"), (800, "L")])]
    assert kinds == [BEGIN, BEGIN, LIMIT]  # the one at 800 faces the other traffic
    assert [q[0] for q in plan(limit=np.nan)] == [BEGIN, BEGIN]  # not known: none


def test_no_signs_for_traffic_that_isn_t_there_nor_at_the_route_s_ends():
    assert [q[3] for q in plan(oneway=np.ones(N, bool))] == [1, 1]
    assert [q[:2] for q in plan(ways((0, {school_zones.TAG: NSW}), (400, {})))] == [(LIMIT, 399), (BEGIN, 399)]


def test_a_junction_s_short_way_doesn_t_cut_a_zone_and_a_scrap_isn_t_one():
    tag = {school_zones.TAG: NSW}
    cut = ways((0, {}), (800, tag), (1000, {}), (1020, tag), (1200, {}))
    assert school_zones.zones(*cut, S) == [(800, 1199, school_zones.read(NSW))]
    apart = ways((0, {}), (800, tag), (900, {}), (1000, tag), (1200, {}))
    assert [z[:2] for z in school_zones.zones(*apart, S)] == [(800, 899), (1000, 1199)]
    assert school_zones.zones(*ways((0, {}), (800, tag), (840, {})), S) == []
    other = {school_zones.TAG: NSW.replace("08:00", "08:30")}
    assert len(school_zones.zones(*ways((0, {}), (800, tag), (1000, other), (1200, {})), S)) == 2


# -- as built ------------------------------------------------------------------------------------------------------------

def test_the_signs_are_built_beside_the_road_facing_their_traffic():
    e, flat = np.full(N, 3.5), np.zeros(N)
    placed = school_zones.plan(*ZONE, S, XY, np.full(N, 50.0))
    out = sign_boards.build(sign_boards.named(placed), _Road(S, XY, flat, flat, e, e, flat, flat), LocalFrame(0.0, 0.0, 0.0))
    assert (out.stats["boards"], out.stats["posts"]) == (4, 4)
    assert set(out.stats["by_face"]) == {"school_40_8-9:30 AM|2:30-4 PM", "limit_50"}
    assert all(mesh_stage._at_school(r) for r in out.records) and len({r["id"] for r in out.records}) == 4
    first = next(r for r in out.records if r["station"] == 800 and r["side"] == "L")
    assert first["n"] > 3.5 and first["facing"] == 1


def test_the_faces_say_the_limit_and_the_hours():
    def said(kind, value, board, text=None):
        return [w[-1] for w in sign_boards.face_of(Sign("1", (0, 0), kind, value=value, board=board, text=text)).words]

    assert said(BEGIN, 40, school_zones.SMALL_M, "7-9 AM|2-4 PM") == ["SCHOOL ZONE", "40", "7-9 AM", "2-4 PM", "SCHOOL", "DAYS"]
    assert said(END, 60, school_zones.SMALL_M) == ["END SCHOOL ZONE", "60"]
    assert said(END, None, school_zones.BARE_M) == ["END SCHOOL", "ZONE"]
    assert said(LIMIT, 60, school_zones.LIMIT_M) == ["60"]


def test_the_posts_beside_the_route_are_found_by_side():
    c = {"xy": XY, "heading": np.zeros(N)}
    assert mesh_stage._beside_route([(500.2, 5.0), (900.0, -5.0)], c) == [(500, "L"), (900, "R")]
    assert mesh_stage._beside_route([], c) == []


def test_new_south_wales_alone_has_the_sign_for_a_zone_s_end():
    for lon, lat, inside in ((151.2, -33.9, True), (149.13, -35.3, False), (153.0, -27.5, False), (145.0, -37.8, False)):
        region = regions.australia(55 if lon < 150 else 56)
        assert region.school_zone_end_signs(region.to_xy().transform(lon, lat)) is inside


def test_they_re_credited_to_openstreetmap_and_the_track_says_what_s_estimated(tmp_path):
    region = regions.australia(56)
    e, n = region.to_xy().transform(151.2, -33.9)
    real = [{"id": f"{BEGIN} 800 L", "station": 800, "side": "L", "facing": 1, "faces": ["school_40"], "e": e, "n": n}]
    item, = mesh_stage._combined_boards(region, [], real, posted_signs.Posted([], None))
    assert item.credits[0].holder == "© OpenStreetMap contributors"
    (tmp_path / mesh_stage.STAGE).mkdir()
    (tmp_path / mesh_stage.STAGE / mesh_stage.SIGN_BOARDS).write_text(json.dumps({"school_zones": 2}))
    work = SimpleNamespace(root=tmp_path, read_json=lambda stage, name: json.loads((tmp_path / stage / name).read_text()))
    assert track_stage._sign_notes(work) == [school_zones.ATTRIBUTION_NOTE]
