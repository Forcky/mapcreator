"""The signs a road authority records one by one, other than speed signs (`core.sign_boards`), and Western Australia's
(`providers.wa.road_signs`)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import regions
from mapcreator.core import posted_signs, sign_boards, signals
from mapcreator.core.posted_signs import AREA, SPEED, Sign, plain_code
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.wa import road_signs as wa

N = 401
S = np.arange(N, dtype=float)
XY = np.column_stack([S, np.zeros(N)])  # heading east
H = np.zeros(N)
EAST, WEST, NORTH, SOUTH = 90.0, 270.0, 0.0, 180.0
SIDE = np.array([[200.0, 0.0], [200.0, -60.0]])  # a side road leaving to the south


def sign(kind, x, y, faces=WEST, oid=None, **kw):
    return Sign(oid or f"{kind}@{x}", (x, y), kind, faces=faces, **kw)


def sort_out(*signs, sides=None, **kw):
    return sign_boards.sort_out(signs, S, XY, H, sides or {}, **kw)


def keys(boards):
    return [(b.placed.station, b.placed.side, b.placed.facing, [f.key for f, _ in b.faces]) for b in boards]


# -- codes and faces -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("code, plain", [
    ("R4-1B", "R4-1"), ("R2-6A(L)", "R2-6(L)"), ("W8-17-1", "W8-17-1"), ("W6-3B-NEW", "W6-3"), ("MR-GS-3C(R)", "MR-GS-3(R)"),
    ("W2-4Z(L)", "W2-4(L)"), ("r1-2b ", "R1-2"), ("R6-10-2A", "R6-10-2"), (None, ""), ("STREET NAME", "")])
def test_a_code_is_read_without_its_size(code, plain):
    assert plain_code(code) == plain


def test_a_plate_says_what_its_record_does_or_isn_t_drawn():
    def key(kind, text):
        f = sign_boards.face_of(Sign("1", (0, 0), kind, text=text))
        return f and f.key

    assert key("W8-2", "35 KM/H") == key("W8-2", "35") == "advisory_35"
    assert key("W8-2", None) is key("W8-2", "Panel No 2") is key("W8-2", "37 KM/H") is None
    assert key("W8-5", "300M") == "distance_300" and key("W8-17-1", "NEXT 3KM") == "next_3 km"
    assert key("MR-GS-3(L)", "Masonmill Rd") == "name_MASONMILL RD"
    assert key("MR-GS-4", "PANEL NO 2") is key("MR-GS-4", "MIW 8117") is None
    assert key("W5-50", None) is None  # a design not drawn here


def test_every_face_is_in_its_texture_with_ink_on_it():
    faces = {f.key: (f, f.size) for f in sign_boards._FACES.values()}
    tex = sign_boards.atlas(list(faces.values()))
    img = np.asarray(tex.image, float)
    h, w = img.shape[:2]
    for key in faces:
        u0, v0, u1, v1 = tex.cells[key]
        assert 0 <= u0 < u1 <= 1 and 0 <= v0 < v1 <= 1
        cell = img[round(v0 * h):round(v1 * h), round(u0 * w):round(u1 * w)]
        assert cell.std() > 8, key
    left, right = (tex.cells[f"curve_{x}"] for x in "LR")
    assert left != right


# -- which signs -----------------------------------------------------------------------------------------------------

def test_a_post_s_boards_stay_together_the_sign_above_its_plate():
    boards, _ = sort_out(sign("W8-2", 150, 6, oid="p/1", post="p", text="45"), sign("W1-3(L)", 150, 6, oid="p/2", post="p"))
    assert keys(boards) == [(150, "L", 1, ["curve_L", "advisory_45"])]


def test_a_plate_alone_a_sign_not_drawn_and_one_at_an_end_are_left_out_and_counted():
    boards, count = sort_out(sign("W8-2", 150, 6, text="45"), sign("R2-4", 160, 6), sign("W3-3", 20, 6),
                             sign("speed", 200, 6))
    assert boards == [] and count == {"at_ends": 1, "not_drawn": 1, "not_drawn_by_kind": {"R2-4": 1}, "plates_alone": 1}


def test_a_side_road_s_sign_is_its_own_and_only_where_its_mouth_is_drawn():
    stop = sign("R1-1", 195, -12, faces=SOUTH)  # facing out along the side road, on the left of its traffic coming in
    assert sort_out(stop)[0] == []
    (b,), _ = sort_out(stop, sides={7: SIDE})
    assert (b.junction, b.d_m, b.placed.side, b.placed.facing) == (7, 12.0, "R", -1)


def test_a_sign_to_give_way_nearer_another_road_or_on_a_highway_isn_t_the_route_s():
    slip = shapely.LineString([(150, 0), (170, 6), (200, 12)])
    s = sign("R1-2", 175, 9)
    assert len(sort_out(s)[0]) == 1
    assert sort_out(s, others=[slip])[0] == []
    assert sort_out(s, no_yield=np.ones(N, bool))[0] == []


def test_on_a_one_way_road_a_sign_facing_the_other_way_is_the_other_carriageway_s():
    s = sign("W3-3", 150, -9, faces=EAST)
    assert keys(sort_out(s)[0]) == [(150, "R", -1, ["signals_ahead"])]
    assert sort_out(s, oneway=np.ones(N, bool))[0] == []


def test_the_kinds_replaced_go_only_where_the_list_is_complete():
    doc = {"signs": [{"kind": "stop", "xy": [10, 0]}, {"kind": "stop", "xy": [900, 0]}, {"kind": "one_way", "xy": [10, 0]}],
           "zebras": [1]}
    got = sign_boards.without_replaced(doc, shapely.box(0, -50, 100, 50))
    assert got["signs"] == doc["signs"][1:] and got["zebras"] == [1]
    assert sign_boards.without_replaced(doc, None) is doc


# -- putting them up -------------------------------------------------------------------------------------------------

def make_road():
    half, slope = np.full(N, 3.5), np.zeros(N)
    return signals._Road(S, XY, np.zeros(N), H, half, half, slope, slope)


def build(boards, **kw):
    return sign_boards.build(boards, make_road(), LocalFrame(0.0, 0.0, 0.0), **kw)


def test_boards_stand_on_the_verge_facing_their_traffic_the_plate_below():
    boards, _ = sort_out(sign("W1-3(L)", 150, 6, oid="p/1", post="p"), sign("W8-2", 150, 6, oid="p/2", post="p", text="45"))
    out = build(boards)
    (r,) = out.records
    assert (r["e"], r["n"]) == (150.0, 4.5) and out.stats["boards"] == 2 and out.stats["posts"] == 1
    faces = [m for m in out.meshes if m.material == sign_boards.RETRO_MATERIAL]
    normals = np.concatenate([m.normals for m in faces])
    assert np.allclose(normals, [-1, 0, 0], atol=1e-6)  # AC's x is east: back at the traffic heading east
    top = max(m.positions[:, 1].max() for m in faces)
    assert 2.8 < top < sign_boards.POST_TOP_M
    assert min(m.positions[:, 1].min() for m in faces) > 1.4 - 0.2  # the plate's lower edge, on a falling verge
    assert [m.name for m in out.meshes if m.name.startswith("1WALL")]


def test_a_board_moves_clear_of_a_mouth_and_of_other_signs_or_isn_t_put_up():
    boards, _ = sort_out(sign("W3-3", 150, 6))
    blocked = {"L": (S > 145) & (S < 160), "R": np.zeros(N, bool)}
    assert build(boards, blocked=blocked).records[0]["e"] == 145.0  # upstream first
    assert build(boards, speed=[(150, "L")]).records[0]["e"] == 148.0
    assert build(boards, standing=[(150.0, 4.5)]).records[0]["e"] == 148.0
    out = build(boards, blocked={"L": np.ones(N, bool), "R": np.zeros(N, bool)})
    assert out.meshes == [] and out.stats["left_out"] == 1 and out.records[0]["left_out"] == "no_clear_place"


def test_a_side_road_s_board_stands_beside_it_facing_out():
    boards, _ = sort_out(sign("R1-1", 195, -12, faces=SOUTH), sides={7: SIDE})
    mouth = SimpleNamespace(line=SIDE, half_m=3.0)
    out = build(boards, mouths={7: mouth}, height=lambda e, n: np.zeros(len(e)))
    (r,) = out.records
    assert r["junction"] == 7 and r["e"] < 200 - 3 and r["n"] == -12.0
    n = np.concatenate([m.normals for m in out.meshes if m.material == sign_boards.RETRO_MATERIAL])
    assert np.allclose(n, [0, 0, 1], atol=1e-6)  # south


# -- Western Australia's ---------------------------------------------------------------------------------------------

LON, LAT = 116.0, -32.0
M = 1 / 111_195.0  # degrees of latitude in a metre


def limit(value, a, b, way="Single", x=0.0):
    """A stretch of road H1 running north, `a` to `b` km along, `x` metres east."""
    return {"properties": {"ROAD": "H1", "CWY": way, "START_SLK": a, "END_SLK": b, "SPEED_LIMIT": value},
            "geometry": {"type": "LineString", "coordinates": [[LON + x * M / 0.848, LAT + 1000 * k * M] for k in (a, b)]}}


ROADS = wa.Roads([limit("60km/h", 0, 1), limit("80km/h", 1, 2)])


def post(x, km, *panels, way="Single"):
    p = {"ROAD": "H1", "CWY": way, "SLK": km, "OBJECTID": 5}
    for k, (code, meaning, text) in enumerate(panels, 1):
        p |= {f"PANEL_0{k}_DESIGN": code, f"PANEL_0{k}_DESIGN_MEANING": meaning, f"PANEL_0{k}_COMMENT": text}
    return {"properties": p, "geometry": {"type": "Point", "coordinates": [LON + x * M / 0.848, LAT + 1000 * km * M]}}


def test_wa_a_sign_faces_the_traffic_that_has_it_on_the_left():
    (a,), (b,) = (wa.signs_from(post(x, 0.5, ("W3-3B", "SIGNALS AHEAD (750 X 750)", None)), ROADS) for x in (-6, 6))
    assert (a.kind, a.board, a.value) == ("W3-3", (0.75, 0.75), None)
    assert a.faces == pytest.approx(SOUTH, abs=0.2) and b.faces % 360 == pytest.approx(NORTH, abs=0.2)
    (c,) = wa.signs_from(post(0.3, 0.5, ("W3-3B", None, None)), ROADS)
    assert c.faces is None  # on the line: neither side


def test_wa_on_a_divided_road_it_faces_its_own_carriageway_s_traffic():
    roads = wa.Roads([limit("60km/h", 0, 1, "Left", -10), limit("60km/h", 0, 1, "Right", 10)])
    for x, way, faces in ((-16, "Left", SOUTH), (-4, "Left", SOUTH), (4, "Right", NORTH), (16, "Right", NORTH)):
        (r,) = wa.signs_from(post(x, 0.5, ("W3-3B", None, None), way=way), roads)
        assert (r.faces - faces + 180) % 360 - 180 == pytest.approx(0, abs=0.2)


def test_wa_speed_signs_back_to_back_where_the_limit_changes_each_face_the_traffic_they_begin_for():
    for x in (-6, 6):  # either side of the road
        got = {r.value: r for r in wa.signs_from(post(x, 1.0, ("R4-1B", None, "80"), ("R4-1B", None, "60 KM/H")), ROADS)}
        assert got[80].kind == SPEED and got[80].faces == pytest.approx(SOUTH, abs=0.2)
        assert got[60].faces % 360 == pytest.approx(NORTH, abs=0.2)
    one, other = wa.signs_from(post(-6, 0.5, ("R4-1B", None, "60"), ("R4-1B", None, "70")), ROADS)  # no change near
    assert one.faces == pytest.approx(SOUTH, abs=0.2) and other.faces % 360 == pytest.approx(NORTH, abs=0.2)


@pytest.mark.parametrize("comment, value", [("60", 60), ("60 KM/H", 60), ("40 AREA", 40), ("MCW30213/110KM", 110), ("70KPH", 70),
                                            ("30  -  -  NCV 048Y5-044", 30), ("Panel No 1", None), ("70/90", None),
                                            ("MIW-3419Panel1", None), ("450X600", None), (None, None)])
def test_wa_reads_a_limit_only_where_the_comment_plainly_gives_one(comment, value):
    assert wa.value_of(comment) == value


def test_wa_leaves_out_limits_for_some_hours_and_the_ends_of_limits():
    def kinds(*panels):
        return [r.kind for r in wa.signs_from(post(-6, 0.5, *panels), ROADS)]

    assert kinds(("R4-1B", None, "40"), ("MR-RS-11", None, "SCHOOL DAYS")) == ["MR-RS-11"]
    assert kinds(("R4-1B", None, "END 60")) == []
    assert kinds(("R4-10B", None, "40 AREA"), ("MR-RS-21", None, "END 60")) == [AREA, "MR-RS-21"]
    assert wa.signs_from(post(-6, 0.5), ROADS) == []


def test_wa_signs_reach_a_build_from_the_mirror_and_credit_main_roads(tmp_path, monkeypatch):
    path = tmp_path / "wa.sqlite"

    def download(name, user_agent):
        return "2026-12-24", iter({"mrwa-legal-speed-limits": [limit("60km/h", 0, 1)],
                                   "mrwa-signs-regulatory": [post(-6, 0.5, ("R1-2B", "GIVE WAY (900 HEIGHT)", None))],
                                   "mrwa-signs-warning": [post(6, 0.6, ("W8-5B", None, "300M"))]}[name])

    monkeypatch.setattr(wa.main_roads, "download", download)
    assert wa.fetch_to(path, "2026-12-26") == (2, "2026-12-24")
    from pyproj import Transformer
    e, n = Transformer.from_crs(4326, 28350, always_xy=True).transform(LON, LAT)
    region = regions.australia(50)
    got = region.posted_signs([(e - 100, n - 100, e + 100, n + 900)], SimpleNamespace(wa_road_signs=str(path)))
    assert [(r.kind, r.text, r.source) for r in got.signs] == [("R1-2", None, "WESTERN_AUSTRALIA"), ("W8-5", "300M", "WESTERN_AUSTRALIA")]
    assert got.signs[0].board == pytest.approx((1.039, 0.9), abs=0.001) and shapely.contains_xy(got.complete_rules, e, n)
    assert "Main Roads Western Australia" in region.posted_signs_attributions["WESTERN_AUSTRALIA"].line()


def test_a_list_that_can_t_be_read_leaves_openstreetmap_s_signs():
    def down(*a):
        raise OSError("gone")

    c = {"xy": XY}
    assert mesh_stage._recorded_signs(SimpleNamespace(posted_signs=down), None, c) is None
    assert mesh_stage._recorded_signs(SimpleNamespace(), None, c) is None
    assert json.dumps(sign_boards.sort_out([], S, XY, H, {})[1])
    assert posted_signs.match([], S, XY, H) == []


def test_the_authority_s_signs_and_openstreetmap_s_go_out_as_one_list(tmp_path):
    from mapcreator.core import combined

    region = regions.australia(50)
    e, n = region.to_xy().transform(LON, LAT)
    recorded = posted_signs.Posted([posted_signs.Sign("a", (e, n), "R1-2", source="WESTERN_AUSTRALIA")], None)
    osm = [{"kind": "no_entry", "on": "route", "e": e + 5.0, "n": n}, {"kind": "stop", "on": "route", "left_out": "no_room"}]
    real = [{"id": "a", "station": 1, "side": "L", "facing": 1, "faces": ["give_way"]}]

    def written(drawn, real_):
        return combined.write(tmp_path, "road_signs", mesh_stage._combined_boards(region, drawn, real_, recorded),
                              region.to_lonlat())

    assert written(osm, real)
    got = json.loads((tmp_path / "combined_road_signs.geojson").read_text(encoding="utf-8"))["features"]
    assert [f["properties"]["kind"] for f in got] == ["no_entry", "R1-2"]
    assert not written([], real) and not written(osm, [])


def test_a_turn_ban_the_authority_has_a_sign_for_isn_t_drawn_twice():
    x, y = XY[300]
    travel = float(H[300])

    def ban(kind="no_right_turn", off=0.0, turned=0.0):
        return {"kind": kind, "on": "route", "xy": [x + off, y], "travel": travel + turned}

    bearing = (90.0 - np.degrees(travel) + 180.0) % 360  # towards the traffic
    for faces in (None, bearing):
        sign = Sign("a", (x, y), "R2-6(R)", faces=faces)
        boards = [sign_boards.Board(posted_signs.Placed(sign, 300, "L", 1), [])]
        kept = [ban("no_left_turn"), ban(off=40.0), ban(turned=np.pi), {**ban(), "kind": "stop"}]
        doc = {"signs": [ban(off=20.0), *kept], "zebras": []}
        assert sign_boards.without_doubled(doc, boards, H)["signs"] == kept
    assert sign_boards.without_doubled(doc, [], H) == doc
    give_way = Sign("2", (300.0, 6.0), "R1-2", None, 270.0)
    real = [sign_boards.Board(posted_signs.Placed(give_way, 300, "L", 1), [])]
    doc = {"signs": [{**ban(), "kind": "give_way"}, {**ban(), "kind": "stop"}, ban()]}
    assert sign_boards.without_doubled(doc, real, H)["signs"] == [ban()]  # one place, one sign to give way
