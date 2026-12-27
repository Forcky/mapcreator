"""South Australia's road signs (`providers.sa.road_signs`), and what a source with no recorded direction needs of
`core.posted_signs` and `core.sign_boards`. Nothing here reads the State's server."""

import io
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import regions
from mapcreator.core import posted_signs, sign_boards
from mapcreator.core import signs as signs_core
from mapcreator.core.posted_signs import Sign
from mapcreator.providers import posted_signs as mirror
from mapcreator.providers.osm import graph as osm_graph
from mapcreator.providers.sa import road_signs as sa

N = 1001
S = np.arange(N, dtype=float)
XY = np.column_stack([S, np.zeros(N)])
H = np.zeros(N)


def feature(code, message="", at=(138.7, -34.86), kind="Regulatory", oid="SI-1"):
    return {"properties": {"uid": 1, "deptassetid": oid, "signtype": kind, "signcode": code, "message": message},
            "geometry": {"type": "Point", "coordinates": list(at)}}


def read(*features):
    return [(r.kind, r.value) for r in sa.signs_from(features)]


# -- the records -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("message, value", [
    ("60", 60), ("80KPH", 80), ("50km/hr", 50), ("Speed Restriction (40)", 40), ("110 KM/H", 110),
    ("", None), ("Speed Restriction", None), ("25", None), ("SPEED SIGNS 80Kph -110Kph BACK TO BACK", None)])
def test_a_limit_is_read_only_where_the_message_plainly_gives_one(message, value):
    assert sa.value_of(message) == value


def test_a_guide_sign_is_kept_only_for_a_town_s_or_a_creek_s_name():
    got = sa.signs_from([feature("G6-1B", "Echunga", kind="Guide"), feature("G6-2A", "ONKAPARINGA RIVER", kind="Guide"),
                         feature("G6-1A", "Town Name", kind="Guide"), feature("G1-1", "MEADOWS", kind="Guide")])
    assert [(r.kind, r.text) for r in got] == [("G6-1", "Echunga"), ("G6-2", "ONKAPARINGA RIVER")]


def test_a_distance_sign_is_kept_with_its_words_where_theyre_plain():
    got = sa.signs_from([feature("G4-1", "B12 [MALLEE HWY] PARILLA 19 (LOXTON 110)", kind="Guide"),
                         feature("G4-1", "REASSURANCE", kind="Guide")])
    assert [(r.kind, r.text) for r in got] == [("G4-1", "B12|Parilla\t19|(Loxton\t110)")]


def test_only_regulatory_and_warning_signs_that_are_there_are_kept():
    assert read(feature("W1-3B (L)", "CURVE LEFT", kind="Warning"), feature("G6-1A", "60", kind="Guide"),
                feature("W1-3B (R)", "MISSING CURVE RIGHT", kind="Warning"), feature("", "SIDE ROAD", kind="Warning"),
                {"properties": {"signtype": "Warning", "signcode": "W1-3B (L)"}, "geometry": None}) == [("W1-3(L)", None)]


@pytest.mark.parametrize("code, message, kind", [
    ("W2-4C", "Side Road Left", "W2-4(L)"), ("W8-3C", "ON SIDE ROAD (R)", "W8-3(R)"), ("W1-3C", "CURVE", "W1-3"),
    ("W1-4B (L)", "REVERSE CURVE RIGHT", "W1-4(L)"), ("W5-7-1B", "FLOODWAY", "W5-7"), ("W1-5B (R)", "", "W1-5"),
    ("W6-3C (R)", "CHILDREN", "W6-3")])
def test_a_design_s_hand_comes_from_the_code_else_the_message(code, message, kind):
    assert read(feature(code, message, kind="Warning")) == [(kind, None)]


def test_what_holds_only_at_some_hours_is_left_out_but_not_a_sign_on_another_post():
    plate = feature("R9-1-1A", "7-9AM MON-FRI", oid="SI-2")
    assert read(feature("R2-6A (R)", "NO RIGHT TURN"), plate) == []
    assert read(feature("R4-1B", "40"), feature("R4-SA59A", "END SCHOOL ZONE 50")) == []
    assert read(feature("R1-3A", "ROUNDABOUT"), plate) == [("R1-3", None)]
    assert read(feature("R2-6A (R)", "NO RIGHT TURN", at=(138.8, -34.9)), plate) == [("R2-6(R)", None)]
    assert read(feature("R4-1B", "Electronic Speed Sign (80)"), feature("R4-1B", "END 50"),
                feature("R4-1B", "80 FOLDING")) == []


def test_signs_at_one_point_share_a_post():
    a, b, c = sa.signs_from([feature("W1-3B (L)", kind="Warning"), feature("W8-2B", "55 KM/H", kind="Warning"),
                             feature("W1-1B (L)", kind="Warning", at=(138.71, -34.86))])
    assert a.post == b.post != c.post and a.faces is None


def zipped(name=sa.MEMBER, features=()):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(f"x/{name}", json.dumps({"features": list(features)}))
    return out.getvalue()


def test_the_zip_s_gda2020_file_is_read_and_another_or_a_huge_one_refused(monkeypatch):
    assert sa.features_in(zipped(features=[feature("R1-1A")]))[0]["properties"]["signcode"] == "R1-1A"
    with pytest.raises(ValueError, match="no RoadSigns_GDA2020"):
        sa.features_in(zipped("RoadSigns_GDA94.geojson"))
    monkeypatch.setattr(sa, "MAX_UNZIPPED", 5)
    with pytest.raises(ValueError, match="over 5"):
        sa.features_in(zipped())


def test_a_build_in_south_australia_reads_the_mirror_and_calls_no_area_complete(tmp_path):
    path = tmp_path / "sa.sqlite"
    mirror.write_mirror(path, sa.signs_from([feature("W1-3B (L)", kind="Warning")]), {}, epsg=sa.MIRROR_EPSG,
                        source=sa.SOURCE)
    region = regions.australia(54)
    x, y = region.to_xy().transform(138.7, -34.86)
    settings = SimpleNamespace(sa_road_signs=str(path))
    got = region.posted_signs([(x - 50, y - 50, x + 50, y + 50)], settings)
    assert [r.kind for r in got.signs] == ["W1-3(L)"] and got.complete is None and got.complete_rules is None
    assert "South Australia" in region.posted_signs_attributions[got.signs[0].source].holder


# -- signs that don't say which way they face --------------------------------------------------------------------------

def sign(x, y, value=60, kind="speed", oid="1", **kw):
    return Sign(id=oid, xy=(float(x), float(y)), kind=kind, value=value, **kw)


def test_on_a_divided_road_a_sign_on_the_median_is_the_nearer_carriageway_s():
    other = [shapely.LineString([(0, -16), (1000, -16)])]
    every = np.ones(N, bool)

    def placed(divided, *signs):
        got = posted_signs.match(signs, S, XY, H, other, oneway=every, divided=divided)
        return [(q.station, q.side, q.facing) for q in got]

    signs = sign(300, -6), sign(400, -10, oid="2"), sign(500, 6, oid="3")
    assert placed(every, *signs) == [(300, "R", 1), (500, "L", 1)]
    assert placed(None, *signs) == [(500, "L", 1)]  # the other carriageway not known: not told apart


def boards(limits, back, *values):
    signs = [sign(500, 6, v, oid=str(k), post="p") for k, v in enumerate(values)]
    return posted_signs.speed_boards(posted_signs.match(signs, S, XY, H), S, limits, back)


def test_two_limits_on_one_post_each_face_the_traffic_they_begin_for():
    limits = np.where(S < 510, 60.0, 80.0)
    out, count = boards(limits, limits, 60, 80)
    assert sorted((b.value, b.facing) for b in out) == [(60, -1), (80, 1)] and count["undecided"] == 0
    out, count = boards(np.full(N, 60.0), np.full(N, 60.0), 60, 80)
    assert out == [] and count["undecided"] == 2


def test_a_stop_or_give_way_that_doesn_t_say_whom_it_faces_isn_t_the_route_s():
    signs = [sign(300 + 50 * k, 6, None, code, oid=code) for k, code in enumerate(("R1-1", "R1-2", "R1-3"))]
    out, _ = sign_boards.sort_out(signs, S, XY, H, {})
    assert [b.placed.sign.kind for b in out] == ["R1-3"]
    facing = [sign(300, 6, None, "R1-1", faces=270.0)]
    assert len(sign_boards.sort_out(facing, S, XY, H, {})[0]) == 1


def test_the_other_carriageway_s_line_is_its_segments_beside_the_route():
    def way(i, nodes, name="Main Road"):
        return {"type": "way", "id": i, "nodes": nodes, "tags": {"highway": "primary", "name": name, "oneway": "yes"}}

    at = {1: (0, 0), 2: (300, 0), 3: (300, 15), 4: (0, 15), 5: (0, -15), 6: (300, -15)}
    data = {"elements": [{"type": "node", "id": i, "lon": x, "lat": y} for i, (x, y) in at.items()]
            + [way(10, [1, 2]), way(11, [3, 4]), way(12, [6, 5], "Side Road")]}
    g = osm_graph.build(data, SimpleNamespace(transform=lambda x, y: (np.asarray(x, float), np.asarray(y, float))))
    lines = signs_core.other_carriageway(g, [(0.0, 0.0), (300.0, 0.0)], g.ways[0]["tags"])
    assert [sorted(line) for line in lines] == [[[0.0, 15.0], [300.0, 15.0]]]
