"""Europe's signs and give way triangles (`core.european_signs`, `core.hold_lines`, `core.railways`)."""

import json
from dataclasses import replace

import numpy as np
import pytest
from test_hold_lines import FRAME, _boxes, _flat, _mouth, _road, HALF, S, XY, YES
from test_railways import FRAME as RAIL_FRAME, HALF as RAIL_HALF, planned

from mapcreator.core import european_signs, furniture, hold_lines, keep_right, railways, road_rules, signals, signs, textures
from mapcreator.core.road_rules import AUSTRALIA, BRITAIN, CYPRUS, NEW_ZEALAND, GiveWay


def _colours(atlas, cell):
    """The shares of a face that are red, white, blue and black."""
    x0, y0, x1, y1 = (v * n for v, n in zip(atlas.cells[cell], atlas.image.size * 2))
    a = np.asarray(atlas.image.crop((round(x0), round(y0), round(x1), round(y1)))).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return {"red": ((r > 150) & (g < 80)).mean(), "white": ((r > 200) & (g > 200)).mean(),
            "blue": ((b > 120) & (r < 60)).mean(), "black": (a.max(axis=-1) < 60).mean()}


def test_every_country_has_a_face_for_every_sign_and_australia_s_are_as_they_were():
    assert AUSTRALIA.signs == NEW_ZEALAND.signs == "" and BRITAIN.signs == CYPRUS.signs == european_signs.BRITISH
    assert set(european_signs.FACES) == set(signs.FACES)
    assert signs.faces_of() is signs.FACES
    for look in (european_signs.BRITISH, european_signs.EUROPEAN):
        cells = signs.atlas(look).cells
        for kind, (cell, w, h, _) in signs.faces_of(look).items():
            assert cell in cells
            shape = signs.outline(kind, look)
            assert np.ptp(shape[:, 0]) == pytest.approx(w, rel=0.02) and np.ptp(shape[:, 1]) == pytest.approx(h, rel=0.02)
        assert {"galv", "back", "one_way_L"} <= set(cells)


def test_no_entry_is_a_red_disc_with_a_bar_and_one_way_is_blue():
    atlas = signs.atlas(european_signs.EUROPEAN)
    entry, way = _colours(atlas, "no_entry"), _colours(atlas, "one_way_R")
    assert entry["red"] > 0.5 and entry["black"] < 0.01
    assert way["blue"] > 0.5 and way["black"] < 0.01
    assert _colours(signs.atlas(), "one_way_R")["blue"] == 0.0  # Australia's is black and white


def test_only_britain_s_triangle_has_words():
    assert _colours(signs.atlas(european_signs.BRITISH), "give_way")["black"] > 0.01
    assert _colours(signs.atlas(european_signs.EUROPEAN), "give_way")["black"] < 0.001


def test_no_turn_signs_and_arrows_change_places_in_a_mirror():
    atlas = signs.atlas(european_signs.EUROPEAN)
    turned = keep_right.faces(signs.TEXTURE, atlas.image, atlas.cells)
    w, h = turned.size

    def face(image, name):
        x0, y0, x1, y1 = atlas.cells[name]
        return np.asarray(image.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))).astype(int)

    for name, other in (("no_left_turn", "no_right_turn"), ("one_way_L", "one_way_R")):
        assert np.abs(face(turned, name)[:, ::-1] - face(atlas.image, other)).max() == 0


def _triangles(tags=None, **kw):
    rule = GiveWay(width_m=0.6, segment_m=0.5, gap_m=0.25, triangles=True, **kw)
    sign = {"kind": "give_way", "on": "side_road", "junction": 5, "at_m": 100.0, "xy": [100.0, 8.0], "travel": 0.0}
    legs = hold_lines.sign_legs([sign], [_mouth(tags)], XY, S, np.zeros(201), HALF, HALF, _road, two_way=YES, sealed=YES)
    return hold_lines.build(legs, _flat, FRAME, rule)


def test_triangles_point_at_the_driver_who_gives_way():
    built = _triangles()
    boxes = _boxes(built)
    assert len(boxes) == 3 and built.stats["give_way_lines"] == 1
    assert all(b[2] - b[0] == pytest.approx(0.5, abs=0.02) and b[3] - b[1] == pytest.approx(0.6, abs=0.02) for b in boxes)
    assert boxes[0][1] == pytest.approx(_boxes(hold_lines.build(  # their feet where a line would have been
        hold_lines.sign_legs([{"kind": "give_way", "on": "side_road", "junction": 5, "at_m": 100.0, "xy": [100.0, 8.0],
                               "travel": 0.0}], [_mouth()], XY, S, np.zeros(201), HALF, HALF, _road, two_way=YES,
                             sealed=YES), _flat, FRAME))[0][1], abs=0.02)
    for m in built.meshes:
        p = np.asarray(m.positions)[np.asarray(m.triangles)]
        north = -p[..., 2]
        tips = np.isclose(north, north.max(axis=1, keepdims=True), atol=1e-3).sum(axis=1)
        assert (tips == 1).all()  # one corner up the side road, two at its mouth
        up = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 1]
        assert (up > 0).all()


def test_a_side_road_of_the_same_class_can_be_left_to_whoever_comes_from_the_right():
    found = [{"id": k, "at_m": 0.0, "tags": {"highway": h}} for k, h in enumerate(("residential", "tertiary", "secondary"))]
    runs = [{"tags": {"highway": "tertiary"}}]
    ids = [[r["junction"] for r in hold_lines.unsigned(found, [], runs, lambda at: 0, lower)] for lower in (False, True)]
    assert ids == [[0, 1], [0]]


def test_a_european_crossing_has_a_red_edged_cross_and_no_words():
    plan, r = planned(railways.ACTIVE[0] if isinstance(railways.ACTIVE, tuple) else sorted(railways.ACTIVE)[0], limit=80.0)
    n = len(r.s)

    def built(look):
        return railways.furnish(plan, r, RAIL_FRAME, lambda e, n_: np.where(np.abs(n_) <= RAIL_HALF, 0.0, np.nan),
                                sealed=np.full(n, True), oneway=np.full(n, 0), look=look)

    ours, theirs = built(""), built(european_signs.EUROPEAN)
    assert ours.stats == theirs.stats and ours.stats["warnings"] == 2
    cross, own = _colours(theirs.atlas, "railway"), _colours(ours.atlas, "railway")
    assert cross["red"] > 0.2 and cross["black"] == 0.0 and own["red"] == 0.0 and own["black"] > 0.05
    ahead = _colours(theirs.atlas, "ahead_signals")
    assert ahead["red"] > 0.3 and ahead["black"] > 0.02
    json.dumps(theirs.records)


def test_a_post_can_have_two_round_reflectors():
    rules = replace(AUSTRALIA, post_right=("post", "reflector_twin"))
    assert "reflector_twin" in furniture.atlas([50], rules=rules).cells
    assert "reflector_twin" not in furniture.atlas([50]).cells


def test_a_country_has_its_own_street_names_crossings_and_bumps():
    white = signals.atlas(["Zebra St"])
    blue = signals.atlas(["Zebra St"], road_rules.SWITZERLAND.street_names)
    corner = lambda a: a.image.getpixel((1, int(a.cells["blade:Zebra St"][1] * a.image.height) + 1))  # noqa: E731
    assert corner(white) == signals.WHITE == road_rules.AUSTRALIA.street_names[0]
    assert corner(blue) == road_rules.SWITZERLAND.street_names[0]

    def stripe(tex):
        x0, y0, x1, y1 = tex.cells["paint"]
        return tex.image.getpixel((int((x0 + x1) / 2 * tex.image.width), int((y0 + y1) / 2 * tex.image.height)))

    assert road_rules.AUSTRALIA.zebra == signs.PAINT_WHITE == stripe(signs.atlas()) == road_rules.AUSTRIA.zebra
    red, green, blue = stripe(signs.atlas("european", road_rules.SWITZERLAND.zebra))
    assert red > 180 and green > 140 and blue < 60  # yellow
    for rules in (road_rules.AUSTRALIA, road_rules.BRITAIN, road_rules.CYPRUS, road_rules.SWITZERLAND, road_rules.SLOVENIA):
        assert rules.tactile in textures.LIBRARY
