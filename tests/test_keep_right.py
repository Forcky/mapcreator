"""A country that drives on the right: its plan in a mirror, its map's left and right, and the words on its signs."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageOps
from pyproj import CRS, Transformer

from mapcreator.core import closures, keep_right, signs, stage_boards
from mapcreator.core.road_rules import BRITAIN
from mapcreator.regions import britain, mapped


@pytest.mark.parametrize("zone, lon, lat", [(32632, 8.5, 46.6), (32636, 33.0, 34.9), (32755, 147.3, -42.8), (26917, -83.9, 35.5)])
def test_its_plan_is_the_zones_with_east_the_other_way(zone, lon, lat):
    crs = keep_right.plan(zone)
    assert keep_right.is_plan(crs) and not keep_right.is_plan(zone) and not keep_right.is_plan(f"EPSG:{zone}")
    there, plain = Transformer.from_crs(4326, crs, always_xy=True), Transformer.from_crs(4326, zone, always_xy=True)
    (x, y), (e, n) = there.transform(lon, lat), plain.transform(lon, lat)
    assert (x, y) == pytest.approx((-e, n), abs=0.01)
    assert there.transform(x, y, direction="INVERSE") == pytest.approx((lon, lat), abs=1e-9)
    assert CRS.from_user_input(crs).axis_info[0].unit_name == "metre"


def test_only_a_utm_zone_has_one():
    with pytest.raises(ValueError, match="2056"):
        keep_right.plan(2056)


def test_left_and_right_change_places_in_a_maps_tags():
    said = {"sidewalk:left": "separate", "parking:right:orientation": "parallel", "turn:lanes": "left|through|through;right",
            "cycleway": "left", "direction": "90", "name": "Left Bank Road", "destination:lanes": "Left Town|Right Town",
            "lanes": "3", "width:lanes:forward": "3|3.5", "oneway": "yes"}
    assert keep_right.tags(said) == {
        "sidewalk:right": "separate", "parking:left:orientation": "parallel", "turn:lanes": "through;left|through|right",
        "cycleway": "right", "direction": "270", "name": "Left Bank Road", "destination:lanes": "Left Town|Right Town",
        "lanes": "3", "width:lanes:forward": "3.5|3", "oneway": "yes"}
    assert keep_right.tags(keep_right.tags(said)) == said


@pytest.mark.parametrize("said, seen", [
    ("0", "0"), ("45", "315"), ("NE", "NW"), ("S", "S"), ("WSW", "ESE"), ("30-120", "240-330"), ("clockwise", "anticlockwise"),
    ("forward", "forward"), ("both", "both")])
def test_what_faces_east_faces_west(said, seen):
    assert keep_right.tags({"direction": said}) == {"direction": seen}
    assert keep_right.tags({"traffic_signals:direction": seen}) == {"traffic_signals:direction": said}


def test_an_answer_is_read_in_the_mirror_only_where_the_plan_is_one():
    data = {"version": 1, "elements": [{"type": "way", "id": 1, "tags": {"sidewalk": "left"}}, {"type": "node", "id": 2}]}
    assert keep_right.read(data, 32632) is data
    turned = keep_right.read(data, keep_right.plan(32632))
    assert turned["elements"] == [{"type": "way", "id": 1, "tags": {"sidewalk": "right"}}, {"type": "node", "id": 2}]
    assert data["elements"][0]["tags"] == {"sidewalk": "left"}


@pytest.mark.parametrize("texture, atlas, worded, plain", [
    ("signs", lambda: _of(signs.atlas()), ["stop", "give_way"], []),
    ("stageboard", lambda: (stage_boards.atlas(), stage_boards.shares()), ["stop"], ["start"]),
    ("closure", lambda: _of(closures.atlas()), ["road_closed"], [])])
def test_words_are_back_to_front_and_pictures_arent(texture, atlas, worded, plain):
    image, cells = atlas()
    turned = keep_right.faces(texture, image, cells)
    assert turned.size == image.size
    for name in worded:
        a, b = _cell(image, cells[name]), _cell(turned, cells[name])
        assert np.array_equal(np.asarray(ImageOps.mirror(a)), np.asarray(b)) and not np.array_equal(np.asarray(a), np.asarray(b))
    for name in plain:
        assert np.array_equal(np.asarray(_cell(image, cells[name])), np.asarray(_cell(turned, cells[name])))


def test_a_boards_words_are_turned_over_where_they_stand_and_only_in_the_mirror():
    image = Image.fromarray(np.random.default_rng(1).integers(0, 255, (20, 40, 3), dtype=np.uint8))
    box = (0.5, 0.0, 1.0, 0.5)
    turned = keep_right.words(SimpleNamespace(mirrored=True), image, [box])
    assert np.array_equal(np.asarray(ImageOps.mirror(_cell(image, box))), np.asarray(_cell(turned, box)))
    for rest in ((0.0, 0.0, 0.5, 1.0), (0.5, 0.5, 1.0, 1.0)):
        assert np.array_equal(np.asarray(_cell(image, rest)), np.asarray(_cell(turned, rest)))
    assert keep_right.words(britain.BRITAIN, image, [box]) is image


def test_a_face_for_the_left_changes_places_with_the_one_for_the_right():
    image, cells = Image.new("RGB", (40, 10)), {"one_way_left": (0.0, 0.0, 0.5, 1.0), "one_way_right": (0.5, 0.0, 1.0, 1.0)}
    image.paste((255, 0, 0), (0, 0, 5, 10))  # the left one's arrow head
    image.paste((0, 0, 255), (35, 0, 40, 10))
    turned = np.asarray(keep_right.faces("signs", image, cells))
    assert turned[0, 0].tolist() == [0, 0, 255] and turned[0, 39].tolist() == [255, 0, 0]
    assert keep_right.faces("asphalt", image, cells).tobytes() == image.tobytes()


def test_a_country_that_drives_on_the_right_is_built_in_a_mirror():
    country = mapped.Country(key="xx", name="Elsewhere", epsg=32632, bbox=(5.0, 45.0, 10.0, 48.0), fine=lambda s, epsg: [],
                             rules=replace(BRITAIN, right=True), planting=lambda at: britain.WOODS, height_datum="MSL")
    there = mapped.region(country)
    assert there.mirrored and there.epsg == keep_right.plan(32632) and not britain.BRITAIN.mirrored
    x, _ = there.to_xy().transform(8.0, 46.5)
    assert x < 0
    answer = {"elements": [{"type": "way", "id": 1, "tags": {"highway": "residential", "sidewalk": "left"}}]}
    assert there.read(answer)["elements"][0]["tags"]["sidewalk"] == "right"
    assert britain.BRITAIN.read(answer)["elements"][0]["tags"]["sidewalk"] == "left"


def _of(atlas):
    return atlas.image, atlas.cells


def _cell(image, box):
    (w, h), (x0, y0, x1, y1) = image.size, box
    return image.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))
