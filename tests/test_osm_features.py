"""The kinds of features the local OSM index keeps (`providers.osm.features`), read from a small extract."""

import sqlite3
from contextlib import closing

import pytest

from mapcreator.providers.osm import features, index

EPSG = 28355
NEAR = (524_000, 5_260_000, 526_000, 5_262_000)  # metres, round the square
SQUARE = ((147.3, -42.8), (147.301, -42.8), (147.301, -42.801), (147.3, -42.801))
# A kind, one object's tags as mappers write them, and what it may be drawn as.
MAPPED = [
    ("place", {"place": "city", "name": "Hobart", "population": "55077"}, {"point"}),
    ("place", {"place": "hamlet", "name": "Plenty"}, {"point"}),
    ("platform", {"railway": "platform", "covered": "yes"}, {"line", "area"}),
    ("road_barrier", {"barrier": "guard_rail"}, {"line"}),
    ("road_barrier", {"barrier": "retaining_wall", "material": "concrete"}, {"line"}),
    ("playground", {"leisure": "playground"}, {"point", "area"}),
    ("shelter", {"amenity": "shelter", "shelter_type": "picnic_shelter"}, {"point", "area"}),
    ("street_item", {"amenity": "post_box"}, {"point"}),
    ("street_item", {"leisure": "picnic_table"}, {"point"}),
    ("memorial", {"historic": "memorial", "memorial": "war_memorial"}, {"point", "area"}),
    ("rest_area", {"highway": "rest_area", "name": "Mood Food"}, {"point", "area"}),
    ("speed_camera", {"highway": "speed_camera", "maxspeed": "60"}, {"point"}),
    ("bare_ground", {"natural": "beach", "surface": "sand"}, {"area"}),
]


def _extract(tmp_path, tags: dict, shape: str):
    """One object of that shape, as OSM XML, in an index."""
    said = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
    nodes = "".join(f'<node id="{i}" lon="{x}" lat="{y}"/>' for i, (x, y) in enumerate(SQUARE, 1))
    refs = {"line": (1, 2, 3), "area": (1, 2, 3, 4, 1)}.get(shape, ())
    way = f'<way id="9">{"".join(f"<nd ref={chr(34)}{r}{chr(34)}/>" for r in refs)}{said}</way>' if refs else ""
    point = "" if refs else f'<node id="9" lon="147.3" lat="-42.8">{said}</node>'
    src = tmp_path / f"{shape}.osm"
    src.write_text(f'<?xml version="1.0"?><osm version="0.6">{nodes}{point}{way}</osm>', encoding="utf-8")
    out = src.with_suffix(".sqlite")
    index.build_index(src, out, reader="xml")
    return out


@pytest.mark.parametrize("kind, tags, shapes", MAPPED, ids=[" ".join(t.values()) for _, t, _ in MAPPED])
def test_a_mapped_thing_is_kept_with_its_tags_and_its_shape(tmp_path, kind, tags, shapes):
    of = {"Point": "point", "LineString": "line", "Polygon": "area"}
    for shape in ("point", "line", "area"):
        built = _extract(tmp_path, tags, shape)
        got = features.query(built, kind, NEAR, EPSG)
        if shape in shapes:
            assert [(f.tags, of[f.shape.geom_type], f.osm_id) for f in got] == [(tags, shape, 9)]
        else:  # a closed way of a kind that takes no areas is a line
            assert [of[f.shape.geom_type] for f in got] == (["line"] if shape == "area" and "line" in shapes else [])


def test_what_isnt_in_the_open_can_be_told(tmp_path):
    """A platform in a tunnel, or a bench on a shopping centre's upper floor, says so in the tags kept."""
    for name in ("platform", "road_barrier", "playground", "shelter", "street_item", "memorial", "rest_area", "speed_camera"):
        assert {"layer", "level", "indoor", "tunnel", "disused", "abandoned"} <= set(features.KINDS[name].tags)
    got = features.query(_extract(tmp_path, {"amenity": "bench", "level": "2", "indoor": "yes", "operator": "x"}, "point"),
                         "street_item", NEAR, EPSG)
    assert [f.tags for f in got] == [{"amenity": "bench", "level": "2", "indoor": "yes"}]


def test_the_places_are_found_without_reading_the_rest(tmp_path):
    """A sign names towns 200 km off: they have an index of their own among the millions of trees and fences."""
    with closing(sqlite3.connect(_extract(tmp_path, {"place": "town", "name": "Ross"}, "point"))) as con:
        asked = "SELECT tags_json, geom FROM features WHERE kind = 'place'"
        assert "feature_places" in con.execute(f"EXPLAIN QUERY PLAN {asked}").fetchone()[-1]
        assert len(con.execute(asked).fetchall()) == 1
