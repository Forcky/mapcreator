"""Rivers, lakes and dams from the OSM index: kept from either reader, and which of them a build draws."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import features, index, waterways
from mapcreator.regions import australia

EPSG = 28355
E0, N0 = 500_000.0, 5_800_000.0
TO_LONLAT = Transformer.from_crs(EPSG, LONLAT_CRS, always_xy=True)
NEAR = shapely.box(E0 - 1000, N0 - 1000, E0 + 1000, N0 + 1000)


def _extract(path):
    """A river as a multipolygon of two untagged ways round an island, its line, a dam, a dry creek's bed, a road, and a
    river with a node missing."""
    nodes, ways, body = {}, [], []

    def way(i, xy, closed=False, extra=(), **tags):
        refs = []
        for p in xy:
            refs.append(nodes.setdefault(p, len(nodes) + 1))
        refs += ([refs[0]] if closed else []) + list(extra)
        ways.append(f'<way id="{i}">' + "".join(f'<nd ref="{r}"/>' for r in refs)
                    + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")

    way(1, [(-300, 0), (-300, 40), (300, 40)])
    way(2, [(300, 40), (300, 0), (-300, 0)])
    way(3, [(-20, 10), (-20, 30), (20, 30), (20, 10)], closed=True)
    way(4, [(-400, 20), (0, 25), (400, 20)], waterway="river", name="Example River")
    way(5, [(0, 200), (0, 230), (30, 230), (30, 200)], closed=True, natural="water", water="reservoir")
    way(6, [(0, 300), (0, 330), (300, 330), (300, 300)], closed=True, waterway="riverbank", intermittent="yes")
    way(7, [(-400, 100), (400, 100)], highway="residential")
    way(8, [(-400, 500), (400, 500)], extra=[999], waterway="river")
    for (x, y), i in nodes.items():
        lon, lat = TO_LONLAT.transform(E0 + x, N0 + y)
        body.append(f'<node id="{i}" lon="{lon:.7f}" lat="{lat:.7f}"/>')
    rel = ('<relation id="50"><member type="way" ref="1" role="outer"/><member type="way" ref="2" role="outer"/>'
           '<member type="way" ref="3" role="inner"/><tag k="type" v="multipolygon"/><tag k="natural" v="water"/>'
           "</relation>")
    path.write_text('<osm version="0.6">' + "".join(body + ways) + rel + "</osm>", encoding="utf-8")
    return path


@pytest.mark.parametrize("reader", ["xml", "osmium"])
def test_the_index_keeps_rivers_mapped_as_relations_and_ways(tmp_path, reader):
    if reader == "osmium":
        pytest.importorskip("osmium")
    out = tmp_path / "i.sqlite"
    counts = index.build_index(_extract(tmp_path / "x.osm"), out, reader=reader)
    assert (counts["roads"], counts["water"], counts["river"]) == (1, 3, 1)
    found = waterways.query(out, NEAR.bounds, EPSG)
    assert [t for t, _ in found] == [{"natural": "water"}, {"natural": "water", "water": "reservoir"},
                                     {"waterway": "riverbank", "intermittent": "yes"}, {"waterway": "river"}]
    assert [round(g.area, -1) for _, g in found] == [600 * 40 - 40 * 20, 900, 9000, 0]
    drawn = waterways.select(found, NEAR)
    # The relation has no `water` tag: the river's line through it says it flows. The dry bed isn't drawn, nor the line.
    assert [(m.flowing, m.width_m, round(m.shape.area, -1)) for m in drawn] == [(True, None, 23200), (False, None, 900)]


def test_an_index_from_before_the_water_says_so_and_the_rest_reads(tmp_path):
    out = tmp_path / "i.sqlite"
    index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    with closing(sqlite3.connect(out)) as con:
        con.executescript("DROP TABLE features; DROP TABLE feature_rtree; "
                          "DELETE FROM meta WHERE key = 'feature_kinds';")
    with pytest.raises(index.IndexUnavailable, match="before OSM's water"):
        waterways.query(out, NEAR.bounds, EPSG)
    lon, lat = TO_LONLAT.transform(E0, N0 + 100)
    assert index.query(out, (lon - 0.001, lat - 0.001, lon + 0.001, lat + 0.001))["elements"]


def test_a_wide_river_the_satellite_sees_as_sand_is_dry():
    bed = shapely.box(E0 - 300, N0, E0 + 300, N0 + 60)
    found = [({"natural": "water", "water": "river"}, bed)]

    def classes(value):
        return lambda x, y: np.full(len(x), value)

    assert waterways.select(found, NEAR, classes(60)) == []  # bare ground
    assert len(waterways.select(found, NEAR, classes(80))) == 1
    assert len(waterways.select(found, NEAR, classes(10))) == 1  # trees over it: can't be told
    narrow = [({"natural": "water", "water": "river"}, shapely.box(E0 - 300, N0, E0 + 300, N0 + 15))]
    assert len(waterways.select(narrow, NEAR, classes(30))) == 1


def test_a_river_s_line_is_drawn_only_where_it_is_said_to_run_all_year():
    line = shapely.LineString([(E0 - 300, N0), (E0 + 300, N0)])
    dry_bed = ({"natural": "water", "intermittent": "yes"}, shapely.box(E0, N0 - 10, E0 + 400, N0 + 10))

    def drawn(**tags):
        return [(m.width_m, round(m.shape.length))
                for m in waterways.select([({"waterway": "river", **tags}, line), dry_bed], NEAR)]

    assert drawn() == [] and drawn(intermittent="yes") == []
    assert drawn(intermittent="no") == [(waterways.RIVER_WIDTH_M, 300)]
    assert drawn(intermittent="no", width="6 m") == [(6.0, 300)]
    assert drawn(intermittent="no", tunnel="culvert") == []


def test_the_mainland_reads_its_water_from_the_index(tmp_path, monkeypatch):
    from mapcreator.providers.esa import worldcover

    def offline(*_):
        raise OSError("offline")

    monkeypatch.setattr(worldcover.WorldCover, "load_corridor", offline)
    out = tmp_path / "i.sqlite"
    index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    monkeypatch.setenv("MAPCREATOR_OSM_INDEX", str(out))
    region, xy = australia(55), np.array([(E0 - 200, N0 + 100), (E0 + 200, N0 + 100)])
    assert len(region.waterways(xy, 250.0, config.load())) == 2
    monkeypatch.setenv("MAPCREATOR_OSM_INDEX", "")
    assert region.waterways(xy, 250.0, config.load()) == []


@pytest.mark.parametrize("reader", ["xml", "osmium"])
def test_a_new_kind_is_one_entry(tmp_path, monkeypatch, reader):
    """Points, lines and closed ways of a kind added to `KINDS`, and an index from before it."""
    if reader == "osmium":
        pytest.importorskip("osmium")
    kind = features.Kind((("man_made", "silo"), ("man_made", "embankment")),
                         frozenset({features.POINT, features.LINE, features.AREA}), ("man_made", "height"))
    src = tmp_path / "x.osm"
    at = [TO_LONLAT.transform(E0 + x, N0 + y) for x, y in [(0, 0), (0, 10), (10, 10), (10, 0)]]
    nodes = "".join(f'<node id="{i}" lon="{lon:.7f}" lat="{lat:.7f}">'
                    + ('<tag k="man_made" v="silo"/><tag k="height" v="20"/><tag k="operator" v="X"/>' if i == 1 else "")
                    + "</node>" for i, (lon, lat) in enumerate(at, 1))

    def way(i, refs, value):
        return (f'<way id="{i}">' + "".join(f'<nd ref="{r}"/>' for r in refs)
                + f'<tag k="man_made" v="{value}"/></way>')

    src.write_text(f'<osm version="0.6">{nodes}{way(1, [1, 2, 3, 4, 1], "silo")}{way(2, [1, 2, 3], "embankment")}'
                   "</osm>", encoding="utf-8")
    old = tmp_path / "old.sqlite"
    index.build_index(src, old, reader=reader)
    monkeypatch.setitem(features.KINDS, "landmark", kind)
    new = tmp_path / "new.sqlite"
    assert index.build_index(src, new, reader=reader)["landmark"] == 3
    got = features.query(new, "landmark", NEAR.bounds, EPSG)
    assert [(f.osm_type, f.osm_id, f.shape.geom_type.replace("Multi", ""), f.tags) for f in got] == [
        ("node", 1, "Point", {"man_made": "silo", "height": "20"}), ("way", 1, "Polygon", {"man_made": "silo"}),
        ("way", 2, "LineString", {"man_made": "embankment"})]
    with pytest.raises(index.IndexUnavailable, match="landmark"):
        features.query(old, "landmark", NEAR.bounds, EPSG)
