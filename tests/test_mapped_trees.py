"""Trees and rows of trees as OpenStreetMap maps them (`core.mapped_trees`, `providers.osm.trees`, the scenery stage's
`_mapped_trees`)."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config
from mapcreator.core import kerbs, mapped_trees, scenery, species, woods
from mapcreator.core.lcdb import LcdbMap
from mapcreator.pipeline import scenery_stage
from mapcreator.providers.osm import index, trees
from mapcreator.providers.osm.features import LONLAT_CRS
from mapcreator.regions import australia, region_for
from tests.test_kerbs import plan_of, straight

E0, N0 = 500000.0, 5250000.0
ANYWHERE = shapely.box(-5000, -5000, 5000, 5000)


def gums(points):
    return np.full(len(points), species.DRY_SMOOTH, dtype=object)


def row(*points, number=7, **kw):
    return mapped_trees.Mapped(shapely.LineString(points), number=number, **kw)


def test_a_row_is_planted_from_end_to_end_with_one_kind_of_about_one_height():
    got = mapped_trees.planted([row((0, 20), (300, 20))], gums, ANYWHERE)
    assert len(got) == 41 and got.row.all()
    assert np.allclose(got.xy[[0, -1], 0], [0, 300], atol=1.5) and np.abs(got.xy[:, 1] - 20).max() < 1.5
    gap = np.diff(got.xy[:, 0])
    assert gap.min() > 4 and gap.max() < 11
    assert set(got.family) == {species.DRY_SMOOTH} and got.height.std() < 0.15 * got.height.mean()
    # The same from any road, whatever else is about; a row round a paddock has no tree twice.
    again = mapped_trees.planted([row((0, 90), (50, 90), number=3), row((0, 20), (300, 20))], gums, ANYWHERE)
    assert np.array_equal(again.xy[-41:], got.xy) and np.array_equal(again.height[-41:], got.height)
    ring = mapped_trees.planted([row((0, 0), (60, 0), (60, 60), (0, 60), (0, 0))], gums, ANYWHERE)
    assert len(ring) == 32


def test_what_the_map_says_of_a_row_comes_before_what_grows_there():
    rows = [row((0, 0), (30, 0), family=species.PINE, height_m=12.0), row((0, 50), (30, 50))]
    got = mapped_trees.planted(rows, gums, ANYWHERE)
    pines = got.family == species.PINE
    assert pines.sum() == 5 and np.allclose(got.height[pines], 12, rtol=0.35)
    assert (got.family[~pines] == species.DRY_SMOOTH).all()
    one = mapped_trees.planted([mapped_trees.Mapped(shapely.Point(5, 6), height_m=9.0)], gums, ANYWHERE)
    assert one.xy.tolist() == [[5, 6]] and one.height.tolist() == [9] and not one.row.any()


def test_only_the_part_within_reach_is_planted():
    got = mapped_trees.planted([row((0, 0), (300, 0)), row((900, 0), (950, 0))], gums, shapely.box(-10, -10, 100, 10))
    assert 13 <= len(got) <= 15 and got.xy[:, 0].max() <= 100
    assert len(mapped_trees.planted([], gums, ANYWHERE)) == 0


def test_a_row_whose_trees_are_mapped_too_is_planted_once():
    single = [mapped_trees.Mapped(shapely.Point(x, 20.5), number=x) for x in range(0, 301, 10)]
    line = row((0, 20), (300, 20), number=1000)
    assert not mapped_trees.planted([*single, line], gums, ANYWHERE).row.any()
    assert mapped_trees.planted([*single[:3], line], gums, ANYWHERE).row.any()


def test_far_from_the_road_some_of_the_single_trees_stand():
    single = [mapped_trees.Mapped(shapely.Point(x, y), number=int(x + y)) for y in (0, 400) for x in range(0, 2000, 10)]
    got = mapped_trees.planted(single, gums, ANYWHERE, shapely.box(-10, -10, 2010, 250))
    assert (got.xy[:, 1] == 0).sum() == 200 and 30 < (got.xy[:, 1] == 400).sum() < 90


def test_a_tree_on_the_verge_moves_out_and_one_on_the_road_is_left_out():
    clear = shapely.LineString([(0, 0), (100, 0)]).buffer(7.0)
    xy, keep = mapped_trees.off_the_road([[50, 9], [50, 5.5], [50, -6], [50, 2]], clear)
    assert keep.tolist() == [True, True, True, False]
    assert xy[0].tolist() == [50, 9] and np.allclose(xy[1:3], [[50, 7.05], [50, -7.05]])
    assert not shapely.contains_xy(clear, *xy[keep].T).any()


def test_a_made_up_tree_gives_way_to_a_mapped_one_near_it():
    assert mapped_trees.replaced(np.array([[0, 0], [4, 0], [30, 0]]), np.array([[1.0, 0.0]])).tolist() == [True, True, False]
    assert not mapped_trees.replaced(np.zeros((3, 2)), np.zeros((0, 2))).any()


@pytest.mark.parametrize("tags, want", [
    ({"genus": "Pinus"}, species.PINE), ({"species": "Populus nigra", "leaf_type": "broadleaved"}, species.UPRIGHT),
    ({"species": "Livistona australis"}, species.PALM_FAN), ({"species:en": "Coconut Palm"}, species.PALM_FEATHER),
    ({"leaf_type": "palm"}, species.PALM_FEATHER), ({"taxon": "Arecaceae"}, species.PALM_FEATHER),
    ({"species": "Acer palmatum", "taxon:en": "Japanese Maple"}, species.SHADE_TREE),
    ({"genus": "Araucaria", "leaf_type": "needleleaved"}, species.NORFOLK_PINE),
    ({"leaf_type": "needleleaved"}, species.CONIFER), ({"leaf_cycle": "deciduous"}, species.DECIDUOUS),
    ({"leaf_type": "broadleaved"}, None), ({}, None),
    ({"genus": "Unknownia", "leaf_type": "needleleaved"}, species.CONIFER)])
def test_the_map_s_words_for_a_tree(tags, want):
    assert trees.family(tags) == want


def _extract(path):
    to_lonlat = Transformer.from_crs(28355, LONLAT_CRS, always_xy=True)
    nodes, body = [], []
    for points, tags in (([(0, 0), (300, 0)], {"highway": "residential"}),
                         ([(10, 20), (110, 20)], {"natural": "tree_row", "genus": "Pinus", "height": "15 m"}),
                         ([(200, 30)], {"natural": "tree", "species:en": "English Oak"}),
                         ([(210, 30)], {"natural": "tree", "level": "2"})):
        refs = []
        for x, y in points:
            lon, lat = to_lonlat.transform(E0 + x, N0 + y)
            nodes.append(f'<node id="{len(nodes) + 1}" lon="{lon:.7f}" lat="{lat:.7f}"/>')
            refs.append(f'<nd ref="{len(nodes)}"/>')
        if len(points) == 1:
            tagged = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
            nodes[-1] = nodes[-1].replace("/>", f">{tagged}</node>")
            continue
        body.append(f'<way id="{len(body) + 1}">' + "".join(refs)
                    + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")
    path.write_text('<osm version="0.6">' + "".join(nodes + body) + "</osm>", encoding="utf-8")
    return path


def test_the_region_s_trees_come_from_the_index_and_from_no_public_server(tmp_path):
    out, bbox = tmp_path / "i.sqlite", (E0 - 200, N0 - 200, E0 + 500, N0 + 200)
    index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    settings = replace(config.load(), cache_dir=tmp_path, osm_index=str(out))
    got, tree = australia(55).mapped_trees(bbox, settings)
    assert (tree.family, tree.shape.geom_type) == (species.SHADE_TREE, "Point")
    assert (got.family, got.height_m, got.number) == (species.PINE, 15.0, 2)
    assert got.shape.length == pytest.approx(100, abs=0.1)
    assert australia(55).mapped_trees(bbox, replace(settings, osm_index="")) == []
    assert australia(55).mapped_trees(bbox, replace(settings, osm_index=str(tmp_path / "none.sqlite"))) == []
    assert region_for(147.3, -42.8).mapped_trees is None  # Tasmania's canopy model has the crowns themselves


def test_an_index_from_before_the_single_trees_has_the_rows(tmp_path):
    out, bbox = tmp_path / "i.sqlite", (E0 - 200, N0 - 200, E0 + 500, N0 + 200)
    index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    with closing(sqlite3.connect(out)) as con, con:
        kinds = json.loads(con.execute("SELECT value FROM meta WHERE key = 'feature_kinds'").fetchone()[0])
        del kinds["tree"]
        con.execute("UPDATE meta SET value = ? WHERE key = 'feature_kinds'", (json.dumps(kinds),))
    settings = replace(config.load(), cache_dir=tmp_path, osm_index=str(out))
    assert [t.shape.geom_type for t in australia(55).mapped_trees(bbox, settings)] == ["LineString"]


# -- the scenery stage -------------------------------------------------------------------------------------------------

S, XY, HEADING = straight()
C = {"s": S, "xy": XY, "heading": HEADING}
SEC = {"half_left": np.full(len(S), 3.0), "half_right": np.full(len(S), 3.0)}
CLEAR = shapely.LineString(XY).buffer(7.0)


class Region:
    def __init__(self, *found):
        self.mapped_trees = lambda bbox, settings: list(found)


def test_the_rows_join_the_other_trees_and_take_the_place_of_those_among_them():
    made_up = scenery.Trees(np.array([[100.0, 21.0], [100.0, 60.0]]), np.array([18.0, 20.0]))
    house = shapely.box(180, 15, 200, 30)
    got, family, gone = scenery_stage._mapped_trees(Region(row((50, 20), (350, 20))), None, made_up, None, C,
                                                    CLEAR, [house], None)
    assert np.array_equal(got.xy[:2], made_up.xy) and gone.tolist()[:2] == [True, False] and not gone[2:].any()
    assert family[:2].tolist() == [None, None] and set(family[2:]) == {species.DRY_SMOOTH}
    assert len(got) == len(family) == len(gone) and 2 + 34 < len(got) < 2 + 41  # but for the house's
    assert not shapely.contains_xy(house, *got.xy[2:].T).any()


def test_a_tree_in_a_town_is_a_street_tree():
    houses = [shapely.box(x, 20, x + 10, 30) for x in range(400, 600, 18)]
    none = scenery.Trees(np.zeros((0, 2)), np.zeros(0))
    found = [row((450, 12), (550, 12)), row((450, 500), (550, 500), number=8), mapped_trees.Mapped(shapely.Point(500, 45)),
             mapped_trees.Mapped(shapely.Point(520, 45), family=species.PINE)]
    got, family, _ = scenery_stage._mapped_trees(Region(*found), None, none, None, C, CLEAR, houses, None)
    town = got.xy[:, 1] < 100
    assert set(family[town]) == {species.STREET, species.PINE} and set(family[~town]) == {species.DRY_SMOOTH}
    # A share of those unnamed are gums, but not in Europe.
    europe = LcdbMap([], elsewhere=woods.GRAZED, planting=woods.planting(wood=(woods.D,)))
    _, family, _ = scenery_stage._mapped_trees(Region(*found), None, none, europe, C, CLEAR, houses, None)
    assert set(family[town]) == {species.DECIDUOUS, species.PINE} and set(family[~town]) <= {species.OAK, species.WILLOW}


def test_where_the_state_has_its_own_map_its_trees_stand():
    states = scenery.Trees(np.array([[200.0, 20.0], [150.0, 60.0]]), np.array([9.0, 7.0]), np.array([True, False]))
    found = [mapped_trees.Mapped(shapely.Point(x, 25), number=x) for x in (180, 240, 300)]
    got, family, gone = scenery_stage._mapped_trees(Region(*found), None, states, None, C, CLEAR, [], None)
    assert got.xy[:, 0].tolist() == [200, 150, 300] and got.is_measured.tolist() == [True, False, False]
    assert len(family) == len(gone) == 3 and not gone.any()


def test_without_mapped_trees_the_others_are_as_they_were():
    made_up = scenery.Trees(np.array([[100.0, 21.0]]), np.array([18.0]))

    def broken(bbox, settings):
        raise OSError("down")

    failing = Region()
    failing.mapped_trees = broken
    for region in (object(), Region(), failing):
        assert scenery_stage._mapped_trees(region, None, made_up, None, C, CLEAR, [], None) == (made_up, None, None)


def test_trees_may_stand_anywhere_on_a_nature_strip_but_not_on_a_footpath():
    tags = {"highway": "tertiary", "width": "8"}
    for strips, there in ((True, False), (False, True)):
        p = plan_of(tags=tags, strips=strips, parcels=lambda boxes: [shapely.box(0, 4 + 3.0, 1000, 60)])
        kb = kerbs.Kerbs.from_section(kerbs.arrays(p))
        clear, _ = kerbs.clear_zones(XY, HEADING, p.half["L"], p.half["R"], kb, 4.0, 2.0)
        assert shapely.contains_xy(clear, 500, 4 + 1.3) == there and shapely.contains_xy(clear, 500, 4 + 0.5)
