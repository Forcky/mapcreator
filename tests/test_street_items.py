"""Benches, bins, post boxes and the like where they're mapped (`core.street_items`): where they stand and face, their
models, and OSM's from the index."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import rain
from mapcreator.core import street_items as si
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.osm import street_items as osm
from mapcreator.regions import TASMANIA, australia

S = np.arange(0.0, 401.0, 2.0)
XY = np.column_stack([S, np.zeros(len(S))])  # east
H, HALF = np.zeros(len(S)), np.full(len(S), 4.0)
FRAME = LocalFrame(0.0, 0.0, 0.0)


def plan(*items, **kw):
    return si.plan(list(items), S, XY, H, HALF, HALF, **kw)


def item(x, y, kind=si.BENCH, **kw):
    return si.Item((x, y), kind, **kw)


def flat(e, n):
    return np.full(np.shape(e), 10.0)


def test_each_stands_where_its_mapped_and_one_on_the_road_is_moved_off_it_or_left_out():
    got, stats = plan(item(100, 9), item(200, -5), item(300, 1), item(150, 60))
    np.testing.assert_allclose([p.xy for p in got], [(100, 9), (200, -6)])
    assert stats == {"placed": {"bench": 2}, "left_out": {"on_the_road": 1}}
    kerbed = {"L": np.ones(len(S), bool), "R": np.ones(len(S), bool)}
    assert plan(item(200, -5), kerbed=kerbed)[0][0].xy[1] == -5.0
    assert plan(item(200, -4.2), kerbed=kerbed)[0][0].xy[1] == pytest.approx(-4 - si.KERB_M)


def test_none_stands_in_a_building_a_side_road_against_another_or_on_a_bridge():
    shop, mouth = shapely.box(90, 8, 110, 20), shapely.box(190, 0, 210, 30)
    bridge = (S > 250) & (S < 350)
    got, stats = plan(item(100, 10), item(200, 10), item(300, 10), item(50, 10), item(50.4, 10), item(0, 10),
                      buildings=[shop], zones=[mouth, None], blocked=bridge)
    assert [p.xy[0] for p in got] == [50]
    assert stats["left_out"] == {"in_a_building": 1, "in_the_way": 1, "off_the_ground": 1, "against_another": 1, "past_the_ends": 1}


def test_none_stands_in_a_side_street_but_one_on_a_paths_edge_does():
    street, path = shapely.box(90, 4, 98, 60), shapely.box(0, 12, 400, 14.4)
    zone = mesh_stage._well_inside(shapely.union_all([street, path]))
    got, stats = plan(item(94, 8, si.FLAGPOLE), item(200, 12.2), item(300, 13.2), item(350, 9), zones=[zone, mesh_stage._well_inside(None)])
    assert [p.xy[0] for p in got] == [200, 350] and stats["left_out"] == {"in_the_way": 2}


def test_each_faces_as_mapped_or_away_from_the_road():
    got = plan(item(100, 10), item(200, -10), item(300, 10, faces=90.0))[0]
    np.testing.assert_allclose([p.faces for p in got], [(0, 1), (0, -1), (1, 0)], atol=1e-9)


@pytest.mark.parametrize("kind,tall", [(si.BENCH, 0.85), (si.BIN, 1.25), (si.POST_BOX, 1.3), (si.PHONE, 2.35), (si.PICNIC, 0.75),
                                       (si.FLAGPOLE, si.FLAGPOLE_M)])
def test_each_kind_stands_on_the_ground_as_high_as_it_should_and_nothing_is_solid(kind, tall):
    built = si.build(plan(item(100, 10, kind))[0], FRAME, flat)
    (m,) = built.meshes
    assert m.positions[:, 1].max() == pytest.approx(10.0 + tall, abs=0.01) and m.positions[:, 1].min() < 10.0
    assert m.renderable and m.name.startswith(si.PREFIX) and m.lod_out_m == si.LOD_M
    assert 12 <= len(m.triangles) <= 84 and ((m.uvs >= 0) & (m.uvs <= 1)).all()
    # Every face looks outward.
    p = m.positions[m.triangles]
    turn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert (np.einsum("ij,ij->i", turn, m.normals[m.triangles[:, 0]]) > 0).all()
    assert np.abs(m.positions[:, [0, 2]] - (100, -10)).max() < 1.0
    assert list(built.materials) == [si.MATERIAL] == list(built.textures) and si.MATERIAL in rain.KINDS


def test_a_bench_has_its_back_to_the_road_or_none_and_a_flagpole_the_height_its_mapped_at():
    back = si.build(plan(item(100, 10))[0], FRAME, flat).meshes[0]
    high = back.positions[back.positions[:, 1] > 10.6]
    assert (-high[:, 2]).max() < 10.0  # nearer the road than its middle
    assert si.build(plan(item(100, 10, back=False))[0], FRAME, flat).meshes[0].positions[:, 1].max() < 10.5
    for given, tall in ((12.0, 12.0), (99.0, si.FLAGPOLES_M[1])):
        built = si.build(plan(item(100, 10, si.FLAGPOLE, height_m=given))[0], FRAME, flat)
        assert built.meshes[0].positions[:, 1].max() == pytest.approx(10 + tall, abs=0.01)


def test_nothing_is_built_off_the_ground_or_from_nothing():
    built = si.build(plan(item(100, 10))[0], FRAME, lambda e, n: np.full(np.shape(e), np.nan))
    assert built.meshes == [] and built.materials == built.textures == {}
    assert plan() == ([], {"placed": {}, "left_out": {}}) and si.build([], FRAME, flat).meshes == []


@pytest.mark.parametrize("text,want", [("90", 90.0), ("NE", 45.0), ("wnw", 292.5), ("-10", 350.0), ("180°", 180.0),
                                       ("90-270", None), ("both", None), ("nan", None), (None, None)])
def test_a_direction_tag_is_read_where_its_one_way(text, want):
    assert osm.bearing(text) == want


def test_what_stands_in_the_open_comes_from_the_index(monkeypatch):
    def there(**tags):
        return SimpleNamespace(shape=shapely.Point(5, 6), tags=tags)

    monkeypatch.setattr(osm.features, "query", lambda path, kind, box, epsg: [
        there(amenity="bench", backrest="no", direction="N"), there(amenity="post_box"), there(man_made="flagpole", height="12 m"),
        there(amenity="telephone", indoor="yes"), there(amenity="bench", level="1"), there(advertising="billboard"),
        there(amenity="waste_basket", disused="yes"), there(leisure="picnic_table", height="1")])
    got = osm.street_items(SimpleNamespace(osm_index="x"), (0, 0, 9, 9), 28355)
    assert [i.kind for i in got] == [si.BENCH, si.POST_BOX, si.FLAGPOLE, si.PICNIC]
    assert (got[0].back, got[0].faces, got[0].xy) == (False, 0.0, (5, 6)) and got[1].back
    assert [i.height_m for i in got] == [None, None, 12.0, None]


def test_an_index_from_before_leaves_the_track_without_them(tmp_path):
    for region in (TASMANIA, australia(56)):
        assert region.street_items((0, 0, 1, 1), SimpleNamespace(osm_index=None)) == []
        assert region.street_items((0, 0, 1, 1), SimpleNamespace(osm_index=tmp_path / "none.sqlite")) == []


def test_a_post_box_is_the_country_s_colour_and_nothing_else_changes():
    from mapcreator.core import road_rules

    red, yellow = np.asarray(si.atlas(), float), np.asarray(si.atlas(dict(road_rules.GERMANY.street_paints)), float)
    cells = {name: slice(k * si.CELL_PX, (k + 1) * si.CELL_PX) for k, name in enumerate(si.CELLS)}
    changed = {name for name, cell in cells.items() if not np.array_equal(red[:, cell], yellow[:, cell])}
    assert changed == {"red", "slot"} and yellow[40:60, cells["red"], 1].mean() > 150 > 60 > red[40:60, cells["red"], 1].mean()
    assert not road_rules.NORWAY.street_paints and not road_rules.BELGIUM.street_paints and not road_rules.AUSTRALIA.street_paints
    assert set(dict(road_rules.BRITAIN.street_paints)) == {"phone", "band"}  # red phone boxes, and a post box as ever
    assert all(set(dict(r.street_paints)) <= set(si.CELLS) for r in vars(road_rules).values() if isinstance(r, road_rules.RoadRules))
