"""Playgrounds (`core.playgrounds`): their ground, the swings and slides made up for them, and OSM's from the index."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config
from mapcreator.core import grass, validate
from mapcreator.core import playgrounds as pg
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import mesh_stage, scenery_stage
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import features, index, playgrounds
from mapcreator.regions import TASMANIA, australia
from mapcreator.regions.new_zealand import NEW_ZEALAND

E0, N0 = 500_000.0, 5_800_000.0
FRAME = LocalFrame(E0, N0, 0.0)
ROAD = np.array([(E0 - 200.0, N0), (E0 + 300.0, N0)])


def box(wide, deep, x=0.0, y=20.0):
    return shapely.box(E0 + x, N0 + y, E0 + x + wide, N0 + y + deep)


def point(x, y):
    return shapely.Point(E0 + x, N0 + y)


def settled(*shapes, **how):
    return pg.settled([pg.Playground(s, **how) for s in shapes], ROAD)


def rooms(planned):
    """The room each thing takes up."""
    out = []
    for kind, e, n, ax, ay, _ in planned:
        x, y = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]).T * np.array(pg.ROOM_M[int(kind)])[:, None] / 2
        out.append(shapely.Polygon(np.column_stack([e + ax * x - ay * y, n + ay * x + ax * y])))
    return out


def flat(e, n):
    return np.full(np.shape(e), 10.0)


# -- where they are ----------------------------------------------------------------------------------------------------

def test_an_outline_is_drawn_whole_and_a_point_or_a_park_gets_a_patch():
    small, park, dot = box(20, 12), box(60, 50, x=60), point(-60, 40)
    found = settled(small, park, dot)
    assert [p.ground for p in found] == [pg.BARK] * 3
    assert found[0].shape.area == pytest.approx(small.area)
    assert park.contains(found[1].shape) and 200 < found[1].shape.area < 247
    assert found[2].shape.contains(dot) and 130 < found[2].shape.area < 154


def test_a_large_one_is_drawn_whole_where_the_map_says_what_it_s_of():
    area = box(45, 40)
    assert settled(area, ground=pg.SAND)[0].shape.area == pytest.approx(area.area)
    assert settled(box(200, 100), ground=pg.SAND)[0].shape.area < 250
    assert settled(box(200, 100), ground=pg.GRASS)[0].shape.area == pytest.approx(20_000)


def test_one_mapped_twice_is_drawn_once():
    inner, outer = box(15, 10, x=5, y=25), box(40, 30)
    (one,) = settled(outer, inner, point(8, 28), point(48, 30))  # the last is 8 m outside
    assert one.shape.equals(inner)


def test_none_lies_across_the_road_far_from_it_or_on_its_verge():
    assert settled(box(20, 20, y=-10), box(20, 20, y=200), point(0, 0.0), box(3, 3)) == []
    (beside,) = settled(box(20, 20, y=2))
    assert beside.shape.distance(shapely.LineString(ROAD)) == pytest.approx(pg.ROADSIDE_M, abs=0.01)


# -- what stands on them -----------------------------------------------------------------------------------------------

def test_the_largest_that_fits_stands_in_it_with_room_round_everything():
    usual = pg.plan(settled(box(20, 14)))
    assert usual[:, 0].tolist() == [pg.UNIT, pg.SWINGS, pg.ROCKER, pg.ROCKER]
    each = rooms(usual)
    assert all(box(20, 14).buffer(0.01).contains(r) for r in each)
    assert shapely.union_all(each).area == pytest.approx(sum(r.area for r in each))
    assert pg.plan(settled(box(8, 5)))[:, 0].tolist() == [pg.TOWER]
    assert pg.plan(settled(box(6, 6)))[:, 0].tolist() == [pg.SWINGS]
    assert pg.plan(settled(box(30, 20), ground=pg.SAND))[:, 0].tolist().count(pg.SWINGS) == 2


def test_a_covered_one_has_a_sail_over_it_if_there_s_room():
    assert pg.plan(settled(box(20, 14), covered=True))[0, 0] == pg.SHADED_UNIT
    assert pg.plan(settled(box(8.2, 6.5), covered=True))[0, 0] == pg.SHADED_TOWER
    assert pg.plan(settled(box(8, 5), covered=True))[0, 0] == pg.TOWER


def test_it_lies_as_its_outline_does():
    turned = shapely.affinity.rotate(box(20, 14), 30)
    planned = pg.plan(settled(turned))
    assert planned[0, 0] == pg.UNIT and all(turned.buffer(0.01).contains(r) for r in rooms(planned))


def test_nothing_stands_where_it_s_blocked():
    path = box(2, 14, x=9)
    planned = pg.plan(settled(box(20, 14)), path)
    assert len(planned) and not any(r.intersects(path) for r in rooms(planned))
    assert len(pg.plan(settled(box(20, 14)), box(20, 14))) == 0 and len(pg.plan([])) == 0


@pytest.mark.parametrize("kind", range(6))
def test_each_fits_the_room_it_s_given_and_faces_outwards(kind):
    pos, nrm, role, tri, solid = pg.model(kind)
    length, width = pg.ROOM_M[kind]
    assert np.abs(pos[:, 0]).max() <= length / 2 and np.abs(pos[:, 1]).max() <= width / 2
    assert len(pos) == len(nrm) == len(role) and role.max() <= pg.DARK
    p = pos[tri]
    assert ((np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * nrm[tri].mean(axis=1)).sum(axis=1) > 0).all()
    assert (len(solid) == 0) == (kind == pg.ROCKER)


def test_it_s_built_on_the_ground_and_solid_only_near_the_road():
    def slope(e, n):
        return 10.0 + 0.03 * (np.asarray(n, float) - N0)

    near, far = settled(box(20, 14)), settled(box(20, 14, x=100, y=100))
    planned = pg.plan(near + far)
    meshes, stats = pg.build(planned, ROAD, FRAME, slope)
    assert stats == {"swings": 2, "climbing_frames": 2, "rockers": 4, "shade_sails": 0, "too_steep": 0, "solid": 4}
    for m in meshes:
        m.validate()
        e, n, h = FRAME.from_ac(m.positions)
        up = h - slope(e, n)
        assert -0.8 < up.min() < 0.0 and 1.5 < up.max() < 3.5
        p = m.positions.astype(float)[m.triangles]
        face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        assert ((face * m.normals[m.triangles].mean(axis=1)).sum(axis=1) > 0).all()
    solid = [m for m in meshes if not m.renderable]
    assert solid and all(FRAME.from_ac(m.positions)[1].max() < N0 + 40 for m in solid)
    assert any(solid[0].name.startswith(prefix) for _, prefix in validate.NET_COLLIDERS)
    assert {m.material for m in meshes} - {"walls"} == set(pg.materials())


def test_a_slide_goes_downhill():
    one = pg.plan(settled(box(20, 14)))[:1]
    (e0, n0), (x, y) = one[0, 1:3], one[0, 3:5]
    for rise in (0.08, -0.08):
        (drawn, _), _ = pg.build(one, ROAD, FRAME, lambda e, n: rise * ((e - e0) * x + (n - n0) * y))
        e, n, _ = FRAME.from_ac(drawn.positions[np.isclose(drawn.uvs[:, 0], (pg.SLIDE + 0.5) / 8)])
        assert ((e.mean() - e0) * x + (n.mean() - n0) * y) * rise < -0.1


def test_none_is_built_on_a_bank_or_off_the_ground():
    planned = pg.plan(settled(box(20, 14)))
    meshes, stats = pg.build(planned, ROAD, FRAME, lambda e, n: 0.5 * (np.asarray(n, float) - N0))
    assert meshes == [] and stats["too_steep"] == len(planned)
    assert pg.build(planned, ROAD, FRAME, lambda e, n: np.full(np.shape(e), np.nan))[0] == []


# -- in the stages -----------------------------------------------------------------------------------------------------

def test_the_ground_is_what_s_mapped():
    kinds = {pg.SAND: grass.SAND, pg.BARK: grass.GRAVEL, pg.RUBBER: grass.COURT, pg.GRASS: grass.OVAL, "": grass.GRAVEL}
    found = [pg.Playground(box(20, 14, x=40 * k), ground) for k, ground in enumerate(kinds)]
    region = SimpleNamespace(buildings=lambda bbox, settings: [], building_records=None,
                             playgrounds=lambda bbox, settings: found)
    city = mesh_stage._city_ground(region, None, ROAD)
    gmap = grass.GroundMap([])
    gmap.paved, gmap.yards = city.paved, city
    at = np.array([(E0 + 40 * k + 10, N0 + 27) for k in range(len(kinds))])
    assert gmap.materials(at, np.full(len(at), 27.0)).tolist() == [grass.BY_KEY[k].material for k in kinds.values()]


def test_the_scenery_stage_keeps_it_clear_of_trees_and_leaves_nothing_stale(tmp_path):
    credits: list = []
    trees = np.array([(E0 + 10, N0 + 27), (E0 + 400, N0)])
    summary = scenery_stage._playgrounds(settled(box(20, 14)), tmp_path, credits, [box(5, 5, x=50)], trees)
    planned = pg.load(tmp_path / scenery_stage.PLAYGROUNDS)
    assert summary == {"found": 1, "things": len(planned), "by_ground": {pg.BARK: 1}} and len(planned)
    assert [a.dataset for a in credits] == ["Playgrounds"]
    assert not any(r.dwithin(shapely.Point(trees[0]), 1.1) for r in rooms(planned))
    assert scenery_stage._playgrounds([], tmp_path, credits, [], trees) == {}
    assert not (tmp_path / scenery_stage.PLAYGROUNDS).exists()


def test_and_clear_of_the_benches_mapped_there():
    items = [SimpleNamespace(xy=(E0 + 3, N0 + 25))]
    region = SimpleNamespace(street_items=lambda bbox, settings: items)
    assert scenery_stage._benches(region, None, settled(box(20, 14))).tolist() == [[E0 + 3, N0 + 25]]
    assert scenery_stage._benches(region, None, []).shape == scenery_stage._benches(None, None, settled(box(20, 14))).shape
    region.street_items = lambda bbox, settings: 1 / 0
    assert scenery_stage._benches(region, None, settled(box(20, 14))).shape == (0, 2)


def test_a_source_that_fails_costs_the_playgrounds_not_the_track():
    class Region:
        @staticmethod
        def playgrounds(bbox, settings):
            raise OSError("no index")

    assert mesh_stage.mapped_playgrounds(Region, None, ROAD) == []
    assert mesh_stage.mapped_playgrounds(object(), None, ROAD) == []


# -- OSM's -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("surface, ground", [
    (None, ""), ("sand", pg.SAND), ("woodchips", pg.BARK), ("Rubber;sand", pg.RUBBER), ("artificial_turf", pg.GRASS),
    ("concrete", pg.RUBBER), ("something", "")])
def test_a_playground_s_ground_goes_by_its_surface(surface, ground):
    assert playgrounds.ground_of({} if surface is None else {"surface": surface}) == ground


def _extract(path):
    to_lonlat = Transformer.from_crs(28355, LONLAT_CRS, always_xy=True)
    nodes, body = [], []

    def node(x, y, tags=()):
        lon, lat = to_lonlat.transform(E0 + x, N0 + y)
        nodes.append(f'<node id="{len(nodes) + 1}" lon="{lon:.7f}" lat="{lat:.7f}">'
                     + "".join(f'<tag k="{a}" v="{b}"/>' for a, b in tags) + "</node>")
        return len(nodes)

    node(-60, 30, [("leisure", "playground"), ("name", "Example")])
    for k, tags in enumerate(({"surface": "sand", "covered": "yes"}, {"building": "roof"}, {"indoor": "yes"}, {"layer": "1"},
                              {"disused": "yes"})):
        refs = [node(50 * k + x, 20 + y) for x, y in ((0, 0), (20, 0), (20, 14), (0, 14))]
        body.append(f'<way id="{k + 1}">' + "".join(f'<nd ref="{r}"/>' for r in refs + refs[:1])
                    + "".join(f'<tag k="{a}" v="{b}"/>' for a, b in {"leisure": "playground", **tags}.items()) + "</way>")
    path.write_text('<osm version="0.6">' + "".join(nodes + body) + "</osm>", encoding="utf-8")
    return path


BBOX = (E0 - 500, N0 - 500, E0 + 500, N0 + 500)


def _settings(tmp_path, osm_index=""):
    return replace(config.load(), cache_dir=tmp_path, osm_index=str(osm_index))


def test_the_region_s_playgrounds_are_those_in_the_open(tmp_path):
    out = tmp_path / "i.sqlite"
    assert index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")["playground"] == 6
    found = sorted(australia(55).playgrounds(BBOX, _settings(tmp_path, out)), key=lambda p: p.shape.area)
    assert [(p.shape.geom_type, p.ground, p.covered) for p in found] == [("Point", "", False), ("Polygon", pg.SAND, True)]
    assert all(r.playgrounds is not None for r in (TASMANIA, NEW_ZEALAND))
    assert australia(55).playgrounds(BBOX, _settings(tmp_path)) == []


def test_an_index_from_before_the_playgrounds_gives_none(tmp_path, monkeypatch):
    out = tmp_path / "i.sqlite"
    with monkeypatch.context() as m:
        m.setattr(features, "KINDS", {k: v for k, v in features.KINDS.items() if k != "playground"})
        index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    assert australia(55).playgrounds(BBOX, _settings(tmp_path, out)) == []
