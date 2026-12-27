"""Sports grounds (`core.sports_grounds`): their ground, posts, nets and lines, and OSM's from the index."""

from dataclasses import replace

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config
from mapcreator.core import grass, paved, validate
from mapcreator.core import sports_grounds as sg
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import features, index, sports
from mapcreator.regions import TASMANIA, australia

E0, N0 = 500_000.0, 5_800_000.0
FRAME = LocalFrame(E0, N0, 0.0)
ROAD = np.array([(E0 - 200.0, N0), (E0 + 300.0, N0)])


def box(wide, deep, x=0.0, y=20.0):
    return shapely.box(E0 + x, N0 + y, E0 + x + wide, N0 + y + deep)


def oval(length=165.0, width=135.0, y=20.0):
    c = shapely.Point(E0, N0 + y + width / 2).buffer(1.0, quad_segs=12)
    return shapely.affinity.scale(c, length / 2, width / 2)


def planned(*pitches, blocked=None):
    return sg.plan(sg.settled(list(pitches), ROAD), blocked)


def posts(kit, least=2.0):
    """The upright sticks at least so high: along and across from the frame's origin, and how high."""
    s = kit.sticks
    s = s[(np.hypot(*(s[:, :2] - s[:, 3:5]).T) < 0.01) & (s[:, 5] >= least)]
    return np.column_stack([s[:, :2] - (E0, N0), s[:, 5]])


def flat(e, n):
    return np.full(np.shape(e), 10.0)


# -- what's where ------------------------------------------------------------------------------------------------------

def test_a_football_oval_has_four_posts_at_each_end_the_two_in_the_middle_the_tallest():
    p = posts(planned(sg.Pitch(oval(), (sg.AFL,))))
    assert len(p) == 8
    for end in (p[p[:, 0] < 0], p[p[:, 0] > 0]):
        across = end[np.argsort(end[:, 1])]
        np.testing.assert_allclose(np.diff(across[:, 1]), 6.4, atol=0.01)
        assert across[1, 2] == across[2, 2] > across[0, 2] == across[3, 2]
        np.testing.assert_allclose(np.abs(end[:, 0]), 82.5, atol=0.2)


def test_the_arcs_stay_inside_the_boundary():
    shape = oval()
    lines = planned(sg.Pitch(shape, (sg.AFL,))).lines
    middles = shapely.points((lines[:, :2] + lines[:, 2:4]) / 2)
    assert (shapely.distance(shape, middles) < 0.6).all() and len(lines) > 100


def test_rugby_s_posts_stand_on_the_goal_lines_inside_its_in_goals():
    p = posts(planned(sg.Pitch(box(120, 68), ("rugby_league",))))
    assert len(p) == 4
    np.testing.assert_allclose(np.sort(np.unique(np.round(p[:, 0], 2))), [10, 110])
    kit = planned(sg.Pitch(box(120, 68), ("rugby_league",)))
    bar = kit.sticks[kit.sticks[:, 2] == 3.0]
    assert len(bar) == 2 and np.hypot(*(bar[:, :2] - bar[:, 3:5]).T) == pytest.approx([5.6, 5.6])


def test_a_soccer_pitch_has_full_size_goals_and_a_small_one_smaller():
    for shape, wide in ((box(100, 62), 7.32), (box(60, 40), 5.0)):
        p = posts(planned(sg.Pitch(shape, (sg.SOCCER,))))
        assert len(p) == 4 and np.ptp(p[p[:, 0] < 30][:, 1]) == pytest.approx(wide)


def test_an_area_mapped_round_several_tennis_courts_has_as_many_as_fit():
    one = planned(sg.Pitch(box(23.8, 11), (sg.TENNIS,)))
    slab = planned(sg.Pitch(box(36, 18), (sg.TENNIS,)))
    three = planned(sg.Pitch(box(50, 36), (sg.TENNIS,)))  # side by side, across it
    assert [len(k.panels) // 2 for k in (one, slab, three)] == [1, 1, 3]
    np.testing.assert_allclose(three.panels[:, 1] - N0, 38, atol=0.01)  # their nets are in line, along the middle


def test_netball_and_basketball_have_a_post_at_each_end_and_half_a_court_has_one():
    assert len(posts(planned(sg.Pitch(box(30.5, 15.3), (sg.NETBALL,))))) == 2
    full, half = (planned(sg.Pitch(box(*size), (sg.BASKETBALL,))) for size in ((28, 15), (12, 10)))
    assert len(posts(full)) == len(full.panels) == 2 and len(full.lines) > 20
    assert len(posts(half)) == len(half.panels) == 1 and not len(half.lines)


def test_a_cricket_ground_has_a_strip_in_its_middle_unless_one_is_mapped():
    ground = sg.Pitch(oval(), (sg.CRICKET,))
    (strip,) = sg.strips(sg.settled([ground], ROAD))
    assert strip.centroid.distance(ground.shape.centroid) < 0.01 and strip.area == pytest.approx(75)
    mapped = sg.settled([ground, sg.Pitch(box(3, 25, y=80), (sg.CRICKET,))], ROAD)
    assert sg.strips(mapped) == [] and [p.ground for p in mapped] == [sg.GRASS, sg.COURT]


def test_two_fields_mapped_over_each_other_have_one_set_of_posts():
    kit = planned(sg.Pitch(box(100, 62, x=-50, y=40), (sg.SOCCER,)), sg.Pitch(oval(), (sg.AFL,)))
    assert len(posts(kit)) == 8


def test_nothing_stands_where_it_s_blocked_and_no_pitch_lies_across_the_road():
    shape = box(100, 62)
    assert len(posts(planned(sg.Pitch(shape, (sg.SOCCER,)), blocked=box(30, 62, x=-10)))) == 2
    assert sg.settled([sg.Pitch(box(100, 62, y=-30), (sg.SOCCER,))], ROAD) == []
    assert sg.settled([sg.Pitch(box(100, 62, y=200), (sg.SOCCER,))], ROAD) == []


def test_a_pitch_with_no_sport_and_no_surface_is_left_as_it_was():
    assert sg.settled([sg.Pitch(box(50, 40)), sg.Pitch(box(50, 40), ("equestrian",))], ROAD) == []
    (known,) = sg.settled([sg.Pitch(box(50, 40), (), sg.GRASS)], ROAD)
    assert not len(planned(known))


# -- built -------------------------------------------------------------------------------------------------------------

def test_they_re_built_on_the_ground_facing_outwards_and_only_posts_near_the_road_are_solid():
    def slope(e, n):
        return 10.0 + 0.02 * (np.asarray(n, float) - N0)

    kit = planned(sg.Pitch(box(28, 15), (sg.BASKETBALL,)), sg.Pitch(oval(y=60), (sg.AFL,)),
                  sg.Pitch(box(36, 18, x=60), (sg.TENNIS,)))
    meshes, stats = sg.build(kit, ROAD, FRAME, slope)
    assert stats["solid"] == 4 and stats["nets"] == 2 and stats["lines"] == len(kit.lines)
    for m in meshes:
        m.validate()
        p = m.positions.astype(float)[m.triangles]
        face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        assert ((face * m.normals[m.triangles].mean(axis=1)).sum(axis=1) > 0).all(), m.name
        e, n, h = FRAME.from_ac(m.positions)
        up = h - slope(e, n)
        if m.name.startswith(sg.LINE_MESH):
            np.testing.assert_allclose(up, sg.LIFT_M, atol=1e-3)
        else:
            assert -0.2 < up.min() and up.max() < 9.1
    solid = [m for m in meshes if m.name.startswith(sg.COLLIDER_MESH)]
    assert solid and not any(m.renderable for m in solid)
    assert any(solid[0].name.startswith(prefix) for _, prefix in validate.NET_COLLIDERS)
    assert {m.material for m in meshes} - {"walls"} == set(sg.materials())


def test_nothing_is_built_off_the_ground():
    kit = planned(sg.Pitch(box(28, 15), (sg.BASKETBALL,)))
    assert sg.build(kit, ROAD, FRAME, lambda e, n: np.full(np.shape(e), np.nan))[0] == []


def test_a_kit_is_the_same_once_saved(tmp_path):
    kit = planned(sg.Pitch(box(36, 18), (sg.TENNIS,)))
    sg.save(tmp_path / "k.npz", kit)
    np.testing.assert_array_equal(sg.load(tmp_path / "k.npz").lines, kit.lines)


# -- the ground --------------------------------------------------------------------------------------------------------

def test_an_oval_is_mown_and_a_court_painted_whatever_the_map_says():
    pitches = sg.settled([sg.Pitch(oval(), (sg.AFL,)), sg.Pitch(box(36, 18, x=100), (sg.TENNIS,))], ROAD)
    # A city centre round it doesn't pave the oval.
    roofs = [box(20, 20, x=x, y=y) for x in range(-120, 120, 25) for y in (160, 185, 210)]
    city = paved.Roofs(roofs, courts=sg.grounds(pitches, sg.COURT), ovals=sg.grounds(pitches, sg.GRASS))
    gmap = grass.GroundMap([])
    gmap.paved, gmap.yards = city.paved, city
    at = np.array([(E0, N0 + 60), (E0 + 118, N0 + 29), (E0, N0 + 200), (E0 - 190, N0 + 20)])
    names = gmap.materials(at, np.full(4, 30.0)).tolist()
    assert names == [grass.BY_KEY[k].material for k in (grass.OVAL, grass.COURT, grass.PAVED, grass.PASTURE)]
    assert [len(g) for g in city.edges] == [1, 1]


def test_a_source_that_fails_costs_the_sports_grounds_not_the_track():
    class Region:
        @staticmethod
        def sports_grounds(bbox, settings):
            raise OSError("no index")

    assert mesh_stage.mapped_sports_grounds(Region, None, ROAD) == []
    assert mesh_stage.mapped_sports_grounds(object(), None, ROAD) == []


# -- OSM's -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tags, ground", [
    ({}, ""), ({"surface": "grass"}, sg.GRASS), ({"surface": "asphalt"}, sg.SEALED), ({"surface": "paved"}, sg.COURT),
    ({"surface": "paved", "sport": "netball"}, sg.SEALED), ({"surface": "artificial_turf"}, sg.COURT),
    ({"surface": "clay"}, sg.BARE), ({"surface": "concrete"}, sg.CONCRETE), ({"surface": "something"}, "")])
def test_a_pitch_s_ground_goes_by_its_surface(tags, ground):
    assert sports.ground_of(tags, (tags.get("sport", "tennis"),)) == ground


def _extract(path):
    to_lonlat = Transformer.from_crs(28355, LONLAT_CRS, always_xy=True)
    nodes, body = [], []
    for k, tags in enumerate(({"sport": "Tennis;netball", "surface": "asphalt", "name": "Example"}, {"building": "yes"},
                              {"sport": "tennis", "layer": "1"}, {"sport": "squash", "indoor": "yes"})):
        refs = []
        for x, y in ((0, 0), (36, 0), (36, 18), (0, 18)):
            lon, lat = to_lonlat.transform(E0 + 50 * k + x, N0 + 20 + y)
            nodes.append(f'<node id="{len(nodes) + 1}" lon="{lon:.7f}" lat="{lat:.7f}"/>')
            refs.append(len(nodes))
        body.append(f'<way id="{k + 1}">' + "".join(f'<nd ref="{r}"/>' for r in refs + refs[:1])
                    + "".join(f'<tag k="{a}" v="{b}"/>' for a, b in {"leisure": "pitch", **tags}.items()) + "</way>")
    path.write_text('<osm version="0.6">' + "".join(nodes + body) + "</osm>", encoding="utf-8")
    return path


BBOX = (E0 - 500, N0 - 500, E0 + 500, N0 + 500)


def _settings(tmp_path, osm_index=""):
    return replace(config.load(), cache_dir=tmp_path, osm_index=str(osm_index))


def test_the_region_s_pitches_are_those_in_the_open(tmp_path):
    out = tmp_path / "i.sqlite"
    assert index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")["pitch"] == 4
    assert "name" not in features.query(out, "pitch", BBOX, 28355)[0].tags
    (found,) = australia(55).sports_grounds(BBOX, _settings(tmp_path, out))
    assert found.sports == ("tennis", "netball") and found.ground == sg.SEALED
    assert found.shape.area == pytest.approx(36 * 18, rel=0.01)
    assert TASMANIA.sports_grounds is not None and australia(55).sports_grounds(BBOX, _settings(tmp_path)) == []


def test_an_index_from_before_the_sports_grounds_gives_none(tmp_path, monkeypatch):
    out = tmp_path / "i.sqlite"
    with monkeypatch.context() as m:
        m.setattr(features, "KINDS", {k: v for k, v in features.KINDS.items() if k != "pitch"})
        index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    assert australia(55).sports_grounds(BBOX, _settings(tmp_path, out)) == []
