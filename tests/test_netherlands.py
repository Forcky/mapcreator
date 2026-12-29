"""The Netherlands (`regions.netherlands`): where it is, its heights and woods, and lines that go by the limit."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import config, regions
from mapcreator.core import centre_lines as cl
from mapcreator.core import cobbles, grass, houses, lcdb, mesh, species, usual_roads, woods
from mapcreator.core.buildings import OFFICE_WALLS
from mapcreator.core.road_rules import BELGIUM
from mapcreator.core.road_rules import NETHERLANDS as RULES
from mapcreator.core.scene import LocalFrame
from mapcreator.core.usual_roads import BROKEN, CENTRE, EDGED, LINES, NONE, PAVING, WIDTH
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.ahn import ground
from mapcreator.providers.ga.dem_5m import NationalElevation
from mapcreator.regions import netherlands

SAND = {"the Posbank": (6.02, 52.03), "Eindhoven's woods": (5.4, 51.4)}
CLAY = {"Zandvoort": (4.55, 52.38), "the Houtribdijk": (5.4, 52.64), "Zeeland": (3.7, 51.63), "Epen": (5.93, 50.77)}
OUTSIDE = {"Antwerp": (4.4, 51.22), "Aachen": (6.08, 50.77), "London": (-0.1, 51.5)}


def job(*places):
    return regions.job_region([SimpleNamespace(lon=x, lat=y) for x, y in places])


def test_where_it_is_and_that_it_isn_t_offered_yet():
    for place in (*SAND.values(), *CLAY.values()):
        region = job(place)
        assert region.key == "nl" and region.mirrored and region.rules is RULES
        with pytest.raises(regions.OutOfArea):
            regions.region_for(*place)
    assert [n for n, p in OUTSIDE.items() if netherlands.NETHERLANDS.contains(*p)] == []


def test_heights_are_the_survey_s_with_its_gaps_filled():
    elevation = job(CLAY["Zeeland"]).elevation(config.load())
    assert isinstance(elevation.coarse, ground.Filled) and len(elevation.fines) == 1


def test_no_height_is_worked_out_twice_over_so_much_water():
    # The survey's gaps are filled from the survey, so what fills them isn't moved to meet it.
    class Survey:
        def sample(self, x, y):
            return np.where(np.asarray(x) > 0, np.nan, 1.0)

    class Fills:
        meets = True

        def sample(self, x, y):
            return np.full(len(x), 1.5)

    dem = NationalElevation.__new__(NationalElevation)
    dem.coarse, dem.chosen = Fills(), Survey()
    assert dem.sample(np.array([-5.0, 5.0]), np.zeros(2)).tolist() == [1.0, 1.5]
    dem.coarse.meets = False  # as every other model is
    assert dem.sample(np.array([-5.0, 5.0]), np.zeros(2))[1] < 1.4

    # And no land is so high that it's wild for that, so its height isn't asked for.
    def never(x, y):
        raise AssertionError("asked for a height")

    somewhere = [(shapely.box(50, 50, 60, 60), lcdb.WATER[0])]
    land = lcdb.ground_map(somewhere, elevation=never, rough_from_m=np.inf)
    assert land.classes(np.zeros((3, 2))).tolist() == [grass.PASTURE] * 3


def test_woods_are_pine_on_the_sand_and_broadleaved_on_the_clay():
    assert all(netherlands.sandy(p) for p in SAND.values()) and not any(netherlands.sandy(p) for p in CLAY.values())
    assert woods.P in netherlands.SAND_WOODS.wild and woods.P not in netherlands.CLAY_WOODS.wild
    for planting in (netherlands.SAND_WOODS, netherlands.CLAY_WOODS):
        for kinds in (*planting.families.values(), planting.wild, planting.scrub):
            assert set(kinds) <= set(species.FAMILIES)
    built = netherlands.HOUSES
    assert {n for n, _ in built.walls} <= set(houses.WALLS) and {n for n, _ in built.offices} <= set(OFFICE_WALLS)


@pytest.mark.parametrize("tags, width, lines", [
    ({"highway": "secondary", "maxspeed": "80"}, "7", EDGED), ({"highway": "tertiary", "maxspeed": "80"}, "6.2", EDGED),
    ({"highway": "tertiary", "maxspeed": "60"}, "5.6", BROKEN), ({"highway": "unclassified", "maxspeed": "60"}, "3.6", NONE),
    ({"highway": "unclassified", "maxspeed": "60", "width": "5"}, None, BROKEN),
    ({"highway": "tertiary", "maxspeed": "50", "lit": "yes"}, "6.2", CENTRE), ({"highway": "tertiary", "maxspeed": "30"}, "6.2", NONE),
    ({"highway": "residential", "maxspeed": "30"}, "5", NONE)])
def test_the_limit_says_how_wide_a_road_is_and_which_lines_it_has(tags, width, lines):
    got = usual_roads.with_usual(tags, RULES.usual)
    assert (got.get(WIDTH), got[LINES]) == (width, lines)


def test_paving_stones_are_bricks_there_and_blocks_elsewhere():
    street = {"highway": "residential", "maxspeed": "30", "surface": "paving_stones"}
    assert cobbles.kind(usual_roads.with_usual(street, RULES.usual)) == "bricks"
    assert cobbles.kind(usual_roads.with_usual(street, BELGIUM.usual)) == cobbles.kind(street) == "blocks"
    assert PAVING not in usual_roads.with_usual({**street, "surface": "asphalt"}, RULES.usual)


def _painted(limit, kind=cl.ORDINARY, half=3.5):
    """The paint on 600 m of straight road going east, in metres along it and to its left."""
    s = np.arange(0.0, 601.0, 2.0)
    n, xy, z = len(s), np.column_stack([s, np.zeros(len(s))]), np.full(len(s), 5.0)
    flat, h, crown = np.zeros(n), np.full(n, half), np.full(n, 0.025)
    rb = mesh.build_ribbon(xy, z, flat, flat, h, h, crown, crown, lambda e, q: np.full(np.shape(e), 0.0))
    frame, on = LocalFrame(0.0, 0.0, 0.0), np.ones(n, bool)
    out = cl.build(np.full(n, kind), np.full(n, float(limit)), rb, s, frame, RULES.centre, edges={"L": on, "R": on})
    return [np.column_stack(frame.from_ac(m.positions.astype(float))[:2]) for m in out.meshes]


def _gap(along):
    return np.diff(np.unique(along.round(2))).max()


def test_a_road_signed_80_has_two_lines_down_the_middle_and_longer_dashes_at_its_edges():
    paint = np.concatenate(_painted(80))
    middle, edge = paint[np.abs(paint[:, 1]) < 1.0], paint[paint[:, 1] > 2.0]
    assert np.abs(middle[:, 1]).min() == pytest.approx(0.225, abs=0.01)  # nothing on the middle itself
    for side in (middle[middle[:, 1] > 0], middle[middle[:, 1] < 0]):
        assert _gap(side[:, 0]) == pytest.approx(3.0, abs=0.05) and not ((side[:, 0] > 9.05) & (side[:, 0] < 11.95)).any()
    assert _gap(edge[:, 0]) == pytest.approx(3.0, abs=0.05) and np.ptp(edge[:, 1]) == pytest.approx(0.15, abs=0.01)


def test_one_signed_60_has_nothing_in_the_middle_and_short_dashes_at_its_edges():
    paint = np.concatenate(_painted(60, cl.NONE, half=2.5))
    assert np.abs(paint[:, 1]).min() > 2.0
    edge = paint[paint[:, 1] > 0]
    assert not ((edge[:, 0] > 1.05) & (edge[:, 0] < 3.95)).any() and np.ptp(edge[:, 1]) == pytest.approx(0.10, abs=0.01)


def test_a_street_signed_50_has_one_line_of_short_dashes():
    paint = np.concatenate(_painted(50, half=3.1))
    middle = paint[np.abs(paint[:, 1]) < 1.0]
    assert np.abs(middle[:, 1]).max() == pytest.approx(0.075, abs=0.01) and not ((middle[:, 0] > 1.05) & (middle[:, 0] < 3.95)).any()


def test_posts_stand_on_main_roads_signed_80_and_not_on_those_signed_60():
    runs = [{"tags": {"highway": c, "maxspeed": v}} for c, v in (("secondary", "80"), ("tertiary", "60"), ("unclassified", "80"))]
    assert mesh_stage._no_posts({"run": np.array([0, 1, 2])}, runs, RULES).tolist() == [False, True, True]
    assert RULES.right and RULES.post_right != RULES.post_left
