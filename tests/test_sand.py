"""Beaches and other mapped sand (`core.sand`): what's drawn, what the ground becomes, and OSM's from the index."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import grass, paved, reach, sand, streets
from mapcreator.pipeline import mesh_stage, track_stage
from mapcreator.providers.osm import sand as osm_sand
from mapcreator.providers.osm import streets as osm_streets
from mapcreator.regions import TASMANIA, australia

ROAD = np.array([(0.0, 0.0), (1000.0, 0.0)])
BEACH = shapely.box(0, -120, 1000, -60)


def test_sand_is_drawn_as_far_as_the_ground_reaches_and_specks_are_left_out():
    far = shapely.box(400, -5000, 500, -60)
    got = sand.settled([sand.Sand(far, True), sand.Sand(shapely.box(0, 20, 5, 25)),
                        sand.Sand(shapely.box(0, 5000, 500, 5500))], ROAD)
    assert [s.beach for s in got] == [True]
    assert got[0].shape.bounds[1] == pytest.approx(-reach.TERRAIN_M, abs=1.0)
    # An outline that crosses itself is mended, not refused.
    bow = shapely.Polygon([(0, 20), (100, 80), (100, 20), (0, 80)])
    assert sand.settled([sand.Sand(bow)], ROAD)[0].shape.area == pytest.approx(3000, rel=0.02)


def test_no_made_up_tree_stands_on_a_beach_or_in_a_bunker_but_one_may_in_a_dry_river():
    assert sand.Sand(BEACH, True).treeless and sand.Sand(shapely.box(0, 0, 20, 15)).treeless
    assert not sand.Sand(BEACH).treeless


def ground(at, areas=(), roofs=(), **kw):
    gmap = grass.GroundMap(list(areas))
    city = paved.Roofs(roofs, **kw)
    gmap.paved, gmap.yards = city.paved, city
    by = {c.material: c.key for c in grass.CLASSES}
    return [by[m] for m in gmap.materials(np.array(at, float), np.full(len(at), 30.0))]


def test_a_beach_is_sand_whatever_the_map_says_and_so_is_bare_ground_beside_it():
    sea = shapely.box(-500, -900, 1500, -121)
    areas = [(sea, grass.BARE), (shapely.box(-500, -121, 1500, 500), grass.HEATH)]
    at = [(500, -90), (500, -140), (500, -400), (500, -40)]
    # The strip the beach's outline leaves before the water is sand, and the ground behind the beach isn't.
    assert ground(at, areas, sand=[BEACH]) == [grass.SAND, grass.SAND, grass.BARE, grass.HEATH]
    assert ground(at, areas) == [grass.HEATH, grass.BARE, grass.BARE, grass.HEATH]


def test_a_city_behind_a_beach_doesnt_pave_it_and_a_car_park_on_it_stays():
    towers = [shapely.box(x, y, x + 20, y + 20) for x in range(400, 600, 25) for y in (-59, -34, -9)]
    at = [(500, -65), (497, -36), (450, -90)]
    park = shapely.box(440, -100, 460, -80)
    assert ground(at, roofs=towers, streets=[park], sand=[BEACH]) == [grass.SAND, grass.PAVED, grass.STREET]
    yards = paved.Roofs([], sand=[BEACH])
    assert yards.on_yard(np.array(at[:1])).all() and yards.edges == [[BEACH]]


def test_a_bank_too_steep_for_the_street_on_it_is_sand_on_a_beach():
    gmap, city = grass.GroundMap([]), paved.Roofs([], streets=[BEACH], sand=[BEACH])
    gmap.paved, gmap.yards = city.paved, city
    at = np.array([(500.0, -90.0)]), np.array([90.0])
    assert gmap.materials(*at)[0] == "terrain_street" and gmap.materials(*at, laid=False)[0] == "terrain_sand"


def test_nothing_grows_on_sand_and_the_far_ground_never_takes_after_it():
    c = grass.BY_KEY[grass.SAND]
    assert c.config is None and c.material in track_stage.NOT_OPEN_GROUND
    assert len({k.letter for k in grass.CLASSES}) == len(grass.CLASSES)


def test_red_country_keeps_its_own_red_sand():
    found = [sand.Sand(BEACH, True), sand.Sand(shapely.box(0, 30, 200, 90))]
    region = SimpleNamespace(sand=lambda box, settings: found)
    assert len(mesh_stage.mapped_sand(region, None, ROAD, grass.TEMPERATE)) == 2
    assert [s.beach for s in mesh_stage.mapped_sand(region, None, ROAD, grass.ARID)] == [True]


def test_a_source_that_fails_costs_the_sand_not_the_track():
    def fails(box, settings):
        raise RuntimeError("down")

    assert mesh_stage.mapped_sand(SimpleNamespace(sand=fails), None, ROAD) == []
    assert mesh_stage.mapped_sand(SimpleNamespace(), None, ROAD) == []


def test_beaches_and_sand_come_from_the_index_and_pebbles_and_rock_dont(monkeypatch):
    def tags(natural, surface=None):
        return SimpleNamespace(shape=BEACH, tags={"natural": natural} | ({"surface": surface} if surface else {}))

    monkeypatch.setattr(osm_sand.features, "query", lambda path, kind, box, epsg: [
        tags("beach"), tags("beach", "Sand"), tags("beach", "pebblestone"), tags("sand"), tags("bare_rock"), tags("scree")])
    got = osm_sand.sand(SimpleNamespace(osm_index="x"), (0, 0, 1, 1), 28355)
    assert [s.beach for s in got] == [True, True, False]


def test_an_index_from_before_leaves_the_track_without_them(tmp_path):
    for region in (TASMANIA, australia(56)):
        assert region.sand((0, 0, 1, 1), SimpleNamespace(osm_index=None)) == []
        assert region.sand((0, 0, 1, 1), SimpleNamespace(osm_index=tmp_path / "none.sqlite")) == []


def test_a_walk_along_the_sand_isnt_paved_unless_someone_says_it_is():
    beach, line = shapely.box(0, -55, 1000, -20), shapely.LineString([(100, -40), (400, -40), (400, -5)])
    made = {s: osm_streets.path(line, {"highway": "footway"} | ({"surface": s} if s else {})) for s in ("", "concrete", "asphalt")}
    drawn = {s: streets.paths([p], ROAD, sand=[beach]) for s, p in made.items()}
    assert sum(g.area for g in drawn[""][streets.CONCRETE]) == pytest.approx(15 * 1.2, rel=0.05)
    assert drawn["concrete"][streets.CONCRETE][0].area == pytest.approx(335 * 1.2, rel=0.02)
    assert drawn["asphalt"][streets.SEALED] and not drawn["asphalt"][streets.CONCRETE]
    assert len(streets.paths([made[""]], ROAD)[streets.CONCRETE]) == 1 and made[""].width_m == 1.2
