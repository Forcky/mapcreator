"""Measured building outlines (`core.measured_buildings`, `providers.building_outlines`, `providers.qld.buildings`):
how they join OpenStreetMap's, what they're drawn as, and what a failing service costs."""

import numpy as np
import pytest
import shapely

from mapcreator import config
from mapcreator.core import buildings as bc
from mapcreator.core import measured_buildings as mb
from mapcreator.core import reach
from mapcreator.core.scene import LocalFrame
from mapcreator.providers import building_outlines as bo
from mapcreator.providers import corridor_memo
from mapcreator.providers import parcels as par
from mapcreator.providers.base import OSM_BUILDINGS
from mapcreator.providers.qld import buildings as qld
from mapcreator.regions import australia, region_for

box = shapely.box


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPCREATOR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("MAPCREATOR_OSM_INDEX", raising=False)
    monkeypatch.setattr(bo, "_down", {})
    corridor_memo.clear()
    yield config.load()
    corridor_memo.clear()


def measured(poly, eave, top):
    return mb.building(poly, eave, top, "survey")


def plan(b, seed=1):
    return bc.plan(b, np.random.default_rng(seed))


def feature(oid, ring, edge=33.0, top=35.0, ground=30.0):
    return {"attributes": {"objectid": oid, "bsm_edge": edge, "bsm_max": top, "dtm_centre": ground},
            "geometry": {"rings": [ring]}}


def square(x, y, size=10.0):
    return [[x, y], [x, y + size], [x + size, y + size], [x + size, y], [x, y]]


# ----- putting the two together -----

def test_a_measured_outline_takes_what_osm_says_it_is_but_never_its_height():
    house = measured(box(0, 0, 12, 12), 4.4, 6.9)
    got = mb.combine([house], [(box(1, 1, 13, 13), {"building": "house", "building:levels": "1", "height": "12"})])
    assert len(got) == 1
    b = got[0]
    assert b.poly.equals(house.poly) and (b.kind, b.levels, b.eave, b.height) == ("house", 1.0, 4.4, 6.9)
    assert b.osm and b.source == "survey"


def test_an_osm_building_no_outline_touches_is_kept_and_an_outline_osm_lacks_is_drawn():
    got = mb.combine([measured(box(0, 0, 10, 10), 3.0, 4.5)], [(box(50, 0, 60, 10), {"building": "yes"})])
    assert [(b.source, b.eave) for b in got] == [("survey", 3.0), ("", None)]


def test_an_outline_over_several_osm_buildings_gives_way_to_them_at_its_measured_eaves():
    row = measured(box(0, 0, 30, 12), 6.0, 8.5)
    osm = [(box(x, 0, x + 10, 12), {"building": "terrace"}) for x in (0, 10, 20)]
    got = mb.combine([row], osm)
    assert [b.poly for b in got] == [p for p, _ in osm]
    assert all((b.eave, b.height, b.source) == (6.0, 8.5, "survey") for b in got)


def test_a_shed_inside_a_houses_outline_doesnt_split_it():
    got = mb.combine([measured(box(0, 0, 20, 12), 3.0, 5.0)],
                     [(box(0, 0, 15, 12), {"building": "house"}), (box(16, 0, 20, 5), {"building": "shed"})])
    assert len(got) == 1 and got[0].kind == "house"


def test_a_tower_osm_maps_over_the_whole_outline_stands_at_its_height_held_to_the_measured_top():
    got = mb.combine([measured(box(0, 0, 35, 35), 60.0, 135.0)],
                     [(box(1, 1, 34, 34), {"building": "office", "building:levels": "60"})])
    assert len(got) == 1 and got[0].eave == got[0].height == 135.0 and plan(got[0]).roof == "flat"


def test_a_tower_on_a_podium_stands_on_it():
    got = mb.combine([measured(box(0, 0, 100, 100), 8.0, 160.0)],
                     [(box(10, 10, 36, 36), {"building": "apartments", "height": "150"})])
    assert [(b.eave, b.height) for b in got] == [(8.0, 8.0), (None, 150.0)]


def test_a_top_no_roof_reaches_is_not_believed_on_a_low_building():
    low, = mb.combine([measured(box(0, 0, 20, 20), 5.0, 40.0)], [])
    assert low.eave == 5.0 and low.height < 7.0
    tall, = mb.combine([measured(box(0, 0, 20, 20), 20.0, 60.0)], [])
    assert tall.eave == tall.height == 40.0


def test_heights_that_are_no_buildings_are_left_out():
    assert mb.building(box(0, 0, 9, 9), 0.9, 2.0) is None
    assert mb.building(box(0, 0, 9, 9), float("nan"), 2.0) is None


# ----- what they're drawn as -----

@pytest.mark.parametrize("poly, eave, top, coverage, kind", [
    (box(0, 0, 6, 6), 2.6, 2.9, 0.2, "shed"),  # a garage in a suburb
    (box(0, 0, 14, 12), 3.0, 4.0, 0.02, "shed"),  # a farm shed: long, straight, low pitch
    (box(0, 0, 14, 12), 3.0, 5.8, 0.02, "house"),
    (box(0, 0, 32, 18), 3.0, 6.2, 0.05, "house"),  # a big country house
    (box(0, 0, 40, 30), 5.0, 7.0, 0.2, "commercial"),
    (box(0, 0, 30, 30), 60.0, 60.0, 0.05, "apartments"),  # a tower with open ground round it
])
def test_an_unnamed_outline_is_read_from_its_size_height_and_pitch(poly, eave, top, coverage, kind):
    b = measured(poly, eave, top)
    b.coverage = coverage
    assert bc.measured_kind(b, bc._width(poly), True) == kind


def test_a_plan_stands_at_the_measured_eaves_with_the_measured_pitch():
    for eave in (2.4, 3.0, 4.4, 5.2, 7.5, 14.0, 60.0):
        for size in (6, 12, 30):
            p = plan(measured(box(0, 0, size, size), eave, eave + 0.2 * size))
            assert p.eave_m == pytest.approx(eave)
            assert p.storey_m >= 2.2
            if p.roof != "flat":
                assert np.tan(p.pitch) == pytest.approx(0.4, abs=0.02)


def test_a_high_set_house_has_its_floor_raised_not_its_windows_stretched():
    p = plan(bc.Building(box(0, 0, 12, 12), "house", height=7.0, eave=4.4))
    assert p.storeys == 1 and p.storey_m == pytest.approx(3.3) and p.raised == pytest.approx(1.1)


def test_a_flat_measured_roof_is_drawn_flat():
    assert plan(measured(box(0, 0, 6, 6), 2.7, 2.8)).roof == "flat"


def test_on_a_slope_the_eaves_are_measured_from_the_ground_under_the_middle():
    b = bc.Building(box(0, 0, 12, 12), "house", roof="flat", height=6.0, eave=6.0)
    frame = LocalFrame(0.0, 0.0, 0.0)
    meshes = bc.building_meshes([b], lambda x, y: 100.0 + 0.1 * np.asarray(x), frame, np.random.default_rng(1))
    roof = np.concatenate([m.positions[:, 1] for m in meshes if m.name.startswith("BUILDING_ROOF")])
    assert roof == pytest.approx(100.6 + 6.0, abs=0.01)


def test_a_building_without_a_survey_is_drawn_as_it_was():
    p = plan(bc.Building(box(0, 0, 12, 12), "house", height=6.0))
    assert p.raised == 0.0 and p.pitch >= np.radians(bc.HOUSE_PITCH_DEG[0]) - 1e-9


# ----- Queensland's, and asking for them -----

def test_queenslands_heights_are_above_the_ground_under_each_outline():
    got = qld.from_features([feature(7, square(0, 0)), feature(8, square(20, 0), edge=None),
                             feature(9, square(40, 0), edge=30.5)])
    assert [o.ref for o in got] == ["7.0"]
    assert (got[0].building.eave, got[0].building.height, got[0].building.source) == (3.0, 5.0, qld.SOURCE)


def test_only_current_outlines_are_asked_for_in_grid_squares_and_an_outline_on_an_edge_comes_once(settings, monkeypatch):
    asked = []

    def features(url, bbox, epsg, fields, settings, **kw):
        asked.append((bbox, kw["where"]))
        return [feature(1, square(2995, 100)), feature(2, square(2000, 100))]

    monkeypatch.setattr(par, "arcgis_features", features)
    got = bo._read(qld.OUTLINES, (2900.0, 0.0, 3100.0, 200.0), 28356, settings)
    assert sorted(b for b, _ in asked) == [(0.0, 0.0, 3000.0, 3000.0), (3000.0, 0.0, 6000.0, 3000.0)]
    assert {w for _, w in asked} == {"status='Current'"}
    assert len(got) == 1 and got[0].poly.bounds[0] == 2995


def around(lon, lat, half=100.0):
    region = region_for(lon, lat)
    x, y = region.to_xy().transform(lon, lat)
    return region, x, y, (x - half, y - half, x + half, y + half)


def test_of_a_roads_box_only_the_squares_near_the_road_are_asked_for():
    """A road slantwise across country: its box is mostly far from it. Every square a building within the scenery's reach
    could be in is asked for, and those that say whether the ground at the terrain's edge is a city's."""
    road = np.column_stack([np.linspace(1500.0, 40_500.0, 200), np.linspace(1500.0, 28_500.0, 200)])
    round_road = reach.scenery_box(road)
    assert round_road == shapely.LineString(road).buffer(reach.SCENERY_M).bounds
    every, near = bo.tiles(tuple(round_road)), bo.tiles(round_road)
    assert len(every) == 140 and len(near) < 60 and near == [t for t in every if t in near]
    asked = shapely.union_all([box(*t) for t in near])
    assert asked.covers(shapely.LineString(road).buffer(reach.TERRAIN_M + 150.0).intersection(box(*round_road)))


def test_a_queensland_box_gets_them_with_their_credit_and_another_states_isnt_asked(settings, monkeypatch):
    region, x, y, bbox = around(153.0, -27.46)
    calls = []
    monkeypatch.setattr(par, "arcgis_features", lambda *a, **k: calls.append(a) or [feature(1, square(x, y))])
    records = region.building_records(bbox, settings)
    footprints = region.buildings(bbox, settings)
    assert len(records) == len(footprints) == 1 and footprints.sources == {qld.SOURCE}
    assert bc.credits(footprints.sources, region) == [qld.ATTRIBUTION]
    assert bc.credits({"", qld.SOURCE}, region) == [OSM_BUILDINGS, qld.ATTRIBUTION]
    calls.clear()
    region, _, _, bbox = around(144.96, -37.77)
    assert region.building_records(bbox, settings) == [] and calls == []


def test_a_failing_service_leaves_osms_buildings_and_isnt_asked_again(settings, monkeypatch, caplog):
    calls = []

    def down(*a, **k):
        calls.append(a)
        raise par.ServiceError("down")

    monkeypatch.setattr(par, "arcgis_features", down)
    _, _, _, bbox = around(153.0, -27.46)
    assert bo.measured(bbox, 28356, settings, (qld.OUTLINES,)) == []
    asked = len(calls)
    assert asked and "OpenStreetMap's buildings only" in caplog.text
    assert bo.measured(bbox, 28356, settings, (qld.OUTLINES,)) == [] and len(calls) == asked


def test_the_licence_and_credit():
    assert qld.ATTRIBUTION.licence == "CC BY 4.0" and qld.ATTRIBUTION.redistributable
    assert australia(56).buildings_credits == {qld.SOURCE: qld.ATTRIBUTION}
