"""Councils' own footpaths (`providers.councils.footpath_lines`): what's taken from the layer, OSM's beside them, the
mirror, the region's hooks, and which sides of a kerbed road have one (`core.kerbs`). Nothing here goes online."""

import json
import sqlite3
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import regions
from mapcreator.core import kerbs
from mapcreator.core.streets import BARE, CONCRETE, PATH, SEALED, Street
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.councils import footpath_lines as fl
from mapcreator.providers.councils import kerb_lines as kl
from tests.test_kerbs import plan_of

AT = (504000.0, 6985000.0)  # Kallangur, in the layer's CRS
BOX = (503900.0, 6984900.0, 504100.0, 6985100.0)
AREA = shapely.box(500000.0, 6980000.0, 510000.0, 6990000.0)
REGION = regions.australia(56)


def feature(dx=0.0, **kw):
    a = {"SHORT_DESCR": "Footpath", "WIDTH_M": 1.5, "PATH_SURFACE_MATLDESCRIPTION": "Concrete"} | kw
    return {"attributes": a, "geometry": {"paths": [[[AT[0] + dx, AT[1]], [AT[0] + dx + 50.0, AT[1]]]]}}


def path(*xy, source="", ground=CONCRETE, width=1.5):
    return Street(shapely.LineString(xy), width, PATH, ground, source)


def test_a_path_keeps_its_width_and_surface_and_moves_as_osm_s_roads_do():
    ((line, width, concrete),) = fl.paths_from([feature()])
    assert (width, concrete) == (1.5, True) and line.length == pytest.approx(50.0, abs=0.01)
    assert line.coords[0][0] - AT[0] == pytest.approx(-1.2, abs=0.1)
    asphalt = fl.paths_from([feature(WIDTH_M=None, PATH_SURFACE_MATLDESCRIPTION="Asphalt")])
    assert asphalt[0][1:] == (fl.USUAL_WIDTH_M, False)
    assert fl.paths_from([feature(WIDTH_M=30)])[0][1] == fl.WIDTH_M[1]


@pytest.mark.parametrize("kw", [{"SHORT_DESCR": "Access Driveway"}, {"PATH_SURFACE_MATLDESCRIPTION": "Gravel"}])
def test_what_isn_t_a_sealed_footpath_isn_t_taken(kw):
    assert fl.paths_from([feature(**kw)]) == []


def test_a_boundary_s_holes_are_cut_out_of_it():
    outer = [[0, 0], [0, 10], [10, 10], [10, 0], [0, 0]]  # clockwise
    hole = [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]]
    got = fl.boundary_from([{"geometry": {"rings": [hole, outer]}}])
    assert got.area == pytest.approx(96.0) and not got.contains(shapely.Point(5, 5))


# -- OSM's beside them -------------------------------------------------------------------------------------------------

def test_osm_s_path_is_kept_only_where_the_council_has_none_along_it():
    council = [path((0, 0), (100, 0), source="c")]
    assert fl.with_osm([], [path((0, 0), (1, 0))]) == [path((0, 0), (1, 0))]
    same, longer = path((0, 2), (100, 2)), path((0, 2), (300, 2), ground=SEALED)
    far = path((0, 20), (100, 20))
    got = fl.with_osm(council, [same, longer, far])
    assert got[0] is council[0] and got[2] is far and len(got) == 3
    assert (got[1].ground, got[1].source) == (SEALED, "") and got[1].line.bounds[0] == pytest.approx(104.6, abs=0.1)


def test_osm_s_path_across_the_council_s_stays_whole():
    council = [path((0, 0), (100, 0), source="c")]
    for across in (path((50, -40), (50, 40)), path((50, 0), (50, 40))):
        (_, got) = fl.with_osm(council, [across])
        assert got.line.length == pytest.approx(across.line.length)


# -- the mirror and the region -----------------------------------------------------------------------------------------

def mirror(path, footpaths=True):
    rows = fl.paths_from([feature(), feature(dx=5000.0)])
    kl.write_mirror(path, {}, {}, footpath_lines={fl.MORETON_BAY_PATHS: (rows, AREA)} if footpaths else None)
    return SimpleNamespace(kerb_lines=str(path))


@pytest.fixture
def osm(monkeypatch):
    """The region with OSM's paths given."""
    found = [path((AT[0], AT[1] + 30.0), (AT[0] + 50.0, AT[1] + 30.0))]
    monkeypatch.setattr(regions, "_osm_paths", lambda epsg: lambda bbox, settings: found)
    return replace(REGION, paths=regions._paths_with_councils(28356)), found


def test_the_region_reads_the_mirror_s_footpaths_beside_osm_s(tmp_path, osm):
    region, found = osm
    settings = mirror(tmp_path / "m.sqlite")
    got = region.paths(BOX, settings)
    assert [p.source for p in got] == [fl.MORETON_BAY_PATHS, ""] and (got[0].kind, got[0].ground) == (PATH, CONCRETE)
    assert region.whole_paths(BOX, settings).contains(shapely.Point(AT))
    away = (0.0, 0.0, 1.0, 1.0)  # outside every source's area
    assert region.paths(away, settings) == found and region.whole_paths(away, settings) is None
    assert regions.australia(55).whole_paths is None and not regions.australia(55).paths_attributions


@pytest.mark.parametrize("kind", ["none set", "written before them", "another format", "missing"])
def test_without_a_mirror_of_them_osm_s_are_as_before(tmp_path, osm, kind):
    region, found = osm
    settings = SimpleNamespace(kerb_lines="" if kind == "none set" else str(tmp_path / "no.sqlite"))
    if kind in ("written before them", "another format"):
        settings = mirror(tmp_path / "m.sqlite", footpaths=kind == "another format")
    if kind == "another format":
        con = sqlite3.connect(settings.kerb_lines)
        con.execute("UPDATE meta SET value = '99' WHERE key = 'footpath_lines_format_version'")
        con.commit()
        con.close()
        with pytest.raises(ValueError, match="mirror again"):
            fl.read(settings.kerb_lines, BOX, 28356)
    assert region.paths(BOX, settings) == found and region.whole_paths(BOX, settings) is None


def test_the_track_credits_them_and_lists_them_with_osm_s(tmp_path):
    xy = np.array([[AT[0] - 50.0, AT[1]], [AT[0] + 150.0, AT[1]]])
    own = path((AT[0], AT[1] + 8.0), (AT[0] + 50.0, AT[1] + 8.0), source=fl.MORETON_BAY_PATHS)
    theirs = path((AT[0], AT[1] - 8.0), (AT[0] + 50.0, AT[1] - 8.0), ground=BARE)
    far = replace(own, line=shapely.LineString([(AT[0], AT[1] + 900.0), (AT[0] + 50.0, AT[1] + 900.0)]))
    assert mesh_stage.paths_used(REGION, [far, theirs], xy, tmp_path) == [] and not list(tmp_path.iterdir())
    credits = mesh_stage.paths_used(REGION, [own, theirs, far], xy, tmp_path)
    assert credits[0].holder == "City of Moreton Bay" and "State of Queensland" in credits[1].holder
    listed = json.loads((tmp_path / "combined_paths.geojson").read_text())["features"]
    assert [f["properties"]["surface"] for f in listed] == [CONCRETE, BARE]


# -- which sides have one ----------------------------------------------------------------------------------------------

ALL = np.ones(1001, bool)


def sides(p, i=500):
    return tuple(bool(p.paved[side][i] > 0 or p.strip.get(side, np.zeros(1001, bool))[i]) for side in "LR")


def test_where_every_footpath_is_mapped_a_side_without_one_has_none():
    beside = [Street(shapely.LineString([(0, 7), (1000, 7)]), 1.5, PATH, CONCRETE)]
    assert sides(plan_of(footpaths=lambda boxes: beside)) == (True, True)  # the right side's is made up
    p = plan_of(footpaths=lambda boxes: beside, whole=lambda: ALL)
    assert sides(p) == (True, False) and p.summary["no_footpath_m"]["R"] > 300
    assert sides(plan_of(whole=lambda: ALL)) == (False, False)


def test_osm_s_sidewalk_tags_still_say_which_sides_have_one():
    p = plan_of({"highway": "residential", "sidewalk": "right"}, whole=lambda: ALL)
    assert sides(p) == (False, True)


def test_outside_the_area_or_without_one_nothing_changes():
    a, half = plan_of(), np.arange(1001) < 480
    p = plan_of(whole=lambda: half)
    assert sides(p, 440) == (False, False) and sides(p, 560) == (True, True)
    assert plan_of(whole=lambda: None).summary == a.summary == plan_of(whole=lambda: ~ALL).summary
