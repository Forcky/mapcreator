"""France (`regions.france`): where it is, its lines and posts, and how its south, its mountains and its coasts differ."""

from types import SimpleNamespace

import numpy as np
import pytest

from mapcreator import regions
from mapcreator.core import centre_lines, grass, houses, keep_right, usual_roads, woods
from mapcreator.core.road_rules import FRANCE, GERMANY
from mapcreator.core.usual_roads import CENTRE, EDGED, LINES, NONE, WIDTH
from mapcreator.regions import alps, france, mapped

INSIDE = {"Brest": (-4.49, 48.39), "Strasbourg": (7.74, 48.58), "Menton": (7.5, 43.78), "Bonifacio": (9.16, 41.39), "Bastia": (9.45, 42.7),
          "Lille": (3.06, 50.63), "Chamonix": (6.87, 45.92), "Hendaye": (-1.78, 43.36), "Font-Romeu": (2.04, 42.5), "Belle-Île": (-3.2, 47.33)}
OUTSIDE = {"Geneva": (6.14, 46.2), "Ventimiglia": (7.6, 43.79), "Kehl": (7.82, 48.57), "Andorra": (1.52, 42.51), "Irun": (-1.79, 43.34),
           "Jersey": (-2.1, 49.2), "Tournai": (3.39, 50.6), "Santa Teresa Gallura": (9.19, 41.24)}


def test_each_place_is_in_france_and_it_isn_t_offered_yet():
    got = {name: regions.job_region([SimpleNamespace(lon=x, lat=y)]).key for name, (x, y) in INSIDE.items()}
    assert got == dict.fromkeys(INSIDE, "fr")
    assert [name for name, p in OUTSIDE.items() if france.FRANCE.contains(*p)] == []
    with pytest.raises(regions.OutOfArea):
        regions.region_for(*INSIDE["Brest"])
    assert france.FRANCE.mirrored and keep_right.is_plan(france.FRANCE.epsg)


@pytest.mark.parametrize("tags, width, lines", [
    ({"highway": "primary", "maxspeed": "80", "lanes": "2"}, "6.4", EDGED),
    ({"highway": "primary", "maxspeed": "50", "lanes": "2"}, "6.4", CENTRE),
    ({"highway": "secondary", "maxspeed": "80"}, "5.8", CENTRE),
    ({"highway": "secondary", "lane_markings": "no"}, "5", NONE),
    ({"highway": "tertiary"}, "5.2", CENTRE),
    ({"highway": "unclassified"}, "3.6", NONE)])
def test_how_wide_a_road_is_and_which_lines_it_has(tags, width, lines):
    got = usual_roads.with_usual(tags, FRANCE.usual)
    assert (got.get(WIDTH), got[LINES]) == (width, lines)


def test_an_unbroken_line_has_the_state_s_dashes_before_it():
    speeds = np.array([80.0, 60.0, 50.0])
    solid, warn = (centre_lines._by_speed(table, speeds) for table in (FRANCE.centre.solid_m, FRANCE.centre.warn_m))
    assert solid.tolist() == [160.0, 90.0, 60.0] and warn.tolist() == [355.0, 207.0, 0.0]
    assert FRANCE.centre.edges_broken and not GERMANY.centre.edges_broken


def test_the_south_is_dry_and_the_rest_green():
    dry = {"Marseille": (5.4, 43.3), "Ajaccio": (8.74, 41.93), "Bédoin": (5.18, 44.12), "Collioure": (3.08, 42.52)}
    green = {"Quimper": (-4.1, 48.0), "Lyon": (4.85, 45.76), "Briançon": (6.64, 44.9), "Bordeaux": (-0.58, 44.84)}
    assert all(france.dry(p) for p in dry.values()) and not any(france.dry(p) for p in green.values())
    assert france.planting(dry["Marseille"]) is woods.MEDITERRANEAN and france.planting(dry["Ajaccio"]) is woods.MEDITERRANEAN_HILLS
    assert france.planting(green["Briançon"]) is woods.ALPINE and france.planting((-0.9, 44.3)) is france.PINE_WOODS


@pytest.mark.parametrize("at, look", [((5.4, 43.3), grass.MEDITERRANEAN), ((-4.1, 48.0), grass.ALPS)])
def test_the_ground_goes_by_the_road_s_middle(monkeypatch, at, look):
    from mapcreator.core import lcdb

    asked = {}
    monkeypatch.setattr(mapped, "_land_cover", lambda *a: [])
    monkeypatch.setattr(lcdb, "ground_map", lambda found, credits, elevation, **kw: asked.update(kw) or SimpleNamespace())
    country = mapped.Country(key="fr", name="France", epsg=4326, bbox=(0, 0, 1, 1), fine=None, rules=FRANCE, planting=None,
                             height_datum="", look=grass.ALPS, bushes=woods.ALPINE_BUSHES, dry=france.dry)
    got = mapped._grass(country, np.array([at, at]), None, None)
    assert asked["look"] is look and (got.bushes is woods.DRY_BUSHES) == (look is grass.MEDITERRANEAN)


def test_houses_go_by_the_land():
    for at, look in (((-4.1, 48.0), france.BRETON), ((7.36, 48.08), france.ALSATIAN), ((3.06, 50.63), france.BRICK),
                     ((8.7, 42.2), france.CORSICAN), ((6.05, 45.05), alps.FARMHOUSES), ((-0.6, 44.8), france.SOUTH),
                     ((2.35, 48.85), france.PLAIN), ((2.7, 45.1), france.HIGHLAND)):
        assert france.houses(at) is look
        assert {part for name, _ in look.walls for part in name.split("/")} <= set(houses.WALLS)


def test_monaco_is_in_and_the_rest_of_the_coast_isn_t():
    contains = france.FRANCE.contains
    assert contains(7.4277, 43.7397) and contains(7.4205, 43.7311)  # the Casino, the Rock
    assert contains(7.41, 43.76) and not contains(7.60, 43.79)  # France above it, Ventimiglia
