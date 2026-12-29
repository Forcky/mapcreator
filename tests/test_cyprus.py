"""Cyprus (`regions.cyprus`): how far the survey went, what it's credited to, and what grows and stands there."""

from types import SimpleNamespace

import numpy as np
import pytest
from pyproj import Transformer

from mapcreator import config, regions
from mapcreator.core import buildings, furniture, grass, houses, keep_right, species, usual_roads, woods
from mapcreator.core.road_rules import CYPRUS as RULES
from mapcreator.providers.mapterhorn import TILES
from mapcreator.regions import cyprus

NICOSIA, TROODOS = (33.36, 35.16), (32.87, 34.92)


def test_a_job_file_can_ask_for_cyprus_and_the_service_doesn_t_offer_it(monkeypatch):
    points = [SimpleNamespace(lon=lon, lat=lat) for lon, lat in (TROODOS, (32.88, 34.93))]
    assert regions.job_region(points) is cyprus.CYPRUS
    with pytest.raises(regions.OutOfArea):
        regions.region_for(*TROODOS)
    monkeypatch.setitem(regions.COUNTRIES, "cyprus", True)
    assert regions.region_for(*TROODOS) is cyprus.CYPRUS


def test_it_goes_as_far_as_the_survey_did():
    inside = {"Nicosia": NICOSIA, "Troodos": TROODOS, "Limassol": (33.04, 34.68), "Paphos": (32.42, 34.77),
              "Larnaca": (33.63, 34.92), "Akrotiri": (32.97, 34.59), "Pomos": (32.55, 35.15), "Cape Greco": (34.08, 34.96)}
    outside = {"Kyrenia": (33.32, 35.34), "Famagusta": (33.94, 35.12), "Morphou": (32.99, 35.2), "Karpas": (34.4, 35.6),
               "north Nicosia": (33.36, 35.2), "north of Athienou": (33.47, 35.03), "Lebanon": (35.5, 33.9)}
    assert [k for k, p in inside.items() if not cyprus.CYPRUS.contains(*p)] == []
    assert [k for k, p in outside.items() if cyprus.CYPRUS.contains(*p)] == []
    for epsg in (cyprus.EPSG, keep_right.plan(cyprus.EPSG)):  # and as one that drove on the right would be built
        survey, = cyprus._fine(config.load(), epsg)
        to = Transformer.from_crs(4326, epsg, always_xy=True)
        assert survey.cover(*to.transform(*np.array([NICOSIA, outside["Kyrenia"]]).T)).tolist() == [True, False]
    assert survey.attributions == (cyprus.SURVEY, TILES)
    assert cyprus.SURVEY.licence == "CC BY 4.0"


def test_limits_are_in_kilometres_an_hour_and_every_road_has_a_width():
    assert not RULES.mph and [furniture.signed(v, RULES) for v in (30, 50, 65, 80, 100)] == [30, 50, 65, 80, 100]
    assert set(RULES.usual.unsaid_m) == set(usual_roads.BRITAIN.unsaid_m)


def test_its_grass_is_straw_all_year_and_no_gum_grows_there():
    look = grass.LOOKS["mediterranean"]
    assert cyprus.CYPRUS.rules is RULES and look is grass.MEDITERRANEAN
    assert all(grass.in_month(look, state) is None for state in (grass.GREEN, grass.FADING, grass.STRAW))
    plant = woods.MEDITERRANEAN
    grown = {f for families in plant.families.values() for f in families} | {*plant.wild, *plant.scrub, plant.tall, plant.street}
    assert grown <= {woods.P, woods.W, woods.E, woods.PALM, species.DECIDUOUS} and grown <= set(species.FAMILIES)
    assert set(plant.families) >= {woods.WOOD, woods.NEEDLELEAVED, woods.BROADLEAVED}
    assert set(woods.DRY_GROUND_OF) == set(woods.GROUND_OF) and set(woods.DRY_BUSHES) <= set(woods.DRY_GROUND_OF.values())


def test_its_houses_are_rendered_under_flat_roofs_or_red_tiles():
    style = cyprus.CYPRUS.houses(np.array([[500_000.0, 3_860_000.0]]))
    assert {name for name, _ in style.walls} <= set(houses.WALLS) and style.roofs == (("tiles_terracotta", 1.0),)
    assert 0.3 < style.flat < 0.8
    assert {name for name, _ in style.offices} < set(buildings.OFFICE_WALLS) and "office_brick" not in dict(style.offices)


def test_palms_grow_by_the_coast_and_not_in_the_hills():
    coast, hills = cyprus._planting((32.42, 34.78)), cyprus._planting((32.87, 34.92))  # Paphos, and under Mount Olympus
    assert woods.PALM in coast.families[woods.TOWN[0]] and coast.wild == hills.wild
    assert not any(woods.PALM in families for families in hills.families.values())
