"""Germany (`regions.germany`): where it is, whose heights a road credits, its lines, posts, houses and woods."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config, regions
from mapcreator.core import buildings, facades, furniture, keep_right, usual_roads, woods
from mapcreator.core.road_rules import GERMANY
from mapcreator.core.usual_roads import CENTRE, EDGED, LINES, NONE, WIDTH
from mapcreator.providers.mapterhorn import TILES
from mapcreator.regions import germany

INSIDE = {"Freiburg": (7.85, 47.99), "Nürburg": (6.95, 50.34), "Görlitz": (14.98, 51.15), "Sylt": (8.31, 54.91), "Rügen": (13.43, 54.4),
          "Berchtesgaden": (13.0, 47.63), "Konstanz": (9.17, 47.66), "Aachen": (6.08, 50.78), "Flensburg": (9.43, 54.78),
          "Passau": (13.46, 48.57), "Lindau": (9.69, 47.55), "Kehl": (7.82, 48.57)}
OUTSIDE = {"Strasbourg": (7.74, 48.58), "Basel": (7.59, 47.55), "Salzburg": (13.05, 47.8), "Kufstein": (12.17, 47.58),
           "Tønder": (8.87, 54.94), "Szczecin": (14.55, 53.43), "Venlo": (6.17, 51.37), "Eupen": (6.03, 50.63), "Cheb": (12.37, 50.08)}


def test_each_place_is_in_germany_and_the_service_offers_it(monkeypatch):
    got = {name: regions.job_region([SimpleNamespace(lon=x, lat=y)]).key for name, (x, y) in INSIDE.items()}
    assert got == dict.fromkeys(INSIDE, "de")
    assert [name for name, p in OUTSIDE.items() if germany.GERMANY.contains(*p)] == []
    assert regions.region_for(*INSIDE["Freiburg"]) is germany.GERMANY
    assert regions.supported() == "Australia, New Zealand, Britain and Germany"
    monkeypatch.setitem(regions.COUNTRIES, "germany", False)  # a service without its maps
    with pytest.raises(regions.OutOfArea):
        regions.region_for(*INSIDE["Freiburg"])
    assert germany.GERMANY.mirrored and keep_right.is_plan(germany.GERMANY.epsg)


def test_the_states_fill_the_country():
    assert len(germany.STATES) == 16 and all(land.is_valid for land, _ in germany.STATES)
    for name, p in INSIDE.items():
        near = [owner.dataset for land, owner in germany.STATES if shapely.Point(p).within(land)]
        assert near, name


def test_a_road_credits_the_states_it_is_in():
    region = germany.GERMANY
    to = Transformer.from_crs(4326, region.epsg, always_xy=True)
    source, = germany._fine(config.load(), region.epsg)
    source._read_block = lambda key: np.zeros((512, 512), np.float32)

    def owners(*lonlat):
        source.load_corridor(np.column_stack(to.transform(*np.array(lonlat).T)), 30.0)
        assert source.attributions[-1] is TILES
        return {a.dataset.split(", ")[1] for a in source.attributions[:-1]}

    assert owners((7.9, 47.92), (7.91, 47.93)) == {"Baden-Württemberg"}
    assert owners((8.58, 53.55), (8.59, 53.55)) == {"Bremen", "Niedersachsen"}  # Bremerhaven
    assert all(a.redistributable and a.licence_url.startswith("https://") for a in germany.SURVEYS.values())


@pytest.mark.parametrize("tags, width, lines", [
    ({"highway": "primary", "maxspeed": "100", "lanes": "2"}, "7", EDGED),
    ({"highway": "secondary", "maxspeed": "100", "lanes": "2"}, "6.4", EDGED),
    ({"highway": "secondary", "maxspeed": "50", "lanes": "2"}, "6.4", CENTRE),
    ({"highway": "secondary", "maxspeed": "100"}, "5.9", NONE),
    ({"highway": "secondary", "maxspeed": "100", "lane_markings": "no"}, "5.8", NONE),
    ({"highway": "tertiary", "maxspeed": "70", "lane_markings": "yes"}, "6", EDGED),
    ({"highway": "unclassified"}, "3.6", NONE)])
def test_how_wide_a_road_is_and_which_lines_it_has(tags, width, lines):
    got = usual_roads.with_usual(tags, GERMANY.usual)
    assert (got.get(WIDTH), got[LINES]) == (width, lines)


def test_white_posts_stand_every_50_m_with_two_round_reflectors_on_the_left():
    assert (GERMANY.post_straight_m, GERMANY.post_left[1], GERMANY.post_right[1]) == (50.0, "reflector_white", "reflector_twin")
    assert {"post", "reflector_twin"} <= set(furniture.atlas([50], rules=GERMANY).cells)


def test_houses_and_woods_go_by_the_land():
    assert germany.houses((8.0, 53.1)) is germany.BRICK and germany.houses((10.78, 51.83)) is germany.FRAMED
    assert germany.houses((8.2, 48.55)) is germany.FOREST and germany.houses((11.0, 47.5)).pitch_deg[1] < 30
    assert germany.houses((13.4, 52.5)) is germany.RENDERED
    assert germany.planting((13.6, 52.9)) is germany.SAND_WOODS and germany.planting((10.6, 51.8)) is germany.HILL_WOODS
    assert germany.planting((12.98, 47.62)) is woods.ALPINE


def test_a_timber_frame_s_beams_are_dark_and_its_foot_is_plaster():
    seen, plain = (np.asarray(facades.wall("half_timbered", 3.0, 2.6, window)).astype(int) for window in (True, False))
    assert seen[:, 0].max() < 100 and seen[0].max() < 100 and plain[:, 128].max() < 100  # posts and rails
    dark = (plain.sum(axis=2) < 250).mean()
    assert 0.2 < dark < 0.5
    assert buildings._under("half_timbered", "base_brick")[0] == buildings._plain("harling")
