"""Portugal, Denmark, Sweden, Estonia and Poland (`regions.portugal` and so on): where each is and where its heights stop, its lines
and posts, its houses and woods."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import config, regions
from mapcreator.core import facades, furniture, houses, keep_right, usual_roads, woods
from mapcreator.core.road_rules import DENMARK, ESTONIA, POLAND, PORTUGAL, SWEDEN
from mapcreator.core.usual_roads import BROKEN, CENTRE, EDGED, LINES, NONE, WIDTH
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.mapterhorn import TILES
from mapcreator.regions import borders, denmark, estonia, poland, portugal, sweden

PLACES = {"pt": {"Pinhão": (-7.546, 41.187), "Torre": (-7.613, 40.322), "Sagres": (-8.94, 37.01), "Porto": (-8.62, 41.15)},
          "dk": {"Skagen": (10.58, 57.72), "Gudhjem": (14.97, 55.21), "Copenhagen": (12.57, 55.68), "Kruså": (9.43, 54.995)},
          "se": {"Malmö": (13.0, 55.6), "Abisko": (18.83, 68.35), "Strömstad": (11.17, 58.94), "Visby": (18.29, 57.64)},
          "ee": {"Tallinn": (24.75, 59.44), "Otepää": (26.5, 58.06), "Kuressaare": (22.48, 58.25)},
          "pl": {"Kraków": (19.94, 50.06), "Radków": (16.4, 50.5), "Białystok": (23.16, 53.13), "Płock": (19.7, 52.55)}}
# Bragança, Elvas and Tønder are in their countries, and past the end of their surveys.
OUTSIDE = {"Bragança": (-6.76, 41.81), "Elvas": (-7.16, 38.88), "Badajoz": (-6.97, 38.88), "Tønder": (8.87, 54.93),
           "Flensburg": (9.44, 54.78), "Halden": (11.39, 59.12), "Haparanda's neighbour Tornio": (24.15, 65.85), "Valka": (26.02, 57.77),
           "Narva's neighbour Ivangorod": (28.23, 59.37), "Görlitz": (14.98, 51.15), "Funchal": (-16.92, 32.65)}
MODULES = (portugal, denmark, sweden, estonia, poland)
ALL = (portugal.PORTUGAL, denmark.DENMARK, sweden.SWEDEN, estonia.ESTONIA, poland.POLAND)


def test_each_place_is_in_its_own_country_and_none_is_offered_yet():
    for key, places in PLACES.items():
        got = {name: regions.job_region([SimpleNamespace(lon=x, lat=y)]).key for name, (x, y) in places.items()}
        assert got == dict.fromkeys(places, key)
        for p in places.values():
            with pytest.raises(regions.OutOfArea):
                regions.region_for(*p)
    assert [name for name, p in OUTSIDE.items() if any(r.contains(*p) for r in ALL)] == []


def test_they_re_built_in_a_mirror_and_credit_their_own_surveys():
    for region, module, zoom in zip(ALL, MODULES, (16, 16, 15, 16, 16)):
        assert region.mirrored and keep_right.is_plan(region.epsg) and region.rules.signs == "european"
        elevation = region.elevation(config.load())
        survey, = elevation.fines
        assert survey.attributions == (module.SURVEY, TILES) and survey.zoom == zoom
    assert "Indeholder data fra" in denmark.SURVEY.holder and sweden.SURVEY.licence == "CC BY 4.0"


@pytest.mark.parametrize("name, km2", [("portugal", (12_000, 18_000)), ("denmark", (400, 700)), ("poland", (800, 2_500))])
def test_the_gaps_are_as_big_as_the_surveys_leave(name, km2):
    gaps = borders.gaps(name)
    assert gaps.is_valid
    assert km2[0] < gaps.area * 111.2 ** 2 * np.cos(np.radians(gaps.centroid.y)) < km2[1]


def test_heights_past_a_survey_s_end_aren_t_its_own(tmp_path):
    from pyproj import Transformer

    settings = config.load()
    fine, = portugal.PORTUGAL.elevation(settings).fines
    to = Transformer.from_crs(4326, portugal.PORTUGAL.epsg, always_xy=True)
    x, y = to.transform(*np.array([PLACES["pt"]["Pinhão"], OUTSIDE["Bragança"], OUTSIDE["Elvas"], PLACES["pt"]["Torre"]]).T)
    assert fine.cover(x, y).tolist() == [True, False, False, True]


@pytest.mark.parametrize("rules, tags, width, lines", [
    (PORTUGAL, {"highway": "primary", "maxspeed": "90", "lanes": "2"}, "6.5", EDGED),
    (PORTUGAL, {"highway": "tertiary", "maxspeed": "90"}, "5", NONE),
    (PORTUGAL, {"highway": "tertiary", "maxspeed": "50", "lanes": "2"}, "5.5", CENTRE),
    (DENMARK, {"highway": "secondary", "maxspeed": "80", "lanes": "2"}, "7", EDGED),
    (DENMARK, {"highway": "tertiary", "maxspeed": "80"}, "5.3", BROKEN),
    (DENMARK, {"highway": "tertiary", "maxspeed": "50"}, "5.3", NONE),
    (SWEDEN, {"highway": "tertiary", "maxspeed": "70", "lanes": "2"}, "6", EDGED),
    (SWEDEN, {"highway": "secondary", "maxspeed": "80", "lane_markings": "no"}, "6", BROKEN),
    (SWEDEN, {"highway": "tertiary", "maxspeed": "70", "lanes": "1"}, "3.5", NONE),
    (ESTONIA, {"highway": "secondary", "maxspeed": "90"}, "7", EDGED),
    (ESTONIA, {"highway": "secondary", "maxspeed": "90", "width": "6.5"}, None, BROKEN),
    (ESTONIA, {"highway": "tertiary", "maxspeed": "90"}, "6", NONE),
    (POLAND, {"highway": "secondary", "maxspeed": "90"}, "6.1", EDGED),
    (POLAND, {"highway": "tertiary", "maxspeed": "90"}, "5.3", NONE),
    (POLAND, {"highway": "tertiary", "maxspeed": "90", "lanes": "2"}, "5.8", CENTRE)])
def test_how_wide_a_road_is_and_which_lines_it_has(rules, tags, width, lines):
    got = usual_roads.with_usual(tags, rules.usual)
    assert (got.get(WIDTH), got[LINES]) == (width, lines)


def test_an_unpaved_road_keeps_the_builder_s_own_rules():
    tags = {"highway": "tertiary", "surface": "gravel"}
    assert usual_roads.with_usual(tags, ESTONIA.usual) == tags


def _colour(atlas, cell):
    image = np.asarray(atlas.image, float)
    x0, y0, x1, y1 = atlas.cells[cell]
    return image[int((y0 + y1) / 2 * image.shape[0]), int((x0 + x1) / 2 * image.shape[1])][:3]


def test_posts_are_the_country_s_own():
    c = {"run": np.array([0, 1, 2])}
    runs = [{"tags": {"highway": k}} for k in ("trunk", "secondary", "tertiary")]
    assert mesh_stage._no_posts(c, runs, SWEDEN).tolist() == [False, True, True]  # its fastest roads only
    for rules in (PORTUGAL, DENMARK, ESTONIA, POLAND):
        assert mesh_stage._no_posts(c, runs, rules).tolist() == [False, False, True]
    for rules in (PORTUGAL, DENMARK, SWEDEN, ESTONIA, POLAND):
        assert {*rules.post_left, *rules.post_right} <= set(furniture.atlas([50, 80], rules=rules).cells)
    r, g, b = _colour(furniture.atlas([50], rules=DENMARK), DENMARK.post_left[1])
    assert r > 220 and 150 < g < 210 and b < 60  # yellow on the driver's own side
    r, g, b = _colour(furniture.atlas([50], rules=POLAND), POLAND.post_left[1])
    assert r > 180 and g < 60 and b < 60  # and red
    band = {rules.post_band for rules in (PORTUGAL, SWEDEN, ESTONIA, POLAND)}
    assert band == {(20, 20, 20)} and DENMARK.post_band[0] > 150


def test_houses_and_woods_are_the_country_s_own():
    looks = {r.key: r.houses for r in ALL}
    assert all(looks.values())
    for look in (portugal.NORTHERN, portugal.SOUTHERN, denmark.HOUSES, sweden.TIMBER, sweden.BRICK, estonia.HOUSES, poland.RENDERED,
                 poland.TIMBER):
        assert {part for name, _ in look.walls for part in name.split("/")} <= set(houses.WALLS)
        assert {name for name, _ in look.walls} and sum(share for _, share in look.walls) == pytest.approx(1.0)
    assert facades.WALLS["timber_red"]
    assert poland.planting((16.4, 50.5)) is poland.HILL_WOODS and poland.planting((20.9, 53.6)) is poland.SAND_WOODS
    assert portugal.GREEN.contains(shapely.Point(-8.4, 41.55)) and not portugal.GREEN.contains(shapely.Point(-7.55, 41.19))
    assert portugal.OAKS.families[woods.WOOD].count(woods.E) == 3
