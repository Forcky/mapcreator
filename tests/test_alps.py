"""Switzerland, Austria and Slovenia (`regions.alps`): where each is, whose heights it has, its lines and what stands there."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import config, regions
from mapcreator.core import centre_lines, furniture, grass, houses, keep_right, species, textures, usual_roads, woods
from mapcreator.core.road_rules import AUSTRIA, SLOVENIA, SWITZERLAND
from mapcreator.providers.mapterhorn import TILES
from mapcreator.regions import alps, austria, border_lines, borders, slovenia, switzerland

PLACES = {"ch": {"Furka": (8.415, 46.572), "Geneva": (6.14, 46.2), "Vaduz": (9.52, 47.14), "Chiasso": (9.03, 45.84),
                 "Basel": (7.59, 47.55), "Müstair": (10.45, 46.62)},
          "at": {"Grossglockner": (12.84, 47.08), "Vienna": (16.37, 48.21), "Bregenz": (9.74, 47.5), "Lienz": (12.77, 46.83),
                 "Feldkirch": (9.6, 47.24)},
          "si": {"Vršič": (13.744, 46.433), "Ljubljana": (14.5, 46.05), "Koper": (13.73, 45.54), "Lendava": (16.45, 46.56)}}
OUTSIDE = {"Como": (9.08, 45.81), "Konstanz": (9.17, 47.67), "Chamonix": (6.87, 45.92), "Bolzano": (11.35, 46.5),
           "Lindau": (9.68, 47.55), "Trieste": (13.77, 45.65), "Zagreb": (15.98, 45.81), "Bratislava": (17.11, 48.14)}
ALL = (switzerland.SWITZERLAND, austria.AUSTRIA, slovenia.SLOVENIA)


def _at(lon, lat):
    return [SimpleNamespace(lon=lon, lat=lat)]


def test_each_place_is_in_its_own_country_and_none_is_offered_yet():
    for key, places in PLACES.items():
        assert {name: regions.job_region(_at(*p)).key for name, p in places.items()} == dict.fromkeys(places, key)
        for p in places.values():
            with pytest.raises(regions.OutOfArea):
                regions.region_for(*p)
    assert [name for name, p in OUTSIDE.items() if any(r.contains(*p) for r in ALL)] == []


def test_a_border_comes_out_of_its_letters_as_it_went_in():
    points = [(5.9561, 46.1321), (10.4921, 46.5), (-3.25, -0.0001), (8.0, 47.8085)]
    assert borders.unpacked(borders.packed(points)) == pytest.approx(np.array(points), abs=1e-9)
    assert borders.unpacked("") .shape == (0, 2)
    for name, km2 in (("switzerland", 41_450), ("austria", 83_880), ("slovenia", 20_270)):
        land = borders.land(name)
        assert land.is_valid
        area = land.area * 111.2 ** 2 * np.cos(np.radians(land.centroid.y))
        assert area == pytest.approx(km2, rel=0.03)
    assert set(border_lines.LINES) >= {"switzerland", "austria", "slovenia"}


def test_they_re_built_in_a_mirror_and_credit_their_own_surveys():
    for region, module in zip(ALL, (switzerland, austria, slovenia)):
        assert region.mirrored and keep_right.is_plan(region.epsg) and region.rules.signs == "european"
        survey, = module._fine(config.load(), region.epsg)
        assert survey.attributions == (module.SURVEY, TILES)
    assert "©swisstopo" in switzerland.SURVEY.dataset
    assert all(m.SURVEY.licence == "CC BY 4.0" for m in (austria, slovenia))


def test_posts_and_give_way_lines_are_each_country_s():
    assert SWITZERLAND.post_right[1] == "reflector_twin" and AUSTRIA.post_left[1] == "reflector_red"
    for rules in (SWITZERLAND, AUSTRIA, SLOVENIA):
        cells = furniture.atlas([50, 80], rules=rules).cells
        assert {*rules.post_left, *rules.post_right} <= set(cells)
        assert rules.give_way.everywhere and rules.give_way.lower_only and not rules.mph
        assert set(rules.usual.unsaid_m) == set(rules.usual.lane_m) == set(usual_roads.BRITAIN.unsaid_m)
    assert SWITZERLAND.give_way.triangles and SLOVENIA.give_way.triangles and not AUSTRIA.give_way.triangles


def test_a_swiss_main_road_with_one_lane_is_wide_and_has_no_line_and_a_slovenian_one_is_narrow():
    road = {"highway": "secondary", "lanes": "1"}
    assert usual_roads.ALPS.width(road) == 6.5 and usual_roads.ALPS.width({**road, "oneway": "yes"}) == 4.5
    assert usual_roads.ALPS.lines(road, 6.5) == usual_roads.NONE
    assert usual_roads.BRITAIN.width(road) == usual_roads.BRITAIN.single_m["secondary"]


def _hairpins(turns=4, radius=9.0, straight=300.0):
    """Straights joined by hairpins, at every metre."""
    line, y = [], 0.0
    for k in range(turns):
        way = 1 if k % 2 == 0 else -1
        x = np.arange(0.0, straight) if way > 0 else np.arange(straight, 0.0, -1.0)
        line += [(v, y) for v in x]
        a = np.linspace(-np.pi / 2, np.pi / 2, int(np.pi * radius))[1:-1]
        end = straight if way > 0 else 0.0
        line += [(end + way * radius * np.cos(t), y + radius + radius * np.sin(t)) for t in a]
        y += 2 * radius
    xy = np.array(line)
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))], xy


def test_nobody_drives_a_hairpin_at_the_limit():
    s, xy = _hairpins()
    v = centre_lines.driven(s, xy, np.full(len(s), 80.0))
    assert v[150] == 80.0 and centre_lines.SLOWEST_KMH <= v[np.argmin(np.abs(s - 314.0))] < 40.0


def test_a_mountain_road_has_dashes_on_its_straights_and_one_unbroken_line_where_nobody_sees():
    s, xy = _hairpins()
    z, half = s * 0.07, np.full(len(s), 3.5)
    rules, yes = SWITZERLAND.centre, np.ones(len(s), bool)
    kind = centre_lines.plan(s, xy, z, half, np.full(len(s), 80.0), yes, yes, rules)
    assert (kind == centre_lines.ORDINARY).any() and (kind >= centre_lines.LEFT_SOLID).any()
    slow = centre_lines.plan(s, xy, z, half, np.full(len(s), 50.0), yes, yes, rules)
    assert set(np.unique(slow)) == {centre_lines.ORDINARY}  # in a town, dashes alone


def test_the_mountains_have_spruce_and_chalets_and_the_plateau_mixed_woods_and_render():
    pass_xy, town_xy = ((r.to_xy().transform(*p)) for r, p in (
        (switzerland.SWITZERLAND, PLACES["ch"]["Furka"]), (switzerland.SWITZERLAND, (7.45, 46.95))))
    chalet, house = (switzerland.SWITZERLAND.houses(np.array([xy])) for xy in (pass_xy, town_xy))
    assert chalet is alps.CHALETS and house is alps.RENDERED
    assert {part for h in (chalet, alps.FARMHOUSES, house) for name, _ in h.walls for part in name.split("/")} <= set(houses.WALLS)
    assert alps.planting(PLACES["at"]["Grossglockner"]) is woods.ALPINE and alps.planting((16.37, 48.21)) is woods.FORELAND
    for plant in (woods.ALPINE, woods.FORELAND):
        assert {f for families in plant.families.values() for f in families} <= set(species.FAMILIES)
    assert alps.HIGH.is_valid and shapely.box(*alps.HIGH.bounds).area > 0


def test_high_meadows_are_short_and_bare_ground_is_grey():
    look = grass.LOOKS["alps"]
    tussock = next(c for c in grass.CLASSES if c.key == grass.TUSSOCK)
    assert look.config(tussock)[0] == "A" and look.texture(tussock) == "ground_alp"
    assert {"ground_alp", "ground_scree"} <= set(textures.GROUND_COVERS)
    red, green, blue = textures.GROUND_COVERS["ground_scree"][0]
    assert max(red, green, blue) - min(red, green, blue) < 10
    assert all(grass.in_month(look, state) is None for state in (grass.GREEN, grass.FADING, grass.STRAW))
