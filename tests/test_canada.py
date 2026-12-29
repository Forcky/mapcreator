"""Canada (`regions.canada`): its zones and Québec's, heights, woods and ground by place, lines and signs."""

from types import SimpleNamespace

import numpy as np
import pytest

from mapcreator import config, regions
from mapcreator.core import american_signs, furniture, grass, houses, railways, signs, species, usual_roads, woods
from mapcreator.core.buildings import OFFICE_WALLS
from mapcreator.core.road_rules import CANADA as RULES
from mapcreator.core.road_rules import QUEBEC, USA
from mapcreator.core.usual_roads import CENTRE, EDGED, LINES, NONE, WIDTH
from mapcreator.providers.nrcan import heights
from mapcreator.providers.osm import features
from mapcreator.regions import canada

# Where each is, the zone it's built in and which of `canada.LANDS` it's in.
PLACES = {
    "the Sea to Sky": (-123.24, 49.48, "ca10", "coast"), "Lillooet": (-121.94, 50.69, "ca10", "mountains"),
    "Lytton": (-121.58, 50.23, "ca10", "dry_valleys"), "Osoyoos": (-119.45, 49.03, "ca11", "dry_valleys"),
    "Kaslo": (-116.91, 49.91, "ca11", "mountains"), "Regina": (-104.62, 50.45, "ca13", "prairies"),
    "Yellowknife": (-114.37, 62.45, "ca11", "boreal"), "Dawson": (-139.4, 64.06, "ca7", "north_west"),
    "the Forks of the Credit": (-80.0, 43.81, "ca17", "ontario"), "Sudbury": (-81.0, 46.49, "ca17", "ontario"),
    "Ottawa": (-75.7, 45.4, "ca18", "ontario"), "Gatineau": (-75.72, 45.45, "qc18", "ontario"),
    "Montréal": (-73.58, 45.51, "qc18", "st_lawrence"), "Mont-Saint-Pierre": (-65.81, 49.22, "qc20", "st_lawrence"),
    "Chibougamau": (-74.37, 49.92, "qc18", "boreal"), "Radisson": (-77.61, 53.79, "qc18", "boreal"),
    "the Cabot Trail": (-60.9, 46.74, "ca20", "maritimes"), "St. John's": (-52.71, 47.56, "ca22", "boreal")}
OUTSIDE = {"Seattle": (-122.33, 47.6), "Detroit": (-83.05, 42.33), "Burlington": (-73.21, 44.48), "Juneau": (-134.42, 58.3),
           "Anchorage": (-149.9, 61.2), "Nuuk": (-51.7, 64.2), "Calais": (-67.27, 45.18), "Saint-Pierre": (-56.17, 46.78)}


def at(*places):
    return [SimpleNamespace(lon=x, lat=y) for x, y in places]


def test_each_place_is_in_its_zone_and_none_is_offered_yet():
    assert {n: regions.job_region(at(p[:2])).key for n, p in PLACES.items()} == {n: p[2] for n, p in PLACES.items()}
    for lon, lat, *_ in PLACES.values():
        with pytest.raises(regions.OutOfArea):
            regions.region_for(lon, lat)
    assert [n for n, p in OUTSIDE.items() if any(r.contains(*p) for r in canada.CANADA)] == []


def test_a_road_wholly_in_quebec_is_in_french_and_one_over_its_border_isn_t():
    over = regions.job_region(at((-75.72, 45.45), (-75.7, 45.4)))
    assert over.key == "ca18" and over.rules is RULES
    assert regions.job_region(at((-75.72, 45.45), (-75.8, 45.5))).rules is QUEBEC


def test_heights_are_the_survey_s_where_it_s_been_and_the_30_m_model_s_elsewhere(monkeypatch):
    grid = {"grid": [-2_454_000.0, 3_887_400.0, 30.0, -30.0], "size": [183_000, 160_000], "nodata": -32767.0, "block": 512, "epsg": 3979}
    monkeypatch.setattr(heights.Medium, "_header", lambda self: grid)  # it's the file's own
    region = regions.job_region(at((-123.24, 49.48)))
    assert region.mirrored and region.country == "Canada" and region.north
    elevation = region.elevation(config.load())
    fine, = elevation.fines
    assert isinstance(fine, heights.Lidar) and isinstance(elevation.coarse, heights.Medium) and elevation.attributions == (heights.MODEL,)
    far, credit = region.far_heights(config.load(), region.epsg, 2)
    assert isinstance(far, heights.Medium) and credit is heights.MODEL


def test_what_grows_goes_by_the_place():
    names = {id(land): name for name, land in canada.LANDS.items()} | {id(canada.BOREAL): "boreal"}
    assert {n: names[id(canada.land(p[:2]))] for n, p in PLACES.items()} == {n: p[3] for n, p in PLACES.items()}
    for land in (*canada.LANDS.values(), canada.BOREAL):
        assert land.shape.is_valid and land.ground.look.key in grass.LOOKS
        for kinds in (*land.planting.families.values(), land.planting.wild, land.planting.scrub):
            assert set(kinds) <= set(species.FAMILIES)
        assert {n for n, _ in land.houses.walls} <= set(houses.WALLS) and {n for n, _ in land.houses.offices} <= set(OFFICE_WALLS)
    assert woods.C in canada.land((-60.9, 46.74)).planting.wild and woods.D in canada.land((-80.0, 43.81)).planting.wild
    # Trees stop lower in the north.
    assert canada._ground((-116.9, 49.9)).rough_from_m > 2200 > 1300 > canada._ground((-139.4, 64.06)).rough_from_m


def test_the_map_index_keeps_its_land_cover():
    for kind in ("land_cover", "open_land", "passing_place"):
        for box in ((-60.9, 46.7, -60.8, 46.8), (-139.5, 64.0, -139.4, 64.1)):
            assert features.KINDS[kind].holds(box)


@pytest.mark.parametrize("rules, tags, width, lines", [
    (RULES, {"highway": "primary", "maxspeed": "80"}, "7", EDGED), (QUEBEC, {"highway": "primary", "maxspeed": "90"}, "6.8", EDGED),
    (RULES, {"highway": "tertiary", "maxspeed": "80"}, "6.3", CENTRE), (QUEBEC, {"highway": "tertiary", "maxspeed": "80"}, "6", CENTRE),
    (RULES, {"highway": "unclassified"}, "5.2", NONE), (RULES, {"highway": "unclassified", "lanes": "2"}, "5.8", NONE),
    (RULES, {"highway": "residential"}, "6.8", NONE)])
def test_how_wide_a_road_is_and_which_lines_it_has(rules, tags, width, lines):
    got = usual_roads.with_usual(tags, rules.usual)
    assert (got.get(WIDTH), got[LINES]) == (width, lines)


def test_its_lines_are_america_s_with_shorter_gaps():
    ours, theirs = RULES.centre, USA.centre
    assert ours.colour == "yellow" and ours.ordinary == ((3.0, 6.0), (3.0, 6.0)) and ours.minor_too and ours.width_m == 0.10
    assert QUEBEC.centre.width_m == QUEBEC.centre.edge_width_m == 0.12
    for rules in (ours, QUEBEC.centre):
        speeds, sight = zip(*rules.solid_m)
        assert list(speeds) == sorted(speeds) and list(sight) == sorted(sight) and sight[0] == theirs.solid_m[0][1]
    assert not RULES.mph and RULES.right and RULES.give_way.stop


def _shares(image, cell):
    a = np.asarray(image.convert("RGB"), float)
    x0, y0, x1, y1 = cell
    a = a[int(y0 * a.shape[0]):int(y1 * a.shape[0]), int(x0 * a.shape[1]):int(x1 * a.shape[1])].reshape(-1, 3)
    r, g, b = a.T
    return {"red": ((r > 140) & (g < 80) & (b < 80)).mean(), "yellow": ((r > 180) & (g > 150) & (b < 90)).mean(),
            "white": (a > 200).all(axis=1).mean(), "black": (a < 60).all(axis=1).mean()}


def test_its_signs_have_no_words_but_stop_and_quebec_s_is_arret():
    at_home, in_french, theirs = (signs.atlas(look) for look in (RULES.signs, QUEBEC.signs, USA.signs))
    assert all(american_signs.is_one(rules.signs) for rules in (RULES, QUEBEC, USA))
    here, there = (_shares(a.image, a.cells["give_way"]) for a in (at_home, theirs))
    assert here["white"] > there["white"] and here["red"] < there["red"]  # no YIELD in it

    def face(atlas, name):
        x0, y0, x1, y1 = atlas.cells[name]
        w, h = atlas.image.size
        return np.asarray(atlas.image.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))).convert("RGB"), int)

    differs = {n: np.abs(face(at_home, n) - face(in_french, n)).max() > 60 for n in ("stop", "give_way", "no_entry", "one_way_R")}
    assert differs == {"stop": True, "give_way": False, "no_entry": False, "one_way_R": False}
    assert _shares(at_home.image, at_home.cells["pedestrian_crossing"])["yellow"] == 0.0


def test_a_limit_s_board_says_maximum_and_bend_boards_are_red_in_quebec():
    board = furniture.atlas([80], rules=RULES)
    face = _shares(board.image, board.cells["speed_80"])
    assert face["red"] == 0.0 and face["black"] > 0.05 and face["white"] > 0.4 and RULES.limit_words == ("MAXIMUM",)
    red = furniture.atlas([80], rules=QUEBEC)
    assert _shares(red.image, red.cells["cam_left"])["red"] > 0.4 and _shares(board.image, board.cells["cam_left"])["yellow"] > 0.4


def test_a_railway_s_cross_has_no_words():
    ours, theirs = (_shares(a.image, a.cells["railway"]) for a in (railways.atlas(RULES.signs), railways.atlas(USA.signs)))
    assert ours["red"] > 0.05 and ours["black"] < 0.02 < theirs["black"]
