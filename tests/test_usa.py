"""The United States (`regions.usa`): its zones, heights, woods and ground by place, lines and signs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from pyproj import Transformer

from mapcreator import config, regions
from mapcreator.core import (centre_lines, european_signs, furniture, grass, hold_lines, houses, keep_right, lcdb, signs, species,
                             usual_roads, woods)
from mapcreator.core.buildings import OFFICE_WALLS
from mapcreator.core.road_rules import SWITZERLAND
from mapcreator.core.road_rules import USA as RULES
from mapcreator.core.usual_roads import CENTRE, EDGED, LINES, NONE, WIDTH
from mapcreator.providers import usgs
from mapcreator.providers.esa import worldcover
from mapcreator.providers.mapterhorn import TILES
from mapcreator.providers.meta import canopy
from mapcreator.providers.osm import features
from mapcreator.regions import mapped, usa

# Where each is, the zone it's built in, which of `usa.LANDS` it's in, and whether it has 1 m heights.
PLACES = {
    "the Tail of the Dragon": (-83.95, 35.5, 17, "east", True), "Bixby Bridge": (-121.9, 36.37, 10, "redwoods", True),
    "Mount Washington": (-71.3, 44.27, 19, "new_england", True), "Mulholland Drive": (-118.76, 34.1, 11, "southern_california", True),
    "Independence Pass": (-106.6, 39.11, 13, "rockies", True), "Logan Pass": (-113.72, 48.7, 12, "rockies", True),
    "Bend": (-121.3, 44.05, 10, "rockies", False), "Sedona": (-111.76, 34.85, 12, "red_rock", False),
    "the Pig Trail": (-93.84, 35.63, 15, "east", True), "Leakey": (-99.76, 29.73, 14, "texas", True),
    "Key West": (-81.78, 24.56, 17, "florida", True), "Savannah": (-81.1, 32.08, 17, "south", True),
    "Paradise": (-121.74, 46.79, 10, "northwest", False), "Dodge City": (-100.02, 37.75, 14, "prairies", True)}
OUTSIDE = {"Vancouver": (-123.12, 49.28), "Tijuana": (-117.03, 32.52), "Toronto": (-79.38, 43.65), "Anchorage": (-149.9, 61.2),
           "Honolulu": (-157.86, 21.3), "Nassau": (-77.35, 25.05), "the Atlantic": (-70.0, 38.0), "Windsor": (-83.03, 42.31)}


def at(*places):
    return [SimpleNamespace(lon=x, lat=y) for x, y in places]


def test_each_place_is_in_its_zone_and_none_is_offered_yet():
    assert {n: regions.job_region(at(p[:2])).key for n, p in PLACES.items()} == {n: f"us{p[2]}" for n, p in PLACES.items()}
    for lon, lat, *_ in PLACES.values():
        with pytest.raises(regions.OutOfArea):
            regions.region_for(lon, lat)
    assert [n for n, p in OUTSIDE.items() if any(r.contains(*p) for r in usa.USA)] == []


def test_a_road_across_two_zones_is_in_the_one_its_middle_is_nearest():
    west, east = (-84.3, 35.4), (-83.5, 35.6)  # zone 17 starts at 84 degrees west
    assert regions.job_region(at(west, east)).key == "us17" and regions.job_region(at(west, (-84.1, 35.4))).key == "us16"
    with pytest.raises(regions.OutOfArea):
        regions.job_region(at((-120.0, 38.0), (-100.0, 38.0)))  # too long for any


def test_once_it_s_open_it_s_one_country(monkeypatch):
    monkeypatch.setattr(regions, "COUNTRIES", {k: k in ("new_zealand", "usa") for k in regions.COUNTRIES})
    assert regions.supported() == "Australia, New Zealand and the United States"
    assert regions.same_region([(-84.3, 35.4), (-83.5, 35.6)]).key == "us17"
    assert regions.same_region([(147.3, -42.9)]).key == "tas"
    for points in ([(-84.3, 35.4), (147.3, -42.9)], [(-120.0, 38.0), (-100.0, 38.0)], [(-84.3, 35.4), (151.2, -33.9)]):
        with pytest.raises(regions.OutOfArea):
            regions.same_region(points)


def test_heights_are_the_survey_s_where_it_s_been_and_the_10_m_model_s_elsewhere():
    region = regions.job_region(at((-83.95, 35.5)))
    assert region.mirrored and keep_right.is_plan(region.epsg) and region.country == "United States" and region.north
    elevation = region.elevation(config.load())
    fine, = elevation.fines
    assert fine.attributions == (usgs.SURVEY, TILES) and elevation.attributions == (usgs.MODEL,)
    assert elevation.coarse.zoom == 13 and "Public domain" in usgs.SURVEY.licence
    to = Transformer.from_crs(4326, usgs.ALBERS, always_xy=True)
    x, y = to.transform(*np.array([p[:2] for p in PLACES.values()]).T)
    assert dict(zip(PLACES, usgs.surveyed(x, y).tolist())) == {n: p[4] for n, p in PLACES.items()}
    assert not usgs.surveyed(*to.transform([-70.0, 0.0], [38.0, 50.0])).any()
    x, y = region.to_xy().transform([-83.95, -84.4], [35.5, 35.3])
    assert fine.cover(np.array(x), np.array(y)).all()  # asked in the road's own plan


def test_what_grows_goes_by_the_place():
    names = {id(land): name for name, land in usa.LANDS.items()} | {id(usa.EAST): "east"}
    assert {n: names[id(usa.land(p[:2]))] for n, p in PLACES.items()} == {n: p[3] for n, p in PLACES.items()}
    assert all(land.shape.is_valid for land in usa.LANDS.values())
    # The West has no green gap between its outlines.
    west = [(x, y) for x in np.arange(-124.0, -97.5, 0.25) for y in np.arange(26.0, 49.0, 0.25)]
    assert all(usa.land(p) is not usa.EAST for p in west)
    dry = {"Willow Springs": (-118.264, 34.874), "Albuquerque": (-106.65, 35.08), "Fillmore": (-112.33, 38.97)}
    assert all(usa.land(p) is usa.LANDS["desert"] for p in dry.values())
    trees = {n: set(usa.land(p[:2]).planting.wild) for n, p in PLACES.items()}
    assert woods.D in trees["the Tail of the Dragon"] and species.DECIDUOUS in trees["Independence Pass"]
    assert woods.C in trees["Bixby Bridge"] and woods.P in trees["Savannah"]
    for land in (*usa.LANDS.values(), usa.EAST):
        for kinds in (*land.planting.families.values(), land.planting.wild, land.planting.scrub):
            assert set(kinds) <= set(species.FAMILIES)
        look = land.houses
        assert {name for name, _ in look.walls} <= set(houses.WALLS) and {n for n, _ in look.offices} <= set(OFFICE_WALLS)
        assert land.ground.look.key in grass.LOOKS
    # Trees stop lower in the north.
    assert usa._ground((-106.6, 39.11)).rough_from_m > 3400 > 2100 > usa._ground((-113.72, 48.7)).rough_from_m


def test_woods_and_scrub_no_map_has_come_from_esa_s(monkeypatch):
    cover = np.array([worldcover.TREE, worldcover.SHRUB, worldcover.GRASS, worldcover.CROP, worldcover.BUILT, worldcover.BARE, 0])

    class Cover:
        def __init__(self, *_):
            pass

        def load_corridor(self, *_):
            pass

        def classes(self, x, y):
            return cover[np.maximum(np.asarray(x) // 100, 0).astype(int)]

    class Canopy(Cover):
        def canopy_near(self, x, y):
            return np.asarray(x) > 0.0

    monkeypatch.setattr(worldcover, "WorldCover", Cover)
    monkeypatch.setattr(canopy, "MetaCanopy", Canopy)
    points = np.column_stack([np.arange(7) * 100.0 + 50.0, np.zeros(7)])
    country = SimpleNamespace(unmapped_woods=True, epsg=32617)
    code = mapped._unmapped(country, points, config.load())
    assert code(points).tolist() == [woods.WOOD, woods.SCRUB, -1, woods.GREEN_CROP, woods.TOWN[0], woods.STONES, -1]
    assert code(-points[:1] * 1e-9).tolist() == [woods.SCRUB]  # woods, to ESA, with no tree in them that Meta sees
    ground = lcdb.ground_map([], ground_of=woods.DRY_GROUND_OF, elevation=lambda x, y: np.zeros(len(x)), rough=grass.PASTURE_DRY,
                             rough_from_m=-500.0, unmapped=code)
    assert len(ground) and ground.classes(points).tolist() == [
        grass.FOREST, grass.HEATH, grass.PASTURE_DRY, grass.CROP, grass.PASTURE, grass.BARE, grass.PASTURE_DRY]
    trees = lcdb.LcdbMap([], elsewhere=code, planting=usa.EAST.planting)
    assert trees.at(points[:2]).tolist() == [woods.WOOD, woods.SCRUB]
    assert mapped._unmapped(SimpleNamespace(unmapped_woods=False), points, config.load()) is None


def test_the_map_index_keeps_america_s_land_cover():
    for kind in ("land_cover", "open_land", "passing_place"):
        assert features.KINDS[kind].holds((-84.0, 35.0, -83.9, 35.1)) and not features.KINDS[kind].holds((147.0, -43.0, 147.1, -42.9))


@pytest.mark.parametrize("tags, width, lines", [
    ({"highway": "primary", "maxspeed": "55 mph"}, "7", EDGED), ({"highway": "primary", "maxspeed": "55 mph", "lanes": "2"}, "7", EDGED),
    ({"highway": "tertiary", "maxspeed": "45 mph"}, "6.1", EDGED),
    ({"highway": "tertiary", "maxspeed": "30 mph"}, "6.1", CENTRE), ({"highway": "unclassified"}, "5.2", NONE),
    ({"highway": "residential"}, "7.2", NONE)])
def test_how_wide_a_road_is_and_which_lines_it_has(tags, width, lines):
    got = usual_roads.with_usual(tags, RULES.usual)
    assert (got.get(WIDTH), got[LINES]) == (width, lines)


def test_a_minor_road_has_two_yellow_lines_where_nobody_may_pass():
    s = np.arange(0.0, 900.0, 2.5)
    turn = np.sin(s / 60.0) * 0.8
    xy = np.cumsum(np.column_stack([np.cos(turn), np.sin(turn)]) * 2.5, axis=0)
    marked = np.ones(len(s), bool)
    kind = centre_lines.plan(s, xy, np.zeros(len(s)), np.full(len(s), 3.05), np.full(len(s), 72.0), marked,
                             RULES.centre.minor_too | np.zeros(len(s), bool), RULES.centre)
    assert (kind == centre_lines.SOLID).mean() > 0.75 and centre_lines.ORDINARY not in kind
    assert RULES.centre.colour == "yellow" and not RULES.centre.one_solid


def test_side_roads_stop_but_not_at_signals_nor_where_traffic_only_leaves():
    found = [{"id": 0, "at_m": 10.0, "xy": (0.0, 0.0), "tags": {"highway": "residential"}},
             {"id": 1, "at_m": 50.0, "xy": (40.0, 0.0), "tags": {"highway": "residential"}, "flow": "out"},
             {"id": 2, "at_m": 90.0, "xy": (80.0, 0.0), "tags": {"highway": "residential"}, "flow": "in"},
             {"id": 3, "at_m": 200.0, "xy": (190.0, 0.0), "tags": {"highway": "residential"}}]
    runs = [{"tags": {"highway": "secondary"}}]
    got = hold_lines.unsigned(found, [], runs, lambda at_m: 0, kind="stop", signals=[(195.0, 5.0)])
    assert [(r["junction"], r["kind"], r["on"]) for r in got] == [(0, "stop", "side_road"), (2, "stop", "side_road")]
    json.dumps(got)
    assert RULES.give_way.stop and RULES.give_way.everywhere and not SWITZERLAND.give_way.stop


def _shares(image, cell):
    a = np.asarray(image.convert("RGB"), float)
    x0, y0, x1, y1 = cell
    a = a[int(y0 * a.shape[0]):int(y1 * a.shape[0]), int(x0 * a.shape[1]):int(x1 * a.shape[1])].reshape(-1, 3)
    r, g, b = a.T
    return {"red": ((r > 140) & (g < 80) & (b < 80)).mean(), "yellow": ((r > 180) & (g > 150) & (b < 90)).mean(),
            "white": (a > 200).all(axis=1).mean(), "black": (a < 60).all(axis=1).mean()}


def test_its_signs_are_american():
    assert not european_signs.is_one(RULES.signs) and european_signs.is_one(SWITZERLAND.signs)
    faces, atlas = signs.faces_of(RULES.signs), signs.atlas(RULES.signs)
    assert set(faces) <= set(signs.FACES)
    warning, yield_, no_entry = (_shares(atlas.image, atlas.cells[k]) for k in ("pedestrian_crossing", "give_way", "no_entry"))
    assert warning["yellow"] > 0.3 and warning["black"] > 0.03 and yield_["white"] > 0.1 and yield_["red"] > 0.1
    assert no_entry["red"] > 0.3 and no_entry["white"] > 0.2
    assert len(signs.outline("pedestrian_crossing", RULES.signs)) == 4


def test_a_limit_s_board_has_words_over_the_number():
    ours, theirs = furniture.atlas([35]), furniture.atlas([35], rules=RULES)
    own, board = _shares(ours.image, ours.cells["speed_35"]), _shares(theirs.image, theirs.cells["speed_35"])
    assert own["red"] > 0.05 and board["red"] == 0.0 and board["black"] > 0.05 and board["white"] > 0.4
    assert RULES.limit_board_m == (0.61, 0.76) and RULES.mph and not RULES.posts
