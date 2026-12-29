"""Norway, Belgium, Luxembourg and Slovakia (`regions.norway` and so on): where each is, its heights, lines and houses."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import config, regions
from mapcreator.core import centre_lines, facades, furniture, houses, keep_right, lane_marks, section, species, usual_roads, woods
from mapcreator.core.road_rules import BELGIUM, LUXEMBOURG, NORWAY, SLOVAKIA
from mapcreator.core.usual_roads import BROKEN, CENTRE, EDGED, LINES, NONE, WIDTH
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.mapterhorn import TILES
from mapcreator.regions import belgium, borders, luxembourg, norway, slovakia

PLACES = {"no": {"Oslo": (10.75, 59.91), "Trollstigen": (7.67, 62.46), "Utsira": (4.88, 59.31), "Røst": (12.1, 67.5),
                 "North Cape": (25.78, 71.17), "Kirkenes": (30.05, 69.73), "Halden": (11.39, 59.12)},
          "be": {"Ghent": (3.72, 51.05), "Bouillon": (5.07, 49.79), "Eupen": (6.03, 50.63), "Ostend": (2.92, 51.22)},
          "lu": {"Vianden": (6.2, 49.93), "Luxembourg": (6.13, 49.61), "Schengen": (6.365, 49.471)},
          "sk": {"Bratislava": (17.11, 48.14), "Donovaly": (19.22, 48.88), "Humenné": (21.91, 48.94)}}
OUTSIDE = {"Strömstad": (11.17, 58.94), "Kiruna": (20.2, 67.85), "Abisko": (18.83, 68.35), "Utsjoki": (27.02, 69.9),
           "Maastricht": (5.69, 50.85), "Aachen": (6.08, 50.78), "Lille": (3.06, 50.63), "Trier": (6.64, 49.75),
           "Zakopane": (19.95, 49.3), "Győr": (17.63, 47.68), "Uzhhorod": (22.29, 48.62)}
MODULES = (norway, belgium, luxembourg, slovakia)
ALL = (norway.NORWAY, belgium.BELGIUM, luxembourg.LUXEMBOURG, slovakia.SLOVAKIA)


def test_each_place_is_in_its_own_country_and_none_is_offered_yet():
    for key, places in PLACES.items():
        got = {name: regions.job_region([SimpleNamespace(lon=x, lat=y)]).key for name, (x, y) in places.items()}
        assert got == dict.fromkeys(places, key)
        for p in places.values():
            with pytest.raises(regions.OutOfArea):
                regions.region_for(*p)
    assert [name for name, p in OUTSIDE.items() if any(r.contains(*p) for r in ALL)] == []


def test_the_borders_hold_as_much_land_as_the_countries_have():
    for name, km2 in (("belgium", 30_690), ("luxembourg", 2_586), ("slovakia", 49_035)):
        land = borders.land(name)
        assert land.is_valid
        assert land.area * 111.2 ** 2 * np.cos(np.radians(land.centroid.y)) == pytest.approx(km2, rel=0.03)
    assert borders.land("norway").is_valid  # closed out at sea, so its area says nothing


def test_they_re_built_in_a_mirror_and_credit_their_own_surveys():
    for region, module in zip(ALL, MODULES):
        assert region.mirrored and keep_right.is_plan(region.epsg) and region.rules.signs == "european"
        survey, = module.survey("a", module.SURVEY)(config.load(), region.epsg)
        assert survey.attributions == (module.SURVEY, TILES) and survey.zoom == 16
    assert "Digitaal Vlaanderen" in belgium.SURVEY.holder and "Wallonie" in belgium.SURVEY.holder


@pytest.mark.parametrize("rules, tags, width, lines", [
    (NORWAY, {"highway": "secondary", "maxspeed": "80"}, "5", BROKEN),
    (NORWAY, {"highway": "secondary", "maxspeed": "50"}, "5", NONE),
    (NORWAY, {"highway": "secondary", "maxspeed": "80", "lanes": "2"}, "6.4", EDGED),
    (NORWAY, {"highway": "primary", "maxspeed": "80", "lane_markings": "no"}, "5.4", BROKEN),
    (NORWAY, {"highway": "primary", "maxspeed": "80", "lane_markings": "yes"}, "6.8", EDGED),
    (NORWAY, {"highway": "tertiary", "maxspeed": "80", "lanes": "1"}, "3.7", BROKEN),
    (NORWAY, {"highway": "unclassified", "maxspeed": "80"}, "3.7", NONE),
    (BELGIUM, {"highway": "secondary", "maxspeed": "90"}, "5.8", CENTRE),
    (BELGIUM, {"highway": "tertiary", "maxspeed": "90"}, "5.2", NONE),
    (LUXEMBOURG, {"highway": "primary", "maxspeed": "90"}, "6.8", EDGED),
    (SLOVAKIA, {"highway": "tertiary", "maxspeed": "90"}, "5.5", BROKEN),
    (SLOVAKIA, {"highway": "tertiary", "maxspeed": "90", "width": "4.5"}, None, NONE),
    (SLOVAKIA, {"highway": "tertiary", "maxspeed": "90", "lanes": "2"}, "6", EDGED)])
def test_how_wide_a_road_is_and_which_lines_it_has(rules, tags, width, lines):
    got = usual_roads.with_usual(tags, rules.usual)
    assert (got.get(WIDTH), got[LINES]) == (width, lines)


def test_a_narrow_norwegian_road_keeps_its_broken_edges_when_the_stages_read_it():
    tags = usual_roads.with_usual({"highway": "secondary", "maxspeed": "80", "surface": "asphalt"}, NORWAY.usual)
    run, = section.run_sections([tags], [500.0])
    assert run.lines == BROKEN and run.bare  # none of the road texture's own lines
    paved, = section.run_sections([{**tags, "surface": "sett"}], [500.0])
    assert paved.lines == NONE
    sec = {"half_left": np.ones(3), "own_lines": np.full(3, usual_roads.KINDS.index(BROKEN))}
    assert mesh_stage._no_edges(sec, NORWAY).all()


def _ribbon(n, half):
    """A straight flat road running east, a column every quarter of it."""
    s, off = np.arange(n, dtype=float), np.linspace(half, -half, 5)
    return SimpleNamespace(road_cols=np.arange(5), e=np.repeat(s[:, None], 5, axis=1), n=np.tile(off, (n, 1)), h=np.zeros((n, 5))), s


def test_the_middle_is_yellow_in_norway_and_the_broken_edges_white():
    from mapcreator.core.scene import LocalFrame

    rb, s = _ribbon(241, 2.5)
    kind = np.where(s < 120, centre_lines.WARNING, centre_lines.NONE)
    edges = {"L": s >= 120, "R": s >= 180}
    got = centre_lines.build(kind, np.full(len(s), 80.0), rb, s, LocalFrame(0.0, 0.0, 0.0), NORWAY.centre, edges)
    middle, = (m for m in got.meshes if m.material == lane_marks.YELLOW)
    white, = (m for m in got.meshes if m.material == lane_marks.MATERIAL)
    assert middle.name.startswith("LANES_") and np.ptp(middle.positions[:, 0]) <= 120
    across = np.abs(white.positions[:, 2])
    assert across.min() == pytest.approx(2.3, abs=0.01) and across.max() == pytest.approx(2.4, abs=0.01)
    assert got.stats == {"warning": 120, "broken_edge": 180}
    # 3 m of paint in every 6 m, along 120 m on one side and 60 m on the other.
    x = white.positions[:, 0][white.triangles.reshape(-1, 3)]
    z = white.positions[:, 2][white.triangles.reshape(-1, 3)]
    area = np.abs((x[:, 1] - x[:, 0]) * (z[:, 2] - z[:, 0]) - (x[:, 2] - x[:, 0]) * (z[:, 1] - z[:, 0])).sum() / 2
    assert area == pytest.approx(0.1 * 90, rel=0.05)
    plain = centre_lines.build(np.where(s < 120, centre_lines.ORDINARY, 0), np.full(len(s), 80.0), rb, s,
                               LocalFrame(0.0, 0.0, 0.0), BELGIUM.centre)
    assert {m.material for m in plain.meshes} == {lane_marks.MATERIAL}


def test_yellow_paint_is_yellow():
    r, g, b = np.asarray(lane_marks.texture(paint=lane_marks.PAINT_YELLOW), float).mean(axis=(0, 1))
    assert r > 180 and g > 130 and b < 60


def test_posts_stand_on_the_roads_that_have_them():
    c = {"run": np.array([0, 0, 1, 1, 2])}
    runs = [{"tags": {"highway": k}} for k in ("trunk", "secondary", "primary_link")]
    assert mesh_stage._no_posts(c, runs, NORWAY).tolist() == [False, False, True, True, True]
    assert mesh_stage._no_posts(c, runs, BELGIUM).tolist() == [False] * 5
    assert mesh_stage._no_posts(c, runs, SLOVAKIA) is None and not LUXEMBOURG.posts
    for rules in (NORWAY, BELGIUM, SLOVAKIA):
        assert {*rules.post_left, *rules.post_right} <= set(furniture.atlas([50, 80], rules=rules).cells)
    image, cells = (lambda a: (np.asarray(a.image, float), a.cells))(furniture.atlas([50], rules=SLOVAKIA))
    x0, y0, x1, y1 = cells["reflector_orange"]
    h, w = image.shape[:2]
    r, g, b = image[int((y0 + y1) / 2 * h), int((x0 + x1) / 2 * w)][:3]
    assert r > 220 and 80 < g < 160 and b < 60


def test_timber_houses_are_painted():
    red, white = (np.asarray(facades.wall(look, houses.BAY_M, houses.STOREY_M, window=False), float).mean(axis=(0, 1))
                  for look in ("timber_red", "timber_white"))
    assert red[0] > 2 * red[1] and white.min() > 180
    for module in MODULES:
        for look in vars(module).values():
            if isinstance(look, houses.Houses):
                assert {part for name, _ in look.walls for part in name.split("/")} <= set(houses.WALLS)
                assert {name for name, _ in look.roofs} <= set(facades.ROOF_SLATES)


def test_no_gums_grow_there():
    kinds = {k for p in (woods.NORDIC, belgium.HILL_WOODS, belgium.PLAIN_WOODS) for f in p.families.values() for k in f}
    assert kinds <= {species.OAK, species.SPRUCE, species.PINE, species.WILLOW, species.DECIDUOUS}
    assert {p.street for p in (woods.NORDIC, belgium.HILL_WOODS)} == {species.DECIDUOUS}
    assert belgium.ardennes((5.5, 50.2)) and not belgium.ardennes((3.7, 51.0)) and slovakia.mountains((20.1, 49.1))
    assert shapely.Point(17.1, 48.15).within(borders.land("slovakia")) and not slovakia.mountains((17.1, 48.15))


def test_a_bus_stop_s_sign_has_no_english_words_on_the_continent():
    from mapcreator.core import bus_stops

    x, y, w, h = bus_stops.CELLS["blade"]
    foot = lambda words: np.asarray(bus_stops.atlas(words).image, float)[y + int(0.7 * h):y + int(0.94 * h),  # noqa: E731
                                                                         x + w // 8:x + 7 * w // 8].mean(axis=(0, 1))
    assert NORWAY.bus_words == BELGIUM.bus_words == () and foot(NORWAY.bus_words) == pytest.approx(bus_stops.NAVY, abs=3)
    assert foot(bus_stops.WORDS).min() > 120
