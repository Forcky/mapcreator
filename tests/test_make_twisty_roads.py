"""The build page's map of twisty roads: the file of them (scripts/make_twisty_roads.py) and what reads it (twisty.js)."""

import json
import re
import shutil
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
import pytest
import shapely

from mapcreator.job import MAX_WAYPOINTS, Job
from mapcreator.regions import region_for

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src/mapcreator/service/static"
TWISTY, BRITISH, GERMAN = (STATIC / "vendor" / folder for folder in ("osm-twisty", "osm-twisty-gb", "osm-twisty-de"))
FILES = pytest.mark.parametrize("folder", [TWISTY, BRITISH, GERMAN], ids=["australia and new zealand", "britain", "germany"])
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
import find_twisty_roads as finder  # noqa: E402
import make_twisty_roads as maker  # noqa: E402
from test_twistiness import _way, drive  # noqa: E402

BIG = {1: 90_000, 2: 90_000, 3: 90_000}


def road(*parts, **tags):
    """A twisty road of about 6.7 km in two ways, the second after `parts` of its own."""
    at = drive(*[p for _ in range(15) for p in (90, (70, 70), 90, (70, -70))], step=20.0)
    half, nodes = len(at) // 2, list(range(len(at)))
    return [_way(1, nodes[:half + 1], at[:half + 1], **tags), _way(2, nodes[half:], at[half:], **tags)]


def test_a_twisty_public_road_is_on_the_map():
    (got,) = maker.find(road(), Counter(), BIG)
    assert got["name"] == "Bend Road" and got["score"] > 300 and got["ways"] == [1, 2]


@pytest.mark.parametrize("tags", [{"access": "private"}, {"surface": "gravel"}, {"highway": "residential"}, {"oneway": "yes"}])
def test_a_road_that_is_shut_gravel_a_street_or_one_way_is_not(tags):
    assert maker.find(road(**tags), Counter(), BIG) == []


def test_a_road_on_a_small_network_of_its_own_is_not():
    """An island with no ferry for cars, or an estate behind a gate."""
    assert maker.find(road(), Counter(), BIG | {2: 900}) == []
    assert maker.find(road(), Counter(), {1: 90_000}) == []


def test_a_main_road_nobody_has_said_is_sealed_is_taken_to_be_if_some_of_it_is_mapped_so():
    def ways(second, highway="tertiary"):
        first, last = road(highway=highway)
        last[1].pop("surface")
        last[1].update(second)
        return [first, last]

    assert len(maker.find(ways({}), Counter(), BIG)) == 1
    assert maker.find(ways({"surface": "unpaved"}), Counter(), BIG) == []
    assert maker.find(ways({}, "unclassified"), Counter(), BIG) == []


def test_in_britain_a_road_is_sealed_unless_the_map_says_otherwise():
    def ways(**tags):
        both = road(highway="unclassified")
        for way in both:
            way[1].pop("surface")
            way[1].update(tags)
        return both

    assert maker.find(ways(), Counter(), BIG) == []
    assert len(maker.find(ways(), Counter(), BIG, unless_said=True)) == 1
    assert maker.find(ways(surface="gravel"), Counter(), BIG, unless_said=True) == []


ROADS = """<?xml version="1.0"?><osm version="0.6">
<node id="1" lat="53.4" lon="-1.8"/><node id="2" lat="53.41" lon="-1.8"/><node id="3" lat="53.42" lon="-1.8"/>
<way id="11"><nd ref="1"/><nd ref="2"/><tag k="highway" v="trunk"/><tag k="ref" v="A57"/><tag k="name" v="Snake Road"/></way>
<way id="12"><nd ref="2"/><nd ref="3"/><tag k="highway" v="trunk"/><tag k="ref" v="A624;A57"/></way>
<way id="13"><nd ref="2"/><nd ref="3"/><tag k="highway" v="tertiary"/><tag k="name" v="Mill Lane"/><tag k="ref" v="C12"/></way>
<way id="14"><nd ref="1"/><nd ref="3"/><tag k="highway" v="tertiary"/></way></osm>"""


@pytest.mark.parametrize("lon, lat, ours", [(-1.8, 53.4, True), (147.3, -42.8, True), (170.5, -45.8, True), (124.5, -10.2, False),
                                            (-3.7, 40.4, False)])
def test_where_a_road_can_be_built(lon, lat, ours):
    """In the Peak District, Hobart and Dunedin, and not on Timor or in Madrid."""
    assert finder.is_ours(lon, lat) is ours


def test_a_british_main_road_goes_by_its_number(tmp_path):
    pytest.importorskip("osmium")
    path = tmp_path / "small.osm"
    path.write_text(ROADS, encoding="utf-8")
    ways, _ = finder.read(str(path), maker.make_place_names.NUMBER)
    assert [(w[0], w[1]["name"], w[1].get("called")) for w in ways] == \
        [(11, "A57", "Snake Road"), (12, "A624", ""), (13, "Mill Lane", None)]
    assert [(w[0], w[1]["name"]) for w in finder.read(str(path))[0]] == [(11, "Snake Road"), (13, "Mill Lane")]


@pytest.mark.parametrize("called, name", [(("Snake Road", "Snake Road"), "Snake Road (A57)"), (("", ""), "A57"),
                                          (("Snake Road", ""), "Snake Road (A57)")])
def test_a_numbered_road_has_its_name_too_where_much_of_it_is_called_that(called, name):
    ways = road(name="A57")
    for way, its in zip(ways, called):
        way[1]["called"] = its
    (got,) = maker.find(ways, Counter(), BIG)
    assert got["name"] == name


def test_a_road_left_out_by_hand_is_known_by_its_name_and_place(monkeypatch):
    monkeypatch.setattr(maker, "LEFT_OUT", (("Bend Road", 146.0, -37.0, "why"),))
    assert maker.find(road(), Counter(), BIG) == []
    monkeypatch.setattr(maker, "LEFT_OUT", (("Bend Road", 150.0, -30.0, "another of that name"),))
    assert len(maker.find(road(), Counter(), BIG)) == 1


def test_a_divided_piece_at_either_end_is_left_off():
    ways = road()
    first, last = ways[0], ways[1]
    cut = [_part(first, 0, 10, 11, oneway="yes"), _part(first, 9, None, 12), _part(last, 0, -8, 13),
           _part(last, -9, None, 14, oneway="yes")]
    (group,) = finder._roads(cut)
    followed = finder.follow(group)
    end = followed.along[-1]
    assert maker.whole_road(followed, 0.0, end) == (followed.along[9], followed.along[-9])
    start, stop = maker.whole_road(followed, 1000.0, end - 1000)  # nowhere near them, so to the nearest nodes inside
    assert 1000 <= start < 1025 and end - 1025 < stop <= end - 1000
    (got,) = maker.find(cut, Counter(), dict.fromkeys((11, 12, 13, 14), 90_000))
    assert got["ways"] == [12, 13] and got["one_way"] == 0


def test_no_point_is_put_where_a_road_is_divided(monkeypatch):
    """The line there may be the side that comes the other way."""
    first, last = road()
    ways = [_part(first, 0, -8, 11), _part(first, -9, None, 12, oneway="yes"), _part(last, 0, 5, 13, oneway="yes"),
            _part(last, 4, None, 14)]
    followed = finder.follow(ways)
    end, n = followed.along[-1], len(first[2])
    middle, a, b = finder.point_places(end)[1], followed.along[n - 9], followed.along[n + 3]
    assert a < middle < b and b - middle < middle - a  # nearer the far end of the divided piece
    monkeypatch.setattr(maker, "POINT_EVERY_M", finder.POINT_EVERY_M)
    at = [finder.POINT_INSET_M, b + maker.BESIDE_M, end - finder.POINT_INSET_M]
    points = maker.two_way_points(followed, 0.0, end)
    want = [[np.interp(s, followed.along, followed.lonlat[:, k]) for k in (0, 1)] for s in at]
    assert np.allclose(points, want, atol=1e-6)
    plain = finder.follow(road())
    assert maker.two_way_points(plain, 0.0, end) == finder.describe(plain, Counter(), 0.0, end)["points"]


def _part(way, start, stop, osm_id, **tags):
    _, was, nodes, at = way
    return osm_id, was | tags, nodes[start:stop], at[start:stop]


OSM = """<?xml version="1.0"?><osm version="0.6">
<node id="1" lat="-37" lon="146"/><node id="2" lat="-37.1" lon="146"/>{gate}<node id="4" lat="-37.3" lon="146"/>
<node id="8" lat="-39" lon="146"/><node id="9" lat="-39.1" lon="146"/>
<way id="11"><nd ref="1"/><nd ref="2"/><tag k="highway" v="tertiary"/></way>
<way id="12"><nd ref="2"/><nd ref="3"/><tag k="highway" v="service"/></way>
<way id="13"><nd ref="3"/><nd ref="4"/><tag k="highway" v="tertiary"/></way>
<way id="14"><nd ref="8"/><nd ref="9"/><tag k="highway" v="tertiary"/></way>
<way id="15"><nd ref="4"/><nd ref="8"/><tag k="highway" v="footway"/></way>
<way id="16"><nd ref="4"/><nd ref="8"/><tag k="highway" v="service"/><tag k="access" v="private"/></way></osm>"""


@pytest.mark.parametrize("gate, through", [
    ('', True), ('<tag k="barrier" v="gate"/>', True), ('<tag k="barrier" v="cattle_grid"/>', True),
    ('<tag k="barrier" v="gate"/><tag k="access" v="private"/>', False),
    ('<tag k="barrier" v="gate"/><tag k="locked" v="yes"/>', False), ('<tag k="barrier" v="bollard"/>', False),
    ('<tag k="barrier" v="bollard"/><tag k="access" v="yes"/>', True)])
def test_a_road_reaches_as_far_as_open_ways_and_gates_go(tmp_path, gate, through):
    pytest.importorskip("osmium")
    path = tmp_path / "small.osm"
    path.write_text(OSM.format(gate=f'<node id="3" lat="-37.2" lon="146">{gate}</node>'), encoding="utf-8")
    size = maker.reached(str(path))
    assert size[11] == size[12] and size[14] == 2  # a footpath and a private drive don't join a road to the others
    assert size[13] == size[11] == 6 if through else size[13] == 2 and size[11] == 4


def test_a_road_is_placed_by_the_suburbs_at_its_ends():
    box = shapely.box
    where = maker.Where(maker.make_place_names.Extract([], [], [("Aton", box(0, 0, 1, 1), ""), ("Beeton", box(1, 0, 2, 1), "")],
                                                       [("VIC", box(0, 0, 1.5, 9)), ("NSW", box(1.5, 0, 3, 9))]))
    assert where.of([(0.1, 0.5), (0.9, 0.5)]) == "Aton VIC"
    assert where.of([(0.1, 0.5), (1.2, 0.5)]) == "Aton to Beeton VIC"
    assert where.of([(0.1, 0.5), (1.8, 0.5)]) == "Aton VIC to Beeton NSW"
    assert where.of([(0.1, 0.5), (0.5, 5)]) == "Aton VIC"  # nobody's suburb at one end


# ----- what the page makes of it -----

def in_node(code: str, *args: str):
    """The JSON that `code` prints, with twisty.js as `page`."""
    if shutil.which("node") is None:
        pytest.skip("node isn't installed")
    script = f'const page = require(process.argv[1]);\n{code}'
    done = subprocess.run(["node", "-e", script, str(STATIC / "twisty.js"), *args], capture_output=True, text=True,
                          encoding="utf-8", check=True)
    return json.loads(done.stdout)


def test_the_page_reads_a_road_as_the_script_wrote_it(tmp_path):
    (got,) = maker.find(road(), Counter(), BIG)
    data = {"roads": [maker.row(got, "Aton to Beeton VIC"), maker.row(got | {"name": "O'Hara Road", "score": 150}, "Ōtaki NZ")]}
    (tmp_path / "roads.json").write_text(json.dumps(data), encoding="utf-8")
    first, second = in_node("console.log(JSON.stringify(page.read(require(process.argv[2]))))", str(tmp_path / "roads.json"))
    assert (first["name"], first["where"], first["km"], first["bends"]) == \
        ("Bend Road", "Aton to Beeton VIC", round(got["km"], 1), got["bends"])
    assert np.allclose(first["points"], got["points"], atol=6e-6)
    line = np.array(got["line"].split(), int).reshape(-1, 2).cumsum(axis=0) / 1e4
    assert np.allclose(first["line"], line, atol=1e-9)
    assert (first["level"], second["level"]) == (0, 2)  # very twisty, winding
    found = in_node("""const roads = page.read(require(process.argv[2]));
console.log(JSON.stringify(process.argv.slice(3).map((text) => page.find(roads, text).map((r) => r.name))))""",
                    str(tmp_path / "roads.json"), "bend", "beeton victoria", "ohara", "otaki", "new zealand", "road", "bend otaki")
    both = ["Bend Road", "O'Hara Road"]
    assert found == [["Bend Road"], ["Bend Road"], ["O'Hara Road"], ["O'Hara Road"], ["O'Hara Road"], both, []]


def test_the_page_offers_the_countries_the_service_builds_in():
    boxes = {"australia": [112, -44, 154, -10], "tasmania": [143.5, -44, 149, -39], "new zealand": [166, -47.5, 179, -34],
             "britain": [-8.7, 49.8, 1.8, 60.9], "germany": [5.8, 47.2, 15.1, 55.1]}
    code = """const boxes = JSON.parse(process.argv[2]);
const all = page.offered(boxes);
console.log(JSON.stringify([all.map((c) => c.name), [...new Set(all.map((c) => c.file))].length,
  page.nearest(all, -3, 40).name, page.nearest(all, 172, -43).name, page.nearest(all, 134, -25).name]));"""
    shut = [boxes[k] for k in ("tasmania", "australia", "new zealand")]
    assert in_node(code, json.dumps(shut)) == [["Australia", "New Zealand"], 1, "Australia", "New Zealand", "Australia"]
    assert in_node(code, json.dumps([*shut, boxes["britain"]])) == \
        [["Australia", "New Zealand", "Britain"], 2, "Britain", "New Zealand", "Australia"]
    assert in_node(code, json.dumps([*shut, boxes["britain"], boxes["germany"]]))[:2] == \
        [["Australia", "New Zealand", "Britain", "Germany"], 3]


def test_the_roads_of_several_files_are_one_list():
    row = ["Bend Road", "Aton VIC", 300, 9, 5, 5, [14600000, -3700000], [1460000, -370000]]
    files = [{"roads": [row, [*row[:2], 150, *row[3:]]]}, {"roads": [["Snake Road (A57)", "Bamford, Derbyshire", 200, *row[3:]]]}]
    got = in_node("console.log(JSON.stringify(page.read(...JSON.parse(process.argv[2])).map((r) => [r.i, r.score, r.where])))",
                  json.dumps(files))
    assert got == [[0, 300, "Aton VIC"], [1, 200, "Bamford, Derbyshire"], [2, 150, "Aton VIC"]]


def test_the_page_has_what_the_script_looks_for_and_the_key_has_the_maps_colours():
    html, js = ((STATIC / name).read_text(encoding="utf-8") for name in ("index.html", "twisty.js"))
    ids = set(re.findall(r'\$\("([a-z0-9-]+)"\)', js))
    assert "twisty-list" in ids and [i for i in sorted(ids) if f'id="{i}"' not in html] == []
    assert html.index('src="twisty.js"') < html.index('src="app.js"')
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "setHTML"):
        assert risky not in js, risky
    colours = re.findall(r"#[0-9a-f]{6}", re.search(r"const COLOURS = \[(.*?)\]", js)[1])
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    key = [re.search(rule + r" \{[^}]*background: (#[0-9a-f]{6})", css)[1]
           for rule in (r"\.twisty-dot", r"\.twisty-dot-1", r"\.twisty-dot-2")]
    assert key == colours[::-1]


# ----- the file in the repository -----

def listed(folder):
    return json.loads((folder / "roads.json").read_text(encoding="utf-8"))["roads"]


@pytest.fixture(scope="module")
def roads():
    return listed(TWISTY)


@FILES
def test_every_road_in_the_file_can_be_sent_as_a_job(folder):
    for name, where, score, bends, km, whole_km, points, line in listed(folder):
        at = np.array(points).reshape(-1, 2).cumsum(axis=0) / 1e5
        assert len(at) <= MAX_WAYPOINTS, name
        job = Job.model_validate({"track_id": "t", "waypoints": [{"lon": x, "lat": y} for x, y in at.tolist()]})
        assert region_for(job.waypoints[0].lon, job.waypoints[0].lat) is not None
        assert score >= maker.LEAST and maker.SHORTEST_M / 1000 <= km <= 20.1 and km < whole_km + 0.15 and bends > 2, name
        if folder == TWISTY:
            assert re.search(r"(^| )(NSW|VIC|QLD|TAS|SA|WA|ACT|NT|NZ)$", where), (name, where)
        else:
            assert region_for(*at[0]).country == {BRITISH: "Britain", GERMAN: "Germany"}[folder] and where, name
        # Its line on the map is the road its points are on.
        drawn = shapely.LineString(np.array(line).reshape(-1, 2).cumsum(axis=0) / 1e4)
        assert max(drawn.distance(shapely.Point(p)) for p in at) < 0.001, name


def test_the_file_has_both_countries_roads_the_twistiest_first(roads):
    scores = [r[2] for r in roads]
    assert scores == sorted(scores, reverse=True)
    here = Counter(r[1].rsplit(" ", 1)[-1] for r in roads)
    assert here["NZ"] > 300 and all(here[state] > 5 for state in ("NSW", "VIC", "QLD", "TAS", "SA", "WA"))
    names = {r[0] for r in roads}
    assert {"Mount Glorious Road", "Great Ocean Road", "Gorge Road", "Old Pacific Highway", "Queen Charlotte Drive"} <= names
    assert "Yengo Drive" not in names  # LEFT_OUT
    assert (TWISTY / "roads.json").stat().st_size < 700_000


def test_britain_s_file_has_its_well_known_roads():
    roads = listed(BRITISH)
    assert len(roads) > 900 and [r[2] for r in roads] == sorted((r[2] for r in roads), reverse=True)
    assert {"Hardknott Pass", "Duke's Pass (A821)", "Bealach na Bà", "A4069"} <= {r[0] for r in roads}
    assert (BRITISH / "roads.json").stat().st_size < 700_000


def test_germany_s_file_has_its_well_known_roads():
    roads = listed(GERMAN)
    assert len(roads) > 3000 and [r[2] for r in roads] == sorted((r[2] for r in roads), reverse=True)
    assert {"Kesselbergstraße (B 11)", "Jochstraße (B 308)", "B 500", "B 307"} <= {r[0] for r in roads}
    states = Counter(r[1].rsplit(", ", 1)[-1] for r in roads)
    assert all(states[name] > 50 for name in ("Baden-Württemberg", "Bavaria", "Hesse", "Rhineland-Palatinate", "Saxony", "Thuringia"))
    for name, _, _, _, _, _, points, _ in roads:  # ASTRAY, by the middle of the road
        assert not maker.left_out({"name": name, "points": (np.array(points).reshape(-1, 2).cumsum(axis=0) / 1e5).tolist()}), name
    assert (GERMAN / "roads.json").stat().st_size < 1_000_000


@FILES
def test_the_file_goes_into_the_package_with_its_licence(folder):
    package = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    for path in (folder / "roads.json", folder / "LICENCE.txt", STATIC / "twisty.js"):
        inside = PurePosixPath(path.relative_to(STATIC.parent).as_posix())
        assert any(len(inside.parts) == len(PurePosixPath(g).parts) and inside.match(g)
                   for g in package["mapcreator.service"]), inside
    notice = (folder / "LICENCE.txt").read_text(encoding="utf-8")
    assert "OpenStreetMap contributors" in notice and "opendatacommons.org/licenses/odbl/1-0" in notice
