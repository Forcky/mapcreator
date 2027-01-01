"""The map page's search box: the files of names (scripts/make_place_names.py) and what finds things in them (names.js)."""

import bisect
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath

import numpy as np
import pytest
import shapely

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src/mapcreator/service/static"
NAMES = STATIC / "vendor/osm-names"

_spec = importlib.util.spec_from_file_location("make_place_names", ROOT / "scripts" / "make_place_names.py")
make_place_names = importlib.util.module_from_spec(_spec)
sys.modules["make_place_names"] = make_place_names  # its dataclasses look themselves up there
_spec.loader.exec_module(make_place_names)

M = 1 / 111_195  # a metre north, in degrees


def way(name, x0, y0, x1, y1, cls="residential"):
    return name, cls, np.array([(x0, y0), (x1, y1)], float)


@pytest.fixture(scope="module")
def files():
    """Two suburbs side by side in Victoria, Eastham and Westham (each 0.1 degrees wide), and a third far up north."""
    box = shapely.box
    return make_place_names.make(make_place_names.Extract(
        roads=[
            # One street in two pieces, 100 m apart, and another street of that name in the next suburb.
            way("George Street", 145.02, -37.05, 145.03, -37.05), way("George Street", 145.0311, -37.05, 145.04, -37.05),
            way("George Street", 145.16, -37.05, 145.165, -37.05),
            # A highway that has the town's own name for 1.5 km, and keeps its number as another name there.
            way("Long Highway", 145.005, -37.02, 145.06, -37.02, "trunk"),
            way("Main Street", 145.06, -37.02, 145.077, -37.02, "trunk"),
            way("Long Highway", 145.077, -37.02, 145.19, -37.02, "trunk"),
            way("Old Creek Road", 145.05, -37.08, 145.05, -37.09), way("O'Connell Close", 145.05, -37.07, 145.051, -37.07),
            way("St Émile Track", 150.5, -20.5, 150.52, -20.5, "track"),
            way("Nowhere Road", 160.0, -30.0, 160.1, -30.0),
        ],
        places=[("town", "Eastham", 145.15, -37.05), ("city", "Bigton", 145.3, -37.05),
                ("locality", "The Gorge", 145.05, -37.09), ("town", "Overseas", 160.0, -30.0)],
        suburbs=[("Westham", box(145.0, -37.1, 145.1, -37.0), "suburb"), ("Eastham", box(145.1, -37.1, 145.2, -37.0), "town"),
                 ("Farnorth", box(150, -21, 151, -20), "")],
        states=[("VIC", box(140, -39, 149.9, -34)), ("QLD", box(149.95, -29, 154, -10))]))


def test_where_suburbs_have_no_boundary_a_road_is_in_the_nearest():
    """New Zealand's: the land is shared out among the suburbs, towns and hamlets, and Australia's keep their own."""
    land = shapely.box(170.0, -44.0, 171.0, -43.0)
    places = [("city", "Bigton", 170.5, -43.5), ("suburb", "Ōtepoti West", 170.3, -43.5), ("hamlet", "Eastbury", 170.7, -43.5),
              ("locality", "The Saddle", 170.5, -43.4), ("suburb", "", 170.1, -43.1)]
    cells = make_place_names.shares(places, [land])
    assert sorted((name, kind) for name, _, kind in cells) == [("Eastbury", "hamlet"), ("Ōtepoti West", "suburb")]
    assert sum(shape.area for _, shape, _ in cells) == pytest.approx(land.area)
    assert make_place_names.shares(places[:2], [land]) == []
    nz = make_place_names.Extract([way("Pass Road", 170.45, -43.5, 170.55, -43.5, "primary")], places[:4], cells, [("NZ", land)])
    vic = shapely.box(145.0, -37.1, 145.1, -37.0)
    au = make_place_names.Extract([way("Pass Road", 145.02, -37.05, 145.03, -37.05)], [], [("Westham", vic, "suburb")],
                                  [("VIC", vic)])
    files = make_place_names.make(make_place_names.together([au, nz]))
    label = [s[0] for s in json.loads(files["index.json"])["suburbs"]]
    (name, *roads), = rows(files, "roads")
    assert name == "Pass Road"
    assert sorted(sorted(label[i] for i in r[3:]) for r in roads) == [["Eastbury NZ", "Ōtepoti West NZ"], ["Westham VIC"]]
    assert make_place_names._state({"ISO3166-2": "NZ-OTA"}) == "NZ" and make_place_names._state({"ISO3166-2": "AU-TAS"}) == "TAS"


def test_a_long_coast_is_cut_up_and_nothing_of_it_is_lost():
    """Britain's has a million corners, and each suburb on it needs only those near it."""
    turn = np.linspace(0, 2 * np.pi, 20_001)[:-1]
    island = shapely.Polygon(np.column_stack([np.cos(turn), np.sin(turn)]) * (1 + 0.05 * np.sin(400 * turn))[:, None] + [-3, 54])
    pieces = make_place_names._small(island)
    assert len(pieces) > 5 and max(shapely.get_num_coordinates(p) for p in pieces) <= 2000
    assert sum(p.area for p in pieces) == pytest.approx(island.area)
    places = [("village", f"V{i}", -3 + 0.8 * np.cos(i), 54 + 0.8 * np.sin(i)) for i in range(6)]
    cells = make_place_names.shares(places, [island])
    assert len(cells) == 6 and sum(shape.area for _, shape, _ in cells) == pytest.approx(island.area)
    assert make_place_names.states_at([("Fife", island), ("Kent", shapely.box(0, 51, 1, 52))],
                                      shapely.points([(-3, 54), (0.5, 51.5), (9, 9)])) == ["Fife", "Kent", ""]


def test_points_are_looked_up_a_part_at_a_time(monkeypatch):
    whole = make_place_names.make(british())
    monkeypatch.setattr(make_place_names, "AT_ONCE", 7)
    assert make_place_names.make(british()) == whole


def british():
    """Two Hopes, one of them in Derbyshire beside Bamford, and a road from there to Bamford."""
    derby, flint = shapely.box(-2.0, 53.0, -1.0, 54.0), shapely.box(-3.5, 53.0, -2.5, 54.0)
    places = [("village", "Hope", -1.75, 53.35), ("village", "Bamford", -1.70, 53.35), ("village", "Hope", -3.05, 53.12),
              ("town", "Mold", -3.14, 53.17)]
    return make_place_names.Extract(
        [way("Edge Road", -1.74, 53.35, -1.71, 53.35, "tertiary"), way("Hill Lane", -3.05, 53.12, -3.045, 53.12)],
        places, make_place_names.shares(places, [derby, flint]), [("Derbyshire", derby), ("Clwyd", flint)])


def test_britain_s_places_are_told_apart_by_their_county(tmp_path):
    files = make_place_names.make(british())
    assert [s[0] for s in json.loads(files["index.json"])["suburbs"]] == [
        "Bamford, Derbyshire", "Hope, Clwyd", "Hope, Derbyshire", "Mold, Clwyd"]
    assert make_place_names.label("Carlton", "VIC") == "Carlton VIC" and make_place_names.label("Orewa", "") == "Orewa"
    for states, want in (({"VIC", "NSW"}, "Australia"), ({"VIC", "NZ"}, "Australia and New Zealand"), ({"Kent"}, "Britain"),
                         ({"Kent", "NZ", "TAS"}, "Australia, New Zealand and Britain")):
        assert make_place_names.countries(states) == want


def test_britain_s_counties_are_the_ones_people_know():
    def council(name, gss, level="6"):
        return {"boundary": "administrative", "admin_level": level, "name": name, "ref:gss": gss}

    kinds = {"Derbyshire": {"boundary": "ceremonial", "name": "Derbyshire"}, "Derby": council("City of Derby", "E06000015"),
             "Norfolk": council("Norfolk", "E10000020"), "Powys": council("Powys", "W06000023"),
             "Leicester": council("Leicester City", "E06000016"), "Highland": council("Highland", "S12000017"),
             "Greater Manchester": council("Greater Manchester", "E11000001", "5")}
    assert {make_place_names._county(t)[1] for t in kinds.values()} == set(kinds)
    assert [make_place_names._county(t)[0] for t in kinds.values()] == ["ceremonial", "E", "E", "W", "E", "S", "E"]
    for other in (council("Tasmania", ""), council("Trafford", "E08000009", "8"), {"boundary": "place", "name": "Hope"}):
        assert make_place_names._county(other)[0] == ""
    box = shapely.box
    areas = [("ceremonial", "Derbyshire", box(0, 0, 4, 4)), ("E", "Derby", box(1, 1, 2, 2)), ("E", "Norfolk", box(5, 0, 8, 4)),
             ("W", "Powys", box(-4, 0, 0, 4)), ("ceremonial", "Old Powys", box(-3, 1, -1, 3))]
    assert [name for name, _ in make_place_names.counties(areas)] == ["Powys", "Derbyshire", "Norfolk"]


def test_other_countries_places_are_told_apart_by_their_region():
    def area(level, name, **tags):
        return {"boundary": "administrative", "admin_level": level, "name": name} | {
            k.replace("_", "-").replace("ISO", "ISO3166-"): v for k, v in tags.items()}

    region = make_place_names._region
    assert region(area("4", "Uri", ISO2="CH-UR")) == ("region CH", "Uri")
    assert region(area("5", "Επαρχία Πάφου", ISO2="CY-05") | {"name:en": "Paphos District"}) == ("region CY", "Paphos")
    assert region(area("6", "Canton Echternach", ISO2="LU-EC")) == ("region LU", "Echternach")
    assert region(area("2", "Liechtenstein", ISO1="LI")) == ("region LI", "Liechtenstein")
    for other in (area("2", "Schweiz", ISO1="CH"), area("6", "Trento", ISO2="IT-TN"), area("8", "Bern", ISO2="CH-BE"),
                  area("4", "Tasmania", ISO2="AU-TAS"), area("4", "Uri"),
                  {"boundary": "administrative", "name": "Uri"}):
        assert region(other) == ("", "")
    square = shapely.box(8, 46, 9, 47)
    assert make_place_names.counties([("region CH", "Uri", square)]) == [("Uri", square)]
    assert make_place_names.countries({"Uri", "Paphos"}, ["Switzerland", "Cyprus"]) == "Cyprus and Switzerland"


def test_other_countries_road_numbers():
    for number in ("B 500", "D 902", "US 129", "F617", "S-10", "B500a"):
        assert re.fullmatch(make_place_names.NUMBER_ABROAD, number)
    for number in ("63", "Autobahn 8", "B 500 Süd"):
        assert not re.fullmatch(make_place_names.NUMBER_ABROAD, number)


def test_a_british_main_road_s_number():
    for number, is_one in (("A57", True), ("B6105", True), ("M6", True), ("A1(M)", True), ("C12", False), ("A57 East", False)):
        assert bool(re.fullmatch(make_place_names.NUMBER, number)) is is_one
    assert make_place_names.words("A1(M)") and make_place_names.words("A57") == ["a57"]


def test_the_page_looks_in_the_part_of_the_world_on_the_map(files, tmp_path):
    for folder, made in (("osm-names", files), ("osm-names-gb", make_place_names.make(british()))):
        (tmp_path / folder).mkdir()
        for name, text in made.items():
            (tmp_path / folder / name).write_text(text, encoding="utf-8")
    script = """
const fs = require("fs");
const [names, folder] = process.argv.slice(1);
const asked = new Set();
globalThis.fetch = async (url) => {
  asked.add(url.split("/")[1]);
  const text = fs.readFileSync(`${folder}/${url.split("/").slice(1).join("/")}`, "utf8");
  return { ok: true, json: async () => JSON.parse(text) };
};
const places = require(names);
const [victoria, derbyshire] = [[144, -38, 146, -36], [-2, 53, -1, 54]];
(async () => {
  const out = [];
  const look = async (text, view) => {
    asked.clear();
    const { rows } = await places.search(text, null, view);
    out.push([rows.map((r) => `${r.name}: ${r.where}`), [...asked].sort()]);
  };
  await look("hope", derbyshire); // the service doesn't build there
  places.offer([victoria, derbyshire]);
  await look("edge road", derbyshire);
  await look("hope", derbyshire);
  await look("hill lane clwyd", victoria); // nothing there, so further off
  await look("hope derbyshire", null);
  await look("westham", victoria);
  console.log(JSON.stringify(out));
})();"""
    if shutil.which("node") is None:
        pytest.skip("node isn't installed")
    done = subprocess.run(["node", "-e", script, str(STATIC / "names.js"), str(tmp_path)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    shut, road, both, far, one, home = json.loads(done.stdout)
    assert shut == [[], ["osm-names"]]
    assert road == [["Edge Road: Hope, Bamford, Derbyshire"], ["osm-names-gb"]]
    assert sorted(both[0]) == ["Hope: Village near Mold, Clwyd", "Hope: Village near Mold, Derbyshire"]
    assert far[0] == ["Hill Lane: Hope, Clwyd"]
    assert one[0] == ["Hope: Village near Mold, Derbyshire"]
    assert home[0] == ["Westham: Suburb near Eastham, VIC"]


def test_a_country_whose_names_the_service_keeps_itself(tmp_path):
    """Germany's, which the page looks in only where the service says it has them (`MAPCREATOR_NAMES_DIR`). Its umlauts can be
    typed as they are, left out, or with an e."""
    bavaria = shapely.box(11.0, 48.0, 12.0, 49.0)
    places = [("village", "Aying", 11.78, 47.97), ("town", "Dachau", 11.43, 48.26), ("village", "Höhenkirchen", 11.7, 48.02)]
    files = make_place_names.make(make_place_names.Extract(
        [way("Münchner Straße", 11.69, 48.02, 11.71, 48.02, "secondary")], places,
        make_place_names.shares(places, [bavaria]), [("Bavaria", bavaria)], ["Germany"]))
    (tmp_path / "osm-names-de").mkdir()
    for name, text in files.items():
        (tmp_path / "osm-names-de" / name).write_text(text, encoding="utf-8")
    script = """
const fs = require("fs");
const [names, folder] = process.argv.slice(1);
globalThis.fetch = async (url) => {
  const text = url.startsWith("names/") && fs.readFileSync(`${folder}/${url.slice("names/".length)}`, "utf8");
  return { ok: Boolean(text), json: async () => JSON.parse(text) };
};
const places = require(names);
const germany = [5.9, 47.3, 15.0, 55.1];
(async () => {
  places.offer([[144, -38, 146, -36], germany], []);
  const out = [[places.lacks(germany), places.lacks([144, -38, 145, -37]), places.lacks(null)]];
  places.offer([[144, -38, 146, -36], germany], ["osm-names-de"]);
  out.push([places.lacks(germany), false, false]);
  for (const text of ["Münchner Straße", "munchner strasse", "muenchner str", "hohenkirchen", "hoehenkirchen bavaria"]) {
    out.push((await places.search(text, null, germany)).rows.map((r) => `${r.name}: ${r.where}`));
  }
  console.log(JSON.stringify(out));
})();"""
    if shutil.which("node") is None:
        pytest.skip("node isn't installed")
    done = subprocess.run(["node", "-e", script, str(STATIC / "names.js"), str(tmp_path)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    without, having, *found = json.loads(done.stdout)
    assert without == [True, False, False] and having == [False, False, False]
    assert found[:3] == [["Münchner Straße: Höhenkirchen, Bavaria"]] * 3
    assert found[3:] == [["Höhenkirchen: Village near Dachau, Bavaria"]] * 2


def rows(files, part):
    return [row for name, text in files.items() if name[0].isdigit() for row in json.loads(text)[part]]


def test_pieces_of_a_road_are_one_and_roads_of_one_name_are_told_apart(files):
    index = json.loads(files["index.json"])
    label = [s[0] for s in index["suburbs"]]
    assert label == ["Eastham VIC", "Farnorth QLD", "Westham VIC"]
    roads = {row[0]: row[1:] for row in rows(files, "roads")}
    west, east = sorted(roads["George Street"])
    assert [label[i] for i in west[3:]] == ["Westham VIC"] and [label[i] for i in east[3:]] == ["Eastham VIC"]
    assert 145.028e4 < west[0] < 145.032e4 and west[1] == -370500  # the middle of both its pieces
    # The highway is one road across the town's main street, and runs from one suburb to the other.
    assert len(roads["Long Highway"]) == 1
    lon, _, reach, *through = roads["Long Highway"][0]
    assert 75 < reach < 95 and {label[i] for i in through} == {"Westham VIC", "Eastham VIC"}
    assert "Nowhere Road" not in roads  # in no suburb of ours
    # Eastham and Westham are within 60 km of Bigton, Farnorth isn't.
    assert [s[1:] for s in index["suburbs"]] == [[0], [], [0]] and index["cities"] == ["Bigton"]


def test_places_say_what_they_are_near_and_a_suburb_without_a_point_is_there_too(files):
    kinds = list(make_place_names.PLACES)
    places = {row[0]: (kinds[row[1]], *row[5:]) for row in rows(files, "places")}
    assert places == {"Eastham": ("town", "VIC", ""), "Bigton": ("city", "VIC", ""), "Westham": ("suburb", "VIC", "Eastham"),
                      "The Gorge": ("locality", "VIC", "Eastham"), "Farnorth": ("hamlet", "QLD", "")}


def test_a_road_is_found_by_its_rarest_words():
    import collections
    many = collections.Counter({"George Street": 340, "King Street": 300, "Old Creek Road": 1, "Ox Lane": 1,
                                **{f"Old {c}{d}x Road": 1 for c in "abcdefghijklmnopqrst" for d in "abcdefghijklmnopqrstuvw"}})
    keys = make_place_names.road_keys(many)
    assert keys["George Street"] == ["george"] and keys["Old Creek Road"] == ["creek"] and keys["Ox Lane"] == ["lane"]


NAMES_ABROAD = {
    "Møllehusene": ["mollehusene"], "Vesterfælledvej": ["vesterfaelledvej"], "Kaiserstraße": ["kaiserstrasse"],
    "Route du Crève-Cœur": ["route", "du", "creve", "coeur"], "Ulica Łódzka": ["ulica", "lodzka"],
    "Λεωφόρος Καρύων": ["λεωφοροσ", "καρυων"], "ΟΔΟΣ 1ης Απριλίου": ["οδοσ", "1ησ", "απριλιου"]}


def test_letters_other_than_english_ones():
    for name, want in NAMES_ABROAD.items():
        assert make_place_names.words(name) == want


def test_the_page_splits_names_the_same_way():
    if shutil.which("node") is None:
        pytest.skip("node isn't installed")
    names = [*NAMES_ABROAD, "O’Connell Close", "St Émile Track", "A1(M)", "İstanbul Yolu"]
    script = "const [f, ...names] = process.argv.slice(1); console.log(JSON.stringify(names.map(require(f).words)))"
    done = subprocess.run(["node", "-e", script, str(STATIC / "names.js"), *names], capture_output=True, text=True,
                          encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [make_place_names.words(n) for n in names]


def test_a_greek_road_is_found_by_its_english_name_too():
    names = make_place_names.all_names
    assert names({"name": "Σωτήρας", "name:en": "Sotiras"}) == ["Σωτήρας", "Sotiras"]
    assert names({"name": "Black Spur", "alt_name": "Maroondah Highway;Black Spur", "name:en": "Another"}) == [
        "Black Spur", "Maroondah Highway"]


def search(folder, *queries):
    """What names.js finds, its files read from `folder`."""
    if shutil.which("node") is None:
        pytest.skip("node isn't installed")
    script = """
const fs = require("fs");
const [names, folder, ...queries] = process.argv.slice(1);
globalThis.fetch = async (url) => {
  const text = fs.readFileSync(`${folder}/${url.split("/").pop()}`, "utf8");
  return { ok: true, json: async () => JSON.parse(text) };
};
const places = require(names);
(async () => {
  const out = [];
  for (const q of queries) {
    const { rows, more } = await places.search(q);
    out.push({ rows: rows.slice(0, 40).map((r) => [r.name, r.where]), n: rows.length, more });
  }
  console.log(JSON.stringify(out));
})();"""
    done = subprocess.run(["node", "-e", script, str(STATIC / "names.js"), str(folder), *queries],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_page_finds_them(files, tmp_path):
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    asked = {
        "george st westham": [["George Street", "Westham VIC"]],
        "Westham George": [["George Street", "Westham VIC"]],
        "george bigton": [["George Street", "Westham VIC"], ["George Street", "Eastham VIC"]],  # by the city nearby
        "long hwy": [["Long Highway", "Westham to Eastham VIC"]],
        "oconnell": [["O'Connell Close", "Westham VIC"]], "O’Connell Cl": [["O'Connell Close", "Westham VIC"]],
        "saint emile": [["St Émile Track", "Farnorth QLD"]], "emile queensland": [["St Émile Track", "Farnorth QLD"]],
        "gorge": [["The Gorge", "Place near Eastham, VIC"]],
        # The town itself, not every road in it.
        "eastham": [["Eastham", "Town, VIC"]], "westham": [["Westham", "Suburb near Eastham, VIC"]],
        "creek road": [["Old Creek Road", "Westham VIC"]], "george nowhere": [], "": [], "!": [],
    }
    for (text, want), got in zip(asked.items(), search(tmp_path, *asked), strict=True):
        assert sorted(got["rows"]) == sorted(want), text


# ----- the files in the repository -----

@pytest.fixture(scope="module")
def index():
    return json.loads((NAMES / "index.json").read_text(encoding="utf-8"))


def test_the_files_are_whole_and_small_enough_for_a_phone(index):
    first = index["first"]
    assert first == sorted(set(first)) and all(re.fullmatch(r"[a-z0-9]+", w) for w in first)
    assert {p.name for p in NAMES.iterdir()} == {f"{i:03}.json" for i in range(len(first))} | {"index.json", "LICENCE.txt"}
    assert (NAMES / "index.json").stat().st_size < 400_000
    roads = new_zealand = 0
    for i, word in enumerate(first):
        path = NAMES / f"{i:03}.json"
        assert path.stat().st_size < 150_000, path.name
        data = json.loads(path.read_text(encoding="utf-8"))
        for name, *found in data["roads"]:
            roads += len(found)
            # Something in the name belongs in this file, or nobody would find it.
            assert any(bisect.bisect_right(first, w) - 1 == i for w in make_place_names.words(name)), (path.name, name)
            for lon, lat, reach, *suburbs in found:
                x, y = lon / 1e4, lat / 1e4
                assert 112 < x < 155 and -45 < y < -9 or 166 < x < 179 and -48 < y < -34, name  # Australia, New Zealand
                assert reach > 0, name
                new_zealand += x > 160
                assert suburbs and max(suburbs) < len(index["suburbs"]), name
        assert all(0 <= p[1] < len(make_place_names.PLACES) and len(p) == 7 for p in data["places"])
    assert roads > 400_000
    assert new_zealand > 60_000


def test_britain_s_files_are_whole():
    folder = STATIC / "vendor/osm-names-gb"
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    first, roads = index["first"], 0
    assert first == sorted(set(first)) and all(re.fullmatch(r"[a-z0-9]+", w) for w in first)
    assert {p.name for p in folder.iterdir()} == {f"{i:03}.json" for i in range(len(first))} | {"index.json", "LICENCE.txt"}
    assert (folder / "index.json").stat().st_size < 1_400_000  # 270 KB compressed
    assert "Britain" in (folder / "LICENCE.txt").read_text(encoding="utf-8")
    for i in range(len(first)):
        path = folder / f"{i:03}.json"
        assert path.stat().st_size < 220_000, path.name
        data = json.loads(path.read_text(encoding="utf-8"))
        for name, *found in data["roads"]:
            roads += len(found)
            for lon, lat, reach, *suburbs in found:
                assert -8.7 < lon / 1e4 < 1.8 and 49.8 < lat / 1e4 < 60.9 and reach > 0, name
                assert suburbs and max(suburbs) < len(index["suburbs"]), name
    assert roads > 800_000


def test_the_files_go_into_the_package_with_their_licence():
    package = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    globs = package["mapcreator.service"]
    for path in (NAMES / "index.json", NAMES / "LICENCE.txt", STATIC / "names.js"):
        inside = PurePosixPath(path.relative_to(STATIC.parent).as_posix())
        assert any(len(inside.parts) == len(PurePosixPath(g).parts) and inside.match(g) for g in globs), inside
    notice = (NAMES / "LICENCE.txt").read_text(encoding="utf-8")
    assert "OpenStreetMap contributors" in notice and "opendatacommons.org/licenses/odbl/1-0" in notice


def test_roads_people_look_for_are_found():
    asked = {
        "great ocean road": ["Great Ocean Road", "Torquay to Allansford VIC"],
        "black spur": ["Black Spur", "Healesville to Narbethong VIC"],  # the Maroondah Highway's other name
        "mt baw baw tourist": ["Mount Baw Baw Tourist Road", "Powelltown to Baw Baw Village VIC"],
        "george street launceston": ["George Street", "Launceston TAS"], "burke rd camberwell": None,
        "sydney": ["Sydney", "City, NSW"],
    }
    results = dict(zip(asked, search(NAMES, *asked), strict=True))
    for text, want in asked.items():
        assert results[text]["rows"], text
        if want:
            assert results[text]["rows"][0] == want, text
    assert results["burke rd camberwell"]["rows"][0][0] == "Burke Road"


def test_a_road_s_number_is_found_with_a_space_in_it():
    british = STATIC / "vendor/osm-names-gb"
    spaced, plain = search(british, "A 57 Sheffield", "a57 sheffield")
    assert plain["rows"] and spaced["rows"] == plain["rows"]
    apart, = search(NAMES, "D 189 Track")  # a name that's written in two pieces
    assert apart["rows"][0][0] == "D 189 Track"
