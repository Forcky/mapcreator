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
