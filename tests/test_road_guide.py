"""What the on-screen app shows (`core.road_guide`, `app/MapCreatorRoads`): the file a track carries, OSM's speed cameras
from the index, the zip the site serves, and the app's own Lua, run on a car driven along a road."""

import dataclasses
import importlib.util
import json
import math
import types
import zipfile
from pathlib import Path

import lupa.luajit21 as lupa
import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config
from mapcreator.core import road_guide as rg
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import features, index
from mapcreator.providers.osm import speed_cameras as osm
from mapcreator.regions import TASMANIA, australia

ROOT = Path(__file__).resolve().parents[1]
E0, N0 = 500_000.0, 5_800_000.0

S = np.arange(0.0, 2001.0, 1.0)
XY = np.column_stack([S, np.zeros(len(S))])  # east

HILL = {"name": "Hill Road", "ref": "B64"}
MAIN = {"name": "Main Street"}


def runs(*parts):
    """The route's ways and which each station is on, from (tags, from) of each."""
    starts = [m for _, m in parts]
    return [{"tags": tags} for tags, _ in parts], np.searchsorted(starts, S, side="right") - 1


# ---- the file ----

def test_a_road_keeps_its_name_through_a_roundabout_and_over_a_crossing():
    ways = runs((HILL, 0), ({"junction": "roundabout"}, 300), (HILL, 340), (MAIN, 600), ({"name": "Cross Street"}, 900), (MAIN, 920),
                ({}, 1200), ({"name": "Long Lane;Old Lane", "ref": "tourist drive"}, 1500))
    assert rg.roads(*ways, S) == [[0.0, "Hill Road", "B64"], [600.0, "Main Street", ""], [1200.0, "", ""], [1500.0, "Long Lane", ""]]


def test_a_short_nameless_start_is_the_road_it_leads_to():
    assert rg.roads(*runs(({}, 0), (MAIN, 60)), S) == [[0.0, "Main Street", ""]]
    assert rg.roads(*runs(({}, 0)), S) == [[0.0, "", ""]]


def test_limits_are_given_each_way_and_nought_where_they_arent_known():
    forward, back = np.full(len(S), 60.0), np.full(len(S), 60.0)
    forward[500:], back[800:], back[:100] = 80, 80, np.nan
    assert rg.limits(forward, back, S) == [[0.0, 60, 0], [100.0, 60, 60], [500.0, 80, 60], [800.0, 80, 80]]


def test_school_zones_have_their_limit_and_hours():
    zone = {**MAIN, "maxspeed:conditional": "40 @ (Mo-Fr 08:00-09:30,14:30-16:00; PH off; SH off)"}
    assert rg.schools(*runs((MAIN, 0), (zone, 400), (MAIN, 700)), S) == [[400.0, 699.0, 40, "8-9:30 AM, 2:30-4 PM"]]


def camera(x, y, road_m=0.0, *roads, limit=None):
    return rg.Camera((x, y), limit, road_m, tuple(roads))


HILL_ROAD, OTHER = ("Hill Road", "B64"), ("Other Street", "")


@pytest.mark.parametrize("found, there", [
    (camera(500, 0, 0.0, HILL_ROAD), True),
    (camera(500, 15.4, 15.4, HILL_ROAD), True),  # beside six lanes
    (camera(500, 25, 25.0, HILL_ROAD), False),
    (camera(500, 12, 0.0, OTHER), False),  # on the street it crosses
    (camera(500, 12, 0.0, OTHER, HILL_ROAD), True),  # where the two meet
    (camera(500, 15, 5.0, HILL_ROAD), True),  # beside its other carriageway
    (camera(500, 15, 5.0, ("", "")), False),
])
def test_a_camera_counts_on_its_own_road_and_not_on_the_one_that_crosses_it(found, there):
    assert rg.cameras([found], *runs((HILL, 0)), XY, S) == ([[500.0, 0]] if there else [])


def test_a_nameless_road_goes_by_its_number():
    m1 = runs(({"ref": "M1"}, 0))
    assert rg.cameras([camera(500, 15, 5.0, ("", "M1"))], *m1, XY, S) == [[500.0, 0]]
    assert rg.cameras([camera(500, 15, 5.0, ("Hill Road", "M1"))], *m1, XY, S) == []


def test_the_cameras_of_one_intersection_are_one_with_the_limit_any_has():
    found = [camera(830, 5, 5.0), camera(800, -5, 5.0, limit=60), camera(815, 8, 8.0), camera(1200, 0, limit=100)]
    assert rg.cameras(found, *runs((HILL, 0)), XY, S) == [[815.0, 60], [1200.0, 100]]


def test_the_line_stays_on_the_road_with_few_points():
    turn = np.column_stack([400 * np.sin(S / 400), 5 * np.sin(S / 90), -400 * np.cos(S / 400)])
    got = np.array(rg.line(turn, S))
    assert len(got) < len(S) / 10 and np.diff(got[:, 3]).max() <= rg.LONGEST_M
    assert got[0, 3] == 0 and got[-1, 3] == S[-1]
    at = np.column_stack([np.interp(S, got[:, 3], got[:, k]) for k in range(3)])
    assert np.linalg.norm(at - turn, axis=1).max() < rg.STRAY_M + 0.1


def plan(**kw):
    return {"credits": ["Roads: © OpenStreetMap contributors"], "roads": [[0.0, "Hill Road", "B64"], [600.0, "Main Street", ""]],
            "limits": [[0.0, 80, 80], [600.0, 60, 0]], "schools": [[1400.0, 1500.0, 40, "8-9:30 AM"]], "cameras": [[1000.04, 0]], **kw}


def guide(closed=False, **kw):
    """The file for a road east, as the game has it (x east, z south)."""
    points = np.column_stack([S, np.full(len(S), 10.0), np.zeros(len(S))])
    return rg.document(plan(**kw), points, S, closed=closed, finish={1: 1750.0, -1: 250.0})


def test_the_file_has_its_licence_and_credits_and_reads_back(tmp_path):
    rg.write(tmp_path / rg.FILE, guide())
    doc = json.loads((tmp_path / rg.FILE).read_text(encoding="utf-8"))
    assert doc["version"] == rg.FORMAT_VERSION and doc["license"] == "ODbL-1.0" and "©" in doc["credits"][0]
    assert doc["finish_m"] == {"forward": 1750.0, "back": 250.0} and doc["length_m"] == 2000.0
    assert doc["cameras"] == [[1000.0, 0]] and not doc["closed"]


# ---- the cameras, from the index ----

def _extract(path):
    to_lonlat = Transformer.from_crs(28355, LONLAT_CRS, always_xy=True)
    nodes, ways = [], []

    def node(x, y, **tags):
        lon, lat = to_lonlat.transform(E0 + x, N0 + y)
        nodes.append(f'<node id="{len(nodes) + 1}" lon="{lon:.7f}" lat="{lat:.7f}">'
                     + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</node>")
        return len(nodes)

    def way(points, **tags):
        refs = [node(x, y) for x, y in points]
        ways.append(f'<way id="{len(ways) + 1}">' + "".join(f'<nd ref="{r}"/>' for r in refs)
                    + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")

    way([(-10, 0), (2010, 0)], highway="primary", name="Hill Road", ref="B64")
    way([(600, -200), (600, 200)], highway="secondary", name="Other Street")
    camera_ = {"highway": "speed_camera"}
    node(300, 6, maxspeed="80", **camera_)
    node(601, 14, maxspeed="60", **camera_)  # on Other Street, past the corner
    node(900, -8, maxspeed="50 mph", **camera_)
    node(1200, 4, disused="yes", **camera_)
    node(1500, 60, **camera_)
    path.write_text('<osm version="0.6">' + "".join(nodes + ways) + "</osm>", encoding="utf-8")
    return path


ROUTE = shapely.LineString([(E0, N0), (E0 + 2000, N0)])


def test_the_cameras_beside_the_route_come_with_the_roads_theyre_on(tmp_path):
    out = tmp_path / "i.sqlite"
    assert index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")["speed_camera"] == 5
    settings = dataclasses.replace(config.load(), osm_index=str(out))
    found = australia(55).speed_cameras(ROUTE, settings)
    assert [(round(c.xy[0] - E0), c.limit, c.roads) for c in found] == [
        (300, 80, (HILL_ROAD,)), (601, 60, (OTHER,)), (900, None, (HILL_ROAD,))]
    assert [round(c.road_m) for c in found] == [6, 1, 8]

    c = {"xy": XY + (E0, N0), "s": S, "run": np.zeros(len(S), int)}
    limits = np.full(len(S), 80.0)
    got = mesh_stage._road_guide(australia(55), settings, c, [{"tags": HILL}], limits, limits, [])
    assert got["cameras"] == [[pytest.approx(300, abs=0.1), 80], [pytest.approx(900, abs=0.1), 0]]
    assert got["roads"] == [[0.0, "Hill Road", "B64"]] and any("Speed cameras" in line for line in got["credits"])


def test_without_an_index_or_with_an_older_one_there_are_no_cameras(tmp_path, monkeypatch):
    out = tmp_path / "i.sqlite"
    with monkeypatch.context() as m:
        m.setattr(features, "KINDS", {k: v for k, v in features.KINDS.items() if k != "speed_camera"})
        index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    for region in (TASMANIA, australia(56)):
        for where in ("", str(out), str(tmp_path / "none.sqlite")):
            assert region.speed_cameras(ROUTE, dataclasses.replace(config.load(), osm_index=where)) == []


@pytest.mark.parametrize("tag, want", [("60", 60), ("60 km/h", 60), ("40;60", None), ("50 mph", None), ("signals", None), (None, None),
                                       ("999", None)])
def test_a_camera_s_limit_is_read_only_in_kmh(tag, want):
    assert osm.limit(tag) == want


# ---- the zip the site serves ----

def test_the_zip_on_the_site_is_the_app_as_it_is_here():
    """Changed the app? Run `python scripts/pack_app.py` and commit the zip."""
    spec = importlib.util.spec_from_file_location("pack_app", ROOT / "scripts" / "pack_app.py")
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    with zipfile.ZipFile(pack.OUT) as z:
        held = {n: z.read(n) for n in z.namelist()}
    assert held == pack.files()
    folder = "apps/lua/MapCreatorRoads/"
    assert {n.removeprefix(folder) for n in held} == {"manifest.ini", "MapCreatorRoads.lua", "icon.png"}
    assert "ICON = icon.png" in held[folder + "manifest.ini"].decode()


def test_the_page_links_the_app():
    static = ROOT / "src" / "mapcreator" / "service" / "static"
    for page in ("index.html", "about.html"):
        assert 'href="vendor/roads-app/MapCreatorRoads.zip"' in (static / page).read_text(encoding="utf-8")


# ---- the app ----

class App:
    """The app's Lua, with the game's calls stood in for: `words` is what its window said on the last frame."""

    def __init__(self, doc=None, size=(420, 110), **settings):
        lua = self.lua = lupa.LuaRuntime()
        g, table = lua.globals(), lua.table_from
        self.car, self.words, self.flashes, self.settings = None, [], 0, settings
        self.sim = types.SimpleNamespace(focusedCar=0)

        def to_lua(v):
            if isinstance(v, dict):
                return table({k: to_lua(x) for k, x in v.items()})
            return table([to_lua(x) for x in v]) if isinstance(v, (list, tuple)) else v

        def storage(defaults):
            for k, v in settings.items():
                defaults[k] = v
            self.stored = defaults
            return defaults

        def rect(a, b, color, *_):
            self.flashes += (a.x, a.y, color.r, color.g, color.b) == (0, 0, 1, 1, 1)

        def said(words, size_, h, v, box, wrap, color):
            assert size_ > 0 and box.x > 0 and box.y > 0
            self.words.append(words)

        g.vec2 = lambda x, y: types.SimpleNamespace(x=x, y=y)
        g.rgbm = lambda r, g_, b, m: types.SimpleNamespace(r=r, g=g_, b=b, mult=m)
        text = None if doc is None else json.dumps(doc)
        g.io = table({"load": lambda path, *_: text if path == "tracks/this/road_guide.json" else None})
        g.JSON = table({"parse": lambda t: to_lua(json.loads(t))})
        g.ac = table({"FolderID": table({"ContentTracks": 1}), "getFolder": lambda i: "tracks", "getTrackID": lambda: "this",
                      "storage": storage, "getSim": lambda: self.sim, "getCar": lambda i: self.car})
        g.ui = table({"windowSize": lambda: g.vec2(*size), "Alignment": table({"Start": 0, "Center": 1, "End": 2}),
                      "drawRectFilled": rect, "drawCircleFilled": lambda *a: None, "setCursor": lambda p: None,
                      "dwriteTextAligned": said, "pushDWriteFont": lambda n: None, "popDWriteFont": lambda: None,
                      "checkbox": lambda label, on: label == self.click})
        g.script = table({})
        lua.execute((ROOT / "app" / "MapCreatorRoads" / "MapCreatorRoads.lua").read_text(encoding="utf-8"))
        self.script = g.script

    def at(self, x, kmh=50.0, way=1, z=2.0, y=10.0, dt=0.05):
        xyz = types.SimpleNamespace
        self.car = xyz(position=xyz(x=x, y=y, z=z), look=xyz(x=float(way), y=0.0, z=0.0), speedKmh=kmh)
        self.words, self.flashes = [], 0
        self.script.windowMain(dt)
        return self.words

    def drive(self, a, b, kmh, dt=0.05, **kw):
        """Every different thing it said on the way, and whether it flashed."""
        way, said, flashed, x = (1 if b > a else -1), [], 0, a
        while (b - x) * way > 0:
            words = self.at(x, kmh, way, dt=dt, **kw)
            flashed += self.flashes
            if not said or said[-1] != words:
                said.append(words)
            x += way * kmh / 3.6 * dt
        return said, flashed


def test_the_app_says_which_road_its_limit_and_how_far_is_left():
    app = App(guide())
    assert app.at(50) == ["80", "Hill Road", "B64", "1.7 km to the finish"]
    assert app.at(700) == ["60", "Main Street", "1.1 km to the finish"]
    assert app.at(1700) == ["60", "Main Street", "50 m to the finish"]
    assert app.at(1900) == ["60", "Main Street"]


def test_the_other_way_it_has_that_way_s_limit_and_finish():
    app = App(guide())
    assert app.at(1950, way=-1) == ["Main Street", "1.7 km to the finish"]
    assert app.at(400, way=-1) == ["80", "Hill Road", "B64", "150 m to the finish"]


@pytest.mark.parametrize("way", [1, -1])
def test_it_warns_before_a_camera_and_catches_only_a_car_over_the_limit(way):
    doc = guide(limits=[[0.0, 60, 60]])
    ends = (400, 1600) if way > 0 else (1600, 400)
    slow, flashed = App(doc).drive(*ends, 62.0)
    said = [w[-1] for w in slow]
    assert flashed == 0 and not any("zone" in w for w in said if "Camera" in w)
    warned = [w for w in said if w.startswith("Speed camera in")]
    assert warned[0] == "Speed camera in 200 m" and warned[-1] == "Speed camera in 10 m"
    fast, flashed = App(doc).drive(*ends, 95.0)
    said = [w[-1] for w in fast]
    assert said.count("Camera: 95 in a 60 zone") == 1 and 0 < flashed < 10
    assert next(w for w in said if w.startswith("Speed camera in")) == "Speed camera in 300 m"


def test_a_camera_s_own_limit_stands_in_where_the_road_s_isn_t_known():
    unknown = {"limits": [[0.0, 0, 0]]}
    assert App(guide(cameras=[[1000.0, 50]], **unknown)).drive(900, 1100, 70.0)[1] > 0
    assert App(guide(cameras=[[1000.0, 0]], **unknown)).drive(900, 1100, 170.0)[1] == 0


def test_school_zones_are_named_with_their_hours():
    assert App(guide()).at(1450)[-1] == "School zone: 40 at 8-9:30 AM"
    assert App(guide(), schools=False).at(1450)[-1] == "300 m to the finish"


def test_each_thing_it_shows_can_be_switched_off():
    app = App(guide(), cameras=False, left=False, number=False)
    said, flashed = app.drive(100, 1100, 120.0)
    assert said == [["80", "Hill Road"], ["60", "Main Street"]] and flashed == 0
    assert App(guide(), flash=False).drive(900, 1100, 120.0)[1] == 0
    app = App(guide())
    app.click = "Speed cameras"
    app.script.windowSettings(0.05)
    assert app.stored["cameras"] is False and app.stored["flash"] is True


def test_a_car_that_s_put_somewhere_else_is_found_again_and_passes_no_camera_on_the_way():
    app = App(guide())
    app.at(100, 200.0)
    assert app.at(1900, 200.0) == ["60", "Main Street"] and app.flashes == 0
    assert app.at(1900, 0.0, z=300.0, dt=0.3) == ["Off the road"]
    assert app.at(1900, 0.0, y=60.0, dt=0.3) == ["Off the road"]  # on a road high above
    assert app.at(100, 0.0, dt=0.3)[1] == "Hill Road"


def test_a_car_that_spins_keeps_its_way_until_it_faces_back():
    app = App(guide())
    app.at(1700)
    app.car.look = types.SimpleNamespace(x=-0.3, y=0.0, z=0.95)
    app.words = []
    app.script.windowMain(0.05)
    assert app.words[-1] == "50 m to the finish"


def ring():
    """A circuit of 2 km, driven anticlockwise as the stations run."""
    r, a = 1000 / math.pi, S / 1000 * math.pi
    points = np.column_stack([r * np.cos(a), np.full(len(S), 10.0), -r * np.sin(a)])
    return rg.document(plan(cameras=[[50.0, 60]], limits=[[0.0, 60, 60]], schools=[]), points, S, closed=True,
                       finish={1: 1500.0, -1: 1500.0}), points


def test_on_a_circuit_the_lap_and_the_cameras_go_on_past_the_seam():
    doc, points = ring()
    app = App(doc)

    def put(m, way, kmh=60.0):
        p, q = points[int(m)], points[(int(m) + 1) % 2000]
        n = np.hypot(*(q - p)[[0, 2]])
        v = types.SimpleNamespace
        app.car = v(position=v(x=p[0], y=p[1], z=p[2]), look=v(x=way * (q - p)[0] / n, y=0.0, z=way * (q - p)[2] / n), speedKmh=kmh)
        app.words, app.flashes = [], 0
        app.script.windowMain(0.05)
        return app.words[-1]

    assert put(1600, 1) == "1.9 km left in the lap" and put(1400, 1) == "100 m left in the lap"
    assert put(1600, -1) == "100 m left in the lap" and put(1900, -1) == "400 m left in the lap"
    assert put(1950, 1) == "Speed camera in 100 m"
    assert [put(m % 2000, 1, 90.0) for m in range(1990, 2060, 5)][-1] == "Camera: 90 in a 60 zone"


def test_a_track_without_the_file_says_so():
    assert App().at(0) == ["This track has no road names"]
    assert App({**guide(), "version": 2}).at(0) == ["This track has no road names"]


def test_the_window_can_be_any_size():
    for size in ((210, 55), (900, 110), (420, 400)):
        assert App(guide(), size).at(100)[1] == "Hill Road"
