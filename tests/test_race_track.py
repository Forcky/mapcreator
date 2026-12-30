"""Race tracks through the pipeline: found, routed on, started at their real line, and built as no country road is."""

import dataclasses
import json
import sqlite3
import types
from contextlib import closing

import numpy as np
import pytest
import shapely
from PIL import Image
from scipy.spatial import cKDTree
from test_circuit import E0, EMPTY, N0, STAGES, Crowns, Ground, at, layout_model, osm, ring

from mapcreator import config, regions
from mapcreator.core import ai_line, layout, mesh, package, race, racing_line
from mapcreator.core import section as section_core
from mapcreator.core.scene import Dummy, Material, Mesh
from mapcreator.job import Job, Waypoint
from mapcreator.pipeline import mesh_stage, profile_stage, race_track, section_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers import venues
from mapcreator.providers.osm import graph, index, overpass
from mapcreator.providers.osm import roads as osm_roads
from mapcreator.providers.venues import catalogue
from mapcreator.service import api, routing
from mapcreator.service.settings import ServiceSettings

RACEWAY = {"highway": "raceway", "name": "Test Raceway", "oneway": "yes", "access": "private", "surface": "asphalt"}
PIT = {"highway": "raceway", "name": "Pit Lane"}
LOOP = ring()  # 600 x 420 m half axes, anticlockwise from its east end


def tracks():
    """The circuit (way 1), its pit lane (2), a link across it (3) and a paddock road (4)."""
    inside = [LOOP[2], LOOP[2] * 0.93, LOOP[5] * 0.93, LOOP[5]]
    return osm((LOOP, RACEWAY), (inside, PIT), ([LOOP[20], LOOP[22] * 0.9, LOOP[24]], {"highway": "raceway"}),
               ([LOOP[2] * 0.93, LOOP[2] * 0.8], {"highway": "service"}))


# -- the map data ------------------------------------------------------------------------------------------------------

def test_a_raceway_is_routed_on_whoever_may_enter_it_but_not_a_horse_track():
    assert graph.refusal(RACEWAY) is None and overpass.route_way(RACEWAY)
    assert graph.refusal(RACEWAY | {"sport": "motor;karting"}) is None
    assert graph.refusal(RACEWAY | {"sport": "horse_racing"}) == "not_cars"
    assert "horse_racing" in graph.refusal_message(0, RACEWAY | {"sport": "horse_racing"}, "not_cars")


@pytest.mark.parametrize("tags, pit", [
    (PIT, True), ({"highway": "service", "name": "Pits"}, True), ({"highway": "raceway", "raceway": "pit_lane"}, True),
    (RACEWAY | {"name": "Boxengasse"}, True), (RACEWAY | {"name": "Boxenstraße"}, True),
    (RACEWAY | {"name": "Voie des stands"}, True), (RACEWAY | {"name": "Boxer-Kurve"}, False),
    (RACEWAY, False), ({"highway": "raceway", "name": "Pitt Park"}, False),
    ({"highway": "residential", "name": "Pit Lane"}, False)])
def test_a_pit_lane_is_known_by_its_name_or_tags(tags, pit):
    assert graph.is_pit_lane(tags) is pit
    assert (graph._factor(tags) == graph.PIT_LANE_FACTOR) is pit


def way_xml(i, nodes, tags):
    return (f'<way id="{i}">' + "".join(f'<nd ref="{n}"/>' for n in nodes)
            + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")


BOX = (147.29, -42.81, 147.32, -42.79)


@pytest.fixture(scope="module")
def raceway_index(tmp_path_factory):
    """A raceway with a tyre wall, a gravel trap and a shed beside it, and the same wall 5 km away."""
    places = {1: (147.300, -42.800), 2: (147.302, -42.800), 3: (147.302, -42.799), 4: (147.301, -42.7985),
              5: (147.3015, -42.7985), 6: (147.3015, -42.7983), 7: (147.360, -42.800), 8: (147.361, -42.800),
              9: (147.361, -42.799)}
    text = '<?xml version="1.0"?><osm version="0.6">' + "".join(
        f'<node id="{i}" lat="{y}" lon="{x}"/>' for i, (x, y) in places.items())
    text += way_xml(10, [1, 2, 3, 1], RACEWAY) + way_xml(11, [4, 5], {"barrier": "tyres", "operator": "x"})
    text += way_xml(12, [4, 5, 6, 4], {"natural": "sand"})
    text += way_xml(13, [4, 5, 6, 4], {"building": "shed", "name": "Flag Point 3", "addr:street": "x"})
    text += way_xml(14, [7, 8], {"barrier": "tyres"}) + way_xml(15, [4, 5], {"natural": "tree_row"})
    text += way_xml(16, [4, 5, 6, 4], {"building:part": "yes", "building:levels": "2"})
    text += way_xml(17, [7, 8, 9, 7], {"building": "yes", "name": "Far Away"}) + "</osm>"
    src = tmp_path_factory.mktemp("raceway") / "x.osm"
    src.write_text(text, encoding="utf-8")
    counts = index.build_index(src, src.with_suffix(".sqlite"), reader="xml")
    assert (counts["raceways"], counts["venue_ways"], counts["buildings"], counts["skipped"]) == (1, 3, 2, 0)
    return src


def test_the_index_keeps_raceways_and_only_what_stands_beside_one(raceway_index):
    path = raceway_index.with_suffix(".sqlite")
    found, _ = index.tracks(path, BOX)
    assert [(e["id"], e["tags"]) for e in found["elements"] if e["type"] == "way"] == [(10, RACEWAY)]
    beside = index.venue(path, BOX)
    assert [r["id"] for r in beside] == [11, 12, 13, 16]
    assert beside[2]["tags"] == {"building": "shed", "name": "Flag Point 3"}
    assert "Far Away" not in str(index.buildings(path, (147.35, -42.81, 147.37, -42.79), 28355))
    assert beside[3]["tags"] == {"building:part": "yes", "building:levels": "2"}
    assert beside[0]["tags"] == {"barrier": "tyres"} and beside[0]["lonlat"][0] == [147.301, -42.7985]


def test_the_index_read_with_osmium_is_the_same(raceway_index):
    pytest.importorskip("osmium")
    out = raceway_index.with_name("osmium.sqlite")
    index.build_index(raceway_index, out, reader="osmium")

    def rows(p):
        with closing(sqlite3.connect(p)) as con:
            return con.execute("SELECT id, kind, tags_json, coords, node_ids FROM ways ORDER BY id").fetchall()

    assert rows(out) == rows(raceway_index.with_suffix(".sqlite"))


def test_the_index_keeps_what_stands_beside_a_circuit_on_public_roads(raceway_index, tmp_path, monkeypatch):
    src = tmp_path / "road.osm"
    src.write_text(raceway_index.read_text(encoding="utf-8").replace('v="raceway"', 'v="tertiary"'), encoding="utf-8")
    index.build_index(src, tmp_path / "off.sqlite", reader="xml")
    assert [r["id"] for r in index.venue(tmp_path / "off.sqlite", BOX)] == [13]  # any building is kept
    monkeypatch.setattr(index, "ROAD_CIRCUITS", {10: frozenset({10})})
    index.build_index(src, tmp_path / "on.sqlite", reader="xml")
    assert [r["id"] for r in index.venue(tmp_path / "on.sqlite", BOX)] == [11, 12, 13, 16]


def test_an_index_from_before_raceways_still_serves_its_tracks(raceway_index, tmp_path):
    old = tmp_path / "old.sqlite"
    old.write_bytes(raceway_index.with_suffix(".sqlite").read_bytes())
    with closing(sqlite3.connect(old)) as con:
        con.executescript("DELETE FROM ways WHERE kind IN ('raceway', 'venue'); DROP TABLE raceway_rtree; "
                          "DROP TABLE venue_rtree;")
    assert index.tracks(old, BOX)[0]["elements"] == []
    with pytest.raises(index.IndexUnavailable, match="rebuild"):
        index.venue(old, BOX)


def test_overpass_gives_what_the_index_does(raceway_index):
    data = {"elements": [{"type": "node", "id": i, "lon": x, "lat": y} for i, x, y in
                         [(4, 147.301, -42.7985), (5, 147.3015, -42.7985), (6, 147.3015, -42.7983)]]
            + [{"type": "way", "id": 13, "nodes": [4, 5, 6, 4],
                "tags": {"building": "shed", "name": "Flag Point 3", "addr:street": "x"}},
               {"type": "way", "id": 16, "nodes": [4, 5, 6, 4], "tags": {"building:part": "yes", "building:levels": "2"}},
               {"type": "way", "id": 12, "nodes": [4, 5, 6, 4], "tags": {"natural": "sand"}},
               {"type": "way", "id": 11, "nodes": [4, 5], "tags": {"barrier": "tyres", "operator": "x"}}]}
    assert index.as_venue(data) == index.venue(raceway_index.with_suffix(".sqlite"), BOX)
    query = overpass.venue_query_for_bbox(-42.81, 147.29, -42.79, 147.32)
    assert "tyres" in query and '["building"](-42.81' in query


# -- the facts ---------------------------------------------------------------------------------------------------------

def test_every_fact_says_where_it_came_from():
    import importlib
    import pkgutil

    found = [m.name for m in pkgutil.iter_modules(venues.__path__) if m.name[1:].isdigit()]  # not the catalogue
    assert {"w139014945", "w141008363"} <= set(found)
    for name in found:
        for key, fact in importlib.import_module(f"{venues.__name__}.{name}").FACTS.items():
            for f in fact if isinstance(fact, list) else [fact]:
                assert {"source", "licence", "estimated"} <= set(f), f"{name} {key}"


def test_facts_come_in_metres_and_are_credited():
    to_xy = regions.region_for(147.29, -42.74).to_xy()
    facts = venues.load(139014945, to_xy)
    a, b = np.array(facts["start_line"]["xy"])
    assert np.hypot(*(a - b)) == pytest.approx(10.1, abs=0.3)
    assert venues.attributions(facts) == [venues.THELIST_PHOTOS]
    assert venues.load(1, to_xy) == {} and venues.attributions({}) == []


def test_where_cars_keep_right_a_tracks_facts_are_told_in_the_mirror():
    """The start line's first end is the driver's left, which says which way the track is raced: read in a mirror as it
    stands, every such track would run backwards."""
    from pyproj import Transformer

    from mapcreator.core import keep_right
    from mapcreator.regions.austria import AUSTRIA

    plain, mirror = Transformer.from_crs(4326, 32633, always_xy=True), AUSTRIA.to_xy()
    assert keep_right.is_plan(mirror.target_crs) and not keep_right.is_plan(plain.target_crs)
    here, there = (np.array(venues.load(822592404, to_xy)["start_line"]["xy"]) for to_xy in (plain, mirror))
    assert there[::-1] * [-1, 1] == pytest.approx(here, abs=0.01)  # the Red Bull Ring's: the other end first
    facts = {"start_line": {"line": [[1, 2], [3, 4]]}, "car_grid": {"pole": "left"}, "width": {"value_m": 12},
             "motorcycle_grid": {"offsets_m": [[-3.0, 0.0, 3.5]]}}
    turned = venues._mirrored(facts)
    assert turned["start_line"]["line"] == [[3, 4], [1, 2]] and turned["car_grid"]["pole"] == "right"
    assert turned["motorcycle_grid"]["offsets_m"] == [[3.0, 0.0, -3.5]] and turned["width"] == facts["width"]
    assert facts["car_grid"]["pole"] == "left"


def test_a_paddock_isnt_a_pond():
    """The satellite's land cover takes dark asphalt for water: at Arctic Circle Raceway the paddock was a pond."""
    place = race.Venue(1, "Made up", ways=[{"id": 2, "role": "pit_lane", "tags": {}, "xy": [[0, 0], [300, 0]], "meets": []}],
                       buildings=[{"id": 5, "tags": {}, "xy": [[600, 0], [650, 0], [650, 9], [600, 0]]},
                                  {"id": 6, "tags": {}, "xy": [[2000, 0], [2050, 0], [2050, 9], [2000, 0]]}],
                       facts={"pit_buildings": [{"way": 5, "kind": "garages"}]})
    pits = race_track.pits(place)
    x, y = np.array([100.0, 700.0, 100.0, 2000.0]), np.array([-120.0, 60.0, 400.0, 0.0])
    seen = mesh_stage._not_pitches(lambda x, y: np.ones(len(x), dtype=bool), None, pits)
    assert seen(x, y).tolist() == [False, False, True, True]
    assert race_track.pits(race.Venue(1, "No pits")) is None


def test_symmons_plains_starts_outside_the_control_tower():
    to_xy = regions.region_for(147.25, -41.6575).to_xy()
    facts = venues.load(141008363, to_xy)
    left, right = np.array(facts["start_line"]["xy"])
    assert np.hypot(*(left - right)) == pytest.approx(10.0, abs=0.1)
    # Raced to the south, with the tower on the driver's right, square to the line.
    tower = np.array(to_xy.transform(147.2496066, -41.6576043))
    assert left[0] > right[0] > tower[0]
    across, to_tower = (left - right) / 10.0, tower - right
    assert abs(to_tower[0] * across[1] - to_tower[1] * across[0]) < 1.0


def test_a_venue_can_hold_the_ai_back_in_a_bend_the_way_it_is_driven():
    lap, r = 1000.0, 1000.0 / (2 * np.pi)
    at = np.arange(0.0, lap, 5.0)
    extra = np.zeros((len(at), ai_line.EXTRA_FIELDS))
    extra[:, 4], extra[:, 12] = r, 5.0
    # The line starts 100 m past the road's own first station.
    line = ai_line.AiLine(pos=np.zeros((len(at), 3)), length=at, extra=extra, station=at + 100.0)
    d = np.arange(0.0, lap)
    road = types.SimpleNamespace(d=d, length=lap, e=r * np.cos(d / r), n=r * np.sin(d / r))

    def point(d):
        return [r * np.cos(d / r), r * np.sin(d / r)]

    (hint,) = ai_line.placed_hints(line, road, [(point(300), point(420), 0.88)])
    assert (hint.start, hint.end, hint.pace) == (pytest.approx(200, abs=1), pytest.approx(320, abs=1), 0.88)
    (over,) = ai_line.placed_hints(line, road, [(point(60), point(150), 0.88)])  # across the line's own start
    assert (over.start, over.end) == (pytest.approx(960, abs=1), pytest.approx(1050, abs=1))
    assert ai_line.placed_hints(line, road, [(point(420), point(300), 0.88)]) == []  # driven the other way
    assert ai_line.placed_hints(line, road, [([5000, 0], point(300), 0.88)]) == []  # another layout's bend


# -- the road's own rules ----------------------------------------------------------------------------------------------

def test_a_race_track_s_surfaces_are_written_only_where_it_has_them():
    assert "KERB" not in package.surfaces_ini() and package.surfaces_ini(race=()) == package.surfaces_ini()
    text = package.surfaces_ini(race={"PITLANE", "KERB"})
    assert text.index("KEY=KERB") < text.index("KEY=PITLANE") and "KEY=SAND" not in text
    assert text.count("IS_PITLANE=1") == 1


def test_a_line_that_kinks_at_new_bounds_is_solved_again_from_the_centreline(monkeypatch):
    """Baskerville's forward line had a 2.5 m radius where the room for a slide out of a bend stopped."""
    d = np.arange(0.0, 601.0)
    k = np.where((d > 200) & (d < 260), 1 / 30, 0) - np.where((d > 300) & (d < 360), 1 / 30, 0)
    h = np.cumsum(k)
    e, n = np.cumsum(np.cos(h)), np.cumsum(np.sin(h))
    half = np.full(len(d), 5.0)

    def solve(**kw):
        return racing_line.offsets(d, e, n, h, k, half, half, hold_until=60.0, hold_from=540.0, **kw)

    cold = solve()
    bad = dataclasses.replace(cold, n=np.where(np.arange(len(cold.n)) == 140, 3.0, -3.0))
    real = racing_line._newton
    monkeypatch.setattr(racing_line, "_newton", lambda p, lo, hi, x, far=False: (
        (x, 1) if np.abs(np.diff(x)).max() > 2 else real(p, lo, hi, x, far)))  # stuck in the kink it's given
    assert solve(start=bad).n == pytest.approx(cold.n)


# -- the whole build ---------------------------------------------------------------------------------------------------

FACT = {"source": "made up", "licence": "none", "estimated": False}
START_AT = 15  # the loop's node the start line is painted at


def facts(way, to_xy=None):
    a, b = LOOP[START_AT] * 1.01, LOOP[START_AT] * 0.99
    return {"width": {"value_m": 11.0, **FACT},
            "start_line": {"xy": [[E0 + a[0], N0 + a[1]], [E0 + b[0], N0 + b[1]]], **FACT},
            "car_grid": {"rows": 5, "row_pitch_m": 12.0, "column_gap_m": 5.0, "front_behind_line_m": 1.0,
                         "pole": "left", **FACT}}


SEEN = {}


def _plan(venue, ctx):
    SEEN["plan"] = (venue, ctx)
    return [{"at_m": round(ctx.start_m, 2)}]


def _slab(name, ctx, d):
    e, n = np.array([ctx.beside(d + a, b) for a, b in ((0, 0), (2, 0), (2, 1), (0, 1))]).T
    pos = ctx.frame.to_ac(e, n, ctx.ground(e, n) + 0.02)
    return Mesh(name, "race_test", pos.astype("f4"), np.tile([0, 1, 0], (4, 1)).astype("f4"), np.zeros((4, 2), "f4"),
                np.array([[0, 1, 2], [0, 2, 3]], "u2"))


def _build(records, ctx):
    return race.Built([_slab("RACETEST_0", ctx, records[0]["at_m"])], {"race_test": Material("race_test", "race_test")},
                      {"race_test": Image.new("RGB", (64, 64), (200, 30, 30))},
                      zones=shapely.Point(ctx.beside(records[0]["at_m"], 0)).buffer(2))


def _layout(ctx, lay):
    SEEN[lay.key] = ctx
    return race.Built([_slab("RACELAYOUT_0", ctx, 100.0)])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The loop as a race track, built from its points to its checked track, with one made-up item."""
    real = regions.job_region
    off = {f: None for f in ("buildings", "building_records", "power", "parcels", "kerb_lines", "street_trees",
                             "kerb_use", "speed_limits", "structures", "vegetation")}

    def region(waypoints):
        return dataclasses.replace(real(waypoints), elevation=lambda s: Ground(), canopy=lambda s: Crowns(), **off)

    item = types.SimpleNamespace(plan=_plan, build=_build, layout=_layout)
    lon, lat = regions.region_for(147.25, -42.81).to_lonlat().transform(E0 + LOOP[30, 0] - 20, N0 + LOOP[30, 1])
    wall = {"id": 90, "tags": {"barrier": "tyres"}, "lonlat": [[lon, lat], [lon, lat + 0.0005]]}
    with pytest.MonkeyPatch.context() as m:
        for stage in STAGES:
            if hasattr(stage, "job_region"):
                m.setattr(stage, "job_region", region)
        for name in ("for_bbox", "railways_and_paths_for_bbox", "road_nodes_for_bbox", "track_nodes_for_bbox"):
            m.setattr(osm_roads, name, lambda *a, **k: EMPTY)
        m.setattr(osm_roads, "service_ways_for_bbox", lambda *a, **k: tracks())
        m.setattr(osm_roads, "tracks_for_bbox", lambda *a, **k: (tracks(), True))
        m.setattr(osm_roads, "venue_for_bbox", lambda *a, **k: [wall])
        m.setattr(mesh_stage, "_water_bodies", lambda *a, **k: [], raising=False)
        m.setattr(venues, "load", facts)
        m.setattr(race, "items", lambda: iter([("extras", item)]))
        work = WorkDir(tmp_path_factory.mktemp("race"))
        points = [at(*(LOOP[i] * 1.001)) for i in (0, 15, 30, 45, 0)]
        job = Job(track_id="loop", waypoints=points, circuit=True)
        settings = dataclasses.replace(config.load(), meta_canopy=False)
        results = {stage.__name__.rpartition(".")[2]: stage.run(job, settings, work) for stage in STAGES}
    return work, results


def test_a_raceway_builds_and_passes_the_track_s_own_checks(built):
    _, results = built
    assert results["validate_stage"]["ok"], results["validate_stage"]
    assert results["mesh_stage"]["furniture"] == results["mesh_stage"]["guard_rails"] == {"skipped": "race track"}


def test_the_route_stage_writes_what_stands_round_the_track(built):
    work, _ = built
    place = race_track.venue(work)
    assert place.raceway == 1 and place.name == "Test Raceway"
    assert {w["id"]: w["role"] for w in place.ways} == {1: "circuit", 2: "pit_lane", 3: "link", 4: "service"}
    assert len(place.role("link")[0]["meets"]) == 2 and place.role("service")[0]["meets"] == []
    assert [b["id"] for b in place.barriers] == [90] and place.facts["paths_over"] == []
    assert place.paths == []  # none mapped there


def test_the_track_starts_at_its_painted_line_both_ways(built):
    work, _ = built
    line = np.array(facts(1)["start_line"]["xy"]).mean(axis=0)
    c = np.load(work.root / profile_stage.STAGE / "centreline.npz")
    want = mesh_stage.frame_for(c["xy"], c["z"]).to_ac(line[:1], line[1:], np.zeros(1))[0, [0, 2]]
    for key in ("forward", "reverse"):
        model = layout_model(work.root / track_stage.STAGE / "loop", key)
        dummies = {n["name"]: n["matrix"][3, [0, 2]] for n in model["nodes"] if n["class"] == 1 and "matrix" in n}
        gate = (dummies["AC_TIME_0_L"] + dummies["AC_TIME_0_R"]) / 2
        assert np.hypot(*(gate - want)) < 3.0
        starts = np.array([dummies[f"AC_START_{i}"] for i in range(10)])
        assert "AC_START_10" not in dummies
        away = np.hypot(*(starts - gate).T)
        assert away[0] < away[2] < away[8] and away[2] - away[0] == pytest.approx(12.0, abs=0.6)


def test_the_road_has_the_venue_s_width(built):
    work, _ = built
    sec = np.load(work.root / section_stage.STAGE / "section.npz")
    assert np.allclose(sec["half_left"] + sec["half_right"], 11.0)


def test_an_item_sees_the_track_and_goes_into_it(built):
    work, _ = built
    venue, ctx = SEEN["plan"]
    assert venue.raceway == 1 and ctx.start_m == pytest.approx(layout.GATE_FROM_END_M, abs=1.5)
    assert ctx.tarmac.area == pytest.approx(11.0 * ctx.length, rel=0.01)
    doc = json.loads((work.root / mesh_stage.STAGE / race_track.RECORDS).read_text())
    assert doc["records"]["extras"] == [{"at_m": round(ctx.start_m, 2)}] and "extras" in doc["zones"]
    for key in ("forward", "reverse"):
        lay = SEEN[key]
        assert len(lay.grid) == 10 and isinstance(lay.line, ai_line.AiLine) and lay.zones["extras"].area > 10
        names = {n["name"] for n in layout_model(work.root / track_stage.STAGE / "loop", key)["nodes"]}
        assert {"RACETEST_0", "RACELAYOUT_0"} <= names


def test_an_item_s_data_files_are_added_once_each():
    files = {}
    race_track.add_data(files, {"cameras.ini": "a"}, "cameras")
    assert files == {"cameras.ini": "a"}
    for name in ("cameras.ini", "surfaces.ini", "../cameras_1.ini", "a/b.ini", "cameras.txt"):
        with pytest.raises(ValueError):
            race_track.add_data(files, {name: "b"}, "other")


def test_with_too_few_boxes_the_grid_is_cut_to_match():
    def dummy(name):
        return types.SimpleNamespace(name=name)

    whole = [dummy(f"AC_{k}_{i}") for k in ("START", "PIT") for i in range(4)] + [dummy("AC_TIME_0_L")]
    out = [d.name for d in race_track.with_dummies(whole, [dummy("AC_PIT_0"), dummy("AC_PIT_1")])]
    assert out == ["AC_START_0", "AC_START_1", "AC_TIME_0_L", "AC_PIT_0", "AC_PIT_1"]
    assert race_track.with_dummies(whole, []) is whole


def test_boxes_beside_the_road_make_up_for_a_short_pit_lane(monkeypatch):
    def dummy(name, x, z):
        return Dummy(name, [x, 0.0, z], [1.0, 0.0, 0.0])

    grid = [dummy(f"AC_START_{k}", -10.0 * k, 0.0) for k in range(6)]
    beside = [dummy(f"AC_PIT_{k}", x, z) for k, (x, z) in enumerate([
        (-200.0, 20.0),  # 5 m from the lane's own box
        (-300.0, 28.0),  # on the lane
        (-350.0, 8.0), (-370.0, 8.0), (-30.0, 0.5), (-400.0, 8.0)])]  # the fifth is on the grid
    lane = types.SimpleNamespace(pos=np.column_stack([np.arange(-500.0, 0.0), np.zeros(500), np.full(500, 30.0)]))
    own = [dummy("AC_PIT_0", -200.0, 25.0)]
    # Only four were found beside the road, so the grid had been cut to four.
    out = race_track.with_dummies(grid[:4] + beside, own, grid, lane)
    pits = {d.name: d.position for d in out if d.name.startswith("AC_PIT_")}
    assert pits == {"AC_PIT_0": own[0].position, "AC_PIT_1": beside[2].position, "AC_PIT_2": beside[3].position,
                    "AC_PIT_3": beside[5].position}
    assert [d.name for d in out if d.name.startswith("AC_START_")] == [f"AC_START_{k}" for k in range(4)]
    # As many as the grid has spots, and no more.
    assert sum(d.name.startswith("AC_PIT_") for d in race_track.with_dummies(grid[:2] + beside, own, grid[:2], lane)) == 2
    # An AI car sent to the pits would never find a box that isn't in the lane: such a layout has no line through it.
    lines = {"pit_lane.ai": lane, "other.ai": lane}
    assert list(race_track.ai_lines(lines, own, out)) == ["other.ai"]
    assert list(race_track.ai_lines(lines, [], grid + beside)) == ["other.ai"]
    # A lane with room enough keeps every car in it.
    monkeypatch.setattr(race_track, "LANE_CARS", 1)
    out = race_track.with_dummies(grid[:4] + beside, own, grid, lane)
    assert [d.name for d in out] == ["AC_START_0", "AC_PIT_0"]
    assert list(race_track.ai_lines(lines, own, out)) == ["pit_lane.ai", "other.ai"]


def test_a_grid_ends_where_its_cars_would_stand_across_the_lap_or_by_a_rail():
    """Whilton Mill's and Cadwell Park's Club Circuit's, which had as few cars as boxes until December 2026."""
    x = np.concatenate([np.full(60, 100.0), np.arange(100.0, 200.0)])  # north for 60 m, then east to the line
    z = np.concatenate([np.arange(60.0, 0.0, -1.0), np.zeros(100)])
    line = ai_line.AiLine(np.column_stack([x, 0 * x, z]), np.arange(160.0), np.zeros((160, 18)))
    grid = [Dummy(f"AC_START_{k}", [190.0 - 16 * k, 0.0, 1.0], [1.0, 0.0, 0.0]) for k in range(5)]
    grid += [Dummy("AC_START_5", [101.0, 0.0, 30.0], [1.0, 0.0, 0.0]), Dummy("AC_START_6", [150.0, 0.0, 0.0], [1.0, 0, 0])]
    assert race_track.standing(grid, line, None) == grid[:5]
    rail = cKDTree([[190.0 - 16 * 3, 3.5]])
    assert race_track.standing(grid, line, rail) == grid[:3]


def test_a_full_pit_lane_fills_the_grid_however_few_boxes_were_found_beside_the_road():
    """Martinsville, December 2026: 26 boxes, and a grid cut to the 14 beside its banked half mile."""
    def dummy(name):
        return types.SimpleNamespace(name=name)

    grid = [dummy(f"AC_START_{k}") for k in range(6)]
    own = [dummy(f"AC_PIT_{k}") for k in range(6)]
    out = race_track.with_dummies([*grid[:2], dummy("AC_PIT_0"), dummy("AC_PIT_1")], own, grid)
    assert [d.name for d in out] == [d.name for d in grid + own]


def test_the_edge_line_stops_where_the_facts_say():
    s = np.arange(0.0, 101.0)
    xy = np.column_stack([s, 0 * s])
    place = race.Venue(1, None, facts={"edge_gaps": [{"xy": [[30, 5], [20, 5]]}, {"xy": [[60, -5], [70, -5]]}]})
    gaps = race_track.edge_gaps(place, s, xy, 0 * s)
    assert np.flatnonzero(gaps["L"]).tolist() == list(range(20, 31))
    assert np.flatnonzero(gaps["R"]).tolist() == list(range(60, 71))
    assert race_track.edge_gaps(race.Venue(1, None), s, xy, 0 * s) is None


def test_a_road_that_only_touches_a_raceway_is_no_race_track():
    ways = [{"id": 1, "tags": {"highway": "residential"}}, {"id": 2, "tags": RACEWAY}]
    xy = np.array([[0.0, 0], [100, 0], [140, 0]])
    route = types.SimpleNamespace(xy=xy, seg_way=np.array([0, 1]), ways=ways)
    assert race_track.circuit_way(route) is None
    route.seg_way = np.array([1, 0])
    assert race_track.circuit_way(route) == 2


def test_a_circuit_that_shares_a_straight_with_one_on_public_roads_is_itself(monkeypatch):
    """Le Mans: the Bugatti circuit shares its pits and the first corners with the 24 Hours' lap."""
    monkeypatch.setattr(venues, "ROAD_CIRCUITS", {9: frozenset({1, 2, 9})})
    ways = [{"id": i, "tags": RACEWAY} for i in (1, 2, 3, 4)]
    xy = np.array([[0.0, 0], [90, 0], [180, 0], [280, 0], [330, 0]])
    route = types.SimpleNamespace(xy=xy, seg_way=np.array([0, 1, 2, 3]), ways=ways)
    assert race_track.circuit_way(route) == 3
    route.seg_way = np.array([0, 1, 0, 1])
    assert race_track.circuit_way(route) == 9


def test_a_raceway_s_width_is_a_circuit_s():
    assert section_core.width_from_tags(RACEWAY) == (section_core.RACEWAY_M, "class")
    assert section_core.width_from_tags(RACEWAY | {"sport": "karting", "lanes": "2"})[0] == section_core.KART_TRACK_M


def test_pit_boxes_in_a_pit_lane_need_its_own_ai_line_past_them():
    from mapcreator.core import ai_line, validate

    def line(z):
        x = np.arange(0.0, 100.0)
        extra = np.zeros((100, 18))
        extra[:, 5] = extra[:, 6] = 5.0
        return ai_line.AiLine(np.column_stack([x, 0 * x, 0 * x + z]), x, extra)

    def box(x, z):
        m = np.eye(4)
        m[3, :3] = x, 0.0, z
        return {"matrix": m}

    lane = np.array([[0, 0, 15], [100, 0, 15], [100, 0, 30], [0, 0, 30]], dtype=np.float32)
    vertices = np.zeros(4, dtype=[("pos", np.float32, 3)])
    vertices["pos"] = lane
    data = {"nodes": [{"class": 2, "name": "1PITLANE_P00", "vertices": vertices,
                       "indices": np.array([0, 1, 2, 0, 2, 3])}]}
    boxes = {"AC_PIT_0": box(30, 20), "AC_PIT_1": box(40, 20)}
    assert validate._in_pit_lane(data, boxes).all()
    more = validate._in_pit_lane(data, boxes | {"AC_PIT_2": box(50, 8)})  # the last of them on the grass
    assert more.tolist() == [True, True, False]

    def failed(lane_line, in_lane=True):
        rep = validate.Report()
        validate.pit_checks(rep, "t", boxes, line(0.0), in_lane=in_lane, lane_line=lane_line)
        return rep.failed

    assert failed(line(25.0)) == []
    assert len(failed(None)) == 1
    assert len(failed(line(60.0))) == 1
    assert any("bends towards" in f for f in failed(None, in_lane=False))  # beside the road, as before
    # One in the lane and one beside the road: each as its own kind is, and no AI car may be sent down the lane.
    mixed = np.array([True, False])
    assert ["bends towards" in f for f in failed(None, in_lane=mixed)] == [True]
    assert any("every pit box stands in the pit lane" in f for f in failed(line(25.0), in_lane=mixed))


def test_a_step_in_a_race_track_s_road_and_a_way_to_the_pits_over_the_grass_fail():
    from mapcreator.core import ai_line, validate

    def strip(name, x0, x1, z, y=0.0):
        vertices = np.zeros(4, dtype=[("pos", np.float32, 3)])
        vertices["pos"] = [[x0, y, z - 4], [x1, y, z - 4], [x1, y, z + 4], [x0, y, z + 4]]
        return {"class": 2, "name": name, "vertices": vertices, "indices": np.array([0, 1, 2, 0, 2, 3])}

    def line(z, y=0.0):
        x = np.arange(0.0, 201.0, 5.0)
        return ai_line.AiLine(np.column_stack([x, 0 * x + y, 0 * x + z]), x, np.zeros((len(x), 18)))

    def failed(*nodes):
        rep = validate.Report()
        validate.race_road_checks(rep, "t", {"nodes": list(nodes)}, line(0.0), line(20.0))
        return rep.failed

    road = [strip("1ROAD_000", 0, 200, 0)]
    lane = [strip("1PITLANE_P00", 0, 90, 20), strip("1ROAD_100", 120, 200, 20)]  # 30 m the map has no tarmac for
    assert failed(*road, *lane) == []
    assert failed(*road, *lane, strip("1ROAD_BRIDGE", 50, 60, 0, y=6.0)) == []  # over it
    step, = failed(strip("1ROAD_000", 0, 100, 0), strip("1LINK_X", 100, 200, 0, y=0.5), *lane)
    assert "step in the road" in step and "0.50 m" in step and "100 m along" in step
    grass, = failed(*road, *lane[:1], strip("1GRASS_0", 0, 200, 20))
    assert "stays on tarmac" in grass and "91 m along" in grass


def test_the_edge_line_ends_square_at_a_gap():
    from mapcreator.core import mesh, textures
    from mapcreator.core.scene import LocalFrame

    s = np.arange(0.0, 201.0)
    n = len(s)
    zero, half = np.zeros(n), np.full(n, 5.0)
    rb = mesh.build_ribbon(np.column_stack([s, zero]), zero, zero, zero, half, half, zero, zero,
                           lambda e, m: np.zeros(np.shape(e)))
    gap = {"L": (s >= 40) & (s <= 70), "R": np.zeros(n, bool)}
    road = [m for m in mesh.ribbon_meshes(rb, s, LocalFrame(0.0, 0.0, 0.0), style=np.ones(n, np.int8), unpainted=gap)
            if m.name.startswith("1ROAD")]
    line = textures.edge_line_u("road_race")
    for m in road:
        x, side = m.positions[:, 0], m.positions[:, 2]
        inside = 40 <= x.min() and x.max() <= 70
        assert inside or x.max() <= 40 or x.min() >= 70  # a chunk is all in the gap, or all out of it
        left = m.uvs[np.isclose(side, side.min()), 0]  # AC's z is south, so the left of a road going east
        assert np.all(left > line) if inside else np.allclose(left, 0.0)
        assert np.allclose(m.uvs[np.isclose(side, side.max()), 0], 1.0)
    assert any(m.positions[:, 0].min() == 40 for m in road)


def test_no_grass_grows_through_the_strips_and_patches():
    from mapcreator.core.scene import Mesh

    def one(name, material, seen=True):
        return Mesh(name, material, np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 2)), np.array([[0, 1, 2]]),
                    renderable=seen)

    meshes = [one("1KERB_001", "ripple_red_white"), one("PATCH_00", "gravel_trap"), one("1SAND_P00", "unseen", False),
              one("1PITLANE_P01", "pit_concrete"), one("1GRASS_V000L", "grass"), one("1ROAD_000", "road_race")]
    assert race_track.ground_materials(meshes) == {"ripple_red_white", "gravel_trap", "pit_concrete"}


def test_a_bridge_s_kerbs_are_kept_clear_like_the_roads_below_it():
    from mapcreator.core.scene import LocalFrame

    frame = LocalFrame(0.0, 0.0, 0.0)

    def slab(name, e0, n0, e1, n1):
        pos = frame.to_ac(np.array([e0, e1, e1, e0]), np.array([n0, n0, n1, n1]), np.zeros(4))
        return Mesh(name, "road", pos, np.tile([0.0, 1.0, 0.0], (4, 1)), np.zeros((4, 2)),
                    np.array([[0, 1, 2], [0, 2, 3]]))

    got = race_track._crossing([slab("1ROAD_000", 0, 0, 100, 5), slab("1ROAD_BK2L", 20, 5, 80, 6),
                                slab("1ROAD_X004", 45, -30, 52, 40)], frame)
    assert got.symmetric_difference(shapely.union(shapely.box(20, 5, 80, 6), shapely.box(45, -30, 52, 40))).area < 0.1
    assert race_track._crossing([slab("1ROAD_000", 0, 0, 100, 5)], frame) is None


# -- the map page's preview --------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def raceways_alone(tmp_path_factory):
    """An index of the circuit and nothing else, as the web app has."""
    data = tracks()["elements"]
    text = '<osm version="0.6">' + "".join(f'<node id="{e["id"]}" lat="{e["lat"]}" lon="{e["lon"]}"/>' for e in data
                                          if e["type"] == "node")
    text += "".join(way_xml(e["id"], e["nodes"], e["tags"]) for e in data if e["type"] == "way"
                    and e["tags"]["highway"] == "raceway") + "</osm>"
    src = tmp_path_factory.mktemp("raceways") / "raceways.osm"
    src.write_text(text, encoding="utf-8")
    index.build_index(src, src.with_suffix(".sqlite"), reader="xml")
    return src.with_suffix(".sqlite")


class Roads:
    def preview(self, waypoints, *, circuit=False):
        return "by road"


def waypoints(*places):
    return [Waypoint(**at(*p)) for p in places]


def test_a_circuit_is_previewed_all_round_by_the_build_s_own_router(raceways_alone):
    router = routing.CircuitRouter(Roads(), raceways_alone)
    lap = router.preview(waypoints(*(LOOP[i] for i in (0, 15, 30, 45, 0))), circuit=True)
    assert lap["length_m"] == pytest.approx(np.hypot(*np.diff(LOOP, axis=0).T).sum(), rel=0.01)
    assert lap["coordinates"][0] == lap["coordinates"][-1]
    assert lap["race_track"]["layouts"] == ["Main circuit", "Layout 2"]


def test_other_previews_go_by_road_and_so_do_all_without_the_index(raceways_alone, tmp_path):
    lap = waypoints(*(LOOP[i] for i in (0, 15, 30, 45, 0)))
    off = waypoints(LOOP[0], LOOP[15] * 1.1)  # one point 42 m off the circuit
    assert routing.CircuitRouter(Roads(), raceways_alone).preview(off) == "by road"
    assert routing.CircuitRouter(Roads(), tmp_path / "none.sqlite").preview(lap, circuit=True) == "by road"


def test_the_web_app_uses_the_raceway_index_it_is_given(raceways_alone):
    settings = ServiceSettings.from_env({"MAPCREATOR_RACEWAY_INDEX": str(raceways_alone)})
    assert isinstance(api._default_router(settings), routing.CircuitRouter)
    assert isinstance(api._default_router(ServiceSettings()), routing.DevRouter)


def preview(monkeypatch, raceways, points, circuit=True, roads=EMPTY, scale=1.0):
    monkeypatch.setattr(osm_roads, "for_bbox", lambda *a, **k: roads)
    monkeypatch.setattr(osm_roads, "tracks_for_bbox", lambda *a, **k: (raceways, True))
    return routing.DevRouter(config.load()).preview([Waypoint(**at(*(LOOP[i] * scale))) for i in points], circuit=circuit)


ROUND = (0, 15, 30, 45, 0)


def test_the_preview_names_a_race_track_s_layouts_as_the_build_makes_them(monkeypatch):
    found = preview(monkeypatch, tracks(), ROUND)
    assert found["race_track"] == {
        "layouts": ["Main circuit", "Layout 2"], "one_way": True,
        "message": "Test Raceway is built as a race track with 2 layouts to pick from in the game: Main circuit and "
                   "Layout 2."}


ROAD = {"highway": "tertiary", "name": "Mountain Road", "maxspeed": "60", "surface": "asphalt"}


def on_a_road(monkeypatch, line=None):
    """The loop as a public road (way 1) that's a track the rest of the time, its facts giving the start line."""
    monkeypatch.setattr(venues, "ROAD_CIRCUITS", {7: frozenset({1})})
    monkeypatch.setattr(venues, "load", lambda way, to_xy=None: {"start_line": {"xy": line}} if way == 7 and line else {})
    return osm((LOOP, ROAD), ([LOOP[3], LOOP[3] * 1.4], ROAD))


def test_a_lap_of_a_circuit_on_public_roads_is_a_race_track(monkeypatch):
    data, to_xy = on_a_road(monkeypatch), regions.region_for(147.0, -42.0).to_xy()
    x, y = np.array([E0, N0])[:, None] + LOOP[:-1:4].T
    tags = {w["id"]: w["tags"] for w in race_track.as_raceways(data, np.column_stack([x, y]), to_xy)["elements"]
            if w["type"] == "way"}
    assert tags[1] == {"highway": "raceway", "name": "Mountain Road", "surface": "asphalt"} and tags[2] == ROAD
    x[1] += 400.0  # one point somewhere else: a drive along the road, not a lap of the track
    assert race_track.as_raceways(data, np.column_stack([x, y]), to_xy) is data


def test_a_road_circuit_takes_in_its_own_raceways_and_the_pieces_no_route_is_found_on(monkeypatch):
    third = len(LOOP) // 3
    parts = [LOOP[:third + 1], LOOP[third:2 * third + 1], LOOP[2 * third:]]
    everything, to_xy = osm(*((p, ROAD) for p in parts)), regions.region_for(147.0, -42.0).to_xy()
    nodes = {e["id"]: e for e in everything["elements"] if e["type"] == "node"}
    ways = {e["id"]: e for e in everything["elements"] if e["type"] == "way"}

    def only(way, tags):
        return {"elements": [*(nodes[n] for n in dict.fromkeys(way["nodes"])), {**way, "tags": tags}]}

    a, b, c = ways.values()
    monkeypatch.setattr(venues, "ROAD_CIRCUITS", {7: frozenset(ways)})
    monkeypatch.setattr(venues, "joins", lambda way: [
        {"way": c["id"], "nodes": [(n, nodes[n]["lon"], nodes[n]["lat"]) for n in c["nodes"]]}])
    x, y = np.array([E0, N0])[:, None] + LOOP[:-1:4].T
    data, tracks_ = only(a, ROAD), only(b, RACEWAY)
    got = race_track.as_raceways(data, np.column_stack([x, y]), to_xy, tracks_)
    assert {w["id"]: w["tags"]["highway"] for w in got["elements"] if w["type"] == "way"} == {
        a["id"]: "raceway", c["id"]: "raceway"}
    assert set(c["nodes"]) <= {e["id"] for e in got["elements"] if e["type"] == "node"}
    assert race_track.as_raceways(data, np.column_stack([x, y]), to_xy) is data  # without its own raceways, no lap


def test_a_track_that_s_gone_is_made_of_its_own_pieces_and_a_lost_bridge_is_one(monkeypatch):
    half = len(LOOP) // 2
    lon, lat = regions.region_for(147.0, -42.0).to_xy().transform(*(np.array([E0, N0])[:, None] + LOOP.T),
                                                                  direction="INVERSE")
    ids = [*range(100, 99 + len(LOOP)), 100]
    nodes = list(zip(ids, lon.tolist(), lat.tolist(), strict=True))
    monkeypatch.setattr(venues, "ROAD_CIRCUITS", {7: frozenset({7, 71})})
    monkeypatch.setattr(venues, "joins", lambda way: [
        {"way": 7, "nodes": nodes[:half + 1]}, {"way": 71, "tags": {"bridge": "yes"}, "nodes": nodes[half:]}])
    x, y = np.array([E0, N0])[:, None] + LOOP[:-1:4].T
    got = race_track.as_raceways({"elements": []}, np.column_stack([x, y]), regions.region_for(147.0, -42.0).to_xy())
    tags = {w["id"]: w["tags"] for w in got["elements"] if w["type"] == "way"}
    assert tags == {7: {"highway": "raceway", "surface": "asphalt"},
                    71: {"highway": "raceway", "surface": "asphalt", "bridge": "yes"}}


def test_a_roundabout_the_lap_goes_straight_across_is_left_out(monkeypatch):
    lon, lat = regions.region_for(147.0, -42.0).to_xy().transform(E0 + LOOP[:, 0], N0 + LOOP[:, 1], direction="INVERSE")
    ids = [*range(100, 99 + len(LOOP)), 100]
    nodes = list(zip(ids, lon.tolist(), lat.tolist(), strict=True))
    monkeypatch.setattr(venues, "ROAD_CIRCUITS", {7: frozenset({7})})
    monkeypatch.setattr(venues, "_joins", lambda way: {"ways": [{"way": 7, "nodes": nodes}], "gone": [8]})
    ring = [{"type": "way", "id": w, "nodes": ids[:3], "tags": {"highway": "primary", "junction": "roundabout"}}
            for w in (7, 8, 9)]
    x, y = np.array([E0, N0])[:, None] + LOOP[:-1:4].T
    got = race_track.as_raceways({"elements": ring}, np.column_stack([x, y]), regions.region_for(147.0, -42.0).to_xy())
    ways = {w["id"]: w for w in got["elements"] if w["type"] == "way"}
    assert set(ways) == {7, 9} and ways[7]["nodes"] == ids and ways[9]["tags"]["highway"] == "primary"


def test_of_two_laps_of_one_place_the_points_mean_the_nearer(monkeypatch):
    """Adelaide's from 2027: the motorcycles' and the Supercars' differ by 20 m at three corners."""
    to_xy = regions.region_for(147.0, -42.0).to_xy()
    wide = LOOP + np.where(LOOP[:, :1] > 0, [[20.0, 0.0]], 0.0)

    def nodes(first, loop):
        lon, lat = to_xy.transform(E0 + loop[:, 0], N0 + loop[:, 1], direction="INVERSE")
        return list(zip([*range(first, first + len(loop) - 1), first], lon.tolist(), lat.tolist(), strict=True))

    joins = {7: {"ways": [{"way": 7, "nodes": nodes(100, LOOP)}]},
             8: {"ways": [{"way": 8, "nodes": nodes(500, wide)}], "gone": [3],
                 "beside": [{"way": 9, "nodes": nodes(500, wide)[:3], "tags": {"name": "Pit lane"}},
                            {"way": 4, "nodes": nodes(900, wide)[:2], "tags": {"highway": "residential"}}]}}
    monkeypatch.setattr(venues, "ROAD_CIRCUITS", {7: frozenset({7}), 8: frozenset({8})})
    monkeypatch.setattr(venues, "_joins", lambda way: joins.get(way, {}))
    streets = {"elements": [{"type": "way", "id": w, "nodes": [1, 2], "tags": {"highway": "residential"}}
                            for w in (3, 4, 5)]}
    for loop, ways in ((LOOP, {7, 3, 4, 5}), (wide, {8, 9, 4, 5})):
        x, y = np.array([E0, N0])[:, None] + loop[:-1:4].T
        got = race_track.as_raceways(streets, np.column_stack([x, y]), to_xy)["elements"]
        assert {e["id"] for e in got if e["type"] == "way"} == ways
    tags = {e["id"]: e["tags"] for e in got if e["type"] == "way"}
    assert tags[9] == {"highway": "raceway", "surface": "asphalt", "name": "Pit lane"}
    assert tags[4]["highway"] == "residential"  # drawn as the venue has it: up to the walls
    assert {n for e in got if e["type"] == "way" and e["id"] in (4, 8, 9) for n in e["nodes"]} <= {
        e["id"] for e in got if e["type"] == "node"}


def test_a_planned_circuit_has_its_own_pits_and_none_of_today_s_barriers(monkeypatch, tmp_path):
    region = regions.region_for(147.0, -42.0)
    said = {"source": "the plan", "licence": "CC BY 4.0", "estimated": False}
    lon, lat = region.to_lonlat().transform([E0, E0 + 30.0, E0 + 30.0], [N0, N0, N0 + 10.0])
    facts = {"planned": {"value": True, **said}, "pit_buildings": [
        {"way": 77, "kind": "garages", "outline": np.column_stack([lon, lat]).tolist(), **said}]}
    monkeypatch.setattr(venues, "load", lambda way, to_xy=None: venues._placed(facts, to_xy))
    monkeypatch.setattr(venues, "gone", lambda way: frozenset({3}))
    for ask in ("service_ways_for_bbox", "railways_and_paths_for_bbox"):
        monkeypatch.setattr(osm_roads, ask, lambda box, settings: EMPTY)
    route = graph.Route(xy=LOOP + (E0, N0), seg_way=np.zeros(len(LOOP) - 1, dtype=int),
                        ways=[{"id": 1, "tags": RACEWAY}], retraced_m=0.0)
    old = {"highway": "raceway", "name": "Old Raceway"}
    data = osm((LOOP, RACEWAY), (LOOP[:9] * 0.9, old), (LOOP[:9] * 0.8, old))
    near = [{"id": 5, "tags": tags, "xy": LOOP[:4] + (E0, N0)}
            for tags in ({"barrier": "fence"}, {"natural": "sand"}, {"building": "yes"})]
    work = WorkDir(tmp_path)
    race_track.write_venue(1, (data,), route, region, None, work, near_it=(near, None))
    v = race_track.venue(work)
    assert v.barriers == [] and v.areas == [] and [b["id"] for b in v.buildings] == [5, 77]
    assert np.hypot(*(np.array(v.buildings[1]["xy"]) - (E0, N0)).T).max() < 32
    assert v.buildings[1]["xy"][0] == v.buildings[1]["xy"][-1]
    assert [w["id"] for w in v.ways] == [1, 2]  # the third isn't there any more


def test_a_pit_lane_the_venue_draws_comes_with_a_circuit_that_is_mapped(monkeypatch, tmp_path):
    region = regions.region_for(147.0, -42.0)
    drawn = np.array([LOOP[0], LOOP[0] + (0.0, 12.0), LOOP[4] + (0.0, 12.0), LOOP[4]]) + (E0, N0)
    lon, lat = region.to_lonlat().transform(*drawn.T)
    lane = {"way": 9, "nodes": list(zip(range(901, 905), lon, lat)), "tags": {"name": "Pit lane", "oneway": "yes"}}
    monkeypatch.setattr(venues, "_joins", lambda way: {"beside": [lane]} if way == 1 else {})
    monkeypatch.setattr(venues, "load", lambda way, to_xy=None: {"pit_lane": {"ways": [9]}})
    for ask in ("service_ways_for_bbox", "railways_and_paths_for_bbox"):
        monkeypatch.setattr(osm_roads, ask, lambda box, settings: EMPTY)
    route = graph.Route(xy=LOOP + (E0, N0), seg_way=np.zeros(len(LOOP) - 1, dtype=int),
                        ways=[{"id": 1, "tags": RACEWAY}], retraced_m=0.0)
    work = WorkDir(tmp_path)
    race_track.write_venue(1, (osm((LOOP, RACEWAY)),), route, region, None, work)
    ways = {w["id"]: w for w in race_track.venue(work).ways}
    assert ways[9]["role"] == "pit_lane" and [m["node"] for m in ways[9]["meets"]] == [901, 904]


@pytest.mark.parametrize("key", [4053959731, 4053959732])
def test_adelaide_from_2027_is_credited_to_the_map_it_s_traced_from(key):
    assert venues.attributions(venues.load(key)) == [venues.ADELAIDE_MAP]
    lane = venues.beside(key)[0]
    lap = {n[0] for n in venues.joins(key)[0]["nodes"]}
    assert lane["way"] in venues.load(key)["pit_lane"]["ways"]
    assert {lane["nodes"][0][0], lane["nodes"][-1][0]} <= lap  # it leaves the lap and comes back to it
    assert not {w["way"] for w in venues.beside(key)} & venues.gone(key)


def test_a_place_s_other_lap_is_a_track_of_its_own(monkeypatch):
    """A lap back along another one's road the wrong way, closed by a service road the public can't use."""
    third = len(LOOP) // 3
    cut = [LOOP[third], LOOP[third] * 0.3, LOOP[0]]
    data = osm((LOOP, RACEWAY), (cut, {"highway": "service", "access": "no"}))
    monkeypatch.setattr(venues, "ROAD_CIRCUITS", {})
    monkeypatch.setattr(venues, "OTHER_LAPS", {2: (frozenset({1, 2}), frozenset({2}))})
    to_xy = regions.region_for(147.0, -42.0).to_xy()

    def ways(points):
        x, y = np.array([E0, N0])[:, None] + np.array(points).T
        got = race_track.as_raceways(EMPTY, np.column_stack([x, y]), to_xy, data)
        assert {n for e in got["elements"] if e["type"] == "way" for n in e["nodes"]} <= {
            e["id"] for e in got["elements"] if e["type"] == "node"}
        return {e["id"]: e["tags"] for e in got["elements"] if e["type"] == "way"}

    assert ways([LOOP[0], LOOP[third // 2], LOOP[third] * 0.5]) == {
        1: {"highway": "raceway", "name": "Test Raceway", "surface": "asphalt"}, 2: {"highway": "raceway"}}
    assert ways([LOOP[0], LOOP[third // 2], LOOP[third]]) == {}  # no point on the road that only it drives
    assert ways([LOOP[0], LOOP[third] * 0.5, LOOP[third] * -1.6]) == {}  # one point somewhere else

    def route(*driven):
        return graph.Route(xy=np.array([[0.0, 0.0], [900.0, 0.0], [1000.0, 0.0]]), seg_way=np.array([0, 1]),
                           ways=[{"id": i, "tags": {"highway": "raceway"}} for i in driven], retraced_m=0.0)

    assert race_track.circuit_way(route(1, 2)) == 2 and race_track.circuit_way(route(1, 3)) == 1


@pytest.mark.parametrize("key", venues.OTHER_LAPS)
def test_another_lap_has_its_facts_and_a_start_line_that_says_which_way_it_goes(key):
    ways, only = venues.OTHER_LAPS[key]
    assert key in only and only < ways and "start_line" in venues.load(key)
    assert not any(only <= other for k, (_, other) in venues.OTHER_LAPS.items() if k != key)


def test_which_laps_are_on_public_roads():
    keys = [way for way in venues.ROAD_CIRCUITS if race_track.on_public_roads(race.Venue(way, None, facts=venues.load(way)))]
    assert 192355328 in keys and 1 not in keys  # Victor Harbor's old lap
    left = set(venues.ROAD_CIRCUITS) - set(keys)
    assert left and all("planned" in venues.load(way) for way in left)  # Adelaide's from 2027 aren't built yet
    assert not race_track.on_public_roads(race.Venue(1, None))


@pytest.mark.parametrize("key", [k for k in venues.ROAD_CIRCUITS if venues.joins(k)])
def test_the_joins_belong_to_their_circuit(key):
    assert {w["way"] for w in venues.joins(key)} <= venues.ROAD_CIRCUITS[key]
    assert all(len(w["nodes"]) > 1 for w in venues.joins(key))
    assert not venues.gone(key) & venues.ROAD_CIRCUITS[key]


def test_a_track_is_driven_the_way_its_start_line_says(monkeypatch):
    a, b = LOOP[START_AT] * 1.01, LOOP[START_AT] * 0.99  # the loop runs anticlockwise: its outside is on the right
    route = graph.Route(xy=LOOP, seg_way=np.zeros(len(LOOP) - 1, dtype=int), ways=[{"id": 1, "tags": RACEWAY}],
                        retraced_m=0.0)
    on_a_road(monkeypatch, [b.tolist(), a.tolist()])
    assert race_track.raced_way(route, None) is route
    on_a_road(monkeypatch, [a.tolist(), b.tolist()])
    assert np.array_equal(race_track.raced_way(route, None).xy, LOOP[::-1])


def test_a_track_with_no_known_start_line_starts_beside_its_pits():
    data = tracks()
    route = graph.Route(xy=LOOP + (E0, N0), seg_way=np.zeros(len(LOOP) - 1, dtype=int),
                        ways=[{"id": 1, "tags": RACEWAY}], retraced_m=0.0)
    to_xy = regions.region_for(147.0, -42.0).to_xy()
    at, (a, b) = race_track.pit_straight(route, data, to_xy)
    s = race_track.cumulative(LOOP)
    assert (a, b) == pytest.approx((s[2], s[5]), abs=0.5) and at == pytest.approx((s[2] + s[5]) / 2, abs=0.5)


def test_a_race_track_with_one_way_round_lists_no_layouts(monkeypatch):
    found = preview(monkeypatch, osm((LOOP, {"highway": "raceway"})), ROUND)
    assert found["race_track"] == {"layouts": [], "one_way": False, "message": "It's built as a race track."}


def test_a_preview_says_when_the_road_is_a_race_track(monkeypatch):
    assert "race_track" not in preview(monkeypatch, EMPTY, ROUND, roads=osm((LOOP, {"highway": "tertiary"})))
    part = preview(monkeypatch, tracks(), (0, 15), circuit=False)["race_track"]
    assert part["message"] == "It's built as a race track." and not part["layouts"]
    refused = preview(monkeypatch, osm((LOOP * 0.05, RACEWAY)), ROUND, scale=0.05)  # under 300 m round
    assert "too_short" in refused and "race_track" not in refused


def test_symmons_plains_layouts_go_by_their_own_names():
    names = [f["name"] for f in venues.load(141008363)["layouts"]]
    assert routing.race_track_message("Symmons Plains Raceway", names) == (
        "Symmons Plains Raceway is built as a race track with 2 layouts to pick from in the game: Car circuit and Bus "
        "stop circuit.")


def test_a_verge_climbs_to_a_bank_beside_the_road_and_no_steeper_than_run_off_may():
    n = 200
    flat, half = np.zeros(n), np.full(n, 5.0)
    xy = np.column_stack([np.arange(n, dtype=float), flat])

    def ground(e, k):  # left: a bank 1 m up; right: 0.2 m up at first, then a fill, then a hole in the data
        return np.where(k > 0, 11.0, np.where(e < 80, 10.2, np.where(e < 150, 8.0, np.nan)))

    def verges(**kw):
        rb = mesh.build_ribbon(xy, np.full(n, 10.0), flat, flat, half, half, flat, flat, ground, **kw)
        return rb.h[:, rb.left_cols.stop - 2] - 10.0, rb.h[:, rb.right_cols.start + 1] - 10.0

    left, right = verges(verge_climb=race_track.VERGE_RISE)
    fall = -mesh.VERGE_M * mesh.VERGE_FALL
    assert left == pytest.approx(np.full(n, mesh.VERGE_M * race_track.VERGE_RISE))
    assert right[[20, 120, 180]] == pytest.approx([0.2, fall, fall]), "elsewhere it falls as any verge does"
    assert np.abs(np.diff(right)).max() < 0.05, "eased along the road"
    assert np.concatenate(verges()) == pytest.approx(np.full(2 * n, fall)), "and on any other road everywhere"


def test_a_circuit_on_public_roads_is_named_for_the_venue_not_its_streets():
    runs = [{"from_m": 0.0, "to_m": 3000.0, "tags": {"name": "Aughtie Drive"}},
            {"from_m": 3000.0, "to_m": 5000.0, "tags": {"name": "Lakeside Drive"}}]
    assert track_stage._title(runs, "x", race.Venue(1, "Albert Park Circuit")) == "Albert Park Circuit"
    assert track_stage._title(runs, "x", race.Venue(1, None)) == track_stage._title(runs, "x") == "Aughtie Drive"
    assert all((venues.load(way).get("name") or {}).get("value") for way in venues.ROAD_CIRCUITS)


def test_a_road_with_no_name_goes_by_its_number():
    """Most of a British A road has none between its towns."""
    def title(*roads, track_id="track_a1b2c3"):
        ends = np.cumsum([0, *(m for m, _ in roads)])
        return track_stage._title([{"from_m": a, "to_m": b, "tags": tags} for a, b, (_, tags) in zip(ends, ends[1:], roads)], track_id)

    a_road, village = {"ref": "A4085"}, {"name": "High Street", "ref": "A4085"}
    assert title((5000, a_road), (400, village)) == "A4085" and title((300, a_road), (400, village)) == "High Street"
    assert title((5000, a_road), track_id="over_the_pass") == "Over The Pass", "a track's own name comes before a number"
    assert title((5000, {})) == "Unnamed road" and title((5000, village), track_id="over_the_pass") == "High Street"


def test_a_hillclimb_on_a_public_road_is_named_for_the_climb():
    runs = [{"from_m": 0.0, "to_m": 1000.0, "tags": {"name": "Avondale Road"}}]
    climb = next(t for t in catalogue.TRACKS if t.key == "huntley")
    for points in (climb.waypoints, climb.waypoints[::-1]):
        assert track_stage._title(runs, "x", None, points) == "Huntley Hillclimb"
    moved = [Waypoint(lon=climb.waypoints[0].lon + 1e-4, lat=climb.waypoints[0].lat), *climb.waypoints[1:]]
    assert track_stage._title(runs, "x", None, moved) == "Avondale Road", "any other stretch is that road"


def test_a_venues_width_gives_way_to_the_mapped_one_unless_it_says_not_to():
    runs = [{"tags": {"highway": "raceway", "width": "20"}}, {"tags": {"highway": "raceway"}},
            {"tags": {"highway": "service"}}]
    said = race_track.tagged(runs, {"width": {"value_m": 14}})
    assert [r["tags"].get("width") for r in said] == ["20", "14", None]
    own = race_track.tagged(runs, {"width": {"value_m": 14, "over_osm": True}})  # a hollow bank: only its middle is built
    assert [r["tags"].get("width") for r in own] == ["14", "14", None]
