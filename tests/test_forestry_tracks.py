"""Forestry roads and tracks (the forestry tracks research, phase 1): which ways a route may use, what tracks cost,
how wide they're drawn, the OSM index's layout 5 (which keeps a track's grade and access for the router) and the
layout 4 index it replaces, and the preview and the build agreeing on a track."""

import json
import shutil
import sqlite3
import xml.etree.ElementTree as ET
from contextlib import closing
from dataclasses import replace

import httpx
import numpy as np
import pytest
from pyproj import Transformer

from mapcreator import config
from mapcreator.core import section as sec
from mapcreator.job import Job, Waypoint
from mapcreator.pipeline import route_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import graph, index, overpass, roads
from mapcreator.service.routing import DevRouter, GraphHopperRouter, NoRoute

IDENT = Transformer.from_crs(4326, 4326, always_xy=True)


def _osm(nodes: dict[int, tuple[float, float]], ways: list[tuple[int, list[int], dict]]) -> dict:
    els = [{"type": "node", "id": i, "lon": x, "lat": y} for i, (x, y) in nodes.items()]
    els += [{"type": "way", "id": wid, "nodes": refs, "tags": tags} for wid, refs, tags in ways]
    return {"elements": els}


# ----- which ways a route may use (Q3) -----

@pytest.mark.parametrize("tags,reason", [
    ({"highway": "unclassified"}, None),
    ({"highway": "unclassified", "access": "private"}, "private"),  # roads too, not just tracks
    ({"highway": "residential", "access": "no"}, "private"),
    ({"highway": "residential", "motor_vehicle": "private"}, "private"),
    ({"highway": "track", "vehicle": "no"}, "private"),
    ({"highway": "track", "access": "private;no"}, "private"),
    # The first key a car obeys decides, as GraphHopper's car profile reads them.
    ({"highway": "track", "access": "private", "motorcar": "yes"}, None),
    # A forestry road closed to other motor vehicles is routed (the maintainer's decision, 30 Nov 2026): 2.6 km of
    # Blackfish Road. Any of the four keys may say forestry; the refusing one must say no, never private.
    ({"highway": "track", "access": "forestry", "motor_vehicle": "no"}, None),
    ({"highway": "track", "access": "forestry", "motorcar": "no"}, None),
    ({"highway": "track", "access": "forestry", "vehicle": "no"}, None),
    ({"highway": "unclassified", "access": "forestry", "motor_vehicle": "no"}, None),  # a road too
    ({"highway": "track", "motor_vehicle": "forestry", "motorcar": "no"}, None),
    ({"highway": "track", "vehicle": "forestry", "motor_vehicle": "no", "access": "no"}, None),
    ({"highway": "track", "motorcar": "forestry", "access": "no"}, None),  # the first key says forestry anyway
    ({"highway": "track", "access": "forestry", "motor_vehicle": "private"}, "private"),
    ({"highway": "track", "access": "forestry", "motor_vehicle": "no;private"}, "private"),
    ({"highway": "track", "access": "agricultural", "motor_vehicle": "no"}, "private"),
    ({"highway": "track", "access": "permit", "motor_vehicle": "no"}, "private"),
    ({"highway": "track", "access": "no", "motor_vehicle": "no"}, "private"),
    ({"highway": "track", "access": "forestry", "motor_vehicle": "no", "tracktype": "grade4"}, None),  # phase 2
    ({"highway": "track", "access": "yes", "motor_vehicle": "private"}, "private"),
    # Routed, with a note.
    ({"highway": "track", "access": "forestry"}, None),
    ({"highway": "track", "access": "permit"}, None),
    ({"highway": "track", "access": "agricultural"}, None),
    ({"highway": "track", "access": "permissive"}, None),
    ({"highway": "track", "access": "destination"}, None),
    ({"highway": "unclassified", "access": "forestry"}, None),
    ({"highway": "track", "access": "private;forestry"}, None),  # not every value refuses
    # Grades and four-wheel drive.
    ({"highway": "track"}, None),
    ({"highway": "track", "tracktype": "grade1"}, None),
    ({"highway": "track", "tracktype": "Grade3"}, None),
    ({"highway": "track", "tracktype": "grade4"}, None),  # the soft tracks, since phase 2
    ({"highway": "track", "tracktype": "grade5"}, None),
    ({"highway": "track", "tracktype": "grade5", "4wd_only": "yes"}, "4wd"),  # four-wheel drive is still refused
    ({"highway": "track", "tracktype": "grade6"}, "grade"),  # mainland Australia's extra grades
    ({"highway": "track", "4wd_only": "yes"}, "4wd"),
    ({"highway": "track", "4wd_only": "recommended"}, None),
])
def test_which_ways_a_route_may_use(tags, reason):
    assert graph.refusal(tags) == reason


def test_without_their_grades_every_track_is_refused_but_roads_are_not():
    assert graph.refusal({"highway": "track", "tracktype": "grade1"}, tracks=False) == "no_grades"
    assert graph.refusal({"highway": "unclassified"}, tracks=False) is None
    assert graph.refusal({"highway": "track", "access": "private"}, tracks=False) == "private"


# Metres, through the identity transform: a road east along y = 0, a private lane on east from its end, a track graded
# past 5 north from its middle, and a public road 160 m north of the lane's far end.
REFUSALS = {1: (0, 0), 2: (500, 0), 3: (1000, 0), 4: (1500, 0), 5: (500, 600), 6: (1500, 160), 7: (2000, 160)}


def _refusals() -> graph.RoadGraph:
    return graph.build(_osm(REFUSALS, [
        (10, [1, 2, 3], {"highway": "secondary", "name": "Main Road"}),
        (11, [3, 4], {"highway": "unclassified", "access": "private", "name": "Private Lane"}),
        (12, [2, 5], {"highway": "track", "tracktype": "grade6", "name": "Rough Track"}),
        (13, [6, 7], {"highway": "residential"}),
    ]), IDENT)


def test_a_route_never_uses_a_refused_way():
    g = _refusals()
    assert g.refused == [None, "private", "grade", None]
    # From Main Road to the lane's far end is 200 m through the lane, but it's private: no route at all.
    with pytest.raises(graph.RouteError, match="no drivable connection"):
        graph.route(g, np.array([[100.0, 0.0], [1600.0, 160.0]]))


def test_a_point_on_a_private_road_is_refused_by_name():
    with pytest.raises(graph.RouteError, match=r"^Point 2 is on a private road \(Private Lane\), tagged "
                                               r"access=private\. Private roads and tracks can't be built"):
        graph.route(_refusals(), np.array([[100.0, 0.0], [1300.0, 0.0]]))


def test_a_point_on_a_track_graded_past_5_is_refused_by_name():
    with pytest.raises(graph.RouteError, match=r"^Point 2 is on a track \(Rough Track\) tagged tracktype=grade6, "
                                               r"which can't be built: tracks graded 1 to 5 can\."):
        graph.route(_refusals(), np.array([[100.0, 0.0], [500.0, 550.0]]))


def test_a_point_by_a_private_road_with_a_public_one_in_reach_snaps_to_the_public_one():
    # 140 m from Main Road's end and 0 m from the lane: the route goes to Main Road, as GraphHopper's preview does.
    r = graph.route(_refusals(), np.array([[100.0, 0.0], [1140.0, 0.0]]))
    assert r.xy[-1] == pytest.approx([1000.0, 0.0])
    assert {r.ways[i]["id"] for i in r.seg_way} == {10}


def test_a_point_far_from_anything_says_how_far_as_before():
    with pytest.raises(graph.RouteError, match="^waypoint 2 is .* m from the nearest drivable road$"):
        graph.route(_refusals(), np.array([[100.0, 0.0], [3000.0, 3000.0]]))


# ----- what tracks cost (Q1) -----

# A secondary road bending round to the north, about 1,562 m, and a straight track under it, 1,000 m.
BEND = {1: (0, 0), 2: (500, 600), 3: (1000, 0), 4: (500, 0)}


def _bend(track_tags=None) -> graph.RoadGraph:
    return graph.build(_osm(BEND, [
        (10, [1, 2, 3], {"highway": "secondary"}),
        (20, [1, 4, 3], {"highway": "track", **(track_tags or {"tracktype": "grade2"})}),
    ]), IDENT)


def test_a_route_avoids_a_track_unless_a_point_is_on_it():
    r = graph.route(_bend(), np.array([[0.0, 0.0], [1000.0, 0.0]]))
    assert {r.ways[i]["id"] for i in r.seg_way} == {10}  # 1,562 m of road beats 1,000 m of track at 5 times
    assert graph.CLASS_FACTOR["track"] == graph.TRACK_FACTOR == 5.0
    # At the old 1.5 for an unknown class the track would have won: the factor is what keeps the route off it.
    assert 1000 * 1.5 < 1562 < 1000 * graph.TRACK_FACTOR
    on = graph.route(_bend(), np.array([[0.0, 0.0], [500.0, 2.0], [1000.0, 0.0]]))
    assert {on.ways[i]["id"] for i in on.seg_way} == {20}


def test_a_forestry_track_closed_to_other_motor_vehicles_is_routed_where_a_point_is_on_it():
    closed = {"tracktype": "grade2", "access": "forestry", "motor_vehicle": "no", "name": "Blackfish Road"}
    on = graph.route(_bend(closed), np.array([[0.0, 0.0], [500.0, 2.0], [1000.0, 0.0]]))
    assert {on.ways[i]["id"] for i in on.seg_way} == {20}
    off = graph.route(_bend(closed), np.array([[0.0, 0.0], [1000.0, 0.0]]))
    assert {off.ways[i]["id"] for i in off.seg_way} == {10}  # costed as any track
    # Without the forestry tag it's refused, by name.
    with pytest.raises(graph.RouteError, match=r"^Point 2 is on a private track \(Blackfish Road\), tagged "
                                               r"motor_vehicle=no\."):
        g = _bend({"tracktype": "grade2", "motor_vehicle": "no", "name": "Blackfish Road"})
        graph.route(g, np.array([[0.0, 0.0], [500.0, -2.0], [1000.0, 0.0]]))


def test_a_track_a_route_may_not_use_is_never_a_shortcut():
    r = graph.route(_bend({"tracktype": "grade5", "4wd_only": "yes"}), np.array([[0.0, 0.0], [1000.0, 0.0]]))
    assert {r.ways[i]["id"] for i in r.seg_way} == {10}


# ----- widths by grade (Q5) -----

@pytest.mark.parametrize("tags,width,source", [
    ({"highway": "track"}, 4.0, "class"),
    ({"highway": "track", "tracktype": "grade1"}, 4.0, "class"),
    ({"highway": "track", "tracktype": "grade2"}, 4.0, "class"),
    ({"highway": "track", "tracktype": "grade3"}, 3.7, "class"),
    ({"highway": "track", "tracktype": "grade3", "surface": "asphalt"}, 3.7, "class"),  # sealed or not
    # width, lanes and narrow still come first.
    ({"highway": "track", "tracktype": "grade3", "width": "5"}, 5.0, "width"),
    ({"highway": "track", "tracktype": "grade3", "width": "2.5"}, 3.0, "width_clamped"),
    ({"highway": "track", "tracktype": "grade3", "lanes": "2"}, 6.0, "lanes"),
    ({"highway": "track", "tracktype": "grade3", "narrow": "yes"}, 4.5, "narrow"),
])
def test_track_widths_by_grade(tags, width, source):
    unsealed = sec.surface_class(tags) != sec.SEALED
    assert sec.width_from_tags(tags, unsealed) == (width, source)


def test_a_track_is_one_lane_with_the_grass_strip_and_unsealed_beside_a_sealed_road():
    tags = [{"highway": "secondary", "surface": "asphalt"}, {"highway": "track", "tracktype": "grade3"},
            {"highway": "track", "tracktype": "grade1", "surface": "asphalt"}]
    out = sec.run_sections(tags, [2000.0, 500.0, 500.0])
    assert [r.surface for r in out] == [sec.SEALED, sec.UNSEALED, sec.SEALED]
    assert [r.width_m for r in out] == [6.4, 3.7, 4.0]
    assert [sec.STYLES[r.style] for r in out] == ["road", "gravel_narrow", "road_plain"]
    assert not out[1].tagged  # unsealed in its own right, but not by a tag
    # A track tagged with two lanes keeps them.
    two = sec.run_sections([{"highway": "track", "lanes": "2", "surface": "gravel"}], [500.0])[0]
    assert (two.width_m, sec.STYLES[two.style]) == (6.0, "gravel")


# ----- the notes and the access line (Q7, Q8) -----

def test_access_kinds_and_the_preview_notes():
    assert route_stage.access_kind({"highway": "track", "access": "forestry"}) == "forestry"
    assert route_stage.access_kind({"highway": "unclassified", "motor_vehicle": "permit"}) == "permit"
    assert route_stage.access_kind({"highway": "track", "access": "agricultural;forestry"}) == "forestry"
    # A forestry road closed to other motor vehicles gets the forestry note, and its tracks the access line.
    closed = {"highway": "track", "access": "forestry", "motor_vehicle": "no"}
    assert route_stage.access_kind(closed) == "forestry"
    assert route_stage.access_kind({"highway": "unclassified", "access": "forestry", "vehicle": "no"}) == "forestry"
    assert route_stage.uses_restricted_roads([{"tags": {"highway": "unclassified", "access": "forestry",
                                                        "motor_vehicle": "no"}}])
    assert graph.forestry_closed(closed) and not graph.forestry_closed({"highway": "track", "motor_vehicle": "no"})
    assert route_stage.access_kind({"highway": "track", "access": "permissive"}) == "track"
    assert route_stage.access_kind({"highway": "unclassified", "access": "destination"}) is None
    assert route_stage.access_kind({"highway": "secondary"}) is None
    assert route_stage.access_message("forestry", 1200, 2600, "Blackfish Road") == (
        "From 1.2 km, 2.6 km of this route (Blackfish Road) is a forestry road (access=forestry). In the game it's a "
        "closed road. The real road is managed for logging and can be closed or gated: don't drive it without the "
        "manager's permission.")
    assert route_stage.access_message("track", 3400, 1100) == (
        "From 3.4 km, 1.1 km of this route is a track. Tracks like this are often on forestry or private land, with "
        "gates. In the game it's a closed road; the real one may not be open to the public.")
    assert route_stage.access_message("track", 0, 800).startswith("The first 800 m of this route is a track.")
    assert route_stage.gates_message() == ("Gates and cattle grids mapped on the route are drawn open, and fords as a "
                                           "shallow dip with water in it (dry in the outback).")
    assert route_stage.gates_message(2).startswith("The route goes through 2 fords. Gates and cattle grids")


def test_access_spans_group_by_kind_and_take_the_longest_name():
    s = np.array([0.0, 100.0, 300.0, 400.0, 1000.0, 1100.0])
    kinds = [None, "track", "track", "forestry", None]
    names = [None, "A Track", "B Track", "C Road", None]
    assert route_stage.access_spans(s, kinds, names) == [
        {"kind": "track", "from_m": 100.0, "to_m": 400.0, "name": "A Track"},
        {"kind": "forestry", "from_m": 400.0, "to_m": 1000.0, "name": "C Road"}]


def test_the_access_line_goes_in_the_description_and_attribution_only_for_tracks_and_restricted_roads(tmp_path):
    road = {"tags": {"highway": "secondary"}}
    assert not route_stage.uses_restricted_roads([road, {"tags": {"highway": "unclassified", "access": "yes"}}])
    assert route_stage.uses_restricted_roads([road, {"tags": {"highway": "track"}}])
    assert route_stage.uses_restricted_roads([road, {"tags": {"highway": "unclassified", "access": "permit"}}])
    for note in (False, True):
        track_stage._write_attribution(tmp_path, [], "Example Road", access_note=note)
        text = (tmp_path / "ATTRIBUTION.txt").read_text(encoding="utf-8")
        assert (route_stage.ACCESS_LINE in text) is note
    assert route_stage.ACCESS_LINE == ("Includes forestry roads and tracks, built as closed roads. The real roads may "
                                       "be closed, gated or private: don't drive them without permission.")
    assert route_stage.ACCESS_LINE.isascii()  # ui_track.json is written as ASCII


# ----- through the index: layout 5 and the layout 4 fallback -----

# Near Hobart. Main Road runs east along -42.800; Hill Road bends round north of it; Forest Track runs straight between
# their ends (access=forestry, grade2), and Spur Track (no grade, a ford) leaves Hill Road's top for 400 m.
FIXTURE = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="hand-written test fixture">
  <node id="1" lat="-42.8000000" lon="147.3000000"/>
  <node id="2" lat="-42.7960000" lon="147.3060000"/>
  <node id="3" lat="-42.8000000" lon="147.3120000"/>
  <node id="4" lat="-42.8000000" lon="147.3060000"/>
  <node id="5" lat="-42.8000000" lon="147.2950000"/>
  <node id="6" lat="-42.8000000" lon="147.3170000"/>
  <node id="7" lat="-42.7924000" lon="147.3060000"/>
  <way id="10">
    <nd ref="5"/><nd ref="1"/><tag k="highway" v="secondary"/><tag k="name" v="Main Road"/>
  </way>
  <way id="11">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><tag k="highway" v="secondary"/><tag k="name" v="Hill Road"/>
  </way>
  <way id="12">
    <nd ref="3"/><nd ref="6"/><tag k="highway" v="secondary"/><tag k="name" v="Main Road"/>
  </way>
  <way id="20">
    <nd ref="1"/><nd ref="4"/><nd ref="3"/><tag k="highway" v="track"/><tag k="tracktype" v="grade2"/>
    <tag k="access" v="forestry"/><tag k="name" v="Forest Track"/><tag k="operator" v="Someone"/>
  </way>
  <way id="21">
    <nd ref="2"/><nd ref="7"/><tag k="highway" v="track"/><tag k="ford" v="yes"/><tag k="name" v="Spur Track"/>
  </way>
</osm>
"""
ON_TRACK = [Waypoint(lon=147.2960, lat=-42.8), Waypoint(lon=147.3060, lat=-42.80005), Waypoint(lon=147.3160, lat=-42.8)]


@pytest.fixture(scope="module")
def tracks_index(tmp_path_factory):
    folder = tmp_path_factory.mktemp("forestry")
    (folder / "tracks.osm").write_text(FIXTURE, encoding="utf-8")
    index.build_index(folder / "tracks.osm", folder / "tracks.sqlite", reader="xml")
    return folder / "tracks.sqlite"


@pytest.fixture
def layout_4(tracks_index, tmp_path):
    old = tmp_path / "layout4.sqlite"
    shutil.copyfile(tracks_index, old)
    with closing(sqlite3.connect(old)) as con:  # as a layout 4 build left it: tracks without their grades
        con.execute("UPDATE meta SET value = '4' WHERE key = 'schema'")
        rows = con.execute("SELECT id, tags_json FROM ways WHERE kind = 'service'").fetchall()
        for i, t in rows:
            kept = {k: v for k, v in json.loads(t).items() if k in index.DRIVEWAY_TAGS}
            con.execute("UPDATE ways SET tags_json = ? WHERE id = ?", (json.dumps(kept), i))
        con.commit()
    return old


def _settings(tmp_path, osm_index="") -> config.Settings:
    return replace(config.load(), osm_index=str(osm_index), cache_dir=tmp_path / "cache", work_dir=tmp_path / "out")


def _no_overpass(query, settings):
    raise AssertionError("Overpass must not be asked when an index is configured")


QUERY = (147.29, -42.81, 147.33, -42.78)


def test_layout_5_keeps_a_tracks_grade_and_access_and_layout_4_did_not(tracks_index, layout_4):
    found, routable = index.tracks(tracks_index, QUERY)
    ways = {e["id"]: e for e in found["elements"] if e["type"] == "way"}
    assert routable and list(ways) == [20, 21]
    assert ways[20]["tags"] == {"highway": "track", "tracktype": "grade2", "access": "forestry", "name": "Forest Track"}
    assert ways[21]["tags"]["ford"] == "yes"
    old, routable_4 = index.tracks(layout_4, QUERY)
    assert not routable_4 and [e["id"] for e in old["elements"] if e["type"] == "way"] == [20, 21]
    assert "tracktype" not in old["elements"][-2]["tags"]
    assert index.metadata(tracks_index)["schema"] == index.SCHEMA_VERSION


def test_overpass_gives_the_same_tracks_as_the_index(tracks_index, tmp_path):
    root = ET.fromstring(FIXTURE)
    els = [{"type": "node", "id": int(n.get("id")), "lat": float(n.get("lat")), "lon": float(n.get("lon"))}
           for n in root.iter("node")]
    els += [{"type": "way", "id": int(w.get("id")), "nodes": [int(nd.get("ref")) for nd in w.iter("nd")],
             "tags": {t.get("k"): t.get("v") for t in w.iter("tag")}} for w in root.iter("way")]
    asked = []

    def fake(query, settings):
        asked.append(query)
        return {"elements": els}

    from_overpass, routable = roads.tracks_for_bbox(QUERY, _settings(tmp_path), fetch=fake)
    assert routable and len(asked) == 1 and overpass.SERVICE_FILTER in asked[0]
    assert from_overpass["elements"] == index.tracks(tracks_index, QUERY)[0]["elements"]


def test_the_build_routes_along_a_track_a_point_is_on(tracks_index, tmp_path, monkeypatch):
    monkeypatch.setattr(overpass, "fetch", _no_overpass)
    work = WorkDir(tmp_path / "work")
    job = Job(track_id="forest_track", waypoints=ON_TRACK)
    result = route_stage.run(job, _settings(tmp_path, tracks_index), work)
    runs = work.read_json(route_stage.STAGE, "runs.json")
    assert [r["way_id"] for r in runs] == [10, 20, 12]
    assert runs[1]["tags"] == {"highway": "track", "name": "Forest Track", "tracktype": "grade2", "access": "forestry"}
    assert [a["kind"] for a in result["access"]] == ["forestry"] and result["track_m"] == pytest.approx(981, abs=1)
    # The route's own track is neither a driveway's mouth nor a junction; Hill Road, a real road, leaving at both of
    # the track's ends, is a junction at each. Spur Track leaves Hill Road, which the route doesn't drive: nothing.
    drive = work.read_json(route_stage.STAGE, route_stage.DRIVEWAYS)["driveways"]
    assert [d["way_id"] for d in drive] == []
    junctions = work.read_json(route_stage.STAGE, route_stage.JUNCTIONS)["junctions"]
    assert sorted(j["way_id"] for j in junctions) == [11, 11]


def test_without_a_point_on_it_the_build_keeps_to_the_road(tracks_index, tmp_path, monkeypatch):
    monkeypatch.setattr(overpass, "fetch", _no_overpass)
    work = WorkDir(tmp_path / "work")
    job = Job(track_id="hill_road", waypoints=[ON_TRACK[0], ON_TRACK[-1]])
    result = route_stage.run(job, _settings(tmp_path, tracks_index), work)
    assert [r["way_id"] for r in work.read_json(route_stage.STAGE, "runs.json")] == [10, 11, 12]
    assert "access" not in result and "track_m" not in result
    # The track leaving at each end is a driveway's mouth, kept clear, as before tracks were routed.
    kinds = {d["way_id"]: d["kind"] for d in work.read_json(route_stage.STAGE, route_stage.DRIVEWAYS)["driveways"]}
    assert kinds == {20: "track", 21: "track"}


def test_driveways_mouths_are_the_same_from_either_layout(tracks_index, layout_4, tmp_path, monkeypatch):
    monkeypatch.setattr(overpass, "fetch", _no_overpass)
    job = Job(track_id="hill_road", waypoints=[ON_TRACK[0], ON_TRACK[-1]])
    found = []
    for i, idx in enumerate((tracks_index, layout_4)):
        work = WorkDir(tmp_path / f"w{i}")
        route_stage.run(job, _settings(tmp_path, idx), work)
        found.append(work.read_json(route_stage.STAGE, route_stage.DRIVEWAYS)["driveways"])
    assert found[0] == found[1] and len(found[0]) == 3  # the track at both ends, the spur at the top


def test_on_a_layout_4_index_tracks_are_refused_by_name_and_roads_still_route(layout_4, tmp_path, monkeypatch):
    monkeypatch.setattr(overpass, "fetch", _no_overpass)
    settings = _settings(tmp_path, layout_4)
    with pytest.raises(graph.RouteError, match=r"^Point 2 is on a track \(Forest Track\), and this server's map data "
                                               r"can't route tracks yet"):
        route_stage.run(Job(track_id="forest_track", waypoints=ON_TRACK), settings, WorkDir(tmp_path / "w1"))
    with pytest.raises(NoRoute, match=r"^Point 2 is on a track \(Forest Track\)"):
        DevRouter(settings=settings, fetch=_no_overpass).preview(ON_TRACK)
    result = route_stage.run(Job(track_id="hill_road", waypoints=[ON_TRACK[0], ON_TRACK[-1]]), settings,
                             WorkDir(tmp_path / "w2"))
    assert result["ways"] == 3 and "access" not in result


def test_an_index_from_before_layout_4_routes_without_tracks(tracks_index, tmp_path, monkeypatch):
    old = tmp_path / "layout3.sqlite"
    shutil.copyfile(tracks_index, old)
    with closing(sqlite3.connect(old)) as con:
        con.execute("UPDATE meta SET value = '3' WHERE key = 'schema'")
        con.commit()
    monkeypatch.setattr(overpass, "fetch", _no_overpass)
    with pytest.raises(graph.RouteError, match="waypoint 2 is .* m from the nearest drivable road"):
        route_stage.run(Job(track_id="forest_track", waypoints=ON_TRACK), _settings(tmp_path, old),
                        WorkDir(tmp_path / "w"))


# ----- the preview and the build agree (Q9) -----

def _graphhopper_answer(coords: list[list[float]], tracks: list[tuple[int, int]], access: str) -> dict:
    """What GraphHopper answers for a route along `coords`, with the `road_class` and `road_access` details marking
    the point ranges in `tracks` as tracks of that access, and every point exactly where it was placed."""
    n = len(coords) - 1
    classes, rights, k = [], [], 0
    for a, b in tracks:
        if a > k:
            classes.append([k, a, "secondary"])
            rights.append([k, a, "yes"])
        classes.append([a, b, "track"])
        rights.append([a, b, access])
        k = b
    if k < n:
        classes.append([k, n, "secondary"])
        rights.append([k, n, "yes"])
    return {"paths": [{"distance": 0.0, "points": {"type": "LineString", "coordinates": coords},
                       "snapped_waypoints": {"type": "LineString", "coordinates": coords},
                       "details": {"road_class": classes, "road_access": rights, "street_name": [],
                                   "road_environment": [[0, n, "road"]], "roundabout": [[0, n, False]]}}]}


def test_the_preview_and_the_build_agree_on_a_track_route(tracks_index, tmp_path, monkeypatch):
    monkeypatch.setattr(overpass, "fetch", _no_overpass)
    settings = _settings(tmp_path, tracks_index)
    work = WorkDir(tmp_path / "work")
    result = route_stage.run(Job(track_id="forest_track", waypoints=ON_TRACK), settings, work)
    built = work.read_json(route_stage.STAGE, "route.geojson")["features"][0]["geometry"]["coordinates"]
    preview = DevRouter(settings=settings, fetch=_no_overpass).preview(ON_TRACK)
    assert np.allclose(preview["coordinates"], built, atol=1e-6)
    notes = preview["tracks"]
    assert [n["kind"] for n in notes] == ["forestry", "gates"]
    assert notes[0]["along_m"] == pytest.approx(result["access"][0]["from_m"], abs=0.1)
    assert notes[0]["message"].startswith("From 327 m, 981 m of this route (Forest Track) is a forestry road")
    # GraphHopper, along the same line with the same details, gives the same notes.
    coords = preview["coordinates"]
    lon = np.array([c[0] for c in coords])
    on = [i for i, x in enumerate(lon) if 147.3000 - 1e-7 <= x <= 147.3120 + 1e-7]
    answer = _graphhopper_answer(coords, [(on[0], on[-1])], "forestry")
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=answer)))
    gh = GraphHopperRouter("http://router.example.org:8989/", client=client).preview(ON_TRACK)
    assert [n["message"].replace("(Forest Track) ", "") for n in gh["tracks"]] == [
        n["message"].replace("(Forest Track) ", "") for n in notes]  # the answer above names no street


def test_graphhopper_refuses_a_point_it_moved_further_than_a_build_would():
    coords = [[147.301, -42.8], [147.319, -42.8]]
    answer = {"paths": [{"distance": 1500.0, "points": {"type": "LineString", "coordinates": coords},
                         "snapped_waypoints": {"type": "LineString", "coordinates": coords}}]}
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=answer)))
    router = GraphHopperRouter("http://router.example.org:8989/", client=client)
    assert router.preview([Waypoint(lon=147.301, lat=-42.8005), Waypoint(lon=147.319, lat=-42.8)])  # 56 m: fine
    with pytest.raises(NoRoute, match=r"^Point 1 is 2\d\d m from the nearest road or track a car can use, and a "
                                      r"build only takes points within 150 m of one\."):
        router.preview([Waypoint(lon=147.301, lat=-42.8020), Waypoint(lon=147.319, lat=-42.8)])


def test_the_graphhopper_model_routes_what_the_build_routes():
    """The router's model (deploy/graphhopper) against the build's rules: tracks and service roads at a fifth of the
    priority (the build's factor of 5), tracks of every grade refused only when private, forestry and farm roads let
    through, one file. The service roads with a subtype and the `4wd_only=yes` ways are left out of the routing copy of
    the extract the router imports (phase 2; `test_dirt_and_service_roads.py`)."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "deploy" / "graphhopper"
    model = json.loads((root / "mapcreator_car.json").read_text(encoding="utf-8"))
    rules = {r["if"]: r["multiply_by"] for r in model["priority"]}
    assert rules["road_class == SERVICE || road_class == TRACK"] == str(1 / graph.TRACK_FACTOR)
    assert "road_class == SERVICE" not in rules and not any("GRADE" in k for k in rules)
    assert rules["road_class == TRACK && (road_access == PRIVATE || road_access == NO)"] == "0"
    access = next(k for k in rules if "!car_access" in k)
    assert access.startswith("road_class != TRACK && ")  # a soft track has no car_access: GraphHopper's car skips it
    assert "road_access == FORESTRY" in access and "road_access == AGRICULTURAL" in access and rules[access] == "0"
    assert "road_class == SERVICE" in access
    assert model["speed"] == [{"if": "true", "limit_to": "car_average_speed"}]
    config_yml = (root / "config.yml").read_text(encoding="utf-8")
    assert "custom_model_files: [mapcreator_car.json]" in config_yml and "track_type" in config_yml
