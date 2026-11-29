"""Forestry roads and tracks (the forestry tracks research, phase 1): the OSM index's layout 5, which keeps a track's
grade and access for the router, and the layout 4 index it replaces."""

import json
import shutil
import sqlite3
import xml.etree.ElementTree as ET
from contextlib import closing
from dataclasses import replace

import pytest

from mapcreator import config
from mapcreator.job import Job, Waypoint
from mapcreator.pipeline import route_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import index, overpass, roads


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
    assert index.metadata(tracks_index)["schema"] == "5"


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


def test_driveways_mouths_are_the_same_from_either_layout(tracks_index, layout_4, tmp_path, monkeypatch):
    monkeypatch.setattr(overpass, "fetch", _no_overpass)
    job = Job(track_id="hill_road", waypoints=[ON_TRACK[0], ON_TRACK[-1]])
    found = []
    for i, idx in enumerate((tracks_index, layout_4)):
        work = WorkDir(tmp_path / f"w{i}")
        route_stage.run(job, _settings(tmp_path, idx), work)
        found.append(work.read_json(route_stage.STAGE, route_stage.DRIVEWAYS)["driveways"])
    assert found[0] == found[1] and len(found[0]) == 3  # the track at both ends, the spur at the top
