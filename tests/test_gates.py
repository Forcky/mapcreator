"""Gates, cattle grids and fords on the route (`core.gates`): kept in the OSM index (layout 6), found on the route,
drawn open beside the road, and a ford dipped with water in it."""

import json
import sqlite3
import xml.etree.ElementTree as ET
from contextlib import closing
from dataclasses import replace

import httpx
import numpy as np
import pytest
import shapely

from mapcreator import config, regions
from mapcreator.core import gates, grass, package
from mapcreator.job import Job, Waypoint
from mapcreator.pipeline import route_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import index, overpass, roads
from tests.test_stub_closures import FRAME, GROUND, HALF, flat_top, road, xy_of

# Near Hobart. Main Road runs east along -42.800 and Forest Track runs on from its east end. On the track: a gate, a
# cattle grid, a ford and a stop sign; on the road a cattle grid; on a driveway off the road a gate. Node 9 is a gate
# on no way.
FIXTURE = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="hand-written test fixture">
  <node id="1" lat="-42.8000000" lon="147.3000000"/>
  <node id="2" lat="-42.8000000" lon="147.3050000"><tag k="barrier" v="cattle_grid"/></node>
  <node id="3" lat="-42.8000000" lon="147.3100000"/>
  <node id="4" lat="-42.8000000" lon="147.3150000"><tag k="barrier" v="gate"/><tag k="access" v="private"/>
    <tag k="source" v="survey"/></node>
  <node id="5" lat="-42.8000000" lon="147.3200000"><tag k="ford" v="yes"/></node>
  <node id="6" lat="-42.8000000" lon="147.3250000"><tag k="highway" v="stop"/></node>
  <node id="7" lat="-42.8000000" lon="147.3300000"><tag k="barrier" v="cattle_grid"/></node>
  <node id="8" lat="-42.8000000" lon="147.3400000"/>
  <node id="9" lat="-42.7900000" lon="147.3100000"><tag k="barrier" v="gate"/></node>
  <node id="10" lat="-42.7990000" lon="147.3050000"><tag k="barrier" v="gate"/></node>
  <node id="11" lat="-42.7980000" lon="147.3050000"/>
  <way id="100">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><tag k="highway" v="unclassified"/><tag k="name" v="Main Road"/>
  </way>
  <way id="101">
    <nd ref="3"/><nd ref="4"/><nd ref="5"/><nd ref="6"/><nd ref="7"/><nd ref="8"/><tag k="highway" v="track"/>
    <tag k="tracktype" v="grade2"/><tag k="name" v="Forest Track"/>
  </way>
  <way id="102">
    <nd ref="2"/><nd ref="10"/><nd ref="11"/><tag k="highway" v="service"/><tag k="service" v="driveway"/>
  </way>
</osm>
"""
BOX = (147.29, -42.81, 147.35, -42.78)


@pytest.fixture(scope="module")
def gated_index(tmp_path_factory):
    folder = tmp_path_factory.mktemp("gates")
    (folder / "gates.osm").write_text(FIXTURE, encoding="utf-8")
    index.build_index(folder / "gates.osm", folder / "gates.sqlite", reader="xml")
    return folder / "gates.sqlite"


def _settings(tmp_path, osm_index="") -> config.Settings:
    return replace(config.load(), osm_index=str(osm_index), cache_dir=tmp_path / "cache", work_dir=tmp_path / "out")


def _no_overpass(query, settings):
    raise AssertionError("Overpass must not be asked when an index is configured")


def test_kinds():
    assert gates.kind_of({"barrier": "gate"}) == "gate"
    assert gates.kind_of({"barrier": "swing_gate"}) == "gate"
    assert gates.kind_of({"barrier": "cattle_grid"}) == "cattle_grid"
    assert gates.kind_of({"ford": "stepping_stones"}) == "ford"
    assert gates.kind_of({"ford": "no"}) is None and gates.kind_of({"barrier": "bollard"}) is None
    assert gates.kind_of({"barrier": "gate", "ford": "yes"}) == "gate"


def test_a_race_circuit_is_never_a_ford():
    """Magny-Cours' raceway is tagged `ford=yes` in OpenStreetMap, over all its 4.4 km."""
    assert gates.is_ford_way({"highway": "unclassified", "ford": "yes"}) and gates.is_ford_way({"highway": "ford"})
    assert not gates.is_ford_way({"highway": "raceway", "ford": "yes"})
    assert not gates.is_ford_way({"highway": "residential", "ford": "no"})


def test_layout_6_keeps_the_gates_grids_and_fords_on_roads_and_tracks_but_not_a_tracks_signs(gated_index):
    found = index.road_nodes(gated_index, BOX)
    nodes = {e["id"]: e["tags"] for e in found["elements"]}
    # The road's grid, the track's gate (with its access, not its source), ford and grid. Not the track's stop sign, the
    # driveway's gate or the gate on no way.
    assert nodes == {2: {"barrier": "cattle_grid"}, 4: {"barrier": "gate", "access": "private"}, 5: {"ford": "yes"},
                     7: {"barrier": "cattle_grid"}}
    meta = index.metadata(gated_index)
    assert meta["schema"] == index.SCHEMA_VERSION and meta["road_node_barriers"] == "cattle_grid|gate|lift_gate|swing_gate"


def test_a_layout_5_index_has_only_the_roads_nodes(gated_index, tmp_path):
    old = tmp_path / "layout5.sqlite"
    old.write_bytes(gated_index.read_bytes())
    with closing(sqlite3.connect(old)) as con:
        con.execute("UPDATE meta SET value = '5' WHERE key = 'schema'")
        con.commit()
    assert [e["id"] for e in index.road_nodes(old, BOX)["elements"]] == [2]


def _overpass_answer(keep) -> dict:
    root = ET.fromstring(FIXTURE)
    nodes = {int(n.get("id")): n for n in root.iter("node")}
    elements, used = [], set()
    for w in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in w.iter("tag")}
        if keep(tags):
            refs = [int(nd.get("ref")) for nd in w.iter("nd")]
            used.update(refs)
            elements.append({"type": "way", "id": int(w.get("id")), "nodes": refs, "tags": tags})
    for i in sorted(used):
        n = nodes[i]
        e = {"type": "node", "id": i, "lat": float(n.get("lat")), "lon": float(n.get("lon"))}
        tags = {t.get("k"): t.get("v") for t in n.iter("tag")}
        if tags:
            e["tags"] = tags
        elements.insert(0, e)
    return {"version": 0.6, "elements": elements}


def test_overpass_gives_the_same_nodes_as_the_index(gated_index, tmp_path):
    def fake(query, settings):
        if "service|track" in query:
            return _overpass_answer(lambda t: t.get("highway") in ("service", "track"))
        return _overpass_answer(lambda t: t.get("highway") in overpass.DRIVABLE.split("|"))

    assert roads.road_nodes_for_bbox(BOX, _settings(tmp_path), fetch=fake)["elements"] == index.road_nodes(
        gated_index, BOX)["elements"]


def test_find_on_a_routed_line():
    xy = np.column_stack([np.arange(0.0, 1001.0, 50.0), np.zeros(21)])
    nodes = [{"id": 1, "xy": (300.0, 0.0), "tags": {"barrier": "gate"}},
             {"id": 2, "xy": (500.0, 0.2), "tags": {"barrier": "cattle_grid"}},
             {"id": 3, "xy": (510.0, 3.0), "tags": {"barrier": "gate"}},  # beside the route, not on it
             {"id": 4, "xy": (700.0, 0.0), "tags": {"ford": "yes"}},
             {"id": 5, "xy": (750.0, 0.0), "tags": {"highway": "stop"}}]
    seg = [{"highway": "track", "id": 7}] * 20
    seg[2:4] = [{"highway": "track", "ford": "yes", "id": 8}] * 2
    found = gates.find(xy, seg, nodes)
    assert [(g["node"], g["kind"], g["at_m"]) for g in found["gates"]] == [(1, "gate", 300.0), (2, "cattle_grid", 500.0)]
    assert [(f.get("node"), f.get("way"), f["from_m"], f["to_m"]) for f in found["fords"]] == [
        (None, 8, 100.0, 200.0), (4, None, 700.0, 700.0)]
    assert found["length_m"] == 1000.0


def test_the_route_stage_writes_the_gates_on_the_route(gated_index, tmp_path, monkeypatch):
    monkeypatch.setattr(overpass, "fetch", _no_overpass)
    work = WorkDir(tmp_path / "work")
    job = Job(track_id="forest_track", waypoints=[Waypoint(lon=147.3005, lat=-42.8), Waypoint(lon=147.3395, lat=-42.8)])
    result = route_stage.run(job, _settings(tmp_path, gated_index), work)
    found = route_stage.gates(work)
    assert [(g["node"], g["kind"]) for g in found["gates"]] == [(2, "cattle_grid"), (4, "gate"), (7, "cattle_grid")]
    assert [f["node"] for f in found["fords"]] == [5]
    assert result["gates"] == {"gates": 1, "cattle_grids": 2, "fords": 1}
    at = [g["at_m"] for g in found["gates"]]
    assert at == sorted(at) and 350 < at[0] < 380  # 0.0045 degrees of longitude east of the start


# -- a state's own records -------------------------------------------------------------------------------------------

LINE = np.column_stack([np.arange(0.0, 1001.0, 50.0), np.zeros(21)])
GRAVEL = [{"highway": "unclassified", "surface": "gravel", "id": 7}] * 20


def _record(i, kind, x, y=2.0, roads=None):
    """A state's record; its road runs beside the route at the point's own distance from it unless `roads` says."""
    along = [np.array([[x - 200.0, y], [x + 200.0, y]])]
    return {"id": i, "kind": kind, "xy": (x, y), "source": "nsw", "roads": along if roads is None else roads}


def test_a_state_record_is_on_the_route_only_where_its_own_road_runs_along_it_both_ways():
    side = [np.array([[305.0, 0.0], [305.0, 200.0]])]  # a gate in a side road's mouth
    two = [np.array([[300.0, 2.0], [0.0, 2.0]]), np.array([[300.0, 2.0], [600.0, 2.0]])]  # its road's lines meet there
    turns = [np.array([[0.0, 2.0], [300.0, 2.0]]), np.array([[300.0, 2.0], [300.0, 200.0]])]
    line = shapely.LineString(LINE)
    assert gates.on_route(line, _record(1, "gate", 300.0)) == pytest.approx(300.0)
    assert gates.on_route(line, _record(1, "gate", 300.0, roads=two)) == pytest.approx(300.0)
    assert gates.on_route(line, _record(1, "gate", 305.0, 5.0, roads=side)) is None
    assert gates.on_route(line, _record(1, "gate", 300.0, roads=turns)) is None
    assert gates.on_route(line, _record(1, "gate", 300.0, 14.0)) is None  # a road beside this one
    assert gates.on_route(line, _record(1, "gate", 300.0, roads=[])) is None


def test_the_source_with_more_of_a_kind_takes_it_and_never_both():
    nodes = [{"id": 1, "xy": (300.0, 0.0), "tags": {"barrier": "gate"}},
             {"id": 2, "xy": (500.0, 0.0), "tags": {"barrier": "cattle_grid"}},
             {"id": 4, "xy": (700.0, 0.0), "tags": {"ford": "yes"}}]
    records = [_record(11, "gate", 320.0),  # as many as OSM: OSM's stays
               _record(12, "cattle_grid", 505.0), _record(13, "cattle_grid", 800.0),
               _record(14, "floodway", 710.0), _record(15, "ford", 900.0)]
    found = gates.find(LINE, GRAVEL, nodes, records=records)
    assert [(g.get("node"), g.get("record")) for g in found["gates"]] == [
        (1, None), (None, "nsw:12"), (None, "nsw:13")]
    assert [f["record"] for f in found["fords"]] == ["nsw:15"]
    assert [f["record"] for f in found["floodways"]] == ["nsw:14"]
    assert found["gates"][1]["xy"] == [505.0, 0.0]  # on the route, not where the state has it
    assert gates.find(LINE, GRAVEL, nodes)["floodways"] == []


def test_a_state_gate_is_taken_only_on_a_minor_unsealed_road():
    def kinds(**tags):
        found = gates.find(LINE, [tags] * 20, [], records=[_record(1, "gate", 300.0), _record(2, "cattle_grid", 500.0)])
        return [g["kind"] for g in found["gates"]]

    assert kinds(highway="unclassified", surface="gravel") == ["gate", "cattle_grid"]
    assert kinds(highway="track") == ["gate", "cattle_grid"]
    assert kinds(highway="unclassified", surface="asphalt") == ["cattle_grid"]
    assert kinds(highway="unclassified") == ["cattle_grid"]
    assert kinds(highway="secondary", surface="gravel") == ["cattle_grid"]


def _nsw(monkeypatch, answer):
    from mapcreator.providers import road_points

    asked = []

    def post(url, form, settings):
        asked.append((url, form))
        return answer(url, form)

    monkeypatch.setattr(road_points, "_post", post)
    return asked


def test_nsw_gives_the_points_near_a_route_with_its_roads_through_them(tmp_path, monkeypatch):
    from mapcreator.providers.nsw import road_points as nsw

    def answer(url, form):
        if url.startswith(nsw.DEVICES):
            first = {"attributes": {"topoid": 1, "classsubtype": 1}, "geometry": {"x": 500100.0, "y": 6400001.0}}
            second = {"attributes": {"topoid": 2, "classsubtype": 2}, "geometry": {"x": 500300.0, "y": 6400001.0}}
            return ({"features": [first], "exceededTransferLimit": True} if form["resultOffset"] == 0
                    else {"features": [second]})
        if url.startswith(nsw.CROSSINGS):
            return {"features": [{"attributes": {"topoid": 3, "classsubtype": 3},
                                  "geometry": {"x": 500500.0, "y": 6400001.0}}]}
        return {"features": [{"attributes": {"topoid": 9}, "geometry": {
            "paths": [[[500000.0, 6400001.0], [500400.0, 6400001.0]]]}}]}

    asked = _nsw(monkeypatch, answer)
    route = np.array([[500000.0, 6400000.0], [500600.0, 6400000.0]])
    region = regions.australia(55)
    got = region.road_points(route, _settings(tmp_path))
    assert [(r["id"], r["kind"], r["source"], len(r["roads"])) for r in got] == [
        (1, "gate", "nsw", 1), (2, "cattle_grid", "nsw", 1), (3, "floodway", "nsw", 0)]
    assert region.road_points_attributions["nsw"].licence == "CC BY 4.0"
    assert all("operationalstatus = 1" in f["where"] for u, f in asked if "/5/" not in u)
    n = len(asked)
    assert region.road_points(route, _settings(tmp_path)) and len(asked) == n  # cached


def test_a_state_that_does_not_answer_or_is_not_the_routes_leaves_osms(tmp_path, monkeypatch, caplog):
    def down(url, form):
        raise httpx.ConnectError("down")

    asked = _nsw(monkeypatch, down)
    nsw_route = np.array([[500000.0, 6400000.0], [500600.0, 6400000.0]])
    assert regions.australia(55).road_points(nsw_route, _settings(tmp_path)) == []
    assert "no gates, cattle grids or fords" in caplog.text and asked
    asked.clear()
    in_queensland = np.array([[500000.0, 7400000.0], [500600.0, 7400000.0]])
    assert regions.australia(55).road_points(in_queensland, _settings(tmp_path)) == [] and not asked
    assert regions.TASMANIA.road_points is None


def test_the_route_stage_uses_and_credits_the_states_records(gated_index, tmp_path, monkeypatch):
    work = WorkDir(tmp_path / "work")
    job = Job(track_id="forest_track", waypoints=[Waypoint(lon=147.3005, lat=-42.8), Waypoint(lon=147.3395, lat=-42.8)])
    credit = regions.australia(55).road_points_attributions["nsw"]

    def points(route_xy, settings):
        s = shapely.LineString(route_xy)
        out = []
        for i, at in enumerate((900.0, 1300.0, 1700.0)):
            p = s.interpolate(at)
            out.append({"id": i, "kind": "floodway", "xy": (p.x, p.y), "source": "nsw", "roads": [np.asarray(route_xy)]})
        return out

    region = replace(regions.TASMANIA, road_points=points, road_points_attributions={"nsw": credit})
    monkeypatch.setattr(route_stage, "job_region", lambda waypoints: region)
    result = route_stage.run(job, _settings(tmp_path, gated_index), work)
    assert result["gates"] == {"gates": 1, "cattle_grids": 2, "fords": 0, "floodways": 3, "from_state_records": 3}
    assert credit.dataset in json.dumps(work.read_json(route_stage.STAGE, route_stage.ATTRIBUTIONS))

    def broken(route_xy, settings):
        raise RuntimeError("no")

    monkeypatch.setattr(route_stage, "job_region", lambda waypoints: replace(region, road_points=broken))
    assert route_stage.run(job, _settings(tmp_path, gated_index), work)["gates"]["fords"] == 1


# -- drawing ------------------------------------------------------------------------------------------------------

def _found(*items):
    return {"length_m": 1200.0, "gates": [{"node": n, "kind": k, "at_m": x, "xy": [x, 0.0]} for n, k, x in items]}


def test_a_gate_stands_open_beside_the_road_with_solid_posts_clear_of_it():
    c, sec = road()
    p = gates.place(_found((1, "gate", 300.0)), c, sec, FRAME, flat_top)
    assert p.stats["gates"] == 1 and p.stats["left_out"] == 0
    road_poly = shapely.box(0.0, -HALF, 1200.0, HALF)
    solid = [m for m in p.meshes if not m.renderable]
    assert solid and all(m.name.startswith("1WALL_GATE_") for m in solid)
    assert float(shapely.distance(road_poly, shapely.points(xy_of(solid))).min()) >= gates.POST_OUT_M - gates.POST_W
    # Nothing visual crosses the road: the leaf lies along the verge.
    vis = xy_of([m for m in p.meshes if m.renderable])
    assert not shapely.contains_xy(shapely.box(0.0, -HALF + 0.05, 1200.0, HALF - 0.05), vis[:, 0], vis[:, 1]).any()
    # The fence runs off each post away from the road.
    assert np.abs(vis[:, 1]).max() == pytest.approx(HALF + gates.POST_OUT_M + gates.FENCE_M + gates.FENCE_POST_W / 2,
                                                    abs=0.05)
    heights = np.concatenate([m.positions[:, 1] for m in p.meshes if m.renderable])
    assert heights.max() == pytest.approx(GROUND + gates.POST_TOP_M, abs=0.01)  # the posts' tops, on flat ground
    assert gates.TEXTURE in p.textures and gates.MATERIAL in p.materials


def test_a_cattle_grid_lies_on_the_road_and_only_its_posts_are_solid():
    c, sec = road()
    p = gates.place(_found((2, "cattle_grid", 600.0)), c, sec, FRAME, flat_top)
    assert p.stats["cattle_grids"] == 1
    vis = np.concatenate([m.positions for m in p.meshes if m.renderable]).astype(float)
    on_road = np.abs(FRAME.from_ac(vis)[1]) < HALF - 0.01
    assert on_road.any()
    h = vis[on_road, 1] - GROUND
    assert h.min() >= 0.0 and h.max() <= gates.GRID_PROUD_M + 1e-4


def test_gates_near_an_end_in_a_mouth_or_mapped_twice_are_left_out():
    c, sec = road()
    blocked = np.zeros(len(c["s"]), bool)
    blocked[700:710] = True
    p = gates.place(_found((1, "gate", 50.0), (2, "gate", 1150.0), (3, "gate", 400.0), (4, "gate", 403.0),
                           (5, "gate", 705.0)), c, sec, FRAME, flat_top, blocked=blocked)
    assert {r["node"]: r.get("left_out") for r in p.records} == {
        1: "near_an_end", 2: "near_an_end", 3: None, 4: "mapped_twice", 5: "on_a_bridge_in_a_tunnel_or_a_mouth"}


def test_a_ford_dips_gently_and_the_water_lies_in_its_bottom():
    c, sec = road()
    s, z = c["s"], c["z"].copy()
    d = gates.dip(s, z, [(500.0, 500.0), (800.0, 820.0)])
    assert [r["added_m"] for r in d.records] == [gates.FORD_DIP_M, gates.FORD_DIP_M]
    assert (z + d.dz).min() == pytest.approx(GROUND - gates.FORD_DIP_M)
    assert np.all(d.dz[(s < 485) | ((s > 515) & (s < 785)) | (s > 835)] == 0.0)
    # Gentle: at most 0.33 g extra at 80 km/h, and the slope and curvature are the dip's own.
    assert np.abs(d.dvc).max() * (80 / 3.6) ** 2 / 9.81 < 0.34
    assert np.allclose(np.gradient(d.dz, s)[1:-1], d.dgrade[1:-1], atol=2e-3)
    c2 = dict(c, z=z + d.dz)
    water = gates.water_meshes(d.records, c2, sec, FRAME, ground=_ground(c2))
    assert len(water) == 2 and {m.material for m in water} == {gates.WATER_MATERIAL}
    level = GROUND - gates.FORD_DIP_M + gates.WATER_DEPTH_M  # over the dip's lowest point
    e, n, h = FRAME.from_ac(water[0].positions.astype(float))
    on_road = np.abs(n) <= HALF
    assert on_road.any() and h.max() == pytest.approx(level, abs=1e-3)
    road_e = e[on_road & (h > _ground(c2)(e, n))]
    assert 496.5 < road_e.min() < 498.5 and 501.5 < road_e.max() < 503.5
    # Every triangle faces up, as the lakes' and the road's do, or AC culls it from above (in game, 14 Dec).
    for m in water:
        p = m.positions.astype(float)[m.triangles]
        assert (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 1] > 0).all()
        assert (m.normals[:, 1] > 0).all() and np.allclose(np.linalg.norm(m.normals, axis=1), 1.0, atol=1e-5)


def _ground(c, beside=lambda e, n, road: road):
    """The built ground: the road's height across the road, and `beside` (e, n, the road's height there) off it."""
    def ground(e, n):
        e, n = np.broadcast_arrays(np.asarray(e, float), np.asarray(n, float))
        road_z = np.interp(e, c["s"], c["z"])
        return np.where(np.abs(n) <= HALF + 1e-3, road_z, beside(e, n, road_z))  # a float32 vertex on the edge
    return ground


def _edges_over_ground(m, ground):
    """How far above the ground the mesh's open edges stand, at each of their ends."""
    e = np.sort(np.concatenate([m.triangles[:, [0, 1]], m.triangles[:, [1, 2]], m.triangles[:, [2, 0]]]), axis=1)
    pairs, count = np.unique(e, axis=0, return_counts=True)
    rim = np.unique(pairs[count == 1])
    x, y, h = FRAME.from_ac(m.positions.astype(float)[rim])
    return h - ground(x, y)


@pytest.mark.parametrize("beside", [
    lambda e, n, road: np.full(e.shape, GROUND + 1.0),  # a bank at the road's edge
    lambda e, n, road: np.where(np.abs(n) > HALF + 5.0, GROUND + 1.0, GROUND - 1.0),  # a bank 5 m out
    lambda e, n, road: np.full(e.shape, GROUND - 1.0),  # no bank: a metre under the road all round
    lambda e, n, road: road - 0.45 * (np.abs(n) - HALF),  # a gully falling away on both sides
    lambda e, n, road: road - 0.3 * n,  # a creek across: a bank on one side, falling away on the other
])
def test_the_water_never_ends_in_a_cut_edge_above_the_ground(beside):
    """In game (21 Dec) the water ended in a straight cut where the bank was more than 3 m out."""
    c, sec = road()
    d = gates.dip(c["s"], c["z"], [(500.0, 500.0)])
    c2 = dict(c, z=c["z"] + d.dz)
    ground = _ground(c2, beside)
    (w,) = gates.water_meshes(d.records, c2, sec, FRAME, ground=ground)
    assert _edges_over_ground(w, ground).max() <= 1e-3
    _, n, h = FRAME.from_ac(w.positions.astype(float))
    assert h.max() <= d.records[0]["level"] + 1e-4
    assert np.abs(n).max() <= HALF + gates.WATER_OUT_M + gates.WATER_GRID_M + 0.01


def test_a_hollow_beside_the_ford_that_isnt_joined_to_it_stays_dry():
    c, sec = road()
    d = gates.dip(c["s"], c["z"], [(500.0, 500.0)])
    c2 = dict(c, z=c["z"] + d.dz)
    ground = _ground(c2, lambda e, n, road: np.where(np.abs(n) > HALF + 3.0, GROUND - 1.0, GROUND + 1.0))
    (w,) = gates.water_meshes(d.records, c2, sec, FRAME, ground=ground)
    assert np.abs(FRAME.from_ac(w.positions.astype(float))[1]).max() <= HALF + gates.WATER_GRID_M + 0.01


def test_grass_fx_keeps_off_the_fords_water():
    text = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t",
                                  water_materials=["water"], shallow_water=[gates.WATER_MATERIAL],
                                  grass_free=[gates.WATER_MATERIAL])
    assert f"OCCLUDING_MATERIALS=road, {gates.WATER_MATERIAL}\r\n" in text


def test_the_fords_water_takes_csps_shader_with_the_ground_showing_through():
    def text(**kw):
        return package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t", **kw)

    own = "[Material_Water]\r\nMaterials=ford_water\r\nType=POND\r\nUseAlphaFromDiffuse=1\r\n"
    include = "[INCLUDE: common/materials_track.ini]"
    both = text(water_materials=["water"], shallow_water=[gates.WATER_MATERIAL])
    assert own in both and "Materials=water\r\nType=LAKE\r\n" in both and both.count(include) == 1
    ford = text(shallow_water=[gates.WATER_MATERIAL])
    assert own in ford and ford.index(include) < ford.index(own)
    assert "UseAlphaFromDiffuse" not in text(water_materials=["water"]) and include not in text()


def test_a_ford_the_ground_already_dips_is_left_and_one_on_a_bridge_or_at_an_end_is_skipped():
    c, _ = road()
    s = c["s"]
    z = GROUND - 0.5 * np.exp(-((s - 500.0) / 4.0) ** 2)
    skip = np.zeros(len(s), bool)
    skip[795:805] = True
    d = gates.dip(s, z, [(500.0, 500.0), (800.0, 800.0), (5.0, 5.0)], skip=skip)
    assert d.records[0]["added_m"] == 0.0 and d.records[0]["ground_dip_m"] == pytest.approx(0.5, abs=0.01)
    assert d.records[1]["left_out"] == "on_a_bridge_or_in_a_tunnel" and d.records[2]["left_out"] == "at_an_end"
    assert not d.dz.any()


def test_the_preview_note_says_how_they_are_drawn():
    assert "drawn open" in route_stage.gates_message() and "water" in route_stage.gates_message(1)
    assert json.dumps(route_stage.gates_message(3)).isascii()


def test_the_mesh_stage_draws_the_gates_and_the_fords_water(tmp_path, monkeypatch):
    from mapcreator.core.scene import Scene
    from mapcreator.pipeline import mesh_stage, profile_stage
    from tests.test_tunnels import _stage_work, flat

    work, region = _stage_work(tmp_path, flat, rows=None)
    c = np.load(work.root / profile_stage.STAGE / "centreline.npz")
    x0, y0 = (float(v) for v in c["xy"][0])
    work.write_json(route_stage.STAGE, gates.FILE, {
        "version": 1, "length_m": 400.0,
        "gates": [{"node": 1, "kind": "gate", "at_m": 160.0, "xy": [x0 + 160.0, y0]},
                  {"node": 2, "kind": "cattle_grid", "at_m": 240.0, "xy": [x0 + 240.0, y0]}],
        "fords": [{"node": 3, "kind": "ford", "at_m": 300.0, "from_m": 300.0, "to_m": 300.0, "xy": [x0 + 300.0, y0]}]})
    work.write_json(profile_stage.STAGE, gates.FORDS_FILE, {"version": 1, "fords": [
        {"node": 3, "from_s": 300.0, "to_s": 300.0, "added_m": 0.3, "level": float(c["z"][300]) + 0.05}]})
    monkeypatch.setattr(mesh_stage, "job_region", lambda waypoints: region)
    job = Job(track_id="t", waypoints=[Waypoint(lon=147.30, lat=-42.80), Waypoint(lon=147.31, lat=-42.80)])
    out = mesh_stage.run(job, config.load(), work)
    assert out["gates"]["gates"] == 1 and out["gates"]["cattle_grids"] == 1 and out["ford_water"] == 1
    drawn = work.read_json(mesh_stage.STAGE, mesh_stage.GATES)["drawn"]
    assert [d["kind"] for d in drawn] == ["gate", "cattle_grid"]
    scene = Scene.load(work.root / mesh_stage.STAGE)
    names = {m.name for m in scene.meshes}
    assert {"GATE_0", "1WALL_GATE_1", "FORD_0"} <= names
    assert scene.materials[gates.MATERIAL].texture == gates.TEXTURE
    assert scene.materials[gates.WATER_MATERIAL].texture == gates.WATER_TEXTURE


def test_a_ford_where_the_creek_only_runs_after_rain_is_dry():
    plain, tagged = {"ford": "yes"}, {"ford": "yes", "seasonal": "yes"}
    for look, sealed, loose in ((grass.TASMANIA, False, False), (grass.TEMPERATE, False, False),
                                (grass.TEMPERATE_DRY, True, False), (grass.SAVANNA_LOOK, True, False),
                                (grass.ARID, True, True)):
        assert (gates.runs_dry(plain, look, True), gates.runs_dry(plain, look, False)) == (sealed, loose), look.key
        assert gates.runs_dry(tagged, look, False)
    assert not gates.runs_dry({"seasonal": "no"}, grass.TEMPERATE, True)


def test_the_gates_faces_point_out_and_the_grid_s_pit_and_rails_face_up():
    c, sec = road()
    p = gates.place(_found((2, "cattle_grid", 600.0)), c, sec, FRAME, flat_top)
    (vis,) = [m for m in p.meshes if m.renderable]
    t = vis.positions.astype(float)[vis.triangles]
    geo = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    flat = np.abs(geo[:, 1]) > 0.9 * np.linalg.norm(geo, axis=1)
    on_road = np.abs(FRAME.from_ac(t.mean(axis=1))[1]) < HALF - 0.01
    assert (flat & on_road).any() and (geo[flat & on_road, 1] > 0).all()


def test_the_fence_wire_follows_the_ground_over_a_bank():
    c, sec = road()

    def bank(e, n):  # the ground rises 2 m between 2 and 4 m past the right-hand post
        e, n = np.broadcast_arrays(np.asarray(e, float), np.asarray(n, float))
        d = np.abs(n) - (HALF + gates.POST_OUT_M)
        return GROUND + np.clip((d - 2.0), 0.0, 2.0) * (n < 0)

    p = gates.place(_found((1, "gate", 300.0)), c, sec, FRAME, bank)
    pos = np.concatenate([m.positions for m in p.meshes if m.renderable]).astype(float)
    e, n, h = FRAME.from_ac(pos)
    # Where the bank has levelled off (5-8 m out), the top wire is 1.05 m above it, not cutting under it.
    out = -(n + HALF + gates.POST_OUT_M)
    top = (out > 4.5) & (out < 7.5) & (h > GROUND + 2.5)  # between the pickets at 4 and 8 m
    assert top.any() and h[top].max() == pytest.approx(GROUND + 2.0 + gates.FENCE_WIRES[-1], abs=0.05)


def test_a_tree_in_the_ford_s_water_is_found_and_one_on_its_bank_isn_t():
    """In game (22 Dec) two trees stood in a ford's water."""
    c, sec = road()
    d = gates.dip(c["s"], c["z"], [(500.0, 500.0)])
    c2 = dict(c, z=c["z"] + d.dz)
    ground = _ground(c2, lambda e, n, road: np.where(n > 0, GROUND + 1.0, GROUND - 1.0))  # a bank on one side
    (w,) = gates.water_meshes(d.records, c2, sec, FRAME, ground=ground)
    e, n = np.meshgrid(np.arange(470.0, 530.0, 1.3), np.arange(-20.0, 20.0, 1.3))
    pts = np.column_stack([e.ravel(), n.ravel()])
    pts = pts[np.abs(pts[:, 1]) > HALF + 1.0]
    wet = gates.in_water(d.records, c2, sec, pts, ground(pts[:, 0], pts[:, 1]))
    assert wet.any() and not wet[pts[:, 1] > 0].any()
    # As drawn: the water's mesh lies over the ground at each, and nowhere else.
    from mapcreator.core import validate
    top = validate._Cover(w.positions.astype(float)[w.triangles]).top(FRAME.to_ac(pts[:, 0], pts[:, 1],
                                                                                0 * pts[:, 0])[:, [0, 2]])
    drawn = np.nan_to_num(top + FRAME.h0, nan=-1e9) > ground(pts[:, 0], pts[:, 1])
    assert (drawn == wet).mean() > 0.97
    assert not gates.in_water([{"from_s": 1.0, "to_s": 2.0, "left_out": "at_an_end"}], c2, sec, pts, pts[:, 0]).any()


def test_a_states_gate_is_drawn_and_named_by_its_record():
    c, sec = road()
    found = {"length_m": 1200.0, "gates": [
        {"record": "nsw:5", "source": "nsw", "kind": "gate", "at_m": 300.0, "xy": [300.0, 0.0]}]}
    p = gates.place(found, c, sec, FRAME, flat_top)
    assert p.stats["gates"] == 1 and p.records[0]["record"] == "nsw:5" and "node" not in p.records[0]


def _climbing_ford(grade=0.12):
    c, sec = road()
    z = GROUND + grade * (c["s"] - 500.0)
    d = gates.dip(c["s"], z, [(500.0, 500.0)])
    return dict(c, z=z + d.dz), sec, d.records


@pytest.mark.parametrize("beside", [
    lambda e, n, road: road,
    lambda e, n, road: road - 1.0,  # the ground drops a metre at the road's edge
    lambda e, n, road: road + 0.5 * np.abs(np.abs(n) - HALF),  # a cutting
])
def test_a_ford_on_a_climb_has_running_water_across_the_road_there(beside):
    """In game (27 Dec) a ford on a 15% climb had none: so shallow a dip has no low point there."""
    c, sec, recs = _climbing_ford()
    ground = _ground(c, beside)
    (w,) = gates.water_meshes(recs, c, sec, FRAME, ground=ground)
    e, n, h = FRAME.from_ac(w.positions.astype(float))
    deep = h - ground(e, n)
    on_road = (np.abs(n) <= HALF) & (deep > 0)
    assert 496.5 < e[on_road].min() < 498.5 and 501.5 < e[on_road].max() < 503.5
    assert n[on_road].min() < -HALF + 0.5 and n[on_road].max() > HALF - 0.5
    # A fold of the ground, as at the drop, lifts it by up to as much again.
    assert deep.max() <= 2 * gates.RUN_DEPTH_M + 1e-3 and _edges_over_ground(w, ground).max() <= 1e-3
    assert w.uvs[:, 1].min() > 0.0 and w.uvs[:, 1].max() < 1.0


def test_running_water_isnt_drawn_up_a_high_bank():
    c, sec, recs = _climbing_ford()
    ground = _ground(c, lambda e, n, road: np.where(n > 0, road + (np.abs(n) - HALF), road))
    (w,) = gates.water_meshes(recs, c, sec, FRAME, ground=ground)
    e, n, h = FRAME.from_ac(w.positions.astype(float))
    wet = h > ground(e, n) + 1e-3
    assert n[wet].max() < HALF + 1.0 and n[wet].min() < -HALF - 2.0


def test_the_water_doesnt_hang_over_a_bank_that_falls_away():
    """In game (27 Dec) it stood 1.0-1.5 m above the ground, 6 to 9 m from the road's middle."""
    c, sec = road()
    d = gates.dip(c["s"], c["z"], [(500.0, 500.0)])
    c2 = dict(c, z=c["z"] + d.dz)
    ground = _ground(c2, lambda e, n, road: road - 1.0 - 0.3 * (np.abs(n) - HALF))
    (w,) = gates.water_meshes(d.records, c2, sec, FRAME, ground=ground)
    e, n, h = FRAME.from_ac(w.positions.astype(float))
    assert (h - ground(e, n)).max() <= 2 * gates.RUN_DEPTH_M + 1e-3


def test_the_fords_water_shows_the_ground_by_how_deep_it_is():
    from mapcreator.core import textures

    alpha = np.asarray(textures.LIBRARY[gates.WATER_TEXTURE]())[..., 3].astype(float).mean(axis=1) / 255
    assert (np.diff(alpha) >= 0).all() and alpha[0] < 0.05 and alpha[-1] > 0.8
    assert 0.5 < alpha[int(len(alpha) * gates.RUN_DEPTH_M / gates.WATER_TEXTURE_DEPTH_M)] < 0.8
    assert gates.water_materials()[gates.WATER_MATERIAL].kind == "alpha_blend"


def test_the_water_is_level_to_the_foot_of_a_bank_and_doesnt_climb_it():
    """In game (27 Dec) it lay up the bank like a lump, or stopped on it in a sawtooth."""
    c, sec, recs = _climbing_ford(0.0)
    ground = _ground(c, lambda e, n, road: road + 0.6 * np.maximum(np.abs(n) - HALF - 1.0, 0.0))
    (w,) = gates.water_meshes(recs, c, sec, FRAME, ground=ground)
    e, n, h = FRAME.from_ac(w.positions.astype(float))
    wet = h > ground(e, n) + 1e-3
    assert h[wet].max() <= GROUND - gates.FORD_DIP_M + gates.RUN_DEPTH_M + 0.02
    assert np.abs(n[wet]).max() <= HALF + 1.0 + gates.RUN_DEPTH_M / 0.6 + gates.WATER_GRID_M


def test_no_ground_stands_through_the_water_where_it_folds():
    from mapcreator.core import validate

    c, sec, recs = _climbing_ford()

    def beside(e, n, road):  # breaks of slope that don't lie on the water's grid
        out = np.abs(n) - HALF
        return road - 0.3 * out - 0.8 * np.clip(out - 1.13, 0.0, 1.0) + 0.5 * np.clip(out - 3.07, 0.0, 9.0)

    ground = _ground(c, beside)
    (w,) = gates.water_meshes(recs, c, sec, FRAME, ground=ground)
    e, n = np.meshgrid(np.arange(499.0, 501.0, 0.05), np.arange(-HALF - 3.8, -HALF, 0.05))
    top = validate._Cover(w.positions.astype(float)[w.triangles]).top(
        FRAME.to_ac(e.ravel(), n.ravel(), 0 * e.ravel())[:, [0, 2]]) + FRAME.h0
    assert (top > ground(e.ravel(), n.ravel())).all()
