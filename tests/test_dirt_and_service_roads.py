"""Forestry tracks, phase 2: the DIRT surface (its class, style codes, `surfaces.ini` entry, texture, the AI's pace and
every place a road mesh is named by its surface), soft tracks (grade 4 and 5) routed and noted in the preview, and
public service roads routed as tracks are, while driveways and car parks stay mouths."""

import ast
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import httpx
import numpy as np
import pytest
from pyproj import Transformer

from mapcreator import config
from mapcreator.core import ai_line, crossing_roads, grass, mesh, package, section as sec, stubs, textures, validate
from mapcreator.core.layout import AI_DIRT_PACE, AI_GRAVEL_PACE
from mapcreator.core.scene import LocalFrame
from mapcreator.job import Job, Waypoint
from mapcreator.pipeline import route_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import graph, index, overpass, roads
from mapcreator.service.routing import DevRouter, GraphHopperRouter, NoRoute

IDENT = Transformer.from_crs(4326, 4326, always_xy=True)
SRC = Path(__file__).resolve().parents[1] / "src" / "mapcreator"
GH = Path(__file__).resolve().parents[1] / "deploy" / "graphhopper"


# ----- the surface class -----

def test_dirt_surfaces_and_soft_tracks_are_dirt():
    assert sec.LOOSE == {sec.UNSEALED, sec.DIRT} and sec.loose(sec.DIRT) and not sec.loose(sec.SEALED)
    assert not sec.loose(None)
    for value in ("dirt", "earth", "ground", "mud", "sand"):
        assert sec.surface_class({"surface": value}) == sec.DIRT
    assert sec.surface_class({"surface": "gravel"}) == sec.UNSEALED
    assert sec.track_surface({"highway": "track", "tracktype": "grade4"}) == sec.DIRT
    assert sec.track_surface({"highway": "track", "tracktype": "Grade5"}) == sec.DIRT
    assert sec.track_surface({"highway": "track", "tracktype": "grade3"}) == sec.UNSEALED
    assert sec.track_surface({"highway": "track"}) == sec.UNSEALED


@pytest.mark.parametrize("tags,surface,width,style", [
    # A soft track with no surface: dirt, 3.2 m, one lane with the grass strip.
    ({"highway": "track", "tracktype": "grade4"}, sec.DIRT, 3.2, "dirt_narrow"),
    ({"highway": "track", "tracktype": "grade5"}, sec.DIRT, 3.2, "dirt_narrow"),
    # A soft track whose surface says gravel stays gravel, at the soft tracks' width.
    ({"highway": "track", "tracktype": "grade4", "surface": "gravel"}, sec.UNSEALED, 3.2, "gravel_narrow"),
    ({"highway": "track", "tracktype": "grade5", "surface": "asphalt"}, sec.SEALED, 3.2, "road_plain"),
    # A dirt road: the unsealed width and lanes, drawn as dirt.
    ({"highway": "unclassified", "surface": "dirt"}, sec.DIRT, 5.0, "dirt_narrow"),
    ({"highway": "tertiary", "surface": "ground"}, sec.DIRT, 5.5, "dirt"),
    ({"highway": "track", "tracktype": "grade2", "surface": "sand"}, sec.DIRT, 4.0, "dirt_narrow"),
    # A firmer track with no surface is gravel, as before.
    ({"highway": "track", "tracktype": "grade3"}, sec.UNSEALED, 3.7, "gravel_narrow"),
])
def test_run_sections_draw_dirt(tags, surface, width, style):
    run = sec.run_sections([tags], [500.0])[0]
    assert (run.surface, run.width_m, sec.STYLES[run.style]) == (surface, width, style)


def test_a_soft_track_beside_a_sealed_road_is_dirt_in_its_own_right_and_gravel_beside_it_stays_gravel():
    tags = [{"highway": "secondary", "surface": "asphalt"}, {"highway": "track", "tracktype": "grade4"},
            {"highway": "track", "tracktype": "grade2", "surface": "gravel"}]
    out = sec.run_sections(tags, [2000.0, 500.0, 500.0])
    assert [r.surface for r in out] == [sec.SEALED, sec.DIRT, sec.UNSEALED]
    assert not out[1].tagged
    # With nothing tagged at all, a soft track is dirt and a firmer one gravel.
    none = sec.run_sections([{"highway": "track", "tracktype": "grade5"}, {"highway": "track"}], [500.0, 500.0])
    assert [r.surface for r in none] == [sec.DIRT, sec.UNSEALED]


# ----- style codes -----

def test_style_codes():
    assert sec.STYLES[:4] == ("road", "road_plain", "gravel", "gravel_narrow")  # unchanged: sealed tracks as before
    assert sec.STYLES[4:] == ("dirt", "dirt_narrow")
    assert [sec.style_code(False, False), sec.style_code(False, True), sec.style_code(True, False),
            sec.style_code(True, True), sec.style_code(True, False, True), sec.style_code(True, True, True)] == [
        0, 1, 2, 3, 4, 5]
    codes = np.arange(6)
    assert sec.is_unsealed(codes).tolist() == [False, False, True, True, True, True]
    assert sec.is_dirt(codes).tolist() == [False, False, False, False, True, True]
    assert [sec.mesh_key(k) for k in codes] == ["1ROAD"] * 2 + ["1GRAVEL"] * 2 + ["1DIRT"] * 2
    assert [sec.surface_of_style(k) for k in codes] == [sec.SEALED] * 2 + [sec.UNSEALED] * 2 + [sec.DIRT] * 2
    assert [sec.surface_key(s) for s in (sec.SEALED, sec.UNSEALED, sec.DIRT)] == ["1ROAD", "1GRAVEL", "1DIRT"]
    assert sec.style_for(sec.DIRT, True) == 5 and sec.style_for(sec.UNSEALED, False) == 2
    assert sec.style_for(sec.SEALED, True) == 1
    assert sec.tile_m(sec.DIRT, 12.0, 24.0) == sec.tile_m(sec.UNSEALED, 12.0, 24.0) == 24.0
    assert sec.tile_m(sec.SEALED, 12.0, 24.0) == 12.0


def test_every_style_has_a_texture_a_throat_band_and_a_road_prefix():
    for name in sec.STYLES:
        assert mesh.ROAD_TEXTURE[name] in textures.LIBRARY
        assert name in stubs.THROAT_U and name in stubs.TEXTURE_WIDTH_M
    assert stubs.THROAT_U["dirt"] == stubs.THROAT_U["gravel"]
    assert stubs.THROAT_U["dirt_narrow"] == stubs.THROAT_U["gravel_narrow"]
    assert mesh.ROAD_PREFIXES == ("1ROAD", "1GRAVEL", "1DIRT")
    assert "dirt_narrow" in grass.VERGE_MATERIALS  # its grass strip, as gravel_narrow's


# ----- surfaces.ini -----

def _sections(text: str) -> list[dict]:
    out = []
    for line in text.split(package.CRLF):
        if line.startswith("["):
            out.append({})
        elif "=" in line:
            k, v = line.split("=", 1)
            out[-1][k] = v
    return out


def test_the_dirt_surface():
    d = package.DIRT_SURFACE
    assert set(d) == set(package.GRAVEL_SURFACE)  # the same AC and CSP fields as GRAVEL's
    assert (d["KEY"], d["FRICTION"], d["DAMPING"], d["DIRT_ADDITIVE"]) == ("DIRT", "0.72", "0.03", "1.0")
    assert (d["WAV"], d["IS_VALID_TRACK"], d["_EXT_SURFACE_TYPE"]) == ("gravel.wav", "1", "GRAVEL")
    assert d["_EXT_SURFACE_TYPE_MODIFIER"] == "LOOSE" and package.GRAVEL_SURFACE["_EXT_SURFACE_TYPE_MODIFIER"] == "REGULAR"
    assert float(d["FRICTION"]) < float(package.GRAVEL_SURFACE["FRICTION"])
    assert "DIRT" in package.SURFACE_KEYS and "DIRT" in package.ROAD_KEYS
    # No KEY contains another, so a mesh name matches exactly one.
    keys = package.SURFACE_KEYS + ("WALL",)
    assert all(a == b or a not in b for a in keys for b in keys)


def test_surfaces_ini_adds_dirt_last_and_only_when_asked():
    before = package.surfaces_ini(gravel=True, footway=True)
    assert "DIRT" not in package.surface_keys(before)
    with_dirt = package.surfaces_ini(gravel=True, footway=True, dirt=True)
    assert with_dirt.startswith(before.rstrip(package.CRLF))  # what was there is unchanged, numbered as before
    sections = _sections(with_dirt)
    assert [s["KEY"] for s in sections] == ["ROAD", "GRASS", "GRAVEL", "FOOTWAY", "DIRT"]
    assert sections[-1] == package.DIRT_SURFACE
    assert [s["KEY"] for s in _sections(package.surfaces_ini(dirt=True))] == ["ROAD", "GRASS", "DIRT"]
    assert with_dirt.isascii()


def test_the_validator_wants_dirt_defined_for_a_dirt_mesh():
    names = ["1ROAD_000", "1DIRT_001", "1GRASS_V001L"]
    assert validate.undefined_surfaces(names, package.surfaces_ini()) == ["1DIRT_001"]
    assert validate.undefined_surfaces(names, package.surfaces_ini(dirt=True)) == []


# ----- the texture -----

def test_the_dirt_texture_is_the_gravel_s_drawing_darker_and_looser():
    gravel, dirt = textures.gravel_road(), textures.dirt_road()
    assert dirt.size == gravel.size and dirt.mode == gravel.mode
    g, d = textures.mean_colour(gravel), textures.mean_colour(dirt)
    assert d.sum() < 0.85 * g.sum()  # darker
    assert d[2] / d[0] < g[2] / g[0]  # browner (less blue against red)
    assert textures.DIRT_LOOK.light_share < textures.GRAVEL_LOOK.light_share  # fewer stones
    assert np.std(np.asarray(dirt, float).mean(axis=2)) > 0  # not flat
    # The narrow one has the grass strip down the middle, as the gravel's.
    narrow = np.asarray(textures.dirt_road_narrow(), float)
    middle, wheels = narrow[:, 250:262], narrow[:, 150:200]
    assert (middle[..., 1] - middle[..., 0]).mean() > (wheels[..., 1] - wheels[..., 0]).mean()
    # A track with dirt and no gravel colours its dust from the dirt.
    assert textures.tyre_dirt_colours("dirt_road")["DIRT_COLOR_A"] == textures.hex_colour(d)
    assert textures.tyre_dirt_colours()["DIRT_COLOR_A"] == textures.hex_colour(g)


# ----- every road mesh named by its surface -----

FRAME = LocalFrame(0.0, 0.0, 0.0)


def _straight(n=401, style=4):
    s = np.arange(n, dtype=float)
    xy = np.column_stack([s, np.zeros(n)])
    rb = mesh.build_ribbon(xy, np.full(n, 10.0), np.zeros(n), np.zeros(n), np.full(n, 1.6), np.full(n, 1.6),
                           np.full(n, 0.045), np.full(n, 0.045), lambda x, y: np.full(np.shape(x), 10.0))
    return s, rb, np.full(n, style, np.int8)


def test_the_route_s_dirt_chunks_are_1dirt_and_a_change_of_surface_starts_a_chunk():
    s, rb, style = _straight()
    style[200:] = 3  # gravel_narrow from 200 m
    meshes = mesh.ribbon_meshes(rb, s, FRAME, style=style)
    roads = [m for m in meshes if m.name.startswith(mesh.ROAD_PREFIXES)]
    assert [(m.name, m.material) for m in roads] == [("1DIRT_000", "dirt"), ("1GRAVEL_001", "gravel_narrow")]
    # The dirt takes the gravel's repeat along the road.
    assert roads[0].uvs[:, 1].max() == pytest.approx(200.0 / textures.GRAVEL_TILE_M, abs=1e-4)


def test_no_road_mesh_is_named_by_a_gravel_only_rule():
    """Every place in core/ and pipeline/ that names a road mesh by its surface goes through `section`'s helpers, so
    dirt can't fall through to 1GRAVEL or 1ROAD: no `"1GRAVEL" if ...` and no `== sec.UNSEALED` left."""
    found = []
    for path in list((SRC / "core").glob("*.py")) + list((SRC / "pipeline").glob("*.py")):
        if path.name == "section.py":  # where the helpers are
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.IfExp) and isinstance(node.body, ast.Constant) and node.body.value == "1GRAVEL":
                found.append(f"{path.name}:{node.lineno}")
            if (isinstance(node, ast.Compare) and isinstance(node.comparators[0], ast.Attribute)
                    and node.comparators[0].attr == "UNSEALED" and isinstance(node.ops[0], (ast.Eq, ast.NotEq))):
                found.append(f"{path.name}:{node.lineno}")
    assert found == []


def test_a_dirt_side_road_s_stub_is_dirt():
    n = 1001
    s = np.arange(n, dtype=float)
    c = {"s": s, "xy": np.column_stack([s, np.zeros(n)]), "heading": np.zeros(n), "curvature": np.zeros(n),
         "z": np.full(n, 10.0), "grade": np.zeros(n)}
    section = {"half_left": np.full(n, 3.2), "half_right": np.full(n, 3.2), "slope_left": np.full(n, sec.CROWN),
               "slope_right": np.full(n, sec.CROWN), "style": np.full(n, 4, np.int8)}  # the route itself is dirt

    def junction(jid, x, tags):
        line = [[x, d] for d in np.linspace(0, 100, 21)]
        return {"id": jid, "at_m": x, "xy": [x, 0.0], "side": "left", "angle_deg": 90.0, "line": line,
                "length_m": 100.0, "ends": "length", "highway": "unclassified", "closure": "minor",
                "name": f"Side Road {jid}", "tags": {"highway": "unclassified", **tags}, "width_m": 5.0}

    flat = lambda x, y: np.full(np.shape(x), 10.0)  # noqa: E731
    plan = stubs.plan([junction(0, 300.0, {"surface": "dirt"}), junction(1, 600.0, {})], c, section, flat)["stubs"]
    # Tagged dirt, and untagged on a dirt road: dirt, as the mainline is where it meets it.
    assert [(st["surface"], st["style"]) for st in plan] == [(sec.DIRT, "dirt_narrow")] * 2
    assert all(st["crown"] == sec.CROWN_UNSEALED for st in plan)
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], section["half_left"],
                           section["half_right"], section["slope_left"], section["slope_right"], flat)
    built = stubs.build(plan, rb, s, FRAME, flat, skirt=True, main_xy=c["xy"])
    assert sorted(m.name for m in built.meshes if not m.name.startswith("1GRASS")) == ["1DIRT_J000N", "1DIRT_J001N"]


def test_a_dirt_crossing_road_looks_dirt():
    look = crossing_roads._look({"highway": "unclassified", "tags": {"surface": "earth"}}, 1.0)
    assert (look["surface"], look["style"], look["width_m"], look["crown"]) == (
        sec.DIRT, "dirt_narrow", 5.0, sec.CROWN_UNSEALED)


# ----- the AI's pace and the track's files -----

def test_a_dirt_run_gets_its_own_slower_hint():
    assert AI_DIRT_PACE < AI_GRAVEL_PACE
    s = np.arange(0.0, 3001.0, 1.0)
    unsealed = (s >= 500) & (s < 2500)
    dirt = (s >= 1500) & (s < 2500)
    runs = track_stage.unsealed_runs(s, unsealed, dirt=dirt)
    assert runs == [(500.0, 1500.0), (1500.0, 2500.0, AI_DIRT_PACE)]
    rev = track_stage.unsealed_runs(s, unsealed, dirt=dirt, reverse=True)
    assert rev == [(500.0, 1500.0, AI_DIRT_PACE), (1500.0, 2500.0)]
    hints = ai_line.gravel_hints(runs, 3000.0, 2750.0)
    assert [h[2] for h in hints] == [AI_GRAVEL_PACE, AI_DIRT_PACE] and hints[0][1] == pytest.approx(hints[1][0])
    # Without dirt, the runs are as they were.
    assert track_stage.unsealed_runs(s, unsealed) == track_stage.unsealed_runs(s, unsealed, dirt=np.zeros_like(dirt))
    assert track_stage.unsealed_runs(s, unsealed) == [(500.0, 2500.0)]
    assert [r["surface_class"] for r in track_stage.surface_runs(s, unsealed, dirt)] == [
        "sealed", "unsealed", "dirt", "sealed"]
    assert [r["surface_class"] for r in track_stage.surface_runs(s, unsealed)] == ["sealed", "unsealed", "sealed"]


def test_dirt_is_rough_and_puddled_and_its_narrow_strip_grows_grass():
    text = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t",
                                  gravel_materials=["dirt", "dirt_narrow"], grassy_gravel=["dirt_narrow"],
                                  dirt_colours=textures.tyre_dirt_colours("dirt_road"))
    assert "GRASS_MATERIALS=grass, dirt_narrow" in text and "OCCLUDING_MATERIALS=road, dirt" in text
    assert "PUDDLES_MATERIALS=road, dirt, dirt_narrow" in text


# ----- soft tracks: routed, and noted in the preview -----

def test_the_soft_track_note():
    assert route_stage.soft_message("grade4", 2000.0, 800.0) == (
        "From 2.0 km, 800 m is a soft track (grade 4). In the game it's loose dirt.")
    assert route_stage.soft_message("grade5", 0.0, 1200.0, "Spur Road") == (
        "The first 1.2 km (Spur Road) is a soft track (grade 5). In the game it's loose dirt.")
    assert route_stage.soft_kind({"highway": "track", "tracktype": "grade4"}) == "grade4"
    assert route_stage.soft_kind({"highway": "track", "tracktype": "grade5", "surface": "mud"}) == "grade5"
    # Drawn as gravel or a seal, it's not loose dirt in the game: no note.
    assert route_stage.soft_kind({"highway": "track", "tracktype": "grade4", "surface": "gravel"}) is None
    assert route_stage.soft_kind({"highway": "track", "tracktype": "grade3"}) is None
    assert route_stage.soft_kind({"highway": "unclassified", "tracktype": "grade4"}) is None


# ----- through the index: soft tracks and public service roads -----

# Near Hobart. Main Road runs east along -42.800. Off it: a soft track (grade 4) from node 4 north to node 7; a public
# service road (no subtype) from node 3 north to node 8, on to Back Road (9-10); a driveway at node 11 and a car park's
# aisle at node 12; a private service road at node 13; and a four-wheel-drive track at node 14.
FIXTURE = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="hand-written test fixture">
  <node id="5" lat="-42.8000000" lon="147.2950000"/>
  <node id="1" lat="-42.8000000" lon="147.3000000"/>
  <node id="4" lat="-42.8000000" lon="147.3060000"/>
  <node id="3" lat="-42.8000000" lon="147.3120000"/>
  <node id="6" lat="-42.8000000" lon="147.3200000"/>
  <node id="7" lat="-42.7940000" lon="147.3060000"/>
  <node id="8" lat="-42.7940000" lon="147.3120000"/>
  <node id="9" lat="-42.7900000" lon="147.3120000"/>
  <node id="10" lat="-42.7900000" lon="147.3200000"/>
  <node id="11" lat="-42.8000000" lon="147.3030000"/>
  <node id="21" lat="-42.8005000" lon="147.3030000"/>
  <node id="12" lat="-42.8000000" lon="147.3090000"/>
  <node id="22" lat="-42.8006000" lon="147.3090000"/>
  <node id="13" lat="-42.8000000" lon="147.3150000"/>
  <node id="23" lat="-42.8040000" lon="147.3150000"/>
  <node id="14" lat="-42.8000000" lon="147.3180000"/>
  <node id="24" lat="-42.8040000" lon="147.3180000"/>
  <way id="10">
    <nd ref="5"/><nd ref="1"/><nd ref="11"/><nd ref="4"/><nd ref="12"/><nd ref="3"/><nd ref="13"/><nd ref="14"/><nd ref="6"/>
    <tag k="highway" v="secondary"/><tag k="name" v="Main Road"/>
  </way>
  <way id="11">
    <nd ref="9"/><nd ref="10"/><tag k="highway" v="unclassified"/><tag k="name" v="Back Road"/>
  </way>
  <way id="20">
    <nd ref="4"/><nd ref="7"/><tag k="highway" v="track"/><tag k="tracktype" v="grade4"/><tag k="name" v="Soft Track"/>
  </way>
  <way id="30">
    <nd ref="3"/><nd ref="8"/><nd ref="9"/><tag k="highway" v="service"/><tag k="name" v="Depot Road"/>
    <tag k="surface" v="gravel"/>
  </way>
  <way id="31">
    <nd ref="11"/><nd ref="21"/><tag k="highway" v="service"/><tag k="service" v="driveway"/>
  </way>
  <way id="32">
    <nd ref="12"/><nd ref="22"/><tag k="highway" v="service"/><tag k="service" v="parking_aisle"/>
  </way>
  <way id="33">
    <nd ref="13"/><nd ref="23"/><tag k="highway" v="service"/><tag k="access" v="private"/>
    <tag k="name" v="Private Service Road"/>
  </way>
  <way id="34">
    <nd ref="14"/><nd ref="24"/><tag k="highway" v="track"/><tag k="4wd_only" v="yes"/><tag k="name" v="4WD Track"/>
  </way>
</osm>
"""
QUERY = (147.29, -42.81, 147.33, -42.78)
START, END = Waypoint(lon=147.2960, lat=-42.8), Waypoint(lon=147.3195, lat=-42.8)


@pytest.fixture(scope="module")
def osm_index(tmp_path_factory):
    folder = tmp_path_factory.mktemp("phase2")
    (folder / "phase2.osm").write_text(FIXTURE, encoding="utf-8")
    index.build_index(folder / "phase2.osm", folder / "phase2.sqlite", reader="xml")
    return folder / "phase2.sqlite"


def _settings(tmp_path, osm_index="") -> config.Settings:
    return replace(config.load(), osm_index=str(osm_index), cache_dir=tmp_path / "cache", work_dir=tmp_path / "out")


def _no_overpass(query, settings):
    raise AssertionError("Overpass must not be asked when an index is configured")


def _ways(route) -> list[int]:
    out = []
    for w in route.seg_way:
        wid = route.ways[int(w)]["id"]
        if not out or out[-1] != wid:
            out.append(wid)
    return out


def test_public_service_roads_are_the_ones_with_no_subtype():
    assert overpass.public_service({"highway": "service"})
    assert overpass.public_service({"highway": "service", "service": " "})
    assert not overpass.public_service({"highway": "service", "service": "driveway"})
    assert not overpass.public_service({"highway": "track"})
    assert overpass.route_way({"highway": "track"}) and not overpass.route_way({"highway": "residential"})
    assert graph.refusal({"highway": "service"}) is None
    assert graph.refusal({"highway": "service", "access": "forestry", "motor_vehicle": "no"}) is None
    assert graph.refusal({"highway": "service", "access": "private"}) == "private"
    assert graph.refusal({"highway": "service", "motor_vehicle": "no"}) == "private"
    for kind in ("driveway", "parking_aisle", "alley", "drive-through", "emergency_access"):
        assert graph.refusal({"highway": "service", "service": kind}) == "service"
    assert graph.CLASS_FACTOR["service"] == graph.TRACK_FACTOR
    # A layout 4 index's missing grades refuse tracks, not service roads.
    assert graph.refusal({"highway": "service"}, tracks=False) is None


def test_the_index_and_overpass_give_tracks_and_public_service_roads_only(osm_index, tmp_path):
    found, routable = index.tracks(osm_index, QUERY)
    assert routable and [e["id"] for e in found["elements"] if e["type"] == "way"] == [20, 30, 33, 34]
    root = ET.fromstring(FIXTURE)
    els = [{"type": "node", "id": int(n.get("id")), "lat": float(n.get("lat")), "lon": float(n.get("lon"))}
           for n in root.iter("node")]
    els += [{"type": "way", "id": int(w.get("id")), "nodes": [int(nd.get("ref")) for nd in w.iter("nd")],
             "tags": {t.get("k"): t.get("v") for t in w.iter("tag")}} for w in root.iter("way")]
    from_overpass, _ = roads.tracks_for_bbox(QUERY, _settings(tmp_path), fetch=lambda q, s: {"elements": els})
    assert from_overpass["elements"] == found["elements"]


def test_a_soft_track_a_point_is_on_is_routed_and_noted(osm_index, tmp_path, monkeypatch):
    monkeypatch.setattr(overpass, "fetch", _no_overpass)
    settings = _settings(tmp_path, osm_index)
    on = [START, Waypoint(lon=147.3060, lat=-42.7945)]
    work = WorkDir(tmp_path / "work")
    result = route_stage.run(Job(track_id="soft", waypoints=on), settings, work)
    runs = work.read_json(route_stage.STAGE, "runs.json")
    assert [r["way_id"] for r in runs] == [10, 20]
    assert [sp["kind"] for sp in result["soft"]] == ["grade4"]
    assert sec.run_sections([r["tags"] for r in runs], [500.0, 500.0])[1].surface == sec.DIRT
    preview = DevRouter(settings=settings, fetch=_no_overpass).preview(on)
    notes = {n["kind"]: n["message"] for n in preview["tracks"]}
    assert notes["soft"].startswith(f"From {route_stage._distance(result['soft'][0]['from_m'])}, ")
    assert notes["soft"].endswith("(Soft Track) is a soft track (grade 4). In the game it's loose dirt.")
    assert [n["kind"] for n in preview["tracks"]] == ["track", "soft", "gates"]


def test_a_public_service_road_a_point_is_on_is_routed_and_side_ones_stay_mouths(osm_index, tmp_path, monkeypatch):
    monkeypatch.setattr(overpass, "fetch", _no_overpass)
    settings = _settings(tmp_path, osm_index)
    # Along Main Road and up Depot Road (a point on it) to Back Road.
    on = [START, Waypoint(lon=147.3120, lat=-42.7960), Waypoint(lon=147.3195, lat=-42.7900)]
    work = WorkDir(tmp_path / "work")
    route_stage.run(Job(track_id="depot", waypoints=on), settings, work)
    runs = work.read_json(route_stage.STAGE, "runs.json")
    assert [r["way_id"] for r in runs] == [10, 30, 11]
    assert runs[1]["tags"] == {"highway": "service", "name": "Depot Road", "surface": "gravel"}
    # The driveway and the car park's aisle are mouths, as before; nothing else leaving Main Road before Depot Road.
    kinds = {d["way_id"]: d["kind"] for d in work.read_json(route_stage.STAGE, route_stage.DRIVEWAYS)["driveways"]}
    assert kinds == {20: "track", 31: "driveway", 32: "service"}
    # Without a point on it, the route keeps to Main Road, and Depot Road is a mouth, as every service road was.
    work2 = WorkDir(tmp_path / "work2")
    result = route_stage.run(Job(track_id="main", waypoints=[START, END]), settings, work2)
    assert [r["way_id"] for r in work2.read_json(route_stage.STAGE, "runs.json")] == [10]
    assert "access" not in result and "soft" not in result
    kinds = {d["way_id"]: d["kind"] for d in work2.read_json(route_stage.STAGE, route_stage.DRIVEWAYS)["driveways"]}
    assert kinds == {20: "track", 30: "service", 31: "driveway", 32: "service", 33: "service", 34: "track"}
    junctions = work2.read_json(route_stage.STAGE, route_stage.JUNCTIONS)["junctions"]
    assert junctions == []  # none of them is a junction


def test_driveways_car_parks_private_service_roads_and_4wd_tracks_are_never_routed(osm_index, tmp_path, monkeypatch):
    monkeypatch.setattr(overpass, "fetch", _no_overpass)
    settings = _settings(tmp_path, osm_index)
    # A point at the end of the car park's aisle (66 m off Main Road) snaps to Main Road: the aisle isn't in the graph.
    data = roads.for_bbox(QUERY, settings)
    tracks, routable = route_stage.tracks_for(QUERY, settings)
    to_xy = Transformer.from_crs(4326, 28355, always_xy=True)
    pts = np.column_stack(to_xy.transform([147.2960, 147.3090], [-42.8, -42.8006]))
    route, _, _ = route_stage.find_route(data, tracks, routable, to_xy, pts)
    assert _ways(route) == [10]
    # A private service road, by name, and a four-wheel-drive track, by name.
    for lon, lat, message in ((147.3150, -42.8035, r"^Point 2 is on a private service road \(Private Service Road\), "
                                                   r"tagged access=private\."),
                              (147.3180, -42.8035, r"^Point 2 is on a four-wheel-drive track \(4WD Track\)")):
        pts = np.column_stack(to_xy.transform([147.2960, lon], [-42.8, lat]))
        with pytest.raises(graph.RouteError, match=message):
            route_stage.find_route(data, tracks, routable, to_xy, pts)
        with pytest.raises(NoRoute, match=message):
            DevRouter(settings=settings, fetch=_no_overpass).preview([START, Waypoint(lon=lon, lat=lat)])


def test_a_driveway_in_the_routing_graph_would_be_refused_by_name():
    osm = {"elements": [{"type": "node", "id": 1, "lon": 0.0, "lat": 0.0}, {"type": "node", "id": 2, "lon": 100.0,
                                                                            "lat": 0.0},
                        {"type": "node", "id": 3, "lon": 50.0, "lat": 0.0}, {"type": "node", "id": 4, "lon": 50.0,
                                                                             "lat": 300.0},
                        {"type": "way", "id": 10, "nodes": [1, 3, 2], "tags": {"highway": "residential"}},
                        {"type": "way", "id": 11, "nodes": [3, 4], "tags": {"highway": "service",
                                                                           "service": "driveway"}}]}
    g = graph.build(osm, IDENT)
    assert g.refused == [None, "service"]
    with pytest.raises(graph.RouteError, match=r"^Point 2 is on a driveway, tagged service=driveway\. Driveways, car "
                                               r"parks and lanes can't be built"):
        graph.route(g, np.array([[0.0, 0.0], [50.0, 290.0]]))


# ----- GraphHopper -----

def test_graphhopper_notes_a_soft_track_from_its_details():
    coords = [[147.300, -42.8], [147.306, -42.8], [147.306, -42.794]]
    details = {"road_class": [[0, 1, "secondary"], [1, 2, "track"]], "road_access": [[0, 2, "yes"]],
               "track_type": [[0, 1, "missing"], [1, 2, "grade4"]], "surface": [[0, 2, "missing"]],
               "street_name": [[0, 1, "Main Road"], [1, 2, "Soft Track"]],
               "road_environment": [[0, 2, "road"]], "roundabout": [[0, 2, False]]}
    answer = {"paths": [{"distance": 1150.0, "points": {"type": "LineString", "coordinates": coords},
                         "snapped_waypoints": {"type": "LineString", "coordinates": [coords[0], coords[-1]]},
                         "details": details}]}
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=answer)))
    gh = GraphHopperRouter("http://router.example.org:8989/", client=client)
    notes = gh.preview([Waypoint(lon=147.300, lat=-42.8), Waypoint(lon=147.306, lat=-42.794)])["tracks"]
    assert [n["kind"] for n in notes] == ["track", "soft", "gates"]
    assert notes[1]["message"].endswith("(Soft Track) is a soft track (grade 4). In the game it's loose dirt.")
    # A soft track GraphHopper says is gravel: no dirt note.
    details["surface"] = [[0, 2, "gravel"]]
    notes = gh.preview([Waypoint(lon=147.300, lat=-42.8), Waypoint(lon=147.306, lat=-42.794)])["tracks"]
    assert [n["kind"] for n in notes] == ["track", "gates"]


def test_the_router_imports_a_routing_copy_without_driveways_or_4wd_tracks():
    config_yml = (GH / "config.yml").read_text(encoding="utf-8")
    assert "datareader.file: /data/osm/australia-routing.osm.pbf" in config_yml
    assert "track_type, surface" in config_yml
    readme = (GH / "README.md").read_text(encoding="utf-8")
    for line in ("osmium tags-filter -R australia-latest.osm.pbf w/highway=service -o svc.osm.pbf",
                 "osmium tags-filter -R svc.osm.pbf w/service -o drop-svc.osm.pbf",
                 "osmium tags-filter -R australia-latest.osm.pbf w/4wd_only=yes -o drop-4wd.osm.pbf",
                 "osmium removeid australia-latest.osm.pbf -I drop.osm.pbf -o routing-gated.osm.pbf",
                 "osmium apply-changes routing-gated.osm.pbf open-gates.osc -o australia-routing.osm.pbf"):
        assert line in readme
    model = json.loads((GH / "mapcreator_car.json").read_text(encoding="utf-8"))
    assert all("4wd" not in r["if"] for r in model["priority"])  # no encoded value reads it: the extract drops them
