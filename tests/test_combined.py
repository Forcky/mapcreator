"""The combined lists that ship with a track (`core.combined`)."""

import json
from types import SimpleNamespace

import numpy as np
import shapely

from mapcreator.core import combined, kerbs, landmarks, measured_buildings, parking, water
from mapcreator.core.buildings import Building
from mapcreator.core.combined import Item
from mapcreator.pipeline import mesh_stage, scenery_stage, section_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.base import OSM, OSM_BUILDING_HEIGHTS, OSM_BUILDINGS, OSM_STREETS, OSM_WATER, Attribution
from mapcreator.regions import australia

STATE = Attribution("State buildings", "© State", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
REGION = australia(56)
TO_LONLAT = REGION.to_lonlat()
X, Y = 500000.0, 6250000.0


def square(x, y, d=10.0):
    return shapely.box(X + x, Y + y, X + x + d, Y + y + d)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_only_a_mixed_list_is_written(tmp_path):
    ours, theirs = Item(square(0, 0), (OSM_BUILDINGS,), {"kind": "house"}), Item(square(50, 0), (STATE,))
    assert not combined.write(tmp_path, "buildings", [ours], TO_LONLAT)
    assert not combined.write(tmp_path, "buildings", [theirs], TO_LONLAT)
    assert not combined.write(tmp_path, "buildings", [], TO_LONLAT)
    assert not list(tmp_path.iterdir())
    assert combined.write(tmp_path, "gates", [theirs], TO_LONLAT, chosen=True)
    assert combined.write(tmp_path, "buildings", [ours, theirs], TO_LONLAT)
    # One feature drawn from both is a mix by itself.
    assert combined.write(tmp_path, "one", [Item(square(0, 0), (STATE, OSM_BUILDING_HEIGHTS))], TO_LONLAT)


def test_the_file_says_each_ones_sources_and_their_licences(tmp_path):
    stage, track = tmp_path / "a", tmp_path / "track"
    stage.mkdir(), track.mkdir()
    combined.write(stage, "buildings", [Item(square(0, 0), (OSM_BUILDINGS,), {"kind": "house", "roof": None}),
                                        Item(square(50, 0), (STATE,), {"height_m": 6.5})], TO_LONLAT)
    out = track / combined.FILE
    assert combined.gather([stage, tmp_path / "absent"], out) == ["buildings"]
    doc = read(out)
    assert doc["license"] == "ODbL-1.0" and len(doc["features"]) == 2
    a, b = (f["properties"] for f in doc["features"])
    assert a == {"feature": "buildings", "kind": "house", "sources": ["Building footprints: © OpenStreetMap contributors"],
                 "license": "ODbL-1.0"}
    assert b["sources"] == ["State buildings: © State"] and b["height_m"] == 6.5
    assert set(doc["sources"]) == {a["sources"][0], b["sources"][0]}
    assert doc["sources"][b["sources"][0]]["credit"] == STATE.line()
    lon, lat = doc["features"][0]["geometry"]["coordinates"][0][0]
    assert abs(lon - 153.0) < 0.01 and -34.5 < lat < -33.5

    combined.clear(stage)
    assert combined.gather([stage], out) == [] and not out.exists()


def test_runs_and_stretches():
    nan = np.nan
    assert combined.runs(np.array([60, 60, nan, nan, 80.0]), np.array([1, 1, 1, 1, 1])) == [(0, 1), (2, 3), (4, 4)]
    s = np.arange(0, 101, 10.0)
    xy = np.column_stack([s, np.zeros(11)])
    line = combined.along(xy, s, 15, 45, np.zeros(11), np.full(11, -3.0))  # east, and 3 m to the right
    assert line.length == 30 and np.allclose(shapely.get_coordinates(line)[:, 1], -3.0)
    assert combined.along(xy, s, 20, 20) is None


def test_speed_limits_from_a_state_and_osm(tmp_path):
    s = np.arange(0, 301, 10.0)
    c = {"xy": np.column_stack([X + s, np.full(len(s), Y)]), "s": s, "heading": np.zeros(len(s)),
         "run": np.zeros(len(s), int)}
    source = "zones"
    got = SimpleNamespace(zones=[_zone(X - 5, X + 150, source)])
    region = SimpleNamespace(speed_limits=lambda boxes, settings: got, speed_limits_attributions={source: STATE},
                             to_lonlat=REGION.to_lonlat)
    runs = [{"tags": {"highway": "primary", "maxspeed": "80"}}]
    fwd, *_ = mesh_stage.speed_limits(region, None, c, runs, tmp_path)
    assert {60.0, 80.0} == set(fwd.tolist())
    items = [f["properties"] for f in read(tmp_path / "combined_speed_limits.geojson")["features"]]
    assert [(p["forward_kmh"], p["sources"][0].split(":")[0]) for p in items] == [(60, "State buildings"),
                                                                                  (80, OSM.dataset)]
    assert items[0]["from_m"] == 0 and items[0]["to_m"] == items[1]["from_m"] and items[1]["to_m"] == 300


def _zone(x0, x1, source):
    return SimpleNamespace(line=shapely.LineString([(x0, Y), (x1, Y)]), forward=60, backward=60, source=source,
                           label="A road")


def test_buildings_name_osm_wherever_it_gave_something(tmp_path):
    region = SimpleNamespace(buildings_attribution=OSM_BUILDINGS, buildings_credits={"state": STATE})
    alone, both, osm = (Building(square(0, 0), source="state"), Building(square(30, 0), source="state", osm=True),
                        Building(square(60, 0), osm=True))
    by = [i.credits for i in scenery_stage._combined_buildings([alone, both, osm], region)]
    assert by == [[STATE], [STATE, OSM_BUILDING_HEIGHTS], [OSM_BUILDINGS]]
    # A survey's outline drawn as the several buildings OSM maps on it takes their outlines, tagged or not.
    big = Building(square(0, 0, 40), height=9.0, eave=8.0, source="state")
    parts = [(shapely.box(X, Y, X + 19, Y + 40), {"building": "yes"}),
             (shapely.box(X + 20, Y, X + 40, Y + 40), {"building": "yes"})]
    out = measured_buildings.combine([big], parts)
    assert len(out) == 2 and all(b.osm and b.source == "state" for b in out)


def test_a_landmark_given_a_size_by_the_other_source_names_both():
    region = SimpleNamespace(landmarks_attributions={"a": STATE, "b": OSM}, buildings_attribution=OSM_BUILDINGS,
                             buildings_credits={})
    ours = landmarks.Landmark(landmarks.SILO, np.array([X, Y]), source="a")
    theirs = landmarks.Landmark(landmarks.SILO, np.array([X + 2, Y]), height=20.0, source="b")
    (one,) = landmarks.merged([ours], [theirs])
    one = landmarks.complete([one])[0]
    (item,) = scenery_stage._combined_landmarks([one], {}, region)
    assert item.credits == [STATE, OSM] and item.properties["height_m"] == 20.0
    assert "diameter_m" not in item.properties  # no source gave it
    assert not ours.also


def test_water_off_the_map_is_worldcovers():
    from mapcreator.providers.esa.worldcover import LAND_COVER as WORLDCOVER

    region = SimpleNamespace(waterways_attribution=OSM_WATER, waterways_credits={"ga": STATE})
    bodies = [water.WaterBody(square(0, 0), 1.0, mapped=True, sources=frozenset({""})),
              water.WaterBody(square(20, 0), 1.0, mapped=True, sources=frozenset({"", "ga"}), estimated=True),
              water.WaterBody(square(40, 0), 1.0)]
    items = mesh_stage._combined_water(bodies, region)
    assert [i.credits for i in items] == [[OSM_WATER], [OSM_WATER, STATE], [WORLDCOVER]]


def test_a_councils_parking_beside_osms(tmp_path, monkeypatch):
    s = np.arange(0, 101, 1.0)
    c = {"xy": np.column_stack([X + s, np.full(len(s), Y)]), "s": s, "heading": np.zeros(len(s))}
    half, on = np.full(len(s), 4.0), {k: np.ones(len(s)) for k in "LR"}
    way = SimpleNamespace(side="R", s0=60.0, s1=64.0)
    monkeypatch.setattr(section_stage.jn, "mouths", lambda *a, **k: [way])
    monkeypatch.setattr(section_stage.route_stage, "driveways", lambda *a: [{}])
    council = [{"side": "L", "from_m": 10.0, "to_m": 30.0, "type": "2P", "spaces": 3},
               {"side": "L", "from_m": 40.0, "to_m": 44.0, "type": parking.DRIVEWAY}]
    osm = [{"side": "R", "from_m": 10.0, "to_m": 30.0, "type": "osm"}]
    work = WorkDir(tmp_path)
    args = (work, None, REGION, c, half, half, SimpleNamespace(k=on))
    section_stage._combined_parking(*args, council, osm, [STATE])
    path = work.stage(section_stage.STAGE) / "combined_parking.geojson"
    got = [f["properties"] for f in read(path)["features"]]
    assert [(p["side"], p["type"], p["sources"][0].split(":")[0]) for p in got] == [
        ("left", "2P", "State buildings"), ("left", parking.DRIVEWAY, "State buildings"), ("right", "osm", OSM.dataset),
        ("right", parking.DRIVEWAY, OSM.dataset)]
    # Without a driveway of the council's or a bay of OSM's, the council's alone: no list.
    combined.clear(path.parent)
    section_stage._combined_parking(*args, council[:1], [], [STATE])
    assert not path.exists()


def test_a_councils_kerbs_beside_the_rules():
    n = 101
    s = np.arange(n, dtype=float)
    c = {"xy": np.column_stack([X + s, np.full(n, Y)]), "s": s, "heading": np.zeros(n)}
    z, half = np.zeros(n), np.full(n, 4.0)
    plan = kerbs.none_plan(half, half)
    plan.kerb = {"L": np.where(s >= 20, 1.0, 0.0), "R": z}
    plan.council, plan.council_kerb = {"waverley"}, {"L": s >= 60, "R": s < 0}
    rule, theirs = section_stage._combined_kerbs(plan, c)
    assert rule.credits == [OSM] and [a.holder for a in theirs.credits] == ["© Waverley Council"]
    assert (rule.properties["from_m"], rule.properties["to_m"], theirs.properties["to_m"]) == (20, 60, 100)
    assert np.allclose(shapely.get_coordinates(theirs.geometry)[:, 1] - Y, 4.0 + kerbs.CHANNEL_M)


def test_a_surveyed_kerb_is_the_survey_s_and_openstreetmap_s():
    n = 101
    s = np.arange(n, dtype=float)
    c = {"xy": np.column_stack([X + s, np.full(n, Y)]), "s": s, "heading": np.zeros(n)}
    plan = kerbs.none_plan(np.full(n, 4.0), np.full(n, 4.0))
    plan.kerb = {"L": np.ones(n), "R": np.zeros(n)}
    plan.survey_kerb = {"L": s >= 50, "R": s >= 0}
    survey = Attribution("Road survey", "A road authority", "CC BY 4.0", "https://example.org/by")
    rule, surveyed = section_stage._combined_kerbs(plan, c, [survey])
    assert rule.credits == [OSM] and surveyed.credits == [OSM, survey]
    assert (surveyed.properties["side"], surveyed.properties["from_m"]) == ("left", 50)


def test_nature_strips_before_mapped_footpaths_beside_the_land_parcels(tmp_path):
    n = 101
    s = np.arange(n, dtype=float)
    c = {"xy": np.column_stack([X + s, np.full(n, Y)]), "s": s, "heading": np.zeros(n)}
    plan = kerbs.none_plan(np.full(n, 4.0), np.full(n, 4.0))
    plan.path = {"L": np.where(s >= 20, 2.5, 0.0), "R": np.zeros(n)}
    plan.paved = {"L": np.where((s >= 20) & (s < 60), 2.5, 0.0), "R": np.zeros(n)}
    plan.strip = {"L": s >= 60, "R": s < 0}
    footpath, strip = section_stage._combined_footpaths(plan, c, [STATE], [OSM_STREETS])
    assert footpath.credits == [STATE] and strip.credits == [OSM_STREETS, STATE]
    assert (footpath.properties["edge_of"], strip.properties["edge_of"], strip.properties["from_m"]) == (
        "footpath", "nature strip", 60)
    assert np.allclose(shapely.get_coordinates(strip.geometry)[:, 1] - Y, 4.0 + kerbs.CHANNEL_M + 2.5)
    assert combined.mixed([footpath, strip]) and not combined.mixed([footpath])


def test_the_attribution_says_what_the_file_is(tmp_path):
    track_stage._write_attribution(tmp_path, [OSM], "A road", mixes=["buildings", "speed_limits"])
    text = " ".join((tmp_path / "ATTRIBUTION.txt").read_text(encoding="utf-8").split())
    assert "combined_data.geojson holds the lists" in text and "(buildings, speed limits), also under the ODbL 1.0" in text
    track_stage._write_attribution(tmp_path, [OSM], "A road")
    assert "combined_data" not in (tmp_path / "ATTRIBUTION.txt").read_text(encoding="utf-8")


def test_road_widths_name_the_survey_only_where_it_gave_the_lane(tmp_path):
    survey = Attribution("Road survey", "A road authority", "CC BY 4.0", "https://example.org/by")
    s = np.arange(0.0, 101.0, 10.0)
    c = {"s": s, "xy": np.column_stack([s, 0 * s]) + [X, Y]}
    work = WorkDir(tmp_path)
    region = REGION
    width, on = np.where(s < 50, 7.0, 6.0), s < 50
    section_stage._combined_widths(work, region, c, width, on, [survey])
    got = read(work.stage(section_stage.STAGE) / "combined_road_widths.geojson")["features"]
    assert [(f["properties"]["from_m"], f["properties"]["to_m"], f["properties"]["width_m"]) for f in got] == [
        (0.0, 50.0, 7.0), (50.0, 100.0, 6.0)]
    assert [len(f["properties"]["sources"]) for f in got] == [2, 1]
    (work.stage(section_stage.STAGE) / "combined_road_widths.geojson").unlink()
    section_stage._combined_widths(work, region, c, width, on & False, [survey])  # OSM's alone: no list
    assert not (work.stage(section_stage.STAGE) / "combined_road_widths.geojson").exists()
