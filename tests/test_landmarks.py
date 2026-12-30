"""Silos, tanks, towers and wind turbines (`core.landmarks`), the nodes their rotors turn on, and the providers that map
them."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import far_ground, kn5, reach, validate
from mapcreator.core import landmarks as lm
from mapcreator.core.buildings import Building
from mapcreator.core.scene import LocalFrame, Mesh, Scene
from mapcreator.pipeline import scenery_stage
from mapcreator.providers.base import OSM, OSM_LANDMARKS
from mapcreator.providers.osm import landmarks as osm
from mapcreator.providers.osm.features import Feature
from mapcreator.providers.tas_list import landmarks as tas
from mapcreator.providers.vic import landmarks as vic
from mapcreator.regions import australia

E0, N0 = 500_000.0, 5_400_000.0
FRAME = LocalFrame(E0, N0, 0.0)


def at(e, n):
    return np.array([E0 + e, N0 + n])


def flat(e, n):
    return np.zeros(np.shape(np.atleast_1d(e)))


def road(length=2000.0):
    x = np.arange(0.0, length + 1)
    return np.column_stack([E0 + x, np.full(len(x), N0)])


def edge(xy):
    return np.abs(np.asarray(xy)[:, 1] - N0) - 3.0


def circle(e, n, d):
    return shapely.Point(at(e, n)).buffer(d / 2)


# ----- sizes -----

def test_a_size_the_source_gives_is_kept_and_the_rest_are_named_as_estimates():
    a, b = lm.complete([lm.Landmark(lm.SILO, at(0, 0), height=22.0, diameter=6.0), lm.Landmark(lm.CHIMNEY, at(500, 0))])
    assert (a.height, a.diameter) == (22.0, 6.0) and a.estimated == {"style"}
    assert b.height > 0 and b.diameter > 0 and b.estimated == {"height", "diameter"}


def test_every_kind_gets_a_whole_size():
    for a in lm.complete([lm.Landmark(k, at(0, 0)) for k in lm.KINDS]):
        assert a.height > 0 and a.diameter > 0


def test_a_turbines_sizes_follow_from_each_other():
    tip, hub, rotor = lm.complete([lm.Landmark(lm.TURBINE, at(0, 0), height=170.0, rotor=140.0),
                                   lm.Landmark(lm.TURBINE, at(0, 0), height=170.0, hub=100.0),
                                   lm.Landmark(lm.TURBINE, at(0, 0), rotor=90.0)])
    assert tip.hub == 100.0 and hub.rotor == 140.0
    assert "hub" not in tip.estimated and "rotor" not in hub.estimated
    assert rotor.height == rotor.hub + 45.0 and "hub" in rotor.estimated


def test_silos_mapped_as_points_are_as_wide_as_their_gap_and_a_wide_bank_is_concrete():
    row = lm.complete([lm.Landmark(lm.SILO, at(10.0 * k, 0)) for k in range(4)])
    assert {a.style for a in row} == {"concrete"} and {a.height for a in row} == {lm.CONCRETE_SILO_M}
    assert all(9.0 < a.diameter <= 10.0 for a in row)
    alone, = lm.complete([lm.Landmark(lm.SILO, at(0, 0), diameter=10.0)])
    assert alone.style == "steel" and alone.height < 20.0


def test_a_long_outline_is_a_row_of_silos_and_an_odd_one_is_none():
    silo = lm.Landmark(lm.SILO, at(0, 0), ref="x")
    x, y = at(0, 0)
    row = lm.from_footprint(silo, shapely.box(x, y, x + 30, y + 6))
    assert len(row) == 5 and all(a.diameter == pytest.approx(6.0) for a in row)
    assert len({a.ref for a in row}) == 5
    assert lm.from_footprint(silo, circle(0, 0, 8.0))[0].diameter == pytest.approx(8.0, rel=0.01)
    assert lm.from_footprint(lm.Landmark(lm.TANK, at(0, 0)), shapely.box(x, y, x + 30, y + 6)) == []


# ----- which -----

def test_two_sources_of_one_thing_make_one_with_the_sizes_of_both():
    ours = [lm.Landmark(lm.TURBINE, at(0, 0), source="a"), lm.Landmark(lm.SILO, at(300, 0), diameter=5.0, source="a")]
    theirs = [lm.Landmark(lm.TURBINE, at(9, 0), rotor=90.0, source="b"), lm.Landmark(lm.MAST, at(300, 5), source="b"),
              lm.Landmark(lm.SILO, at(303, 0), diameter=7.0, height=12.0, source="b")]
    out = lm.merged(ours, theirs)
    assert [(a.kind, a.source) for a in out] == [(lm.TURBINE, "a"), (lm.SILO, "a"), (lm.MAST, "b")]
    assert out[0].rotor == 90.0 and (out[1].diameter, out[1].height) == (5.0, 12.0)


def test_a_thing_mapped_twice_by_one_source_is_built_once():
    out = lm.once(lm.complete([
        lm.Landmark(lm.SILO, at(0, 0), diameter=6.0, ref="outline"), lm.Landmark(lm.SILO, at(0.4, 0), diameter=6.0),
        lm.Landmark(lm.SILO, at(6.1, 0), diameter=6.0, ref="next door"), lm.Landmark(lm.MAST, at(1, 0), ref="aerial")]))
    assert [a.ref for a in out] == ["outline", "next door"]


def test_plan_keeps_off_the_road_and_side_roads_and_reaches_further_for_the_tall():
    x, y = at(0, 0)
    found = lm.complete([
        lm.Landmark(lm.TANK, at(100, 4), diameter=6.0, ref="on the road"),
        lm.Landmark(lm.TANK, at(100, 50), ref="on a side road"), lm.Landmark(lm.TANK, at(300, 50), ref="near"),
        lm.Landmark(lm.TANK, at(300, 900), ref="far tank"), lm.Landmark(lm.TURBINE, at(300, 4000), ref="far turbine"),
        lm.Landmark(lm.TURBINE, at(300, 9000), ref="too far"), lm.Landmark(lm.SILO, at(300, 900), ref="low silo")])
    p = lm.plan(found, road(), reach.POWER_M, edge, shapely.box(x + 90, y + 40, x + 110, y + 60))
    assert [a.ref for a in p.near] == ["near"] and [a.ref for a in p.far] == ["far turbine"]
    assert p.on_road == 2 and p.far_m == [pytest.approx(4000.0)]


def test_a_hill_hides_a_turbine_unless_it_stands_above_it():
    def hill(height):
        return lambda e, n: np.where(np.abs(np.asarray(n) - N0 - 2000) < 300, height, 0.0)

    line = np.column_stack([road(), np.zeros(2001)])
    turbine = lm.complete([lm.Landmark(lm.TURBINE, at(1000, 4000), hub=80.0, rotor=90.0)])
    assert lm.seen(turbine, line, flat).tolist() == [True]
    assert lm.seen(turbine, line, hill(20.0)).tolist() == [True]
    assert lm.seen(turbine, line, hill(150.0)).tolist() == [False]
    assert lm.seen(turbine, line, lambda e, n: np.full(np.shape(e), np.nan)).tolist() == [True]  # over the sea


def test_a_building_that_is_the_landmark_is_not_drawn_too():
    x, y = at(0, 0)
    silo, shed = Building(circle(0, 0, 6.0)), Building(shapely.box(x + 2, y - 10, x + 30, y + 10))
    found = lm.adopt_footprints([lm.Landmark(lm.SILO, at(1, 0))], [silo, shed])
    assert found[0].diameter == pytest.approx(6.0, rel=0.01)
    assert lm.standing_in([silo, shed], lm.complete(found)).tolist() == [True, False]


# ----- models -----

def built(kinds=lm.KINDS, far=False, **size):
    found = lm.complete([lm.Landmark(k, at(200.0 * i, 0), **size) for i, k in enumerate(kinds)])
    p = lm.Plan(far=found, far_m=[2000.0] * len(found)) if far else lm.Plan(near=found, near_edge=[5.0] * len(found))
    return found, lm.build(p, flat, flat, FRAME)


@pytest.mark.parametrize("far", [False, True])
@pytest.mark.parametrize("kind", lm.KINDS)
def test_each_model_is_whole_and_as_tall_as_it_should_be(kind, far):
    (a,), b = built([kind], far)
    shown = [m for m in b.meshes if m.renderable]
    for m in b.meshes:
        m.validate()
        p, n, t = m.positions.astype(float), m.normals.astype(float), m.triangles
        assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-3)
        face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        assert ((face * n[t].mean(axis=1)).sum(axis=1) >= -1e-6).all()  # every face outward
        assert not m.name[:1].isdigit() or not m.renderable
    still = np.vstack([m.positions for m in shown if m.pivot is None])
    if kind == lm.WINDMILL:  # its sails reach past its cap
        still = np.vstack([m.positions for m in shown if m.material != lm.TIMBER])
    top = max(still[:, 1].max(), a.height if a.kind == lm.TURBINE else 0.0)
    assert a.height - 1.0 <= top <= a.height + 2.5
    assert still[:, 1].min() < -1.0  # its foot goes on into the ground
    assert any(not m.renderable for m in b.meshes) is not far


def test_only_what_a_car_can_reach_is_solid_and_never_beside_a_spawn():
    found = lm.complete([lm.Landmark(lm.SILO, at(0, 10)), lm.Landmark(lm.SILO, at(500, 90))])
    p = lm.Plan(near=found, near_edge=[7.0, 87.0])
    assert [r["collider"] for r in lm.build(p, flat, None, FRAME).records] == [True, False]
    assert not any(r["collider"] for r in lm.build(p, flat, None, FRAME, lambda q, r: np.zeros(len(q), bool)).records)
    # The build's distances are numpy's, and its records and summary go into JSON files (Dec 2026: a silo beside the
    # road failed a build in Shepparton there).
    b = lm.build(lm.Plan(near=found, near_edge=list(np.array([7.0, 87.0]))), flat, None, FRAME)
    assert json.loads(json.dumps({**lm.summary(p, b), "drawn": b.records}))["colliders"] == 1


def test_a_landmark_with_no_ground_known_is_left_out():
    p = lm.Plan(near=lm.complete([lm.Landmark(lm.TANK, at(0, 50))]), near_edge=[47.0])
    b = lm.build(p, lambda e, n: np.full(np.shape(e), np.nan), None, FRAME)
    assert not b.records and b.unplaced == 1 and not b.meshes


def test_one_at_the_edge_of_the_tracks_ground_goes_deeper_since_the_far_ground_is_lower():
    found = lm.complete([lm.Landmark(lm.TURBINE, at(0, 300)), lm.Landmark(lm.TURBINE, at(500, 690))])
    feet = []
    for a, edge in zip(found, (297.0, 687.0)):
        still = [m for m in lm.build(lm.Plan(near=[a], near_edge=[edge]), flat, None, FRAME).meshes if m.pivot is None]
        feet.append(min(m.positions[:, 1].min() for m in still))
    assert feet == pytest.approx([-lm.SINK_M, -lm.FAR_SINK_M], abs=0.01)


# ----- rotors -----

def test_rotors_turn_about_their_hubs_from_the_script():
    found, b = built([lm.TURBINE, lm.WINDPUMP, lm.SILO])
    rotors = [m for m in b.meshes if m.pivot is not None]
    assert [m.name for m in rotors] == ["MC_ROTOR_0", "MC_ROTOR_1"]
    hub = np.array(rotors[0].pivot)
    assert hub[1] == pytest.approx(found[0].hub)
    out = np.linalg.norm(rotors[0].positions - hub, axis=1)
    assert out.max() == pytest.approx(found[0].rotor / 2, rel=0.01)
    text = lm.script(b.meshes)
    assert "vec3(-1.0000, 0.0000, 0.0000)" in text  # facing west
    assert text.count("ac.findNodes('MC_ROTOR_") == 2 and "function script.update(dt)" in text
    assert text.replace("\r\n", "").count("\n") == 0 and text.isascii()
    assert lm.script([m for m in b.meshes if m.pivot is None]) is None


def test_a_rotor_survives_the_scene_and_has_a_node_of_its_own_in_the_kn5(tmp_path):
    _, b = built([lm.TURBINE])
    Scene(FRAME, b.meshes, {m: lm.material(m) for m in {x.material for x in b.meshes}}).save(tmp_path / "s")
    rotor, = [m for m in Scene.load(tmp_path / "s").meshes if m.pivot is not None]
    assert rotor.rpm > 0
    tri = Mesh("PLAIN", "x", np.eye(3, dtype=np.float32), np.tile([0, 1, 0], (3, 1)).astype(np.float32),
               np.zeros((3, 2), np.float32), np.array([[0, 1, 2]]))
    out = [kn5.Kn5Mesh(m.name, 0, m.positions, m.normals, m.uvs, m.triangles, pivot=m.pivot) for m in (tri, rotor, tri)]
    out[2].name = "AFTER"
    path = tmp_path / "t.kn5"
    kn5.write(path, root="t", textures={}, materials=[kn5.Kn5Material("x")], meshes=out, dummies=[])
    nodes = {n["name"]: n for n in kn5.read(path)["nodes"]}
    assert list(nodes) == ["t", "PLAIN", "MC_ROTOR_0", "MC_ROTOR_0_MESH", "AFTER"]
    assert nodes["t"]["children"] == 3 and nodes["MC_ROTOR_0"]["children"] == 1
    assert np.allclose(nodes["MC_ROTOR_0"]["matrix"][3, :3], rotor.pivot, atol=1e-3)
    mesh = nodes["MC_ROTOR_0_MESH"]
    assert mesh["parent"] == "MC_ROTOR_0" and np.allclose(mesh["vertices"]["pos"], rotor.positions, atol=1e-2)
    assert np.allclose(mesh["sphere"][:3], 0.0)  # it stays inside, however it's turned
    rep = validate.Report()
    validate._kn5_checks(rep, path)
    assert any("flat tree" in p for p in rep.passed)


# ----- the stage -----

def stage_inputs():
    xy = road()
    n = len(xy)
    c = {"s": np.arange(n, dtype=float), "xy": xy, "z": np.zeros(n), "heading": np.zeros(n), "curvature": np.zeros(n)}
    sec = {"half_left": np.full(n, 3.0), "half_right": np.full(n, 3.0)}
    job = SimpleNamespace(layouts=SimpleNamespace(value="forward"), track_id="t")
    dem = SimpleNamespace(sample=lambda e, n: np.zeros(np.shape(e)))
    return job, c, sec, dem


def test_the_stage_builds_what_is_mapped_and_credits_only_what_it_used(tmp_path):
    job, c, sec, dem = stage_inputs()
    region = SimpleNamespace(epsg=28355, to_lonlat=australia(55).to_lonlat,
                             landmarks=lambda bbox, s: [lm.Landmark(lm.TANK, at(300, 60), source="A")],
                             landmarks_attributions={"A": OSM, "B": OSM_LANDMARKS})
    credits = []
    meshes, summary, near = scenery_stage._landmarks(region, None, job, c, sec, dem, FRAME, tmp_path, credits, None, [], None)
    assert meshes and credits == [OSM] and len(near) == 1
    assert summary["placed"] == 1 and summary["size_estimated"] == 1
    kept = json.loads((tmp_path / scenery_stage.LANDMARKS).read_text())
    assert kept["drawn"][0]["estimated"] == ["diameter", "height"]


def test_a_turbine_of_no_known_size_in_a_town_is_left_out():
    unsized, sized = lm.Landmark(lm.TURBINE, at(0, 0)), lm.Landmark(lm.TURBINE, at(50, 0), rotor=90.0)
    mast = lm.Landmark(lm.MAST, at(0, 50))
    found = [unsized, sized, mast]
    street = np.array([at(15.0 * k, 40.0) for k in range(lm.TOWN_BUILDINGS)])
    assert lm.out_of_town(found, street) == [sized, mast]
    assert lm.out_of_town(found, street[1:]) == lm.out_of_town(found, np.zeros((0, 2))) == found
    # Past the buildings read, by the far ground there.
    pts = np.array([at(x, y) for x, y in ((-90, -90), (90, -90), (0, 90), (900, 0), (990, 0), (900, 90))])
    far = far_ground.FarGround(pts, np.zeros(6), np.array([[0, 1, 2], [3, 4, 5]]),
                               np.array([far_ground.MATERIALS.index(far_ground.TOWN), 0]))
    assert far.town(*at(0, 0)).all() and not far.town(*at(930, 30)).any() and not far.town(*at(0, 5000)).any()
    assert lm.out_of_town(found, np.zeros((0, 2)), far.town) == [sized, mast]


def test_a_tall_mast_in_a_town_has_no_wires_unless_the_map_says_so():
    """One in Melbourne had a wire down into a street, 58 m from its foot."""
    mast, wired, low = (lm.Landmark(lm.MAST, at(0, 0), height=h, style=s) for h, s in ((97.0, ""), (97.0, "guyed"), (40.0, "")))
    street = np.array([at(15.0 * k, 40.0) for k in range(lm.TOWN_BUILDINGS)])
    assert [a.style for a in lm.complete(lm.out_of_town([mast, wired, low], street))] == ["lattice", "guyed", "lattice"]
    assert "style" in lm.out_of_town([mast], street)[0].estimated and not mast.style
    assert lm.complete(lm.out_of_town([mast], street[1:]))[0].style == "guyed"


def test_a_source_that_fails_or_has_nothing_costs_the_track_nothing(tmp_path):
    job, c, sec, dem = stage_inputs()
    (tmp_path / scenery_stage.LANDMARKS).write_text("{}")

    def broken(bbox, settings):
        raise OSError("down")

    for landmarks, summary in ((None, {}), (lambda b, s: [], {}), (broken, {"source": "unavailable"})):
        region = SimpleNamespace(epsg=28355, to_lonlat=australia(55).to_lonlat, landmarks=landmarks)
        assert scenery_stage._landmarks(region, None, job, c, sec, dem, FRAME, tmp_path, [], None, [], None) == ([], summary, [])
        assert not (tmp_path / scenery_stage.LANDMARKS).exists()


@pytest.mark.parametrize("country, kinds", [(False, {lm.TANK: 1}), (True, {lm.TANK: 1, lm.TURBINE: 1})])
def test_far_landmarks_stand_on_the_far_ground_and_are_left_out_without_it(tmp_path, country, kinds):
    job, c, sec, dem = stage_inputs()
    region = SimpleNamespace(epsg=28355, to_lonlat=australia(55).to_lonlat, landmarks=lambda b, s: [
        lm.Landmark(lm.TURBINE, at(300, 3000)), lm.Landmark(lm.TANK, at(300, 60))])
    far = scenery_stage.Country(SimpleNamespace(height=flat, town=lambda e, n: np.zeros(1, bool)), flat) if country else None
    _, summary, _ = scenery_stage._landmarks(region, None, job, c, sec, dem, FRAME, tmp_path, [], None, [], far)
    assert summary["by_kind"] == kinds


# ----- providers -----

def feature(shape=None, **tags):
    return Feature({k.replace("__", ":"): v for k, v in tags.items()}, shape or shapely.Point(at(0, 0)), "node", 1)


@pytest.mark.parametrize("tags, kind", [
    ({"generator__source": "wind"}, lm.TURBINE), ({"man_made": "silo"}, lm.SILO), ({"building": "silo"}, lm.SILO),
    ({"man_made": "tower", "tower__type": "communication"}, lm.MAST), ({"man_made": "windpump"}, lm.WINDPUMP),
    ({"man_made": "tower", "tower__type": "bell_tower"}, None), ({"man_made": "tower"}, None),
    ({"man_made": "tower", "communication__mobile_phone": "yes"}, lm.MAST),
    ({"man_made": "mast", "tower__type": "lighting"}, None), ({"man_made": "windmill"}, lm.WINDPUMP),
    ({"man_made": "windmill", "historic": "yes"}, lm.WINDMILL),
    ({"man_made": "mast", "disused": "yes"}, None), ({"man_made": "silo", "disused": "yes"}, lm.SILO),
    ({"man_made": "water_tank", "location": "underground"}, None), ({"man_made": "silo", "ruins": "yes"}, None)])
def test_osm_kinds(tags, kind):
    assert [a.kind for a in osm.from_features([feature(**tags)])] == ([kind] if kind else [])


@pytest.mark.parametrize("model, rotor", [("V90-3.0 MW", 90), ("SWT-3.6-107", 107), ("GE 3.8-130", 130), ("E-44/900", 44),
                                          ("N117/3000", 117), ("GW140/3000", 140), ("Vestas", None), ("1500", None)])
def test_a_turbines_rotor_from_its_models_name(model, rotor):
    a, = osm.from_features([feature(generator__source="wind", manufacturer__type=model)])
    assert a.rotor == rotor and "rotor" not in a.estimated


def test_osm_sizes():
    a, = osm.from_features([feature(generator__source="wind", rotor__diameter="90", height="80")])
    assert (a.hub, a.height) == (80.0, None)  # too low for a tip: the hub's height
    b, = osm.from_features([feature(generator__source="wind", generator__output__electricity="2 MW")])
    assert 70 <= b.rotor <= 90 and b.estimated == {"rotor"}
    d, = osm.from_features([feature(circle(0, 0, 9.0), man_made="silo", height="100 ft", material="concrete")])
    assert d.height == pytest.approx(30.48) and d.diameter == pytest.approx(9.0, rel=0.01) and d.style == "concrete"
    assert lm.metres("tall") is None and lm.metres("12,5") == 12.5 and lm.metres("30 m") == 30.0


def test_a_turbine_alone_with_nothing_said_of_it_is_a_small_one_and_a_wind_farm_s_isn_t():
    wind = {"generator__source": "wind"}
    alone, near, next_to_it = (feature(shapely.Point(at(x, 0)), **wind) for x in (0, 9000, 9600))
    a, b, c = osm.from_features([alone, near, next_to_it])
    assert (a.rotor, a.estimated) == (osm.SMALL_ROTOR_M, {"rotor"}) and b.rotor is c.rotor is None
    small, farm = lm.complete([a, b])
    assert small.height < 15.0 and farm.height > 100.0  # on a pole, and a wind farm's
    b, = osm.from_features([near], among=[near, next_to_it])  # its neighbour is past the edge of the box
    assert b.rotor is None
    # What's tagged comes first: a small installation in a crowd, and a lone one that says its size or output.
    a, *_ = osm.from_features([feature(**wind, generator__output__electricity="small_installation"), near, next_to_it])
    assert a.rotor == osm.SMALL_ROTOR_M
    a, = osm.from_features([feature(**wind, generator__output__electricity="10 kW")])
    assert 5.0 < a.rotor < 6.0
    a, = osm.from_features([feature(**wind, generator__output__electricity="3 MW")])
    assert a.rotor > 80.0
    a, = osm.from_features([feature(**wind, height="150")])
    assert a.rotor is None and a.height == 150.0


def rings(shape):
    return {"rings": [[list(p) for p in shape.exterior.coords]]}


def test_thelist_features():
    x, y = at(0, 0)
    shapes = [("Silo", circle(0, 0, 5.0)), ("Reservoir", circle(50, 0, 15.0)), ("Reservoir", circle(90, 0, 2.0)),
              ("Reservoir", shapely.box(x, y, x + 40, y + 10)), ("Dwelling", circle(200, 0, 5.0))]
    got = tas.from_buildings([{"attributes": {"OBJECTID": i, "BLD_PUR": k}, "geometry": rings(s)}
                              for i, (k, s) in enumerate(shapes)])
    assert [(a.kind, round(a.diameter)) for a in got] == [(lm.SILO, 5), (lm.TANK, 15)]
    point = {"x": x, "y": y}
    works = tas.from_works([{"attributes": {"OBJECTID": 1, "INFTY1_TXT": a, "INFTY2_TXT": b}, "geometry": point}
                            for a, b in (("Communication", "Tower"), ("Community", "Tower"), ("Utility", "Wind Turbine"))])
    assert [a.kind for a in works] == [lm.MAST]
    known, small, new = tas.from_turbines([{"attributes": {"OBJECTID": 1, "NAME": n}, "geometry": point}
                                           for n in ("Musselroe", "Flinders Island", "Somewhere")])
    assert (known.hub, known.rotor, known.estimated) == (80.0, 90.0, set())
    assert small.estimated == {"rotor"} and new.rotor is None


def test_vicmap_silos():
    x, y = at(0, 0)
    got = vic.from_features([{"properties": {"ufi": 1, "feature_subtype": k, "name_label": None},
                              "geometry": {"type": "MultiPoint", "coordinates": [[x, y]]}} for k in ("silo", "tower")])
    assert [(a.kind, a.xy.tolist()) for a in got] == [(lm.SILO, [x, y])]


def _tower(shape, i=1, ty="way", **tags):
    tags = {k.replace("__", ":"): v for k, v in tags.items()}
    return Feature({"man_made": "tower", "tower:type": "communication", **tags}, shape, ty, i)


def test_a_city_s_tower_is_a_column_with_rooms_and_no_wires():
    """Auckland's Sky Tower was a steel mast with guy wires down into six streets (31 Dec 2026)."""
    (sky,) = lm.complete(osm.from_features([_tower(circle(0, 0, 40), 19745928, "relation", building="yes", height="328")]))
    assert sky.kind == lm.CITY_TOWER and (sky.height, sky.diameter, sky.shaft) == (328, 12, 237) and len(sky.drums) == 2
    assert sky.published == {"diameter", "shaft"} and sky.estimated == {"drums"}  # so neither is passed on as the map's
    b = lm.build(lm.Plan(near=[sky], near_edge=[5.0]), flat, None, FRAME)
    assert not any(m.material == lm.CABLE for m in b.meshes)
    wide = np.vstack([m.positions for m in b.meshes])
    assert np.hypot(wide[:, 0], wide[:, 2]).max() < 16
    (plain,) = lm.complete(osm.from_features([_tower(circle(0, 0, 13), height="188.4", building="tower", building__material="concrete")]))
    assert plain.kind == lm.CITY_TOWER and not plain.drums and abs(plain.diameter - 13) < 0.3
    (other,) = lm.complete(osm.from_features([_tower(circle(0, 0, 40), height="200", building="yes")]))
    assert other.drums[0][0] == pytest.approx(110) and other.drums[0][2] > 2 * other.diameter


def test_a_turret_mapped_as_a_part_stands_on_a_shaft_and_a_spire_or_a_lattice_is_no_city_tower():
    turret = _tower(circle(0, 0, 29), tower__type="observation", building__part="yes", height="270", min_height="240")
    (a,) = lm.complete(osm.from_features([turret]))
    assert a.kind == lm.CITY_TOWER and a.drums[0][:2] == (240, 270) and abs(a.drums[0][2] - 29) < 0.5
    assert osm.from_features([_tower(circle(0, 0, 2), building__part="yes", height="249")]) == []
    for more in ({"tower__construction": "lattice", "building": "yes"}, {"building__material": "metal", "building": "yes"}, {}):
        (m,) = osm.from_features([_tower(circle(0, 0, 13), height="172", **more)])
        assert m.kind == lm.MAST
    (low,) = osm.from_features([_tower(circle(0, 0, 5), tower__type="observation", building="yes", height="18")])
    assert low.kind == lm.FIRE_TOWER


def test_a_city_tower_takes_the_place_of_the_mast_another_source_has_there_and_is_seen_from_far_off():
    tower = osm.from_features([_tower(circle(3, 0, 12.6), height="130", tower__construction="concrete")])
    (a,) = lm.complete(lm.merged([lm.Landmark(lm.MAST, at(0, 0), source="theLIST")], tower))
    assert a.kind == lm.CITY_TOWER and a.height == 130 and a.source == osm.SOURCE
    assert lm.view_m(a) > 7000  # kunanyi / Mount Wellington's from Hobart's streets
    assert lm.view_m(a) > 2 * lm.view_m(lm.Landmark(lm.MAST, at(0, 0), height=130))
