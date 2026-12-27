"""Driveways made up for the houses along a kerbed street, and the cars on them (`core.house_drives`)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import config
from mapcreator.core import car_parks, house_drives, kerbs
from mapcreator.core.streets import DRIVEWAY, ROAD, Street
from mapcreator.job import Job
from mapcreator.pipeline import mesh_stage, section_stage
from mapcreator.pipeline.workdir import WorkDir

N = 1201
S = np.arange(N, dtype=float)
XY, HEADING, HALF = np.column_stack([S, np.zeros(N)]), np.zeros(N), np.full(N, 3.5)
FACE = 3.5 + kerbs.CHANNEL_M


def kerbed(path=3.2, paved=0.0, k=None):
    k = np.ones(N) if k is None else k
    return kerbs.Kerbs({"L": k, "R": k}, {side: np.full(N, path) for side in "LR"},
                       {side: np.full(N, paved) for side in "LR"}, {side: np.ones(N, bool) for side in "LR"})


def houses(gap=5.0, width=15.0, front=16.0, deep=12.0, x0=30.0, x1=1170.0, sides=(1,)):
    xs = np.arange(x0, x1 - width, width + gap)
    return [shapely.box(x, min(y * front, y * (front + deep)), x + width, max(y * front, y * (front + deep)))
            for y in sides for x in xs]


def drives(buildings, k=None, **kw):
    return house_drives.plan(S, XY, HEADING, HALF, HALF, k or kerbed(), buildings, **kw)


def test_most_houses_get_one_from_the_kerb_to_the_wall_or_past_it():
    built = houses(sides=(1, -1))
    made, stats = drives(built)
    assert stats["houses"] == len(built) and stats["made_up"] == len(made) == pytest.approx(0.85 * len(built), rel=0.08)
    assert 0.3 < stats["beside"] / len(made) < 0.6 and 0.25 < stats["cars"] / len(made) < 0.55
    tree = shapely.STRtree(built)
    for d in made:
        west, south, east, north = d.shape.bounds
        assert min(abs(south), abs(north)) == pytest.approx(FACE + kerbs.KC_WIDTH_M - kerbs.CHANNEL_M)
        assert d.s1 - d.s0 == pytest.approx(kerbs.CROSSOVER_M) and (north > 0) == (d.side == "L")
        own = tree.query(d.shape, "intersects")
        if d.beside:  # in the gap, on past the front
            assert not len(own) and max(abs(south), abs(north)) == pytest.approx(16 + house_drives.BESIDE_PAST_M)
        else:
            assert len(own) == 1 and max(abs(south), abs(north)) == pytest.approx(16.2)
            assert east - west == pytest.approx(house_drives.GARAGE_M)


def test_with_no_room_beside_a_house_it_goes_to_the_wall():
    made, stats = drives(houses(gap=1.5))
    assert stats["made_up"] > 30 and not stats["beside"]


@pytest.mark.parametrize("change", [
    dict(front=40.0),  # too far back
    dict(front=6.0),  # shops standing on the footpath
    dict(width=6.0, gap=0.0),  # a terrace
    dict(width=5.0, deep=6.0, gap=20.0),  # sheds
    dict(width=40.0, deep=30.0),  # a school
])
def test_other_buildings_get_none(change):
    assert drives(houses(**change))[0] == []


def test_none_off_the_kerbs_or_where_the_kerb_is_taken():
    k = ((S > 300) & (S < 600)).astype(float)
    made, _ = drives(houses(), kerbed(k=k))
    assert made and all(300 < d.s0 and d.s1 < 600 for d in made)
    taken = {"L": (S > 200) & (S < 900), "R": np.zeros(N, bool)}
    made, _ = drives(houses(), clear=taken)
    assert made and not any(200 < d.s0 < 900 for d in made)


def test_a_house_on_a_corner_gets_none():
    street = Street(shapely.LineString([(600, 0), (600, 200)]), 6.0, ROAD)
    made, stats = drives(houses(), ways=[street])
    assert made and not any(560 < d.s0 < 635 for d in made)


def test_a_mapped_driveway_is_the_house_s_own():
    built = houses()
    some = [Street(shapely.LineString([(b.centroid.x, 4), (b.centroid.x, 16)]), 3.0, DRIVEWAY) for b in built]
    made, stats = drives(built, ways=some[:20])
    assert stats["mapped"] == 20 and made and all(d.s0 > built[19].bounds[2] for d in made)
    assert drives(built, ways=some[: len(built) * 3 // 4])[0] == []  # whoever mapped those has seen the rest


def test_none_crosses_a_fence_or_a_listed_tree():
    fence = shapely.LineString([(0, 12), (600, 12)])
    assert all(d.s0 > 590 for d in drives(houses(), fences=[fence])[0])
    trees = np.column_stack([np.arange(600.0, 1200.0, 2.0), np.full(300, 6.0)])
    assert all(d.s0 < 600 for d in drives(houses(), trees=trees)[0])
    one = np.array([[610.0, 6.0]])
    assert all(d.shape.distance(shapely.Point(one[0])) > 0.9 for d in drives(houses(), trees=one)[0])


def test_a_house_s_driveway_is_the_same_from_the_other_way():
    built = houses(sides=(1, -1))
    there, _ = drives(built)
    back, _ = house_drives.plan(S, XY[::-1], HEADING + np.pi, HALF, HALF, kerbed(), built)
    places = [sorted((round(d.shape.centroid.x), round(d.shape.centroid.y), d.beside, d.car is None) for d in made)
              for made in (there, back)]
    assert places[0] == places[1] and len(there) > 80


def test_each_gets_a_crossing_in_the_kerb():
    made, _ = drives(houses())
    x, records = kerbs.crossovers(S, made, kerbed())
    assert len(records) == len(made) and {r["kind"] for r in records} == {house_drives.KIND}
    assert all(x[d.side][int((d.s0 + d.s1) / 2)] == 1 for d in made)


def test_a_car_stands_behind_the_footpath_and_off_the_wall():
    built = houses(sides=(1, -1))
    made, stats = drives(built)
    cars = house_drives.parked(made, XY)
    assert len(cars) == stats["cars"] > 10 and not cars.marked.any() and (cars.car >= 0).all()
    behind = FACE + 3.2 + kerbs.USUAL_PATH_M
    assert (np.abs(cars.xy[:, 1]) - house_drives.CAR_M / 2 > behind).all()
    boxes = [shapely.box(x - 0.9, y - 2.4, x + 0.9, y + 2.4) for x, y in cars.xy]
    assert not len(shapely.STRtree(built).query(boxes, "intersects")[0])
    assert house_drives.parked(drives(houses(front=11.0))[0], XY).xy.shape[1] == 2
    assert not any(d.car for d in drives(houses(front=11.0))[0] if not d.beside)  # no room for one


def test_they_re_written_and_read_back(tmp_path):
    made, _ = drives(houses())
    again = [house_drives.from_record(json.loads(json.dumps(d.record()))) for d in made]
    assert [(d.side, d.beside, d.car is None) for d in again] == [(d.side, d.beside, d.car is None) for d in made]
    assert all(a.shape.symmetric_difference(b.shape).area < 0.1 for a, b in zip(again, made))
    cars = house_drives.parked(made, XY)
    car_parks.save(tmp_path / "c.npz", cars)
    both = car_parks.joined(car_parks.load(tmp_path / "c.npz"), car_parks.none())
    assert len(both) == len(cars)


# -- the stages --------------------------------------------------------------------------------------------------------

JOB = Job.model_validate({"track_id": "t", "waypoints": [{"lon": 145, "lat": -37}, {"lon": 145.01, "lat": -37}]})


def planned(tmp_path, zones=(), found=(), **region):
    work = WorkDir(tmp_path)
    region = SimpleNamespace(**{"epsg": 28355, "house_drives": True, "buildings": lambda b, st: houses(), **region})
    c = {"s": S, "xy": XY, "heading": HEADING}
    stats = section_stage._house_drives(work, JOB, config.load(), region, c, HALF, HALF, kerbed(), list(found), [], [], [],
                                        list(zones))
    return stats, section_stage.house_drives(work)


def test_the_section_stage_plans_them(tmp_path, caplog):
    stats, made = planned(tmp_path)
    assert stats["made_up"] == len(made) > 30
    assert planned(tmp_path, house_drives=False) == (None, [])  # and an old plan is gone
    council = [{"side": "L", "from_m": 100.0, "to_m": 104.0, "type": "roadrive"}]
    assert planned(tmp_path, zones=council) == (None, [])  # its own record says where they are

    def down(box, settings):
        raise OSError("down")

    assert planned(tmp_path, fences=down, streets=down)[0]["made_up"] == len(made)
    assert "houses' driveways without the fences (OSError: down)" in caplog.text
    assert planned(tmp_path, buildings=down) == (None, [])


def test_the_ground_under_them_is_concrete():
    made, _ = drives(houses())
    sec = {"half_left": HALF, "half_right": HALF}
    ground = mesh_stage.beside_paths(SimpleNamespace(paths=None), None, {"xy": XY, "heading": HEADING}, sec, made)
    assert ground["concrete"] == [d.shape for d in made]
    assert mesh_stage.beside_paths(SimpleNamespace(paths=None), None, {"xy": XY, "heading": HEADING}, sec) == {}


def test_they_are_paved_without_a_map_of_the_ground(tmp_path, monkeypatch):
    """A worker without a vegetation map still draws the concrete, and nothing else of the ground changes."""
    from pyproj import Transformer

    from mapcreator.core import grass
    from mapcreator.core.scene import Scene
    from mapcreator.job import Waypoint
    from mapcreator.pipeline import profile_stage, route_stage

    x0, y0 = 520_000.0, 5_250_000.0
    region = SimpleNamespace(
        epsg=28355, grass=None, speed_limits=None, speed_limits_attributions={}, bridge_register=None, bridge_register_attribution=None,
        streets=lambda b, st: [],
        buildings=lambda b, st: [], elevation=lambda st: SimpleNamespace(
            resolution_m=2.0, load_corridor=lambda xy, m: 1, sample=lambda x, y: np.full(np.broadcast(x, y).shape, 30.0)),
        to_lonlat=lambda: Transformer.from_crs(28355, 4326, always_xy=True))
    for stage in (profile_stage, section_stage, mesh_stage):
        monkeypatch.setattr(stage, "job_region", lambda waypoints: region)
    job = Job(track_id="t", waypoints=[Waypoint(lon=147.30, lat=-42.80), Waypoint(lon=147.31, lat=-42.80)])
    work = WorkDir(tmp_path / "work")
    xy = np.column_stack([x0 + np.arange(0, 401.0, 10.0), np.full(41, y0)])
    np.savez_compressed(work.stage(route_stage.STAGE) / "route.npz", xy=xy, seg_run=np.zeros(40, np.int64), epsg=28355)
    work.write_json(route_stage.STAGE, "runs.json", [{"from_m": 0.0, "to_m": 400.0, "way_id": 1,
                                                     "tags": {"highway": "residential", "surface": "asphalt", "width": "8"}}])
    profile_stage.run(job, config.load(), work)
    section_stage.run(job, config.load(), work)

    def ground():
        mesh_stage.run(job, config.load(), work)
        meshes = [m for m in Scene.load(work.root / mesh_stage.STAGE).meshes if m.name.startswith("1GRASS")]
        return meshes, work.read_json(mesh_stage.STAGE, "grass.json")

    paved = grass.BY_KEY[grass.PAVED].material
    before, doc = ground()
    assert paved not in {m.material for m in before} and doc == {"source": "none"}

    drive = house_drives.Drive("L", 198.0, 202.0, shapely.box(x0 + 198, y0 + 5, x0 + 202, y0 + 20), False)
    work.write_json(section_stage.STAGE, section_stage.HOUSE_DRIVES, {"drives": [drive.record()]})
    after, doc = ground()
    assert {m.material for m in after} - {m.material for m in before} == {paved}
    assert doc["source"] == "none" and doc["areas"] == 0
    corners = np.concatenate([m.positions[m.triangles] for m in after if m.material == paved])[:, :, [0, 2]]
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    assert np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2 == pytest.approx(4 * 15, abs=6)
