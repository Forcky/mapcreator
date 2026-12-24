"""The spectators beside a stage (`core.spectators`): where a group may stand (never outside a bend, after a crest, past
the finish or near a side road's mouth), that a driver can see it, the figures' meshes, and what the track stage and the
validator do with them."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from fastapi.testclient import TestClient

from mapcreator.core import kn5, spectators, treefx, validate
from mapcreator.core.layout import RoadModel, finish_distance
from mapcreator.core.scene import LocalFrame, Mesh, Scene
from mapcreator.job import Job
from mapcreator.pipeline import track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.service import db, worker
from mapcreator.service.api import ServiceSettings, create_app
from mapcreator.service.routing import RouterUnavailable

class NoRouter:
    def preview(self, *a, **k):
        raise RouterUnavailable("no router in this test")


FRAME = LocalFrame(0.0, 0.0, 0.0)


def road(kappa, z=None, reverse=False):
    """A 6 m road, a station a metre, with curvature `kappa` at each."""
    kappa = np.asarray(kappa, float)
    s = np.arange(len(kappa), dtype=float)
    hd = np.concatenate([[0.0], np.cumsum(kappa[:-1])])
    xy = np.column_stack([np.concatenate([[0.0], np.cumsum(np.cos(hd[:-1]))]),
                          np.concatenate([[0.0], np.cumsum(np.sin(hd[:-1]))])])
    z = np.zeros(len(s)) if z is None else np.asarray(z, float)
    half, slope = np.full(len(s), 3.0), np.full(len(s), 0.03)
    return RoadModel.from_arrays(s, xy, z, hd, kappa, np.gradient(z), half, half, slope, slope, reverse)


def gates(r):
    return r, 50.0, finish_distance(r.length)


def bend(at=1000, radius=40.0, length=2400, turn=np.pi / 2):
    """A straight road with one left-hand bend."""
    k = np.zeros(length)
    k[at:at + int(radius * turn)] = 1 / radius
    return k


def flat(h=0.0):
    return lambda areas: lambda e, n: np.full(np.shape(e), h, float)


def side_of(r, xy):
    """+ to the left of the nearest station, and how far along it is."""
    i = int(np.argmin(np.hypot(r.e - xy[0], r.n - xy[1])))
    h = r.heading[i]
    return float((xy[1] - r.n[i]) * np.cos(h) - (xy[0] - r.e[i]) * np.sin(h)), float(r.d[i])


# -- where -------------------------------------------------------------------------------------------------------------

def test_the_ground_a_car_would_run_onto_is_kept_clear_outside_a_bend_and_not_inside():
    r = road(bend())
    zone = spectators.run_off([r])
    middle = 1031.0
    out = [spectators._beside(r, middle, "R", o)[0] for o in (6.0, 10.0, 20.0)]
    inside = [spectators._beside(r, middle, "L", o)[0] for o in (6.0, 10.0, 15.0)]
    assert spectators.in_run_off(zone, np.array(out)).all()
    assert not spectators.in_run_off(zone, np.array(inside)).any()
    # Straight on where the bend begins, as at a T-junction: kept clear for about 100 m, and no further.
    ahead = np.array([[1090.0, 0.0], [1110.0, 0.0]])
    assert spectators.in_run_off(zone, ahead).tolist() == [True, False]
    # The other way round, a car runs off the other end of the bend.
    back = road(bend(), reverse=True)
    end = np.array([r.e[1063], r.n[1063]]) - np.array([0.0, 80.0])
    assert not spectators.in_run_off(zone, end[None])[0]
    assert spectators.in_run_off(spectators.run_off([r, back]), end[None])[0]


def test_nobody_stands_after_a_crest_past_the_finish_or_before_the_start():
    x = np.arange(2400.0)
    z = np.where(np.abs(x - 1200) < 20, -(x - 1200) ** 2 / 200, -2.0)  # a sharp hump
    r = road(np.zeros(2400), z)
    ok = spectators.allowed([gates(r)], spectators.Surroundings())
    assert not ok[1201:1290].any() and ok[1000] and ok[1400]
    assert not ok[:60].any() and ok[61]
    finish = finish_distance(r.length)
    assert ok[int(finish) - 31] and not ok[int(finish) - 29:].any()
    both = spectators.allowed([gates(r), gates(road(np.zeros(2400), z, reverse=True))], spectators.Surroundings())
    assert not both[1110:1290].any()  # after it, whichever way the cars go
    assert not both[:int(r.length - finish) + 29].any()  # the reverse layout's run-off is this one's start


def test_mouths_and_kept_off_stretches_are_left_clear():
    r = road(np.zeros(2400))
    ok = spectators.allowed([gates(r)], spectators.Surroundings(mouths=[(800, 810)], keep_off=[(1500, 1600)]))
    assert not ok[786:825].any() and ok[784] and ok[826]
    assert not ok[1496:1605].any() and ok[1494] and ok[1606]


def groups_on(r, near=None, ground=None):
    near = near or spectators.Surroundings(mouths=[(1100.0, 1110.0)], access=[1105.0])
    return spectators.place([gates(r)], near, ground or flat())[0]


def test_groups_stand_back_from_the_road_apart_and_never_outside_the_bend():
    r = road(bend())
    groups = groups_on(r)
    assert {g.kind for g in groups} >= {"finish", "start", "junction"}
    zone = spectators.run_off([r])
    xy = np.column_stack([r.e, r.n])
    for g in groups:
        everyone = g.people[:, :2]
        gap = np.linalg.norm(everyone[:, None] - xy[None], axis=2).min(axis=1) - 3.0
        assert gap.min() >= spectators.SET_BACK_M - 0.3
        assert not spectators.in_run_off(zone, everyone).any()
        lo, hi = spectators.SIZE[g.kind]
        assert lo <= len(everyone) <= hi and g.views >= spectators.VIEW_MIN
        near = np.linalg.norm(everyone[:, None] - everyone[None], axis=2)
        assert near[~np.eye(len(near), dtype=bool)].min() > 0.45  # nobody stands in anybody
    d = np.array([g.d_m for g in groups])
    assert np.diff(d).min() >= spectators.SPACING_M


def test_a_bend_gets_a_group_inside_it_only_near_where_people_can_walk_in():
    r = road(bend(at=1000))
    near = spectators.Surroundings(access=[1300.0])
    found = [g for g in groups_on(r, near) if g.kind == "bend"]
    assert len(found) == 1 and side_of(r, found[0].people[0, :2])[0] > 0  # the left: inside a left-hand bend
    assert not [g for g in groups_on(r, spectators.Surroundings(access=[1900.0])) if g.kind == "bend"]


def test_a_bank_lets_them_nearer_and_low_ground_keeps_them_out():
    r = road(np.zeros(2400))
    assert min(g.offset_m for g in groups_on(r)) >= spectators.SET_BACK_M
    assert min(g.offset_m for g in groups_on(r, ground=flat(1.6))) == spectators.SET_BACK_BANK_M
    assert groups_on(r, ground=flat(-1.0)) == []
    assert groups_on(r, ground=flat(np.nan)) == []


def test_a_group_hidden_by_trees_or_a_bank_is_not_placed():
    r = road(np.zeros(2400))
    # A wall of trees 7 m past both edges, with nothing in front of it but the road.
    x = np.repeat(np.arange(0, 2400, 0.6), 2)
    y = np.tile([10.0, -10.0], len(x) // 2)
    near = spectators.Surroundings(mouths=[(1100, 1110)], trunks=np.column_stack([x, y]),
                                   tree_height=np.full(len(x), 20.0))
    assert groups_on(r, near) == []

    def ridge(areas):  # a 3 m bund 5-6 m past each edge, level ground behind it
        return lambda e, n: np.where(np.abs(np.abs(n) - 8.3) < 0.6, 3.0, 0.0)

    assert groups_on(r, ground=ridge) == []


def test_they_keep_out_of_bushes_and_are_seen_over_low_ones():
    r = road(np.zeros(2400))
    x = np.arange(0, 2400, 0.8)

    def hedge(height):  # along the left side, 6 m past the edge
        b = np.column_stack([x, np.full(len(x), 9.0), np.full(len(x), 1.2), np.full(len(x), height)])
        return groups_on(r, spectators.Surroundings(mouths=[(1100, 1110)], bushes=b))

    low, tall = hedge(0.8), hedge(2.0)
    assert any(g.side == "L" for g in low)
    assert tall and all(g.side == "R" for g in tall)
    people = np.vstack([g.people for g in low])
    assert (np.abs(people[:, 1] - 9.0) >= 1.2 + spectators.BUSH_CLEAR_M - 0.02).all()


def test_they_stand_clear_of_low_branches():
    r = road(np.zeros(2400))
    x = np.arange(0, 2400, 6.0)
    trees = np.column_stack([x, np.full(len(x), 13.0), np.full(len(x), 2.5)])
    groups = groups_on(r, spectators.Surroundings(mouths=[(1100, 1110)], branches=trees))
    people = np.vstack([g.people for g in groups])
    gap = np.hypot(people[:, None, 0] - trees[None, :, 0], people[:, None, 1] - trees[None, :, 1]).min()
    assert groups and gap >= 2.5 + spectators.BUSH_CLEAR_M - 0.05


def test_a_young_pines_branches_reach_out_below_head_height_and_a_grown_ones_do_not():
    young, grown = treefx.model("pine_young"), treefx.model("pine")
    assert treefx.reach_below(young, [0.8], spectators.HEAD_M)[0] > 2.0
    assert treefx.reach_below(grown, [1.0], spectators.HEAD_M)[0] < 0.7


@pytest.mark.parametrize("pose", list(spectators.POSES))
def test_no_trousers_show_through_the_jacket(pose):
    for seed in range(40):
        f = spectators.figure(np.random.default_rng(seed), pose)
        jacket = shapely.Polygon(f.pos[14].reshape(6, 9, 3)[0][:-1][:, [0, 2]])  # its hem, the lowest ring
        hem = f.pos[14][0, 1]
        for leg in (f.pos[0], f.pos[7]):
            low, high = leg.reshape(3, 7, 3)[1:]
            t = (hem - low[0, 1]) / (high[0, 1] - low[0, 1])
            assert jacket.buffer(0.004).contains(shapely.MultiPoint((low + t * (high - low))[:, [0, 2]]))
            assert jacket.buffer(0.004).contains(shapely.MultiPoint(high[:, [0, 2]]))


def test_they_keep_clear_of_what_is_built_and_of_the_boards_sight_lines():
    r = road(np.zeros(2400))
    house = shapely.box(0, 5, 2400, 40)
    groups = groups_on(r, spectators.Surroundings(mouths=[(1100, 1110)], standing=[house]))
    assert groups and all(g.side == "R" for g in groups)
    lines = spectators.sight_lines([r], [(r, 500.0, np.array([500.0, 4.5]))])
    assert len(lines) == 4 and lines[0].coords[-1] == (500.0, 4.5)


def test_the_same_road_gets_the_same_groups():
    r = road(bend())
    a, b = groups_on(r), groups_on(r)
    assert [g.record() for g in a] == [g.record() for g in b]
    assert all(np.array_equal(x.positions, y.positions)
               for x, y in zip(spectators.build(a, FRAME), spectators.build(b, FRAME)))


# -- the figures -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pose", list(spectators.POSES))
def test_a_figure_is_a_person_s_size_and_cheap(pose):
    for seed in range(8):
        f = spectators.figure(np.random.default_rng(seed), pose)
        p = np.concatenate(f.pos)
        tall = 1.77 if pose != "waving" else 1.9
        assert p[:, 1].min() == pytest.approx(0.0, abs=1e-6) and 1.45 < p[:, 1].max() < tall * 1.12
        assert np.abs(p[:, 0]).max() < 0.55 and np.abs(p[:, 2]).max() < 0.5
        assert len(p) <= 440 and sum(len(t) for t in f.tri) <= 500
        assert np.allclose(np.linalg.norm(np.concatenate(f.nrm), axis=1), 1.0)
        uv = np.concatenate(f.uv)
        assert uv.min() >= 0 and uv.max() <= 1


def test_the_groups_meshes_are_wound_outwards_face_the_road_and_stop_being_drawn_far_off():
    r = road(np.zeros(2400))
    groups = groups_on(r)
    meshes = spectators.build(groups, FRAME)
    assert len(meshes) == len(groups)
    for g, m in zip(groups, meshes):
        m.validate()
        assert m.name.startswith("SPECTATORS_") and m.renderable and m.lod_out_m == spectators.LOD_OUT_M
        t = m.positions.astype(float)[m.triangles]
        face = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        assert ((face * m.normals[m.triangles].sum(axis=1)).sum(axis=1) >= 0).all()
        towards = -np.sign(g.people[0, 1])  # the road runs along n = 0
        assert (np.sin(g.facing) * towards > 0).all()
    # Nothing but plain colours: a cell for each, no more than the atlas holds.
    assert sum(map(len, spectators.SWATCHES.values())) <= spectators.CELLS_ACROSS ** 2
    assert np.asarray(spectators.atlas()).max() <= 235


# -- the job, the track stage and the validator ------------------------------------------------------------------------

def job(**kw):
    return Job(track_id="t", waypoints=[{"lon": 147.0, "lat": -42.0}, {"lon": 147.01, "lat": -42.0}], **kw)


def test_they_are_off_unless_asked_for_and_a_circuit_may_ask():
    assert job().spectators is False and "spectators" not in db.job_dict(job())  # earlier jobs keep their hashes
    assert db.route_hash(job(spectators=True)) != db.route_hash(job())
    loop = [{"lon": 147.0, "lat": -42.0}, {"lon": 147.01, "lat": -42.0}, {"lon": 147.01, "lat": -42.01},
            {"lon": 147.0, "lat": -42.0}]
    # For a race track's crowd (`core.race.crowd`). Any other circuit gets none (`track_stage._spectators`).
    assert Job(track_id="t", waypoints=loop, circuit=True, spectators=True).spectators


def test_the_page_offers_them_once_a_worker_that_builds_them_asks_for_work(tmp_path):
    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads", ip_salt="salt",
                               worker_token="w" * 40)
    client = TestClient(create_app(settings, router=NoRouter(), turnstile=None, storage=None),
                        client=("203.0.113.7", 50000))

    def ask(*builds):
        return client.post("/api/worker/claim", headers={"Authorization": f"Bearer {'w' * 40}"},
                           json={"builds": list(builds)})

    def offered():
        return client.get("/api/config").json()["spectators"]

    points = [{"lon": 147.33, "lat": -42.81}, {"lon": 147.34, "lat": -42.80}]
    crowd = {"job": {"track_id": "crowd", "waypoints": points, "spectators": True}}
    road = {"job": {"track_id": "road", "waypoints": points}}
    assert not offered() and client.post("/api/jobs", json=crowd).status_code == 503
    assert ask("circuit").status_code == 204 and not offered()  # a worker from before them
    assert ask(*worker.BUILDS).status_code == 204 and offered()
    assert client.post("/api/jobs", json=crowd).status_code == 201
    assert client.post("/api/jobs", json=road).status_code == 201
    # Put back to the old worker, the job with spectators waits, and the one behind it doesn't.
    assert ask("circuit").json()["job"]["track_id"].startswith("mc_road")
    assert ask("circuit").status_code == 204 and not offered()
    assert ask(*worker.BUILDS).json()["job"]["spectators"] is True


def ground_mesh(name, y0, y1, length=2400, step=20):
    x = np.arange(0, length + step, step, dtype=float)
    pos = np.concatenate([FRAME.to_ac(x, np.full(len(x), y), np.zeros(len(x))) for y in (y0, y1)]).astype(np.float32)
    i, n = np.arange(len(x) - 1), len(x)
    tri = np.concatenate([np.column_stack([i, i + 1, i + n]), np.column_stack([i + 1, i + n + 1, i + n])])
    return Mesh(name, "grass", pos, np.tile([0, 1, 0], (2 * n, 1)).astype(np.float32),
                np.zeros((2 * n, 2), np.float32), tri)


def test_the_track_stage_places_them_and_the_validator_checks_them(tmp_path, monkeypatch):
    r = road(np.zeros(2400))
    monkeypatch.setattr(track_stage.route_stage, "driveways", lambda work, job: [])
    scene = Scene(FRAME, meshes=[ground_mesh("1ROAD_000", -3, 3, step=2), ground_mesh("1GRASS_T0", 3, 60),
                                 ground_mesh("1GRASS_T1", -60, -3)])
    c = {"s": r.d, "xy": np.column_stack([r.e, r.n]), "heading": r.heading, "z": r.z}
    sec = {"half_left": r.half_left, "half_right": r.half_right}
    logic = [(SimpleNamespace(key=""), r, [], [], [], gates(r)[1:])]
    boards = {"": SimpleNamespace(spots=[], meshes=[])}
    work = WorkDir(tmp_path)
    out_root = work.stage(track_stage.STAGE)

    def run(j):
        return track_stage._spectators(j, work, c, sec, logic, [scene], boards, [(1100, 1110)], [], [], out_root)

    crowd, stats = run(job(spectators=True))
    doc = json.loads((out_root / track_stage.SPECTATORS).read_text())
    assert stats["groups"] == len(crowd.meshes) == len(doc["drawn"]) >= 3
    assert stats["people"] == sum(g["people"] for g in doc["drawn"])
    assert run(job()) == (None, None) and not (out_root / track_stage.SPECTATORS).exists()
    with monkeypatch.context() as m:  # an open route on a race track isn't a rally stage
        m.setattr(track_stage.race_track, "venue", lambda work: object())
        assert run(job(spectators=True)) == (None, None)

    def checked(meshes):
        rep = validate.Report()
        names = sorted({m.material for m in meshes})
        path = tmp_path / "t.kn5"
        kn5.write(path, root="t", textures={"a.dds": b"DDS x"}, dummies=[],
                  materials=[kn5.Kn5Material(n, textures={"txDiffuse": "a.dds"}) for n in names],
                  meshes=[track_stage._kn5_mesh(m, {n: i for i, n in enumerate(names)}) for m in meshes])
        validate.spectator_checks(rep, "main", kn5.read(path))
        return rep

    good = checked(scene.meshes + crowd.meshes)
    assert good.ok and len(good.passed) == 2
    assert checked(scene.meshes).passed == []
    near = crowd.meshes[0]
    side = np.sign(near.positions[:, 2].mean())
    near.positions[:, 2] -= side * 8.0
    assert any("stand back from the road" in f for f in checked(scene.meshes + crowd.meshes).failed)
    near.positions[:, 2] += side * 8.0
    near.name = "1WALL_" + near.name
    assert any("passable" in f for f in checked(scene.meshes + crowd.meshes).failed)


def test_the_attribution_file_says_they_are_made_up(tmp_path):
    for crowd in (True, False):
        track_stage._write_attribution(tmp_path, [], "A road", notes=[track_stage.SPECTATORS_LINE] * crowd)
        assert (track_stage.SPECTATORS_LINE in (tmp_path / "ATTRIBUTION.txt").read_text()) == crowd
