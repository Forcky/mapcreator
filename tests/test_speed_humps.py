"""Speed humps, raised tables and cushions (`core.speed_humps`): found on the route, shaped, and built on the road."""

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mapcreator.core import ai_line, furniture, mesh
from mapcreator.core import speed_humps as sh
from mapcreator.core.scene import LocalFrame
from mapcreator.job import Job
from mapcreator.providers.osm import index
from mapcreator.service import db, worker
from mapcreator.service.api import create_app
from mapcreator.service.routing import RouterUnavailable
from mapcreator.service.settings import ServiceSettings


class NoRouter:
    def preview(self, *a, **k):
        raise RouterUnavailable("no router in this test")


N = 201
HALF = 4.0
FRAME = LocalFrame(0.0, 0.0, 50.0)
S = np.arange(N, dtype=float)
STREET = {"highway": "residential"}


def _ribbon(half=HALF, crown=0.03):
    xy = np.column_stack([S, np.zeros(N)])  # east, so left is north
    flat, h, c = np.zeros(N), np.full(N, half), np.full(N, crown)
    return mesh.build_ribbon(xy, 50.0 + 0.02 * S, flat, flat, h, h, c, c, lambda e, n: np.full(np.shape(e), 40.0))


def _road(x, y):
    return 50.0 + 0.02 * np.asarray(x) - 0.03 * np.abs(y)


def _device(kind, at, tag=None, **more):
    return {"kind": kind, "tag": tag or kind, "xy": [at, 0.0], "at_m": at, **more}


def _plan(*devices, tags=STREET, posted=50.0, **kw):
    return sh.plan({"devices": list(devices)}, S, lambda r: r["at_m"], lambda i: tags, np.full(N, posted), **kw)


def _build(*devices, tags=STREET, half=HALF, **kw):
    drawn, left = _plan(*devices, tags=tags, **kw)
    assert not left
    h = np.full(N, half)
    return sh.build(drawn, _ribbon(half), S, h, h, lambda i: tags, FRAME)


def _points(m):
    return np.column_stack(FRAME.from_ac(np.asarray(m.positions, float)))


def test_the_tags_that_are_drawn():
    assert [sh.kind_of({"traffic_calming": v}) for v in ("hump", "bump", "table", "cushion", "island;cushion", "Table")] \
        == ["hump", "hump", "table", "cushion", "cushion", "table"]
    assert [sh.kind_of({"traffic_calming": v}) for v in ("island", "chicane", "choker", "dip", "rumble_strip", "yes")] \
        == [None] * 6
    assert sh.kind_of({}) is None


def test_devices_are_found_on_the_route_and_not_beside_it():
    route = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0]])
    nodes = [{"id": 1, "xy": (100.0, 40.0), "tags": {"traffic_calming": "hump"}},
             {"id": 2, "xy": (50.0, 0.2), "tags": {"traffic_calming": "table", "highway": "crossing"}},
             {"id": 3, "xy": (50.0, 12.0), "tags": {"traffic_calming": "hump"}},  # on a side road
             {"id": 4, "xy": (60.0, 0.0), "tags": {"highway": "crossing"}}]
    ways = [({"highway": "residential"}, 0.0, 60.0), ({"traffic_calming": "table"}, 60.0, 72.0)]
    found = sh.find(route, nodes, ways)["devices"]
    assert [(d["kind"], d["at_m"], d.get("node"), d.get("length_m")) for d in found] == [
        ("table", 50.0, 2, None), ("table", 66.0, None, 12.0), ("hump", 140.0, 1, None)]
    assert found[1]["xy"] == [66.0, 0.0]


def test_a_hump_is_the_drawings_arc_and_a_table_has_their_ramps():
    (hump, table, bus, fast), _ = sh.plan(
        {"devices": [_device("hump", 30), _device("table", 60), _device("table", 90), _device("table", 120)]}, S,
        lambda r: r["at_m"], lambda i: {"highway": "tertiary" if i == 90 else "residential"},
        np.where(S >= 110, 70.0, 50.0))
    # The Watts profile, 3.7 m long: Inner West Council's table for 100 mm, scaled.
    x = np.array([0.0, 0.6, 1.0, 1.3, 1.5, 1.7, 1.85])
    assert hump.height(x) * 100 / 75 * 1000 == pytest.approx([100, 90, 71, 51, 34, 16, 0], abs=2.0)
    assert (table.flat, table.ramp) == pytest.approx((4.2, 0.075 * 15))
    assert (bus.flat, bus.ramp) == pytest.approx((6.0, 0.075 * 15))
    assert (fast.flat, fast.ramp) == pytest.approx((6.0, 0.075 * 25))
    assert max(d.height(np.linspace(-9, 9, 999)).max() for d in (hump, table, bus, fast)) == pytest.approx(0.075, abs=1e-4)
    (way,), _ = _plan(_device("table", 60, length_m=14.0))
    assert 2 * way.half == pytest.approx(14.0)


@pytest.mark.parametrize("device, kw, why", [
    (_device("hump", 100), {"posted": 80.0}, "fast_road"),
    (_device("table", 100), {"posted": 100.0}, "fast_road"),
    (_device("hump", 100), {"unsealed": np.ones(N, bool)}, "unsealed"),
    (_device("table", 100), {"rings": np.ones(N, bool)}, "roundabout"),
    (_device("table", 100, length_m=60.0), {}, "too_long"),
    (_device("hump", 100, length_m=60.0), {}, "too_long"),
    (_device("hump", 3), {}, "road_end"),
    (_device("hump", 100), {"spawns": [104.0]}, "start_grid"),
])
def test_what_is_left_out_and_why(device, kw, why):
    assert _plan(device, **kw) == ([], [{**device, "left_out": why}])


def test_a_road_with_no_known_limit_gets_its_devices():
    assert len(_plan(_device("hump", 100), posted=np.nan)[0]) == 1


def test_one_mapped_twice_is_built_once_the_table_first():
    drawn, left = _plan(_device("hump", 98), _device("table", 100), _device("cushion", 104), _device("hump", 120))
    assert [(d.kind, d.at) for d in drawn] == [("table", 100), ("hump", 120)]
    assert [(r["kind"], r["left_out"]) for r in left] == [("hump", "mapped_twice"), ("cushion", "mapped_twice")]


def test_a_hump_lies_on_the_road_from_lip_to_lip_and_eases_down_at_the_sides():
    built = _build(_device("hump", 100.4))
    body, paint = built.meshes
    assert body.name.startswith("1ROAD_SH") and body.material == sh.MATERIAL and paint.material == sh.PAINT_MATERIAL
    p = _points(body)
    rise = p[:, 2] - _road(p[:, 0], p[:, 1])
    assert np.ptp(p[:, 0]) == pytest.approx(3.7, abs=1e-3) and np.abs(p[:, 1]).max() == pytest.approx(HALF, abs=1e-3)
    assert rise.max() == pytest.approx(0.075, abs=2e-3)
    edge = (np.abs(p[:, 1]) > HALF - 0.01) | (np.abs(p[:, 0] - 100.4) > 1.84)
    assert rise[edge] == pytest.approx(-sh.SINK_M, abs=2e-3)  # no gap, and no step
    assert (np.asarray(body.normals)[:, 1] > 0.9).all()
    # The keys are on it, just above its surface, and clear of the middle.
    q = _points(paint)
    over = q[:, 2] - _road(q[:, 0], q[:, 1]) - sh.Device("hump", 100.4, 0, 1.85, 50, {}).height(q[:, 0] - 100.4)
    assert over == pytest.approx(sh.PAINT_LIFT_M, abs=3e-3)
    assert np.abs(q[:, 0] - 100.4).min() > 0.7


def test_a_table_is_flat_on_top_and_no_ramp_is_steeper_than_1_in_15():
    built = _build(_device("table", 100.0))
    p = _points(built.meshes[0])
    middle = p[np.abs(p[:, 1]) < 0.1]
    rise = middle[:, 2] - _road(middle[:, 0], middle[:, 1])
    assert rise[np.abs(middle[:, 0] - 100) <= 2.11] == pytest.approx(0.075, abs=1e-3)
    x, h = middle[np.argsort(middle[:, 0])][:, [0, 2]].T
    # The foot is SINK_M under the road, which steepens what's left of the ramp a little.
    assert np.abs(np.diff(h) / np.diff(x) - 0.02).max() < (0.075 + sh.SINK_M) / (0.075 * 15) + 1e-3


def test_cushions_sit_one_to_a_lane_with_gaps_for_a_bus():
    assert sh.cushions({}, 4.0, 4.0) == [(-1.8, 0.95), (1.8, 0.95)]  # lanes no wider than 3.6 m
    assert sh.cushions({"oneway": "yes"}, 2.0, 2.0) == [(0.0, 0.95)]
    assert len(sh.cushions({"lanes": "4"}, 6.0, 6.0)) == 4
    assert [round(h * 2, 2) for _, h in sh.cushions({}, 2.2, 2.2)] == [1.8, 1.8]  # a narrow street's are narrower
    built = _build(_device("cushion", 100.0))
    bodies = [m for m in built.meshes if m.material == sh.MATERIAL]
    assert len(bodies) == 2
    for m, mid in zip(bodies, (-1.8, 1.8)):
        p = _points(m)
        assert (p[:, 1].min(), p[:, 1].max()) == pytest.approx((mid - 0.95, mid + 0.95), abs=1e-3)
        assert np.ptp(p[:, 0]) == pytest.approx(3.0, abs=1e-3)


def test_the_record_and_the_signs():
    drawn, _ = _plan(_device("hump", 50), _device("table", 100), _device("hump", 150))
    built = sh.build(drawn, _ribbon(), S, np.full(N, HALF), np.full(N, HALF), lambda i: STREET, FRAME)
    assert built.stats == {"table": 1, "hump": 2}
    assert built.records[0] == {**_device("hump", 50), "station_m": 50, "drawn_as": "hump", "long_m": 3.7, "ramp_m": 1.85,
                                "height_m": 0.075, "posted_kmh": 50.0}
    assert sh.signed(drawn, [101.0]) == [50, 150]  # the raised crossing has the crossing's own signs
    assert sh.signed(_plan(_device("hump", 50), posted=40.0)[0]) == []
    assert sh.signed(_plan(_device("hump", 50), posted=np.nan)[0]) == []


def test_a_hump_sign_faces_each_ways_traffic_with_its_advisory_speed_under_it():
    n = 400
    s, flat, half, slope = np.arange(n, dtype=float), np.zeros(n), np.full(n, HALF), np.full(n, 0.03)
    args = (s, np.column_stack([s, flat]), np.full(n, 100.0), flat, flat, half, half, slope, slope, flat,
            np.full(n, 50.0), LocalFrame(0.0, 0.0, 0.0))
    meshes, stats, tex = furniture.furniture(*args, humps=[200.0])
    assert stats["hump_signs"] == 2 and {"hump", "hump_speed"} <= set(tex.cells)
    mouth = np.abs(s - 200) < 30
    assert furniture.furniture(*args, humps=[200.0], mouth_l=mouth)[1]["hump_signs"] == 1  # no room within 12 m
    plain, stats, tex = furniture.furniture(*args)
    assert "hump_signs" not in stats and "hump" not in tex.cells
    assert sum(len(m.positions) for m in meshes) > sum(len(m.positions) for m in plain)


def test_an_index_says_whether_it_keeps_speed_humps(tmp_path):
    src = tmp_path / "street.osm"
    src.write_text('<?xml version="1.0"?><osm version="0.6"><node id="1" lat="-37.8" lon="145.0"/>'
                   '<node id="2" lat="-37.8" lon="145.001"><tag k="traffic_calming" v="hump"/><tag k="note" v="x"/></node>'
                   '<node id="3" lat="-37.8" lon="145.002"/><way id="1"><nd ref="1"/><nd ref="2"/><nd ref="3"/>'
                   '<tag k="highway" v="residential"/></way></osm>', encoding="utf-8")
    new, old = tmp_path / "new.sqlite", tmp_path / "old.sqlite"
    index.build_index(src, new, reader="xml")
    found = index.road_nodes(new, (144.99, -37.81, 145.01, -37.79))["elements"]
    assert [(e["id"], e["tags"]) for e in found] == [(2, {"traffic_calming": "hump"})]
    assert index.has_traffic_calming(new)
    shutil.copyfile(new, old)
    with closing(sqlite3.connect(old)) as con:
        con.execute("UPDATE meta SET value = 'crossing|traffic_sign' WHERE key = 'road_node_keys'")
        con.commit()
    assert not index.has_traffic_calming(old)


def test_the_ai_is_asked_to_slow_before_each_hump():
    n = 201
    pos = np.column_stack([np.arange(n) * 5.0, np.zeros(n), np.zeros(n)])
    line = ai_line.AiLine(pos=pos, length=pos[:, 0].copy(), extra=np.zeros((n, ai_line.EXTRA_FIELDS)))
    paces = ai_line.hump_paces(line, [(502.0, 0.5), (502.0, 300.0), (20.0, 0.0)])  # the second isn't on this layout
    assert [(round(a * 1000), round(b * 1000), p) for a, b, p in paces] == [
        (0, 30, ai_line.HUMP_PACE), (440, 510, ai_line.HUMP_PACE)]
    near = ai_line.hump_paces(line, [(500.0, 0.0), (540.0, 0.0)])  # two close together are one stretch
    assert [(round(a * 1000), round(b * 1000)) for a, b, _ in near] == [(440, 550)]
    assert ai_line.hump_paces(line, []) == []


def _job(**kw):
    return Job(track_id="t", waypoints=[{"lon": 145.0, "lat": -37.8}, {"lon": 145.01, "lat": -37.8}], **kw)


def test_they_are_off_unless_asked_for():
    assert _job().speed_humps is False and "speed_humps" not in db.job_dict(_job())  # earlier jobs keep their hashes
    assert db.route_hash(_job(speed_humps=True)) != db.route_hash(_job())


def test_the_page_offers_them_once_a_worker_that_builds_them_asks_for_work(tmp_path):
    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads", ip_salt="salt",
                               worker_token="w" * 40)
    client = TestClient(create_app(settings, router=NoRouter(), turnstile=None, storage=None),
                        client=("203.0.113.7", 50000))

    def ask(*builds):
        return client.post("/api/worker/claim", headers={"Authorization": f"Bearer {'w' * 40}"},
                           json={"builds": list(builds)})

    def offered():
        return client.get("/api/config").json()["speed_humps"]

    points = [{"lon": 147.33, "lat": -42.81}, {"lon": 147.34, "lat": -42.80}]
    humps = {"job": {"track_id": "humps", "waypoints": points, "speed_humps": True}}
    assert not offered() and client.post("/api/jobs", json=humps).status_code == 503
    assert ask("circuit", "spectators").status_code == 204 and not offered()  # a worker from before them
    assert ask(*worker.BUILDS).status_code == 204 and offered()
    assert client.post("/api/jobs", json=humps).status_code == 201
    assert ask("circuit", "spectators").status_code == 204  # it isn't handed one it can't build
    assert ask(*worker.BUILDS).json()["job"]["speed_humps"] is True


def test_the_page_offers_them_on_any_road_but_a_race_track():
    script = (Path(worker.__file__).parent / "static" / "app.js").read_text(encoding="utf-8")
    assert "el.humpsChoice.hidden = !state.config.speed_humps || Boolean(state.raceTrack);" in script
    assert "if (el.humps.checked && !el.humpsChoice.hidden) job.speed_humps = true;" in script
