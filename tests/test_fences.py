"""Paddock fences (`core.fences`): where they go along the land parcels' boundary with the road reserve, and how they
stand on the ground."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import fences, grass, kn5, water
from mapcreator.core.scene import LocalFrame, Scene
from mapcreator.pipeline import mesh_stage

FRAME = LocalFrame(500.0, 0.0, 0.0)
HALF = 3.0
LENGTH = 1000.0


def route(length=LENGTH):
    s = np.arange(0.0, length + 1.0)
    c = {"s": s, "xy": np.column_stack([s, np.zeros(len(s))]), "heading": np.zeros(len(s))}
    return c, {"half_left": np.full(len(s), HALF), "half_right": np.full(len(s), HALF)}


def all_of(key):
    return lambda xy: np.full(len(np.asarray(xy).reshape(-1, 2)), key, dtype=object)


PADDOCKS = [shapely.box(-50, 10, 1050, 400), shapely.box(-50, -400, 1050, -10)]
pasture = all_of(grass.PASTURE)


def plan(lots=PADDOCKS, classes=pasture, **kw):
    c, sec = route()
    return fences.plan(c, sec, lots, classes, **kw)


def flat(h=20.0):
    return lambda e, n: np.full(np.shape(e), h)


def offsets(p):
    return np.concatenate([r.xy[:, 1] for r in p.runs])


def test_a_paddock_either_side_is_fenced_along_its_boundary_with_the_reserve():
    p = plan()
    assert [r.side for r in p.runs] == ["L", "R"]
    assert set(np.round(np.abs(offsets(p)), 3)) == {10.0}
    assert p.stats["fence_m"] == pytest.approx(2 * LENGTH, rel=0.1)


@pytest.mark.parametrize("key", [grass.FOREST, grass.HEATH, grass.MOOR, grass.TUSSOCK, grass.UNKNOWN])
def test_only_farmland_is_fenced(key):
    p = plan(classes=all_of(key))
    assert not p.runs and p.stats["left_out_m"]["not_farmland"] > 1000


def test_crops_are_fenced_and_a_clump_of_trees_between_paddocks_is_fenced_across():
    def classes(xy):
        x = np.asarray(xy)[:, 0]
        return np.where((x > 300) & (x < 320), grass.FOREST, np.where(x > 700, grass.FOREST, grass.CROP)).astype(object)

    p = plan(classes=classes)
    assert len(p.runs) == 2
    assert all(r.xy[:, 0].max() == pytest.approx(700, abs=3) for r in p.runs)


@pytest.mark.parametrize("edge", [2.0, 0.0, -1.5])
def test_a_boundary_on_the_verge_has_its_fence_set_back_off_it(edge):
    p = plan(lots=[shapely.box(-50, HALF + edge, 1050, 400)])
    assert [r.side for r in p.runs] == ["L"]
    assert offsets(p) == pytest.approx(HALF + fences.MIN_EDGE_M, abs=0.05)
    assert p.stats["fence_m"] > 950 and p.stats["set_back_m"] == pytest.approx(p.stats["fence_m"], abs=5)


def test_the_grass_between_a_road_and_the_sea_isnt_a_paddock(monkeypatch):
    monkeypatch.setattr(mesh_stage.section_stage, "read_parcels", lambda *a: (PADDOCKS, []))
    c, sec = route()
    region, ground = SimpleNamespace(buildings=None), SimpleNamespace(classes=pasture)

    def sides(level, shore):
        there = water.WaterBody(shapely.box(-5000, -20_000, 6000, -shore), level)
        p, _ = mesh_stage._paddock_fences(region, None, c, sec, ground, [there], zones=[], blocked=np.zeros(len(c["s"]), bool))
        return [r.side for r in p.runs]

    assert sides(0.0, 60) == ["L"] and sides(0.0, 150) == ["L", "R"]
    assert sides(0.0, 30) == ["L"]  # the paddock across the road keeps its own
    assert sides(200.0, 60) == ["L", "R"]  # a lake or a dam


def test_a_fence_joins_up_where_the_reserve_narrows():
    lot = shapely.Polygon([(-50, 12), (400, 12), (600, 4), (1050, 4), (1050, 400), (-50, 400)])
    p = plan(lots=[lot])
    assert len(p.runs) == 1 and np.abs(np.diff(offsets(p))).max() < 0.2
    assert offsets(p).min() > HALF + fences.MIN_EDGE_M - 0.05 and offsets(p).max() == pytest.approx(12)


def test_a_fence_set_back_stays_off_the_road_on_the_inside_of_a_tight_bend():
    a = np.linspace(0, np.pi, 400)
    xy = np.vstack([[(x, 0.0) for x in np.arange(0, 200)], np.column_stack([200 + 8 * np.sin(a), 8 - 8 * np.cos(a)]),
                    [(x, 16.0) for x in np.arange(199, 0, -1)]])
    d = np.gradient(xy, axis=0)
    c = {"s": np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))], "xy": xy, "heading": np.arctan2(d[:, 1], d[:, 0])}
    sec = {k: np.full(len(xy), HALF) for k in ("half_left", "half_right")}
    p = fences.plan(c, sec, [shapely.box(-50, 4, 203, 12).union(shapely.box(-900, 4, -50, 200))], pasture)
    assert p.runs
    for r in p.runs:
        assert shapely.LineString(r.xy).distance(shapely.LineString(xy)) > HALF + fences.MIN_EDGE_M - 0.5


def test_a_boundary_well_onto_the_road_or_too_far_out_is_left_out():
    near = plan(lots=[shapely.box(-50, HALF - 2.5, 1050, 400)])
    assert not near.runs and near.stats["left_out_m"]["too_near"] > 900
    assert not plan(lots=[shapely.box(-50, HALF + 40, 1050, 400)]).runs


def test_house_blocks_and_a_road_without_its_own_reserve_get_none():
    blocks = [shapely.box(x, 10, x + 20, 50) for x in range(0, 1000, 20)]
    p = plan(lots=blocks)
    assert not p.runs and p.stats["left_out_m"]["small_parcel"] > 900
    assert not plan(lots=[shapely.box(-50, -400, 1050, 400)]).runs


def test_only_the_boundary_facing_the_road_is_fenced_not_the_ones_between_paddocks():
    # Two paddocks meeting at x = 500 (a hair apart, as digitised), and a strip between the road and a third.
    lots = [shapely.box(-50, 10, 500, 400), shapely.box(500.1, 10, 1050, 400), shapely.box(-50, -14, 1050, -10),
            shapely.box(-50, -400, 1050, -20)]
    p = plan(lots=lots)
    assert [r.side for r in p.runs] == ["L"]  # the strip is too small, and hides the paddock behind it
    assert np.ptp(p.runs[0].xy[:, 1]) < 0.01


def test_grass_among_houses_is_a_park_not_a_paddock():
    # Forty houses to the left of the first 300 m; a farm's six sheds at 900 m.
    x, y = np.meshgrid(np.arange(0.0, 300.0, 30.0), np.arange(150.0, 270.0, 30.0))
    sheds = np.column_stack([np.arange(880.0, 940.0, 10.0), np.full(6, 60.0)])
    p = plan(buildings=np.vstack([np.column_stack([x.ravel(), y.ravel()]), sheds]))
    ends = {side: [(r.s.min(), r.s.max()) for r in p.runs if r.side == side] for side in "LR"}
    assert len(ends["L"]) == 1 and 300 < ends["L"][0][0] < 550 and ends["L"][0][1] > 990
    assert p.stats["left_out_m"]["in_town"] > 300
    assert plan(buildings=np.empty((0, 2))).stats["fence_m"] == plan().stats["fence_m"]


def test_a_fence_breaks_at_a_driveway_and_at_blocked_stations():
    blocked = np.zeros(int(LENGTH) + 1, bool)
    blocked[600:700] = True
    p = plan(keep_out=shapely.box(198, 0, 204, 50), blocked=blocked)
    x = np.concatenate([r.xy[:, 0] for r in p.runs if r.side == "L"])
    assert not ((x >= 198) & (x <= 204)).any() and ((x > 190) & (x < 198)).any()
    assert not any(((r.xy[:, 0] > 602) & (r.xy[:, 0] < 698)).any() for r in p.runs)


def test_farmed_stations_say_where_parcels_are_worth_reading():
    c, sec = route()
    on = fences.farmed_stations(c, sec, lambda xy: np.where(xy[:, 0] < 400, grass.PASTURE, grass.FOREST).astype(object))
    assert on[:390].all() and not on[410:].any()


def test_the_fence_stands_on_the_ground_and_faces_out():
    b = fences.build(plan(), FRAME, flat())
    assert b.stats["built_m"] == pytest.approx(b.stats["fence_m"], rel=0.02)
    y = np.concatenate([m.positions[:, 1] for m in b.meshes])
    assert y.min() == pytest.approx(20 - fences.SINK_M) and y.max() == pytest.approx(20 + fences.TIMBER_TOP_M)
    for m in b.meshes:
        m.validate()
        assert m.renderable and not m.name[0].isdigit()  # nothing solid
        t = m.positions[m.triangles].astype(float)
        face = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        assert ((face * m.normals[m.triangles].mean(axis=1)).sum(axis=1) >= 0).all()
        assert np.abs(m.positions[:, 2]).min() > HALF + fences.MIN_EDGE_M
    assert all(np.diff(np.asarray(r["line"])[:, 0]).max() <= fences.TIMBER_EVERY * fences.POST_EVERY_M + 0.01
               for r in b.records)


def test_wires_follow_a_hollow_with_more_posts_and_a_cliff_breaks_the_fence():
    def hollow(e, n):
        return 20.0 - 3.0 * np.exp(-((np.asarray(e) - 300.0) / 6.0) ** 2)

    level, dipped = fences.build(plan(), FRAME, flat()), fences.build(plan(), FRAME, hollow)
    assert dipped.stats["posts"] > level.stats["posts"] and dipped.stats["broken_m"] == 0
    w = np.concatenate([m.positions for m in dipped.meshes if "WIRES" in m.name])
    over = w[:, 1] - hollow(w[:, 0] + FRAME.e0, 0)
    assert over.min() > 0.0 and over.max() < 1.6
    cliff = fences.build(plan(), FRAME, lambda e, n: np.where(np.asarray(e) < 500, 20.0, 40.0))
    assert cliff.stats["fences"] == 4 and cliff.stats["broken_m"] > 0


def test_no_ground_or_a_road_built_across_breaks_it():
    gap = fences.build(plan(), FRAME, lambda e, n: np.where(np.abs(np.asarray(e) - 500) < 20, np.nan, 20.0))
    crossed = fences.build(plan(), FRAME, flat(), lambda e, n: np.where(np.abs(np.asarray(e) - 502) < 2, 20.0, np.nan))
    assert gap.stats["fences"] == crossed.stats["fences"] == 4


def test_it_is_cheap_and_the_game_stops_drawing_it_far_off(tmp_path):
    b = fences.build(plan(), FRAME, flat())
    assert b.stats["vertices"] < 5000 * b.stats["built_m"] / 1000
    scene = Scene(FRAME, b.meshes, b.materials)
    scene.save(tmp_path)
    for m in Scene.load(tmp_path).meshes:
        assert m.lod_out_m == (fences.POSTS_LOD_M if "POSTS" in m.name else fences.WIRES_LOD_M)
        assert m.cast_shadows == ("POSTS" in m.name)
    m = b.meshes[0]
    path = tmp_path / "f.kn5"
    b.textures[fences.TEXTURE].save(tmp_path / "t.png")
    kn5.write(path, root="t", textures={"t.png": (tmp_path / "t.png").read_bytes()},
              materials=[kn5.Kn5Material("fence", textures={"txDiffuse": "t.png"})],
              meshes=[kn5.Kn5Mesh(m.name, 0, m.positions, m.normals, m.uvs, m.triangles, lod_out_m=m.lod_out_m)],
              dummies=[])
    node = next(n for n in kn5.read(path)["nodes"] if n["class"] == 2)
    assert tuple(node["lod"]) == (0.0, m.lod_out_m)
