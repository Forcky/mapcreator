"""Retaining walls beside the road (`core.retaining_walls`) and the council's record of them."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import regions
from mapcreator.core import mesh
from mapcreator.core import retaining_walls as rw
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import section_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import retaining_walls as council

N = 101
S = np.arange(N, dtype=float)
XY = np.column_stack([S, np.zeros(N)])
FLAT, HALF = np.zeros(N), np.full(N, 3.0)


def bank(x, y):
    """Level to 6 m left of the road's middle, up 1 in 1 to 1.5 m, then level."""
    return np.clip(np.asarray(y, float) - 6.0, 0.0, 1.5)


def wall(y=7.0, x0=20.0, x1=60.0, height=2.0, look=rw.BLOCK):
    return rw.Wall(shapely.LineString([(x0, y), (x1, y)]), height, look)


def fitted(walls, dem=bank, keep_off=None):
    plain = mesh.build_ribbon(XY, FLAT, FLAT, FLAT, HALF, HALF, FLAT, FLAT, dem)
    rb = mesh.build_ribbon(XY, FLAT, FLAT, FLAT, HALF, HALF, FLAT, FLAT, dem)
    w = rw.Walls(rw.plan(S, XY, FLAT, HALF, HALF, walls), keep_off)
    w.fit(rb, XY, FLAT, dem)
    return plain, rb, w


def test_the_nearest_wall_along_the_road_is_planned_on_its_own_side():
    got = rw.plan(S, XY, FLAT, HALF, HALF, [wall(), wall(y=9.0), wall(y=-8.0, x0=70, x1=90, look=rw.ROCK)])
    assert [(p["side"], p["row0"], p["row1"], p["look"]) for p in got] == [("L", 20, 60, "block"), ("R", 70, 90, "rock")]
    assert got[0]["d_m"] == pytest.approx([7.0] * 41)


@pytest.mark.parametrize("line", [
    wall(y=13.0),  # past the ribbon's reach
    wall(x0=20, x1=22),  # too short
    rw.Wall(shapely.LineString([(30, 4), (30, 20)]), 2.0, rw.BLOCK),  # across the road's direction
])
def test_a_wall_too_far_too_short_or_across_isn_t_the_road_s(line):
    assert rw.plan(S, XY, FLAT, HALF, HALF, [line]) == []


def test_a_short_gap_in_a_wall_is_closed_and_a_long_one_isn_t():
    line = shapely.LineString([(10, 7), (30, 7), (30, 40), (31, 40), (31, 7), (50, 7),
                             (50, 40), (60, 40), (60, 7), (80, 7)])
    assert [(p["row0"], p["row1"]) for p in rw.plan(S, XY, FLAT, HALF, HALF, [rw.Wall(line, 1.0)])] == [(10, 49), (61, 80)]


def test_the_ground_stands_up_behind_the_wall_and_nowhere_else():
    plain, rb, w = fitted([wall()])
    edge = rb.left_cols.stop - 2
    walled = slice(20, 61)
    foot, top = rb.h[walled, edge - 1], rb.h[walled, edge - 2]
    assert np.allclose(rb.n[walled, edge - 1], 7.0) and np.allclose(rb.n[walled, edge - 2], 7.0 + rw.THICK_M)
    assert (foot < 0.2).all() and np.allclose(top, 1.5, atol=0.05)
    for name in ("e", "n", "h"):
        a, b = getattr(plain, name), getattr(rb, name)
        same = np.ones_like(a, bool)
        same[walled, edge - 2:edge] = False
        assert np.array_equal(a[same], b[same])


def test_the_top_is_no_higher_than_the_council_records():
    _, _, w = fitted([wall(height=0.8)])
    assert (w.built[0].top - w.built[0].foot).max() == pytest.approx(0.8)


def test_no_wall_where_the_ground_isn_t_above_the_road():
    for dem in (lambda x, y: np.zeros(np.shape(y)), lambda x, y: -bank(x, y), lambda x, y: np.full(np.shape(y), np.nan)):
        plain, rb, w = fitted([wall()], dem)
        assert w.built == [] and np.array_equal(plain.n, rb.n)


def test_no_wall_across_a_mouth():
    off = {"L": np.zeros(N, bool), "R": np.zeros(N, bool)}
    off["L"][35:42] = True
    _, _, w = fitted([wall()], keep_off=off)
    assert [(int(b.rows[0]), int(b.rows[-1])) for b in w.built] == [(20, 34), (42, 60)]


@pytest.mark.parametrize("y,dem", [(7.0, bank), (-7.0, lambda x, y: bank(x, -np.asarray(y, float)))])
def test_the_face_is_seen_from_the_road_and_its_collider_isn_t_seen(y, dem):
    _, _, w = fitted([wall(y=y)], dem)
    meshes, records = w.meshes(LocalFrame(0.0, 0.0, 0.0))
    seen = [m for m in meshes if m.name.startswith(rw.MESH_PREFIX)]
    solid = [m for m in meshes if m.name.startswith(rw.COLLIDER_PREFIX)]
    assert len(seen) == len(solid) == len(records) == 1
    assert seen[0].renderable and not solid[0].renderable and seen[0].material == "retaining_block"
    road_z = LocalFrame(0.0, 0.0, 0.0).to_ac(np.array([40.0]), np.array([0.0]), np.array([0.5]))[0]
    tri = seen[0].positions.astype(float)[seen[0].triangles]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face = np.abs(normal[:, 2]) > 10 * np.abs(normal[:, [0, 1]]).max(axis=1)  # AC's z is north to south
    assert face.any()
    to_road = np.sign(road_z[2] - tri[face][:, 0, 2])
    lit = seen[0].normals[seen[0].triangles[face]][..., 2]
    assert (np.sign(normal[face][:, 2]) == to_road).all() and (np.sign(lit).T == to_road).all()
    assert records[0]["tallest_m"] == pytest.approx(1.5, abs=0.1)


def test_a_side_road_s_mouth_takes_its_piece_of_the_wall():
    _, _, w = fitted([wall()])
    cut = {"L": np.zeros(N - 1, bool), "R": np.zeros(N - 1, bool)}
    cut["L"][30:40] = True
    _, records = w.meshes(LocalFrame(0.0, 0.0, 0.0), cut)
    assert [(r["row0"], r["row1"]) for r in records] == [(20, 29), (41, 60)]


def test_trees_keep_off_the_wall_and_the_ground_before_it():
    zone = rw.clear_zone(rw.plan(S, XY, FLAT, HALF, HALF, [wall()]), XY, FLAT)
    assert shapely.contains_xy(zone, [40, 40, 40, 80], [6.0, 7.8, 9.5, 6.0]).tolist() == [True, True, False, False]
    assert rw.clear_zone([], XY, FLAT).is_empty


# The council's record

X, Y = 540000.0, 6900000.0
BOX = (X - 5, Y - 5, X + 5, Y + 5)


def mirror(path, walls=True):
    line = shapely.LineString([(X, Y), (X + 10, Y)])
    kl.write_mirror(path, {}, {}, walls={council.GOLD_COAST_WALLS: [rw.Wall(line, 1.2, rw.ROCK)]} if walls else None)
    return SimpleNamespace(kerb_lines=str(path))


def test_the_gold_coast_s_walls_are_read_with_their_height_and_look(monkeypatch):
    rows = [("ROCK", 1.5), ("TIMBER SLEEPER", 40.0), ("SAND BAG", 1.0), (None, 1.0)]

    def get(url, params=None, **kw):
        assert "TERRESTRIAL" in params["where"]
        return SimpleNamespace(json=lambda: {"features": [
            {"attributes": {"RETAINING_WALL_MATERIAL": m, "MAXIMUM_HEIGHT": h}, "geometry": {"paths": [[[0, 0], [5, 0]]]}}
            for m, h in rows]})

    monkeypatch.setattr(kl, "_get", get)
    assert [(w.look, w.height_m) for w in council.gold_coast_walls()] == [(rw.ROCK, 1.5), (rw.SLEEPER, council.TALLEST_M)]


def test_the_region_reads_the_mirror_s_walls_once_and_credits_them(tmp_path):
    settings = mirror(tmp_path / "kerbs.sqlite")
    walls, credits = regions.australia(56).retaining_walls([BOX, BOX], settings)
    assert [(w.look, w.height_m, w.line.length) for w in walls] == [(rw.ROCK, 1.2, 10.0)]
    assert [a.holder for a in credits] == ["City of Gold Coast"] and credits[0].licence == "CC BY 3.0"
    far = (X, Y - 500000, X + 5, Y - 499990)
    assert regions.australia(56).retaining_walls([far], settings) == ([], [])
    assert regions.australia(55).retaining_walls is None


def test_no_mirror_or_one_from_before_the_walls_has_none(tmp_path):
    region = regions.australia(56)
    assert region.retaining_walls([BOX], SimpleNamespace(kerb_lines=None)) is None
    assert region.retaining_walls([BOX], mirror(tmp_path / "old.sqlite", walls=False)) is None


def stage(tmp_path, source):
    work = WorkDir(tmp_path)
    region = SimpleNamespace(epsg=28356, retaining_walls=source)
    c = {"s": S, "xy": XY, "heading": FLAT}
    return work, section_stage._retaining_walls(work, SimpleNamespace(), region, c, HALF, HALF)


def test_the_section_stage_writes_the_plan_and_its_credit(tmp_path):
    credit = council.ATTRIBUTIONS[council.GOLD_COAST_WALLS]
    work, summary = stage(tmp_path, lambda boxes, settings: ([wall()], [credit]))
    assert summary == {"source": "ok", "near": 1, "stretches": 1, "m": 40.0}
    assert [p["look"] for p in section_stage.retaining_walls(work)] == ["block"]
    assert [a["holder"] for a in work.read_json(section_stage.STAGE, section_stage.ATTRIBUTIONS)] == ["City of Gold Coast"]


def test_a_source_that_fails_leaves_the_banks_and_no_stale_plan(tmp_path, caplog):
    stage(tmp_path, lambda boxes, settings: ([wall()], []))

    def down(boxes, settings):
        raise OSError("down")

    with caplog.at_level(logging.WARNING):
        work, summary = stage(tmp_path, down)
    assert summary == {"source": "unavailable"} and "banks instead" in caplog.text
    assert section_stage.retaining_walls(work) == []


def test_launceston_s_walls_have_their_look_from_how_they_are_built(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from mapcreator import regions
    from mapcreator.core import retaining_walls as core
    from mapcreator.providers.councils import kerb_lines as kl
    from mapcreator.providers.councils import retaining_walls as rw

    x, y = 511000.0, 5411000.0
    kinds = [("PLROCGRT", "BLUESTON", "0.89999997", "Footpath"), (None, "Bluesto*", 1.5, "Verge"),
             ("PINCRIB", "CONCRETE", 2, "Road"), (None, "TIMBSTL", "1", None), ("MODBLOCK", "CONCRETE", None, "Road"),
             ("BOULDERS", "STONE", 1, "Erosion Control"), (None, "NOTRECOR", 1, "Road")]

    def get(url, params=None, **kw):
        return SimpleNamespace(json=lambda: {"features": [
            {"attributes": {"Constructiontype": built, "Material": made, "Height_m": h, "Class": what},
             "geometry": {"paths": [[[x + 20 * k, y], [x + 20 * k + 9, y]]]}}
            for k, (built, made, h, what) in enumerate(kinds)]})

    monkeypatch.setattr(kl, "_get", get)
    walls = rw.launceston_walls()
    assert [(w.look, round(w.height_m, 1)) for w in walls] == [
        (core.ROCK, 0.9), (core.ROCK, 1.5), (core.CONCRETE, 2.0), (core.SLEEPER, 1.0)]
    path, box = tmp_path / "kerbs.sqlite", (x - 5, y - 5, x + 25, y + 5)
    kl.write_mirror(path, {}, {}, walls={rw.LAUNCESTON_WALLS: walls})
    for source in (str(path), "live"):
        got, credits = regions.TASMANIA.retaining_walls([box, box], SimpleNamespace(
            kerb_lines=source, cache_dir=tmp_path, user_agent="test"))
        assert len(got) == (2 if source != "live" else 4) and [a.holder for a in credits] == ["City of Launceston"]
