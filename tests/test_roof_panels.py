"""Solar panels on houses' roofs (`core.roof_panels`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import buildings, rain, roof_panels
from mapcreator.core.scene import LocalFrame

HIP = np.radians(23.0)


def hip_roof(poly, eave=3.0):
    return np.asarray(buildings.hips([poly], [HIP], [0.5])[0].faces) + [0.0, 0.0, eave]


def houses(n: int, seed: int = 1) -> list:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        long, wide = rng.uniform(13, 20), rng.uniform(8, 12)
        p = shapely.affinity.rotate(shapely.box(0, 0, long, wide), rng.uniform(0, 180))
        out.append(shapely.affinity.translate(p, *rng.uniform(0, 9000, 2)))
    return out


def build(polys, **kw):
    frame = LocalFrame(0.0, 0.0, 0.0)
    summary: dict = {}
    records = [buildings.Building(p, "house") for p in polys]
    meshes = buildings.building_meshes(records, lambda e, n: np.zeros(np.shape(e)), frame, np.random.default_rng(3),
                                       summary=summary, **kw)
    return {m.name: m for m in meshes}, summary


def test_arrays_are_whole_panels_flat_on_the_slope_and_clear_of_its_edges():
    for p in houses(40):
        tri = hip_roof(p)
        for corners, up, columns, rows in roof_panels.arrays(tri, roof_panels.draws(p)):
            assert columns * rows >= roof_panels.MIN_PANELS and rows <= roof_panels.MOST_ROWS
            across, down = corners[0] - corners[1], corners[2] - corners[1]
            assert np.linalg.norm(across) == pytest.approx(columns * roof_panels.PANEL_M[0], abs=1e-6)
            assert np.linalg.norm(down) == pytest.approx(rows * roof_panels.PANEL_M[1], abs=1e-6)
            assert across @ down == pytest.approx(0.0, abs=1e-6)
            assert down[2] < 0 and across[2] == pytest.approx(0.0, abs=1e-6)
            assert up[2] == pytest.approx(np.cos(HIP), abs=0.01) and abs(up @ across) < 1e-6 and abs(up @ down) < 1e-6
            on = [shapely.Polygon(t[:, :2]) for t in tri
                  if (n := np.cross(t[1] - t[0], t[2] - t[0])) @ up > 0.999 * np.linalg.norm(n)
                  or -n @ up > 0.999 * np.linalg.norm(n)]
            inside = shapely.union_all(on).buffer(0.01 - roof_panels.EDGE_M, join_style="mitre")
            assert inside.contains(shapely.Polygon(corners[:, :2]))


def test_a_house_has_its_panels_from_every_road_and_they_face_the_sun_as_the_mapped_ones_do():
    p = houses(1)[0]
    assert (roof_panels.draws(p) == roof_panels.draws(p)).all()
    ways, areas, counts = np.zeros(8), [], []
    for p in houses(400):
        made = roof_panels.arrays(hip_roof(p), roof_panels.draws(p))
        counts.append(len(made))
        areas.append(sum(shapely.Polygon(c[:, :2]).area for c, *_ in made))
        for _, up, *_ in made:
            ways[round(np.degrees(np.arctan2(up[0], up[1])) / 45) % 8] += 1
    ways /= ways.sum()
    assert ways[[0, 1, 7]].sum() > 0.5 > 0.25 > ways[[3, 4, 5]].sum()
    assert 14 < np.median(areas) < 26
    assert max(counts) <= 3 and np.mean(np.array(counts) == 1) > 0.35


def test_a_flat_a_steep_or_a_tiny_roof_has_none():
    drawn = np.full(27, 0.5)
    flat = np.array([[[0, 0, 3], [20, 0, 3], [20, 9, 3]], [[0, 0, 3], [20, 9, 3], [0, 9, 3]]], float)
    assert roof_panels.arrays(flat, drawn) == []
    for rise, size in ((12.0, 1.0), (3.0, 0.2)):
        slope = flat * size
        slope[:, :, 2] = slope[:, :, 1] * rise / 9.0
        assert roof_panels.arrays(slope, drawn) == []
    slope = flat.copy()
    slope[:, :, 2] = slope[:, :, 1] / 3
    assert len(roof_panels.arrays(slope, drawn)) == 1


def test_the_share_of_houses_is_the_states():
    assert roof_panels.share("qld") > roof_panels.share("vic") > roof_panels.share("tas") > 0
    assert roof_panels.share("") == 0.0
    polys = houses(300)
    _, summary = build(polys, solar=0.4)
    assert 0.32 < summary["solar_houses"] / len(polys) < 0.48
    assert summary["solar_arrays"] >= summary["solar_houses"]


def test_everything_else_is_as_it_was_without_them():
    polys = houses(30)
    without, none = build(polys)
    with_them, some = build(polys, solar=1.0)
    assert none["solar_houses"] == 0 and some["solar_houses"] > 20
    extra = with_them.keys() - without.keys()
    assert extra and all(n.startswith("BUILDING_SOLAR") for n in extra)
    assert all((with_them[n].positions == m.positions).all() for n, m in without.items())
    panels = [with_them[n] for n in extra]
    assert {m.material for m in panels} == {roof_panels.MATERIAL} and all(m.renderable for m in panels)
    assert sum(len(m.triangles) for m in panels) == 10 * some["solar_arrays"]


def test_sheds_flats_and_houses_far_from_the_road_have_none():
    line = np.column_stack([np.linspace(0, 100, 11), np.zeros(11)])
    near, far = shapely.box(20, 15, 36, 25), shapely.box(20, 400, 36, 410)
    assert build([near], solar=1.0, centre_xy=line)[1]["solar_houses"] == 1
    assert build([far], solar=1.0, centre_xy=line)[1]["solar_houses"] == 0
    b = buildings.Building(near, "shed")
    assert not buildings._may_have_solar(b, buildings.plan(b, np.random.default_rng(1)))
    b = buildings.Building(near, "house", coverage=0.5)
    assert not buildings._may_have_solar(b, buildings.plan(b, np.random.default_rng(1)))


def test_the_material_has_a_texture_a_look_and_a_place_in_the_rain():
    assert buildings.texture(roof_panels.MATERIAL).size == (128, 256)
    assert roof_panels.MATERIAL in buildings.MATERIAL_PROPS
    assert rain.kind(roof_panels.MATERIAL) == rain.SMOOTH
