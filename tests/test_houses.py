"""Another country's houses (`core.houses`): rows that share walls, houses built alike, their walls and chimneys."""

from dataclasses import replace

import numpy as np
import pytest
import shapely

from mapcreator.core import buildings as B
from mapcreator.core import facades, houses
from mapcreator.core.scene import LocalFrame

E0, N0 = 500_000.0, 5_900_000.0
FRAME = LocalFrame(E0, N0, 0.0)
STYLE = houses.Houses((("brick_orange", 0.6), ("stone_grey", 0.4)), (("slate", 0.5), ("tiles_plain", 0.5)), chimneys=1.0)


def ground(e, n):
    return np.full(np.shape(e), 10.0)


def home(x, y=50.0, w=5.0, d=9.0, **kw):
    return B.Building(shapely.box(E0 + x, N0 + y, E0 + x + w, N0 + y + d), kw.pop("kind", "unknown"), **kw)


def test_houses_that_share_a_wall_are_one_row():
    terrace = [home(5.0 * k, levels=2.0 if k == 2 else None) for k in range(6)]
    alone, corner = home(60), home(65.0, 59.0)  # which touch at a corner only
    got = houses.rows([alone, *terrace, corner])
    assert len(got) == 3 and got[0] is alone and got[2] is corner
    row = got[1]
    assert (row.homes, row.kind, row.levels) == (6, "house", 2.0) and row.poly.area == pytest.approx(6 * 45)
    assert len(row.poly.interiors) == 0


def test_a_row_round_a_corner_a_shop_and_a_measured_house_stay_as_they_are():
    corner = [home(5.0 * k) for k in range(4)] + [home(20.0, 50.0 + 9 * k, 5.0, 9.0) for k in range(5)]
    assert houses.rows(corner) == corner
    shop = [home(0), home(5, kind="commercial")]
    assert houses.rows(shop) == shop
    measured = [home(0), home(5, eave=5.0)]
    assert houses.rows(measured) == measured
    assert houses.rows([]) == [] and houses.rows([home(0)]) != []


def test_houses_near_each_other_are_mostly_of_one_look():
    at = [home(41.0 + 12 * (k % 7), 41.0 + 11 * (k // 7)).poly for k in range(49)]  # in one square of ALIKE_M
    assert len({tuple(int(v // houses.ALIKE_M) for v in p.centroid.coords[0]) for p in at}) == 1
    rng = np.random.default_rng(1)
    looks = [houses.pick(houses.alike(p, rng.random(2))[0], STYLE.walls) for p in at]
    most = max(looks.count("brick_orange"), looks.count("stone_grey"))
    assert 0.75 < most / len(looks) < 1.0
    far = {houses.pick(houses.alike(home(1000.0 * k).poly, rng.random(2))[0], STYLE.walls) for k in range(12)}
    assert far == {"brick_orange", "stone_grey"}
    assert [houses.pick(u, (("a", 1.0), ("b", 3.0))) for u in (0.0, 0.24, 0.26, 1.0)] == ["a", "a", "b", "b"]


def test_a_house_takes_the_country_s_walls_roof_and_storeys():
    two = 0
    for seed in range(60):
        p = B.plan(home(40.0 * seed, w=8.0, kind="house"), np.random.default_rng(seed), STYLE)
        assert p.wall in ("brick_orange", "stone_grey") and p.roof_material in ("slate", "tiles_plain")
        assert np.radians(35) <= p.pitch <= np.radians(45)
        two += p.storeys == 2
    assert 0.7 < two / 60 < 0.98
    plain = B.plan(home(0, w=8.0, kind="house"), np.random.default_rng(0))
    assert plain.wall not in houses.WALLS  # Australia's own


def test_some_countries_houses_have_flat_roofs_behind_a_parapet():
    style, plans = replace(STYLE, flat=0.5), []
    for seed in range(60):
        plans.append(B.plan(home(40.0 * seed, w=8.0, kind="house"), np.random.default_rng(seed), style))
    assert 0.3 < sum(p.roof == "flat" for p in plans) / 60 < 0.7
    assert {p.parapet for p in plans if p.roof == "flat"} == {B.PARAPET_M} and B.PARAPET_M > 0.3
    assert {p.parapet for p in plans if p.roof != "flat"} == {0.0}
    shed = B.plan(home(0, w=3.0, d=3.0, kind="shed", roof="flat"), np.random.default_rng(0), style)
    assert shed.parapet == 0.3


def _tops(meshes, material):
    return np.concatenate([m.positions[:, 1] for m in meshes if m.material == material])


def test_timber_stands_on_a_rendered_storey_and_a_shop_on_the_country_s_own_base():
    style = replace(STYLE, walls=(("timber_dark/harling", 1.0),), two_floors=1.0, base="base_render", offices=(("office_render", 1.0),))
    small, large = home(0, w=11.0, d=10.0, kind="house"), home(100, w=20.0, d=16.0, kind="house")
    slope = lambda e, n: 10.0 + (np.asarray(n, float) - N0 - 50) * 0.4  # noqa: E731

    def walls(b):
        return {m.material for m in B.building_meshes([b], slope, FRAME, np.random.default_rng(2), style=style)
                if m.name.startswith("BUILDING_WALL")}

    assert {"wall_timber_dark", "wall_harling"} <= walls(small)
    assert not any("timber" in w for w in walls(large))  # too large for a farmhouse
    shop = walls(home(0, w=14.0, d=14.0, kind="commercial", levels=3.0))
    assert "wall_base_render" in shop and "wall_base_brick" not in shop


def test_a_row_has_a_chimney_at_each_shared_wall_and_one_ridge():
    row, = houses.rows([home(5.0 * k, w=5.0, d=8.0) for k in range(5)])
    summary = {}
    meshes = B.building_meshes([row], ground, FRAME, np.random.default_rng(2), style=STYLE, summary=summary)
    pots = [m for m in meshes if m.material == f"roof_{houses.POTS}"]
    x = np.concatenate([m.positions[:, 0] for m in pots])
    middles = set(np.round(x / 5.0) * 5.0)
    assert {5.0, 10.0, 15.0, 20.0} < middles <= {0.0, 5.0, 10.0, 15.0, 20.0, 25.0}  # between the homes, and at an end
    roof = max(float(m.positions[:, 1].max()) for m in meshes if m.material.startswith("roof_") and m not in pots)
    assert max(float(m.positions[:, 1].max()) for m in pots) == pytest.approx(
        roof + houses.CHIMNEY_UP_M + houses.POT_UP_M, abs=0.05)
    bare = B.building_meshes([row], ground, FRAME, np.random.default_rng(2), style=replace(STYLE, chimneys=0.0))
    assert not any(m.material == f"roof_{houses.POTS}" for m in bare)


@pytest.mark.parametrize("look", houses.WALLS)
def test_every_wall_is_its_own_and_repeats(look):
    image = facades.wall(look, houses.BAY_M, houses.STOREY_M)
    plain = facades.wall(look, houses.BAY_M, houses.STOREY_M, window=False)
    a, b = np.asarray(image, float), np.asarray(plain, float)
    assert a.shape == b.shape == (facades.SIZE, facades.SIZE, 3)
    changed = np.abs(a - b).max(axis=2) > 30
    edge = 7 if look == "half_timbered" else 10  # a brace, which leans less beside a window, starts at the post there
    assert 0.05 < changed.mean() < 0.35 and not changed[:, :edge].any() and not changed[:, -edge:].any()
    assert np.abs(b[:, 0] - b[:, -1]).mean() <= np.abs(np.diff(b, axis=1)).mean(axis=(0, 2)).max() * 1.2  # a joint


@pytest.mark.parametrize("name", facades.ROOF_SLATES)
def test_slates_repeat_down_the_roof_and_across_it(name):
    a = np.asarray(facades.roof_slates(*facades.ROOF_SLATES[name]), float)
    colour = np.array(facades.ROOF_SLATES[name][0], float)
    assert np.abs(a.mean(axis=(0, 1)) - colour).max() < 0.2 * colour.max()
    assert facades.ROOF_SLATES[name][3] % 2 == 0  # courses, lapped half a slate
    rows = np.abs(np.diff(a.mean(axis=(1, 2))))
    assert abs(a[0].mean() - a[-1].mean()) <= rows.max() + 1
