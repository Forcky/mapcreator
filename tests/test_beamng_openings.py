"""How a side road goes on to its opening, and the ground at one (`core/beamng/openings.py`, `pipeline.beamng_level._openings`)."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core.beamng import fair, formats, ground, openings, side_bridges
from mapcreator.core.scene import Mesh, Scene
from mapcreator.pipeline import beamng_level


def test_a_bank_beside_an_opening_does_not_lift_it():
    """An opening's skin was stretched between whatever's round it. Beside a bank a metre high in Sydney it leaned up that, and a car's left
    wheels hit a crease at the start of it."""
    way = shapely.box(-3, -10, 3, 20)  # a road 6 m wide along y, level across, that climbs 5 %
    shape = shapely.box(-4, 0, 4, 8)
    height = lambda xy: 0.05 * xy[:, 1] + np.where(xy[:, 0] < -3.5, 1.0, 0.0)
    leaning, level = (openings.skin(shape, height, lambda xy: 0 * xy[:, 0] - 1, goes_on)[0] for goes_on in (None, way))
    lies = [at[np.abs(at[:, 0]) < 2.5] for at in (leaning, level)]
    over = [np.abs(at[:, 2] - 0.05 * at[:, 1]) for at in lies]
    assert over[0].max() > 0.5 and over[1].max() < 0.12 and np.median(over[1]) < 0.05
    rim = level[shapely.distance(shape.exterior, shapely.points(level[:, :2])) < 1e-6]
    assert np.abs(rim[:, 2] - height(rim)).max() < 0.01  # and there's no gap at its edge
    kerb = lambda xy: 0.05 * xy[:, 1] + np.where(xy[:, 0] < -3.5, 0.15, 0.0)
    assert openings.skin(shape, kerb, kerb, way)[0][:, 2] == pytest.approx(openings.skin(shape, kerb, lambda xy: kerb(xy) - 1)[0][:, 2])


@pytest.fixture
def place(tmp_path):
    """Ground that's level but for a ridge 0.6 m high along y."""
    grid = ground.Grid(-32, -32, 1.0, 64)
    x, _ = grid.points(slice(None))
    stored, low, span = ground.stored(np.where((x > -17) & (x < -14), 0.6, 0.0).astype(np.float32))
    level = beamng_level.Level("x", tmp_path)
    beamng_level._put_terrain(level, stored, np.zeros((64, 64), np.uint8), ["grass"])
    z = stored.astype(np.float32) * (span / formats.HEIGHT_STEPS) + low
    return level, SimpleNamespace(grid=grid, z=z, top=z, over={}, ends=np.zeros(0, complex), block={"maxHeight": span, "position": [-32, -32, low]})


def _sheet(name: str, material: str, x: tuple[float, float], up: float, half: float = 20) -> Mesh:
    pos = np.array([[a, up, -b] for b in (-half, half) for a in x], float)
    return Mesh(name, material, pos, np.tile([0, 1.0, 0], (4, 1)), np.zeros((4, 2)), np.array([[0, 1, 2], [1, 3, 2]]))


def test_a_road_runs_on_to_its_opening_without_a_kink():
    """At a ramp to a freeway in Sydney it was 14 % down, then level within half a metre, and each of eight cars bottomed out there."""
    s = np.arange(0, 60, 0.5)
    z = np.tile(np.maximum(s - 30, 0)[:, None] * 0.14, (1, 6))
    fixed = np.repeat(s[:, None] >= 45, 6, axis=1)
    even = z + fair.evened(z, fixed, 0.5, 0.8)
    kink = lambda h: np.abs(h[6:] - 2 * h[3:-3] + h[:-6]).max() / 1.5  # a wheel's grade, 1.5 m on
    assert kink(z) == pytest.approx(0.14) and kink(even) < 0.045
    assert (even[fixed] == z[fixed]).all() and even[:2] == pytest.approx(z[:2], abs=1e-4) and np.ptp(even, axis=1).max() < 1e-4
    assert 0.1 < np.abs(even - z).max() <= fair.MOST_M
    z[60:64, 0] += 0.3  # what's only at one side of it goes too
    assert np.ptp((z + fair.evened(z, fixed, 0.5, 0.8))[60:64], axis=1).max() < 0.12
    assert not fair.evened(z[:4], fixed[:4], 0.5, 0.8).any()


def test_the_ground_goes_with_a_road_that_bends_less(place):
    """A road over the ridge on to the route, whose kerb lies across it, with a fence's post beside it on the ridge."""
    level, land = place
    post = Mesh("FENCE_0", "m", np.array([[-15.5, 0.6, 2], [-15.5, 1.8, 2], [-15.4, 0.6, 2]], float), np.tile([0, 0, 1.0], (3, 1)), np.zeros((3, 2)), np.array([[0, 1, 2]]))
    yard = _sheet("1ROAD_001", "road", (-16.5, -14.5), 0.6, 10)
    yard.positions[:, 2] -= 13.5  # something laid 3.5 m from the road's middle, as wide as the ridge
    scene = Scene(None, [_sheet("1ROAD_000", "road", (-30, -24), 0), _sheet("KERB_0", "kerb", (-24, -21), 0.15), yard, post], {})
    road = {"name": "road_1_0", "material": "l_side_road", "drivability": 1.0, "position": [-27, 0, 0], "nodes": [[a, 0.0, 0.0, 6.0] for a in (-27, -16, 20)]}
    opened, away, higher = beamng_level._openings(scene, [road], land)
    was, of = land.z.copy(), higher.of(land.grid)
    beamng_level._raised(level, land, of, [scene])
    down = land.z - was
    assert down == pytest.approx(of, abs=0.01) and down[32, 15:18].min() < -0.15 and np.abs(down).max() <= fair.MOST_M + 0.01
    assert not down[:, 45:].any() and not down[:26].any()  # further along the road, and further off than its bank
    assert (down[36:, 16:18] == 0).all() and down[34, 16] < -0.1  # under the road, not under what stays
    assert np.abs(np.diff(land.z[32], 2)).max() < np.abs(np.diff(was[32], 2)).max()
    stored, _, _ = formats.read_ter((level.root / beamng_level.TERRAIN).read_bytes())
    step = land.block["maxHeight"] / formats.HEIGHT_STEPS
    assert stored * step + land.block["position"][2] == pytest.approx(land.z, abs=step)  # what the game reads
    assert post.positions[0, 1] < 0.55 and post.positions[1, 1] == 1.8  # it stands on it still
    out, = beamng_level._over_openings([road], opened, away, higher.up)
    assert out["nodes"][1][2] < -0.1 and out["nodes"][2][2] == 0  # its places on the traffic's map too


def test_the_ground_is_under_a_side_road_s_deck(place):
    """It stood 0.8 m through the start of a bridge in Sydney, in its left lane."""
    level, land = place

    def dug(up: float) -> int:
        return beamng_level._dug_out(level, land, [_sheet("SIDE_BRIDGE_ROAD_SIDE_BRIDGE", "road_side_bridge", (-20, -10), up, 3)])
    assert not dug(0.75) and not dug(-2.0)  # over it all, and far under it, in a tunnel
    assert dug(0.2) == 14 and land.z[32, 16] == pytest.approx(0.2 - beamng_level.UNDER_ROAD_M, abs=0.01) and land.z[24, 16] == pytest.approx(0.6, abs=0.01)
    stored, _, _ = formats.read_ter((level.root / beamng_level.TERRAIN).read_bytes())
    step = land.block["maxHeight"] / formats.HEIGHT_STEPS
    assert stored * step + land.block["position"][2] == pytest.approx(land.z, abs=step)  # what the game reads
    assert not dug(0.2)


def test_the_ground_goes_down_less_where_a_car_comes_on_to_a_bridge(place):
    """As low at its start as further on, it was 6 to 9 cm down before most bridges in Auckland and Sydney, and up again."""
    level, land = place
    deck = side_bridges.Bridge(np.array([[-10.0, 0], [0, 0], [20, 0]]), np.full(3, 0.01), 7.0, np.zeros(3), [0], [], shapely.Polygon(), np.zeros(3))
    ends = side_bridges.across_ends([deck])
    assert ends.bounds == pytest.approx((-10, -side_bridges._wide(7) / 2, 20, side_bridges._wide(7) / 2))
    assert beamng_level._dug_out(level, land, [_sheet("SIDE_BRIDGE_ROAD_SIDE_BRIDGE", "road_side_bridge", (-10, 20), 0.01, 3)], ends=ends)
    z = 0.01 - land.z[32, 22:53]  # from its one end to the other
    whole = beamng_level.UNDER_ROAD_M
    assert z[1:-1].min() == pytest.approx(whole * beamng_level.AT_END, abs=0.002) and z[8:-8] == pytest.approx(whole, abs=0.002)
    assert np.abs(np.diff(z[1:-1])).max() < 0.02  # in a metre


def test_the_ground_is_level_across_a_bridge_s_end(place):
    """Dominion Road's bridge in Auckland ended askew to its bank: at its right side the ground was 0.6 m further down than its end."""
    level, land = place
    x, y = (a.reshape(land.z.shape) for a in land.grid.points(slice(None)))
    land.z[:] = np.where((x + 0.6 * y < -10) | (x > 24), 0.0, -1.2)  # to the bank's edge, which runs across at an angle
    was = land.z.copy()
    deck = side_bridges.Bridge(np.array([[-10.0, 0], [0, 0], [25, 0]]), np.zeros(3), 7.0, np.zeros(3), [0], [], shapely.Polygon(), np.zeros(3))
    road = np.column_stack([np.full(5, -10.5), np.linspace(-3, 3, 5)])
    assert land.grid.height(land.z, road).min() < -1
    way = lambda *line: side_bridges.Way(np.array(line, float), (), 3.0, False)  # noqa: E731
    ways, lower = [way((-60, 0), (-9, 0)), way((-10, 0), (25, 0))], way((-30, 4.5), (30, 4.5))
    # Another road goes by beside it, further down, and stays there.
    beamng_level._filled_at_ends(level, land, [dataclasses.replace(deck, ways=[1], onto=[0])], [*ways, lower])
    beside = np.abs(y - 4.5) < 1.6
    assert np.array_equal(land.z[beside], was[beside]) and (land.z > was + 0.5).any()
    land.z[:] = was
    assert beamng_level._filled_at_ends(level, land, [deck], ways) == (land.z > was + 0.005).sum() > 4
    assert land.grid.height(land.z, road).min() > -0.1
    far = np.abs(x + 11) > 3.5
    assert np.array_equal(land.z[far & (x < 20)], was[far & (x < 20)]) and np.array_equal(land.z[np.abs(y) > 5.5], was[np.abs(y) > 5.5])


def test_the_ground_is_under_an_opening_and_the_road_s_places_are_on_it(place):
    """The route's kerb lies across a road, up against the ridge."""
    level, land = place
    scene = Scene(None, [_sheet("1ROAD_000", "road", (-30, -20), 0), _sheet("KERB_0", "kerb", (-20, -17.5), 0.15)], {})
    road = {"name": "road_1_0", "material": "l_side_road", "drivability": 1.0, "position": [-27, 0, 0], "nodes": [[a, 0.0, 9.0, 6.0] for a in (-27, -18, 20)]}
    opened, away, _ = beamng_level._openings(scene, [road], land)
    beamng_level._dug_out(level, land, opened.meshes, away)
    top = beamng_level.validate._Cover(beamng_level._corners(opened.meshes)[:, :, [0, 2, 1]]).top
    x, y = (a.ravel() for a in land.grid.points(slice(None)))
    over = top(np.column_stack([x, y])) - land.z.ravel()
    inside = np.isfinite(over) & shapely.contains_xy(shapely.buffer(away, -0.1), x, y)
    assert inside.sum() > 10 and over[inside].min() > 0.07
    out, = beamng_level._over_openings([road], opened, away, lambda xy: 0 * xy[:, 0])
    assert [n[2] for n in out["nodes"]] == [9.0, pytest.approx(0.1, abs=0.1), 9.0]  # only the one on it
