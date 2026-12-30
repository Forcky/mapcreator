"""How a side road goes on to its opening, and the ground at one (`core/beamng/openings.py`, `pipeline.beamng_level._openings`)."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core.beamng import formats, ground, openings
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


def test_the_ground_is_under_an_opening_and_the_road_s_places_are_on_it(place):
    """The route's kerb lies across a road, up against the ridge."""
    level, land = place
    scene = Scene(None, [_sheet("1ROAD_000", "road", (-30, -20), 0), _sheet("KERB_0", "kerb", (-20, -17.5), 0.15)], {})
    road = {"name": "road_1_0", "material": "l_side_road", "drivability": 1.0, "position": [-27, 0, 0], "nodes": [[a, 0.0, 9.0, 6.0] for a in (-27, -18, 20)]}
    opened, away = beamng_level._openings(scene, [road], land)
    beamng_level._dug_out(level, land, opened.meshes, away)
    top = beamng_level.validate._Cover(beamng_level._corners(opened.meshes)[:, :, [0, 2, 1]]).top
    x, y = (a.ravel() for a in land.grid.points(slice(None)))
    over = top(np.column_stack([x, y])) - land.z.ravel()
    inside = np.isfinite(over) & shapely.contains_xy(shapely.buffer(away, -0.1), x, y)
    assert inside.sum() > 10 and over[inside].min() > 0.07
    out, = beamng_level._over_openings([road], opened, away)
    assert [n[2] for n in out["nodes"]] == [9.0, pytest.approx(0.1, abs=0.1), 9.0]  # only the one on it
