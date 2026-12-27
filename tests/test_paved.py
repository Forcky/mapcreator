"""City centres' ground (`core.paved`): paved where roofs cover much of it, and the strips behind the kerbs with it."""

import numpy as np
import shapely

from mapcreator.core import grass, paved, validate
from mapcreator.core.scene import LocalFrame, Mesh

FRAME = LocalFrame(0.0, 0.0, 0.0)


def grid(x0, y0, across, every, size):
    """`across` x `across` square buildings of `size` metres, one every `every` metres."""
    return [shapely.box(x0 + i * every, y0 + j * every, x0 + i * every + size, y0 + j * every + size)
            for i in range(across) for j in range(across)]


# A city of 40 m blocks every 50 m (64% roofs), 500 m of it either side of a 60 m street that lies across the edge of two
# tiles (x = 1000), and to its north a suburb of 12 m houses every 25 m (23%).
CITY = grid(480, 100, 10, 50, 40) + grid(1030, 100, 10, 50, 40)
SUBURB = grid(750, 900, 20, 25, 12)


def test_the_ground_between_a_city_s_buildings_is_paved_its_streets_too_and_a_suburb_s_isn_t():
    at = paved.Roofs([*CITY, *SUBURB]).paved
    between = np.array([[775.0, 345.0], [1125.0, 345.0]])
    street = np.array([[x, 350.0] for x in range(972, 1029, 4)])
    assert at(between).all() and at(street).all()
    x, y = np.meshgrid(np.arange(760, 1240, 7.0), np.arange(910, 1390, 7.0))
    assert not at(np.column_stack([x.ravel(), y.ravel()])).any()
    assert not at(np.array([[1000.0, 780.0], [3000.0, 3000.0], [-5.0, -5.0]])).any()
    assert not paved.Roofs([]).paved(between).any()


def test_a_park_in_the_city_keeps_its_grass():
    park = shapely.box(700, 200, 850, 350)
    at = paved.Roofs([b for b in CITY if not b.intersects(park)]).paved
    assert not at(np.array([[775.0, 275.0]])).any()


def test_a_ground_map_s_materials_are_paved_there_and_its_farmland_isn_t():
    gmap = grass.GroundMap([(shapely.box(0, 0, 2000, 2000), grass.PASTURE)])
    points = np.array([[775.0, 345.0], [895.0, 1000.0]])
    assert gmap.materials(points, np.array([10.0, 10.0])).tolist() == ["terrain", "terrain"]
    gmap.paved = paved.Roofs([*CITY, *SUBURB]).paved
    assert gmap.materials(points, np.array([10.0, 10.0])).tolist() == ["terrain_paved", "terrain"]
    city = grass.BY_KEY[grass.PAVED]
    assert city.config is None and city.material in grass.PACK_MATERIALS  # no Grass FX
    assert validate.is_ground_mesh(f"1GRASS_T012{city.letter}")


def test_the_strips_behind_the_kerbs_are_paved_with_it_and_split_at_its_edge():
    x = np.arange(0.0, 401.0, 10.0)
    e, n = np.concatenate([x, x]), np.repeat([0.0, 3.0], len(x))
    i = np.arange(len(x) - 1)
    tri = np.concatenate([np.column_stack([i, i + 1, i + len(x)]), np.column_stack([i + 1, i + 1 + len(x), i + len(x)])])
    up = np.tile([0.0, 1.0, 0.0], (len(e), 1))
    strip = Mesh("1GRASS_K003", "terrain", FRAME.to_ac(e, n, 0 * e), up, np.column_stack([e, n]) / 8.0, tri)
    verge = Mesh("1GRASS_V003L", "grass", strip.positions, up, strip.uvs, tri)
    out = paved.strips([strip, verge], FRAME, lambda xy: xy[:, 0] > 250)
    assert [(m.name, m.material) for m in out] == [("1GRASS_K003", "terrain"), ("1GRASS_K003PV", "terrain_paved"),
                                                   ("1GRASS_V003L", "grass")]
    grassy, city, _ = out
    for m in out:
        m.validate()
    assert len(grassy.triangles) + len(city.triangles) == len(tri)
    assert grassy.positions[:, 0].max() == city.positions[:, 0].min() == 250
    np.testing.assert_allclose(city.uvs[:, 0] * 16.0, city.positions[:, 0], atol=1e-3)  # its own repeat
    assert paved.strips([strip], FRAME, lambda xy: xy[:, 0] < -1) == [strip]
