"""Steep cuttings beside the road made solid (`core.banks`)."""

import numpy as np
import pytest

from mapcreator.core import banks
from mapcreator.core.scene import MAX_VERTICES, LocalFrame, Mesh

FRAME = LocalFrame(0.0, 0.0, 0.0)
S = np.arange(0.0, 901.0)
ROAD = FRAME.to_ac(S, np.zeros(len(S)), np.full(len(S), 10.0))
HALF = np.full(len(S), 3.0)


def strip(name, profile, x0=0.0, x1=900.0, step=10.0):
    """Ground along the road from x0 to x1, its cross-section `profile`: (metres left of the middle, height) each."""
    x = np.arange(x0, x1 + 0.1, step)
    y, h = np.array(profile, float).T
    e, n = np.repeat(x, len(y)), np.tile(y, len(x))
    pos = FRAME.to_ac(e, n, np.tile(h, len(x)))
    j = (np.arange(len(x) - 1)[:, None] * len(y) + np.arange(len(y) - 1)).ravel()
    tri = np.concatenate([np.column_stack([j, j + len(y), j + 1]), np.column_stack([j + 1, j + len(y), j + len(y) + 1])])
    p = pos[tri]
    down = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 1] < 0
    tri[down] = tri[down][:, [0, 2, 1]]
    return Mesh(name, "grass", pos.astype(np.float32), np.tile(np.float32([0, 1, 0]), (len(pos), 1)),
                np.zeros((len(pos), 2), np.float32), tri)


def solid(*meshes, on_road=lambda xz: np.zeros(len(xz), bool)):
    return banks.solid(meshes, ROAD, HALF, S, on_road)


def upright(walls):
    """The upright walls among `walls`, and the rest."""
    return [m for m in walls if m.name.startswith("1WALL_BANK_U")], [m for m in walls if "_U" not in m.name]


def corners(walls):
    return FRAME.from_ac(np.concatenate([m.positions for m in walls]).astype(float))


def facing(m):
    p = m.positions.astype(float)[m.triangles]
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


CUTTING = [(3.0, 10.0), (5.0, 9.9), (7.0, 17.9), (30.0, 18.0)]  # a verge, 4 up to 1 across, the hill's top


def test_a_steep_cutting_gets_an_unseen_wall_just_inside_its_face():
    walls, stats = solid(strip("1GRASS_T000", CUTTING))
    assert walls and all(m.name.startswith("1WALL_BANK_") and not m.renderable for m in walls)
    for m in walls:
        m.validate()
    assert len({m.name for m in walls}) == len(walls)
    walls = upright(walls)[1]
    assert len(walls) == 3  # grouped along the road
    assert stats["banks"] == 1 and stats["length_m"] == pytest.approx(180.0)  # a station beside each triangle
    _, n, h = corners(walls)
    foot = h < 10.0
    assert n[foot] == pytest.approx(5.0 + banks.INSET_M) and n[~foot] == pytest.approx(7.0 + banks.INSET_M)
    # Facing the road, as a wall must to stop a car from there, with no hole along it.
    area = 0.0
    for m in walls:
        out = facing(m)
        assert (out[:, 2] > 0).all()  # AC's z is south
        area += np.linalg.norm(out, axis=1).sum() / 2
    assert area == pytest.approx(900.0 * np.hypot(2.0, 8.0), rel=1e-3)


def test_an_upright_wall_stands_at_bumper_height_in_the_face():
    walls, stats = solid(strip("1GRASS_T000", CUTTING))
    walls = upright(walls)[0]
    assert stats["upright_m"] == pytest.approx(900.0, abs=0.1)
    e, n, h = corners(walls)
    assert (e.min(), e.max()) == pytest.approx((0.0, 900.0), abs=0.01)
    # The face climbs 4 up to 1 across from 9.9 m, 5 m out; the road is at 10 m.
    assert n == pytest.approx(5.0 + (0.1 + banks.BUMPER_M) / 4, abs=0.001)
    line = 10.0 + banks.BUMPER_M
    assert (h.min(), h.max()) == pytest.approx((line - banks.UPRIGHT_M, line + banks.UPRIGHT_M), abs=0.001)
    out = np.concatenate([facing(m) for m in walls])
    assert out[:, 1] == pytest.approx(0.0, abs=1e-3) and (out[:, 2] > 0).all()
    assert np.linalg.norm(out, axis=1).sum() / 2 == pytest.approx(900.0 * 2 * banks.UPRIGHT_M, rel=1e-3)


@pytest.mark.parametrize("rise,on", [(0.7, banks.ON_M), (0.3, 0.0)])  # 35 degrees, 17
def test_the_upright_wall_starts_before_the_steep_part_where_the_bank_would_be_climbed(rise, on):
    before = [(3.0, 10.0), (5.0, 9.9), (25.0, 9.9 + 20.0 * rise)]
    walls, _ = solid(strip("1GRASS_T000", before, x1=400.0, step=0.5), strip("1GRASS_T001", CUTTING, x0=400.0, step=0.5))
    up, face = upright(walls)
    assert corners(face)[0].min() == pytest.approx(400.0)
    # Measured from the steep part's nearest wall, across the corner too.
    e = corners(up)[0]
    assert e.min() == pytest.approx(400.0 - on, abs=0.8)


def test_the_upright_wall_takes_its_height_from_the_road_beside_it():
    """Where a hill's face lies between two legs of a road, 6 m apart in height, each corner of a wide triangle must
    not take its own leg's."""
    road = np.concatenate([FRAME.to_ac(S, np.zeros(len(S)), np.full(len(S), 10.0)),
                           FRAME.to_ac(S[::-1], np.full(len(S), 12.0), np.full(len(S), 16.0))])
    s = np.arange(float(len(road)))
    bank = strip("1GRASS_T000", [(3.0, 10.0), (4.0, 10.0), (7.5, 16.0), (9.0, 16.0)])
    walls, _ = banks.solid([bank], road, np.full(len(road), 3.0), s, lambda xz: np.zeros(len(xz), bool))
    _, n, h = corners(upright(walls)[0])
    assert n == pytest.approx(4.0 + banks.BUMPER_M * 3.5 / 6.0, abs=0.001) and h.max() < 11.5


@pytest.mark.parametrize("why,profile", [
    ("a car can stand on it", [(3.0, 10.0), (5.0, 9.9), (13.0, 17.9), (30.0, 18.0)]),
    ("a step, not a bank", [(3.0, 10.0), (5.0, 9.9), (5.2, 10.7), (30.0, 10.8)]),
    ("a drop below the road", [(3.0, 10.0), (5.0, 9.9), (7.0, 1.9), (30.0, 1.8)]),
    ("out of reach", [(3.0, 10.0), (28.0, 10.0), (30.0, 18.0), (40.0, 18.0)]),
])
def test_no_wall_where(why, profile):
    walls, stats = solid(strip("1GRASS_T000", profile))
    assert walls == [] and stats["banks"] == 0, why


def test_only_ground_is_made_solid_and_nothing_over_a_road():
    assert solid(strip("KERB_000", CUTTING), strip("1ROAD_J000", CUTTING))[0] == []
    # A side road cut through the bank from 400 to 420 m: no wall over any of it.
    def side_road(xz):
        return (xz[:, 0] > 400.0) & (xz[:, 0] < 420.0)

    walls, _ = solid(strip("1GRASS_T000", CUTTING), on_road=side_road)
    assert all(upright(walls))
    x = np.concatenate([m.positions[m.triangles][:, :, 0] for m in walls])
    assert not ((x.max(axis=1) > 400.0) & (x.min(axis=1) < 420.0)).any()
    assert (x.max(axis=1) == 400.0).any() and (x.min(axis=1) == 420.0).any()


def test_a_big_cutting_is_split_under_the_vertex_limit():
    rows = [(3.0, 10.0), (5.0, 9.9), *((5.0 + 0.02 * k, 9.9 + 0.08 * k) for k in range(1, 101))]
    walls, _ = solid(strip("1GRASS_T000", rows, x0=0.0, x1=390.0, step=0.5))
    assert len(walls) > 1 and len({m.name for m in walls}) == len(walls)
    assert all(len(m.positions) <= MAX_VERTICES for m in walls)


def test_a_road_with_no_ground_has_none():
    assert solid() == ([], {"banks": 0, "length_m": 0.0, "area_m2": 0.0, "upright_m": 0.0})
