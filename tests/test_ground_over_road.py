"""No ground lies over the route's own lanes (`validate.ground_over_road`)."""

import numpy as np

from mapcreator.core import validate


def slab(name: str, x: tuple[float, float], z: tuple[float, float], height: float) -> dict:
    """A level rectangle in 1 m squares, as a mesh node."""
    gx, gz = np.meshgrid(np.arange(x[0], x[1] + 0.5), np.arange(z[0], z[1] + 0.5), indexing="ij")
    pos = np.column_stack([gx.ravel(), np.full(gx.size, height), gz.ravel()]).astype(np.float32)
    at = np.arange(gx.size).reshape(gx.shape)
    a, b, c, d = at[:-1, :-1].ravel(), at[1:, :-1].ravel(), at[:-1, 1:].ravel(), at[1:, 1:].ravel()
    return {"class": 2, "name": name, "vertices": {"pos": pos},
            "indices": np.column_stack([a, c, b, b, c, d]).ravel().astype(np.uint16)}


ROAD = slab("1ROAD_001", (-3, 3), (0, 100), 10.0)


def over(*more: dict) -> np.ndarray:
    return validate.ground_over_road({"nodes": [ROAD, *more]})


def test_a_bank_over_the_lane_fails_the_track():
    found = over(slab("1GRASS_T001", (-10, 0), (40, 60), 12.0))
    assert len(found) and np.allclose(found[:, 2], 2.0)
    assert found[:, 0].max() < 0 and 40 < found[:, 1].min() and found[:, 1].max() < 60
    rep = validate.Report()
    validate.buried_checks(rep, "main", {"nodes": [ROAD, slab("1GRASS_T001", (-10, 0), (40, 60), 12.0)]})
    assert not rep.ok and "up to 2.0 m above it" in rep.failed[0]


def test_what_may_lie_over_or_beside_a_road_passes():
    assert not len(over())
    assert not len(over(slab("1GRASS_T001", (3, 20), (0, 100), 12.0)))  # a bank beside it
    assert not len(over(slab("1GRASS_T001", (-10, 10), (40, 60), 10.05)))  # a verge lapping it
    assert not len(over(slab("1GRASS_T001", (-10, 10), (40, 60), 9.0)))  # the ground under a bridge
    assert not len(over(slab("1GRASS_T001", (-10, 10), (40, 60), 16.0)))  # a hill over a tunnel
    assert not len(over(slab("GRASS_FAR", (-10, 10), (40, 60), 12.0)))  # not what a car stands on
    assert not len(over(slab("1ROAD_J001", (-10, 10), (40, 60), 10.4)))  # a side road's own checks see to it
    assert not len(validate.ground_over_road({"nodes": [slab("1GRASS_T001", (-10, 0), (40, 60), 12.0)]}))
