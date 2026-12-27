"""The ground beside a road on coarse heights meets the road (`core.coarse_ground`)."""

import numpy as np
import pytest

from mapcreator.core import coarse_ground, mesh
from mapcreator.core.scene import LocalFrame

LENGTH = 1200


class Dem:
    """A hillside falling 5% to the right of an eastbound road, with a false hump 5 m high across it at 600 m."""

    resolution_m = 30.0

    def sample(self, x, y):
        return 100.0 + 0.05 * np.asarray(y) + 5.0 * np.exp(-((np.asarray(x) - 600.0) / 50.0) ** 2)


def road(**masks):
    """The road as the profile smooths it: straight through the hump."""
    s = np.arange(0.0, LENGTH + 1)
    n = len(s)
    c = {"s": s, "xy": np.column_stack([s, np.zeros(n)]), "z": np.full(n, 100.0), "heading": np.zeros(n),
         "curvature": np.zeros(n), "fine": np.zeros(n, bool)}
    for name in ("bridge", "tunnel", "under"):
        c[name] = np.zeros(n, bool)
    return c | masks


def test_the_ground_meets_the_road_and_the_hill_stays_further_off():
    dem = Dem()
    ground = coarse_ground.to_road(dem, road())
    beside = lambda d, src: float(src.sample(np.array([600.0]), np.array([d]))[0])  # noqa: E731
    for d in (-6.0, 0.0, 6.0):  # the road, its verges and skirts: level with the road, on the hillside's own slope
        assert beside(d, dem) == pytest.approx(105.0 + 0.05 * d)
        assert beside(d, ground) == pytest.approx(100.0 + 0.05 * d, abs=0.25)
    full = coarse_ground.HALF_M + coarse_ground.FULL_M
    assert beside(200.0, ground) == beside(200.0, dem)
    # No step on the way out, nor a bank steeper than the hump itself gives over that distance.
    y = np.arange(0.0, 200.0, 0.5)
    shift = ground.shift(np.full(len(y), 600.0), y)
    assert (np.diff(shift) >= -1e-9).all() and np.abs(np.diff(shift) / 0.5).max() < 0.15
    assert shift[y < full] == pytest.approx(shift[0], abs=0.35)
    assert ground.resolution_m == 30.0  # everything else is the DEM's


def test_the_mesh_has_no_bank_beside_the_road():
    c, half = road(), np.full(LENGTH + 1, 3.5)
    slope = np.full(LENGTH + 1, -0.03)
    banks = {}
    for name, dem in (("dem", Dem()), ("ground", coarse_ground.to_road(Dem(), road()))):
        rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], half, half, slope, slope, dem.sample)
        meshes = mesh.terrain_meshes(rb, 120.0, dem.sample, LocalFrame(0.0, 0.0, 0.0), fold_skirt=True)
        v = np.concatenate([m.positions for m in meshes])
        near = (np.abs(v[:, 0] - 600.0) < 30.0) & (np.abs(v[:, 2]) < 20.0)
        banks[name] = float(v[near, 1].max())
    assert banks["dem"] > 104.5 and banks["ground"] < 101.8


def test_fine_heights_keep_their_ground():
    c = road(fine=np.ones(LENGTH + 1, bool))
    dem = Dem()
    assert coarse_ground.to_road(dem, c) is dem
    old = {k: v for k, v in c.items() if k != "fine"}  # a centreline from before the mask
    assert coarse_ground.to_road(dem, old) is dem
    # Where fine heights end, the shift eases in on the coarse side.
    c["fine"] = c["s"] < 560.0
    ground = coarse_ground.to_road(dem, c)
    x = np.arange(400.0, 800.0)
    shift = ground.shift(x, np.zeros(len(x)))
    assert np.abs(shift[x < 540.0]).max() < 0.05 and shift.min() < -2.0
    assert np.abs(np.diff(shift)).max() < 0.2


def test_the_ground_stays_under_a_bridge_over_a_tunnel_and_under_an_embankment():
    x = np.arange(500.0, 701.0)
    for name in ("bridge", "tunnel", "under"):
        mask = np.zeros(LENGTH + 1, bool)
        mask[450:751] = True  # the whole hump, which this time is really there
        ground = coarse_ground.to_road(Dem(), road(**{name: mask}))
        assert np.abs(ground.sample(x, np.zeros(len(x))) - Dem().sample(x, np.zeros(len(x)))).max() < 0.1


def test_two_legs_of_a_hairpin_blend():
    # The upper leg stands 3 m over its ground, the lower 3 m under it, 40 m apart.
    s = np.arange(0.0, 1001.0)
    xy = np.where(s[:, None] < 480, np.column_stack([s, np.zeros(len(s))]), np.column_stack([960.0 - s, np.full(len(s), 40.0)]))
    c = road() | {"s": s, "xy": xy, "z": np.where(s < 480, 103.0, 97.0), "fine": np.zeros(len(s), bool),
                  **{k: np.zeros(len(s), bool) for k in ("bridge", "tunnel", "under")}}

    class Flat:
        def sample(self, x, y):
            return np.full(np.shape(x), 100.0)

    ground = coarse_ground.to_road(Flat(), c)
    y = np.arange(0.0, 40.5, 0.5)
    h = ground.sample(np.full(len(y), 200.0), y)
    assert h[0] == pytest.approx(103.0, abs=0.1) and h[-1] == pytest.approx(97.0, abs=0.1)
    assert (np.diff(h) <= 1e-9).all() and np.abs(np.diff(h)).max() < 0.4
