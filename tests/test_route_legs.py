"""How far the ground beside one leg of the route may reach towards another (`mesh._neighbour_limits`)."""

import numpy as np
import pytest

from mapcreator.core import mesh


@pytest.mark.parametrize("closed", [False, True])
def test_each_side_keeps_half_the_way_to_the_nearest_other_leg(monkeypatch, closed):
    monkeypatch.setattr(mesh, "LIMITS_AT_ONCE", 60)
    t = np.linspace(0.0, 2 * np.pi, 400)
    xy = np.column_stack([90.0 * np.sin(t), 16.0 * np.sin(2 * t) + 25.0 * np.cos(t)])  # legs that come near and cross
    xy = xy if closed else xy[:-40]
    way = np.gradient(xy, axis=0)
    left = np.column_stack([-way[:, 1], way[:, 0]]) / np.hypot(*way.T)[:, None]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    want = np.full((2, len(xy)), np.inf)
    for i in range(len(xy)):
        for j in range(len(xy)):
            d = float(np.hypot(*(xy[j] - xy[i])))
            along = abs(s[j] - s[i])
            along = min(along, s[-1] - along) if closed else along
            if 1e-6 < d <= 30.0 and along > mesh.OTHER_PART_RATIO * d:
                side = 0 if (xy[j] - xy[i]) @ left[i] > 0 else 1
                want[side, i] = min(want[side, i], d / 2)
    got = mesh._neighbour_limits(xy, left, 15.0, closed)
    assert np.array_equal(got, want) and np.isfinite(want).any(axis=1).all() and np.isinf(want).any()
