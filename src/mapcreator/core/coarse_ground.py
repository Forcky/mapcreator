"""The ground beside a road on coarse heights, brought to the road.

A road profiled on a coarse DEM (30 m cells over much of South Australia, Western Australia and Queensland) is smoothed
over hundreds of metres of its length, because at that size the DEM's bumps are mostly its own error, not the road's
(`profile.mixed_profile`). So the road runs above or below the DEM it was read from, by up to 3.5 m on a road in the
Adelaide Hills (Dec 2026), and further the harder it's smoothed. Built on the DEM's own heights, the ground then stands
beside the road as a sheer bank, or a roundabout's island is a pit.

The DEM is as wrong beside the road as on it, by much the same: its error is smooth over a cell or more. So the ground
near the road is raised or lowered by what the road was, all of it out to FULL_M past the road's edge, fading to none
over FADE_PER_M times that (between FADE_MIN_M and FADE_MAX_M). Hills, side slopes and everything further off stay
the DEM's. On fine heights, where the DEM shows the road's own cutting, nothing changes.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from mapcreator import cpus

STEP_M = 5.0  # the road's offsets are read this far apart along it
MIN_M = 0.1  # a road this near its DEM everywhere needs nothing
EASE_M = 60.0  # along the road, over which the shift comes in where fine heights turn coarse
HALF_M = 3.5  # a carriageway's half width, where none is given
FULL_M = 6.0
FADE_PER_M, FADE_MIN_M, FADE_MAX_M = 15.0, 40.0, 150.0
NEIGHBOURS = 40  # stations a point's shift is weighed from, so that two legs of a hairpin blend between them
NEAR_M = 2.0
CHUNK = 100_000
ONE_THREAD = 300  # points: fewer are found sooner by one thread than several take to start


def to_road(dem, c):
    """`dem`, with its ground near a road on coarse heights brought to the road, or `dem` itself where there's nothing
    to do. `c`: the profile stage's centreline (`s`, `xy`, `z`, and the masks `fine`, `bridge`, `tunnel` and `under`).
    The DEM's corridor must be loaded."""
    offs = _offsets(dem, c)
    return dem if offs is None else GroundToRoad(dem, *offs)


def _offsets(dem, c):
    """(places along the road, how far it stands over the DEM there), or None."""
    if "fine" not in c or np.all(c["fine"]):
        return None
    s, xy, fine = np.asarray(c["s"], float), np.asarray(c["xy"], float), np.asarray(c["fine"], bool)
    off = np.asarray(c["z"], float) - np.asarray(dem.sample(xy[:, 0], xy[:, 1]), float)
    # Over a bridge's gully, through a tunnel's hill and under another road's embankment the DEM is right and the road
    # is meant to leave it: the shift runs on between their ends.
    known = np.isfinite(off)
    for name in ("bridge", "tunnel", "under"):
        if name in c:
            known &= ~np.asarray(c[name], bool)
    if known.sum() < 2:
        return None
    at = np.arange(s[0], s[-1] + STEP_M / 2, STEP_M)
    off = np.interp(at, s[known], off[known])
    # None on fine heights, easing in on the coarse side of where they end.
    if fine.any():
        near_fine = cKDTree(s[fine][:, None]).query(at[:, None])[0]
        off *= np.clip(near_fine / EASE_M, 0.0, 1.0)
    if np.abs(off).max() < MIN_M:
        return None
    return np.column_stack([np.interp(at, s, xy[:, k]) for k in (0, 1)]), off


class GroundToRoad:
    """A DEM whose `sample` meets the road (module notes). Everything else is the DEM's."""

    def __init__(self, dem, xy: np.ndarray, off: np.ndarray, half_m: float = HALF_M):
        self._dem, self._off, self._full = dem, off, half_m + FULL_M
        self._tree = cKDTree(xy)

    def __getattr__(self, name):
        return getattr(self._dem, name)

    def shift(self, x, y) -> np.ndarray:
        """How far the ground is raised at each point."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        p = np.column_stack([x.ravel(), y.ravel()])
        out = np.zeros(len(p))
        n = min(NEIGHBOURS, len(self._off))
        for a in range(0, len(p), CHUNK):
            d, k = self._tree.query(p[a:a + CHUNK], k=n, distance_upper_bound=self._full + FADE_MAX_M + n * STEP_M,
                                    workers=cpus.count() if len(p) > ONE_THREAD else 1)
            d, k = d.reshape(-1, n), k.reshape(-1, n)
            near = np.flatnonzero(d[:, 0] < self._full + FADE_MAX_M)
            d, k = d[near], k[near]
            w = np.where(np.isfinite(d), 1.0 / (d + NEAR_M) ** 3, 0.0)
            off = (w * np.append(self._off, 0.0)[k]).sum(axis=1) / w.sum(axis=1)
            fade = np.clip(np.abs(off) * FADE_PER_M, FADE_MIN_M, FADE_MAX_M)
            t = np.clip((d[:, 0] - self._full) / fade, 0.0, 1.0)
            out[a + near] = off * (1.0 - t * t * (3.0 - 2.0 * t))
        return out.reshape(x.shape)

    def sample(self, x, y):
        return self._dem.sample(x, y) + self.shift(x, y)
