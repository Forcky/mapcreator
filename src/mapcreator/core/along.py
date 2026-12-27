"""How far along a line the nearest place on it is, for many points at once.

`shapely.line_locate_point` measures every point against every stretch of the line, so a few thousand points beside a 6 km
lap took seconds, over and over. Here each point asks a tree for its nearest stretch and is measured against that alone,
with the same arithmetic: the answers are the same to the last bit.
"""

from __future__ import annotations

import numpy as np
import shapely


class Along:
    def __init__(self, xy: np.ndarray):
        self.a, self.b = xy[:-1], xy[1:]
        self.way = self.b - self.a
        self.long = np.sqrt((self.way ** 2).sum(axis=1))
        self.start = np.concatenate([[0.0], np.cumsum(self.long)[:-1]])
        self.tree = shapely.STRtree(shapely.linestrings(np.stack([self.a, self.b], axis=1)))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Metres along the line for each of `points` (n, 2): the first place, of several as near."""
        asked, near = self.tree.query_nearest(shapely.points(points))
        k = np.full(len(points), len(self.a))
        np.minimum.at(k, asked, near)
        way, rel = self.way[k], points - self.a[k]
        share = (rel * way).sum(axis=1) / np.maximum((way ** 2).sum(axis=1), 1e-300)
        share = np.where((points == self.b[k]).all(axis=1), 1.0, share)
        return self.start[k] + np.clip(share, 0.0, 1.0) * self.long[k]
