"""New Zealand's trees one by one: LINZ's national 1 m surface model less its 1 m ground model (both CC BY 4.0).

Both come from the same surveys, so the difference is how high the first thing a laser met stands above the ground:
crowns, and roofs, poles and wires, which aren't trees. The stage that places trees keeps them off buildings and roads;
the middle one of each cell and its eight neighbours (`_fetch`) drops what's a cell or two wide, as a wire or a pole is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from mapcreator.providers.base import Attribution
from mapcreator.providers.linz import heights
from mapcreator.providers.linz.sheets import Mosaic
from mapcreator.providers.tas_list.canopy import Crowns

ATTRIBUTION = Attribution(dataset="New Zealand LiDAR 1m DSM", holder=heights.ATTRIBUTION.holder, **heights.LICENCE)
DSM_1M = "new-zealand/new-zealand/dsm_1m/2193"
TALLEST_M = 75.0  # the tallest tree in New Zealand is 81 m; higher than this is a bird, a cloud or a crane


class Canopy(Crowns, Mosaic):
    window_px = 8  # 8 m, as Tasmania's: one crown peak a window
    # Half as high as Tasmania's: hills cleared for farming have grown back as mānuka, kānuka and gorse. Beside the Remutaka
    # Hill's road 57% of the ground is under growth of 0.5 to 4 m, and 28% under anything taller (28 Dec 2026).
    min_tree_m = 2.0
    attributions = (ATTRIBUTION, heights.ATTRIBUTION)

    def __init__(self, cache_dir: Path, *, ground: heights.Lidar1m | None = None, **kw):
        self.ground = ground or heights.Lidar1m(cache_dir)
        super().__init__(DSM_1M, 1.0, cache_dir, block=500, **kw)

    def _fetch(self, key: tuple[int, int]) -> np.ndarray:
        """A block of heights above the ground, no data where either model has none."""
        top = super()._fetch(key)
        if not np.isfinite(top).any():
            return top
        above = top - self.ground._read_block(key)
        known = np.isfinite(above)
        smooth = median_filter(np.where(known, above, 0.0), size=3)
        return np.where(known & (smooth < TALLEST_M), smooth, np.where(known, 0.0, np.nan)).astype(np.float32)

    def known(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether the models have a height at points: without one there's no telling whether a tree stands there."""
        return np.isfinite(self.sample(x, y))
