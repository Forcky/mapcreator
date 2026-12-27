"""Surveys laid over one another without a step at their edges: `tas_list.elevation`'s seams, for any `TileMosaic`.

A survey's say fades in over `FEATHER_M` inside the edge of its usable area: nothing at the edge, all of it that far in,
along a smoothstep, so the profile's grade has no kink either. The weight at a point depends only on the data within
`FEATHER_M` of it, so every stage, whatever corridor it loads, samples the same heights there.
"""

from __future__ import annotations

import copy

import numpy as np
import shapely
from scipy import ndimage

FEATHER_M = 40.0  # a survey's weight rises from 0 to 1 over this far inside the edge of its usable area
EDGE_CELLS = 1.5  # ... starting this many cells in, so a point next to a hole in its data takes none of it


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def laid(z: np.ndarray, zs: list[np.ndarray], ws: list[np.ndarray]) -> np.ndarray:
    """The heights `z` with each survey's over them by its weight, the best first in the lists and so on top."""
    for zp, w in zip(reversed(zs), reversed(ws)):
        on = w > 0
        z = np.where(on, np.where(np.isfinite(z), w * np.nan_to_num(zp) + (1 - w) * z, zp), z)
    return z


class Feathered:
    """One survey's mosaic and its weights by block. `below` is where another source outranks it (region CRS)."""

    def __init__(self, mosaic, below: shapely.Geometry | None = None):
        self.mosaic = mosaic
        # In the mosaic's CRS: cell centres there are tested against it.
        self.below = None
        if below is not None and not below.is_empty:
            m = self.mosaic
            self.below = (below if m.to_raster is None else
                          shapely.transform(below, lambda c: np.column_stack(m.to_raster.transform(c[:, 0], c[:, 1]))))
            shapely.prepare(self.below)
        self.valid: dict[tuple[int, int], np.ndarray | bool] = {}
        self.weights: dict[tuple[int, int], np.ndarray] = {}
        self._view = copy.copy(self.mosaic)  # the same grid, sampling the weights' blocks
        self._view.blocks = self.weights
        self.box = self.mosaic.box()

    def _valid(self, key) -> np.ndarray | bool:
        """Where this block is usable: data, and not `below` (True/False if all/none)."""
        if key in self.valid:
            return self.valid[key]
        m = self.mosaic
        if not m.has_block(key):
            out = False
        else:
            data = m.blocks.get(key)
            if data is None:
                data = m.blocks[key] = m._read_block(key)
            ok = np.isfinite(data)
            if self.below is not None and ok.any():
                b = m.block
                x = m.x0 + (key[0] * b + np.arange(b) + 0.5) * m.res_x
                y = m.y0 + (key[1] * b + np.arange(b) + 0.5) * m.res_y
                if self.below.intersects(shapely.box(x[0], y[-1], x[-1], y[0])):
                    gx, gy = np.meshgrid(x, y)
                    ok &= ~shapely.contains_xy(self.below, gx, gy)
            out = True if ok.all() else False if not ok.any() else ok
        self.valid[key] = out
        return out

    def weigh(self, key) -> None:
        """This block's weights, from the usable cells in it and its eight neighbours (a block is wider than the
        feather, so nothing further away could change them)."""
        if key in self.weights:
            return
        b = self.mosaic.block
        centre = self._valid(key)
        if centre is False:
            self.weights[key] = np.broadcast_to(np.float32(0.0), (b, b))
            return
        around = [[self._valid((key[0] + i, key[1] + j)) for i in (-1, 0, 1)] for j in (-1, 0, 1)]
        if all(v is True for row in around for v in row):
            self.weights[key] = np.broadcast_to(np.float32(1.0), (b, b))
            return
        ok = np.block([[np.full((b, b), v) if isinstance(v, bool) else v for v in row] for row in around])
        m = self.mosaic
        d = ndimage.distance_transform_edt(ok, sampling=(abs(m.res_y), abs(m.res_x)))[b:2 * b, b:2 * b]
        self.weights[key] = _smoothstep((d - EDGE_CELLS * abs(m.res_x)) / FEATHER_M).astype(np.float32)

    def at(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Heights and weights at region-CRS points; weight 0 (and NaN height) off its data or its loaded blocks."""
        z = np.full(x.shape, np.nan)
        w = np.zeros(x.shape)
        x0, y0, x1, y1 = self.box
        inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        if inside.any():
            xi, yi = x[inside], y[inside]
            zi = self.mosaic.sample(xi, yi)
            wi = np.nan_to_num(self._view.sample(xi, yi), nan=0.0)
            z[inside] = zi
            w[inside] = np.where(np.isfinite(zi), np.clip(wi, 0.0, 1.0), 0.0)
        return z, w
