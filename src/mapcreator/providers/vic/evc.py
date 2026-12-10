"""Victoria's Ecological Vegetation Classes (DEECA, CC BY 4.0): the EVC of each 10 m cell, from "Native Vegetation -
Modelled 2005 Ecological Vegetation Classes (with Bioregional Conservation Status)" (NV2005_EVCBCS).

The EVC map is 2.4 million polygons, mapped at 1:25,000 to 1:100,000 ("a landscape scale dataset, site
verification is required"). The layer DEECA serves leaves out "all non-vegetation classes ... (ie. Bare rock, sand,
non-native vegetation etc.)", so where there's no polygon the land is cleared, non-native or bare, and the other
sources decide (`core.landcover`). Each polygon names its EVC (`evc`, `x_evcname`), its EVC group (`x_groupname`)
and subgroup.

DEECA serves it from an open WFS and as a Vicmap DataShare order. A build never fetches it: mirror it once with
`scripts/mirror_evc.py`, which pages the WFS, burns the polygons into a 10 m grid of EVC numbers in VicGrid94
(EPSG:3111, the layer's own grid), writes it as a COG, and writes the EVC table as a CSV beside it with the same
name. Point `evc_source` at the COG. Only the corridor's blocks are read, as for NSW's SVTM.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.windows import Window
from rasterio.windows import bounds as window_bounds

from mapcreator.providers.base import Attribution

# The licence and custodian as the publisher's records state them: the layer's Metashare record ("Creative Commons
# Attribution 4.0 (CC-BY)"; Department of Energy, Environment and Climate Action; Version 1, 2019-05-24) and DataVic
# (METADATA: "Creative Commons Attribution 4.0 International").
ATTRIBUTION = Attribution(
    dataset='"Native Vegetation - Modelled 2005 Ecological Vegetation Classes (with Bioregional Conservation '
            'Status)" (NV2005_EVCBCS)',
    holder="© State of Victoria (Department of Energy, Environment and Climate Action)",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)
WFS = "https://opendata.maps.vic.gov.au/geoserver/wfs"
LAYER = "open-data-platform:nv2005_evcbcs"
METADATA = ("https://discover.data.vic.gov.au/dataset/native-vegetation-modelled-2005-ecological-vegetation-classes"
            "-with-bioregional-conservation-sta")
EPSG = 3111  # GDA94 / VicGrid94: the layer's own coordinates
CELL_M = 10.0
NO_DATA = 0  # no EVC polygon: cleared, non-native or bare ground, or outside Victoria
BLOCK = 512  # cells a side


@dataclass(frozen=True)
class Evc:
    name: str
    group: str
    subgroup: str


def read_table(path: str | Path) -> dict[int, Evc]:
    """EVC number -> its name, group and subgroup, from the mirror's CSV."""
    with open(path, encoding="utf-8", newline="") as f:
        return {int(r["evc"]): Evc(r["name"], r["group"], r["subgroup"]) for r in csv.DictReader(f)}


class Evcs:
    """The EVC at points in a region's CRS, read from a local COG for one corridor, in blocks with an optional margin
    (`halo_m`) for searches that look past a block's edge, as NSW's SVTM is read."""

    epsg = EPSG  # the grid's CRS

    def __init__(self, source: str, region_epsg: int):
        self.source, self._region_epsg = source, region_epsg
        self.table = read_table(Path(source).with_suffix(".csv"))
        self._to_evc = Transformer.from_crs(region_epsg, self.epsg, always_xy=True)
        self._blocks: dict[tuple[int, int], np.ndarray] | None = None
        self.halo = 0

    def load_corridor(self, centre_xy: np.ndarray, reach_m: float, halo_m: float = 0.0) -> None:
        """Read the blocks within `reach_m` of the centreline, each with `halo_m` more all round."""
        self._blocks = {}
        with rasterio.open(self.source) as src:
            self._transform, self.cell_m = src.transform, abs(src.res[0])
            self.halo = h = int(np.ceil(halo_m / self.cell_m))
            for bi, bj in self._corridor_blocks(centre_xy, reach_m):
                window = Window(bj * BLOCK - h, bi * BLOCK - h, BLOCK + 2 * h, BLOCK + 2 * h)
                self._blocks[bi, bj] = src.read(1, window=window, boundless=True, fill_value=NO_DATA)

    def _corridor_blocks(self, centre_xy: np.ndarray, reach_m: float) -> list[tuple[int, int]]:
        """The blocks within `reach_m` of the centreline (a point, for one), by block row and column."""
        ex, ny = self._to_evc.transform(*np.asarray(centre_xy, dtype=float).reshape(-1, 2).T)
        line = np.column_stack([ex, ny])
        corridor = (shapely.LineString(line) if len(line) > 1 else shapely.Point(line[0])).buffer(reach_m)
        w, s, e, n = corridor.bounds
        cols, rows = ~self._transform * (np.array([w, e]), np.array([s, n]))
        (c0, c1), (r1, r0) = np.floor(cols / BLOCK).astype(int), np.floor(rows / BLOCK).astype(int)
        out = []
        for bi in range(max(r0, 0), r1 + 1):
            for bj in range(max(c0, 0), c1 + 1):
                if shapely.box(*window_bounds(Window(bj * BLOCK, bi * BLOCK, BLOCK, BLOCK),
                                              self._transform)).intersects(corridor):
                    out.append((bi, bj))
        return out

    def subset(self, centre_xy: np.ndarray, reach_m: float, halo_m: float = 0.0) -> Evcs:
        """A reader over the blocks `load_corridor(centre_xy, reach_m, halo_m)` would read, cut from the blocks loaded
        (for a reach and halo at least as far), without reading again (`providers.corridor_memo`). Its blocks are
        views of the loaded ones."""
        h = int(np.ceil(halo_m / self.cell_m))
        if h > self.halo:
            raise ValueError("the halo reaches past the blocks loaded")
        blocks = {}
        for key in self._corridor_blocks(centre_xy, reach_m):
            if key not in self.blocks:
                raise ValueError("the corridor reaches past the blocks loaded")
            cut = self.halo - h
            blocks[key] = self.blocks[key][cut:cut + BLOCK + 2 * h, cut:cut + BLOCK + 2 * h]
        out = copy.copy(self)
        out._to_evc = Transformer.from_crs(self._region_epsg, self.epsg, always_xy=True)  # each caller its own
        out._blocks, out.halo = blocks, h
        return out

    @property
    def blocks(self) -> dict[tuple[int, int], np.ndarray]:
        """The loaded blocks (with their halo), by block row and column."""
        if self._blocks is None:
            raise RuntimeError("load_corridor first")
        return self._blocks

    def sample(self, grids: dict[tuple[int, int], np.ndarray], x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """`grids` (shaped like `blocks`) at each point; NO_DATA outside the loaded blocks."""
        ex, ny = self._to_evc.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        col, row = ~self._transform * (ex, ny)
        col, row = np.floor(col).astype(np.int64), np.floor(row).astype(np.int64)
        bi, bj = row // BLOCK, col // BLOCK
        out = np.full(len(col), NO_DATA, dtype=np.int64)
        for key in set(zip(bi.tolist(), bj.tolist())):
            if key in grids:
                mine = (bi == key[0]) & (bj == key[1])
                out[mine] = grids[key][row[mine] - key[0] * BLOCK + self.halo, col[mine] - key[1] * BLOCK + self.halo]
        return out

    def evcs(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The EVC number at each point; NO_DATA where there's no polygon, outside Victoria or the loaded blocks."""
        return self.sample(self.blocks, x, y)
