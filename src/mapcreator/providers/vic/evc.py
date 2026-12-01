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
    """The EVC at points in a region's CRS, read from a local COG for one corridor."""

    def __init__(self, source: str, region_epsg: int):
        self.source = source
        self.table = read_table(Path(source).with_suffix(".csv"))
        self._to_evc = Transformer.from_crs(region_epsg, EPSG, always_xy=True)
        self._blocks: dict[tuple[int, int], np.ndarray] | None = None

    def load_corridor(self, centre_xy: np.ndarray, reach_m: float) -> None:
        """Read the blocks within `reach_m` of the centreline."""
        ex, ny = self._to_evc.transform(*np.asarray(centre_xy, dtype=float).reshape(-1, 2).T)
        line = np.column_stack([ex, ny])
        corridor = (shapely.LineString(line) if len(line) > 1 else shapely.Point(line[0])).buffer(reach_m)
        self._blocks = {}
        with rasterio.open(self.source) as src:
            self._transform = src.transform
            w, s, e, n = corridor.bounds
            cols, rows = ~src.transform * (np.array([w, e]), np.array([s, n]))
            (c0, c1), (r1, r0) = np.floor(cols / BLOCK).astype(int), np.floor(rows / BLOCK).astype(int)
            for bi in range(max(r0, 0), r1 + 1):
                for bj in range(max(c0, 0), c1 + 1):
                    window = Window(bj * BLOCK, bi * BLOCK, BLOCK, BLOCK)
                    if shapely.box(*window_bounds(window, src.transform)).intersects(corridor):
                        self._blocks[bi, bj] = src.read(1, window=window, boundless=True, fill_value=NO_DATA)

    @property
    def blocks(self) -> dict[tuple[int, int], np.ndarray]:
        if self._blocks is None:
            raise RuntimeError("load_corridor first")
        return self._blocks

    def evcs(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The EVC number at each point; NO_DATA where there's no polygon, outside Victoria or the loaded blocks."""
        ex, ny = self._to_evc.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        col, row = ~self._transform * (ex, ny)
        col, row = np.floor(col).astype(np.int64), np.floor(row).astype(np.int64)
        bi, bj = row // BLOCK, col // BLOCK
        out = np.full(len(col), NO_DATA, dtype=np.int64)
        for key in set(zip(bi.tolist(), bj.tolist())):
            if key in self.blocks:
                mine = (bi == key[0]) & (bj == key[1])
                out[mine] = self.blocks[key][row[mine] - key[0] * BLOCK, col[mine] - key[1] * BLOCK]
        return out
