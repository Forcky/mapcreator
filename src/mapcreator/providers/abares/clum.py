"""ABARES' Catchment Scale Land Use of Australia (CLUM), Update December 2023 version 2 (CC BY 4.0): what each
50 m cell is used for.

CLUM gives every 50 m cell of Australia one land use, coded in the Australian Land Use and Management
Classification version 8 (ALUM, three digits: 113 national park, 320-325 grazing modified pastures, 330-338 dryland
cropping, 541 urban residential), in GDA94 / Australian Albers (EPSG:3577).
Mapping dates run from 2008 to 2023 and scales from 1:5,000 to 1:250,000. It's what tells cropping from pasture
from towns on cleared land, which NVIS lumps together as "Cleared, non-native vegetation, buildings"
(`core.landcover`).

ABARES publishes it as a 158 MB zip (`clum_50m_2023_v2.zip`) holding a 300 MB tiled GeoTIFF of the codes (UInt16,
no data 65535) with its overviews and attribute table. A build never fetches it: mirror it once and point
`clum_source` at the file. `scripts/mirror_clum.py` downloads the zip, checks it and writes a COG; any GeoTIFF of
the same raster reads the same. Without the mirror the ground classes come from NVIS and WorldCover alone.
"""

from __future__ import annotations

import numpy as np
import rasterio
import rasterio.features
import shapely
from pyproj import Transformer
from rasterio.windows import from_bounds

from mapcreator.core import farm_rows
from mapcreator.providers.base import Attribution

# The publisher's own citation (CLUM_DescriptiveMetadata_December2023_v2.pdf): "This publication (and any material
# sourced from it) should be attributed as: ABARES 2024, Catchment Scale Land Use of Australia - Update December
# 2023 version 2, Australian Bureau of Agricultural and Resource Economics and Sciences, Canberra, June, CC BY 4.0,
# DOI: 10.25814/2w2p-ph98."
ATTRIBUTION = Attribution(
    dataset='"Catchment Scale Land Use of Australia - Update December 2023 version 2" (ABARES 2024, '
            "DOI: 10.25814/2w2p-ph98)",
    holder="© Commonwealth of Australia 2024 (Australian Bureau of Agricultural and Resource Economics and "
           "Sciences, Canberra)",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)
URL = "https://www.agriculture.gov.au/sites/default/files/documents/clum_50m_2023_v2.zip"
ZIP_BYTES = 158_077_503  # as published (Last-Modified 27 Jun 2024)
RASTER = "clum_50m_2023_v2/clum_50m_2023_v2.tif"  # inside the zip
EPSG = 3577
NO_DATA = 65535


class Clum:
    """The ALUM code at points in a region's CRS, read from a local copy for one corridor."""

    def __init__(self, source: str, region_epsg: int):
        self.source = source
        self._to_clum = Transformer.from_crs(region_epsg, EPSG, always_xy=True)
        self._cells = None

    def load_corridor(self, centre_xy: np.ndarray, reach_m: float) -> None:
        """Read the cells under the corridor's bounding box, plus one cell all round."""
        xy = np.asarray(centre_xy, dtype=float)
        x0, y0 = xy.min(axis=0) - reach_m
        x1, y1 = xy.max(axis=0) + reach_m
        w, s, e, n = self._to_clum.transform_bounds(x0, y0, x1, y1, densify_pts=21)
        with rasterio.open(self.source) as src:
            res = abs(src.res[0])
            window = from_bounds(w - res, s - res, e + res, n + res, src.transform).round_offsets().round_lengths()
            self._cells = src.read(1, window=window, boundless=True, fill_value=NO_DATA)
            self._transform = src.window_transform(window)

    def codes(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The ALUM v8 code at each point; NO_DATA outside the loaded cells or the map."""
        if self._cells is None:
            raise RuntimeError("load_corridor first")
        ex, ny = self._to_clum.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        col, row = ~self._transform * (ex, ny)
        col, row = np.floor(col).astype(np.int64), np.floor(row).astype(np.int64)
        h, w = self._cells.shape
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        out = np.full(len(col), NO_DATA, dtype=np.int64)
        out[inside] = self._cells[row[inside], col[inside]]
        return out

    def farms(self) -> list[farm_rows.Farm]:
        """The vineyards and orchards among the loaded cells, as paddocks in the region's CRS: the cells of one land use
        that touch, their stepped edge straightened to within a cell. Two paddocks side by side come as one."""
        if self._cells is None:
            raise RuntimeError("load_corridor first")
        cells = self._cells.astype(np.int32)
        kinds = {int(c): farm_rows.kind_of(int(c)) for c in np.unique(cells)}
        wanted = np.isin(cells, [c for c, k in kinds.items() if k in farm_rows.SPECS])
        out = []
        for geom, code in rasterio.features.shapes(cells, mask=wanted, transform=self._transform):
            poly = shapely.transform(shapely.geometry.shape(geom), self._to_region, interleaved=False)
            for part in shapely.get_parts(shapely.make_valid(shapely.simplify(poly, 50.0))):
                if part.geom_type == "Polygon" and part.area >= farm_rows.MIN_AREA_M2:
                    out.append(farm_rows.Farm(part, kinds[int(code)]))
        return out

    def _to_region(self, x, y):
        return self._to_clum.transform(x, y, direction="INVERSE")
