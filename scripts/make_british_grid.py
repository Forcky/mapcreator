"""Write `providers/britain/grid.py`'s table: how far PROJ's one shift puts the British National Grid from its place.

    python scripts/make_british_grid.py uk_os_OSTN15_NTv2_OSGBtoETRS.tif

The file is the Ordnance Survey's OSTN15 as the PROJ project passes it on (BSD-2-Clause, by its own TIFFTAG_COPYRIGHT and
PROJ-data's copyright_and_licenses.csv): https://github.com/OSGeo/PROJ-data/tree/master/uk_os . OSTN15 doesn't change, so
this is run again only to make the table finer.

For a point of the grid, OSTN15 gives its ETRS89 latitude and longitude, and PROJ's one shift takes those to grid
coordinates again: the table is the difference. Off OSTN15's own edges (the open sea) it takes the nearest value.
"""

from __future__ import annotations

import base64
import sys
import textwrap
import zlib
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt, map_coordinates

from mapcreator.providers.britain import grid

CELL_M, COLS, ROWS = 10_000, 67, 124  # to 660 km east and 1,230 km north
MODULE = Path(grid.__file__)
AIRY = "+proj=longlat +ellps=airy +no_defs"
PLANE = grid.HELMERT.replace("+towgs84=446.448,-125.157,542.06,0.1502,0.247,0.8421,-20.4894 ", "")


def differences(path: str, east: np.ndarray, north: np.ndarray) -> np.ndarray:
    """(2, n) metres: where PROJ's one shift puts points of the grid, less where they are."""
    lon, lat = Transformer.from_crs(PLANE, AIRY, always_xy=True).transform(east, north)
    with rasterio.open(path) as ds:
        lat_off, lon_off = ds.read([1, 2]).astype(float)
        col, row = ~ds.transform * (lon, lat)
        nodata = ds.nodata
    empty = (lat_off == 0) & (lon_off == 0) if nodata is None else lat_off == nodata
    nearest = distance_transform_edt(empty, return_distances=False, return_indices=True)
    at = [row - 0.5, col - 0.5]
    lat = lat + map_coordinates(lat_off[tuple(nearest)], at, order=1, mode="nearest") / 3600
    lon = lon + map_coordinates(lon_off[tuple(nearest)], at, order=1, mode="nearest") / 3600
    x, y = Transformer.from_crs(4258, grid.HELMERT, always_xy=True).transform(lon, lat)
    return np.array([x - east, y - north])


def main(argv: list[str]) -> int:
    north, east = np.mgrid[0:ROWS, 0:COLS] * CELL_M
    d = differences(argv[0], east.ravel().astype(float), north.ravel().astype(float)).reshape(2, ROWS, COLS)
    cm = np.round(d * 100).astype(np.int64)
    packed = zlib.compress(np.diff(cm, axis=2, prepend=0).astype("<i2").tobytes(), 9)
    text = base64.b85encode(packed).decode()
    head = MODULE.read_text(encoding="utf-8").split("# -- the table")[0]
    lines = "\n".join(f'    "{line}"' for line in textwrap.wrap(text, 112))
    MODULE.write_text(f"{head}# -- the table (`scripts/make_british_grid.py`)\nCELL_M, COLS, ROWS = {CELL_M}, {COLS}, {ROWS}\n"
                      f"_TABLE = (\n{lines}\n)\n", encoding="utf-8")
    grid._table.cache_clear()
    print(f"{len(text)} characters; off by {np.hypot(*d).max():.2f} m at most")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
