"""Write `providers/britain/heights.py`'s table: whose laser survey, if anyone's, has each half kilometre of Britain.

    python scripts/make_british_cover.py ENGLAND.gpkg WALES.gpkg SCOTLAND.gpkg COASTLINE.geojsonseq

For development only; run again when Mapterhorn takes in new surveys (its attribution page says what it holds).

The first three are `coverage.gpkg` from Mapterhorn's own source archives (`ukengland`, `ukwales` and `ukscotland`: the area
each has heights for, on the National Grid). A tile with a gap in it is filled in from a 30 m model with nothing to say so,
which is what this table is for. The coastline is OpenStreetMap's, to tell the sea from a gap:

    osmium tags-filter great-britain.osm.pbf w/natural=coastline -o coast.osm.pbf
    osmium export coast.osm.pbf -f geojsonseq -o coast.geojsonseq

A cell of CELL_M is a nation's where at least half of its land is in the survey, by points STEP_M apart. A gap under
LAKE_KM2 with survey all round it is a lake, which a laser doesn't see, and counts as surveyed. The sea next to surveyed
land does too, so a coast road never falls off the edge.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import sys
import textwrap
import zlib
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from scipy.ndimage import binary_dilation, label

from mapcreator.providers.britain import grid, heights

CELL_M, STEP_M, COLS, ROWS = 500, 100, 1320, 2500  # to 660 km east and 1,250 km north
LAKE_KM2 = 5.0
MODULE = Path(heights.__file__)


def coverage(path: str) -> shapely.Geometry:
    """The one shape in a GeoPackage, whose header goes before its WKB."""
    with sqlite3.connect(path) as con:
        table, column = con.execute("SELECT table_name, column_name FROM gpkg_geometry_columns").fetchone()
        blob = con.execute(f'SELECT "{column}" FROM "{table}"').fetchone()[0]
    return shapely.from_wkb(blob[8 + (0, 32, 48, 48, 64)[(blob[3] >> 1) & 7]:])


def land(path: str) -> shapely.Geometry:
    """The islands inside a file of coastlines, on the National Grid. A line that runs off the file's edge closes nothing."""
    lines = []
    with open(path, encoding="utf-8") as f:
        for row in f:
            shape = shapely.from_geojson(row.strip("\x1e\n"))
            lines += shapely.get_parts(shape.boundary if shape.geom_type.endswith("Polygon") else shape).tolist()
    to_grid = Transformer.from_crs(4258, grid.HELMERT, always_xy=True)
    islands = shapely.get_parts(shapely.polygonize([shapely.line_merge(shapely.multilinestrings(lines))]))
    return shapely.transform(shapely.union_all(islands), lambda c: np.column_stack(to_grid.transform(c[:, 0], c[:, 1])))


def inside(shape: shapely.Geometry) -> np.ndarray:
    """(ROWS, COLS, points): which points of each cell are in a shape."""
    k = CELL_M // STEP_M
    xs, ys = (np.arange(n * k) * STEP_M + STEP_M / 2 for n in (COLS, ROWS))
    x0, y0, x1, y1 = shape.bounds
    cols, out = (xs > x0) & (xs < x1), np.zeros((len(ys), len(xs)), dtype=bool)
    shapely.prepare(shape)
    for r in np.flatnonzero((ys > y0) & (ys < y1)):
        out[r, cols] = shapely.contains_xy(shape, xs[cols], ys[r])
    return out.reshape(ROWS, k, COLS, k).transpose(0, 2, 1, 3).reshape(ROWS, COLS, k * k)


def main(argv: list[str]) -> int:
    dry = inside(land(argv[3]))
    n_land = dry.sum(axis=2)
    whose, best = np.zeros((ROWS, COLS), dtype=np.uint8), np.zeros((ROWS, COLS))
    for k, path in enumerate(argv[:3], start=1):
        got = inside(coverage(path))
        share = np.where(n_land > 0, (got & dry).sum(axis=2) / np.maximum(n_land, 1), 0.0)
        whose = np.where((share >= 0.5) & (share > best), k, whose).astype(np.uint8)
        best = np.maximum(best, share)
        print(f"{path}: {got.sum() * (STEP_M / 1000) ** 2:,.0f} km2")
    gaps, _ = label((whose == 0) & (n_land > 0))
    small = np.bincount(gaps.ravel()) * (CELL_M / 1000) ** 2 < LAKE_KM2
    small[0] = False
    sea = n_land == 0
    for hole in (small[gaps], sea):
        for k in (1, 2, 3):
            near = binary_dilation(whose == k, np.ones((3, 3), bool), iterations=3 if hole is not sea else 1)
            whose[near & hole & (whose == 0)] = k
    has = whose > 0
    print(f"land {(n_land > 0).sum() / 4:,.0f} km2, surveyed {(has & (n_land > 0)).sum() / 4:,.0f} km2")
    for k, name in enumerate(("England", "Wales", "Scotland"), start=1):
        print(f"  {name}: {((whose == k) & (n_land > 0)).sum() / 4:,.0f} km2")
    planes = np.packbits(np.stack([whose & 1, whose >> 1]), axis=2)
    text = base64.b85encode(zlib.compress(planes.tobytes(), 9)).decode()
    head = MODULE.read_text(encoding="utf-8").split("# -- the table")[0]
    lines = "\n".join(f'    "{line}"' for line in textwrap.wrap(text, 112))
    MODULE.write_text(f"{head}# -- the table (`scripts/make_british_cover.py`)\nCELL_M, COLS, ROWS = {CELL_M}, {COLS}, {ROWS}\n"
                      f"_TABLE = (\n{lines}\n)\n", encoding="utf-8")
    print(f"{len(text)} characters")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
