"""Write `providers/usgs.py`'s table: which 2.5 km squares of the lower 48 states have 1 m heights.

    python scripts/make_usa_cover.py OUTLINE.geojson

For development only; run again when Mapterhorn takes in new surveys. The outline is made from the surveys' own (`coverage.gpkg`
in each of Mapterhorn's `us1*` source archives): polygons in longitude and latitude, with a `class` of 1 for what's surveyed
and 0 for land and lakes that aren't. A square is surveyed where its middle is, and at sea where one beside it is, so a coast
road never falls off the edge.
"""

from __future__ import annotations

import base64
import json
import sys
import textwrap
import zlib
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from scipy.ndimage import binary_dilation

ALBERS, CELL_M = 5070, 2500  # `providers.usgs.ALBERS`
MODULE = Path(__file__).parents[1] / "src/mapcreator/providers/usgs.py"  # imported, it needs the table this makes
HEAD = "# -- the table (`scripts/make_usa_cover.py`)\n"


def main(argv: list[str]) -> int:
    to = Transformer.from_crs(4326, ALBERS, always_xy=True)
    found = json.loads(Path(argv[0]).read_text())["features"]
    has, hasnt = (shapely.union_all([shapely.make_valid(shapely.transform(
        shapely.from_geojson(json.dumps(f["geometry"])), lambda c: np.column_stack(to.transform(*c.T))))
        for f in found if f["properties"]["class"] == k]) for k in (1, 0))
    x0, y0, x1, y1 = shapely.union(has, hasnt).bounds
    x0, y0 = (int(v // CELL_M - 2) * CELL_M for v in (x0, y0))
    cols, rows = int((x1 - x0) // CELL_M) + 3, int((y1 - y0) // CELL_M) + 3
    x, y = np.meshgrid(x0 + (np.arange(cols) + 0.5) * CELL_M, y0 + (np.arange(rows) + 0.5) * CELL_M)
    shapely.prepare([has, hasnt])
    survey, gap = (shapely.contains_xy(shape, x, y) for shape in (has, hasnt))
    print(f"{survey.sum() / (survey | gap).sum():.1%} surveyed")
    survey |= binary_dilation(survey, np.ones((3, 3), bool), iterations=2) & ~gap
    text = base64.b85encode(zlib.compress(np.packbits(survey, axis=1).tobytes(), 9)).decode()
    lines = "\n".join(f'    "{line}"' for line in textwrap.wrap(text, 120, break_on_hyphens=False))
    head = MODULE.read_text(encoding="utf-8").split(HEAD)[0]
    MODULE.write_text(f"{head}{HEAD}CELL_M, X0, Y0, COLS, ROWS = {CELL_M}, {x0}, {y0}, {cols}, {rows}\n_TABLE = (\n{lines}\n)\n",
                      encoding="utf-8")
    print(f"{cols} by {rows}, {len(text)} characters")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
