"""Makes `regions/survey_gaps.py` (`regions.borders.gaps`): where in a country its fine heights were never surveyed, from the
surveys' own outlines, as Mapterhorn keeps them (`coverage.gpkg` in `download.mapterhorn.com/sources/NAME.tar`).

    python scripts/make_survey_gaps.py NAME=OUTLINE.gpkg[,OUTLINE.gpkg...]:NEAR.geojson[@MOST]...

`NAME`: a country in `regions.border_lines`. `NEAR`: a rough map of its gaps, polygons with a `class` of 0: only what's within 700 m
of those counts, for a country's border here runs out to sea. A gap of under a square kilometre or 300 m across is left out, and
all but the MOST largest where that's given, for a country whose other gaps are water. A name already in the file is replaced,
and the others stay."""

from __future__ import annotations

import json
import sqlite3
import sys
import textwrap
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer

from mapcreator.regions import borders

NEAR_M, LEAST_M, LEAST_M2, ROUND_M, WITHIN_M, OUTLINE_M, SLIVER_M = 700.0, 150.0, 1e6, 150.0, 120.0, 20.0, 600.0
FILE = Path(borders.__file__).with_name("survey_gaps.py")
HEAD = '''"""Made by `scripts/make_survey_gaps.py`; `regions.borders.gaps` reads it. From the surveys' own outlines."""

GAPS = {
'''


def outline(path: str, crs: int) -> shapely.Geometry:
    """A GeoPackage's polygons as one, in `crs`."""
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        table, column, srs = db.execute("SELECT table_name, column_name, srs_id FROM gpkg_geometry_columns").fetchone()
        blobs = [b for b, in db.execute(f'SELECT "{column}" FROM "{table}"')]
    head = (0, 32, 48, 48, 64)  # the envelope's bytes, by the flags' second to fourth bits
    drawn = [shapely.from_wkb(b[8 + head[b[3] >> 1 & 7]:]) for b in blobs]
    whole = shapely.union_all([shapely.make_valid(shapely.simplify(g, OUTLINE_M, preserve_topology=False)) for g in drawn])
    return moved(whole, srs, crs)


def moved(g: shapely.Geometry, a: int, b: int) -> shapely.Geometry:
    to = Transformer.from_crs(a, b, always_xy=True)
    return shapely.make_valid(shapely.transform(g, lambda c: np.column_stack(to.transform(*c.T))))


def gaps(name: str, outlines: list[str], near: str) -> list[list[list[float]]]:
    land = borders.land(name)
    crs = 32600 + int((land.centroid.x + 180) // 6) + 1
    rough = [shapely.from_geojson(json.dumps(f["geometry"])) for f in json.loads(Path(near).read_text())["features"]
             if f["properties"]["class"] == 0]
    wide = moved(shapely.union_all(rough), 4326, crs).buffer(-SLIVER_M).buffer(SLIVER_M)  # not a coast drawn a little out of place
    there = moved(land, 4326, crs).intersection(wide.buffer(NEAR_M))
    missing = there.difference(shapely.union_all([outline(p, crs) for p in outlines])).buffer(-LEAST_M).buffer(LEAST_M)
    kept = [p for p in shapely.get_parts(missing) if p.area >= LEAST_M2]
    kept = shapely.union_all([shapely.Polygon(p.exterior).buffer(ROUND_M) for p in kept]).simplify(WITHIN_M)
    back = moved(kept, crs, 4326)
    largest = sorted(shapely.get_parts(back), key=lambda p: -p.area)
    return [np.array(p.exterior.coords)[:-1].round(4).tolist() for p in largest]


def written(found: dict[str, tuple[str, ...]]) -> str:
    fill = lambda text: textwrap.fill("".join(text.split()), 124, break_on_hyphens=False)  # noqa: E731
    return HEAD + "".join(f'    "{name}": (' + "".join(f'"""\n{fill(p)}\n""", ' for p in pieces) + "),\n"
                          for name, pieces in found.items()) + "}\n"


def main(args: list[str]) -> None:
    try:
        from mapcreator.regions.survey_gaps import GAPS as found
    except ModuleNotFoundError:
        found = {}
    for arg in args:
        name, source = arg.split("=", 1)
        outlines, near = source.rsplit(":", 1)
        near, _, most = near.partition("@")
        pieces = gaps(name, outlines.split(","), near)[:int(most) if most else None]
        found[name] = tuple(borders.packed(p) for p in pieces)
        print(name, len(pieces), "gaps,", sum(map(len, pieces)), "points")
    FILE.write_text(written(found), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
