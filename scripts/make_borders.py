"""Makes `regions/border_lines.py` (`regions.borders`): countries' outer borders from OpenStreetMap, simplified.

    python scripts/make_borders.py NAME=FILE:CODE[+CODE][^NORTH][@LON,LAT,LON,LAT...]...

`FILE`: an extract that holds the whole border; `CODE`: the ISO code of a country in it, or of a state, as DE-BY, whose border
is kept to 400 m, not 120, and north of `NORTH` degrees to 5 km, where there's little but a ragged coast. A name already in the file is replaced, and the others stay. After the `@`, points out at sea: where most of a border is, and outside the extract, its line on
land is closed through them, from its last point round to its first. Needs osmium's Python package (`pip install -e ".[osm]"`)."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np
import osmium
import shapely
from pyproj import Transformer

from mapcreator.regions import borders
from mapcreator.regions.border_lines import LINES

WITHIN_M, STATE_WITHIN_M, FAR_WITHIN_M = 120.0, 400.0, 5000.0
FILE = Path(borders.__file__).with_name("border_lines.py")
HEAD = '''"""Made by `scripts/make_borders.py`; `regions.borders` reads it. © OpenStreetMap contributors, ODbL 1.0."""

LINES = {
'''


def rings(path: str, codes: list[str], sea: list[tuple[float, float]] = ()) -> list[shapely.Polygon]:
    """The largest piece of each country's land, without the holes other countries have in it. `sea`: the points its line on
    land is closed through."""
    ways: dict[str, list[int]] = {}
    for o in osmium.FileProcessor(path, osmium.osm.RELATION).with_filter(
            osmium.filter.TagFilter(("admin_level", "2"), ("admin_level", "4"))):
        code = o.tags.get("ISO3166-1:alpha2", o.tags.get("ISO3166-1", o.tags.get("ISO3166-2")))
        if o.tags.get("boundary") == "administrative" and code in codes:
            ways[code] = [m.ref for m in o.members if m.type == "w" and m.role in ("outer", "")]
    want = {w for refs in ways.values() for w in refs}
    nodes = {o.id: [n.ref for n in o.nodes] for o in
             osmium.FileProcessor(path, osmium.osm.WAY).with_filter(osmium.filter.IdFilter(want)) if o.id in want}
    need = {n for refs in nodes.values() for n in refs}
    at = {o.id: (o.location.lon, o.location.lat) for o in
          osmium.FileProcessor(path, osmium.osm.NODE).with_filter(osmium.filter.IdFilter(need)) if o.id in need}
    out = []
    for code in codes:
        drawn = [[at[n] for n in nodes[w] if n in at] for w in ways[code] if w in nodes]
        lines = [shapely.LineString(points) for points in drawn if len(points) > 1]
        areas = list(shapely.get_parts(shapely.polygonize(lines)))
        # A border out at sea may lie outside the extract: what's left is closed straight across.
        whole = max(shapely.get_parts(shapely.line_merge(shapely.union_all(lines))), key=lambda g: g.length)
        ends = np.array(whole.coords)[[0, -1]]
        round_by = sea if not len(sea) or np.hypot(*(ends[1] - sea[0])) < np.hypot(*(ends[0] - sea[0])) else sea[::-1]
        areas.append(shapely.Polygon([*whole.coords, *round_by]).buffer(0))
        out.append(shapely.Polygon(max(areas, key=lambda a: a.area).exterior))
    return out


def simplified(land: list[shapely.Polygon], within_m: float = WITHIN_M) -> list[list[float]]:
    zone = 32600 + int((shapely.union_all(land).centroid.x + 180) // 6) + 1
    to, back = (Transformer.from_crs(a, b, always_xy=True) for a, b in ((4326, zone), (zone, 4326)))
    metres = shapely.union_all([shapely.transform(p, lambda c: np.column_stack(to.transform(*c.T))) for p in land])
    whole = shapely.Polygon(max(shapely.get_parts(metres), key=lambda p: p.area).exterior)
    line = np.array(shapely.simplify(whole, within_m).exterior.coords)[:-1]
    out = np.column_stack(back.transform(*line.T)).round(4)
    if not shapely.Polygon(out).is_valid:  # rounded, a narrow place can cross itself
        pieces = shapely.get_parts(shapely.Polygon(out).buffer(0))
        out = np.array(max(pieces, key=lambda p: p.area).exterior.coords)[:-1].round(4)
    if not shapely.Polygon(out).is_valid:
        raise ValueError("the simplified border crosses itself")
    return out.tolist()


def written(lines: dict[str, str]) -> str:
    return HEAD + "".join(f'    "{name}": """\n{textwrap.fill("".join(text.split()), 124, break_on_hyphens=False)}\n""",\n'
                          for name, text in lines.items()) + "}\n"


def main(args: list[str]) -> None:
    found = dict(LINES)
    for arg in args:
        name, source = arg.split("=", 1)
        path, codes = source.rsplit(":", 1)
        codes, _, sea = codes.partition("@")
        sea = [tuple(p) for p in np.array(sea.split(","), float).reshape(-1, 2).tolist()] if sea else []
        codes, _, north = codes.partition("^")
        codes = codes.split("+")
        land = rings(path, codes, sea)
        points = simplified(land, STATE_WITHIN_M if "-" in codes[0] else WITHIN_M)
        if north:
            south = shapely.box(-180.0, -90.0, 180.0, float(north))
            roughly = shapely.Polygon(simplified(land, FAR_WITHIN_M)).difference(south)
            whole = shapely.union_all([shapely.Polygon(points).intersection(south), roughly])
            points = np.array(max(shapely.get_parts(whole), key=lambda p: p.area).exterior.coords)[:-1].round(4).tolist()
        found[name] = borders.packed(points)
        print(name, len(points), "points")
    FILE.write_text(written(found), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
