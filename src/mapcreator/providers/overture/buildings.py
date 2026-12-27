"""Building outlines traced by Microsoft's software from satellite pictures, as Overture Maps publishes them, for the
streets where OpenStreetMap has no houses.

**Why.** In 187 random tracks across Australia (December 2026), 28 of 80 km of residential street had no OpenStreetMap
building within 80 m. Such a suburb was built as open paddock, and without kerbs or street lights either, since those
go by the buildings around a road (`core.kerbs`).

**The dataset.** Overture's buildings theme (`BUCKET`, a release a month, GeoParquet) is OpenStreetMap's buildings, and
where it has none those of others, each with the `dataset` it came from. Only `DATASET`'s are taken. Esri's and
Google's, in the same files, are left out, and so are OpenStreetMap's own, which a build reads from its own index.

**Licence.** ODbL 1.0, OpenStreetMap's own: Overture's attribution page lists the buildings theme under it, and
Microsoft's outlines as "Licensed by Microsoft under the Open Database License" (read 27 Dec 2026).

**What an outline says.** Its shape on the ground, and nothing else: no kind, no storeys, and a height so seldom that
it isn't kept. Round 16 places in every state the median was 150 to 290 m2, a plain rectangle for half of them, and
0 to 0.5% of them stood on a mapped road; in Karratha, where the pictures lie a few metres off, 2 to 5% did.

**Where it comes from.** A build never fetches it: `scripts/mirror_building_outlines.py` cuts Australia out of a
release into one SQLite file, which the worker reads by box.

The file (`FORMAT_VERSION`): table `meta` (the format, and the source's release, licence and fetched date) and table
`tiles`, the outlines of each square of 0.01 degrees packed together (`pack`). An outline is in the square its middle is
in, so `read` takes the squares within `REACH_DEG` of the box as well.
"""

from __future__ import annotations

import math
import sqlite3
import zlib
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer

from mapcreator.core import reach
from mapcreator.core.buildings import Building
from mapcreator.providers.base import LONLAT_CRS, Attribution
from mapcreator.providers.building_outlines import NEAR_M

BUCKET = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/"
DATASET = "Microsoft ML Buildings"
SOURCE = "Microsoft's building outlines"
ATTRIBUTION = Attribution(
    dataset="Building outlines where OpenStreetMap has none (Microsoft's Global ML Building Footprints, traced by "
            "software from satellite pictures), via Overture Maps",
    holder="© Microsoft, Overture Maps Foundation",
    licence="ODbL 1.0",
    licence_url="https://opendatacommons.org/licenses/odbl/1-0/",
)

FORMAT_VERSION = 1
TILE_DEG = 0.01
UNIT_DEG = 1e-6  # what a corner is rounded to, 0.1 m
REACH_DEG = 0.01  # outlines are kept only where they reach no further than this from the square they're in
MAX_CORNERS = 1000


def pack(outlines: Iterable[np.ndarray], x: int, y: int) -> bytes:
    """The outlines of square (`x`, `y`), each its corners' longitudes and latitudes without the first again at the
    end: how many, how many corners each has, and the corners in UNIT_DEG from the square's south-west corner."""
    rings = [np.round((np.asarray(r) - (x * TILE_DEG, y * TILE_DEG)) / UNIT_DEG).astype("<i2") for r in outlines]
    counts = np.array([len(rings), *(len(r) for r in rings)], "<u2")
    return zlib.compress(counts.tobytes() + b"".join(r.tobytes() for r in rings), 9)


def unpack(data: bytes, x: int, y: int) -> list[np.ndarray]:
    raw = zlib.decompress(data)
    n = int(np.frombuffer(raw, "<u2", 1)[0])
    counts = np.frombuffer(raw, "<u2", n, 2)
    corners = np.frombuffer(raw, "<i2", offset=2 + 2 * n).reshape(-1, 2) * UNIT_DEG + (x * TILE_DEG, y * TILE_DEG)
    return np.split(corners, np.cumsum(counts)[:-1]) if n else []


def rings(polygons: Iterable) -> Iterator[tuple[tuple[int, int], np.ndarray]]:
    """Each polygon's square and outline, as `pack` takes them; courtyards are left out. A polygon too big to be one
    building is dropped."""
    for whole in polygons:
        for p in shapely.get_parts(whole):
            if p.geom_type != "Polygon" or p.is_empty:
                continue
            ring = np.asarray(p.exterior.coords)[:-1, :2]
            x0, y0, x1, y1 = p.bounds
            tile = (math.floor((x0 + x1) / 2 / TILE_DEG), math.floor((y0 + y1) / 2 / TILE_DEG))
            if 3 <= len(ring) <= MAX_CORNERS and x1 - x0 < REACH_DEG and y1 - y0 < REACH_DEG:
                yield tile, ring


def write_mirror(path: str | Path, tiles: Iterable[tuple[tuple[int, int], list[np.ndarray]]], meta: dict) -> int:
    """Write the file at `path` (a new one, moved into place when complete) from each square's outlines, and how many
    outlines it holds."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    count = 0
    try:
        con.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE tiles (x INTEGER, y INTEGER, outlines BLOB, PRIMARY KEY (x, y)) WITHOUT ROWID;
        """)
        con.executemany("INSERT INTO meta VALUES (?, ?)",
                        [(k, str(v)) for k, v in {**meta, "format_version": FORMAT_VERSION}.items()])
        for (x, y), outlines in tiles:
            con.execute("INSERT INTO tiles VALUES (?, ?, ?)", (x, y, pack(outlines, x, y)))
            count += len(outlines)
        con.commit()
    finally:
        con.close()
    tmp.replace(path)
    return count


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int) -> list[Building]:
    """The outlines touching `bbox` (in `epsg`), in `epsg`, and of a box round a road (`core.reach.Box`) those within
    `building_outlines.NEAR_M` of the road, as the states' own are read. The file is opened read-only and immutable."""
    x0, y0, x1, y1 = bbox
    edge = np.linspace(0.0, 1.0, 9)
    ex = np.concatenate([x0 + (x1 - x0) * edge] * 2 + [np.full(9, x0), np.full(9, x1)])
    ey = np.concatenate([np.full(9, y0), np.full(9, y1)] + [y0 + (y1 - y0) * edge] * 2)
    lon, lat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform(ex, ey)
    tx0, tx1 = (math.floor(v / TILE_DEG) for v in (lon.min() - REACH_DEG, lon.max() + REACH_DEG))
    ty0, ty1 = (math.floor(v / TILE_DEG) for v in (lat.min() - REACH_DEG, lat.max() + REACH_DEG))
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'format_version'").fetchone()
        if version is None or version[0] != str(FORMAT_VERSION):
            raise ValueError(f"building outlines {path}: format {version and version[0]} isn't {FORMAT_VERSION}; "
                             "build the file again")
        got = con.execute("SELECT x, y, outlines FROM tiles WHERE x BETWEEN ? AND ? AND y BETWEEN ? AND ? "
                          "ORDER BY x, y", (tx0, tx1, ty0, ty1)).fetchall()
    finally:
        con.close()
    found = [r for x, y, data in got for r in unpack(data, x, y)]
    if not found:
        return []
    corners = np.concatenate(found)
    x, y = Transformer.from_crs(LONLAT_CRS, epsg, always_xy=True).transform(corners[:, 0], corners[:, 1])
    ring = np.repeat(np.arange(len(found)), [len(r) for r in found])
    polys = shapely.polygons(shapely.linearrings(np.column_stack([x, y]), indices=ring))
    polys = polys[shapely.intersects(polys, shapely.box(*bbox)) & shapely.is_valid(polys)]
    if isinstance(bbox, reach.Box):
        shapely.prepare(bbox.line)
        polys = polys[shapely.dwithin(bbox.line, polys, NEAR_M)]
    return [Building(p, source=SOURCE) for p in polys]
