"""A road authority's signs, whichever state records them: the local mirror a build reads them from (`write_mirror`,
`read`). Each state's provider fetches its own (Victoria's `providers.vic.speed_signs`); `core.posted_signs` says
what a record holds and stands them along the route.

The mirror (`FORMAT_VERSION`): table `meta` (format version, the CRS its points are in), table `sources` (name, url,
licence, fetched, modified, features), table `signs` and an R*Tree `signs_rtree` on the points. `read` takes a box in
the route's CRS and gives the signs in it. A refresh writes a new file and moves it into place, so no build reads a
half-written one.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from pathlib import Path

from mapcreator.core.posted_signs import Sign

FORMAT_VERSION = 1


def write_mirror(path: str | Path, signs: Iterable[Sign], meta: dict, *, epsg: int, source: str) -> int:
    """Write the mirror at `path` (a new file, moved into place when complete): `signs`, their points in `epsg`, and
    `meta` (the source's url, licence, fetched and modified dates) under the name `source`. Returns how many."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    n = 0
    try:
        con.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE sources (name TEXT PRIMARY KEY, url TEXT, licence TEXT, fetched TEXT, modified TEXT,
                                  features INTEGER);
            CREATE TABLE signs (n INTEGER PRIMARY KEY, id TEXT, kind TEXT, value INTEGER, faces REAL, side TEXT,
                                board_w REAL, board_h REAL, post TEXT, x REAL, y REAL, text TEXT);
            CREATE VIRTUAL TABLE signs_rtree USING rtree(n, minx, maxx, miny, maxy);
        """)
        for n, r in enumerate(signs, start=1):
            w, h = r.board or (None, None)
            con.execute("INSERT INTO signs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (n, r.id, r.kind, r.value, r.faces, r.side, w, h, r.post, *r.xy, r.text))
            con.execute("INSERT INTO signs_rtree VALUES (?, ?, ?, ?, ?)", (n, r.xy[0], r.xy[0], r.xy[1], r.xy[1]))
        con.execute("INSERT INTO meta VALUES ('format_version', ?)", (str(FORMAT_VERSION),))
        con.execute("INSERT INTO meta VALUES ('crs', ?)", (f"EPSG:{epsg}",))
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (source, meta.get("url"), meta.get("licence"), meta.get("fetched"), meta.get("modified"), n))
        con.commit()
    finally:
        con.close()
    if n:
        tmp.replace(path)
    else:  # nothing read: the old file stays
        tmp.unlink(missing_ok=True)
    return n


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int, source: str = "") -> list[Sign]:
    """The mirror's signs in `bbox` (in `epsg`), their points in `epsg`, each marked with `source`. The file is opened
    read-only and immutable."""
    from pyproj import Transformer

    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        if int(meta.get("format_version", 0)) != FORMAT_VERSION:
            raise ValueError(f"signs mirror {path}: format {meta.get('format_version')} isn't {FORMAT_VERSION}; "
                             "build it again")
        stored = int(meta["crs"].split(":")[-1])
        box = bbox if stored == epsg else Transformer.from_crs(epsg, stored, always_xy=True).transform_bounds(
            *bbox, densify_pts=21)
        rows = con.execute(
            "SELECT s.* FROM signs_rtree r JOIN signs s ON s.n = r.n WHERE r.maxx >= ? AND r.minx <= ? AND "
            "r.maxy >= ? AND r.miny <= ? ORDER BY s.n", (box[0], box[2], box[1], box[3])).fetchall()
    finally:
        con.close()
    x, y = [r[9] for r in rows], [r[10] for r in rows]
    if stored != epsg and rows:
        x, y = Transformer.from_crs(stored, epsg, always_xy=True).transform(x, y)
    return [Sign(id=i, xy=(float(e), float(n)), kind=kind, value=value, faces=faces, side=side,
                 board=(w, h) if w and h else None, post=post, source=source, text=text)
            for (_, i, kind, value, faces, side, w, h, post, _, _, text), e, n in zip(rows, x, y)
            if bbox[0] <= e <= bbox[2] and bbox[1] <= n <= bbox[3]]
