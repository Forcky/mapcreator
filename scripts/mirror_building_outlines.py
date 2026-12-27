"""Cut mainland Australia's building outlines that OpenStreetMap doesn't have out of Overture Maps' buildings, into one
local file for the build worker (`providers/overture/buildings.py` says what they are, and their licence).

    pip install pyarrow
    python scripts/mirror_building_outlines.py D:/mirror/building_outlines.sqlite
    python scripts/mirror_building_outlines.py --box 138.55 -34.86 138.67 -34.76 D:/mirror/pooraka.sqlite

Overture publishes a release a month and keeps the last two or so; the newest is read unless `--release` names another.
The whole world's buildings are 280 GB of GeoParquet, so only the row groups that meet the area are read, by range
requests: 2.1 GB in seven minutes in December 2026, for a file of 240 MB with 8.6 million outlines. Run it from a host
that may reach overturemaps-us-west-2.s3.us-west-2.amazonaws.com, not from the worker, which reads the file and needs
no egress for it. New suburbs are the reason to run it again: once or twice a year is plenty.

Tasmania is left out, since theLIST has its buildings. The file is written beside the target as `.part` and moved into
place when complete, so a build never reads half of one, and a download that fails leaves the old file as it was.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import itertools
import re
import sqlite3
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# The mainland, and Cape York's tip apart so that New Guinea and Timor stay out: west, south, east, north.
AREAS = ((112.9, -39.2, 153.7, -11.1), (141.0, -11.1, 143.5, -10.6))
THREADS = 4
TRIES = 5


class Remote(io.RawIOBase):
    """A file on the bucket, read by range requests."""

    def __init__(self, client, key: str, size: int):
        self.client, self.key, self.size, self.at, self.got = client, key, size, 0, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + {0: 0, 1: self.at, 2: self.size}[whence]
        return self.at

    def readinto(self, buffer) -> int:
        n = min(len(buffer), self.size - self.at)
        if n <= 0:
            return 0
        data = _get(self.client, self.key, headers={"Range": f"bytes={self.at}-{self.at + n - 1}"})
        if len(data) != n:
            raise OSError(f"{self.key}: asked for {n} bytes and got {len(data)}")
        buffer[:n] = data
        self.at += n
        self.got += n
        return n


def _get(client, key: str, **kw) -> bytes:
    import httpx

    for n in range(TRIES):
        try:
            r = client.get(key, **kw)
            r.raise_for_status()
            return r.content
        except httpx.HTTPError:
            if n == TRIES - 1:
                raise
            time.sleep(2.0 ** n)


def listing(client, prefix: str, tag: str, delimiter: str = "") -> list:
    """What the bucket holds under `prefix`: its folders (`tag` "Prefix") or its files with their sizes ("Key")."""
    out, token = [], None
    while True:
        text = _get(client, "", params={"list-type": 2, "prefix": prefix, "delimiter": delimiter,
                                        **({"continuation-token": token} if token else {})}).decode()
        if tag == "Prefix":
            out += re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", text)
        else:
            out += [(k, int(n)) for k, n in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", text)]
        more = re.search(r"<NextContinuationToken>([^<]+)<", text)
        if not more:
            return out
        token = more[1]


def groups(client, key: str, size: int, areas) -> list[int]:
    """The row groups of a file that meet the areas, by their statistics."""
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(Remote(client, key, size)).metadata
    column = {meta.schema.column(i).path: i for i in range(meta.num_columns)}
    out = []
    for g in range(meta.num_row_groups):
        stats = {c: meta.row_group(g).column(column[f"bbox.{c}"]).statistics for c in ("xmin", "ymin", "xmax", "ymax")}
        if any(stats["xmin"].min <= e and stats["xmax"].max >= w and stats["ymin"].min <= n and stats["ymax"].max >= s
               for w, s, e, n in areas):
            out.append(g)
    return out


def outlines(client, key: str, size: int, group: int, areas) -> tuple[list, int]:
    """A row group's outlines in the areas from the one dataset, packed by square: ((x, y), pack), and the bytes read."""
    import pyarrow.parquet as pq
    import shapely

    from mapcreator.providers.overture import buildings as ob

    remote = Remote(client, key, size)
    table = pq.ParquetFile(remote).read_row_group(group, columns=["bbox", "geometry", "sources"])
    box = table.column("bbox").combine_chunks()
    x0, y0, x1, y1 = (np.asarray(box.field(c), float) for c in ("xmin", "ymin", "xmax", "ymax"))
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    inside = np.zeros(len(x), bool)
    for w, s, e, n in areas:
        inside |= (x >= w) & (x < e) & (y >= s) & (y < n)
    table = table.take(np.flatnonzero(inside))
    ours = [i for i, s in enumerate(table.column("sources").to_pylist()) if s and s[0]["dataset"] == ob.DATASET]
    squares = defaultdict(list)
    for tile, ring in ob.rings(shapely.from_wkb(table.column("geometry").take(ours).to_pylist()) if ours else ()):
        squares[tile].append(ring)
    return [(t, ob.pack(r, *t)) for t, r in squares.items()], remote.got


def main(argv=None) -> int:
    import httpx

    from mapcreator.providers.overture import buildings as ob

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path, help="the file to write (SQLite)")
    ap.add_argument("--release", help="the release to read, as 2026-12-16.0 (default the newest)")
    ap.add_argument("--box", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                    help="only this box, in degrees (default mainland Australia)")
    args = ap.parse_args(argv)
    areas = (tuple(args.box),) if args.box else AREAS
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    with (httpx.Client(base_url=ob.BUCKET, timeout=120.0, headers={"User-Agent": "mapcreator mirror"}) as client,
          tempfile.TemporaryDirectory(dir=args.out.resolve().parent) as tmp, ThreadPoolExecutor(THREADS) as pool):
        release = args.release or max(p.split("/")[1] for p in listing(client, "release/", "Prefix", "/"))
        files = listing(client, f"release/{release}/theme=buildings/type=building/", "Key")
        if not files:
            print(f"no buildings in release {release}; the old file is left as it was", file=sys.stderr)
            return 1
        wanted = [(k, n, g) for (k, n), found in zip(files, pool.map(lambda f: groups(client, *f, areas), files))
                  for g in found]
        print(f"release {release}: {len(wanted)} row groups to read", flush=True)
        # A square's outlines can lie in several groups, so they're kept on disk until all are read.
        pieces = sqlite3.connect(Path(tmp) / "pieces.sqlite")
        pieces.execute("CREATE TABLE pieces (x INTEGER, y INTEGER, outlines BLOB)")
        read = 0
        for i, (packed, got) in enumerate(pool.map(lambda w: outlines(client, *w, areas), wanted), 1):
            pieces.executemany("INSERT INTO pieces VALUES (?, ?, ?)", [(*t, data) for t, data in packed])
            read += got
            if i % 50 == 0 or i == len(wanted):
                print(f"{i} of {len(wanted)} read, {read / 1e6:,.0f} MB", flush=True)
        if pieces.execute("SELECT 1 FROM pieces LIMIT 1").fetchone() is None:
            print("no outlines in the area; the old file is left as it was", file=sys.stderr)
            return 1
        rows = pieces.execute("SELECT x, y, outlines FROM pieces ORDER BY x, y")
        squares = (((x, y), [r for *_, data in some for r in ob.unpack(data, x, y)])
                   for (x, y), some in itertools.groupby(rows, key=lambda r: r[:2]))
        n = ob.write_mirror(args.out, squares, {
            "source": f"{ob.BUCKET}release/{release}/theme=buildings/", "dataset": ob.DATASET, "release": release,
            "licence": ob.ATTRIBUTION.licence, "fetched": now})
        pieces.close()
    print(f"wrote {args.out}: {n} outlines ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
