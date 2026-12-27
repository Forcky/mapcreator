"""The local mirror a road authority's survey is read from (`core.road_survey`), whichever state publishes it: the
barriers, sealed shoulders and lane widths beside its roads. Each state's provider fetches its own and turns it into
`Stretch`es and `Barrier`s (Victoria's `providers.vic.road_survey`); this writes and reads the file they share.

The mirror (`FORMAT_VERSION`): table `meta` (format version, the CRS its lines are in, and the source's url, licence,
fetched and modified dates), table `stretches` (the line as WKB and everything coded for it as a JSON object, which can
gain a field without a new format), table `barriers` (line and kind), each with an R*Tree on its boxes, and table `complete` (areas where every barrier is mapped). `read`
takes a box in the route's CRS and gives what meets it, in that CRS. A refresh writes a new file and moves it into
place, so no build reads a half-written one.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path

import shapely

from mapcreator.core.road_survey import KINDS, Barrier, Side, Stretch, Survey
from mapcreator.providers.speed_zones import _bounds, reproject

FORMAT_VERSION = 1


def _side(side: Side) -> list:
    return [side.barrier, side.barrier_m, side.shoulder_m, side.kerb]


def _to_side(v: list) -> Side:
    return Side(v[0], *(tuple(b) if b is not None else None for b in v[1:3]), *v[3:4])  # `kerb` came later


def write_mirror(path: str | Path, survey: Survey | Iterable[Stretch], meta: dict, *, epsg: int) -> int:
    """Write the mirror at `path` (a new file, moved into place when complete), its lines in `epsg`, and how many
    stretches and barriers it holds. `meta`: the source's url, licence, fetched and modified dates."""
    if not isinstance(survey, Survey):
        survey = Survey(list(survey))
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    count = 0
    try:
        con.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE stretches (id INTEGER PRIMARY KEY, wkb BLOB, coded TEXT);
            CREATE VIRTUAL TABLE stretches_rtree USING rtree(id, minx, maxx, miny, maxy);
            CREATE TABLE barriers (id INTEGER PRIMARY KEY, wkb BLOB, kind TEXT);
            CREATE VIRTUAL TABLE barriers_rtree USING rtree(id, minx, maxx, miny, maxy);
            CREATE TABLE complete (wkb BLOB);
        """)
        con.executemany("INSERT INTO meta VALUES (?, ?)",
                        [(k, None if v is None else str(v)) for k, v in
                         ({**meta, "format_version": FORMAT_VERSION, "crs": f"EPSG:{epsg}"}).items()])
        for table, items in (("stretches", survey.stretches), ("barriers", survey.barriers)):
            for it in items:
                if it.line.is_empty or it.line.length <= 0:
                    continue
                if table == "stretches":
                    what = json.dumps({"left": _side(it.left), "right": _side(it.right), "lane_m": it.lane_m,
                                       "one_way": it.one_way, "length_m": it.length_m,
                                       "road": it.road, "at_m": it.at_m})
                elif it.kind in KINDS:
                    what = it.kind
                else:
                    raise ValueError(f"not a kind of barrier: {it.kind}")
                count += 1
                x0, y0, x1, y1 = it.line.bounds
                con.execute(f"INSERT INTO {table} VALUES (?, ?, ?)", (count, shapely.to_wkb(it.line), what))
                con.execute(f"INSERT INTO {table}_rtree VALUES (?, ?, ?, ?, ?)", (count, x0, x1, y0, y1))
        con.executemany("INSERT INTO complete VALUES (?)", [(shapely.to_wkb(a),) for a in survey.complete.values()])
        con.commit()
    finally:
        con.close()
    tmp.replace(path)
    return count


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int, source: str = "") -> Survey:
    """What in the mirror meets `bbox` (in `epsg`), its lines in `epsg`, marked as from `source`. The file is opened
    read-only and immutable."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        if meta.get("format_version") != str(FORMAT_VERSION):
            raise ValueError(f"road survey mirror {path}: format {meta.get('format_version')} isn't {FORMAT_VERSION}; "
                             "build it again")
        stored = int(meta["crs"].split(":")[-1])
        box = bbox if stored == epsg else _bounds(bbox, epsg, stored)
        found = {}
        for table, what in (("stretches", "coded"), ("barriers", "kind")):
            found[table] = con.execute(
                f"SELECT t.wkb, t.{what} FROM {table}_rtree r JOIN {table} t ON t.id = r.id "
                "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ? ORDER BY t.id",
                (box[0], box[2], box[1], box[3])).fetchall()
        areas = [shapely.from_wkb(w) for (w,) in con.execute("SELECT wkb FROM complete")]
    finally:
        con.close()

    def lines(rows):
        got = [shapely.from_wkb(w) for w, _ in rows]
        return list(reproject(got, stored, epsg)) if stored != epsg and got else got

    stretches = []
    for line, (_, coded) in zip(lines(found["stretches"]), found["stretches"]):
        got = json.loads(coded)
        lane = got.get("lane_m")
        stretches.append(Stretch(line, _to_side(got["left"]), _to_side(got["right"]),
                                 tuple(lane) if lane is not None else None, bool(got.get("one_way")),
                                 got.get("length_m"), source, got.get("road", ""), got.get("at_m")))
    barriers = [Barrier(line, kind, source) for line, (_, kind) in zip(lines(found["barriers"]), found["barriers"])]
    if stored != epsg and areas:
        areas = list(reproject(areas, stored, epsg))
    whole = shapely.union_all(areas) if areas else None
    return Survey(stretches, barriers, {source: whole} if whole is not None else {})
