"""New Zealand's government records kept in one local file: LINZ's building outlines and land parcels, the National Speed
Limit Register, and Otago's Land Cover Database.

**Why a copy.** The four are published on ArcGIS Online (each a `Layer` in its provider's module, which has its
licence, CC BY 4.0, and its credit). Its two hosts serve every one of ArcGIS Online's customers, so a build worker
isn't let reach them. An operator job (`scripts/mirror_new_zealand.py`, outside the worker) pages the layers into one
SQLite file, and a build reads that by box (`nz_records` in the settings, `MAPCREATOR_NZ_RECORDS`), and asks no service
then, whatever the file hasn't got. Without the setting a build does without all four. `live` asks the services instead:
for development only, never on a worker.

**What's in it.** Each feature as the service answers it, to the centimetre: its `OBJECTID`, the fields its provider asks
for, and its rings. `features` gives them back in the services' own form (Esri JSON), so a road comes out the same from
the file as from the services on the day it was made. The parcels that are roads, railways and water are left out, and
so are the speed limits that had ended.

The file (`FORMAT_VERSION`, in EPSG:2193, the CRS of every build in New Zealand): tables `meta`, `sources` (each layer's
address, licence, dates and count) and `tiles`, the features of a square packed together (`pack`). A feature is in the
square its middle is in, of the smallest size (1 km, 2 km, 4 km and so on: `level`) that's no smaller than the feature, so
none reaches further than half a square beyond its own. That takes a third of the room of a row and an index entry each.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import time
import zlib
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely

from mapcreator.config import Settings

EPSG = 2193
LIVE = "live"  # the setting that asks the services
FORMAT_VERSION = 1
LICENCE = "CC BY 4.0"
SQUARE_M = 1000.0  # the smallest squares' side
UNITS = 100  # a metre: what a corner is rounded to
LEVELS = 12  # squares up to 2,048 km: the whole country
SETTLED = dt.timedelta(minutes=30)  # since a layer's last edit, before it counts as whole: NZTA's comes in pieces, minutes apart


@dataclass(frozen=True)
class Layer:
    """One of the records, on its service and in the file alike."""

    name: str  # in the file
    url: str
    fields: str  # those asked for, OBJECTID first
    cache: str  # the build cache's folder for the service's answers
    where: str = "1=1"
    page: int = 2000
    decimals: int = 2
    least: int = 0  # how many features it has when it's whole, those `where` leaves out as well


def ask(layer: Layer, bbox, epsg: int, settings: Settings) -> list[dict]:
    """The layer's features meeting a box (Esri JSON), from the local file, or from the service where the setting is
    LIVE. Raises without the setting: nothing is asked of a service that nobody chose."""
    if not settings.nz_records:
        raise ValueError(f"no copy of New Zealand's {layer.name} (nz_records)")
    if settings.nz_records != LIVE:
        if epsg != EPSG:
            raise ValueError(f"New Zealand's records are in EPSG:{EPSG}, not EPSG:{epsg}")
        return features(settings.nz_records, layer.name, bbox)
    from mapcreator.providers import parcels

    return parcels.arcgis_features(layer.url, bbox, epsg, layer.fields, settings, cache=layer.cache, page=layer.page,
                                   where=layer.where, order_by="OBJECTID", decimals=layer.decimals)


# -- the file ----------------------------------------------------------------------------------------------------------

def level(width_m: float) -> int:
    """The size of square a feature this wide (the longer side of its box) is kept in: SQUARE_M * 2 ** level."""
    return min(max(math.ceil(math.log2(max(width_m, 1e-9) / SQUARE_M)), 0), LEVELS - 1)


def square(bounds) -> tuple[int, int, int]:
    """(level, x, y) of the square a feature with these bounds is kept in."""
    x0, y0, x1, y1 = bounds
    k = level(max(x1 - x0, y1 - y0))
    side = SQUARE_M * 2 ** k
    return k, math.floor((x0 + x1) / 2 / side), math.floor((y0 + y1) / 2 / side)


def pack(features: list[dict]) -> bytes:
    """Features (Esri JSON, each with rings) as one block: a line of JSON with their fields, how many rings each has and
    how many corners each ring has, then every corner's step from the one before in UNITS, the low bytes first. The
    last corner of a ring, its first again, is left out."""
    rings = [np.round(np.asarray(r, float)[:-1, :2] * UNITS).astype(np.int64) for f in features
             for r in f["geometry"]["rings"]]
    fields = list(features[0]["attributes"]) if features else []
    head = {"fields": fields, "rows": [[f["attributes"].get(k) for k in fields] for f in features],
            "rings": [len(f["geometry"]["rings"]) for f in features], "corners": [len(r) for r in rings]}
    corners = np.concatenate(rings) if rings else np.zeros((0, 2), np.int64)
    steps = np.diff(corners, axis=0, prepend=np.zeros((1, 2), np.int64)).astype("<i4")
    planes = np.frombuffer(steps.T.tobytes(), np.uint8).reshape(-1, 4).T  # alike bytes together: a third smaller
    return zlib.compress(json.dumps(head, separators=(",", ":")).encode() + b"\n" + planes.tobytes(), 9)


def unpack(data: bytes) -> list[dict]:
    """The features of a block, each ring an array of its corners."""
    head, planes = zlib.decompress(data).split(b"\n", 1)
    head = json.loads(head)
    steps = np.frombuffer(np.frombuffer(planes, np.uint8).reshape(4, -1).T.tobytes(), "<i4").reshape(2, -1).T
    # Divided, so each is the very number the service's own text reads as.
    corners = np.cumsum(steps, axis=0, dtype=np.int64) / UNITS
    ends = np.cumsum([0, *head["corners"]])
    rings = [np.vstack([corners[a:b], corners[a:a + 1]]) for a, b in zip(ends[:-1], ends[1:])]
    out, at = [], 0
    for row, n in zip(head["rows"], head["rings"]):
        out.append({"attributes": dict(zip(head["fields"], row)), "geometry": {"rings": rings[at:at + n]}})
        at += n
    return out


def usable(feature: dict) -> dict | None:
    """A service's feature with its true rings alone (four corners or more, the first again at the end), or None where
    it has none."""
    rings = [r for r in (feature.get("geometry") or {}).get("rings") or [] if len(r) >= 4]
    return {"attributes": feature.get("attributes") or {}, "geometry": {"rings": rings}} if rings else None


def bounds(feature: dict) -> tuple[float, float, float, float]:
    xy = np.concatenate([np.asarray(r, float)[:, :2] for r in feature["geometry"]["rings"]])
    return (*xy.min(axis=0), *xy.max(axis=0))


class Writer:
    """Writes the file at `path`: a new one beside it, moved into place by `close`, so no build reads half of one. A
    layer's features come in any order and number; those of a square are kept as pieces until the layer is `finish`ed."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.part = self.path.with_suffix(self.path.suffix + ".part")
        self.part.unlink(missing_ok=True)
        self.con = sqlite3.connect(self.part)
        self.con.executescript("""
            PRAGMA page_size = 16384;
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE sources (layer TEXT PRIMARY KEY, url TEXT, licence TEXT, fetched TEXT, modified TEXT,
                                  features INTEGER);
            CREATE TABLE tiles (layer TEXT, level INTEGER, x INTEGER, y INTEGER, features BLOB);
            CREATE UNIQUE INDEX tiles_place ON tiles (layer, level, x, y);
            CREATE TEMP TABLE pieces (level INTEGER, x INTEGER, y INTEGER, features BLOB);
        """)
        self.con.executemany("INSERT INTO meta VALUES (?, ?)",
                             [("format_version", str(FORMAT_VERSION)), ("crs", f"EPSG:{EPSG}")])

    def add(self, blocks: Iterable[tuple[tuple[int, int, int], bytes]]) -> None:
        self.con.executemany("INSERT INTO pieces VALUES (?, ?, ?, ?)", [(*key, data) for key, data in blocks])

    def keep(self, path: str | Path, layer: Layer) -> int:
        """Take `layer` as it is in the file at `path`; how many features it holds there, 0 where it hasn't got it."""
        _connect(path).close()  # the format's the same
        self.con.execute("ATTACH ? AS old", (str(path),))
        try:
            for table in ("tiles", "sources"):
                self.con.execute(f"INSERT INTO {table} SELECT * FROM old.{table} WHERE layer = ?", (layer.name,))
            self.con.commit()
        finally:
            self.con.execute("DETACH old")
        got = self.con.execute("SELECT features FROM sources WHERE layer = ?", (layer.name,)).fetchone()
        return got[0] if got else 0

    def finish(self, layer: Layer, fetched: str, modified: str | None) -> int:
        """Put the pieces added since the last layer together as `layer`'s squares; how many features it holds."""
        count = 0
        for key, features in self._squares():
            features.sort(key=lambda f: f["attributes"].get("OBJECTID") or 0)
            self.con.execute("INSERT INTO tiles VALUES (?, ?, ?, ?, ?)", (layer.name, *key, pack(features)))
            count += len(features)
        self.con.execute("DELETE FROM pieces")
        self.con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                         (layer.name, layer.url, LICENCE, fetched, modified, count))
        self.con.commit()
        return count

    def _squares(self) -> Iterator[tuple[tuple[int, int, int], list[dict]]]:
        key, features = None, []
        for *at, data in self.con.execute("SELECT level, x, y, features FROM pieces ORDER BY level, x, y"):
            if tuple(at) != key:
                if features:
                    yield key, features
                key, features = tuple(at), []
            features += unpack(data)
        if features:
            yield key, features

    def close(self) -> None:
        self.con.close()
        self.part.replace(self.path)

    def drop(self) -> None:
        self.con.close()
        self.part.unlink(missing_ok=True)


def blocks(features: Iterable[dict]) -> list[tuple[tuple[int, int, int], bytes]]:
    """A page of a service's features, packed by square, as `Writer.add` takes them."""
    squares: dict[tuple, list[dict]] = {}
    for f in map(usable, features):
        if f is not None:
            squares.setdefault(square(bounds(f)), []).append(f)
    return [(key, pack(some)) for key, some in squares.items()]


def _connect(path: str | Path) -> sqlite3.Connection:
    """The file, read-only and immutable. Raises where it's of another format."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'format_version'").fetchone()
        if version is None or version[0] != str(FORMAT_VERSION):
            raise ValueError(f"New Zealand's records {path}: format {version and version[0]} isn't {FORMAT_VERSION}; "
                             "make the file again")
    except Exception:
        con.close()
        raise
    return con


def meets(rings: list[np.ndarray], box) -> bool:
    """Whether a polygon meets a box: an edge of it does, or the box is all inside it. (Making a polygon of the rings to
    ask takes seconds for a forest of 100,000 corners.)"""
    if shapely.intersects(shapely.box(*box), shapely.multilinestrings([shapely.linestrings(r) for r in rings])):
        return True
    x, y = box[:2]
    a, b = np.concatenate([r[:-1] for r in rings]), np.concatenate([r[1:] for r in rings])
    a, b = (v[(a[:, 1] > y) != (b[:, 1] > y)] for v in (a, b))
    return np.count_nonzero(x < a[:, 0] + (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1])) % 2 == 1


def features(path: str | Path, layer: str, bbox) -> list[dict]:
    """The layer's features meeting a box (EPSG), by `OBJECTID`, as `parcels.arcgis_features` gives them. A layer the
    file hasn't got raises: it isn't the same as nothing being there."""
    x0, y0, x1, y1 = (float(v) for v in bbox)
    con = _connect(path)
    try:
        if con.execute("SELECT 1 FROM sources WHERE layer = ?", (layer,)).fetchone() is None:
            raise ValueError(f"New Zealand's records {path}: no {layer} in it")
        found = []
        for k in range(LEVELS):
            side = SQUARE_M * 2 ** k
            found += con.execute(
                "SELECT features FROM tiles WHERE layer = ? AND level = ? AND x BETWEEN ? AND ? AND y BETWEEN ? AND ?",
                (layer, k, math.floor(x0 / side - 0.5), math.floor(x1 / side + 0.5),
                 math.floor(y0 / side - 0.5), math.floor(y1 / side + 0.5))).fetchall()
    finally:
        con.close()
    out = []
    for (data,) in found:
        for f in unpack(data):
            a0, b0, a1, b1 = bounds(f)
            if a0 > x1 or a1 < x0 or b0 > y1 or b1 < y0:
                continue
            inside = a0 >= x0 and a1 <= x1 and b0 >= y0 and b1 <= y1
            if inside or meets(f["geometry"]["rings"], (x0, y0, x1, y1)):
                out.append(f)
    return sorted(out, key=lambda f: f["attributes"].get("OBJECTID") or 0)


# -- fetching (the mirror job) -----------------------------------------------------------------------------------------

def getter(user_agent: str = "mapcreator mirror") -> Callable[[str, dict], dict]:
    """Asks a service, a few times over if it must, on connections that stay open."""
    import httpx

    client = httpx.Client(timeout=120.0, headers={"User-Agent": user_agent}, follow_redirects=True)

    def get(url: str, params: dict) -> dict:
        for attempt in range(5):
            try:
                r = client.get(url, params=params)
                r.raise_for_status()
                got = r.json()
                if "error" in got:  # ArcGIS reports a failed query as HTTP 200
                    raise RuntimeError(f"{url} failed: {str(got['error'])[:200]}")
                return got
            except (httpx.HTTPError, RuntimeError, ValueError):
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("unreachable")

    return get


def fetch(layer: Layer, get: Callable[[str, dict], dict], workers: int = 4) -> Iterator[tuple[int, int, list]]:
    """Every feature of a layer, a page at a time and a few pages at once: how many of how many have come, and the page
    packed by square (`blocks`). Pages are ranges of OBJECTID, since a service slows down the further into a list it's
    asked for. Raises if fewer come than the layer counts, or if the layer itself is short (`Layer.least`), so a short
    answer never replaces a good file."""
    query = f"{layer.url}/query"
    if layer.least:
        there = int(get(query, {"where": "1=1", "returnCountOnly": "true", "f": "json"})["count"])
        if there < layer.least:
            raise RuntimeError(f"{layer.name}: {there:,} features today, and {layer.least:,} or more when it's whole; "
                               "try again tomorrow")
    total = int(get(query, {"where": layer.where, "returnCountOnly": "true", "f": "json"})["count"])
    asked = {"first": ("min", "OBJECTID"), "last": ("max", "OBJECTID")}
    said = get(query, {"where": layer.where, "f": "json", "outStatistics": json.dumps(
        [{"statisticType": how, "onStatisticField": field, "outStatisticFieldName": k} for k, (how, field) in asked.items()])})
    first, last = (said["features"][0]["attributes"][k] or 0 for k in asked)

    def page(a: int, b: int) -> list[dict]:
        """The features numbered `a` to `b`; in halves where the service says that's too much at once."""
        got = get(query, {"where": f"({layer.where}) AND OBJECTID >= {a} AND OBJECTID <= {b}", "outFields": layer.fields,
                          "returnGeometry": "true", "outSR": EPSG, "geometryPrecision": layer.decimals, "f": "json",
                          "resultRecordCount": layer.page})
        if got.get("exceededTransferLimit") and b > a:
            middle = (a + b) // 2
            return page(a, middle) + page(middle + 1, b)
        return got.get("features") or []

    def one(a: int) -> tuple[int, list]:
        some = page(a, min(a + layer.page - 1, last))
        return len(some), blocks(some)

    come = 0
    with ThreadPoolExecutor(workers) as pool:
        for n, packed in pool.map(one, range(first, last + 1, layer.page)):
            come += n
            yield come, total, packed
    if come < total:
        raise RuntimeError(f"{layer.url}: {come} features of {total}")


def modified(layer: Layer, get: Callable[[str, dict], dict], now: dt.datetime | None = None) -> str | None:
    """The day a layer was last changed, as its service has it. Raises while its owner is still filling it (`SETTLED`):
    it answers all the same then, with what has come so far."""
    stamp = (get(layer.url, {"f": "json"}).get("editingInfo") or {}).get("dataLastEditDate")
    if not stamp:
        return None
    edited = dt.datetime.fromtimestamp(stamp / 1000, dt.timezone.utc)
    if (now or dt.datetime.now(dt.timezone.utc)) - edited < SETTLED:
        raise RuntimeError(f"{layer.name}: last edited at {edited:%H:%M} UTC, so it may still be loading; try again in an hour")
    return edited.date().isoformat()
