"""Mirror Queensland's Regional Ecosystems (remnant 2021, version 13.1, Queensland Herbarium, CC BY 4.0) for the build
worker (`providers/qld/regional_ecosystems.py`).

    python scripts/mirror_qld_re.py D:/mirror/qld_re
    python scripts/mirror_qld_re.py D:/scratch/qld_re --bbox 152.25 -28.15 152.55 -27.95   # a small area, to try it

Then point the worker at the COG it writes (`qld_re_source` in config.local.toml, or `MAPCREATOR_QLD_RE`). Run it from
a host that may reach spatial-gis.information.qld.gov.au and www.data.qld.gov.au, not from the worker: the worker reads
the file and needs no egress for it. A new remnant release comes every few years (2017, 2019, 2021); rerun it then.

The State offers the map two ways: the open ArcGIS MapServer (layer 2, "Biodiversity status - remnant") and a QSpatial
download (716 MB, ordered through the catalogue's form). This pages the MapServer, which a script can resume and check;
the polygons and their attributes are the same.

Steps, each rerunnable (a step whose output is complete is skipped):
1. **Ids.** The layer's object ids (inside `--bbox` if given), sorted, kept as `work/ids.json`.
2. **Download.** The polygons BATCH ids a request, as GeoJSON in GDA94 / Australian Albers (EPSG:3577, projected by the
   service from its GDA94 source with no datum shift), to decimetres. Each batch is kept gzipped under `pages/`; a
   request that fails is retried, and a rerun fetches only the batches it hasn't got. The polygons' ids must be
   unique and as many as step 1 found.
3. **Bucket.** Each polygon is cut to every 40 km tile it touches and kept, as WKB, with the number of its dominant RE
   and dominant broad vegetation group (`re1`, `dbvg1m`: one number per pair). A polygon of several REs
   (`re` "12.8.19/12.8.7", percentages `pc1`-`pc5`) takes its dominant one: the map doesn't say where the others lie.
4. **Burn.** Each tile's polygons are burnt into a 10 m grid of those numbers (UInt16, 0 outside Queensland), written
   as a cloud-optimised GeoTIFF (`qld_re_v13_1_remnant_10m_3577.tif`: deflated, 512 px blocks, nearest-neighbour
   overviews).
5. **Table.** Each number's RE and BVG go beside it as `.csv`, with the dominant RE's short description, structure and
   wetland system from the REDD workbook (a vegetation community such as "12.8.14a" has its own paragraph in its RE's
   description) and the BVG's description from the service's lookup table. A record of counts, sizes and SHA-256 sums
   goes beside it as `.json`.
6. **Check.** A point well inside each of a sample of polygons must read its pair, and Cunninghams Gap (on the
   Cunningham Highway, in a polygon of `re` "12.8.19/12.8.7") must read RE 12.8.19, BVG 29b, wherever the grid covers
   it.

Files are written as `.part` and moved into place when complete, so a build never reads half of one. The work folder
is removed at the end unless `--keep`.

Expected for the whole state (estimated on 9 Dec 2026 from six random batches and the Victorian run, not yet run end
to end): 730,263 polygons in 2,922 requests (half an hour to an hour with two at once), about 0.7 GB of gzipped pages
(2.2 GB as served), a 187,800 x 240,500 grid (17 billion of its cells on land, seven times Victoria's), an hour or
two to bucket and burn, and a COG of the order of 1 GB: two to four hours on a laptop, with 3-4 GB free for the work
folder at its largest.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import re
import shutil
import struct
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
import rasterio.shutil
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.windows import Window

from mapcreator.providers.qld import regional_ecosystems as qre

NAME = "qld_re_v13_1_remnant_10m_3577"
BATCH = 250  # polygons a request: the service allows 2,000, but a few non-remnant polygons are megabytes each
FIELDS = ("objectid", "re1", "dbvg1m")
TILE = 4096  # cells a side when burning: 40.96 km
QUEENSLAND_LONLAT = (137.95, -29.25, 153.65, -8.95)  # the layer's extent (138.0-153.58 E, 29.18-9.0 S), with a margin
HEADER = struct.Struct("<HI")  # grid number, WKB length
FLUSH_BYTES = 256 << 20  # tile records held in memory before they're appended to their files
# A point in the polygon of re "12.8.19/12.8.7" (pc1 55) beside the Cunningham Highway at Cunninghams Gap.
CUNNINGHAMS_GAP = (152.3954, -28.0601, "12.8.19", "29b")
_RE = re.compile(r"\d+\.\d+(?:-\d+)?\.\d+")
_WETLAND = re.compile(r"Not a Wetland|Contains (?:Palustrine|Riverine|Lacustrine)|Palustrine|Riverine|Lacustrine|"
                      r"Intertidal")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, data: dict | None = None, tries: int = 6) -> bytes:
    """A GET (or a form POST with `data`), retried with backoff; an ArcGIS error in a 200 reply counts as a failure."""
    body_in = urllib.parse.urlencode(data).encode() if data is not None else None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, data=body_in, headers={"User-Agent": "mapcreator mirror_qld_re"})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
            if body.lstrip()[:1] == b"{" and b'"error"' in body[:200]:
                raise RuntimeError(body[:300].decode("utf-8", "replace"))
            return body
        except Exception as e:  # noqa: BLE001 - the service times out under load; try again, then give up
            if attempt == tries - 1:
                raise SystemExit(f"{url}: {e}")
            wait = 15 * 2 ** attempt
            print(f"  retrying in {wait} s ({type(e).__name__}: {str(e)[:120]})", flush=True)
            time.sleep(wait)
    raise AssertionError


def query(table: int, params: dict) -> dict:
    return json.loads(fetch(f"{qre.SERVICE}/{table}/query", {"f": "json", **params}))


def envelope(bbox) -> dict:
    return {"geometry": ",".join(str(v) for v in bbox), "geometryType": "esriGeometryEnvelope", "inSR": "4283",
            "spatialRel": "esriSpatialRelIntersects"}


def object_ids(work: Path, bbox) -> list[int]:
    path = work / "ids.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    params = {"where": "1=1", "returnIdsOnly": "true", **(envelope(bbox) if bbox else {})}
    ids = sorted(int(i) for i in (query(qre.LAYER, params).get("objectIds") or []))
    if not ids:
        raise SystemExit("the service found no polygons")
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(ids), encoding="utf-8")
    part.replace(path)
    return ids


def fetch_batch(pages: Path, i: int, ids: list[int]) -> int:
    out = pages / f"{i:06d}.json.gz"
    if out.exists():
        return i
    body = fetch(f"{qre.SERVICE}/{qre.LAYER}/query", {
        "f": "geojson", "objectIds": ",".join(str(v) for v in ids), "outFields": ",".join(FIELDS),
        "outSR": str(qre.EPSG), "geometryPrecision": "1", "returnGeometry": "true"})
    got = {f["properties"]["objectid"] for f in json.loads(body)["features"]}
    if got != set(ids):
        raise SystemExit(f"batch {i}: asked for {len(ids)} polygons, got {len(got & set(ids))}")
    part = out.with_name(out.name + ".part")
    part.write_bytes(gzip.compress(body, 6))
    part.replace(out)
    return i


def download(work: Path, ids: list[int], workers: int) -> Path:
    pages = work / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    batches = [ids[s:s + BATCH] for s in range(0, len(ids), BATCH)]
    todo = [i for i in range(len(batches)) if not (pages / f"{i:06d}.json.gz").exists()]
    print(f"download: {len(ids):,} polygons in {len(batches)} requests, {len(todo)} to fetch", flush=True)
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(lambda i: fetch_batch(pages, i, batches[i]), todo), 1):
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} requests, {time.monotonic() - t0:.0f} s", flush=True)
    return pages


def grid(lonlat=QUEENSLAND_LONLAT) -> tuple[rasterio.Affine, int, int]:
    """The 10 m grid over a lon/lat box (Queensland by default) in EPSG:3577, on whole kilometres."""
    w, s, e, n = Transformer.from_crs(4283, qre.EPSG, always_xy=True).transform_bounds(*lonlat)
    w, s, e, n = math.floor(w / 1000) * 1000, math.floor(s / 1000) * 1000, math.ceil(e / 1000) * 1000, \
        math.ceil(n / 1000) * 1000
    return from_origin(w, n, qre.CELL_M, qre.CELL_M), int((e - w) / qre.CELL_M), int((n - s) / qre.CELL_M)


class _Tiles:
    """Records appended to one file per tile, held in memory and flushed in bulk: a statewide grid has thousands of
    tiles, more than a process may hold open."""

    def __init__(self, folder: Path):
        self.folder, self.held, self.size, self.names = folder, {}, 0, set()

    def add(self, key: tuple[int, int], record: bytes) -> None:
        self.held.setdefault(key, []).append(record)
        self.size += len(record)
        if self.size > FLUSH_BYTES:
            self.flush()

    def flush(self) -> None:
        for (ti, tj), records in self.held.items():
            with open(self.folder / f"{ti:03d}_{tj:03d}.bin", "ab") as fh:
                fh.write(b"".join(records))
            self.names.add((ti, tj))
        self.held, self.size = {}, 0


def bucket(work: Path, pages: Path, total: int, transform, width: int, height: int, strict: bool) -> dict:
    """Each polygon, cut to every tile it touches, as WKB with its (re1, dbvg1m) number; the numbers' pairs. With
    `strict` (the whole state) a polygon past the grid is an error; otherwise it's cut to the grid."""
    tiles = work / "tiles"
    done = work / "tiles.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    if tiles.exists():
        shutil.rmtree(tiles)
    tiles.mkdir(parents=True)
    x0, y0 = transform.c, transform.f
    span = TILE * qre.CELL_M
    nx, ny = math.ceil(width / TILE), math.ceil(height / TILE)
    out = _Tiles(tiles)
    ids: set[int] = set()
    pairs: dict[tuple[str, str], int] = {}
    burnt = 0
    t0 = time.monotonic()
    paths = sorted(pages.glob("*.json.gz"))
    for i, path in enumerate(paths, 1):
        for f in json.loads(gzip.decompress(path.read_bytes()))["features"]:
            p = f["properties"]
            ids.add(int(p["objectid"]))
            re1, bvg = (p.get("re1") or "").strip(), (p.get("dbvg1m") or "").strip()
            if not re1 or not f.get("geometry"):
                continue
            g = shapely.geometry.shape(f["geometry"])
            if g.is_empty:
                continue
            gw, gs, ge, gn = g.bounds
            if strict and (gw < x0 or ge > x0 + width * qre.CELL_M or gn > y0 or gs < y0 - height * qre.CELL_M):
                raise SystemExit(f"polygon {p['objectid']} lies outside the grid: {g.bounds}")
            number = pairs.setdefault((re1, bvg), len(pairs) + 1)
            if number > 65535:
                raise SystemExit("more than 65,535 (re1, dbvg1m) pairs: the grid is UInt16")
            touched = False
            for tj in range(max(int((gw - x0) // span), 0), min(int((ge - x0) // span), nx - 1) + 1):
                for ti in range(max(int((y0 - gn) // span), 0), min(int((y0 - gs) // span), ny - 1) + 1):
                    tw, tn = x0 + tj * span, y0 - ti * span
                    piece = shapely.clip_by_rect(g, tw - qre.CELL_M, tn - span - qre.CELL_M, tw + span + qre.CELL_M,
                                                 tn + qre.CELL_M)
                    if piece.is_empty:
                        continue
                    blob = shapely.to_wkb(piece)
                    out.add((ti, tj), HEADER.pack(number, len(blob)) + blob)
                    touched = True
            burnt += touched
        if i % 50 == 0 or i == len(paths):
            print(f"  bucketed {i}/{len(paths)} requests, {len(ids):,} polygons, {time.monotonic() - t0:.0f} s",
                  flush=True)
    out.flush()
    if len(ids) != total:
        raise SystemExit(f"{len(ids):,} distinct polygons downloaded, but the service listed {total:,}: the layer "
                         "changed while paging, or a batch is missing. Delete work/ and run again")
    summary = {"polygons": len(ids), "burnt": burnt, "tiles": len(out.names),
               "pairs": {str(n): list(k) for k, n in pairs.items()}}
    done.write_text(json.dumps(summary), encoding="utf-8")
    return summary


def read_tile(path: Path) -> list[tuple[object, int]]:
    data = path.read_bytes()
    out, pos = [], 0
    while pos < len(data):
        number, n = HEADER.unpack_from(data, pos)
        pos += HEADER.size
        out.append((shapely.from_wkb(data[pos:pos + n]), number))
        pos += n
    return out


def burn(work: Path, out: Path, transform, width: int, height: int) -> None:
    flat = work / f"{NAME}_flat.tif"
    profile = {"driver": "GTiff", "dtype": "uint16", "count": 1, "width": width, "height": height,
               "crs": f"EPSG:{qre.EPSG}", "transform": transform, "nodata": qre.NO_DATA, "tiled": True,
               "blockxsize": 512, "blockysize": 512, "compress": "DEFLATE", "BIGTIFF": "YES", "SPARSE_OK": "TRUE"}
    t0 = time.monotonic()
    tiles = sorted((work / "tiles").glob("*.bin"))
    with rasterio.open(flat, "w", **profile) as dst:
        for i, path in enumerate(tiles, 1):
            ti, tj = (int(v) for v in path.stem.split("_"))
            window = Window(tj * TILE, ti * TILE, min(TILE, width - tj * TILE), min(TILE, height - ti * TILE))
            cells = rasterio.features.rasterize(read_tile(path), out_shape=(window.height, window.width),
                                                transform=rasterio.windows.transform(window, transform),
                                                fill=qre.NO_DATA, dtype="uint16")
            dst.write(cells, 1, window=window)
            if i % 25 == 0 or i == len(tiles):
                print(f"  burnt {i}/{len(tiles)} tiles, {time.monotonic() - t0:.0f} s", flush=True)
    part = out.with_name(out.name + ".part")
    print(f"writing {out.name}", flush=True)
    rasterio.shutil.copy(flat, part, driver="COG", COMPRESS="DEFLATE", BLOCKSIZE=512, OVERVIEW_RESAMPLING="NEAREST",
                         NUM_THREADS="ALL_CPUS", BIGTIFF="IF_SAFER")
    part.replace(out)
    flat.unlink()


# -- The REDD workbook and the BVG table -----------------------------------------------------------------------------

_XL = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_xlsx(data: bytes) -> list[dict[str, str]]:
    """The first sheet of an .xlsx workbook as rows keyed by the first row's headings (the standard library's zip and
    XML readers: the REDD is one plain sheet of text)."""
    z = zipfile.ZipFile(io.BytesIO(data))
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        shared = ["".join(t.text or "" for t in si.iter(f"{_XL}t"))
                  for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(f"{_XL}si")]
    sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for r in sheet.iter(f"{_XL}row"):
        row = {}
        for c in r.iter(f"{_XL}c"):
            col = re.match(r"[A-Z]+", c.get("r", "")).group()
            v = c.find(f"{_XL}v")
            if c.get("t") == "s":
                row[col] = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                row[col] = "".join(t.text or "" for t in c.iter(f"{_XL}t"))
            else:
                row[col] = v.text if v is not None and v.text is not None else ""
        rows.append(row)
    if not rows:
        return []
    head = rows[0]
    return [{head[k]: v for k, v in r.items() if k in head} for r in rows[1:]]


def redd_table(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    """The REDD's rows by RE (`NAME`, such as "12.8.19")."""
    return {r["NAME"].strip(): r for r in rows if r.get("NAME")}


def base_re(re1: str) -> str:
    """The RE a vegetation community belongs to: "12.8.14a" -> "12.8.14", "2.2.1x1" -> "2.2.1"; "" for a label."""
    m = _RE.match(re1.strip())
    return m.group() if m else ""


def community(redd: dict[str, dict[str, str]], re1: str) -> tuple[str, str, str]:
    """(description, structure, wetland system) of a dominant RE from the REDD. An RE has its short description and
    structure; a vegetation community ("12.8.14a") has the first part of its own paragraph in its RE's description
    (before "Occurs ..."), and no structure of its own; one the REDD doesn't describe takes its RE's words."""
    re1 = re1.strip()
    row = redd.get(re1)
    if row:
        return row.get("SHORT_DESCRIPTION", "").strip(), row.get("STRUCTURE_CODE", "").strip(), \
            row.get("WETLAND_SYSTEM", "").strip()
    row = redd.get(base_re(re1))
    if not row:
        return "", "", ""
    wetland = row.get("WETLAND_SYSTEM", "").strip()
    for line in row.get("DESCRIPTION", "").splitlines():
        if line.strip().startswith(f"{re1}:"):
            text = line.strip()[len(re1) + 1:].strip()
            text = re.sub(r"^\[RE not in use\][^:]*:\s*", "", text)
            found = _WETLAND.search(text)
            description = re.split(r"\s+Occurs\s|\s*\(BVG1M", text)[0].strip()
            return description, "", found.group() if found else wetland
    return row.get("SHORT_DESCRIPTION", "").strip(), "", wetland


def redd_url(package: dict) -> str:
    """The REDD workbook's address for this version, from data.qld.gov.au's record of the REDD dataset."""
    for r in package["result"]["resources"]:
        if (r.get("format") or "").upper() == "XLSX" and f"Version {qre.VERSION}" in (r.get("name") or ""):
            return r["url"]
    raise SystemExit(f"data.qld.gov.au lists no REDD workbook for version {qre.VERSION}: check {qre.REDD_API}")


def bvg_descriptions() -> dict[str, str]:
    reply = query(qre.BVG_TABLE, {"where": "1=1", "outFields": "dbvg1m,bvg_description", "returnGeometry": "false"})
    return {f["attributes"]["dbvg1m"].strip(): (f["attributes"]["bvg_description"] or "").strip()
            for f in reply["features"]}


def write_table(path: Path, pairs: dict, redd: dict, bvgs: dict[str, str]) -> None:
    part = path.with_name(path.name + ".part")
    with open(part, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "re1", "dbvg1m", "description", "structure", "wetland", "bvg_description"])
        for number, (re1, bvg) in sorted(pairs.items(), key=lambda kv: int(kv[0])):
            w.writerow([number, re1, bvg, *community(redd, re1), bvgs.get(bvg, "")])
    part.replace(path)


# -- The check ------------------------------------------------------------------------------------------------------

def check(pages: Path, cog: Path, pairs: dict, n: int = 2000, seed: int = 0) -> tuple[int, bool | None]:
    """A point well inside each of n polygons (at least 15 m from its edge, inside the grid) must read the polygon's
    pair; Cunninghams Gap must read its RE and BVG. Returns (polygons checked, Cunninghams Gap: True, or None
    where the grid doesn't cover it)."""
    number = {tuple(v): int(k) for k, v in pairs.items()}
    rng = np.random.default_rng(seed)
    paths = sorted(pages.glob("*.json.gz"))
    picks = []
    with rasterio.open(cog) as src:
        w, s, e, nb = src.bounds
        for path in rng.choice(paths, size=min(len(paths), 40), replace=False):
            feats = [f for f in json.loads(gzip.decompress(Path(path).read_bytes()))["features"]
                     if (f["properties"].get("re1") or "").strip() and f.get("geometry")]
            for f in rng.choice(feats, size=min(len(feats), max(n // 40, 1)), replace=False):
                inner = shapely.geometry.shape(f["geometry"]).buffer(-15)
                if inner.is_empty:
                    continue
                pt = inner.representative_point()
                if w < pt.x < e and s < pt.y < nb:
                    p = f["properties"]
                    picks.append((pt.x, pt.y, number[(p["re1"].strip(), (p.get("dbvg1m") or "").strip())]))
        got = np.array([v[0] for v in src.sample([(x, y) for x, y, _ in picks])]) if picks else np.zeros(0)
        lon, lat, want_re, want_bvg = CUNNINGHAMS_GAP
        gx, gy = Transformer.from_crs(4283, qre.EPSG, always_xy=True).transform(lon, lat)
        gap = None
        if w < gx < e and s < gy < nb:
            value = int(next(src.sample([(gx, gy)]))[0])
            if value != number.get((want_re, want_bvg)):
                raise SystemExit(f"Cunninghams Gap reads {pairs.get(str(value))}, not {want_re} {want_bvg}")
            gap = True
    want = np.array([v for _, _, v in picks])
    bad = int((got != want).sum())
    if bad:
        raise SystemExit(f"{bad} of {len(picks)} polygons read another RE in the grid")
    return len(picks), gap


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path, help="the mirror folder to write into")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("W", "S", "E", "N"),
                    help="only this lon/lat box (GDA94), to try it on a small area; the default is the whole state")
    ap.add_argument("--workers", type=int, default=2, help="requests at once (default 2: it's a public service)")
    ap.add_argument("--keep", action="store_true", help="keep the work folder (ids, pages and tiles)")
    args = ap.parse_args(argv)
    args.folder.mkdir(parents=True, exist_ok=True)
    work = args.folder / "work"
    work.mkdir(exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    ids = object_ids(work, args.bbox)
    pages = download(work, ids, args.workers)
    transform, width, height = grid(tuple(args.bbox) if args.bbox else QUEENSLAND_LONLAT)
    print(f"bucket: grid {width:,} x {height:,} cells at {qre.CELL_M:g} m", flush=True)
    summary = bucket(work, pages, len(ids), transform, width, height, strict=not args.bbox)
    out = args.folder / f"{NAME}.tif"
    if not out.exists():
        burn(work, out, transform, width, height)
    redd_path = work / "redd.xlsx"
    redd = redd_url(json.loads(fetch(qre.REDD_API)))
    if not redd_path.exists():
        redd_path.with_name("redd.xlsx.part").write_bytes(fetch(redd))
        redd_path.with_name("redd.xlsx.part").replace(redd_path)
    table_url, redd = redd, redd_table(read_xlsx(redd_path.read_bytes()))
    table = out.with_suffix(".csv")
    write_table(table, summary["pairs"], redd, bvg_descriptions())
    checked, gap = check(pages, out, summary["pairs"])
    page_bytes = sum(p.stat().st_size for p in pages.glob("*.json.gz"))
    described = sum(1 for re1, _ in summary["pairs"].values() if community(redd, re1)[0])
    record = {
        "source": f"{qre.SERVICE}/{qre.LAYER}", "metadata": qre.METADATA, "redd": table_url, "version": qre.VERSION,
        "licence": qre.ATTRIBUTION.licence, "credit": qre.ATTRIBUTION.line(), "bbox": args.bbox,
        "polygons": summary["polygons"], "burnt": summary["burnt"], "pairs": len(summary["pairs"]),
        "pairs_described": described, "redd_rows": len(redd), "pages_gzip_bytes": page_bytes,
        "grid": [width, height], "cell_m": qre.CELL_M, "epsg": qre.EPSG, "cog": out.name,
        "cog_bytes": out.stat().st_size, "cog_sha256": sha256(out), "csv_bytes": table.stat().st_size,
        "csv_sha256": sha256(table), "polygons_checked": checked, "cunninghams_gap": gap, "started": started,
        "written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    meta = out.with_suffix(".json")
    meta.with_name(meta.name + ".part").write_text(json.dumps(record, indent=1), encoding="utf-8")
    meta.with_name(meta.name + ".part").replace(meta)
    if not args.keep:
        shutil.rmtree(work)
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
