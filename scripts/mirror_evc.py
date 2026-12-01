"""Mirror Victoria's Ecological Vegetation Classes (NV2005_EVCBCS, DEECA, CC BY 4.0) for the build worker
(`providers/vic/evc.py`).

    python scripts/mirror_evc.py D:/mirror/evc

Then point the worker at the COG it writes (`evc_source` in config.local.toml, or `MAPCREATOR_EVC`). Run it from a
host that may reach opendata.maps.vic.gov.au, not from the worker: the worker reads the file and needs no egress for
it. Once is enough: the layer is a 2005 model, version 1 of 2019.

Three steps, each rerunnable (a step whose output is complete is skipped):
1. **Download.** The open WFS serves the layer 5,000 polygons a request, in its natural (primary key) order, in
   VicGrid94 (EPSG:3111). Each page is kept gzipped under `pages/`; a page that fails is retried, and a rerun fetches
   only the pages it hasn't got. The polygons' ids must be unique and as many as the service says it holds.
2. **Bucket.** Each polygon goes, as WKB with its EVC number, to every 40 km tile its bounding box touches.
3. **Burn.** Each tile's polygons are burnt into a 10 m grid of EVC numbers (UInt16, 0 where there's no polygon),
   written as a cloud-optimised GeoTIFF (`nv2005_evcbcs_10m_3111.tif`: deflated, 512 px blocks, nearest-neighbour
   overviews). The EVC table (number, name, group, subgroup) goes beside it as `nv2005_evcbcs_10m_3111.csv`,
   and a record of counts, sizes and SHA-256 sums as `.json`. Then a sample of polygons is checked against the
   grid: a point well inside each must read its EVC.

Files are written as `.part` and moved into place when complete, so a build never reads half of one. The work
folder (`work/`: 0.8 GB of pages and 1.3 GB of tiles at its largest) is removed at the end unless `--keep`.

On 2 Dec 2026 it took 45 minutes on a laptop (26 to download, 9 to bucket, 9 to burn, 1 for the COG): 2,389,173
polygons, 658 EVCs, an 84,800 x 60,700 grid, and a 145 MB COG.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
import shutil
import struct
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
import rasterio.shutil
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.windows import Window

from mapcreator.providers.vic import evc

NAME = "nv2005_evcbcs_10m_3111"
PAGE = 5000  # the service's most per request
FIELDS = ("evc", "x_evcname", "x_groupname", "x_subgroupname")
TILE = 4096  # cells a side when burning: 40.96 km
VICTORIA_LONLAT = (140.9, -39.25, 150.05, -33.9)  # the layer's extent (WGS84 bounding box 140.96-149.98 E,
# 39.16-33.98 S), with a margin
HEADER = struct.Struct("<HI")  # EVC number, WKB length


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get(params: dict, tries: int = 6) -> bytes:
    url = evc.WFS + "?" + urllib.parse.urlencode({"service": "WFS", "version": "2.0.0", **params})
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mapcreator mirror_evc"})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
            if body.lstrip()[:1] in (b"{", b"<") and b"ExceptionReport" not in body[:400]:
                return body
            raise RuntimeError(body[:300].decode("utf-8", "replace"))
        except Exception as e:  # noqa: BLE001 - the service times out under load; try again, then give up
            if attempt == tries - 1:
                raise SystemExit(f"{url}: {e}")
            wait = 15 * 2 ** attempt
            print(f"  retrying in {wait} s ({type(e).__name__}: {str(e)[:120]})", flush=True)
            time.sleep(wait)
    raise AssertionError


def matched() -> int:
    body = get({"request": "GetFeature", "typeNames": evc.LAYER, "resultType": "hits"}).decode("utf-8")
    return int(body.split('numberMatched="')[1].split('"')[0])


def fetch_page(pages: Path, start: int) -> int:
    out = pages / f"{start:08d}.json.gz"
    if out.exists():
        return start
    body = get({"request": "GetFeature", "typeNames": evc.LAYER, "outputFormat": "application/json",
                "srsName": f"EPSG:{evc.EPSG}", "propertyName": ",".join((*FIELDS, "geom")), "count": PAGE,
                "startIndex": start})
    n = len(json.loads(body)["features"])
    if n == 0:
        raise SystemExit(f"page {start}: no polygons")
    part = out.with_name(out.name + ".part")
    part.write_bytes(gzip.compress(body, 6))
    part.replace(out)
    return start


def download(work: Path, total: int, workers: int) -> Path:
    pages = work / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    starts = range(0, total, PAGE)
    todo = [s for s in starts if not (pages / f"{s:08d}.json.gz").exists()]
    print(f"download: {total:,} polygons in {len(starts)} pages, {len(todo)} to fetch", flush=True)
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(lambda s: fetch_page(pages, s), todo), 1):
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} pages, {time.monotonic() - t0:.0f} s", flush=True)
    return pages


def grid() -> tuple[rasterio.Affine, int, int]:
    """The 10 m grid over Victoria in EPSG:3111, on whole kilometres."""
    w, s, e, n = Transformer.from_crs(4326, evc.EPSG, always_xy=True).transform_bounds(*VICTORIA_LONLAT)
    w, s, e, n = math.floor(w / 1000) * 1000, math.floor(s / 1000) * 1000, math.ceil(e / 1000) * 1000, \
        math.ceil(n / 1000) * 1000
    return from_origin(w, n, evc.CELL_M, evc.CELL_M), int((e - w) / evc.CELL_M), int((n - s) / evc.CELL_M)


def bucket(work: Path, pages: Path, total: int, transform, width: int, height: int) -> dict:
    """Each polygon, as WKB with its EVC, into the file of every tile its bounding box touches; the EVC table."""
    tiles = work / "tiles"
    done = work / "tiles.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    if tiles.exists():
        shutil.rmtree(tiles)
    tiles.mkdir(parents=True)
    x0, y0 = transform.c, transform.f
    span = TILE * evc.CELL_M
    nx, ny = math.ceil(width / TILE), math.ceil(height / TILE)
    files: dict[tuple[int, int], object] = {}
    ids: set[str] = set()
    table: dict[int, tuple[str, str, str]] = {}
    burnt = 0
    t0 = time.monotonic()
    paths = sorted(pages.glob("*.json.gz"))
    try:
        for i, path in enumerate(paths, 1):
            for f in json.loads(gzip.decompress(path.read_bytes()))["features"]:
                ids.add(f["id"])
                p = f["properties"]
                number = int(p["evc"] or 0)
                if number <= 0 or not f.get("geometry"):
                    continue  # five slivers have EVC 0 and no name
                names = tuple((p.get(k) or "").strip() for k in FIELDS[1:])
                if table.setdefault(number, names) != names:
                    raise SystemExit(f"EVC {number} has two names: {table[number]} and {names}")
                g = shapely.geometry.shape(f["geometry"])
                if g.is_empty:
                    continue
                gw, gs, ge, gn = g.bounds
                if gw < x0 or ge > x0 + width * evc.CELL_M or gn > y0 or gs < y0 - height * evc.CELL_M:
                    raise SystemExit(f"{f['id']} lies outside the grid: {g.bounds}")
                blob = shapely.to_wkb(g)
                record = HEADER.pack(number, len(blob)) + blob
                for tj in range(int((gw - x0) // span), min(int((ge - x0) // span), nx - 1) + 1):
                    for ti in range(int((y0 - gn) // span), min(int((y0 - gs) // span), ny - 1) + 1):
                        fh = files.get((ti, tj))
                        if fh is None:
                            fh = files[ti, tj] = open(tiles / f"{ti:03d}_{tj:03d}.bin", "ab")
                        fh.write(record)
                burnt += 1
            if i % 50 == 0 or i == len(paths):
                print(f"  bucketed {i}/{len(paths)} pages, {len(ids):,} polygons, {time.monotonic() - t0:.0f} s",
                      flush=True)
    finally:
        for fh in files.values():
            fh.close()
    if len(ids) != total:
        raise SystemExit(f"{len(ids):,} distinct polygons downloaded, but the service holds {total:,}: the layer "
                         "changed while paging, or a page is missing. Delete work/ and run again")
    out = {"polygons": len(ids), "burnt": burnt, "tiles": len(files),
           "table": {str(k): v for k, v in sorted(table.items())}}
    done.write_text(json.dumps(out), encoding="utf-8")
    return out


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
               "crs": f"EPSG:{evc.EPSG}", "transform": transform, "nodata": evc.NO_DATA, "tiled": True,
               "blockxsize": 512, "blockysize": 512, "compress": "DEFLATE", "BIGTIFF": "YES"}
    t0 = time.monotonic()
    tiles = sorted((work / "tiles").glob("*.bin"))
    with rasterio.open(flat, "w", **profile) as dst:
        for i, path in enumerate(tiles, 1):
            ti, tj = (int(v) for v in path.stem.split("_"))
            window = Window(tj * TILE, ti * TILE, min(TILE, width - tj * TILE), min(TILE, height - ti * TILE))
            cells = rasterio.features.rasterize(read_tile(path), out_shape=(window.height, window.width),
                                                transform=rasterio.windows.transform(window, transform),
                                                fill=evc.NO_DATA, dtype="uint16")
            dst.write(cells, 1, window=window)
            if i % 25 == 0 or i == len(tiles):
                print(f"  burnt {i}/{len(tiles)} tiles, {time.monotonic() - t0:.0f} s", flush=True)
    part = out.with_name(out.name + ".part")
    print(f"writing {out.name}", flush=True)
    rasterio.shutil.copy(flat, part, driver="COG", COMPRESS="DEFLATE", BLOCKSIZE=512, OVERVIEW_RESAMPLING="NEAREST",
                         NUM_THREADS="ALL_CPUS", BIGTIFF="IF_SAFER")
    part.replace(out)
    flat.unlink()


def check(pages: Path, cog: Path, n: int = 2000, seed: int = 0) -> int:
    """A point well inside each of n polygons (at least 15 m from its edge) must read the polygon's EVC."""
    rng = np.random.default_rng(seed)
    paths = sorted(pages.glob("*.json.gz"))
    picks = []
    for path in rng.choice(paths, size=min(len(paths), 40), replace=False):
        feats = [f for f in json.loads(gzip.decompress(Path(path).read_bytes()))["features"]
                 if (f["properties"]["evc"] or 0) > 0]
        for f in rng.choice(feats, size=min(len(feats), n // 40), replace=False):
            g = shapely.geometry.shape(f["geometry"])
            inner = g.buffer(-15)
            if not inner.is_empty:
                p = inner.representative_point()
                picks.append((p.x, p.y, int(f["properties"]["evc"])))
    with rasterio.open(cog) as src:
        got = np.array([v[0] for v in src.sample([(x, y) for x, y, _ in picks])])
    want = np.array([e for _, _, e in picks])
    bad = int((got != want).sum())
    if bad:
        raise SystemExit(f"{bad} of {len(picks)} polygons read another EVC in the grid")
    return len(picks)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path, help="the mirror folder to write into")
    ap.add_argument("--workers", type=int, default=2, help="requests at once (default 2: it's a public service)")
    ap.add_argument("--keep", action="store_true", help="keep the work folder (pages and tiles)")
    args = ap.parse_args(argv)
    args.folder.mkdir(parents=True, exist_ok=True)
    work = args.folder / "work"
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    total = matched()
    pages = download(work, total, args.workers)
    transform, width, height = grid()
    print(f"bucket: grid {width:,} x {height:,} cells at {evc.CELL_M:g} m", flush=True)
    summary = bucket(work, pages, total, transform, width, height)
    out = args.folder / f"{NAME}.tif"
    if not out.exists():
        burn(work, out, transform, width, height)
    checked = check(pages, out)
    table = out.with_suffix(".csv")
    with open(table.with_name(table.name + ".part"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["evc", "name", "group", "subgroup"])
        for number, names in summary["table"].items():
            w.writerow([number, *names])
    table.with_name(table.name + ".part").replace(table)
    page_bytes = sum(p.stat().st_size for p in pages.glob("*.json.gz"))
    record = {
        "source": f"{evc.WFS} ({evc.LAYER})", "metadata": evc.METADATA, "licence": evc.ATTRIBUTION.licence,
        "credit": evc.ATTRIBUTION.line(), "polygons": summary["polygons"], "burnt": summary["burnt"],
        "evcs": len(summary["table"]), "pages_gzip_bytes": page_bytes, "grid": [width, height],
        "cell_m": evc.CELL_M, "epsg": evc.EPSG, "cog": out.name, "cog_bytes": out.stat().st_size,
        "cog_sha256": sha256(out), "csv_bytes": table.stat().st_size, "csv_sha256": sha256(table),
        "polygons_checked": checked, "started": started,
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
