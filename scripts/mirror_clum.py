"""Mirror ABARES' Catchment Scale Land Use of Australia (CLUM, Update December 2023 v2) for the build worker
(`providers/abares/clum.py`).

    python scripts/mirror_clum.py D:/mirror/clum

Then point the worker at the COG it writes (`clum_source` in config.local.toml, or `MAPCREATOR_CLUM`). Run it from a
host that may reach agriculture.gov.au, not from the worker: the worker reads the file and needs no egress for it.
Once is enough: ABARES updates CLUM every year or two, under a new file name.

It downloads `clum_50m_2023_v2.zip` (158,077,503 bytes, CC BY 4.0) into the folder, checks its size, takes the
GeoTIFF out of it (EPSG:3577, 50 m, UInt16 ALUM v8 codes, no data 65535), and writes it as a cloud-optimised GeoTIFF
(`clum_50m_2023_v2_3577.tif`, deflated, 512 px blocks, nearest-neighbour overviews), checking a grid of cells
against the source, and `clum_50m_2023_v2_3577.json` beside it with the sizes, SHA-256 sums and source. Each file is
written as `.part` and moved into place when complete, so a build never reads half of one. `--zip` uses a zip
already downloaded instead.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import rasterio
import rasterio.shutil
from rasterio.windows import Window

from mapcreator.providers.abares import clum

COG = "clum_50m_2023_v2_3577.tif"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, out: Path, size: int) -> None:
    part = out.with_name(out.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "mapcreator mirror_clum"})
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    got = part.stat().st_size
    if got != size:
        part.unlink()
        raise SystemExit(f"{url}: got {got:,} bytes, expected {size:,}; the published file has changed, check it")
    part.replace(out)


def same_cells(a: Path, b: Path, n: int = 24) -> int:
    """Compare an n x n grid of 256-cell windows of two rasters; the number of windows compared."""
    with rasterio.open(a) as src, rasterio.open(b) as dst:
        if (src.shape, src.crs, src.transform) != (dst.shape, dst.crs, dst.transform):
            raise SystemExit("the COG's grid differs from the source's")
        h, w = src.shape
        for r in np.linspace(0, h - 256, n).astype(int):
            for c in np.linspace(0, w - 256, n).astype(int):
                win = Window(int(c), int(r), 256, 256)
                if not np.array_equal(src.read(1, window=win), dst.read(1, window=win)):
                    raise SystemExit(f"the COG differs from the source at row {r}, column {c}")
    return n * n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path, help="the mirror folder to write into")
    ap.add_argument("--zip", type=Path, help="a copy of clum_50m_2023_v2.zip already downloaded")
    args = ap.parse_args(argv)
    args.folder.mkdir(parents=True, exist_ok=True)
    zipped = args.zip or args.folder / Path(clum.URL).name
    if not zipped.exists():
        print(f"downloading {clum.URL}", flush=True)
        download(clum.URL, zipped, clum.ZIP_BYTES)
    if zipped.stat().st_size != clum.ZIP_BYTES:
        raise SystemExit(f"{zipped}: {zipped.stat().st_size:,} bytes, expected {clum.ZIP_BYTES:,}")
    out = args.folder / COG
    with tempfile.TemporaryDirectory(dir=args.folder) as tmp:
        with zipfile.ZipFile(zipped) as z:
            src = Path(z.extract(clum.RASTER, tmp))
        with rasterio.open(src) as ds:
            if ds.crs.to_epsg() != clum.EPSG or ds.dtypes[0] != "uint16" or ds.nodata != clum.NO_DATA:
                raise SystemExit(f"unexpected raster: {ds.crs}, {ds.dtypes[0]}, no data {ds.nodata}")
        part = out.with_name(out.name + ".part")
        print(f"writing {out.name}", flush=True)
        rasterio.shutil.copy(src, part, driver="COG", COMPRESS="DEFLATE", BLOCKSIZE=512,
                             OVERVIEW_RESAMPLING="NEAREST", NUM_THREADS="ALL_CPUS", BIGTIFF="IF_SAFER")
        checked = same_cells(src, part)
        part.replace(out)
    record = {
        "source": clum.URL, "licence": clum.ATTRIBUTION.licence, "credit": clum.ATTRIBUTION.line(),
        "zip_bytes": zipped.stat().st_size, "zip_sha256": sha256(zipped),
        "cog": out.name, "cog_bytes": out.stat().st_size, "cog_sha256": sha256(out),
        "windows_checked": checked, "written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    meta = out.with_suffix(".json")
    meta.with_name(meta.name + ".part").write_text(json.dumps(record, indent=1), encoding="utf-8")
    meta.with_name(meta.name + ".part").replace(meta)
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
