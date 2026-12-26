"""NSW Spatial Services' statewide 5 m DEM, which also covers the ACT, where GA's 5 m LiDAR has holes.

A bare-earth grid (AHD, made in February 2020) "produced from a combination of 1m and 2m resolution LiDAR DEMs and
5m resolution Photogrammetric DEMs", +/-0.9 m vertical and +/-1.25 m horizontal at 95% on open ground. GA's 5 m has
nothing at Mount Panorama, in Canberra, in the Blue Mountains around Katoomba or on the Putty Road.

It's read from the open download on Spatial Services' portal: one zip per 1:100,000 sheet (half a degree square,
150 to 310 MB, 65 GB for the state), each an ASCII grid in its own MGA zone. A sheet is fetched the first time a road
needs it and kept as it came; a tiled copy beside it, the same heights, is what tiles are cut from. Only the sheets
used last are kept (`make_room`): the tiles a road was cut into stay, so building it again needs no sheet. NSW's finer 1 m
and 2 m LiDAR DEMs are only distributed through ELVIS orders, which a build can't place.

Licence: the metadata in every zip says Spatial Services "has applied the Creative Commons Attribution 3.0 Australia
Licence", credited "© Department Customer Service", with two terms of its own. Derived products must "clearly mark
the date that any extractions ... occurred": the credit does, by the day the sheet was fetched. And its intellectual
property "should only be loaded on any external cloud platforms if [it] remains unchanged, maintained and
preserved". That's read here as being about copies of NSW's own data: the sheets are never altered or published, and
a track is a derived product, which the licence allows in any format. NSW hasn't been asked to confirm that reading;
the maintainer chose to go ahead on it (26 Dec 2026). If NSW says otherwise, take `NswDem5m` out of
`providers.ga.dem_5m.fine_sources`: nothing else depends on it.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import shapely

from mapcreator.providers.base import Attribution
from mapcreator.providers.nsw.dem_5m_sheets import SHEET_DEG, sheets
from mapcreator.providers.tiled import Fetcher, TiledDem

log = logging.getLogger(__name__)

URL = "https://portal.spatial.nsw.gov.au/download/dem/{zone}/{name}.zip"
CRS = 4283  # GDA94 lon/lat, as the sheets' edges are
CELL_DEG = 0.00005  # about 5 m
TILE_DEG = 0.02  # 25 to a sheet's side, so a tile is always within one sheet
EXTENT_LONLAT = (141.0, -37.5, 154.0, -28.0)
# A sheet's grid can stop a cell or two short of its edge, where the next sheet starts: that far is closed with the
# nearest height, or a road crossing from sheet to sheet would drop to DEM-S for a cell.
SEAM_CELLS = 3
GB = 1_000_000_000
# The most the sheets take up, about six with their copies; the oldest go first. One used within the hour is never
# removed, since a build may be reading it, so a road across many sheets can go over this for as long as it takes.
MOST_KEPT = 3 * GB
IN_USE_S = 3600.0
# A sheet isn't fetched unless this much stays free on the disk, which the worker's system may share.
LEAVE_FREE = 3 * GB
SHEET_ROOM = 0.7 * GB  # the largest zip (309 MB) and its copy


def download(url: str, path: Path, *, user_agent: str = "mapcreator") -> None:
    """A whole file, moved into place only once all of it has come."""
    import httpx

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f, httpx.stream("GET", url, timeout=60, headers={"User-Agent": user_agent}) as r:
            r.raise_for_status()
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
            size = f.tell()
        if size != int(r.headers.get("content-length", size)):
            raise RuntimeError(f"{path.name} stopped at {size} bytes of {r.headers['content-length']}")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def tiled_copy(archive: Path, name: str, out: Path) -> None:
    """The sheet's grid as a tiled GeoTIFF with the same heights: an ASCII grid can only be read from its top."""
    import rasterio
    from rasterio.shutil import copy

    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tif")
    os.close(fd)
    try:
        with rasterio.open(f"zip://{archive}!{name}.asc") as src:
            copy(src, tmp, driver="GTiff", tiled="YES", blockxsize=512, blockysize=512, compress="DEFLATE",
                 predictor=3, zlevel=1)
        os.replace(tmp, out)
    finally:
        Path(tmp).unlink(missing_ok=True)


def make_room(folder: Path) -> None:
    """Remove the sheets used longest ago until another fits, and refuse if it still doesn't."""
    folder.mkdir(parents=True, exist_ok=True)
    kept = {}  # each sheet's files: a zip, its copy, or what a killed download left
    for f in folder.iterdir():
        try:
            st = f.stat()
        except FileNotFoundError:
            continue  # another build's, just moved into place or removed
        kept.setdefault(f if f.suffix not in (".zip", ".tif") or f.name[0] == "." else f.stem, []).append((f, st))
    total = sum(st.st_size for files in kept.values() for _, st in files)
    # A zip keeps the day it was fetched as its time, so the copy's time says when the sheet was last used.
    for files in sorted(kept.values(), key=lambda files: max(st.st_mtime for _, st in files)):
        fits = total + SHEET_ROOM <= MOST_KEPT and shutil.disk_usage(folder).free >= LEAVE_FREE + SHEET_ROOM
        if fits or max(st.st_mtime for _, st in files) > time.time() - IN_USE_S:
            break
        for f, st in files:
            f.unlink(missing_ok=True)
            total -= st.st_size
        log.info("removed NSW's 5 m DEM sheet %s from the cache to make room", files[0][0].stem)
    free = shutil.disk_usage(folder).free
    if free < LEAVE_FREE + SHEET_ROOM:
        raise RuntimeError(f"no room for another NSW 5 m DEM sheet: {free / GB:.1f} GB free on the disk")


def close_seam(a: np.ndarray, *, west: bool, east: bool, south: bool, north: bool) -> np.ndarray:
    """Fill the outermost `SEAM_CELLS` rows and columns that lie on a sheet's edge from the ones inside them."""
    for wanted, view in ((west, a.T), (east, a.T[::-1]), (north, a), (south, a[::-1])):
        if wanted:
            for k in range(SEAM_CELLS - 1, -1, -1):
                view[k] = np.where(np.isfinite(view[k]), view[k], view[k + 1])
    return a


class NswDem5m(TiledDem):
    def __init__(self, cache_dir: Path, region_epsg: int, *, fetch: Fetcher | None = None,
                 get: Callable[[str, Path], None] = download):
        super().__init__(cache_dir, region_epsg, name="nsw_dem_5m_sheets", crs=CRS, cell=CELL_DEG, tile=TILE_DEG,
                         fetch=fetch or self._cut, resolution_m=5.0, attribution=self._credit(None),
                         extent_lonlat=EXTENT_LONLAT)
        self.sheet_dir = self.cache / "sheets"
        self._get = get
        self._lock = threading.Lock()  # tiles are cut a few at a time, and share a sheet

    @staticmethod
    def _credit(extracted: str | None) -> Attribution:
        when = f", data extracted {extracted}" if extracted else ""
        return Attribution(
            dataset="NSW 5 metre Digital Elevation Model",
            holder=f"© Department Customer Service (NSW Spatial Services){when}",
            licence="CC BY 3.0 AU",
            licence_url="https://creativecommons.org/licenses/by/3.0/au/",
            note="The track's ground is derived from it.",
        )

    def covers(self, lon_min: float, lat_min: float, lon_max: float, lat_max: float) -> bool:
        """Only roads that may be in NSW or the ACT: a border sheet is a big download for a road across the Murray."""
        from mapcreator.regions import states

        return (super().covers(lon_min, lat_min, lon_max, lat_max)
                and bool(states.NSW.intersects(shapely.box(lon_min, lat_min, lon_max, lat_max))))

    @staticmethod
    def _sheet_of(w: float, s: float) -> tuple[int, int]:
        """The sheet a tile is in, from its south-west corner."""
        half = TILE_DEG / 2
        return math.floor((w + half) / SHEET_DEG), math.floor((s + half) / SHEET_DEG)

    def _sheet(self, name: str, zone: int) -> Path:
        tif, archive = self.sheet_dir / f"{name}.tif", self.sheet_dir / f"{name}.zip"
        with self._lock:
            if tif.exists():
                os.utime(tif)  # used now (`make_room`)
            else:
                if not archive.exists():
                    make_room(self.sheet_dir)
                    log.info("fetching NSW's 5 m DEM sheet %s", name)
                    self._get(URL.format(zone=zone, name=name), archive)
                try:
                    tiled_copy(archive, name, tif)
                except Exception:
                    archive.unlink(missing_ok=True)  # a damaged zip is asked for again
                    raise
        return tif

    def _cut(self, bbox: tuple[float, float, float, float], size: int) -> np.ndarray:
        import rasterio
        from rasterio.transform import from_origin
        from rasterio.warp import Resampling, reproject

        w, s, e, n = bbox
        out = np.full((size, size), np.nan, dtype=np.float32)
        col, row = self._sheet_of(w, s)
        found = sheets().get((col, row))
        if found is None:
            return out  # the sea, or another state
        zone, name = found
        with rasterio.open(self._sheet(name, zone)) as src:
            reproject(rasterio.band(src, 1), out, src_nodata=src.nodata, dst_nodata=np.nan, dst_crs=f"EPSG:{CRS}",
                      dst_transform=from_origin(w, n, CELL_DEG, CELL_DEG), resampling=Resampling.bilinear)
        near = TILE_DEG / 2
        return close_seam(out, west=w - col * SHEET_DEG < near, east=(col + 1) * SHEET_DEG - e < near,
                          south=s - row * SHEET_DEG < near, north=(row + 1) * SHEET_DEG - n < near)

    def _tile(self, key: tuple[int, int]) -> tuple[np.ndarray, date]:
        """A tile, dated by when its sheet was fetched rather than when it was cut from it."""
        path = self.cache / f"{key[0]}_{key[1]}.npy"
        new = not path.exists()
        arr, when = super()._tile(key)
        found = sheets().get(self._sheet_of(key[0] * self.tile, key[1] * self.tile))
        archive = self.sheet_dir / f"{found[1]}.zip" if found else None
        if new and archive is not None and archive.exists():
            fetched = archive.stat().st_mtime
            os.utime(path, (fetched, fetched))
            when = date.fromtimestamp(fetched)
        return arr, when

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        n = super().load_corridor(line_xy, buffer_m)
        self.attribution = self._credit(self.first_extracted())
        return n
