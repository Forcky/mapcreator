"""Tasmania's LiDAR project DEMs, read from a local folder of tiles (`tas_lidar_projects`).

Land Tasmania has flown about 50 LiDAR projects since the statewide 2 m DEM's 2021 release: Kingborough 2022, Hobart
City 2023/24, the Launceston 2024 projects, Deloraine, Westbury and Great Lake 2026 among them. The 2026-08-07 release
holds those finished before it on its 2 m grid; a project's own DEM is 1 m, so it adds detail there, and a project
finished after the release adds its survey. They're delivered only as ICSM ELVIS orders (elevation.fsdf.org.au), by
email, as zipped tiles. A build can't place an order, so a copy is ordered by hand, unzipped into one folder per
project, and read from there:

    <tas_lidar_projects>/
        Kingborough 2022/           named as theLIST's LiDAR index names the project (PROJ_NAME), in any case or
            ...tiles...             punctuation ("hobart-city-2023-24" finds "Hobart City 2023/24"); sub-folders
        Hobart City 2023-24/        are fine, as the zips nest them
            ...tiles...
            source.json             optional: anything the index doesn't say, or says wrongly (below)

Tiles are GeoTIFF (`.tif`, `.tiff`) or ESRI ASCII grid (`.asc`), the DEM products ELVIS delivers. ELVIS also offers an
ECW mosaic of some projects (Hobart City); GDAL as shipped with rasterio has no ECW driver, so order the tiles. A
project's tiles must share one grid (cell size and alignment) and one CRS: tiles that don't are left out and listed in
the folder's scan (`scan.json` in its cache). The CRS comes from each tile (a GeoTIFF's own, an ASC's `.prj` beside
it); a tile without one takes `source.json`'s `epsg`, and one with neither is left out. Newer projects are on GDA2020
(MGA2020 zone 55, EPSG:7855), about 1.5 m from the GDA94 grid builds work on (EPSG:28355): pyproj moves between them.

`source.json` (all optional): `name` (the project's name in the index, if the folder's doesn't match it),
`completed` (ISO date), `points_per_m2`, `vertical_95_m` (stated vertical accuracy at 95% confidence, metres) and
`epsg`. Its values win over the index's; a project the index doesn't list needs `completed` and one of the other two.

The folder is read like `BlockRaster` reads a COG: in blocks of `BLOCK` cells on the project's own grid, only those a
corridor touches, each cached on disk as .npy (keyed by the folder's path and its files' names, sizes and times, so a
re-delivered project is read again).

LICENCE: CC BY 4.0. The Department of Natural Resources and Environment Tasmania (NRE Tas) confirmed in writing
(December 2026) that all of Tasmania's LiDAR data downloaded through ELVIS is released under CC BY 4.0, the
project-based point clouds and DEM tiles included, and that tracks may be derived from it for any purpose with the
credit "Tracks derived from LiDAR data from the Department of Natural Resources and Environment Tasmania, © State of
Tasmania" (`docs/data-sources.md`, "Newer LiDAR surveys"). theLIST's index itself is still CC BY 3.0 AU. The setting
stays empty in production for now.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
import shapely
from pyproj import CRS, Transformer
from rasterio.windows import Window

from mapcreator.providers import cache as cache_io
from mapcreator.providers.base import Attribution
from mapcreator.providers.raster import GDAL_ENV, BlockRaster

log = logging.getLogger(__name__)

SUFFIXES = (".tif", ".tiff", ".asc")
SIDECAR = "source.json"
REGION_EPSG = 28355  # the Tasmanian region's grid (GDA94 / MGA55)
BLOCK = 256  # cells a block side: 256 m at 1 m, well over the seams' feather (`elevation.FEATHER_M`)
SCAN_VERSION = 1
ALIGN_TOL = 0.01  # a tile's origin may sit this far off the project's grid, in cells


def attribution(name: str) -> Attribution:
    """The credit for one project used in a track: "Kingborough 2022 LiDAR DEM: © State of Tasmania, CC BY 4.0 (...)".
    NRE Tas's own sentence ("Tracks derived from LiDAR data from ...") is on the statewide DEM's line, which a track
    using a project always has too (`elevation.TasElevation.attributions`), so it isn't repeated on every project's.
    ATTRIBUTION.txt marks the changes for every source at once."""
    return Attribution(
        dataset=f"{name} LiDAR DEM",
        holder="© State of Tasmania",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    )


class NoTiles(ValueError):
    """A project folder with no tile a build can read."""


def _epsg(ds, fallback: int | None) -> int | None:
    if ds.crs is None:
        return fallback
    epsg = ds.crs.to_epsg()
    if epsg is None:  # an ASC's .prj is ESRI WKT, which rasterio doesn't always match to a code
        try:
            epsg = CRS.from_wkt(ds.crs.to_wkt()).to_epsg(min_confidence=50)
        except Exception:  # noqa: BLE001 - unrecognised: the tile is left out below
            epsg = None
    return epsg


def _files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file())


def _signature(folder: Path, files: list[Path], epsg: int | None) -> str:
    h = hashlib.sha256(str(folder.resolve()).encode())
    h.update(f"|{epsg}|{SCAN_VERSION}".encode())
    for p in files:
        st = p.stat()
        h.update(f"|{p.relative_to(folder).as_posix()}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def scan(folder: Path, epsg: int | None = None) -> dict:
    """Every tile's place on the project's grid: `{"epsg", "res", "x0", "y0", "width", "height", "tiles":
    [[file, col, row, width, height, nodata]], "skipped": {file: why}}`."""
    found, skipped = [], {}
    for p in _files(folder):
        rel = p.relative_to(folder).as_posix()
        try:
            with rasterio.Env(**GDAL_ENV), rasterio.open(p) as ds:
                t = ds.transform
                if abs(t.b) > 1e-12 or abs(t.d) > 1e-12:
                    skipped[rel] = "rotated grid"
                    continue
                code = _epsg(ds, epsg)
                if code is None:
                    skipped[rel] = "no CRS: add a .prj beside it, or epsg to source.json"
                    continue
                found.append((rel, code, (round(t.a, 6), round(t.e, 6)), t.c, t.f, ds.width, ds.height, ds.nodata))
        except rasterio.errors.RasterioError as e:
            skipped[rel] = f"unreadable ({e})"
    if not found:
        raise NoTiles(f"{folder.name}: no readable GeoTIFF or ASC tiles")
    # One grid: the CRS and cell size most tiles share.
    groups: dict[tuple, int] = {}
    for f in found:
        groups[(f[1], f[2])] = groups.get((f[1], f[2]), 0) + 1
    code, (rx, ry) = max(groups, key=lambda g: (groups[g], -g[1][0]))
    for f in found:
        if (f[1], f[2]) != (code, (rx, ry)):
            skipped[f[0]] = f"another grid (EPSG:{f[1]}, {f[2][0]:g} m) than the project's (EPSG:{code}, {rx:g} m)"
    mine = [f for f in found if (f[1], f[2]) == (code, (rx, ry))]
    x0, y0 = min(f[3] for f in mine), max(f[4] for f in mine)
    tiles = []
    for rel, _, _, tx, ty, w, h, nodata in mine:
        col, row = (tx - x0) / rx, (ty - y0) / ry
        if abs(col - round(col)) > ALIGN_TOL or abs(row - round(row)) > ALIGN_TOL:
            skipped[rel] = "off the project's grid"
            continue
        tiles.append([rel, int(round(col)), int(round(row)), int(w), int(h), nodata])
    return {"version": SCAN_VERSION, "epsg": int(code), "res": [rx, ry], "x0": x0, "y0": y0,
            "width": max(t[1] + t[3] for t in tiles), "height": max(t[2] + t[4] for t in tiles),
            "tiles": tiles, "skipped": skipped}


class TileMosaic(BlockRaster):
    """A folder of tiles read as one raster, in blocks on its own grid. It shares `BlockRaster`'s corridor loading
    and sampling; only where a block comes from differs (`_read_block`)."""

    def __init__(self, folder: Path, cache_dir: Path, *, epsg: int | None = None, region_epsg: int = REGION_EPSG,
                 workers: int = 4, cache_name: str = "tas_lidar"):
        # Not BlockRaster.__init__: that opens one file. The same attributes are set here from the folder's scan.
        self.folder = Path(folder)
        files = _files(self.folder)
        if not files:
            raise NoTiles(f"{self.folder.name}: no GeoTIFF or ASC tiles")
        self.source = str(self.folder)
        self.workers = workers
        self.categorical = False
        self.cache = Path(cache_dir) / cache_name / _signature(self.folder, files, epsg)
        self.cache.mkdir(parents=True, exist_ok=True)
        grid = cache_io.read_json(self.cache / "scan.json")
        if grid is None or grid.get("version") != SCAN_VERSION:
            grid = scan(self.folder, epsg)
            cache_io.write_json(self.cache / "scan.json", grid)
        if grid["skipped"]:
            log.warning("%s: %d tile(s) left out (%s)", self.folder.name, len(grid["skipped"]),
                        self.cache / "scan.json")
        self.epsg = int(grid["epsg"])
        self.res_x, self.res_y = (float(v) for v in grid["res"])
        self.x0, self.y0 = float(grid["x0"]), float(grid["y0"])
        self.width, self.height = int(grid["width"]), int(grid["height"])
        self.nodata = None
        self.block = max(BLOCK, int(np.ceil(100.0 / abs(self.res_x))))
        self.tiles = grid["tiles"]
        self.skipped = grid["skipped"]
        t = np.array([[c, r, c + w, r + h] for _, c, r, w, h, _ in self.tiles], dtype=np.int64)
        self._tc0, self._tr0, self._tc1, self._tr1 = t.T
        self.to_raster = (Transformer.from_crs(region_epsg, self.epsg, always_xy=True)
                          if self.epsg != region_epsg else None)
        self.to_region = (Transformer.from_crs(self.epsg, region_epsg, always_xy=True)
                          if self.epsg != region_epsg else None)
        self.blocks: dict[tuple[int, int], np.ndarray] = {}
        self._footprint = None

    @property
    def resolution_m(self) -> float:
        return abs(self.res_x)

    def to_region_geom(self, geom):
        if self.to_region is None:
            return geom
        return shapely.transform(geom, lambda c: np.column_stack(self.to_region.transform(c[:, 0], c[:, 1])))

    def footprint(self) -> shapely.Geometry:
        """The tiles' extent in the region's CRS (their boxes, not their data)."""
        if self._footprint is None:
            boxes = shapely.box(self.x0 + self._tc0 * self.res_x, self.y0 + self._tr1 * self.res_y,
                                self.x0 + self._tc1 * self.res_x, self.y0 + self._tr0 * self.res_y)
            self._footprint = self.to_region_geom(shapely.union_all(boxes))
        return self._footprint

    def box(self, margin: float = 0.0) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = self.footprint().bounds
        return x0 - margin, y0 - margin, x1 + margin, y1 + margin

    def has_block(self, key: tuple[int, int]) -> bool:
        bx, by = key
        return 0 <= bx <= (self.width - 1) // self.block and 0 <= by <= (self.height - 1) // self.block

    def _read_block(self, key: tuple[int, int]) -> np.ndarray:
        bx, by = key
        path = self.cache / f"{bx}_{by}.npy"
        if path.exists():
            try:
                return np.load(path)
            except (OSError, ValueError, EOFError):
                pass  # cut short by an older writer: read it again
        b = self.block
        c0, r0 = bx * b, by * b
        full = np.full((b, b), np.nan, dtype=np.float32)
        hit = np.flatnonzero((self._tc0 < c0 + b) & (self._tc1 > c0) & (self._tr0 < r0 + b) & (self._tr1 > r0))
        for i in hit:
            rel, tc, tr, w, h, nodata = self.tiles[int(i)]
            cc0, cc1 = max(c0, tc), min(c0 + b, tc + w)
            rr0, rr1 = max(r0, tr), min(r0 + b, tr + h)
            with rasterio.Env(**GDAL_ENV), rasterio.open(self.folder / rel) as ds:
                raw = ds.read(1, window=Window(cc0 - tc, rr0 - tr, cc1 - cc0, rr1 - rr0))
            arr = raw.astype(np.float32)
            if nodata is not None:
                arr[raw == nodata] = np.nan
            arr[arr < -1000] = np.nan
            dst = full[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0]
            np.copyto(dst, arr, where=np.isfinite(arr))  # where two tiles overlap, either's data fills
        cache_io.save_npy(path, full)
        return full


@dataclass
class Project:
    """One project's folder, and what is known of its survey."""

    folder: Path
    mosaic: TileMosaic
    sidecar: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        """The name it's looked up by in the index: `source.json`'s, else the folder's."""
        return str(self.sidecar.get("name") or self.folder.name)

    def signature(self) -> str:
        return f"{self.folder.name}:{self.mosaic.cache.name}:{json.dumps(self.sidecar, sort_keys=True)}"


def _sidecar(folder: Path) -> dict:
    path = folder / SIDECAR
    if not path.exists():
        return {}
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{folder.name}/{SIDECAR} can't be read: {e}") from e
    if not isinstance(got, dict):
        raise ValueError(f"{folder.name}/{SIDECAR} isn't a JSON object")
    if got.get("completed"):
        dt.date.fromisoformat(str(got["completed"]))  # fail early on a malformed date
    return got


def discover(root: Path, cache_dir: Path, *, region_epsg: int = REGION_EPSG) -> list[Project]:
    """Each project folder under `root` that has tiles, by folder name."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"tas_lidar_projects: {root} isn't a folder")
    out = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        side = _sidecar(folder)
        try:
            mosaic = TileMosaic(folder, cache_dir, epsg=side.get("epsg"), region_epsg=region_epsg)
        except NoTiles as e:
            log.warning("LiDAR project left out: %s", e)
            continue
        out.append(Project(folder, mosaic, side))
    return out
