"""Write `providers/copernicus/snow_line.py`'s table: how high up snow lies in Australia's high country, by month, from
ten years of Sentinel-2 satellite pictures.

    python scripts/make_snow_line.py WORK_DIR [AREA ...]

For development only: a build never fetches a satellite picture. It's run again only to change the years, the areas or the
method. It reads about 14,000 small windows of cloud-optimised files, half a minute for each area; each area's are kept in WORK_DIR,
so it can be stopped and run again. With areas named, it measures those and stops.

For each area it reads the scene classification (SCL) of every Sentinel-2 pass from April to November of YEARS, on an 80 m
grid (Copernicus Sentinel data, from the public `sentinel-cogs` bucket), with the ground's height (Copernicus DEM GLO-30)
and its land cover (ESA WorldCover 2021, CC BY 4.0), which only sort the pixels. Open ground alone is counted: trees hide
the snow under them. On each day with at least 40% of a 50 m step of height in clear sight, the share of it classed as snow
is taken; then the mean of a month's days. What the lowest ground shows (salt, pale rock, bright roofs) is taken off.

One curve is fitted to all of it: share = 1 / (1 + exp(-(height - middle - higher) / scale)), with a `middle` for each
area (July and August), `higher` for each other month, one set for Tasmania and one for the mainland, and one `scale`.
April has too little snow to fit and is left out of the table, with December to March.
"""

from __future__ import annotations

import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds
from scipy.optimize import least_squares

SENTINEL = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
DEM = "https://copernicus-dem-30m.s3.amazonaws.com/{0}/{0}.tif"
COVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"
YEARS, MONTHS, CELL_M = range(2017, 2027), range(4, 12), 80.0
STEP_M = 50
TREES, TOWN, WATER = 10, 50, 80  # WorldCover's classes that aren't counted
CLEAR, SNOW = (2, 4, 5, 6, 7, 11), 11  # SCL's
# name: its middle, half its width (km), and the Sentinel-2 tile it's in. Four more were tried and left out: Baw Baw and
# Lake Mountain are nearly all forest, and Oberon and Mount Canobolas too low to show a line.
AREAS = {
    "Kosciuszko": (148.33, -36.42, 14, "55HFV"), "Kiandra": (148.48, -35.85, 14, "55HFA"),
    "Brindabella Range": (148.80, -35.55, 12, "55HFA"), "Mount Hotham": (147.18, -36.97, 14, "55HEV"),
    "Bogong High Plains": (147.30, -36.75, 12, "55HEV"), "Mount Buller": (146.45, -37.17, 10, "55HDU"),
    "Barrington Tops": (151.45, -31.95, 14, "56HLK"), "New England": (151.67, -30.25, 16, "56JLM"),
    "kunanyi / Mount Wellington": (147.22, -42.90, 9, "55GEN"), "Ben Lomond": (147.67, -41.50, 11, "55GEQ"),
    "Cradle Mountain": (145.96, -41.68, 11, "55GDP"), "Central Plateau": (146.65, -41.85, 15, "55GDP"),
    "Mount Field": (146.58, -42.67, 10, "55GDN"), "Hartz Mountains": (146.76, -43.23, 9, "55GDN"),
    "West Coast Range": (145.60, -41.95, 14, "55GCP"),
}
MODULE = Path(__file__).resolve().parents[1] / "src/mapcreator/providers/copernicus/snow_line.py"
GDAL = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "4", "GDAL_HTTP_RETRY_DELAY": "1"}


def read(url: str, crs: int, grid, size: int, how: Resampling, dtype: str) -> np.ndarray:
    with (rasterio.Env(**GDAL), rasterio.open(f"/vsicurl/{url}") as src,
          WarpedVRT(src, crs=crs, transform=grid, width=size, height=size, resampling=how) as v):
        return v.read(1).astype(dtype)


def tiles(box, step: int, name) -> list[str]:
    """The names of the `step` degree tiles a lon/lat box touches."""
    w, s, e, n = (math.floor(v / step) * step for v in box)
    return [name(-y, x) for y in range(s, n + 1, step) for x in range(w, e + 1, step)]


def mosaic(urls: list[str], *grid) -> np.ndarray:
    out = read(urls[0], *grid)
    for url in urls[1:]:
        more = read(url, *grid)
        out = np.where(out == 0, more, out)
    return out


def folders(client: httpx.Client, prefix: str) -> list[str]:
    r = client.get(SENTINEL, params={"list-type": "2", "prefix": prefix, "delimiter": "/"})
    r.raise_for_status()
    return [p for p in re.findall(r"<Prefix>([^<]+)</Prefix>", r.text) if p != prefix]


def measure(name: str, path: Path) -> None:
    """Fetch an area's heights, land cover and scene classes onto one grid."""
    lon, lat, half_km, tile = AREAS[name]
    zone, band, square = int(tile[:2]), tile[2], tile[3:]
    crs, half = 32700 + zone, half_km * 1000
    (e,), (n,) = transform(4326, crs, [lon], [lat])
    grid = from_origin(round((e - half) / CELL_M) * CELL_M, round((n + half) / CELL_M) * CELL_M, CELL_M, CELL_M)
    size = int(2 * half / CELL_M)
    box = transform_bounds(crs, 4326, grid.c, grid.f - size * CELL_M, grid.c + size * CELL_M, grid.f)
    on = (crs, grid, size)
    height = mosaic([DEM.format(t) for t in tiles(box, 1, "Copernicus_DSM_COG_10_S{:02d}_00_E{:03d}_00_DEM".format)],
                    *on, Resampling.average, "f4")
    cover = mosaic([COVER.format(t) for t in tiles(box, 3, "S{:02d}E{:03d}".format)], *on, Resampling.mode, "u1")
    with httpx.Client(timeout=60, transport=httpx.HTTPTransport(retries=4)) as client, ThreadPoolExecutor(12) as pool:
        months = [f"sentinel-s2-l2a-cogs/{zone}/{band}/{square}/{y}/{m}/" for y in YEARS for m in MONTHS]
        days: dict[str, str] = {}
        for scene in sum(pool.map(lambda p: folders(client, p), months), []):
            days.setdefault(re.search(r"_(\d{8})_", scene)[1], scene)  # one a day

        def classes(scene: str) -> np.ndarray | None:
            try:
                return read(f"{SENTINEL}{scene}SCL.tif", *on, Resampling.nearest, "u1")
            except rasterio.errors.RasterioError:  # a few scenes were never written
                return None

        got = {d: a for d, a in zip(days, pool.map(classes, days.values())) if a is not None}
    np.savez_compressed(path, height=height, cover=cover, day=np.array(list(got)), scl=np.array(list(got.values()), "u1"))
    print(f"{name}: {len(got)} days", flush=True)


def shares(path: Path) -> np.ndarray:
    """(height, month, share under snow, days) for each step of height and month with 8 days or more."""
    d = np.load(path)
    height, cover = d["height"], d["cover"]
    month = np.array([int(x[4:6]) for x in d["day"]])
    counted = ~np.isin(cover, (TREES, TOWN, WATER)) & (height > 0)
    step = (height // STEP_M).astype(int)
    flat, rows = d["scl"].reshape(len(month), -1), []
    for k in np.unique(step[counted]):
        cells = np.flatnonzero((counted & (step == k)).ravel())
        if len(cells) < 25:
            continue
        seen = flat[:, cells]
        clear, snow = np.isin(seen, CLEAR).sum(axis=1), (seen == SNOW).sum(axis=1)
        for m in MONTHS:
            q = (clear >= 0.4 * len(cells)) & (month == m)
            if q.sum() >= 8:
                rows.append(((k + 0.5) * STEP_M, m, np.mean(snow[q] / clear[q]), q.sum()))
    out = np.array(rows)
    low = out[out[:, 0] < max(900, out[:, 0].min() + 150)]
    for m in MONTHS:
        ground = low[low[:, 1] == m, 2]
        always = float(np.median(ground)) if len(ground) else 0.03
        q = out[:, 1] == m
        out[q, 2] = np.clip((out[q, 2] - always) / (1 - always), 0, 1)
    return out[out[:, 0] >= 900]


def fit(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The areas' middles, how much higher each of MONTHS is on the mainland and in Tasmania, and the scale."""
    names = list(data)
    tasmania = np.array([AREAS[n][1] < -40 for n in names])
    free = [m for m in MONTHS if m not in (7, 8)]

    def unpack(v):
        higher = np.zeros((2, 12))
        higher[:, [m - 1 for m in free]] = v[len(names):-1].reshape(2, -1)
        return v[:len(names)], higher, v[-1]

    def off(v):
        middle, higher, scale = unpack(v)
        return np.concatenate([
            (1 / (1 + np.exp(-(r[:, 0] - middle[i] - higher[int(tasmania[i]), r[:, 1].astype(int) - 1]) / scale)) - r[:, 2])
            * np.sqrt(np.minimum(r[:, 3], 40)) for i, r in enumerate(data.values())])

    n = len(free)
    start = [1500.0] * len(names) + [900, 500, 150, 200, 500, 800] * 2 + [140.0]
    found = least_squares(off, start, bounds=([800] * len(names) + [0] * 2 * n + [50], [2300] * len(names) + [2000] * 2 * n + [300]))
    middle, higher, scale = unpack(found.x)
    for i, (name, r) in enumerate(data.items()):
        p = 1 / (1 + np.exp(-(r[:, 0] - middle[i] - higher[int(tasmania[i]), r[:, 1].astype(int) - 1]) / scale))
        print(f"{name:28s}{middle[i]:6.0f} m   off by {np.sqrt(np.mean((p - r[:, 2]) ** 2)):.3f} (root mean square)")
    return middle, higher[0], higher[1], float(scale)


def main() -> None:
    work = Path(sys.argv[1])
    work.mkdir(parents=True, exist_ok=True)
    paths = {name: work / f"{re.sub('[^a-z]+', '_', name.lower())}.npz" for name in AREAS}
    for name in sys.argv[2:] or AREAS:
        if not paths[name].exists():
            measure(name, paths[name])
    if sys.argv[2:]:
        return
    middle, mainland, tasmania, scale = fit({name: shares(path) for name, path in paths.items()})

    def months(higher: np.ndarray) -> str:
        return "(" + ", ".join("None" if m not in MONTHS or m == 4 else str(round(higher[m - 1], -1).astype(int))
                               for m in range(1, 13)) + ")"

    rows = "\n".join(f'    "{n}": ({AREAS[n][0]}, {AREAS[n][1]}, {round(h, -1):.0f}),' for n, h in zip(AREAS, middle))
    table = f"""# Each area's place, and the height (m) where half its open ground is white in July and August.
AREAS = {{
{rows}
}}
# How much higher that is in each month, January first (m); None in those without snow.
HIGHER_MAINLAND = {months(mainland)}
HIGHER_TASMANIA = {months(tasmania)}
SCALE_M = {scale:.0f}.0  # the curve's: 27% of the ground is white this far below the line, and 73% this far above it
"""
    text = MODULE.read_text(encoding="utf-8")
    head, mark, _ = text.partition("# -- the table (`scripts/make_snow_line.py`)\n")
    MODULE.write_text(head + mark + table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
