"""Write `providers/silo/dry_country.py`'s table: how green Australia's grass is in midsummer, from SILO's climate grids.

    python scripts/make_dry_country.py WORK_DIR

For development only: a build never fetches SILO. It's run again only to change the period, the grid or a rule.

SILO (Queensland Government, CC BY 4.0) publishes Australia's climate on a 0.05 degree grid. This reads each month's
rain of RAIN_YEARS (a yearly file of about 14 MB) and, on two days of every month, the evaporation of a short green crop
(FAO56's reference, `et_short_crop`) in ET_YEARS and the highest and lowest temperatures in TEMP_YEARS.

**How green** (`greenness`). A store of STORE_MM in the soil fills with each month's rain and is drawn on by what the air
could evaporate. The share of that the rain and the store supply, over this month and the two before (LAGS: grass takes
weeks to green up and to cure), and how cold the nights are (frost browns it), give a number on the scale of satellite
pictures: (green - red) / (green + red) of the light the grass reflects, above 0 where it looks green and about -0.15
where it's straw. The five numbers in FIT are a least-squares fit to that ratio in 2,814 months at 78 places in every
state and mainland territory, in four years (2019, 2021, 2023, 2024: a drought, a wet year and two between): the
middle of ESA WorldCover's grassland within 4 km, in Copernicus Sentinel-2's pictures with no cloud over it. Against
places in a state left out of the fit, r = 0.83 and the error 0.07; in January and February r = 0.89 and 0.056.

**The table** has four values a cell: the mean of January and February over RAIN_YEARS from FADING_AT up is green, from
STRAW_AT up fading (green and straw together) and below it straw; and, whatever that says, DRY where the climate is dry
by the arid (B) test of the Koppen-Geiger classification, as Beck et al. (2018, doi:10.1038/sdata.2018.214, Table 2)
write it: the mean year's rain in millimetres is under ten times 2 x the mean temperature in degrees C, plus 28 where
over 70% of the rain falls in summer (October to March), nothing where over 70% falls in winter, and 14 otherwise. Both
the steppe (BS) and the desert (BW) are dry. A sea cell takes the nearest land's value up to COAST_CELLS off, so that a
coast road never falls off the map.

**The year** is kept coarser: each month's mean over a block of YEAR_BLOCK cells a side is green, fading or straw by the
same two limits, and the land's years are then told by the YEARS of them that stand for the rest best (`typical`): a cell's
month is out by a fortieth of a step on average.
"""

from __future__ import annotations

import base64
import sys
import textwrap
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt

HOST = "https://silo-open-data.s3.ap-southeast-2.amazonaws.com/Official"
RAIN_YEARS = range(1996, 2026)
TEMP_YEARS = range(2006, 2026, 4)  # the mean temperature of a 30-year period moves by a few tenths: these will do
ET_YEARS = range(2006, 2026, 2)
MONTH_DAYS = (5, 20)
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
STORE_MM = 40.0
LAGS = (0.4, 0.4, 0.2)
FIT = (-0.17, 0.35, 1.4, -2.7, 8.3)  # dry grass's value, how much greener it gets, the power, and the frost's two degrees C
FADING_AT, STRAW_AT = -0.02, -0.08
COAST_CELLS = 6
YEAR_BLOCK = 2
YEARS = 32  # a power of two: a cell's year is kept in log2 of it bits
MODULE = Path(__file__).resolve().parents[1] / "src/mapcreator/providers/silo/dry_country.py"


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        part = path.with_suffix(".part")
        with httpx.stream("GET", url, timeout=120) as r:
            r.raise_for_status()
            with part.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        part.replace(path)
    return path


def read(path: Path) -> tuple[np.ndarray, rasterio.Affine]:
    with rasterio.open(path) as src:
        a = src.read(masked=True).astype(float)
        return a.filled(np.nan) * src.scales[0] + src.offsets[0], src.transform


def rain(year: int, work: Path) -> tuple[np.ndarray, rasterio.Affine]:
    return read(fetch(f"{HOST}/annual/monthly_rain/{year}.monthly_rain.nc", work / f"{year}.monthly_rain.nc"))


def monthly(what: str, years: range, work: Path) -> np.ndarray:
    """The mean day's value in each month, January first (12, rows, columns)."""
    def day(year: int, month: int, dom: int) -> np.ndarray:
        name = f"{year}{month:02d}{dom:02d}.{what}.tif"
        return read(fetch(f"{HOST}/daily/{what}/{year}/{name}", work / name))[0][0]

    with ThreadPoolExecutor(8) as pool:
        return np.stack([np.mean(list(pool.map(lambda a, m=month: day(a[0], m, a[1]),
                                               [(y, d) for y in years for d in MONTH_DAYS])), axis=0)
                         for month in range(1, 13)])


def greenness(rain: np.ndarray, evaporation: np.ndarray, night: np.ndarray) -> np.ndarray:
    """How green the grass is (module docstring) in each month of each year but the first, which only fills the store:
    from the `rain` of each month (years, 12, ...), and each month's mean `evaporation`, both in millimetres a month, and
    mean lowest temperature (12, ...)."""
    store, met = np.full(rain.shape[2:], STORE_MM / 2), np.zeros_like(rain)
    for year in range(len(rain)):
        for month in range(12):
            fell, could = rain[year, month], np.maximum(evaporation[month], 1.0)
            drawn = store * (1 - np.exp(-np.maximum(could - fell, 0) / STORE_MM))
            met[year, month] = (np.minimum(fell, could) + drawn) / could
            store = np.minimum(store - drawn + np.maximum(fell - could, 0), STORE_MM)
    run = met.reshape(-1, *rain.shape[2:])
    felt = LAGS[0] * run[12:] + LAGS[1] * run[11:-1] + LAGS[2] * run[10:-2]
    low, more, power, frost, mild = FIT
    warmth = np.clip((night - frost) / mild, 0, 1)
    return low + more * felt.reshape(-1, *rain.shape[1:]) ** power * warmth


def is_dry(months: np.ndarray, temp: np.ndarray) -> np.ndarray:
    """`months`: the mean rain of each month, January first (12, rows, columns)."""
    year = months.sum(axis=0)
    summer = months[[9, 10, 11, 0, 1, 2]].sum(axis=0) / np.maximum(year, 1e-9)
    threshold = 2 * temp + np.where(summer > 0.7, 28, np.where(summer < 0.3, 0, 14))
    return year < 10 * threshold


def table(green: np.ndarray, dry: np.ndarray, land: np.ndarray) -> np.ndarray:
    """The table's values (module docstring) from the midsummer greenness."""
    out = np.where(dry, 3, state(green))
    away, (r, c) = distance_transform_edt(~land, return_indices=True)
    return np.where(away <= COAST_CELLS, out[r, c], 0).astype(np.uint8)


def state(green: np.ndarray) -> np.ndarray:
    return np.where(green >= FADING_AT, 0, np.where(green >= STRAW_AT, 1, 2)).astype(np.uint8)


def typical(years: np.ndarray, count: np.ndarray, keep: int) -> tuple[np.ndarray, np.ndarray]:
    """The `keep` of the different `years` (n, 12) that stand for them all with the fewest steps' difference, each year
    counted `count` times, greenest first, and which of them stands for each year: the best one more at a time, then
    each group's own middle until nothing moves."""
    apart = np.abs(years[:, None].astype(int) - years[None].astype(int)).sum(axis=2)
    chosen = [int((apart * count).sum(axis=1).argmin())]
    while len(chosen) < keep:
        nearest = apart[chosen].min(axis=0)
        chosen.append(int((np.maximum(nearest - apart, 0) * count).sum(axis=1).argmax()))
    while True:
        group = apart[chosen].argmin(axis=0)
        middles = [int((apart[:, group == k] * count[group == k]).sum(axis=1).argmin()) for k in range(keep)]
        if middles == chosen:
            break
        chosen = middles
    chosen = sorted(chosen, key=lambda i: (years[i].sum(), bytes(years[i])))
    return years[chosen], apart[chosen].argmin(axis=0)


def year_table(green: np.ndarray, land: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The typical years (YEARS, 12), and which of them each block has."""
    rows, cols = (n // YEAR_BLOCK for n in land.shape)
    blocks = np.where(land, green, np.nan)[:, :rows * YEAR_BLOCK, :cols * YEAR_BLOCK].reshape(
        12, rows, YEAR_BLOCK, cols, YEAR_BLOCK)
    held = np.isfinite(blocks[0]).sum(axis=(1, 3))
    mean = np.nansum(blocks, axis=(2, 4)) / np.maximum(held, 1)
    different, which, count = np.unique(state(mean[:, held > 0]).T, axis=0, return_inverse=True, return_counts=True)
    years, stands = typical(different, count, YEARS)
    grid = np.zeros((rows, cols), np.uint8)
    grid[held > 0] = stands[which.ravel()]
    away, (r, c) = distance_transform_edt(held == 0, return_indices=True)
    return years, np.where(away <= COAST_CELLS // YEAR_BLOCK, grid[r, c], 0).astype(np.uint8)


def packed(grid: np.ndarray, bits: int) -> str:
    """The grid as text, a plane for each of its `bits`, the lowest first."""
    planes = np.concatenate([np.packbits(grid >> b & 1) for b in range(bits)])
    text = base64.b85encode(zlib.compress(planes.tobytes(), 9)).decode()
    return "\n".join(f'    "{line}"' for line in textwrap.wrap(text, 112, break_on_hyphens=False))


def main(argv: list[str]) -> int:
    work = Path(argv[0])
    work.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda y: rain(y, work), [RAIN_YEARS[0] - 1, *RAIN_YEARS]))
    fell, at = np.stack([g for g, _ in got]), got[0][1]
    evaporation = monthly("et_short_crop", ET_YEARS, work) * DAYS[:, None, None]
    day, night = monthly("max_temp", TEMP_YEARS, work), monthly("min_temp", TEMP_YEARS, work)
    months, temp = fell[1:].mean(axis=0), (day + night).mean(axis=0) / 2
    green = greenness(fell, evaporation, night).mean(axis=0)
    dry, land = is_dry(months, temp), np.isfinite(months[0]) & np.isfinite(temp) & np.isfinite(green[0])
    grid = table(green[:2].mean(axis=0), dry, land)
    years, year = year_table(green, land)
    text = MODULE.read_text(encoding="utf-8")
    head = text[:text.index("# -- the tables")]
    listed = "\n".join("    " + " ".join(f'"{"".join(map(str, y))}",' for y in years[i:i + 7]) for i in range(0, YEARS, 7))
    MODULE.write_text(head + "# -- the tables (`scripts/make_dry_country.py`)\n"
                      f"WEST, NORTH, CELL = {at.c:.3f}, {at.f:.3f}, {at.a:.2f}  # degrees\n"
                      f"ROWS, COLS = {grid.shape[0]}, {grid.shape[1]}\n_TABLE = (\n{packed(grid, 2)}\n)\n"
                      f"YEAR_BLOCK, YEAR_ROWS, YEAR_COLS = {YEAR_BLOCK}, {year.shape[0]}, {year.shape[1]}\n"
                      f"_YEARS = (  # January to December: GREEN, FADING or STRAW\n{listed}\n)\n"
                      f"_YEAR_TABLE = (\n{packed(year, int(np.log2(YEARS)))}\n)\n", encoding="utf-8")
    print(f"{MODULE.stat().st_size:,} bytes; the land's shares, green to always straw:",
          [f"{(grid[land] == k).mean():.0%}" for k in range(4)])
    np.savez(work / "dry_country.npz", rain=months, temp=temp, dry=dry, green=green)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
