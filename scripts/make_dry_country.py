"""Write `providers/silo/dry_country.py`'s table: where Australia's climate is dry, from SILO's climate grids.

    python scripts/make_dry_country.py WORK_DIR

For development only: a build never fetches SILO. It's run again only to change the period, the grid or the rule.

SILO (Queensland Government, CC BY 4.0) publishes Australia's rainfall and temperatures on a 0.05 degree grid. This
reads each month's rain of RAIN_YEARS (a yearly file of about 14 MB) and the daily highest and lowest temperatures of
every DAY_STEPth day of TEMP_YEARS, and marks each cell dry by the arid (B) test of the Koppen-Geiger classification,
as Beck et al. (2018, doi:10.1038/sdata.2018.214, Table 2) write it: the mean year's rain in millimetres is under ten
times 2 x the mean temperature in degrees C, plus 28 where over 70% of the rain falls in summer (October to March),
nothing where over 70% falls in winter, and 14 otherwise. Both the steppe (BS) and the desert (BW) are dry. The cells
are then thinned to 0.1 degrees by majority.
"""

from __future__ import annotations

import base64
import datetime as dt
import sys
import textwrap
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import rasterio

HOST = "https://silo-open-data.s3.ap-southeast-2.amazonaws.com/Official"
RAIN_YEARS = range(1996, 2026)
TEMP_YEARS = range(2006, 2026, 4)  # the mean temperature of a 30-year period moves by a few tenths: these will do
DAY_STEP = 15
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


def temperature(day: dt.date, what: str, work: Path) -> np.ndarray:
    name = f"{day:%Y%m%d}.{what}.tif"
    return read(fetch(f"{HOST}/daily/{what}/{day.year}/{name}", work / name))[0][0]


def is_dry(months: np.ndarray, temp: np.ndarray) -> np.ndarray:
    """`months`: the mean rain of each month, January first (12, rows, columns)."""
    year = months.sum(axis=0)
    summer = months[[9, 10, 11, 0, 1, 2]].sum(axis=0) / np.maximum(year, 1e-9)
    threshold = 2 * temp + np.where(summer > 0.7, 28, np.where(summer < 0.3, 0, 14))
    return year < 10 * threshold


def main(argv: list[str]) -> int:
    work = Path(argv[0])
    work.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda y: rain(y, work), RAIN_YEARS))
        days = [dt.date(y, 1, 1) + dt.timedelta(d) for y in TEMP_YEARS for d in range(7, 365, DAY_STEP)]
        temps = list(pool.map(lambda j: temperature(*j, work), [(d, w) for d in days for w in ("max_temp", "min_temp")]))
    months, at = np.mean([g for g, _ in got], axis=0), got[0][1]
    dry = is_dry(months, np.mean(temps, axis=0))
    land = np.isfinite(months[0]) & np.isfinite(temps[0])
    # Two cells to one each way: dry where at least half of its land is. A cell with no land takes the wet side.
    rows, cols = (n // 2 for n in dry.shape)
    pairs = lambda a: a[:rows * 2, :cols * 2].reshape(rows, 2, cols, 2).sum(axis=(1, 3))  # noqa: E731
    count = pairs(land.astype(int))
    grid = (count > 0) & (2 * pairs((dry & land).astype(int)) >= count)
    packed = base64.b85encode(zlib.compress(np.packbits(grid).tobytes(), 9)).decode()
    text = MODULE.read_text(encoding="utf-8")
    head = text[:text.index("# -- the table")]
    lines = "\n".join(f'    "{line}"' for line in textwrap.wrap(packed, 112, break_on_hyphens=False))
    MODULE.write_text(head + "# -- the table (`scripts/make_dry_country.py`)\n"
                      f"WEST, NORTH, CELL = {at.c:.3f}, {at.f:.3f}, {2 * at.a:.1f}  # degrees\n"
                      f"ROWS, COLS = {rows}, {cols}\n_TABLE = (\n{lines}\n)\n", encoding="utf-8")
    print(f"{grid.sum() / (count > 0).sum():.0%} of the land is dry; {len(packed):,} characters")
    np.savez(work / "dry_country.npz", rain=months, temp=np.mean(temps, axis=0), dry=dry)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
