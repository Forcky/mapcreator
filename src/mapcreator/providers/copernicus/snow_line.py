"""How high up snow lies in Australia in each month, measured from ten years of Sentinel-2 satellite pictures (Copernicus,
free and open).

No published table gives the snow line by place and month, so `scripts/make_snow_line.py` measures it: over 15 areas of
high country, the share of open ground its scene classification calls snow on clear days, by height and month, 2017 to 2026,
and one curve fitted to them all. It writes the table below. A build needs nothing else, so none fetches a satellite
picture.

In the middle of winter half the ground is white at about 1,450 to 1,490 m in the Australian Alps, 1,770 m in the
Brindabellas and 1,190 to 1,500 m in Tasmania. A place between the areas takes the nearer ones' (`near`); one over
`REACH_KM` from all of them has no snow, however high it is.
"""

from __future__ import annotations

import math

from mapcreator.core.snow import Line
from mapcreator.providers.base import Attribution

ATTRIBUTION = Attribution(
    dataset="Height of the winter snow line, 2017-2026",
    holder="Contains modified Copernicus Sentinel data 2017-2026",
    licence="Copernicus Sentinel data licence",
    licence_url="https://ads.atmosphere.copernicus.eu/licences/ec-sentinel",  # read 28 Dec 2026
    note="Modified: measured from Sentinel-2's scene classes by height and month.",
)
REACH_KM = 250.0


def _km(lon: float, lat: float, other: tuple[float, float]) -> float:
    east = (lon - other[0]) * math.cos(math.radians((lat + other[1]) / 2))
    return 111.2 * math.hypot(east, lat - other[1])


def near(lon: float, lat: float) -> Line | None:
    """The snow line at a place: the areas' midwinter heights weighted by one over the distance squared, then so much
    higher in each month as Tasmania's or the mainland's are. None out of reach of them all."""
    tasmania = lat < BASS_STRAIT_LAT
    found = [(max(_km(lon, lat, (a_lon, a_lat)), 5.0), height) for a_lon, a_lat, height in AREAS.values()
             if (a_lat < BASS_STRAIT_LAT) == tasmania]
    if min(d for d, _ in found) > REACH_KM:
        return None
    middle = sum(h / d**2 for d, h in found) / sum(1 / d**2 for d, _ in found)
    return Line(tuple(None if higher is None else round(middle + higher) for higher in
                      (HIGHER_TASMANIA if tasmania else HIGHER_MAINLAND)), SCALE_M, (ATTRIBUTION,))


BASS_STRAIT_LAT = -39.5
# -- the table (`scripts/make_snow_line.py`)
# Each area's place, and the height (m) where half its open ground is white in July and August.
AREAS = {
    "Kosciuszko": (148.33, -36.42, 1460),
    "Kiandra": (148.48, -35.85, 1490),
    "Brindabella Range": (148.8, -35.55, 1770),
    "Mount Hotham": (147.18, -36.97, 1490),
    "Bogong High Plains": (147.3, -36.75, 1460),
    "Mount Buller": (146.45, -37.17, 1470),
    "Barrington Tops": (151.45, -31.95, 1890),
    "New England": (151.67, -30.25, 2260),
    "kunanyi / Mount Wellington": (147.22, -42.9, 1370),
    "Ben Lomond": (147.67, -41.5, 1500),
    "Cradle Mountain": (145.96, -41.68, 1300),
    "Central Plateau": (146.65, -41.85, 1410),
    "Mount Field": (146.58, -42.67, 1210),
    "Hartz Mountains": (146.76, -43.23, 1190),
    "West Coast Range": (145.6, -41.95, 1300),
}
# How much higher that is in each month, January first (m); None in those without snow.
HIGHER_MAINLAND = (None, None, None, None, 530, 130, 0, 0, 210, 510, 790, None)
HIGHER_TASMANIA = (None, None, None, None, 370, 110, 0, 0, 60, 280, 460, None)
SCALE_M = 143.0  # the curve's: 27% of the ground is white this far below the line, and 73% this far above it
