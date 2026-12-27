"""Victoria's arterial roads as surveyed for the Australian Road Assessment Program (AusRAP): the safety barriers,
sealed shoulders and lane widths of each 100 m (`core.road_survey`).

**A database of its own beside OpenStreetMap,** never merged with it: `docs/data-sources.md`, "A road survey beside
OpenStreetMap". The road's line, tags and number of lanes stay OSM's.

**The dataset:** "Australian Road Assessment Program (AusRAP)", Department of Transport and Planning, on Transport
Victoria's open data portal (`PORTAL`; a CSV of 77 MB, 245,128 rows, published 12 August 2025), licensed CC BY 4.0. A row is
100 m of road (`Length`, km) from (`Latitude`, `Longitude`) to (`End Latitude`, `End Longitude`), WGS84, with iRAP's
codes (the portal's data dictionary, read 26 Dec 2026):

- roadside severity, object: 1 metal, 2 concrete, 3 motorcycle-friendly and 4 wire rope barrier, 15 an unprotected
  barrier end, 17 nothing; the others are hazards with no barrier before them (banks, cliffs, trees, poles...);
- roadside severity, distance: 0-1 m, 1-5 m, 5-10 m, 10 m or more;
- paved shoulder: 2.4 m or more, 1.0-2.4 m, 0-1.0 m, none; lane width: 3.25 m or more, 2.75-3.25 m, 0-2.75 m;
- carriageway: 1 and 2 (A and B) one side of a divided road, 3 undivided.

iRAP's sides are the driver's and the passenger's: in Australia the driver's is the right, the passenger's the left,
going the way the row runs. (Checked on the file's divided roads: the other carriageway lies to
the right of a row 11,319 times and to the left 18 times.)

**Positions** are good to a few metres in the open and to 150 m under the tall forest of the Black Spur, where the
distance along the road (`Distance`, km) still holds: `core.road_survey` places those rows by it.

**What that leaves open.** A row says that a barrier is there, not where in its 100 m it starts and stops; its
distance and widths are bands. The object coded is the one that matters most to safety, so a short barrier beside a
worse hazard isn't in it. `core.road_survey` says how each gap is filled, and the track's ATTRIBUTION.txt says that
it was.

**Where it comes from.** A build never fetches it: `scripts/mirror_road_survey.py` turns the CSV into one SQLite file in
longitude and latitude, which the worker reads by box (`vic_road_survey` in the settings, `MAPCREATOR_VIC_ROAD_SURVEY`).
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import shapely

from mapcreator.core.road_survey import CONCRETE, END, NONE, RAIL, WIRE, Side, Stretch, Survey
from mapcreator.providers import road_survey as mirror
from mapcreator.providers.base import Attribution

PORTAL = "https://discover.data.vic.gov.au/dataset/australian-road-assessment-program-ausrap"
RECORD = ("https://discover.data.vic.gov.au/api/3/action/package_show"
          "?id=australian-road-assessment-program-ausrap")  # the portal's record of it, which says where its file is
LICENCE = "CC BY 4.0"
MIRROR_EPSG = 4326  # Victoria spans two MGA zones
ATTRIBUTION = Attribution(
    dataset='"Australian Road Assessment Program (AusRAP)" from the Department of Transport and Planning, via '
            "Transport Victoria's open data portal",
    holder="© State of Victoria (Department of Transport and Planning)",
    licence=LICENCE,
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="Used for safety barriers, lane widths and sealed shoulders, beside the OpenStreetMap road and not merged with it.",
)

BARRIERS = {1: RAIL, 2: CONCRETE, 3: RAIL, 4: WIRE, 15: END}  # a motorcycle-friendly barrier is a rail with a skirt
OBJECTS = range(1, 18)
OPEN_M = 99.0  # the far end of a band with none
DISTANCE_M = {1: (0.0, 1.0), 2: (1.0, 5.0), 3: (5.0, 10.0), 4: (10.0, OPEN_M)}
SHOULDER_M = {1: (2.4, 2.4), 2: (1.0, 2.4), 3: (0.0, 1.0), 4: (0.0, 0.0)}  # "2.4 m or more": taken as 2.4
LANE_M = {1: (3.25, OPEN_M), 2: (2.75, 3.25), 3: (0.0, 2.75)}
# The columns read, by their names with everything but letters and digits dropped.
COLUMNS = {"lat": "latitude", "lon": "longitude", "end_lat": "endlatitude", "end_lon": "endlongitude",
           "length": "length", "road": "roadname", "distance": "distance", "carriageway": "carriageway", "lane": "lanewidth",
           "object_r": "roadsideseveritydriversideobject", "distance_r": "roadsideseveritydriversidedistance",
           "object_l": "roadsideseveritypassengersideobject", "distance_l": "roadsideseveritypassengersidedistance",
           "shoulder_r": "pavedshoulderdriverside", "shoulder_l": "pavedshoulderpassengerside"}


def _plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _code(v) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _side(row: dict, side: str) -> Side:
    thing = _code(row[f"object_{side}"])
    barrier = BARRIERS.get(thing, NONE) if thing in OBJECTS else None
    return Side(barrier, DISTANCE_M.get(_code(row[f"distance_{side}"])) if barrier not in (None, NONE) else None,
                SHOULDER_M.get(_code(row[f"shoulder_{side}"])))


def stretch(row: dict) -> Stretch | None:
    """One row (by COLUMNS' keys) as a stretch, its line from its start to its end in longitude and latitude; None
    where it has no two ends."""
    try:
        a, b = (float(row["lon"]), float(row["lat"])), (float(row["end_lon"]), float(row["end_lat"]))
        length = float(row["length"]) * 1000.0
    except (TypeError, ValueError):
        return None
    if a == b or not length > 0:
        return None
    try:
        at_m = round(float(row["distance"]) * 1000.0, 1)
    except (TypeError, ValueError):
        at_m = None
    return Stretch(shapely.LineString([a, b]), _side(row, "l"), _side(row, "r"), LANE_M.get(_code(row["lane"])),
                   one_way=_code(row["carriageway"]) in (1, 2), length_m=length,
                   road=f"{row['road']} {row['carriageway']}", at_m=at_m)


def csv_url(record: dict) -> str:
    """Where the survey's CSV is, from the portal's record of the dataset (RECORD's answer)."""
    for r in record["result"]["resources"]:
        if str(r.get("format", "")).upper() == "CSV":
            return r["url"]
    raise ValueError("Victoria's road survey: the portal's record lists no CSV")


def rows(lines: Iterable[str]) -> Iterator[dict]:
    """The CSV's rows by COLUMNS' keys. Raises ValueError where a column is missing: the file's layout has changed."""
    reader = csv.reader(lines)
    header = [_plain(h) for h in next(reader)]
    missing = [name for name in COLUMNS.values() if name not in header]
    if missing:
        raise ValueError(f"Victoria's road survey: no column {', '.join(missing)}")
    at = {key: header.index(name) for key, name in COLUMNS.items()}
    for r in reader:
        if len(r) == len(header):
            yield {key: r[k] for key, k in at.items()}


def parse(path: str | Path) -> list[Stretch]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [st for st in map(stretch, rows(f)) if st is not None]


def write_mirror(path: str | Path, stretches: list[Stretch], meta: dict) -> int:
    return mirror.write_mirror(path, stretches, {"url": PORTAL, "licence": LICENCE} | meta, epsg=MIRROR_EPSG)


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int, source: str = "") -> Survey:
    """The mirror's stretches meeting `bbox` (in `epsg`, the route's CRS), their lines in `epsg`."""
    return mirror.read(path, bbox, epsg, source)
