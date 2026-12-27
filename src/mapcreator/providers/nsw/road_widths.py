"""How wide the lanes of Sydney's State roads are, from Transport for NSW (`core.road_survey`).

**A database of its own beside OpenStreetMap,** never merged with it: `docs/data-sources.md`, "A road survey beside
OpenStreetMap". Only the width of one lane is taken. The road's line, tags and number of lanes stay OSM's.

**The dataset:** "Sydney Region Carriageway", Transport for NSW, on its Open Data Hub (`PORTAL`; a zipped file
geodatabase of 2.4 MB with one layer of 23,989 lines, its files dated October 2020). The hub lists it as "Creative
Commons Attribution" and its data licence page says CC BY 4.0. Its fields, from the information sheet beside it
(read 26 Dec 2026):

- TOTAL_THRU_LANES, the number of through lanes;
- TRAFFICABLE_WIDTH, the "width of through lanes (or specified lanes) assigned to moving traffic", in metres;
- SURFACED_WIDTH, the whole sealed width, with painted medians and sealed shoulders.

0 means no width is known, as on most roads that aren't the State's. Going by the lines beside one another, a divided
road has one for each carriageway.

**What is used.** The through lanes' width over their number, where that is a lane's (`LANE_M`). Of the lines with a
width, two in three pass. Most of the rest come out wider, up to 7 m a lane, so they seem to count parking or turning
room as well, and those lengths say nothing here. The cut is ours, an estimate. SURFACED_WIDTH isn't used: it's the
same property as OSM's `width`, which the build reads.

**Where it comes from.** A build never fetches it: `scripts/mirror_road_survey.py --state nsw` turns the geodatabase
into one SQLite file, which the worker reads by box (`nsw_road_widths` in the settings, `MAPCREATOR_NSW_ROAD_WIDTHS`).
"""

from __future__ import annotations

import zipfile
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import shapely

from mapcreator.core.road_survey import Stretch, Survey
from mapcreator.providers import road_survey as mirror
from mapcreator.providers.base import Attribution

PORTAL = "https://opendata.transport.nsw.gov.au/data/dataset/sydney-region-carriageway"
RECORD = "https://opendata.transport.nsw.gov.au/api/3/action/package_show?id=sydney-region-carriageway"
LICENCE = "CC BY 4.0"
SOURCE_EPSG = 3308  # GDA94 / NSW Lambert, which the geodatabase calls "RTA Lambert on GDA94"
ATTRIBUTION = Attribution(
    dataset='"Sydney Region Carriageway" from Transport for NSW',
    holder="© State of New South Wales (Transport for NSW)",
    licence=LICENCE,
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="Used for lane widths, beside the OpenStreetMap road and not merged with it.",
)

LANES, WIDTH = "TOTAL_THRU_LANES", "TRAFFICABLE_WIDTH"
LANE_M = (2.5, 3.7)  # what one lane's width can be


def lane_m(lanes: float | None, width: float | None) -> float | None:
    """One through lane's width, or None where the line doesn't give one."""
    if not lanes or not width or not lanes > 0:  # NaN too
        return None
    w = round(float(width) / float(lanes), 2)
    return w if LANE_M[0] <= w <= LANE_M[1] else None


def stretches(rows: Iterable[tuple[shapely.Geometry, float | None, float | None]]) -> list[Stretch]:
    """The lines (each with its lanes and their width) as stretches. Those with the same lane width that run on from one
    another are joined: many are a few metres long, too short to say which road they're on."""
    by_width = defaultdict(list)
    for line, lanes, width in rows:
        w = lane_m(lanes, width)
        if w is not None and line is not None and not line.is_empty:
            by_width[w] += [g for g in shapely.get_parts(shapely.force_2d(line)) if g.length > 0]
    return [Stretch(g, lane_m=(w, w)) for w, lines in sorted(by_width.items())
            for g in shapely.get_parts(shapely.line_merge(shapely.union_all(shapely.multilinestrings(lines))))]


def zip_url(record: dict) -> str:
    """Where the zipped geodatabase is, from the hub's record of the dataset (RECORD's answer)."""
    for r in record["result"]["resources"]:
        if str(r.get("format", "")).upper() == "ZIP":
            return r["url"]
    raise ValueError("Sydney's carriageways: the hub's record lists no zip")


def parse(path: str | Path) -> list[Stretch]:
    """The zipped geodatabase's stretches. Needs `pyogrio`, which a build doesn't."""
    try:
        from pyogrio.raw import read
    except ImportError as e:
        raise RuntimeError("reading a file geodatabase needs pyogrio: pip install pyogrio") from e
    with zipfile.ZipFile(path) as z:
        folders = {name.split("/")[0] for name in z.namelist()}
    inside = next((d for d in sorted(folders) if d.lower().endswith(".gdb")), None)
    if inside is None:
        raise ValueError("Sydney's carriageways: no file geodatabase in the zip")
    meta, _, lines, columns = read(f"/vsizip/{{{Path(path).resolve().as_posix()}}}/{inside}")
    fields = dict(zip(meta["fields"], columns))
    missing = [name for name in (LANES, WIDTH) if name not in fields]
    if missing:
        raise ValueError(f"Sydney's carriageways: no field {', '.join(missing)}")
    return stretches(zip(shapely.from_wkb(lines), fields[LANES].tolist(), fields[WIDTH].tolist()))


def write_mirror(path: str | Path, found: list[Stretch], meta: dict) -> int:
    return mirror.write_mirror(path, found, {"url": PORTAL, "licence": LICENCE} | meta, epsg=SOURCE_EPSG)


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int, source: str = "") -> Survey:
    """The mirror's stretches meeting `bbox` (in `epsg`, the route's CRS), their lines in `epsg`."""
    found = mirror.read(path, bbox, epsg, source)
    found.broken.add(source)
    return found
