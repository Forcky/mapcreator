"""Development only: how near the City of Melbourne's parking bays, chained into kerb runs, lie to the kerb the rules
would build (the kerbs and footpaths research's projection check, as `parking_lines_check.py` makes it for Brisbane,
for `providers/councils/melbourne_bays.py`).

    python scripts/melbourne_bays_check.py overpass.json bays.json sensors.json [--cbd]

`overpass.json`: OSM's roads in a box, as Overpass gives them with `out tags geom;`. `bays.json` and `sensors.json`:
the portal's JSON exports of "On-street Parking Bays" and "On-street Parking Bay Sensors" (`data.melbourne.vic.gov.au`,
explore API v2.1, `exports/json`). The bays are chained into runs (`melbourne_bays.runs`) and each run's line is
measured as Brisbane's lines are (`parking_lines_check.offsets`): every metre along it, its offset from the kerb face
of the nearest OSM road running within 45 degrees, 2.5-15 m out, by parallel and angle runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from parking_lines_check import ROADS, offsets, report  # noqa: E402

from mapcreator.providers.base import LONLAT_CRS  # noqa: E402
from mapcreator.providers.councils import melbourne_bays as mb  # noqa: E402


def ways_from_overpass(doc: dict) -> list:
    to = Transformer.from_crs(LONLAT_CRS, mb.EPSG, always_xy=True)
    ways = []
    for e in doc["elements"]:
        tags = e.get("tags") or {}
        if e.get("type") == "way" and tags.get("highway", "").removesuffix("_link") in ROADS and e.get("geometry"):
            lon = [p["lon"] for p in e["geometry"]]
            lat = [p["lat"] for p in e["geometry"]]
            if len(lon) >= 2:
                ways.append((tags, shapely.LineString(np.column_stack(to.transform(lon, lat)))))
    return ways


def check(ways: list, runs: list, cbd: bool) -> dict:
    box = shapely.box(*shapely.MultiLineString([ln for _, ln in ways]).bounds) if ways else None
    lines = [("angle" if a else "parallel", ln) for _, _, a, ln in runs if box is not None and box.contains(ln)]
    return report(*offsets(ways, lines, cbd))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("overpass", type=Path)
    ap.add_argument("bays", type=Path)
    ap.add_argument("sensors", type=Path)
    ap.add_argument("--cbd", action="store_true", help="the box is CBD-dense (the rule's 12.5 m floor)")
    args = ap.parse_args(argv)
    ways = ways_from_overpass(json.loads(args.overpass.read_text()))
    runs = mb.runs(mb.bays_from_records(json.loads(args.bays.read_text())),
                   mb.zones_from_records(json.loads(args.sensors.read_text())))
    print(json.dumps(check(ways, runs, args.cbd), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
