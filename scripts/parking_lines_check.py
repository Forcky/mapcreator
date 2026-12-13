"""Development only: how near Brisbane's parking lines lie to the kerb the rules would build (the kerbs and footpaths
research's projection check, phase 3b §2a's method, for `providers/councils/parking_lines.py`).

    python scripts/parking_lines_check.py overpass.json parking-line-locations.geojson [--cbd]

`overpass.json`: OSM's roads in a box, as Overpass gives them with `out tags geom;`. `parking-line-locations.geojson`:
Brisbane City Council's "Parking — Line locations" in the same box, the portal's GeoJSON export
(`data.brisbane.qld.gov.au`, explore API v2.1, `exports/geojson`). Both are projected to MGA zone 56. Brisbane has no
council kerb lines, so the kerb is the rule's (`core.kerbs.kerb_to_kerb`, from the way's tags; `--cbd` for a
CBD-dense box): every metre along each line, the nearest OSM road running within 45 degrees of it, 2.5-15 m out, is
its road, and the line's offset is compared with that road's kerb face. `core.parking.project` keeps a point within
3 m of the face (`SNAP_M`); the report gives that share by marking type, and the offsets' median and spread.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer

from mapcreator.core import kerbs as kc
from mapcreator.core import parking
from mapcreator.core import section as sec
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.councils import parking_lines as pl

ROADS = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "road")


def _segments(ways):
    """Every road segment: (x0, y0, x1, y1) and its way's index."""
    seg, owner = [], []
    for k, (_, line) in enumerate(ways):
        c = np.asarray(line.coords)
        for a, b in zip(c[:-1], c[1:]):
            seg.append((*a, *b))
            owner.append(k)
    return np.asarray(seg, float).reshape(-1, 4), np.asarray(owner, int)


def offsets(ways: list[tuple[dict, shapely.LineString]], lines: list[tuple[str, shapely.LineString]], cbd: bool):
    """For each line, every metre along it: (marking, distance from the face of its road's kerb (+ further out),
    distance from the road's centreline), where a road within 45 degrees lies 2.5-15 m off; and per marking the
    samples no road claims. Ways and lines in one metric CRS."""
    seg, owner = _segments(ways)
    if not len(seg):
        return [], {}
    p0, p1 = seg[:, :2], seg[:, 2:]
    d = p1 - p0
    ln = np.maximum(np.hypot(*d.T), 1e-9)
    u = d / ln[:, None]
    face = np.array([kc.kerb_to_kerb(t, sec.width_from_tags(t)[0], cbd) / 2 for t, _ in ways])
    cos_max = math.cos(math.radians(kc.COUNCIL_PARALLEL_DEG))
    out, lost = [], defaultdict(int)
    for marking, line in lines:
        length = float(line.length)
        if length <= 0:
            continue
        t = np.append(np.arange(0.0, length, parking.SAMPLE_M), length)
        pts = shapely.get_coordinates(shapely.line_interpolate_point(line, t))
        ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(t + 0.5, length)))
        back = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(t - 0.5, 0.0)))
        tang = ahead - back
        tang /= np.maximum(np.hypot(*tang.T), 1e-9)[:, None]
        for p, tg in zip(pts, tang):
            rel = p - p0
            along = np.clip((rel * u).sum(1), 0, ln)
            foot = p0 + u * along[:, None]
            dist = np.hypot(*(p - foot).T)
            ok = ((np.abs(u @ tg) >= cos_max) & (dist >= kc.COUNCIL_NEAR_M) & (dist <= kc.COUNCIL_REACH_M)
                  & (along > 0) & (along < ln))
            if not ok.any():
                lost[marking] += 1
                continue
            j = int(np.flatnonzero(ok)[np.argmin(dist[ok])])
            out.append((marking, float(dist[j] - face[owner[j]]), float(dist[j])))
    return out, dict(lost)


def report(samples, lost) -> dict:
    by = defaultdict(list)
    for marking, off, _ in samples:
        by[marking].append(off)
    rows = {}
    for marking in sorted(set(by) | set(lost)):
        o = np.asarray(by.get(marking, []), float)
        n = len(o) + lost.get(marking, 0)
        rows[marking] = {
            "samples": n, "claimed": len(o),
            "within_snap": round(float((np.abs(o) <= parking.SNAP_M).sum() / n), 3) if n else None,
            "median_m": round(float(np.median(o)), 2) if len(o) else None,
            "p10_m": round(float(np.percentile(o, 10)), 2) if len(o) else None,
            "p90_m": round(float(np.percentile(o, 90)), 2) if len(o) else None}
    allo = np.asarray([o for _, o, _ in samples], float)
    n = len(allo) + sum(lost.values())
    rows["all"] = {"samples": n, "claimed": len(allo),
                   "within_snap": round(float((np.abs(allo) <= parking.SNAP_M).sum() / n), 3) if n else None,
                   "median_m": round(float(np.median(allo)), 2) if len(allo) else None}
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("overpass", type=Path)
    ap.add_argument("lines", type=Path)
    ap.add_argument("--cbd", action="store_true", help="the box is CBD-dense (the rule's 12.5 m floor)")
    args = ap.parse_args(argv)
    to = Transformer.from_crs(LONLAT_CRS, pl.EPSG, always_xy=True)
    ways = []
    for e in json.loads(args.overpass.read_text())["elements"]:
        tags = e.get("tags") or {}
        if e.get("type") == "way" and tags.get("highway", "").removesuffix("_link") in ROADS and e.get("geometry"):
            xy = [to.transform(p["lon"], p["lat"]) for p in e["geometry"]]
            if len(xy) >= 2:
                ways.append((tags, shapely.LineString(xy)))
    lines = []
    for f in json.loads(args.lines.read_text())["features"]:
        g = f.get("geometry")
        if not g:
            continue
        marking = (f.get("properties") or {}).get("pavementmarkingsubtype") or "?"
        for part in shapely.get_parts(shapely.from_geojson(json.dumps(g))):
            lines.append((marking, shapely.transform(part, lambda c: np.column_stack(to.transform(c[:, 0], c[:, 1])))))
    print(json.dumps(report(*offsets(ways, lines, args.cbd)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
