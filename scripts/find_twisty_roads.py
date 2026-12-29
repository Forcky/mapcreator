"""Find Australia's twistiest sealed roads in an OpenStreetMap extract, by our own score (`core/twistiness.py`).

The first step towards the road of the week's list (`service/weekly_roads.py`): it ranks every named public road, and the
ones that go on the list are then checked one by one. It needs `pip install -e ".[osm]"` and an extract of the area
(docs/data-sources.md); all of Australia takes a few minutes and about 6 GB of memory.

    python scripts/find_twisty_roads.py australia.osm.pbf twisty.json

Each has the `points` and `line` an entry of that list needs.

A road is the ways that share a name and join up, followed along its longest line. Left out: anything a car may not use
or needs leave for (`REFUSED`), one-way roads, roads that are mostly unsealed or whose surface nobody has mapped, and
streets, which have a side street or a house's drive at every turn. Of a long road only its twistiest stretch is kept.
What's written comes from OpenStreetMap: © OpenStreetMap contributors, ODbL 1.0.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely

from mapcreator.core.twistiness import Bends, bends, best_stretch
from mapcreator.providers.osm.graph import ACCESS_KEYS, access_value, one_way
from mapcreator.job import Waypoint
from mapcreator.regions import OutOfArea, job_region

ROADS = frozenset({"trunk", "primary", "secondary", "tertiary", "unclassified", "residential"})
STREETS = frozenset({"residential", "living_street"})
SEALED = frozenset({"asphalt", "paved", "concrete", "chipseal", "bitumen", "sealed"})
# What a road's first access key may say: anything else needs leave, or keeps cars out.
OPEN = frozenset({"yes", "permissive", "designated", "public"})
KEPT = ("name", "ref", "highway", "surface", "maxspeed", "oneway", "junction", "lanes", "width", "seasonal", "toll",
        "access:conditional", "motor_vehicle:conditional", "disused", "abandoned", *ACCESS_KEYS)
MIN_KM, MOST_KM = 5.0, 20.0
MIN_SEALED = 0.98
MOST_STREETS_PER_KM = 1.5
MOST_ONE_WAY = 0.03
POINT_EVERY_M = 3000.0  # a job's points along the road: near enough together that no other road is a shorter way
POINT_INSET_M = 80.0  # and its ends this far in, clear of the junctions there
LINE_WITHIN_M = 25.0  # the drawing's line keeps this close to the road's
CALLED = 0.4  # a numbered road has a name as well where this share of it does
EARTH_M = 111_195.0  # metres in a degree of latitude


def read(path: str, numbered: str = "") -> tuple[list[tuple[int, dict, list[int], np.ndarray]], Counter]:
    """Every way a road could be made of (id, tags, nodes, lon and lat), and how many streets meet at each node.
    `numbered`: what a number looks like that a road goes by from end to end, whatever each part of it is called: Britain's
    A57 is Snake Road for a while. Such a way has the number as its name, and its own as `called`."""
    import osmium

    ways, streets = [], Counter()
    found = osmium.FileProcessor(path, osmium.osm.NODE | osmium.osm.WAY).with_locations("flex_mem") \
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY)).with_filter(osmium.filter.KeyFilter("highway"))
    for way in found:
        kind = way.tags.get("highway")
        if kind in STREETS:
            streets.update({n.ref for n in way.nodes})
        number = next((n for n in way.tags.get("ref", "").split(";") if numbered and re.fullmatch(numbered, n)), "")
        if kind not in ROADS or not (number or way.tags.get("name")):
            continue
        nodes = [(n.ref, n.lon, n.lat) for n in way.nodes if n.location.valid()]
        if len(nodes) < 2:
            continue
        tags = {k: way.tags[k] for k in KEPT if k in way.tags}
        if number:
            tags = {**tags, "name": number, "called": tags.get("name", "")}
        ways.append((way.id, tags, [n[0] for n in nodes],
                     np.array([n[1:] for n in nodes])))
    return ways, streets


def _longest_line(ways: list) -> tuple[list[int], list[int]]:
    """The longest of the shortest ways between two ends of a road: its nodes, and the way each step is on. Of a road that
    divides or has a branch, that is one line from end to end."""
    steps = defaultdict(list)
    for k, (_, _, nodes, at) in enumerate(ways):
        x = at * [math.cos(math.radians(at[0, 1])) * EARTH_M, EARTH_M]
        for a, b, d in zip(nodes, nodes[1:], np.hypot(*np.diff(x, axis=0).T).tolist()):
            steps[a].append((b, d, k))
            steps[b].append((a, d, k))

    def farthest(start: int) -> tuple[int, dict]:
        far, came, heap = {start: 0.0}, {}, [(0.0, start)]
        last = start
        while heap:
            d, n = heapq.heappop(heap)
            if d > far[n]:
                continue
            last = n
            for m, step, k in steps[n]:
                if d + step < far.get(m, math.inf):
                    far[m] = d + step
                    came[m] = (n, k)
                    heapq.heappush(heap, (d + step, m))
        return last, came

    start, _ = farthest(ways[0][2][0])
    node, came = farthest(start)
    line, on = [node], []
    while node != start:
        node, k = came[node]
        line.append(node)
        on.append(k)
    return line, on


def _roads(ways: list):
    """The ways of each road: the same name, joined at any node."""
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for way in ways:
        name = way[1]["name"].casefold()
        for node in way[2]:
            parent.setdefault((name, node), (name, node))
        first = root((name, way[2][0]))
        for node in way[2][1:]:
            parent[root((name, node))] = first
    groups = defaultdict(list)
    for way in ways:
        groups[root((way[1]["name"].casefold(), way[2][0]))].append(way)
    return groups.values()


def point_places(length_m: float, every_m: float = POINT_EVERY_M) -> np.ndarray:
    """How far along a road of this length a job's points go."""
    end = length_m - POINT_INSET_M
    return np.linspace(POINT_INSET_M, end, max(int(math.ceil((end - POINT_INSET_M) / every_m)), 1) + 1)


def job_points(lonlat: np.ndarray, along: np.ndarray) -> list[list[float]]:
    """Where a job's points go on a road whose nodes are `along` metres from its start."""
    at = point_places(along[-1])
    return [[round(float(np.interp(a, along, lonlat[:, k])), 6) for k in (0, 1)] for a in at]


def drawn_line(lonlat: np.ndarray, xy: np.ndarray) -> str:
    """The road's line for the page's drawing (`weekly_roads.WeeklyRoad.line`): only the points it needs, in
    ten-thousandths of a degree, the first in full and each of the others as the step from the one before."""
    kept = {tuple(p) for p in shapely.get_coordinates(shapely.simplify(shapely.LineString(xy), LINE_WITHIN_M))}
    at = np.array([p for p, q in zip(lonlat, xy) if tuple(q) in kept])
    whole = np.round(at * 10_000).astype(int)
    return " ".join(str(v) for v in np.concatenate([whole[:1], np.diff(whole, axis=0)]).ravel())


def is_ours(lon: float, lat: float) -> bool:
    """Whether a road can be built there. An extract's box round Australia has some of its neighbours in it, and so has the
    region's own, in the south of Sumba and Timor."""
    if lon < 129.0 and -11.2 < lat < 0:
        return False
    try:
        job_region([Waypoint(lon=lon, lat=lat)])
    except OutOfArea:
        return False
    return True


def closed(tags: dict) -> bool:
    found = access_value(tags)
    return ((found is not None and not {v.strip() for v in found[1].split(";")} <= OPEN)
            or any(tags.get(k) == "yes" for k in ("disused", "abandoned")))


@dataclass(frozen=True)
class Followed:
    """A road from end to end along its longest line: its nodes, how far along each is, and the way each step is on."""

    ways: list
    nodes: list[int]
    on: list[int]  # a number in `ways` for each step
    lonlat: np.ndarray
    xy: np.ndarray  # metres
    along: np.ndarray
    bends: Bends


def follow(ways: list) -> Followed | None:
    """The road these ways make, or None if it isn't here."""
    line, on = _longest_line(ways)
    where = {}
    for _, _, nodes, at in ways:
        where.update(zip(nodes, at))
    lonlat = np.array([where[n] for n in line])
    if len(line) < 10 or not is_ours(*lonlat[len(lonlat) // 2]):
        return None
    xy = (lonlat - lonlat[0]) * [math.cos(math.radians(lonlat[len(lonlat) // 2, 1])) * EARTH_M, EARTH_M]
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    return Followed(ways, line, on, lonlat, xy, along, bends(xy))


def describe(road: Followed, streets: Counter, start: float, end: float) -> dict | None:
    """What's known of the road from `start` to `end` (metres along it), or None if there's too little of it."""
    along, lonlat = road.along, road.lonlat
    i, j = int(np.searchsorted(along, start)), int(np.searchsorted(along, end, side="right")) - 1
    if j - i < 10:
        return None
    length, step = float(along[j] - along[i]), np.diff(along[i:j + 1]).tolist()
    tags = [road.ways[k][1] for k in road.on[i:j]]

    def share(test) -> float:
        return float(sum(d for d, t in zip(step, tags) if test(t)) / length)

    b = road.bends.between(along[i], along[j])
    name = max(((d, t["name"]) for d, t in zip(step, tags)))[1]
    called = Counter()
    for d, t in zip(step, tags):
        called[t.get("called", "")] += d
    called = max((kv for kv in called.items() if kv[0]), key=lambda kv: kv[1], default=("", 0.0))
    if called[1] >= CALLED * length:
        name = f"{called[0]} ({name})"
    kinds = Counter()
    for d, t in zip(step, tags):
        kinds[t.get("maxspeed", "?")] += d
    return {
        "name": name, "score": round(b.per_km), "bends": len(b.turn_deg),
        "km": round(length / 1000, 2), "whole_km": round(along[-1] / 1000, 1),
        "sealed": round(share(lambda t: t.get("surface", "").split(":")[0] in SEALED), 3),
        "closed": round(share(closed), 3), "one_way": round(share(one_way), 3),
        "street": round(share(lambda t: t["highway"] == "residential"), 3),
        "streets_per_km": round(sum(1 for n in road.nodes[i:j + 1] if streets[n]) / length * 1000, 2),
        "limits": {k: round(v / length, 2) for k, v in kinds.most_common(4)},
        "odd": sorted({f"{k}={t[k]}" for t in tags for k in ("seasonal", "toll", "access:conditional", "access",
                                                            "motor_vehicle", "motor_vehicle:conditional") if k in t}),
        "ways": sorted({road.ways[k][0] for k in road.on[i:j]}),
        "points": job_points(lonlat[i:j + 1], along[i:j + 1] - along[i]),
        "line": drawn_line(lonlat[i:j + 1], road.xy[i:j + 1]),
    }


def measure(ways: list, streets: Counter) -> dict | None:
    """One road's best stretch and what's known of it, or None if it can't go on the list."""
    if sum(len(w[2]) for w in ways) < 30:
        return None
    road = follow(ways)
    if road is None or road.along[-1] < MIN_KM * 1000:
        return None
    return describe(road, streets, *best_stretch(road.bends, MOST_KM * 1000))


def fits(road: dict) -> bool:
    return (road["closed"] == 0 and road["sealed"] >= MIN_SEALED and road["one_way"] <= MOST_ONE_WAY
            and road["street"] <= 0.1 and road["streets_per_km"] <= MOST_STREETS_PER_KM)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("extract", help="an OpenStreetMap extract (.osm.pbf)")
    ap.add_argument("out", type=Path, help="where to write the roads, twistiest first")
    ap.add_argument("--least", type=float, default=300.0, help="the lowest score to keep (default: %(default)s)")
    ap.add_argument("--all", action="store_true", help="also keep the roads that don't fit, marked \"fits\": false")
    args = ap.parse_args(argv)
    t0 = time.time()
    ways, streets = read(args.extract)
    print(f"{len(ways):,} named ways read in {time.time() - t0:.0f} s", file=sys.stderr)
    found = []
    for road in _roads(ways):
        got = measure(road, streets)
        if got is not None and got["score"] >= args.least:
            got["fits"] = fits(got)
            if got["fits"] or args.all:
                found.append(got)
    found.sort(key=lambda r: -r["score"])
    args.out.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    print(f"{len(found):,} roads, {sum(r['fits'] for r in found):,} of which fit, in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
