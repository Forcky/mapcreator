"""Make the file behind the build page's map of twisty roads: every sealed public road in Australia and New Zealand that
turns enough, with its place, its bends and the points that build it.

    osmium's Python package is needed: pip install -e ".[osm]"
    python scripts/make_twisty_roads.py australia-latest.osm.pbf new-zealand-latest.osm.pbf

It takes about four minutes and 8 GB of memory for Australia, and a minute for New Zealand, and writes
`src/mapcreator/service/static/vendor/osm-twisty/`. Every other country's are a file of their own, which the page reads only
where the service offers that country (docs/britain.md, "Hosting it"): `--country`, with `--out`. Germany's extract needs
cutting down first, or it takes too much memory (`make_place_names.py` says how). Commit what it writes. Run it again when
the roads' names are refreshed (`make_place_names.py`), then preview every road with the router, route it as a build does, and build a sample.

**Which roads.** Those `find_twisty_roads.py` finds, ranked by the same score (`core/twistiness.py`), with a wider net:
the road of the week is checked by hand, and this is a map to look round. So roads of 3 km count, a long road may be here
as several stretches (`twistiness.stretches`), and a hill road with houses on it stays in. Each must:

- score `LEAST` or more, which is a clear bend every 300 m or so;
- be open to anyone, sealed, and joined to a public network of roads by open ways and gates (`reached`): one that isn't is
  on an island nobody can take a car to, or behind an estate's gate;
- not be in `LEFT_OUT` or `ASTRAY`, for what the map's tags don't say.

Contains information from OpenStreetMap, © OpenStreetMap contributors, made available under the Open Database Licence
(ODbL) 1.0: https://www.openstreetmap.org/copyright
"""

from __future__ import annotations

import argparse
import array
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from mapcreator.core.twistiness import stretches

sys.path.insert(0, str(Path(__file__).parent))
import find_twisty_roads as finder  # noqa: E402
import make_place_names  # noqa: E402

NOTICE = """The twisty roads of {countries}, for the map page.
Written by scripts/make_twisty_roads.py from {source}: don't edit them by hand.

Contains information from OpenStreetMap, (c) OpenStreetMap contributors (https://www.openstreetmap.org/copyright),
made available here under the Open Database Licence (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/
"""
OUT = Path(__file__).parent.parent / "src/mapcreator/service/static/vendor/osm-twisty"

# The countries with a file of their own: whose roads those are in words, and the numbers its roads go by.
COUNTRIES = {"britain": ("Britain", make_place_names.NUMBER), "germany": ("Germany", make_place_names.NUMBER_ABROAD)}

LEAST = 120  # the score a road needs
LENGTHS_M = (20_000.0, 12_000.0, 8_000.0)  # how long a stretch of a long road is
GAIN = 1.5  # how much twistier a shorter stretch must be to be taken instead
SHORTEST_M = 3_000.0  # a whole road
SHORTEST_PART_M = 5_000.0  # what's left of a road beside its twistiest stretch
MOST_ONE_WAY = 0.2  # a divided piece at a junction or a passing lane is still the road
END_M = 500.0  # how near its end a divided piece of a road is left off
POINT_EVERY_M = 2_000.0  # at 3 km, a faster road beside it took the preview off 1 in 60 of these roads, and at 2 km 1 in 270
BESIDE_M = 40.0  # how far from a divided piece a point goes, clear of where its two sides meet
MOST_STREETS_PER_KM = 3.0
MOST_STREET = 0.1
# A main road is sealed even where nobody has said so, if some of it is mapped as sealed and none as unsealed.
MAIN = frozenset({"trunk", "primary", "secondary", "tertiary"})
SOME_SEALED = 0.3
NETWORK_NODES = 5_000  # points on the roads of the smallest network with public cars on it (King Island's has 14,000)

# Roads whose tags don't say what's wrong with them: name, about where (lon, lat), and why.
LEFT_OUT: tuple[tuple[str, float, float, str], ...] = (
    ("Old Grafton Road", 152.1, -29.7, "mapped as asphalt from end to end, and mostly gravel"),
    ("Yengo Drive", 150.7, -33.0, "a national park's gravel road"),
    ("Sheepwalk Trail", 150.3, -34.1, "a fire trail in a water catchment, with a locked gate"),
    ("Valley Three Road", 150.4, -34.1, "a fire trail in a water catchment"),
    ("W4 Trail", 150.4, -34.1, "a fire trail in a water catchment"),
    ("Nullaki Drive", 117.4, -35.0, "inside an estate"),
    ("Tidbinbilla Reserve Road", 148.9, -35.5, "inside a nature reserve that shuts at night, and one way in parts"),
    ("Kate Valley Landfill Road", 172.8, -43.1, "a landfill's own road"),
    # Britain's: the points the page would send make a route that turns back on itself, or goes over 5% further or less far.
    *((name, lon, lat, "the route from its points goes another way") for name, lon, lat in (
        ("Moor Road", -2.58, 53.64), ("Stannington Road (B6076)", -1.57, 53.41), ("Eglwysilan Road", -3.31, 51.61),
        ("Fairlie Moor Road", -4.86, 55.74), ("A544", -3.53, 53.15), ("Awre Road", -2.47, 51.76), ("Cot Lane", -0.88, 50.84),
        ("Coldharbour Road", -2.65, 51.73), ("The Avenue", -2.61, 57.1), ("Catterton Lane", -1.23, 53.89),
        ("Mill Lane", -1.03, 51.32), ("Western Perimeter Road", -0.5, 51.48))),
)
LEFT_OUT_DEG = 0.5

# Germany's, by the middle of the road: a route from the points the page would send turns back on itself, goes over 5% further
# or less far, or spends over a quarter of its length on other roads. Its districts use the same numbers, so these are to the
# nearest kilometre.
ASTRAY: tuple[tuple[str, float, float], ...] = (
    ("Andorf", 7.32, 52.23), ("Averesch", 6.96, 52.1), ("B 319", 13.06, 47.63), ("Besterfeld", 7.82, 51.96),
    ("Deichstraße", 7.57, 53.22), ("Dernekamp", 7.31, 51.81), ("Eschlohn", 6.91, 51.96), ("Gerwinghook", 6.89, 52.13),
    ("Goxel", 7.1, 51.93), ("Greiner Straße (K 36)", 8.85, 49.41), ("Gröblingen", 8.0, 51.99), ("Hanrorup", 7.26, 51.92),
    ("Hauptstraße (L 34)", 6.51, 50.06), ("Hoesterfeld", 8.06, 51.83), ("Holtkämpe", 7.1, 51.8), ("Holtrup", 7.88, 51.88),
    ("Hölmerweg", 8.24, 52.06), ("Hörste", 7.94, 52.0), ("Hörsteloe", 6.9, 52.09), ("K 134", 6.45, 50.1),
    ("K 149", 9.74, 50.71), ("K 200", 9.07, 50.38), ("K 2035", 9.21, 49.29), ("K 2120", 11.76, 51.65),
    ("K 215", 9.59, 51.38), ("K 228", 10.2, 51.45), ("K 2382", 9.67, 49.33), ("K 309", 11.78, 50.42), ("K 39", 7.62, 49.65),
    ("K 39", 7.92, 50.32), ("K 47", 8.79, 50.71), ("K 48", 7.39, 50.67), ("K 501", 10.25, 51.2), ("K 6", 6.74, 50.12),
    ("K 60", 9.91, 54.56), ("K 61", 6.34, 50.04), ("K 6104", 9.04, 47.87), ("K 63", 6.29, 49.99), ("K 63", 7.41, 50.39),
    ("K 6309", 7.76, 47.71), ("K 6533", 8.0, 47.67), ("K 69", 6.69, 50.38), ("K 7712", 13.38, 50.95), ("K 7788", 9.2, 47.84),
    ("K 7846", 12.21, 50.32), ("K 7905", 9.95, 47.76), ("K 7910", 9.97, 47.81), ("K 8031", 13.38, 51.12),
    ("K 8738", 14.29, 50.94), ("Kapfenburger Straße (L 1076)", 10.24, 48.87), ("L 1135", 8.93, 48.89),
    ("L 155", 7.93, 47.62), ("L 201", 9.31, 47.81), ("L 2062", 10.56, 51.52), ("L 212", 7.62, 50.18),
    ("L 234", 11.08, 51.62), ("L 307", 7.47, 51.01), ("L 310", 7.68, 50.43), ("L 321", 7.49, 50.95), ("L 322", 7.15, 49.56),
    ("L 323", 7.96, 50.32), ("L 358", 7.44, 49.44), ("L 704", 7.48, 51.42), ("L 870", 8.82, 51.41),
    ("Lackenhäuser", 13.81, 48.74), ("Landhagen", 8.11, 51.98), ("Lauberbühlweg", 8.95, 48.46), ("NM 3", 11.55, 49.07),
    ("Rechede", 7.39, 51.73), ("S 32", 13.05, 51.03), ("Schottenhöfen", 8.1, 48.38), ("Schwend", 8.11, 48.56),
    ("Schüttwich", 6.52, 51.69), ("Sehnsen", 9.02, 52.54), ("Stiegstraße", 8.12, 47.65), ("Sülsen", 7.38, 51.69),
    ("Thiebrink", 7.01, 52.11), ("Welte", 7.25, 51.88), ("Wentruper Mark", 7.63, 52.12), ("Weskerhok", 7.06, 51.82),
    ("Wester", 7.16, 52.25), ("Wiewelhook", 7.74, 52.04), ("Wulferhook", 7.18, 51.89), ("Überwasser", 7.85, 52.01),
)
ASTRAY_DEG = 0.01

# Any road a car can come by, and what stops it on the way.
ANY_ROAD = finder.ROADS | {"motorway", "living_street", "service", "track", "road", "motorway_link", "trunk_link",
                           "primary_link", "secondary_link", "tertiary_link"}
GATES = frozenset({"gate", "lift_gate", "swing_gate", "sliding_gate", "chain"})
BLOCKS = frozenset({"bollard", "block", "jersey_barrier", "debris", "log"})


def shut(tags: dict) -> bool:
    """Whether a barrier across a road keeps the public out."""
    if tags.get("locked") == "yes":
        return True
    if any(k in tags for k in finder.ACCESS_KEYS):
        return finder.closed(tags)
    return tags.get("barrier") in BLOCKS


def reached(path: str) -> dict[int, int]:
    """Each way the public may drive -> the size of the network it's part of, in points on its roads."""
    import osmium

    keep = (*finder.ACCESS_KEYS, "disused", "abandoned", "locked", "barrier")
    nodes, way, ids, barred = array.array("q"), array.array("i"), array.array("q"), array.array("q")
    for o in osmium.FileProcessor(path, osmium.osm.NODE | osmium.osm.WAY) \
            .with_filter(osmium.filter.KeyFilter("highway", "barrier")):
        tags = {k: o.tags[k] for k in keep if k in o.tags}
        if o.is_node():
            if tags.get("barrier") in GATES | BLOCKS and shut(tags):
                barred.append(o.id)
        elif o.tags.get("highway") in ANY_ROAD and not finder.closed(tags):
            refs = [n.ref for n in o.nodes]
            way.extend([len(ids)] * len(refs))
            ids.append(o.id)
            nodes.extend(refs)
    nodes, way = np.frombuffer(nodes, np.int64), np.frombuffer(way, np.int32)
    size = np.bincount(way, minlength=len(ids))
    open_ = ~np.isin(nodes, np.frombuffer(barred, np.int64)) if barred else np.ones(len(nodes), bool)
    each, node = np.unique(nodes[open_], return_inverse=True)
    n = len(ids) + len(each)
    graph = coo_matrix((np.ones(len(node), bool), (way[open_], len(ids) + node)), shape=(n, n))
    network = connected_components(graph, directed=False)[1][:len(ids)]
    whole = np.bincount(network, weights=size)[network]
    return dict(zip(ids.tolist(), whole.astype(int).tolist()))


def sealed(road: dict, tags: dict[int, dict], unless_said: bool = False) -> bool:
    """`unless_said`: in a country whose public roads are sealed, one is where nobody has said otherwise."""
    if road["sealed"] >= finder.MIN_SEALED:
        return True
    ways = [tags[w] for w in road["ways"]]
    if unless_said:
        return all(t.get("surface", "asphalt").split(":")[0] in finder.SEALED for t in ways)
    return (road["sealed"] >= SOME_SEALED and all(t["highway"] in MAIN for t in ways)
            and all(t.get("surface", "asphalt").split(":")[0] in finder.SEALED for t in ways))


def left_out(road: dict) -> bool:
    lon, lat = road["points"][len(road["points"]) // 2]
    return any(road["name"] == name and abs(lon - x) < LEFT_OUT_DEG and abs(lat - y) < LEFT_OUT_DEG
               for name, x, y, _ in LEFT_OUT) \
        or any(road["name"] == name and abs(lon - x) < ASTRAY_DEG and abs(lat - y) < ASTRAY_DEG for name, x, y in ASTRAY)


def whole_road(road: finder.Followed, start: float, end: float) -> tuple[float, float]:
    """The stretch from `start` to `end`, from one of its nodes to another, less a divided piece at either end, as at a
    roundabout: a track can't begin or finish on one side of a road, and a route to there may go round and come back up the
    other."""
    start = road.along[np.searchsorted(road.along, start)]
    end = road.along[np.searchsorted(road.along, end, side="right") - 1]
    for k, step in zip(road.on, range(len(road.on))):
        a, b = road.along[step], road.along[step + 1]
        if b > start and a < start + END_M and finder.one_way(road.ways[k][1]):
            start = b
    for k, step in zip(reversed(road.on), range(len(road.on) - 1, -1, -1)):
        a, b = road.along[step], road.along[step + 1]
        if a < end and b > end - END_M and finder.one_way(road.ways[k][1]):
            end = a
    return float(start), float(end)


def two_way_points(road: finder.Followed, start: float, end: float) -> list[list[float]]:
    """The points that build a stretch, none of them where the road's two sides run apart. The line is on one side there,
    and it may be the other way's: such a point goes to the nearer end of the divided piece."""
    one = [finder.one_way(road.ways[k][1]) for k in road.on]
    at = []
    for s in finder.point_places(end - start, POINT_EVERY_M) + start:
        i = j = min(int(np.searchsorted(road.along, s, side="right")) - 1, len(one) - 1)
        if one[i]:
            while i > 0 and one[i - 1]:
                i -= 1
            while j + 1 < len(one) and one[j + 1]:
                j += 1
            before, after = road.along[i] - BESIDE_M, road.along[j + 1] + BESIDE_M
            s = before if before > start and (s - before < after - s or after > end) else after
        if start < s < end and (not at or s - at[-1] > BESIDE_M):
            at.append(s)
    return [[round(float(np.interp(s, road.along, road.lonlat[:, k])), 6) for k in (0, 1)] for s in at]


def find(ways: list, streets: Counter, networks: dict[int, int], unless_said: bool = False) -> list[dict]:
    """Every stretch that belongs on the map, as `finder.describe` gives it, twistiest first. `unless_said`: as `sealed` has it."""
    tags = {way[0]: way[1] for way in ways}
    found = []
    for group in finder._roads(ways):
        road = finder.follow(group) if sum(len(w[2]) for w in group) >= 20 else None
        if road is None or road.along[-1] < SHORTEST_M:
            continue
        parts = stretches(road.bends, LENGTHS_M, SHORTEST_PART_M, gain=GAIN) or [(0.0, road.along[-1])]
        for start, end in parts:
            start, end = whole_road(road, start, end)
            got = finder.describe(road, streets, start, end)
            if (got is not None and got["km"] * 1000 >= SHORTEST_M and got["score"] >= LEAST
                    and got["closed"] == 0 and sealed(got, tags, unless_said)
                    and got["one_way"] <= MOST_ONE_WAY and got["street"] <= MOST_STREET
                    and got["streets_per_km"] <= MOST_STREETS_PER_KM
                    and min(networks.get(w, 0) for w in got["ways"]) >= NETWORK_NODES and not left_out(got)):
                found.append(got | {"points": two_way_points(road, start, end)})
    return sorted(found, key=lambda r: (-r["score"], r["name"], r["points"][0]))


class Where:
    """The suburb and state of a place, from OpenStreetMap's boundaries (`make_place_names`)."""

    def __init__(self, extract: make_place_names.Extract):
        self.suburbs, self.states = extract.suburbs, extract.states
        self.trees = [shapely.STRtree([s[1] for s in found]) for found in (self.suburbs, self.states)]

    def at(self, lon: float, lat: float) -> tuple[str, str]:
        found = [tree.query(shapely.Point(lon, lat), predicate="intersects") for tree in self.trees]
        return (self.suburbs[found[0][0]][0] if len(found[0]) else "", self.states[found[1][0]][0] if len(found[1]) else "")

    def of(self, points: list) -> str:
        """A road's place in words, as the page's search has it: "Palmwoods to Montville QLD"."""
        (a, state), (b, other) = self.at(*points[0]), self.at(*points[-1])
        a, b = a or b, b or a
        label = make_place_names.label
        if a == b:
            return label(a, state)
        return f"{a} to {label(b, state)}" if state == other else f"{label(a, state)} to {label(b, other)}"


def steps(points: list, unit: float) -> list[int]:
    """Points as whole numbers of `unit` degrees: the first in full, then the step from each to the next."""
    whole = np.round(np.asarray(points) / unit).astype(int)
    return np.concatenate([whole[:1], np.diff(whole, axis=0)]).ravel().tolist()


def row(road: dict, where: str) -> list:
    """A road as the page reads it (`twisty.js`)."""
    return [road["name"], where, road["score"], road["bends"], round(road["km"], 1), road["whole_km"],
            steps(road["points"], 1e-5), [int(v) for v in road["line"].split()]]


def country(path: str, numbered: str = "") -> list[list]:
    """One extract's rows. `numbered`: what a number looks like that its roads go by (`finder.read`), in a country where all
    public roads are sealed unless the map says otherwise; "" in Australia and New Zealand."""
    with ProcessPoolExecutor(1) as apart:  # what each step reads is freed as its process ends
        networks = apart.submit(reached, path).result()
    ways, streets = finder.read(path, numbered)
    roads = find(ways, streets, networks, bool(numbered))
    del ways, streets, networks
    where = Where(make_place_names.read(path, roads_too=False))
    return [row(r, where.of(r["points"])) for r in roads]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("extract", nargs="+", help="OpenStreetMap's extract for Australia (.osm.pbf), and New Zealand's")
    ap.add_argument("--country", choices=COUNTRIES, help="the extract is another country's: its roads go by their numbers, and "
                    "all are sealed unless the map says otherwise")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--source", help="what to call the extracts in LICENCE.txt, if not by their files' names and dates")
    args = ap.parse_args(argv)
    named, numbered = COUNTRIES.get(args.country, ("", ""))
    rows = sorted((r for path in args.extract for r in country(path, numbered)), key=lambda r: (-r[2], r[0], r[1]))
    args.out.mkdir(parents=True, exist_ok=True)
    lines = ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows)
    (args.out / "roads.json").write_text(f'{{"roads":[\n{lines}\n]}}\n', encoding="utf-8", newline="\n")
    here = {r[1].endswith("NZ") for r in rows}
    countries = named or " and ".join(
        name for name, nz in (("Australia", False), ("New Zealand", True)) if nz in here)
    (args.out / "LICENCE.txt").write_text(NOTICE.format(
        countries=countries, source=args.source or " and ".join(map(make_place_names.source, args.extract))),
        encoding="utf-8", newline="\n")
    print(f"{len(rows):,} roads", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
