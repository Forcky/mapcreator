"""Make the files the build page's search box reads: the name of every road, suburb and town in Australia and New Zealand,
or in Britain, and where each one is. They're plain files on our own site, so nobody else sees what people look up.

    osmium's Python package is needed: pip install -e ".[osm]"
    python scripts/make_place_names.py australia-latest.osm.pbf

With `new-zealand-latest.osm.pbf` after it, New Zealand's are in the same files. Britain has as many roads as both, so its
names are in a folder of their own, which the page reads only for someone looking there (`SETS` in `names.js`):

    python scripts/make_place_names.py great-britain-latest.osm.pbf --out src/mapcreator/service/static/vendor/osm-names-gb

A country bigger than that has lists too big for the repository, and too much in its extract to read at once. Cut the extract
down to what has a name first, and to the country's own land, so that no neighbour's towns are in it (a mapped country's is
`LAND` in its module under `regions/`):

    osmium tags-filter germany-latest.osm.pbf w/highway n/place -o 1.osm.pbf
    osmium extract -s simple -p germany.geojson 1.osm.pbf -o 2.osm.pbf
    osmium tags-filter 2.osm.pbf w/name,ref,alt_name n/place -o 3.osm.pbf
    osmium tags-filter germany-latest.osm.pbf r/ISO3166-2=DE-BW,DE-BY,... r/boundary=place -o 4.osm.pbf
    osmium merge 3.osm.pbf 4.osm.pbf -o germany-names.osm.pbf

Then the files go in a folder the service keeps itself (`MAPCREATOR_NAMES_DIR`, docs/deploy.md), not in the repository.

It takes about three minutes for Australia, a minute more for New Zealand and six for Britain, with 8 GB of memory, and
writes `src/mapcreator/service/static/vendor/osm-names/` unless told otherwise. Commit what it writes. Run it again every
few months: OpenStreetMap's names change slowly.

**What's in them.** Roads a route may use (`overpass.DRIVABLE`, without ramps) and tracks, if they have a name and aren't
marked private, under their other name (`alt_name`) as well: the Black Spur is one, and so is a highway where it runs along a
town's main street. Pieces of one road are put together: they carry the same name and lie within a few hundred metres of each
other, or a few kilometres on a main road, which often has another name through a town. Each road knows the suburbs it
passes, from OpenStreetMap's boundaries (`admin_level=9`), so that 300 George Streets can be told apart. New Zealand's
and Britain's suburbs have none, so there a road passes the suburbs, towns and hamlets it's nearest to (`shares`). What
tells two Newtons apart is the state in Australia, and the county in Britain (`counties`), whose main roads are found by
their numbers too: many have no other name. In the other countries it's their canton, province or the like (`REGIONS_OF`),
and roads go by their numbers there too, written without a space: B500, D902. Places are the
cities, towns, villages, suburbs, hamlets and named spots, and the suburbs that have a boundary alone.

**How they're cut up.** By word, in order, like the volumes of an encyclopaedia: one file runs from "gem" to "gib", say,
and holds everything with a word between those. So a phone fetches a few small files for a search, not the whole country.
`index.json` has the first word of each, and the suburbs' names, which the others give by number. A road is found by its
rarest words: "Old Creek Road" is under "old" or "creek", whichever fewer roads have, and never under "road". The page
(`names.js`) looks up the words typed and then checks the rest of each name.

Contains information from OpenStreetMap, © OpenStreetMap contributors, made available under the Open Database Licence
(ODbL) 1.0: https://www.openstreetmap.org/copyright
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import re
import sys
import unicodedata
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from mapcreator.providers.osm.overpass import DRIVABLE

NOTICE = """The names of roads, suburbs and towns in {countries}, and where they are, for the map page's search box.
Written by scripts/make_place_names.py from {source}: don't edit them by hand.

Contains information from OpenStreetMap, (c) OpenStreetMap contributors (https://www.openstreetmap.org/copyright),
made available here under the Open Database Licence (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/
"""
OUT = Path(__file__).parent.parent / "src/mapcreator/service/static/vendor/osm-names"
ROADS = frozenset(c for c in DRIVABLE.split("|") if not c.endswith("_link")) | {"track"}
MAIN_ROADS = frozenset(("motorway", "trunk", "primary", "secondary"))
CLOSED = frozenset(("private", "no"))
NUMBER = r"[ABM]\d+(\(M\))?"  # a British main road's: A57, B6105, M6, A1(M)
NUMBER_ABROAD = r"[A-Z]{1,3}[ -]?\d+[a-z]?"  # elsewhere: B 500, D 902, US 129. Digits alone are no name to look for
# The other countries, and the `admin_level` of the areas that tell their places apart, as counties do in Britain: cantons,
# provinces, départements. 2 is the country itself, where the areas are too small for that or there are none.
REGIONS_OF = {
    "AT": ("Austria", "4"), "BE": ("Belgium", "6"), "CA": ("Canada", "4"), "CH": ("Switzerland", "4"), "CY": ("Cyprus", "5"),
    "DE": ("Germany", "4"), "DK": ("Denmark", "4"), "EE": ("Estonia", "6"), "FR": ("France", "6"), "LI": ("Liechtenstein", "2"),
    "LU": ("Luxembourg", "6"), "NL": ("the Netherlands", "4"), "NO": ("Norway", "4"), "PL": ("Poland", "4"),
    "PT": ("Portugal", "6"), "SE": ("Sweden", "4"), "SI": ("Slovenia", "8"), "SK": ("Slovakia", "4"),
    "US": ("the United States", "4")}
# The kinds of place, the most important first, and how far round one to show, in 100 m. A locality is any named spot
# without houses: The Sideling and Galston Gorge are two.
PLACES = {"city": 60, "town": 25, "village": 12, "suburb": 12, "hamlet": 10, "locality": 10}
SUBURB_LEVEL = "9"
SEEDS = ("suburb", "town", "village", "hamlet")  # what other countries' land is shared out among; a city is its suburbs

M_PER_DEG = 111_195.0
SAMPLE_M = 100.0  # along each road, to tell which pieces lie near each other
NEAR_DEG = 0.0025  # about 250 m: pieces in the same square or the next are one road
NEAR_MAIN_DEG = 0.02  # about 2 km, for main roads
EDGE_DEG = 0.0003  # about 30 m: a road along a boundary is in the suburbs on both sides
AT_ONCE = 1_000_000  # points looked up together: each takes 200 bytes meanwhile, and Britain has 20 million
MAX_BYTES = 60_000  # of one file, unless one word has more; a bit under half that once compressed
COMMON = 400  # a word in more roads than this is only used to find a road with nothing rarer in its name
MAX_SUBURBS = 60  # of one road
CITY_M = 60_000  # a suburb this near a city can be found by the city's name
TOWN_M = 100_000  # a place this near a town says so


@dataclass
class Extract:
    """What's read from OpenStreetMap."""

    roads: list[tuple[str, str, np.ndarray]] = field(default_factory=list)  # name, class, lon and lat of each point
    places: list[tuple[str, str, float, float]] = field(default_factory=list)  # kind, name, lon, lat
    suburbs: list[tuple[str, object, str]] = field(default_factory=list)  # name, polygon, `place` tag
    states: list[tuple[str, object]] = field(default_factory=list)  # code (NSW) or the county or region, polygon
    abroad: list[str] = field(default_factory=list)  # the names of the countries in `REGIONS_OF` that are in it


@dataclass
class Road:
    name: str
    lon: float  # of a point on it, near its middle
    lat: float
    reach_m: float  # from there to its furthest point
    suburbs: list[int]  # the most of it first, or its two ends first if it's long


# ----- words -----

# Letters that are no plain letter with an accent, as people without them on the keyboard type them.
LETTERS = str.maketrans({"ø": "o", "æ": "ae", "œ": "oe", "ß": "ss", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "ı": "i", "ς": "σ"})


def words(name: str) -> list[str]:
    """A name's words as they're looked up: lower case, no accents or apostrophes, Greek ones too. `names.js` has the same
    rule."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9α-ω]+", re.sub(r"['’‘`]", "", plain).lower().translate(LETTERS))


def road_keys(names: collections.Counter) -> dict[str, list[str]]:
    """Each road name -> the words it's found by. `names` counts the roads with each name."""
    count: collections.Counter = collections.Counter()
    split = {name: list(dict.fromkeys(words(name))) for name in names}
    for name, ws in split.items():
        for w in ws:
            count[w] += names[name]
    return {name: [w for w in ws if count[w] <= COMMON and len(w) > 2] or sorted(ws, key=lambda w: (count[w], w))[:1]
            for name, ws in split.items()}


# ----- roads -----

def _pieces(cell: np.ndarray, name: np.ndarray, way: np.ndarray, n_ways: int) -> np.ndarray:
    """Which road each way belongs to: ways of one name in the same grid square or neighbouring ones are joined.

    `cell` (x, y), `name` and `way` are one row for each point sampled along the ways."""
    x, y = cell[:, 0] - cell[:, 0].min() + 1, cell[:, 1] - cell[:, 1].min() + 1
    wide = int(y.max()) + 2
    tall = int(x.max()) + 2
    key = (name.astype(np.int64) * tall + x) * wide + y
    order = np.argsort(key, kind="stable")
    key, way = key[order], way[order]
    same = key[1:] == key[:-1]
    links = [(way[1:][same], way[:-1][same])]
    first = np.flatnonzero(np.r_[True, ~same])
    squares, holder = key[first], way[first]
    for dx, dy in ((0, 1), (1, -1), (1, 0), (1, 1)):
        at = np.searchsorted(squares, squares + dx * wide + dy)
        hit = at < len(squares)
        hit[hit] = squares[at[hit]] == (squares + dx * wide + dy)[hit]
        links.append((holder[hit], holder[at[hit]]))
    a, b = (np.concatenate(side) for side in zip(*links, strict=True))
    graph = coo_matrix((np.ones(len(a), bool), (a, b)), shape=(n_ways, n_ways))
    return connected_components(graph, directed=False)[1]


def _sampled(roads: list[tuple[str, str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points every `SAMPLE_M` or less along the ways, the way each is on, and how much road each stands for, in metres."""
    sizes = np.array([len(p) for _, _, p in roads])
    points = np.concatenate([p for _, _, p in roads])
    way = np.repeat(np.arange(len(roads)), sizes)
    step = np.flatnonzero(way[1:] == way[:-1])  # the start of each segment
    a, b = points[step], points[step + 1]
    length = np.hypot((b[:, 0] - a[:, 0]) * np.cos(np.radians(a[:, 1])), b[:, 1] - a[:, 1]) * M_PER_DEG
    parts = np.maximum(1, np.ceil(length / SAMPLE_M)).astype(int)
    seg = np.repeat(np.arange(len(step)), parts)
    k = np.arange(len(seg)) - np.repeat(np.cumsum(parts) - parts, parts)
    f = ((k + 0.5) / parts[seg])[:, None]
    return a[seg] * (1 - f) + b[seg] * f, way[step][seg], (length / parts)[seg]


def _in_suburbs(points: np.ndarray, polygons: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(point, suburb, weight) rows: 1 for the suburb a point is in, less for one whose edge it's by."""
    by_edge = shapely.buffer(polygons, EDGE_DEG, quad_segs=2)
    point, suburb, weight = [], [], []
    for start in range(0, len(points), AT_ONCE):
        tree = shapely.STRtree(shapely.points(points[start:start + AT_ONCE]))
        for shapes, w in ((polygons, 1.0), (by_edge, 0.3)):
            found = tree.query(shapes, predicate="intersects")
            suburb.append(found[0])
            point.append(found[1] + start)
            weight.append(np.full(found.shape[1], w))
    return tuple(np.concatenate(part) for part in (point, suburb, weight))


def join_roads(roads: list[tuple[str, str, np.ndarray]], suburbs: list) -> list[Road]:
    """The ways put together as roads, each with the suburbs (polygons) it passes, as numbers in `suburbs`."""
    names = sorted({name for name, _, _ in roads})
    number = {name: i for i, name in enumerate(names)}
    name_of = np.array([number[name] for name, _, _ in roads], dtype=int)
    points, way, metres = _sampled(roads)
    piece = _pieces(np.floor(points / NEAR_DEG).astype(np.int64), name_of[way], way, len(roads))
    # A main road's pieces again, further apart.
    main = np.zeros(piece.max() + 1, bool)
    main[piece[[cls in MAIN_ROADS for _, cls, _ in roads]]] = True
    sel = main[piece[way]] & ~np.array([name.endswith(" Street") for name in names], dtype=bool)[name_of[way]]
    if sel.any():
        piece = _pieces(np.floor(points[sel] / NEAR_MAIN_DEG).astype(np.int64), name_of[way[sel]], piece[way[sel]],
                        piece.max() + 1)[piece]
    # The suburbs each point is in, summed up by piece.
    point, suburb, weight = _in_suburbs(points, suburbs)
    n = len(suburbs)
    share_key, back = np.unique(piece[way[point]].astype(np.int64) * n + suburb, return_inverse=True)
    share = np.round(np.bincount(back, weights=weight * metres[point]), 3)  # so that a tie is one, in whatever order they came
    held: dict[int, dict[int, float]] = collections.defaultdict(dict)
    for key, amount in zip(share_key.tolist(), share.tolist(), strict=True):
        held[key // n][key % n] = amount
    # Pieces of one name in one suburb are one road to someone looking for it.
    label: dict[tuple, int] = {}
    merged = np.arange(piece.max() + 1)
    piece_name = np.zeros(len(merged), int)
    piece_name[piece] = name_of
    for p in range(len(merged)):
        if held.get(p):
            most = max(held[p], key=held[p].get)
            if held[p][most] >= 0.7 * sum(held[p].values()):
                merged[p] = label.setdefault((piece_name[p], most), p)
    for p, q in enumerate(merged.tolist()):
        if p != q:
            for s, amount in held[p].items():
                held[q][s] = held[q].get(s, 0.0) + amount
    of_point = merged[piece[way]]
    best = np.full(len(points), -1)  # the suburb each point is in
    is_in = weight == 1.0
    best[point[is_in]] = suburb[is_in]
    order = np.argsort(of_point, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(of_point[order]) > 0])
    out = []
    for i, start in enumerate(starts):
        rows = order[start:starts[i + 1] if i + 1 < len(starts) else len(order)]
        p, xy = int(of_point[rows[0]]), points[rows]
        flat = xy * [np.cos(np.radians(xy[0, 1])), 1.0] * M_PER_DEG
        middle = int(np.argmin(((flat - np.average(flat, axis=0, weights=metres[rows] + 1e-6)) ** 2).sum(axis=1)))
        away = np.hypot(*(flat - flat[middle]).T)
        reach = float(away.max())
        total = sum(held[p].values()) if p in held else 0.0
        passed = [s for s, amount in sorted(held.get(p, {}).items(), key=lambda kv: (-kv[1], kv[0]))
                  if amount >= min(0.1 * total, 300.0)]
        if reach >= 2000 and len(passed) > 1:
            one = int(away.argmax())
            other = int(np.hypot(*(flat - flat[one]).T).argmax())
            ends = [int(best[rows[e]]) for e in (one, other) if best[rows[e]] >= 0]
            passed = list(dict.fromkeys(ends + passed))
        out.append(Road(names[name_of[way[rows[0]]]], float(xy[middle, 0]), float(xy[middle, 1]), reach,
                        passed[:MAX_SUBURBS]))
    return out


# ----- places -----

def shares(places: list[tuple[str, str, float, float]], land: list) -> list[tuple[str, object, str]]:
    """A suburb for each of `SEEDS` among the places: the land that's nearest to it. `land`: the country's polygons."""
    seeds = list({(lon, lat): (name, kind) for kind, name, lon, lat in places if kind in SEEDS and words(name)}.items())
    if len(seeds) < 2:
        return []
    country = shapely.union_all(land)
    squash = np.array([math.cos(math.radians(country.centroid.y)), 1.0])  # so that near is near both ways
    at = shapely.points(np.array([p for p, _ in seeds]) * squash)
    flat = shapely.transform(country, lambda c: c * squash)
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(at), extend_to=flat))
    shapely.prepare(flat)
    whole = shapely.contains_properly(flat, cells)
    pieces = _small(flat)  # a coast has a million corners, and a cell on it needs only the few near it
    near = shapely.STRtree(pieces)
    out = []
    for cell, seed in shapely.STRtree(at).query(cells, predicate="contains").T.tolist():
        (_, (name, kind)), mine = seeds[seed], cells[cell]
        if not whole[cell]:
            mine = shapely.union_all(shapely.intersection(mine, [pieces[i] for i in near.query(mine)]))
        if not mine.is_empty:
            out.append((name, shapely.transform(mine, lambda c: c / squash), kind))
    return out


def _small(shape, corners: int = 2000) -> list:
    """A polygon cut in squares until no piece of it has many corners."""
    if shapely.get_num_coordinates(shape) <= corners:
        return [] if shape.is_empty else [shape]
    west, south, east, north = shape.bounds
    x, y = (west + east) / 2, (south + north) / 2
    halves = ((west, south, x, north), (x, south, east, north)) if east - west > north - south else \
        ((west, south, east, y), (west, y, east, north))
    return [piece for half in halves for piece in _small(shapely.intersection(shape, shapely.box(*half)), corners)]


def nearest(towns: list[tuple[str, float, float]], lon: float, lat: float) -> tuple[int, float]:
    """The nearest of `towns` (name, lon, lat), as its number and how far away it is in metres."""
    if not towns:
        return -1, math.inf
    away = [math.hypot((x - lon) * math.cos(math.radians(lat)), y - lat) for _, x, y in towns]
    i = min(range(len(towns)), key=away.__getitem__)
    return i, away[i] * M_PER_DEG


def list_places(extract: Extract, state_of: list[str]) -> list[list]:
    """Each place's name, kind (its number in `PLACES`), lon and lat (0.0001 degrees), how far round it to show (100 m),
    state, and the nearest city or town, if it isn't one itself."""
    tree = shapely.STRtree([shape for _, shape, _ in extract.suburbs])
    shapes = [shape for _, shape, _ in extract.suburbs]
    towns = list({(lon, lat): (name, lon, lat) for kind, name, lon, lat in extract.places  # its last name: the English one
                  if kind in ("city", "town")}.values())
    known = [p for p in extract.places if p[0] in PLACES and words(p[1])]
    out, have = [], set()

    def add(name: str, kind: str, lon: float, lat: float, reach: int, state: str) -> None:
        near = ""
        if kind not in ("city", "town"):
            i, away = nearest(towns, lon, lat)
            if away < TOWN_M and towns[i][0] != name:
                near = towns[i][0]
        out.append([name, list(PLACES).index(kind), round(lon * 1e4), round(lat * 1e4), reach, state, near])

    for (kind, name, lon, lat), state in zip(known, states_at(extract.states, shapely.points([p[2:] for p in known]))):
        if not state:
            continue  # over the sea, or another country's
        inside = [int(i) for i in tree.query(shapely.Point(lon, lat), predicate="intersects")]
        have.update(i for i in inside if extract.suburbs[i][0] == name)
        add(name, kind, lon, lat, PLACES[kind], state)
    for i, (name, _, place) in enumerate(extract.suburbs):
        if i in have or not state_of[i]:
            continue
        at = shapely.point_on_surface(shapes[i])
        west, south, east, north = shapes[i].bounds
        reach = max(east - west, north - south) * M_PER_DEG / 2
        kind = place if place in PLACES else "hamlet"  # half the boundaries don't say
        add(name, kind, at.x, at.y, int(np.clip(reach / 100, 8, 80)), state_of[i])
    return out


# ----- files -----

def _line(row: list) -> str:
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"))


def road_line(name: str, roads: list[Road]) -> str:
    """The roads with one name: each its middle (in 0.0001 degrees), its reach (100 m) and its suburbs, longest first."""
    return _line([name, *([round(r.lon * 1e4), round(r.lat * 1e4), max(1, round(r.reach_m / 100)), *r.suburbs]
                          for r in sorted(roads, key=lambda r: (-r.reach_m, r.lon, r.lat)))])


def cut(roads: list[Road], places: list[list]) -> tuple[list[str], list[str]]:
    """The first word of each file, and what's in each. Words are in order through the files, so a page that knows the
    first ones knows which file holds a word, or the words starting with some letters."""
    by_name: dict[str, list[Road]] = collections.defaultdict(list)
    for r in roads:
        by_name[r.name].append(r)
    under: dict[str, tuple[set, set]] = collections.defaultdict(lambda: (set(), set()))
    for name, found in road_keys(collections.Counter(r.name for r in roads)).items():
        line = road_line(name, by_name[name])
        for w in found:
            under[w][1].add(line)
    for p in places:
        for w in words(p[0]):
            under[w][0].add(_line(p))
    first: list[str] = []
    files: list[tuple[set, set]] = []
    size = MAX_BYTES
    for w in sorted(under):
        more = sum(len(line.encode()) + 2 for lines in under[w] for line in lines)
        if size + more > MAX_BYTES:
            first.append(w)
            files.append((set(), set()))
            size = 0
        size += more
        for have, lines in zip(files[-1], under[w], strict=True):
            have |= lines
    # A line for each road name and place, so that a refresh changes the lines that changed and git stores little.
    return first, ['{"places":[\n' + ",\n".join(sorted(ps)) + '\n],"roads":[\n' + ",\n".join(sorted(rs)) + "\n]}\n"
                   for ps, rs in files]


# ----- reading the extract -----

def _polygon(lines: dict[int, np.ndarray], members: list[tuple[int, str]]):
    def area(role: str):
        parts = [shapely.linestrings(lines[i]) for i, r in members if (r == "inner") == (role == "inner")
                 and len(lines.get(i, ())) > 1]
        return shapely.union_all(shapely.get_parts(shapely.polygonize([shapely.union_all(parts)]))) if parts else None

    outer, inner = area("outer"), area("inner")
    if outer is None or outer.is_empty:
        return None
    return shapely.simplify(outer if inner is None else shapely.difference(outer, inner), 2e-5)


def _state(tags) -> str:
    """The code of the state a boundary is of: New Zealand's regions are all NZ."""
    code = tags.get("ISO3166-2", "")
    return "NZ" if code.startswith("NZ-") else code.removeprefix("AU-") if code.startswith("AU-") else ""


def _county(tags) -> tuple[str, str]:
    """What a boundary is in Britain, and its name: a council's area ("S", "W" or "E", for its country), one of England's
    ceremonial counties, or none ("")."""
    name = re.sub(r"^(Royal |City of |Borough of )+| (City|County Borough|\(Ceremonial\))$", "",
                  tags.get("name:en") or tags.get("name", ""))
    if tags.get("boundary") == "ceremonial":
        return CEREMONIAL, name
    council = tags.get("boundary") == "administrative" and (
        tags.get("admin_level") == "6" or tags.get("name") == "Greater Manchester") and (tags.get("ref:gss") or " ")[0]
    return (council, name) if council in ("S", "W", "E") else ("", "")


CEREMONIAL, REGION = "ceremonial", "region "


def _region(tags) -> tuple[str, str]:
    """What a boundary is in one of `REGIONS_OF`, as `_county` says it, with its country's code; and its name, in English
    where it has one."""
    level = tags.get("admin_level", "")
    code = (tags.get("ISO3166-1:alpha2") or tags.get("ISO3166-1", "")) if level == "2" else tags.get("ISO3166-2", "")
    if tags.get("boundary") != "administrative" or code[:2] not in REGIONS_OF or REGIONS_OF[code[:2]][1] != level:
        return "", ""
    name = tags.get("name:en") or tags.get("name", "")
    plain = re.sub(r"^(Canton( of)?|Region of|Province of|District of) | (District|Region|County|Province|Voivodeship)$", "", name)
    return REGION + code[:2], plain


def counties(areas: list[tuple[str, str, object]]) -> list[tuple[str, object]]:
    """Britain's counties as people know them, from what `_county` says each area is: the councils' in Scotland and Wales, and
    in England the ceremonial ones (Derbyshire has Derby in it), or the council's where the map has none. Another country's
    regions are what `_region` says."""
    def outside(shape, others: list) -> bool:
        return not any(shapely.contains(other, shapely.point_on_surface(shape)) for _, other in others)

    of = {kind: [(name, shape) for k, name, shape in areas if k == kind] for kind in ("S", "W", "E", CEREMONIAL)}
    councils = of["S"] + of["W"] + [(name, shape) for kind, name, shape in areas if kind.startswith(REGION)]
    england = [(name, shape) for name, shape in of[CEREMONIAL] if outside(shape, councils)]
    return councils + england + [(name, shape) for name, shape in of["E"] if outside(shape, england)]


def _boundaries(path: str) -> tuple[list, list, list, list]:
    """The suburbs that have a boundary, the states, the places drawn as areas of their own (`boundary=place`), and the
    names of the countries in `REGIONS_OF` that are there."""
    import osmium

    rels = []
    for o in osmium.FileProcessor(path, osmium.osm.RELATION).with_filter(osmium.filter.KeyFilter("boundary")):
        t = o.tags
        state = _state(t)
        suburb = t.get("boundary") == "administrative" and (state or t.get("admin_level") == SUBURB_LEVEL)
        county, name = _county(t) if _county(t)[0] else _region(t)
        if t.get("name") and (suburb or county or t.get("boundary") == "place" and t.get("place") in PLACES):
            if county:
                state = COUNTY
            elif not suburb:
                state = PLACE_AREA
            rels.append((state, name if county else t["name"], county or t.get("place", ""),
                         [(m.ref, m.role) for m in o.members if m.type == "w"]))
    need = {i for *_, members in rels for i, _ in members}
    lines = {o.id: _coords(o) for o in osmium.FileProcessor(path, osmium.osm.NODE | osmium.osm.WAY)
             .with_locations("flex_mem").with_filter(osmium.filter.IdFilter(need)) if o.is_way()}
    shapes = [(state, name, _polygon(lines, members), place) for state, name, place, members in rels]
    shapes = [s for s in shapes if s[2] is not None]
    middles = [(place, name, shapely.point_on_surface(shape)) for state, name, shape, place in shapes if state == PLACE_AREA]
    return ([(name, shape, place) for state, name, shape, place in shapes if not state],
            [(state, shape) for state, _, shape, _ in shapes if state and state not in (PLACE_AREA, COUNTY)]
            + counties([(kind, name, shape) for state, name, shape, kind in shapes if state == COUNTY]),
            [(place, name, at.x, at.y) for place, name, at in middles],
            sorted({REGIONS_OF[kind.removeprefix(REGION)][0] for _, _, _, kind in shapes if kind.startswith(REGION)}))


PLACE_AREA, COUNTY = "a place", "a county"  # in with the states' codes while the boundaries are read


def _coords(way) -> np.ndarray:
    return np.array([(n.lon, n.lat) for n in way.nodes if n.location.valid()], dtype=float).reshape(-1, 2)


def all_names(tags, other: str = "alt_name") -> list[str]:
    """What a road is found by: its name, its other one (`alt_name`), and the English one, last, where its name is in Greek
    letters, as in Cyprus."""
    name = tags["name"]
    english = "" if re.search("[a-z]", "".join(words(name))) else tags.get("name:en", "")
    names = f"{name};{tags.get(other, '')};{english}".split(";")
    return [n for n in dict.fromkeys(n.strip() for n in names) if words(n)]


def _roads_and_places(path: str, roads_too: bool = True) -> tuple[list, list, list]:
    """The named roads, the places, and the main roads by their numbers; the places alone where the roads aren't wanted."""
    import osmium

    roads, places, numbered = [], [], []
    found = osmium.FileProcessor(path, osmium.osm.NODE | osmium.osm.WAY).with_locations("flex_mem") if roads_too \
        else osmium.FileProcessor(path, osmium.osm.NODE)
    for o in found.with_filter(osmium.filter.KeyFilter("highway", "place")):
        t = o.tags
        name = t.get("name")
        number = t.get("ref", "") if t.get("highway") in MAIN_ROADS else ""
        if not (name or number):
            continue
        if o.is_node():
            if t.get("place") in PLACES:
                places.extend((t["place"], n, o.location.lon, o.location.lat) for n in all_names(t, other=""))
        elif t.get("highway") in ROADS and t.get("access") not in CLOSED:
            points = _coords(o)
            if len(points) > 1:
                numbered.extend((re.sub("[ -]", "", n), t["highway"], points) for n in map(str.strip, number.split(";"))
                                if re.fullmatch(f"{NUMBER}|{NUMBER_ABROAD}", n))
            if len(points) > 1 and name:
                roads.extend((n, t["highway"], points) for n in all_names(t))
    return roads, places, numbered


def read(path: str, roads_too: bool = True) -> Extract:
    """What an extract has. Without its roads (`roads_too`), what's left takes far less memory."""
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        areas = pool.submit(_boundaries, path)
        roads, places, numbered = pool.submit(_roads_and_places, path, roads_too).result()
        suburbs, states, drawn, abroad = areas.result()
    land = [shape for state, shape in states if state == "NZ" or not state.isupper()]
    if land:  # New Zealand's or Britain's: some places are only drawn as areas, and the suburbs have no boundaries
        have = {name for _, name, _, _ in places}
        places += [p for p in drawn if p[1] not in have]
        suburbs = shares(places, land)
    if any(not state.isupper() for state, _ in states):  # half of Britain's main roads go by their number alone
        roads += [r for r in numbered if abroad or re.fullmatch(NUMBER, r[0])]
    return Extract(roads, places, suburbs, states, abroad)


def together(extracts: list[Extract]) -> Extract:
    return Extract(*(sum((getattr(e, f.name) for e in extracts), []) for f in fields(Extract)))


def states_at(states: list[tuple[str, object]], points) -> list[str]:
    """The state each point is in, "" for none. A state's coast has a hundred thousand corners or more: it's prepared once
    for all the points."""
    out = np.full(len(points), "", dtype=object)
    points = np.asarray(points)
    for state, shape in states:
        shapely.prepare(shape)
        out[shapely.intersects(shape, points)] = state
    return out.tolist()


def label(name: str, state: str) -> str:
    """A suburb in words: "Carlton VIC", "Hope, Derbyshire". `names.js` takes them apart again (`parts`)."""
    return f"{name}{' ' if state.isupper() else ', '}{state}" if state else name


def countries(states: set[str], abroad: list[str] = ()) -> str:
    """Whose names are in the files, from the states' and `Extract.abroad`."""
    codes = {state for state in states if state.isupper()}
    here = [name for name, any_ in (("Australia", codes - {"NZ"}), ("New Zealand", "NZ" in codes),
                                    ("Britain", states - codes and not abroad)) if any_] + sorted(set(abroad))
    return " and ".join([", ".join(here[:-1]), here[-1]] if here[1:] else here)


def source(path: str) -> str:
    """The extract's name, with the date of its data when it says."""
    import osmium

    with osmium.io.Reader(path, osmium.osm.osm_entity_bits.NOTHING) as reader:
        date = reader.header().get("osmosis_replication_timestamp", "")[:10]
    return Path(path).name + (f" (OpenStreetMap as it was on {date})" if date else "")


def make(extract: Extract) -> dict[str, str]:
    """Every file, by its name."""
    middles = shapely.point_on_surface([shape for _, shape, _ in extract.suburbs])
    state_of = states_at(extract.states, middles)
    roads = [r for r in join_roads(extract.roads, [shape for _, shape, _ in extract.suburbs]) if r.suburbs]
    places = list_places(extract, state_of)
    # The suburbs by name, so that their numbers change little from one refresh to the next.
    labels = [label(name, state) for (name, _, _), state in zip(extract.suburbs, state_of, strict=True)]
    named = sorted(set(labels))
    # The city each is in or near, for people who type "Burke Road Melbourne" about a road in Camberwell.
    cities = [(name, lon, lat) for kind, name, lon, lat in extract.places if kind == "city"]
    city_of: dict[str, int] = {}
    for suburb, at in zip(labels, middles.tolist(), strict=True):
        i, away = nearest(cities, at.x, at.y)
        if away < CITY_M:
            city_of.setdefault(suburb, i)
    number = {suburb: i for i, suburb in enumerate(named)}
    for r in roads:
        r.suburbs = list(dict.fromkeys(number[labels[i]] for i in r.suburbs))
    first, files = cut(roads, places)
    out = {f"{i:03}.json": text for i, text in enumerate(files)}
    out["index.json"] = ('{"first":' + _line(first) + ',"cities":' + _line([name for name, _, _ in cities])
                         + ',"suburbs":[\n' + ",\n".join(_line([s, *([city_of[s]] if s in city_of else [])])
                                                         for s in named) + "\n]}\n")
    print(f"{len(roads):,} roads, {len(places):,} places, {len(out):,} files, "
          f"{sum(len(t.encode()) for t in out.values()) / 1e6:.1f} MB", file=sys.stderr)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("extract", nargs="+", help="OpenStreetMap's extract for a country (.osm.pbf), and others' for the same files")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--source", help="what to call the extract in LICENCE.txt, if not by its file's name and date")
    args = ap.parse_args()
    extract = together([read(path) for path in args.extract])
    files = make(extract)
    files["LICENCE.txt"] = NOTICE.format(source=args.source or " and ".join(map(source, args.extract)),
                                         countries=countries({state for state, _ in extract.states}, extract.abroad))
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.json"):
        old.unlink()
    for name, text in files.items():
        (args.out / name).write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
