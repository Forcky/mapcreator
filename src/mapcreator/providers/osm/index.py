"""A local OSM index for production: drivable roads, railways, paths, service roads and tracks, building footprints
and power lines in SQLite, and the tagged nodes on the roads (traffic signals, crossings, stop and give-way signs).

Public Overpass servers are for light development use only, so build workers
read OpenStreetMap from a Geofabrik extract instead. Reading a 900 MB
`.osm.pbf` for every job would take minutes, so the extract is indexed once:
one pass keeps the drivable highway ways (the classes `overpass.DRIVABLE`
asks for), railways and paths (`overpass.RAILWAYS` and `overpass.PATHS`, which
cross roads on bridges and under them), service roads and tracks
(`overpass.SERVICE`: driveways among them, whose mouths are kept clear; from
layout 5, tracks keep the tags a route on them needs), closed `building=*` ways and overhead
power lines (`power=line` and `power=minor_line`), with their node coordinates
resolved, in a SQLite file with an R*Tree per kind on the ways' lon/lat boxes.
The nodes of the drivable roads that carry a tag a build places something by
(`ROAD_NODE_HIGHWAY`, `crossing=*`, `traffic_sign=*`) are kept in a table of their
own with `ROAD_NODE_TAGS` of their tags; a road way's node ids say where each is. From layout 6 they include the
gates, cattle grids and fords mapped on a node (`ROAD_NODE_BARRIERS`, `ROAD_NODE_FORD`), and those of the tracks and
public service roads a route may use as well as the roads'. From layout 7 the bus stops (`highway=bus_stop` nodes,
mapped beside the road rather than on it, so with an R*Tree of their own) and the turn bans (`type=restriction`
relations through one node: `turn_ban`) are kept too.
Layout 8 adds the features found by where they are (`features.KINDS`): rivers, lakes and dams among them, multipolygon
relations included.
A query then takes milliseconds and returns the same JSON shape as Overpass, so
`graph.build` works unchanged.

Reading `.osm.pbf` needs pyosmium (the `osm` extra). Without it, `.osm` XML
(also `.osm.gz` and `.osm.bz2`) is read with the standard library. That keeps
every node location in a Python dict, so it suits fixtures and small extracts,
not a national one. Only building the index needs pyosmium: querying needs
SQLite's R*Tree module, which CPython's own builds and the common Linux
packages include.

The index is written to a temporary file and moved into place when complete,
so a reader never sees half an index, and it is opened read-only and
immutable, so it can sit on a read-only mount in the worker's container.
Rebuild it (from a newer extract) rather than updating it in place. Two countries' indexes can be put together
(`join_indexes`), neighbours' too, which takes far less memory than one index of both extracts.

    python -m mapcreator.providers.osm.index build australia-latest.osm.pbf data/osm/australia.sqlite
    python -m mapcreator.providers.osm.index join data/osm/australia.sqlite data/osm/new-zealand.sqlite data/osm/both.sqlite
    python -m mapcreator.providers.osm.index query data/osm/australia.sqlite 147.30 -42.82 147.34 -42.79

The index is a derivative of OSM data (ODbL). It stays on the build machines;
what ships with a track is the route's `centreline.geojson` and attribution.
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import json
import os
import shutil
import sqlite3
import struct
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import shapely
from pyproj import Transformer

from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import features
from mapcreator.providers.osm.overpass import (DRIVABLE, PATHS, RACEWAY, RAILWAYS, SERVICE, TURN_BANS,
                                               VENUE_BARRIERS, VENUE_NATURAL, route_way)
from mapcreator.providers.venues import ROAD_CIRCUITS

# Bump when the table layout changes; queries refuse an index built for another layout. An older layout still
# answers what it holds, so a worker keeps building tracks until its index is rebuilt: layout 1 has no power lines,
# layouts 1 and 2 have no railways or paths, and layouts 1 to 3 have no service roads or tracks.
# Layout 4 gained the tagged road nodes (`road_nodes`) before any layout 4 index was built for production, so a
# layout 4 file built before them (it has no `road_nodes` table) still reads, without them, as layout 3 reads without
# the service ways.
# Layout 5 keeps the tags a track is routed by (`TRACK_TAGS`) as well. A layout 4 index still answers everything, and
# its tracks come back without them: a route can't use one (`tracks`), and says so.
# Layout 6 keeps the gates, cattle grids and fords mapped on a node (`ROAD_NODE_BARRIERS`, `ROAD_NODE_FORD`) among the
# tagged road nodes, and keeps the tagged nodes of the tracks and public service roads a route may use
# (`overpass.route_way`) as well as the roads'. A layout 5 index still answers everything: a build on it draws no
# gates or cattle grids and dips only the fords mapped as a way.
# Layout 7 keeps the bus stops (`bus_stops`) and the turn bans (`turn_bans`). A layout 6 index still answers everything
# else: a build on it draws no bus stops and no turn-ban signs.
# Layout 8 keeps features by where they are (`features.KINDS`), and names the kinds it was built with in its metadata: a
# build on an index without a kind goes on without it. A new kind is a new entry there, with no new layout.
SCHEMA_VERSION = "8"
READABLE_SCHEMAS = ("1", "2", "3", "4", "5", "6", "7", "8")
POWER_LINES = frozenset({"line", "minor_line"})
RAILWAY_CLASSES = frozenset(RAILWAYS.split("|"))
PATH_CLASSES = frozenset(PATHS.split("|"))
SERVICE_CLASSES = frozenset(SERVICE.split("|"))
# Raceways (`highway=raceway`, all their tags) and what stands beside them (barriers, sand and gravel; a way with a
# point within VENUE_REACH_DEG of a raceway's box, about 300 m) are tables of their own, which an index built before
# they were kept doesn't have (`has_raceways`): a build on it can't use a raceway, and finds everything else.
VENUE_CLASSES = {"barrier": frozenset(VENUE_BARRIERS.split("|")), "natural": frozenset(VENUE_NATURAL.split("|"))}
VENUE_REACH_DEG = 0.003
VENUE_TAGS = ("barrier", "natural", "surface", "material", "height", "name", "access", "fence_type", "area")
# What a service road or track kept of its tags in layout 4: what it is, who may use it and how wide and what surface
# it is (for its mouth's width), its name, and whether it's level with the road it meets. A driveway's mouth is still
# found from these alone (`DRIVEWAY_TAGS`), so it's the same from either layout.
DRIVEWAY_TAGS = ("highway", "service", "access", "motor_vehicle", "vehicle", "name", "surface", "width", "area",
                 "bridge", "tunnel", "layer")
# And, from layout 5, what a route on a track needs (the forestry tracks research, phase 1): its grade, smoothness and
# whether it's four-wheel drive only, the first access key a car obeys, its lanes, speed, direction and width (as a
# road's), and whether it fords a stream or is open only part of the year.
TRACK_TAGS = ("tracktype", "smoothness", "4wd_only", "motorcar", "lanes", "maxspeed", "oneway", "ford", "seasonal",
              "narrow")
SERVICE_TAGS = DRIVEWAY_TAGS + TRACK_TAGS
# What a railway or path keeps of its tags: what it is, its name, whether it's on a bridge, in a tunnel or on an
# embankment, and what decides how it looks. Its node ids are kept too: a path or level crossing that meets a road at
# grade shares a node with it, and a bridge doesn't.
LINE_TAGS = ("highway", "railway", "name", "ref", "bridge", "bridge:structure", "bridge:name", "layer", "tunnel",
             "covered", "indoor", "location", "embankment", "cutting", "width", "surface", "service", "usage",
             "gauge", "electrified", "footway", "area", "maxheight")
# The kinds whose ways keep their node ids.
_WITH_NODES = ("road", "railway", "path", "service", "raceway")
# A power line's vertices that are mapped supports, stored per vertex in its tags as one letter each:
# T for power=tower (or portal), P for power=pole, - for anything else.
SUPPORTS_TAG = "mapcreator:supports"
_SUPPORT_CODE = {"tower": "T", "portal": "T", "pole": "P"}
ROAD_CLASSES = frozenset(DRIVABLE.split("|"))
# The nodes of drivable roads the index keeps, with their tags (layout 4): those tagged `highway` with one of these,
# or carrying any `crossing` or `traffic_sign` tag. Traffic signals and the crossings at them (and their
# `traffic_signals:direction`), stop and give-way signs, and mapped signs, for the signals and signs a track draws. Since
# December 2026 any `traffic_calming` tag too, for the speed humps (`core.speed_humps`): an index built before says so in
# its metadata (`has_traffic_calming`) and answers everything else.
ROAD_NODE_HIGHWAY = frozenset({"traffic_signals", "stop", "give_way", "crossing"})
TRAFFIC_CALMING = "traffic_calming"
ROAD_NODE_KEYS = ("crossing", "traffic_sign", TRAFFIC_CALMING)
# And from layout 6, on the roads and on the tracks a route may use: the gates and cattle grids a road passes through
# (`barrier` with one of these), and the fords mapped on a node (`ford` with anything but `no`), which a build draws
# (`core.gates`).
ROAD_NODE_BARRIERS = frozenset({"gate", "swing_gate", "lift_gate", "cattle_grid"})
ROAD_NODE_FORD = "ford"
# And with layout 8, the level crossings (`railway` with one of these), for what controls each (`core.railways`).
ROAD_NODE_RAILWAY = frozenset({"level_crossing", "tram_level_crossing"})
# And since January 2027 a motorway's exits, with their names and numbers (`core.motorway_signs`). Not in the metadata, so
# that an index from before can still be joined with a new one; what reads them does without where there are none.
MOTORWAY_JUNCTION = "motorway_junction"
# What a kept node keeps of its tags: these keys, and any key starting with one of the prefixes.
ROAD_NODE_TAGS = ("highway", "crossing", "crossing_ref", "traffic_signals", "traffic_sign", "button_operated",
                  "railway", "supervised", "direction", "stop", "give_way", "barrier", "ford", "access", "width", "maxwidth",
                  TRAFFIC_CALMING)
MOTORWAY_JUNCTION_TAGS = ("ref", "name")
ROAD_NODE_PREFIXES = ("crossing:", "traffic_signals:", "traffic_sign:")
# The bus stops the index keeps (layout 7), and what it keeps of their tags: which stop it is and what stands at it.
BUS_STOP = "bus_stop"
BUS_STOP_TAGS = ("highway", "name", "ref", "local_ref", "shelter", "bench", "bin", "covered", "pole", "layer",
                 "tactile_paving")
# The turn bans it keeps (layout 7): `overpass.TURN_BANS` through one node, and what decides whether a sign says so.
TURN_BAN_KINDS = frozenset(TURN_BANS.split("|"))
TURN_BAN_TAGS = ("restriction", "except", "implicit", "day_on", "day_off", "hour_on", "hour_off")
# pyosmium's node location store, the first of these it has. Both keep every node's location in memory, 2.3 GB for
# Australia. `sparse_mmap_array` (Linux only) grows in place; flex_mem copies itself to grow, so it needs twice that for a
# moment. `sparse_file_array,<file>` keeps them in a file, but every way looks its nodes up all over it: it's only as good
# as the room the system has to cache the file, and with less it all but stops.
LOCATIONS = ("sparse_mmap_array", "flex_mem")
XML_SUFFIXES = (".osm", ".osm.gz", ".osm.bz2", ".xml")
_BATCH = 20_000
_REPORT_EVERY = 500_000

_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE ways (
    id INTEGER PRIMARY KEY,   -- OSM way id
    kind TEXT NOT NULL,       -- 'road', 'railway', 'path', 'service', 'building', 'power', 'raceway' or 'venue'
    tags_json TEXT NOT NULL,
    coords BLOB NOT NULL,     -- little-endian float64, (n, 2) lon/lat in way order
    node_ids BLOB             -- little-endian int64, (n,) OSM node ids; roads, railways, paths and service ways only
);
-- One R*Tree per kind, so a road query in a city never wades through its buildings or footpaths.
CREATE VIRTUAL TABLE road_rtree USING rtree(id, minx, maxx, miny, maxy);
CREATE VIRTUAL TABLE building_rtree USING rtree(id, minx, maxx, miny, maxy);
CREATE VIRTUAL TABLE power_rtree USING rtree(id, minx, maxx, miny, maxy);
CREATE VIRTUAL TABLE railway_rtree USING rtree(id, minx, maxx, miny, maxy);
CREATE VIRTUAL TABLE path_rtree USING rtree(id, minx, maxx, miny, maxy);
CREATE VIRTUAL TABLE service_rtree USING rtree(id, minx, maxx, miny, maxy);
CREATE VIRTUAL TABLE raceway_rtree USING rtree(id, minx, maxx, miny, maxy);
CREATE VIRTUAL TABLE venue_rtree USING rtree(id, minx, maxx, miny, maxy);
-- The tagged nodes on the roads (`is_road_node`), found through the road ways' node ids, so with no R*Tree of their own.
CREATE TABLE road_nodes (
    id INTEGER PRIMARY KEY,   -- OSM node id
    lon REAL NOT NULL,
    lat REAL NOT NULL,
    tags_json TEXT NOT NULL   -- `road_node_tags` of its tags
);
-- The bus stops: nodes beside the roads, so found by where they are.
CREATE TABLE bus_stops (
    id INTEGER PRIMARY KEY,   -- OSM node id
    lon REAL NOT NULL,
    lat REAL NOT NULL,
    tags_json TEXT NOT NULL   -- `BUS_STOP_TAGS` of its tags
);
CREATE VIRTUAL TABLE bus_stop_rtree USING rtree(id, minx, maxx, miny, maxy);
-- The turn bans, found through the road node they're at.
CREATE TABLE turn_bans (
    id INTEGER PRIMARY KEY,   -- OSM relation id
    via INTEGER NOT NULL,     -- OSM node id
    from_way INTEGER NOT NULL,
    to_way INTEGER NOT NULL,
    tags_json TEXT NOT NULL   -- `TURN_BAN_TAGS` of its tags
);
CREATE INDEX turn_bans_via ON turn_bans (via);
"""
_RTREE = {"road": "road_rtree", "building": "building_rtree", "power": "power_rtree", "railway": "railway_rtree",
          "path": "path_rtree", "service": "service_rtree", "raceway": "raceway_rtree", "venue": "venue_rtree"}
_COUNT = {"road": "roads", "building": "buildings", "power": "power_lines", "railway": "railways", "path": "paths",
          "service": "service_ways", "raceway": "raceways", "venue": "venue_ways"}


class IndexUnavailable(RuntimeError):
    """The index file is missing, isn't an index, or was built for another table layout."""


@dataclass(slots=True)
class _Way:
    """A way of a kind the index keeps, as either reader hands it over, with nodes of unknown location dropped."""

    id: int
    kind: str  # "road", "railway", "path", "service", "building", "power", "raceway" or "venue"
    tags: dict[str, str]
    coords: np.ndarray  # (n, 2) float64 lon/lat in way order
    refs: list[int] | None  # OSM node ids in line with `coords`, for `_WITH_NODES` kinds; None for the rest
    complete: bool  # every node's location was known


def is_road_node(tags) -> bool:
    """Whether a node with these tags is one the index keeps, if it's on a drivable road (or, from layout 6, a track
    a route may use)."""
    return (tags.get("highway") in ROAD_NODE_HIGHWAY or any(k in tags for k in ROAD_NODE_KEYS)
            or tags.get("railway") in ROAD_NODE_RAILWAY or tags.get("highway") == MOTORWAY_JUNCTION or is_track_node(tags))


def is_track_node(tags) -> bool:
    """Whether a node with these tags is one the index keeps on a track or public service road a route may use (layout
    6): a gate, a cattle grid or a ford. A track's signs and crossings aren't kept, as a driveway's aren't."""
    return (tags.get("barrier") in ROAD_NODE_BARRIERS
            or str(tags.get(ROAD_NODE_FORD) or "no").strip().lower() not in ("no", ""))


def road_node_tags(tags) -> dict[str, str]:
    """What the index keeps of a road node's tags (`ROAD_NODE_TAGS`, and keys starting with `ROAD_NODE_PREFIXES`; a
    motorway's exit its `MOTORWAY_JUNCTION_TAGS` too)."""
    keys = ROAD_NODE_TAGS + (MOTORWAY_JUNCTION_TAGS if tags.get("highway") == MOTORWAY_JUNCTION else ())
    return {k: v for k, v in tags.items() if k in keys or k.startswith(ROAD_NODE_PREFIXES)}


def turn_ban(tags, members) -> tuple[int, int, int] | None:
    """(via node, from way, to way) of a `type=restriction` relation the index keeps, else None. `members` are its
    (type, id, role), type "node", "way" or "relation". Kept: a ban on turning left, right or round (`TURN_BAN_KINDS`)
    from one way into one way through one node. One through a way (a U-turn across a divided road's median) isn't."""
    if tags.get("type") != "restriction" or tags.get("restriction") not in TURN_BAN_KINDS:
        return None
    by_role: dict[str, list[tuple[str, int]]] = {}
    for kind, ref, role in members:
        by_role.setdefault(role, []).append((kind, int(ref)))
    via, start, end = (by_role.get(role, []) for role in ("via", "from", "to"))
    if [k for k, _ in via] != ["node"] or [k for k, _ in start] != ["way"] or [k for k, _ in end] != ["way"]:
        return None
    return via[0][1], start[0][1], end[0][1]


def _only(tags, keys: tuple[str, ...]) -> dict[str, str]:
    return {k: tags[k] for k in keys if k in tags}


def _compact(tags: dict[str, str]) -> str:
    return json.dumps(tags, ensure_ascii=False, separators=(",", ":"))


def _kind(highway: str | None, building: str | None, closed: bool, power: str | None = None,
          railway: str | None = None, barrier: str | None = None, natural: str | None = None,
          part: str | None = None) -> str | None:
    """Which kind of way this is, from the tags that decide it, or None to skip it unread.

    A way tagged as two kinds is the first of road, building, power line, path, railway, service way, raceway and what
    stands beside one ("venue"). So the kinds
    added later (paths and railways, layout 3; service roads and tracks, layout 4) take no way from the earlier ones:
    a former station drawn as a closed way with `building` and `railway=disused` stays a building. A rail trail (a
    cycleway that also carries `railway=abandoned`) is a path, and keeps both tags."""
    if highway in ROAD_CLASSES:
        return "road"
    if building not in (None, "no") and closed:
        return "building"
    if power in POWER_LINES:
        return "power"
    if highway in PATH_CLASSES:
        return "path"
    if railway in RAILWAY_CLASSES:
        return "railway"
    if highway in SERVICE_CLASSES:
        return "service"
    if highway == RACEWAY:
        return "raceway"
    if highway is None and (barrier in VENUE_CLASSES["barrier"] or natural in VENUE_CLASSES["natural"]
                            or (part not in (None, "no") and closed)):
        return "venue"
    return None


def _kind_of(tags, closed: bool) -> str | None:
    """`_kind` from a way's tags."""
    return _kind(tags.get("highway"), tags.get("building"), closed, tags.get("power"), tags.get("railway"),
                 tags.get("barrier"), tags.get("natural"), tags.get("building:part"))


def _counted(tags) -> bool:
    """Whether a way that isn't kept counts among the "other ways skipped": one tagged as a kind of thing the index
    keeps some of. Every fence and wood in the country passes by on the way to the few beside a raceway."""
    return any(k in tags for k in ("highway", "railway", "building", "power"))


# ----- building -----

def build_index(source: str | os.PathLike, out: str | os.PathLike, *, reader: str = "auto",
                locations: str | None = None,
                progress: Callable[[dict[str, int]], None] | None = None) -> dict[str, int]:
    """Index the drivable roads, railways, paths, service roads and tracks, building footprints and power lines of an
    OSM file into a new SQLite file.

    `reader` is "osmium" (pyosmium: .pbf or XML), "xml" (standard library: XML only) or "auto"
    (pyosmium when installed, else XML). `locations` picks pyosmium's node location store (else `LOCATIONS`).
    `progress`, if given, is called with running counts every few hundred thousand ways.
    Returns the counts: roads, buildings, power lines, railways, paths and service ways stored, other tagged ways
    skipped, the tagged nodes kept on the roads (`road_nodes`), the bus stops, the turn bans
    and the features of each of `features.KINDS`.
    """
    src, dst = Path(source), Path(out)
    if not src.is_file():
        raise FileNotFoundError(f"no OSM file at {src}")
    ways, header = _open_reader(src, reader, locations)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    tmp.unlink(missing_ok=True)
    counts = {"roads": 0, "buildings": 0, "power_lines": 0, "railways": 0, "paths": 0, "service_ways": 0,
              "raceways": 0, "venue_ways": 0, "skipped": 0}
    stored = [name for name in counts if name != "skipped"]
    tagged = header.pop("road_nodes")  # node id -> (lon, lat, tags), every node `is_road_node` keeps on a road
    stops = header.pop("bus_stops")  # node id -> (lon, lat, tags)
    bans = header.pop("turn_bans")  # relation id -> (via, from, to, tags); an XML file's fill as its ways are read
    on_roads: set[int] = set()
    next_report = _REPORT_EVERY
    try:
        with closing(sqlite3.connect(tmp)) as con:
            # A crash leaves only the .partial file, which the next build deletes, so no journal. A
            # 256 MB page cache holds a national extract's R*Tree nodes while they're being filled.
            con.executescript("PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF; PRAGMA cache_size = -262144;"
                              + _SCHEMA)
            # Ways that may stand beside a raceway wait on disk until every raceway is known.
            con.execute("CREATE TEMP TABLE beside (id INTEGER PRIMARY KEY, tags_json TEXT, coords BLOB, "
                        "minx REAL, maxx REAL, miny REAL, maxy REAL)")
            con.execute("CREATE TEMP TABLE named (id INTEGER PRIMARY KEY, name TEXT)")  # buildings, likewise
            batch: dict[str, list] = {kind: [] for kind in _RTREE if kind != "venue"}
            for way in ways:
                row = _row(way) if way is not None else None
                if row is None:
                    counts["skipped"] += 1
                    continue
                kind = row[1]
                if kind == "venue":
                    (x0, y0), (x1, y1) = row[5].min(axis=0).tolist(), row[5].max(axis=0).tolist()
                    con.execute("INSERT OR REPLACE INTO beside VALUES (?, ?, ?, ?, ?, ?, ?)",
                                (row[0], row[2], row[3], x0, x1, y0, y1))
                    continue
                if kind == "building" and "name" in way.tags:
                    con.execute("INSERT OR REPLACE INTO named VALUES (?, ?)", (way.id, way.tags["name"]))
                if kind == "road":
                    on_roads.update(tagged.keys() & way.refs)
                elif kind == "service" and route_way(way.tags):  # a track's gates and fords (layout 6)
                    on_roads.update(i for i in tagged.keys() & way.refs if is_track_node(tagged[i][2]))
                batch[kind].append(row)
                counts[_COUNT[kind]] += 1
                if len(batch[kind]) >= _BATCH:
                    _insert(con, kind, batch[kind])
                    batch[kind] = []
                if progress and sum(counts[name] for name in stored) >= next_report:
                    progress(dict(counts))
                    next_report += _REPORT_EVERY
            for kind, rows in batch.items():
                _insert(con, kind, rows)
            counts["venue_ways"] = _keep_beside_raceways(con)
            counts["road_nodes"] = len(on_roads)
            con.executemany("INSERT INTO road_nodes (id, lon, lat, tags_json) VALUES (?, ?, ?, ?)",
                            ((i, tagged[i][0], tagged[i][1],
                              _compact(road_node_tags(tagged[i][2])))
                             for i in sorted(on_roads)))
            counts["bus_stops"], counts["turn_bans"] = len(stops), len(bans)
            con.executemany("INSERT INTO bus_stops (id, lon, lat, tags_json) VALUES (?, ?, ?, ?)",
                            ((i, lon, lat, _compact(_only(tags, BUS_STOP_TAGS)))
                             for i, (lon, lat, tags) in sorted(stops.items())))
            con.executemany("INSERT INTO bus_stop_rtree (id, minx, maxx, miny, maxy) VALUES (?, ?, ?, ?, ?)",
                            ((i, lon, lon, lat, lat) for i, (lon, lat, _) in sorted(stops.items())))
            con.executemany("INSERT INTO turn_bans (id, via, from_way, to_way, tags_json) VALUES (?, ?, ?, ?, ?)",
                            ((i, *ban[:3], _compact(_only(ban[3], TURN_BAN_TAGS))) for i, ban in sorted(bans.items())))
            del ways  # and with it the first pass's node locations: the next pass needs as much memory again
            found = (_xml_features(src) if header["reader"] == "xml" else features.from_osmium(src, _location_store(locations)))
            counts |= features.store(con, found)
            meta = {
                "schema": SCHEMA_VERSION,
                "source": src.name,  # the file name only: build machines' paths stay out of the index
                "osm_timestamp": header.get("osm_timestamp", ""),
                "built": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "reader": header["reader"],
                "road_classes": DRIVABLE,
                "railway_classes": RAILWAYS,
                "path_classes": PATHS,
                "service_classes": SERVICE,
                "service_tags": "|".join(SERVICE_TAGS),
                "venue_classes": "|".join(f"{k}={v}" for k, vs in VENUE_CLASSES.items() for v in sorted(vs)),
                "road_node_highway": "|".join(sorted(ROAD_NODE_HIGHWAY)),
                "road_node_keys": "|".join(ROAD_NODE_KEYS),
                "road_node_barriers": "|".join(sorted(ROAD_NODE_BARRIERS)),
                "road_node_ford": ROAD_NODE_FORD,
                "road_node_railway": "|".join(sorted(ROAD_NODE_RAILWAY)),
                "turn_ban_kinds": TURN_BANS,
                **{k: str(v) for k, v in counts.items()},
            }
            con.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta.items())
            con.commit()
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return counts


_OWN_META = frozenset({"source", "osm_timestamp", "built", "reader", "feature_kinds"})  # what two indexes may differ in
_SAME_PLACE = 0.9  # two indexes that share more of their roads than this are of one place, not of neighbours


def join_indexes(first: str | os.PathLike, second: str | os.PathLike, out: str | os.PathLike) -> dict[str, int]:
    """Put two places' indexes (two countries') together in a new file: what `build_index` makes of the two extracts
    joined, but for the features' own numbers. Neither index is changed. Returns the counts of what's in the new one,
    but for `skipped`, which is summed.

    Neighbours' extracts share what crosses the border. OSM's ids tell it's the same, whatever its tags say, and it's
    kept once: the copy with more of its points, as an extract can cut a way at its edge, else the first index's.
    Two extracts of one day fit best. Two indexes of one place are refused (`ValueError`).

    Both must keep the same things (`IndexUnavailable` otherwise), except a kind of feature kept for some parts of the
    world only (`features.Kind.within`), which an index with no road in a part may lack there."""
    first, second, dst = Path(first), Path(second), Path(out)
    metas = [metadata(p) for p in (first, second)]
    if any(m.get("schema") != SCHEMA_VERSION for m in metas):
        raise IndexUnavailable(f"both indexes must have layout {SCHEMA_VERSION}; rebuild the older one")
    counted = (metas[0].keys() | metas[1].keys()) & {*_COUNT.values(), "skipped", "road_nodes", "bus_stops", "turn_bans",
                                                     *features.KINDS}
    differ = sorted(k for k in (metas[0].keys() | metas[1].keys()) - _OWN_META - counted
                    if metas[0].get(k) != metas[1].get(k))
    kinds = [json.loads(m.get("feature_kinds", "{}")) for m in metas]
    both = {}
    for kind in sorted(kinds[0].keys() | kinds[1].keys()):
        has = [k.get(kind) for k in kinds]
        within = [[] if h is None else _boxes(h) for h in has]
        rules = [{k: v for k, v in h.items() if k != "within"} for h in has if h is not None]
        both[kind] = rules[0] | ({} if None in within else {"within": sorted({*within[0], *within[1]})})
        if rules[0] != rules[-1] or (None in within and within[0] != within[1]) or None not in within and any(
                _roads_in(path, box) for path, own, other in ((first, *within), (second, *within[::-1]))
                for box in set(other) - set(own)):
            differ.append(kind)
    if differ:
        raise IndexUnavailable(f"the two indexes were built with different rules ({', '.join(differ)}); rebuild the "
                               "older one")
    counts = {k: sum(int(m.get(k, 0)) for m in metas) for k in counted}
    times = [m.get("osm_timestamp", "") for m in metas]
    meta = {k: v for k, v in metas[0].items() if k not in counted} | {
        "source": " + ".join(m.get("source", "") for m in metas),
        "osm_timestamp": min(times),  # the older one's, and "" where one has none
        "built": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feature_kinds": json.dumps(both, separators=(",", ":"))}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    try:
        shutil.copyfile(first, tmp)
        with closing(sqlite3.connect(tmp)) as con:
            con.executescript("PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF; PRAGMA cache_size = -262144;")
            con.execute("ATTACH DATABASE ? AS more", (str(second),))
            for name, less in _join_ways(con).items():
                counts[name] -= less
            for table in ("road_nodes", "turn_bans"):
                counts[table] = _add_new(con, table)
            con.execute("INSERT INTO main.bus_stop_rtree SELECT * FROM more.bus_stop_rtree "
                        "WHERE id NOT IN (SELECT id FROM main.bus_stops)")
            counts["bus_stops"] = _add_new(con, "bus_stops")
            for kind, less in _join_features(con).items():
                counts[kind] -= less
            meta |= {k: str(v) for k, v in counts.items()}
            con.execute("DELETE FROM main.meta")
            con.executemany("INSERT INTO main.meta (key, value) VALUES (?, ?)", meta.items())
            con.commit()
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return counts


def _join_ways(con: sqlite3.Connection) -> dict[str, int]:
    """The other index's (`more`) ways and their boxes into `main`'s. How many fewer there are than in the two, by count."""
    con.execute("CREATE TEMP TABLE shared (id INTEGER PRIMARY KEY, held TEXT, kind TEXT, better INTEGER)")
    con.execute("INSERT INTO shared SELECT m.id, o.kind, m.kind, length(m.coords) > length(o.coords) "
                "FROM more.ways m JOIN main.ways o ON o.id = m.id")
    roads = con.execute("SELECT count(*) FROM more.road_rtree").fetchone()[0]
    if con.execute("SELECT count(*) FROM shared WHERE kind = 'road'").fetchone()[0] > _SAME_PLACE * roads:
        raise ValueError("the first index holds the second's roads already: they're of the same place")
    for tree in _RTREE.values():
        con.execute(f"DELETE FROM main.{tree} WHERE id IN (SELECT id FROM shared WHERE better)")
    con.execute("DELETE FROM main.ways WHERE id IN (SELECT id FROM shared WHERE better)")
    for table in ("ways", *_RTREE.values()):
        con.execute(f"INSERT INTO main.{table} SELECT * FROM more.{table} "
                    "WHERE id NOT IN (SELECT id FROM shared WHERE NOT better) ORDER BY id")
    return {_COUNT[kind]: n for kind, n in con.execute(
        "SELECT CASE WHEN better THEN held ELSE kind END AS dropped, count(*) FROM shared GROUP BY dropped")}


def _add_new(con: sqlite3.Connection, table: str) -> int:
    """The rows of `more`'s table that `main`'s lacks, by OSM's id, into it. How many it has then."""
    con.execute(f"INSERT OR IGNORE INTO main.{table} SELECT * FROM more.{table} ORDER BY id")
    return con.execute(f"SELECT count(*) FROM main.{table}").fetchone()[0]


def _join_features(con: sqlite3.Connection) -> dict[str, int]:
    """`more`'s features and their boxes into `main`'s, numbered on from there: an index numbers its own. How many fewer
    there are than in the two, by kind."""
    con.execute("CREATE TEMP TABLE near (osm_id INTEGER, osm_type TEXT, kind TEXT, id INTEGER, size INTEGER)")
    # Only those of the first where the second has any can be in both: looking up no more than that saves most of a continent.
    con.execute("INSERT INTO near SELECT f.osm_id, f.osm_type, f.kind, f.id, length(f.geom) FROM "
                "(SELECT min(minx) AS w, max(maxx) AS e, min(miny) AS s, max(maxy) AS n FROM more.feature_rtree) b "
                "CROSS JOIN main.feature_rtree r ON r.minx <= b.e AND r.maxx >= b.w AND r.miny <= b.n AND r.maxy >= b.s "
                "CROSS JOIN main.features f ON f.id = r.id")
    con.execute("CREATE INDEX near_osm ON near (osm_id, osm_type, kind)")
    con.execute("CREATE TEMP TABLE twice AS SELECT m.id, n.id AS held, m.kind, length(m.geom) > n.size AS better "
                "FROM more.features m CROSS JOIN near n ON n.osm_id = m.osm_id AND n.osm_type = m.osm_type AND n.kind = m.kind")
    con.execute("CREATE TEMP TABLE left_out AS SELECT id FROM twice WHERE NOT better")
    last = con.execute("SELECT coalesce(max(id), 0) FROM main.features").fetchone()[0]
    for table in ("features", "feature_rtree"):
        con.execute(f"DELETE FROM main.{table} WHERE id IN (SELECT held FROM twice WHERE better)")
    con.execute("INSERT INTO main.features SELECT id + ?, kind, osm_type, osm_id, tags_json, geom FROM more.features "
                "WHERE id NOT IN (SELECT id FROM left_out) ORDER BY id", (last,))
    con.execute("INSERT INTO main.feature_rtree SELECT id + ?, minx, maxx, miny, maxy FROM more.feature_rtree "
                "WHERE id NOT IN (SELECT id FROM left_out)", (last,))
    return dict(con.execute("SELECT kind, count(*) FROM twice GROUP BY kind"))


def _boxes(kind: dict) -> list[tuple[float, ...]] | None:
    """Where in the world an index kept a kind of feature, from its own record of it; None for everywhere."""
    within = kind.get("within")
    if within is None:
        return None
    return [tuple(b) for b in (within if isinstance(within[0], list) else [within])]  # one box alone before Dec 2026


def _roads_in(index_path: Path, box) -> bool:
    west, south, east, north = box
    with closing(_connect(index_path)) as con:
        return con.execute("SELECT 1 FROM road_rtree WHERE minx <= ? AND maxx >= ? AND miny <= ? AND maxy >= ? LIMIT 1",
                           (east, west, north, south)).fetchone() is not None


def _xml_features(src: Path) -> Iterator:
    with _open_xml(src) as f:
        yield from features.from_xml(f)


def _keep_beside_raceways(con: sqlite3.Connection) -> int:
    """Keep the waiting ways (`beside`) whose box is within VENUE_REACH_DEG of a raceway's, or of a race track's on
    public roads (`venues.ROAD_CIRCUITS`); how many there were. The buildings that near keep their names ("Control
    Tower", "Flag Point 3"), which no other building does."""
    by = ("r.minx <= b.maxx + :m AND r.maxx >= b.minx - :m AND r.miny <= b.maxy + :m AND r.maxy >= b.miny - :m")
    # Boxes with an R*Tree of their own: Britain has 2,200 raceways and 2.1 million fences and walls, and comparing every pair
    # took 25 minutes, as long as reading its map did. This takes 4 seconds.
    con.execute("CREATE VIRTUAL TABLE temp.tracks USING rtree(id, minx, maxx, miny, maxy)")
    con.execute("INSERT INTO tracks SELECT * FROM raceway_rtree")
    con.executemany("INSERT OR IGNORE INTO tracks SELECT * FROM road_rtree WHERE id = ?",
                    [(int(i),) for ids in ROAD_CIRCUITS.values() for i in ids])
    named = con.execute(f"SELECT w.id, w.tags_json, n.name FROM named n JOIN building_rtree b ON b.id = n.id "
                        f"JOIN ways w ON w.id = b.id WHERE EXISTS (SELECT 1 FROM tracks r WHERE {by})",
                        {"m": VENUE_REACH_DEG}).fetchall()
    con.executemany("UPDATE ways SET tags_json = ? WHERE id = ?",
                    [(json.dumps(json.loads(t) | {"name": name}, ensure_ascii=False), i) for i, t, name in named])
    con.execute(f"DELETE FROM beside AS b WHERE NOT EXISTS (SELECT 1 FROM tracks r WHERE {by})", {"m": VENUE_REACH_DEG})
    con.execute("DROP TABLE tracks")
    con.execute("INSERT OR REPLACE INTO ways (id, kind, tags_json, coords, node_ids) "
                "SELECT id, 'venue', tags_json, coords, NULL FROM beside")
    con.execute("INSERT OR REPLACE INTO venue_rtree SELECT id, minx, maxx, miny, maxy FROM beside")
    return con.execute("SELECT COUNT(*) FROM beside").fetchone()[0]


def _row(way: _Way) -> tuple | None:
    """The `ways` row for a way of a kept kind, plus its coordinates, or None if too little is known."""
    if way.kind in _WITH_NODES:
        if len(way.coords) < 2:
            return None  # at the edge of an extract, a way can lose all but one node
        tags, node_ids = _kept_tags(way.kind, way.tags), np.asarray(way.refs, dtype="<i8").tobytes()
    elif way.kind in ("power", "venue"):
        if len(way.coords) < 2:
            return None
        tags, node_ids = _kept_tags(way.kind, way.tags), None
    else:
        # A footprint with a node missing would be a different shape, so drop it whole.
        if not way.complete or len(way.coords) < 4:
            return None
        tags, node_ids = _kept_tags(way.kind, way.tags), None
    coords = way.coords.astype("<f8", copy=False)
    return (way.id, way.kind, json.dumps(tags, ensure_ascii=False, separators=(",", ":")), coords.tobytes(),
            node_ids, coords)


def _kept_tags(kind: str, tags: dict[str, str]) -> dict[str, str]:
    """The tags the index keeps for a way of this kind: all of a road's, `LINE_TAGS` of a railway's or path's and
    `SERVICE_TAGS` of a service way's."""
    if kind in ("railway", "path"):
        return {k: v for k, v in tags.items() if k in LINE_TAGS}
    if kind == "service":
        return {k: v for k, v in tags.items() if k in SERVICE_TAGS}
    if kind == "building":
        return _building_tags(tags)
    if kind == "venue":
        return {k: v for k, v in tags.items() if k in VENUE_TAGS} | _building_tags(tags)
    if kind == "power":
        return _power_tags(tags)
    return tags


def _building_tags(tags: dict[str, str]) -> dict[str, str]:
    """Only a building's shape and height: addresses and names would bloat a national index for nothing."""
    return {k: v for k, v in tags.items()
            if k == "building" or k.startswith(("building:", "roof:")) or k in ("height", "min_height")}


def _power_tags(tags: dict[str, str]) -> dict[str, str]:
    """What a power line's model needs: its kind, voltage, circuits and whether it's overhead."""
    return {k: v for k, v in tags.items()
            if k in ("power", "voltage", "circuits", "cables", "wires", "location", "line", "frequency", SUPPORTS_TAG)}


def _insert(con: sqlite3.Connection, kind: str, rows: list[tuple]) -> None:
    if not rows:
        return
    con.executemany("INSERT OR REPLACE INTO ways (id, kind, tags_json, coords, node_ids) VALUES (?, ?, ?, ?, ?)",
                    [r[:5] for r in rows])
    # Each way's box, for the whole batch at once: numpy's per-call overhead outweighs a 5-node way.
    coords = [r[5] for r in rows]
    starts = np.cumsum([0] + [len(c) for c in coords[:-1]])
    flat = np.concatenate(coords)
    lo, hi = np.minimum.reduceat(flat, starts, axis=0), np.maximum.reduceat(flat, starts, axis=0)
    con.executemany(f"INSERT OR REPLACE INTO {_RTREE[kind]} (id, minx, maxx, miny, maxy) VALUES (?, ?, ?, ?, ?)",
                    zip([r[0] for r in rows], lo[:, 0].tolist(), hi[:, 0].tolist(), lo[:, 1].tolist(),
                        hi[:, 1].tolist()))


def _location_store(locations: str | None) -> str:
    import osmium.index

    has = osmium.index.map_types()
    return locations or next(t for t in LOCATIONS if t in has)


def _open_reader(src: Path, reader: str, locations: str | None) -> tuple[Iterator[_Way | None], dict[str, str]]:
    if reader not in ("auto", "osmium", "xml"):
        raise ValueError(f"reader must be auto, osmium or xml, not {reader!r}")
    if reader == "auto":
        try:
            import osmium
            reader = "osmium"
        except ModuleNotFoundError as e:
            if e.name != "osmium":
                raise  # osmium is there, but something it needs isn't
            reader = "xml"
        except ImportError as e:
            # Installed but unloadable (e.g. a missing system library): say so, don't fall back to XML.
            raise RuntimeError(f"pyosmium is installed but failed to load: {e}") from e
    if reader == "xml":
        if not src.name.lower().endswith(XML_SUFFIXES):
            raise RuntimeError(f"{src.name}: reading anything but .osm XML needs pyosmium "
                               "(pip install -e .[osm])")
        found = {"road_nodes": {}, "bus_stops": {}, "turn_bans": {}}
        return _read_xml(src, **found), {"reader": "xml", **found}
    return _read_osmium(src, locations)


def _read_osmium(src: Path, locations: str | None) -> tuple[Iterator[_Way | None], dict[str, str]]:
    """Ways through pyosmium. Yields None for a highway, railway, building or power way that isn't kept."""
    try:
        import osmium
        import osmium.geom
        import osmium.io
        import osmium.version
    except ModuleNotFoundError as e:
        if e.name != "osmium":
            raise
        raise RuntimeError("pyosmium isn't installed: pip install -e .[osm]") from None
    except ImportError as e:
        raise RuntimeError(f"pyosmium is installed but failed to load: {e}") from e

    # Geofabrik records the time of the data in the header; a closed reader leaves no threads behind.
    with osmium.io.Reader(str(src), osmium.osm.NOTHING) as r:
        timestamp = r.header().get("osmosis_replication_timestamp", "")

    # Every node goes through the location store before the filters, so ways get their
    # coordinates; only ways tagged highway, railway, building or power ever reach Python.
    fp = (osmium.FileProcessor(str(src))
          .with_locations(_location_store(locations))
          .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
          .with_filter(osmium.filter.KeyFilter("highway", "railway", "building", "power", "barrier", "natural",
                                               "building:part")))
    # The nodes a road may carry a signal, crossing or sign on (`is_road_node`): a pass over the nodes with those keys,
    # before the ways, which keep those on a drivable road. Their locations are on libosmium's 1e-7 degree grid.
    # The bus stops come from the same pass.
    tagged, stops = {}, {}
    for n in (osmium.FileProcessor(str(src), osmium.osm.NODE)
              .with_filter(osmium.filter.KeyFilter("highway", "barrier", "railway", ROAD_NODE_FORD,
                                                     *ROAD_NODE_KEYS))):
        road_node, stop = is_road_node(n.tags), n.tags.get("highway") == BUS_STOP
        if (road_node or stop) and n.location.valid():
            node = (n.location.lon, n.location.lat, {t.k: t.v for t in n.tags})
            if road_node:
                tagged[n.id] = node
            if stop:
                stops[n.id] = node
    # The turn bans: a pass over the relations tagged `restriction` alone.
    bans = {}
    letters = {"n": "node", "w": "way", "r": "relation"}
    for r in (osmium.FileProcessor(str(src), osmium.osm.RELATION)
              .with_filter(osmium.filter.KeyFilter("restriction"))):
        tags = {t.k: t.v for t in r.tags}
        ban = turn_ban(tags, [(letters.get(m.type, m.type), m.ref, m.role) for m in r.members])
        if ban is not None:
            bans[r.id] = (*ban, tags)
    header = {"reader": f"pyosmium {osmium.version.pyosmium_release}", "osm_timestamp": timestamp,
              "road_nodes": tagged, "bus_stops": stops, "turn_bans": bans}
    # Which nodes are towers and poles, for the power lines' supports: a pass over tagged nodes only (about 650,000
    # for Australia), before the ways.
    supports = {n.id: _SUPPORT_CODE[n.tags.get("power")]
                for n in osmium.FileProcessor(str(src), osmium.osm.NODE)
                .with_filter(osmium.filter.TagFilter(*(("power", v) for v in _SUPPORT_CODE)))}
    wkb = osmium.geom.WKBFactory()
    every_node = osmium.geom.use_nodes.ALL  # keep repeated locations, so coordinates line up with node ids

    def ways() -> Iterator[_Way | None]:
        # Per-node access from Python costs microseconds a node, and a national extract has tens
        # of millions of them, so coordinates come from one WKB call per way. Only roads, railways
        # and paths keep node ids (power lines read them for their supports). A way with a node of
        # unknown location (the edge of an extract) can't be made into WKB, so it takes the slow
        # path, which drops that node.
        for w in fp:
            tags = w.tags
            building = tags.get("building")
            kind = _kind_of(tags, w.is_closed())
            if kind is None:
                if _counted(tags):
                    yield None
                continue
            try:
                coords = _wkb_coords(wkb.create_linestring(w, every_node))
                refs = [n.ref for n in w.nodes] if kind in (*_WITH_NODES, "power") else None
                complete = True
            except Exception:  # pyosmium raises InvalidLocationError, or a geometry error for one node
                refs, points = [], []
                for n in w.nodes:
                    loc = n.location
                    if loc.valid():
                        refs.append(n.ref)
                        points.append((loc.lon, loc.lat))
                complete = len(refs) == len(w.nodes)
                coords = np.array(points, dtype="<f8").reshape(-1, 2)
                refs = refs if kind in (*_WITH_NODES, "power") else None
            # Reading tags costs microseconds each, and most footprints are tagged building=yes alone.
            tag_dict = {"building": building} if kind == "building" and len(tags) == 1 else dict(tags)
            if kind == "power":
                tag_dict[SUPPORTS_TAG] = "".join(supports.get(r, "-") for r in refs)
                refs = None
            yield _Way(w.id, kind, tag_dict, coords, refs, complete)

    return ways(), header


def _wkb_coords(wkb_hex: str) -> np.ndarray:
    """(n, 2) coordinates of a WKB LineString, as pyosmium's WKBFactory writes it (hex, no SRID)."""
    b = bytes.fromhex(wkb_hex)
    order = "<" if b[0] == 1 else ">"
    geom_type, n = struct.unpack(order + "II", b[1:9])
    if geom_type != 2:
        raise ValueError(f"expected a WKB LineString, not geometry type {geom_type}")
    return np.frombuffer(b, dtype=order + "f8", count=2 * n, offset=9).reshape(n, 2)


def _open_xml(src: Path) -> BinaryIO:
    name = src.name.lower()
    if name.endswith(".gz"):
        return gzip.open(src, "rb")
    if name.endswith(".bz2"):
        return bz2.open(src, "rb")
    return src.open("rb")


def _fixed(value: str) -> float:
    """A coordinate on OSM's 1e-7 degree grid, as libosmium stores it, so both readers agree exactly."""
    return round(float(value) * 10_000_000) / 10_000_000


def _read_xml(src: Path, road_nodes: dict, bus_stops: dict, turn_bans: dict) -> Iterator[_Way | None]:
    """Ways from an OSM XML file, in one pass (nodes come before ways in a well-formed file).

    Yields None for a highway, railway, building or power way that isn't kept, like the pyosmium reader. As
    they're read, `road_nodes` is filled with the nodes `is_road_node` keeps and `bus_stops` with the bus stops (id ->
    lon, lat, tags), before the ways, and `turn_bans` with the relations `turn_ban` keeps (id -> via, from, to, tags),
    after them.
    """
    nodes: dict[int, tuple[float, float]] = {}
    supports: dict[int, str] = {}
    with _open_xml(src) as f:
        events = ET.iterparse(f, events=("start", "end"))
        _, root = next(events)
        for event, el in events:
            if event != "end" or el.tag not in ("node", "way", "relation"):
                continue
            if el.tag == "node":
                lon, lat = el.get("lon"), el.get("lat")
                if lon is not None and lat is not None:
                    nodes[int(el.get("id"))] = (_fixed(lon), _fixed(lat))
                node_tags = {t.get("k"): t.get("v") for t in el.iter("tag")}
                if node_tags.get("power") in _SUPPORT_CODE:
                    supports[int(el.get("id"))] = _SUPPORT_CODE[node_tags["power"]]
                if lon is not None and lat is not None:
                    if is_road_node(node_tags):
                        road_nodes[int(el.get("id"))] = (*nodes[int(el.get("id"))], node_tags)
                    if node_tags.get("highway") == BUS_STOP:
                        bus_stops[int(el.get("id"))] = (*nodes[int(el.get("id"))], node_tags)
            elif el.tag == "relation":
                tags = {t.get("k"): t.get("v") for t in el.iter("tag")}
                ban = turn_ban(tags, [(m.get("type"), int(m.get("ref")), m.get("role") or "")
                                      for m in el.iter("member")])
                if ban is not None:
                    turn_bans[int(el.get("id"))] = (*ban, tags)
            elif el.tag == "way":
                tags = {t.get("k"): t.get("v") for t in el.iter("tag")}
                if _counted(tags) or any(k in tags for k in ("barrier", "natural", "building:part")):
                    all_refs = [int(nd.get("ref")) for nd in el.iter("nd")]
                    closed = len(all_refs) > 1 and all_refs[0] == all_refs[-1]
                    kind = _kind_of(tags, closed)
                    if kind is None:
                        if _counted(tags):
                            yield None
                    else:
                        refs = [r for r in all_refs if r in nodes]
                        coords = np.array([nodes[r] for r in refs], dtype="<f8").reshape(-1, 2)
                        if kind == "power":
                            tags[SUPPORTS_TAG] = "".join(supports.get(r, "-") for r in refs)
                        yield _Way(int(el.get("id")), kind, tags, coords, refs if kind in _WITH_NODES else None,
                                   len(refs) == len(all_refs))
            root.clear()  # keep memory flat: each top-level element is finished with


# ----- querying -----

def _connect(index_path: str | os.PathLike) -> sqlite3.Connection:
    path = Path(index_path)
    if not path.is_file():
        raise IndexUnavailable(f"no OSM index at {path}; build one with "
                               "`python -m mapcreator.providers.osm.index build <extract> <index>`")
    # Read-only and immutable: no locks, no journal, works on a read-only mount.
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        row = con.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
    except sqlite3.DatabaseError as e:
        con.close()
        raise IndexUnavailable(f"{path.name} is not an OSM index ({e})") from e
    if row is None or row[0] not in READABLE_SCHEMAS:
        con.close()
        raise IndexUnavailable(f"{path.name} was built for another index layout; rebuild it")
    return con


def _check_bbox(bbox) -> tuple[float, float, float, float]:
    west, south, east, north = (float(v) for v in bbox)
    if not (np.isfinite([west, south, east, north]).all() and west < east and south < north):
        raise ValueError(f"bounding box must be west < east and south < north, not {bbox!r}")
    return west, south, east, north


def _candidates(con: sqlite3.Connection, kind: str, bbox: tuple[float, float, float, float]) -> list[tuple]:
    """Rows whose box overlaps `bbox` (west, south, east, north), in way id order for repeatable builds."""
    west, south, east, north = bbox
    return con.execute(
        f"SELECT w.id, w.tags_json, w.coords, w.node_ids FROM {_RTREE[kind]} r JOIN ways w ON w.id = r.id "
        "WHERE r.minx <= ? AND r.maxx >= ? AND r.miny <= ? AND r.maxy >= ? ORDER BY w.id",
        (east, west, north, south)).fetchall()


def _schema(con: sqlite3.Connection) -> str:
    return con.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()[0]


def query(index_path: str | os.PathLike, bbox: tuple[float, float, float, float]) -> dict:
    """The drivable roads crossing `bbox` as Overpass JSON: `{"elements": [nodes..., ways...]}`.

    `bbox` is west, south, east, north in WGS84 degrees (the order of `Region.bbox` and shapely's
    `bounds`). Like Overpass's `way(bbox); (._;>;);`, a way is included whole, with every node,
    if any part of it crosses the box. Nodes carry no tags; the graph doesn't use them.
    """
    area = _check_bbox(bbox)
    with closing(_connect(index_path)) as con:
        rows = _candidates(con, "road", area)
    return _overpass_json(rows, area)


def railways_and_paths(index_path: str | os.PathLike, bbox: tuple[float, float, float, float]) -> dict:
    """The railways and paths crossing `bbox` as Overpass JSON, like `query` gives the roads: each way whole, with
    its node ids (a path or railway meeting a road at grade shares a node with it; a bridge doesn't) and `LINE_TAGS`
    of its tags. Never routed on: `graph.build` must not be given them with the roads.

    An index built before railways and paths were kept (layouts 1 and 2) raises `IndexUnavailable`, and the caller
    goes on without them until the index is rebuilt.
    """
    area = _check_bbox(bbox)
    with closing(_connect(index_path)) as con:
        if _schema(con) in ("1", "2"):
            raise IndexUnavailable(f"{Path(index_path).name} was built before railways and paths were indexed; "
                                   "rebuild it")
        rows = sorted(_candidates(con, "railway", area) + _candidates(con, "path", area), key=lambda r: r[0])
    return _overpass_json(rows, area)


def service_ways(index_path: str | os.PathLike, bbox: tuple[float, float, float, float]) -> dict:
    """The service roads and tracks crossing `bbox` (`overpass.SERVICE`: driveways among them) as Overpass JSON, like
    `query` gives the roads: each way whole, with its node ids (a driveway meets the road it leaves at a shared node)
    and `SERVICE_TAGS` of its tags (`DRIVEWAY_TAGS` in a layout 4 index). Here only to keep their mouths clear: never
    given a stub, never a crossing. The route is found on the roads, the tracks and the public service roads
    (`tracks`), never on the rest.

    An index built before they were kept (layouts 1 to 3) raises `IndexUnavailable`, and the caller goes on without
    them until the index is rebuilt.
    """
    area = _check_bbox(bbox)
    with closing(_connect(index_path)) as con:
        if _schema(con) in ("1", "2", "3"):
            raise IndexUnavailable(f"{Path(index_path).name} was built before driveways, service roads and tracks "
                                   "were indexed; rebuild it")
        rows = _candidates(con, "service", area)
    return _overpass_json(rows, area)


def tracks(index_path: str | os.PathLike, bbox: tuple[float, float, float, float]) -> tuple[dict, bool]:
    """The tracks (`highway=track`) and public service roads (`overpass.public_service`) crossing `bbox` as Overpass
    JSON, like `service_ways` gives them: the ways a route may be found on besides the roads (`overpass.route_way`).
    And whether the tracks can be routed on: a layout 5 index keeps the tags a route on a track needs (`TRACK_TAGS`:
    its grade above all), and a layout 4 one doesn't, so its tracks come back with False, for the router to name and
    refuse. A service road's `service` and access tags are in both layouts (`DRIVEWAY_TAGS`).

    An index built before service roads and tracks were kept (layouts 1 to 3) raises `IndexUnavailable`.
    """
    area = _check_bbox(bbox)
    with closing(_connect(index_path)) as con:
        schema = _schema(con)
        if schema in ("1", "2", "3"):
            raise IndexUnavailable(f"{Path(index_path).name} was built before driveways, service roads and tracks "
                                   "were indexed; rebuild it")
        rows = [r for r in _candidates(con, "service", area) if route_way(json.loads(r[1]))]
        if has_raceways(con):
            rows = sorted(rows + _candidates(con, "raceway", area), key=lambda r: r[0])
    return _overpass_json(rows, area), schema not in ("1", "2", "3", "4")


def has_raceways(con: sqlite3.Connection) -> bool:
    """Whether an open index holds the raceways and what stands beside them: built since they were kept."""
    return con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'raceway_rtree'"
                       ).fetchone() is not None


def venue(index_path: str | os.PathLike, bbox: tuple[float, float, float, float]) -> list[dict]:
    """What stands beside a raceway in `bbox`: the barriers, sand and gravel kept near it, and the buildings, each
    `{"id", "tags", "lonlat"}` in way id order. An index built before raceways were kept raises `IndexUnavailable`."""
    area = _check_bbox(bbox)
    with closing(_connect(index_path)) as con:
        if not has_raceways(con):
            raise IndexUnavailable(f"{Path(index_path).name} was built before raceways were indexed; rebuild it")
        rows = sorted(_candidates(con, "venue", area) + _candidates(con, "building", area), key=lambda r: r[0])
    return [{"id": r[0], "tags": json.loads(r[1]), "lonlat": np.frombuffer(r[2], dtype="<f8").reshape(-1, 2).tolist()}
            for r in rows]


def as_venue(data: dict) -> list[dict]:
    """An Overpass answer (`overpass.venue_query_for_bbox`) as `venue` gives what the index keeps."""
    elements = data.get("elements", [])
    located = {e["id"]: [e["lon"], e["lat"]] for e in elements if e.get("type") == "node" and "lon" in e}
    out = []
    for e in sorted((e for e in elements if e.get("type") == "way"), key=lambda e: e["id"]):
        tags, refs = e.get("tags") or {}, [r for r in e.get("nodes") or [] if r in located]
        kind = _kind_of(tags, len(refs) > 1 and refs[0] == refs[-1])
        if kind in ("venue", "building") and len(refs) >= 2:
            kept = _kept_tags(kind, tags) | ({"name": tags["name"]} if "name" in tags else {})
            out.append({"id": e["id"], "tags": kept, "lonlat": [located[r] for r in refs]})
    return out


def has_road_nodes(con: sqlite3.Connection) -> bool:
    """Whether an open index holds the tagged road nodes: layout 4, built since they were kept."""
    return _schema(con) not in ("1", "2", "3") and con.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'road_nodes'").fetchone() is not None


def has_traffic_calming(index_path: str | os.PathLike) -> bool:
    """Whether an index was built since the road nodes' `traffic_calming` tags were kept (its `road_node_keys`)."""
    with closing(_connect(index_path)) as con:
        found = con.execute("SELECT value FROM meta WHERE key = 'road_node_keys'").fetchone()
    return found is not None and TRAFFIC_CALMING in found[0].split("|")


_IN_BATCH = 900  # node ids per query, under SQLite's older limit of 999 parameters


def road_nodes(index_path: str | os.PathLike, bbox: tuple[float, float, float, float]) -> dict:
    """The tagged nodes on the drivable roads crossing `bbox` (`is_road_node`: traffic signals, crossings, stop and
    give-way signs, mapped signs) as Overpass JSON, `{"elements": [nodes...]}` in node id order, each with
    `road_node_tags` of its tags. The roads are those `query` gives, each whole, so a node may lie outside the box, as
    Overpass's `(._;>;)` gives it. Which way a node is on, and where, is in those ways' node ids.

    An index without them, built before layout 4 or a layout 4 one built before they were kept (it has no
    `road_nodes` table), raises `IndexUnavailable`, and the caller goes on without them until the index is rebuilt.
    """
    area = _check_bbox(bbox)
    with closing(_connect(index_path)) as con:
        if not has_road_nodes(con):
            raise IndexUnavailable(f"{Path(index_path).name} was built before the tagged road nodes (traffic signals, "
                                   "crossings, stop and give-way signs) were indexed; rebuild it")
        roads = _overpass_json(_candidates(con, "road", area), area)
        on_roads = {n for e in roads["elements"] if e["type"] == "way" for n in e["nodes"]}
        on_tracks: set[int] = set()
        if _schema(con) not in ("1", "2", "3", "4", "5"):  # layout 6 keeps the tracks' gates and fords too
            tracks = _overpass_json([r for r in _candidates(con, "service", area) if route_way(json.loads(r[1]))], area)
            on_tracks = {n for e in tracks["elements"] if e["type"] == "way" for n in e["nodes"]} - on_roads
        ids = sorted(on_roads | on_tracks)
        found = []
        for k in range(0, len(ids), _IN_BATCH):
            part = ids[k:k + _IN_BATCH]
            found += con.execute(f"SELECT id, lon, lat, tags_json FROM road_nodes WHERE id IN "
                                 f"({','.join('?' * len(part))})", part).fetchall()
        found = [r for r in found if r[0] in on_roads or is_track_node(json.loads(r[3]))]
    return {"version": 0.6, "generator": "mapcreator osm index",
            "elements": [{"type": "node", "id": i, "lat": lat, "lon": lon, "tags": json.loads(t)}
                         for i, lon, lat, t in sorted(found)]}


def street_details(index_path: str | os.PathLike, bbox: tuple[float, float, float, float]) -> dict:
    """The bus stops in `bbox` and the turn bans at the nodes of the drivable roads crossing it, as Overpass JSON:
    `{"elements": [nodes..., relations...]}`, each kind in id order, with `BUS_STOP_TAGS` and `TURN_BAN_TAGS` of
    their tags.

    An index built before they were kept (layouts 1 to 6) raises `IndexUnavailable`, and the caller goes on without
    them until the index is rebuilt.
    """
    area = west, south, east, north = _check_bbox(bbox)
    with closing(_connect(index_path)) as con:
        if _schema(con) in ("1", "2", "3", "4", "5", "6"):
            raise IndexUnavailable(f"{Path(index_path).name} was built before bus stops and turn bans were indexed; "
                                   "rebuild it")
        # The R*Tree keeps 32-bit boxes, a little larger than the point, so the stop's own position decides.
        stops = con.execute(
            "SELECT b.id, b.lon, b.lat, b.tags_json FROM bus_stop_rtree r JOIN bus_stops b ON b.id = r.id "
            "WHERE r.minx <= ? AND r.maxx >= ? AND r.miny <= ? AND r.maxy >= ? "
            "AND b.lon BETWEEN ? AND ? AND b.lat BETWEEN ? AND ? ORDER BY b.id",
            (east, west, north, south, west, east, south, north)).fetchall()
        roads = _overpass_json(_candidates(con, "road", area), area)
        ids = sorted({n for e in roads["elements"] if e["type"] == "way" for n in e["nodes"]})
        bans = []
        for k in range(0, len(ids), _IN_BATCH):
            part = ids[k:k + _IN_BATCH]
            bans += con.execute(f"SELECT id, via, from_way, to_way, tags_json FROM turn_bans WHERE via IN "
                                f"({','.join('?' * len(part))})", part).fetchall()
    return {"version": 0.6, "generator": "mapcreator osm index",
            "elements": [_stop_json(i, lon, lat, json.loads(t)) for i, lon, lat, t in stops]
            + [_ban_json(i, via, a, b, json.loads(t)) for i, via, a, b, t in sorted(bans)]}


def _stop_json(i: int, lon: float, lat: float, tags: dict) -> dict:
    return {"type": "node", "id": i, "lat": lat, "lon": lon, "tags": tags}


def _ban_json(i: int, via: int, from_way: int, to_way: int, tags: dict) -> dict:
    members = [{"type": "way", "ref": from_way, "role": "from"}, {"type": "node", "ref": via, "role": "via"},
               {"type": "way", "ref": to_way, "role": "to"}]
    return {"type": "relation", "id": i, "members": members, "tags": tags}


def as_indexed_details(data: dict) -> dict:
    """An Overpass answer to `overpass.street_details_query_for_bbox` as `street_details` gives it: the bus stops and
    the turn bans the index keeps, with the tags it keeps of them."""
    stops, bans = [], []
    for e in sorted(data.get("elements", []), key=lambda e: e["id"]):
        tags = e.get("tags") or {}
        if e.get("type") == "node" and "lon" in e and tags.get("highway") == BUS_STOP:
            stops.append(_stop_json(e["id"], e["lon"], e["lat"], _only(tags, BUS_STOP_TAGS)))
        elif e.get("type") == "relation":
            ban = turn_ban(tags, [(m["type"], m["ref"], m.get("role") or "") for m in e.get("members") or []])
            if ban is not None:
                bans.append(_ban_json(e["id"], *ban, _only(tags, TURN_BAN_TAGS)))
    out = {"version": data.get("version", 0.6), "generator": data.get("generator", ""), "elements": stops + bans}
    if data.get("remark"):
        out["remark"] = data["remark"]
    return out


def as_indexed_nodes(data: dict) -> dict:
    """An Overpass answer for the roads (or the service roads and tracks) narrowed to the tagged road nodes the index
    keeps (`road_nodes`): the nodes of its road ways, and of its tracks and public service roads a route may use, that
    `is_road_node` keeps, in node id order, with `road_node_tags` of their tags. So the development fallback, whose
    answers carry every node's tags, gives what the index gives."""
    elements = data.get("elements", [])
    on_roads, on_tracks = set(), set()
    for e in elements:
        if e.get("type") == "way":
            tags, refs = e.get("tags") or {}, e.get("nodes") or []
            closed = len(refs) > 1 and refs[0] == refs[-1]
            kind = _kind_of(tags, closed)
            if kind == "road":
                on_roads.update(refs)
            elif kind == "service" and route_way(tags):
                on_tracks.update(refs)
    nodes = [{"type": "node", "id": e["id"], "lat": e["lat"], "lon": e["lon"], "tags": road_node_tags(e["tags"])}
             for e in elements if e.get("type") == "node" and "lon" in e
             and ((e["id"] in on_roads and is_road_node(e.get("tags") or {}))
                  or (e["id"] in on_tracks and is_track_node(e.get("tags") or {})))]
    out = {"version": data.get("version", 0.6), "generator": data.get("generator", ""),
           "elements": sorted(nodes, key=lambda n: n["id"])}
    if data.get("remark"):
        out["remark"] = data["remark"]
    return out


def as_indexed(data: dict, kinds: tuple[str, ...]) -> dict:
    """An Overpass answer narrowed to what the index keeps of the given kinds ("road", "railway", "path", "service"),
    so the
    development fallback answers as the index does: those kinds' ways in way id order, with the tags the index keeps
    and the nodes they use (untagged). Overpass selects by one tag at a time, so a way the index files under another
    kind is left out: a residential street that also carries `railway=abandoned` is a road, not a railway."""
    elements = data.get("elements", [])
    located = {e["id"]: (e["lon"], e["lat"]) for e in elements if e.get("type") == "node" and "lon" in e}
    used: dict[int, tuple[float, float]] = {}
    ways = []
    for e in sorted((e for e in elements if e.get("type") == "way"), key=lambda e: e["id"]):
        tags, refs = e.get("tags") or {}, e.get("nodes") or []
        closed = len(refs) > 1 and refs[0] == refs[-1]
        kind = _kind_of(tags, closed)
        if kind not in kinds or kind not in _WITH_NODES:
            continue
        refs = [r for r in refs if r in located]
        if len(refs) < 2:
            continue
        used.update((r, located[r]) for r in refs)
        ways.append({"type": "way", "id": e["id"], "nodes": refs, "tags": _kept_tags(kind, tags)})
    nodes = [{"type": "node", "id": i, "lat": lat, "lon": lon} for i, (lon, lat) in sorted(used.items())]
    out = {"version": data.get("version", 0.6), "generator": data.get("generator", ""), "elements": nodes + ways}
    if data.get("remark"):
        out["remark"] = data["remark"]
    return out


def _overpass_json(rows: list[tuple], area: tuple[float, float, float, float]) -> dict:
    """Overpass JSON for the candidate rows (id, tags_json, coords, node_ids) that cross `area`."""
    if not rows:
        return {"version": 0.6, "generator": "mapcreator osm index", "elements": []}
    coords = [np.frombuffer(r[2], dtype="<f8").reshape(-1, 2) for r in rows]
    # The R*Tree matches on boxes; a long curving road can box the area without entering it.
    which = np.repeat(np.arange(len(rows)), [len(c) for c in coords])
    crosses = shapely.intersects(shapely.linestrings(np.concatenate(coords), indices=which), shapely.box(*area))

    nodes: dict[int, tuple[float, float]] = {}
    ways = []
    for (way_id, tags_json, _, ids_blob), xy, keep in zip(rows, coords, crosses):
        if not keep:
            continue
        ids = np.frombuffer(ids_blob, dtype="<i8").tolist()
        nodes.update(zip(ids, xy.tolist()))
        ways.append({"type": "way", "id": way_id, "nodes": ids, "tags": json.loads(tags_json)})
    elements = [{"type": "node", "id": i, "lat": lat, "lon": lon} for i, (lon, lat) in sorted(nodes.items())]
    return {"version": 0.6, "generator": "mapcreator osm index", "elements": elements + ways}


def buildings(index_path: str | os.PathLike, bbox: tuple[float, float, float, float],
              epsg: int) -> list[shapely.Polygon]:
    """Building footprints intersecting `bbox`, as polygons in EPSG:`epsg`.

    `bbox` is minx, miny, maxx, maxy in the same metric CRS, the contract theLIST's building
    provider has, because the scenery stage works in the region's CRS. Self-touching rings are
    repaired with a zero buffer and split into their parts. Buildings mapped as multipolygon
    relations (courtyards, complexes) aren't in the index.
    """
    return [poly for poly, _ in building_records(index_path, bbox, epsg)]


def building_records(index_path: str | os.PathLike, bbox: tuple[float, float, float, float],
                     epsg: int) -> list[tuple[shapely.Polygon, dict]]:
    """As `buildings`, each footprint with its tags (`building`, `building:*`, `roof:*`, `height`, `min_height`)."""
    minx, miny, maxx, maxy = _check_bbox(bbox)
    lonlat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform_bounds(minx, miny, maxx, maxy,
                                                                                 densify_pts=21)
    with closing(_connect(index_path)) as con:
        rows = _candidates(con, "building", _check_bbox(lonlat))
    if not rows:
        return []
    rings = [np.frombuffer(r[2], dtype="<f8").reshape(-1, 2) for r in rows]
    x, y = Transformer.from_crs(LONLAT_CRS, epsg, always_xy=True).transform(*np.concatenate(rings).T)
    xy = np.column_stack([x, y])
    area = shapely.box(minx, miny, maxx, maxy)
    out: list[tuple[shapely.Polygon, dict]] = []
    for row, ring in zip(rows, np.split(xy, np.cumsum([len(r) for r in rings])[:-1])):
        tags = json.loads(row[1]) if row[1] else {}
        poly = shapely.Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        for part in (poly.geoms if poly.geom_type == "MultiPolygon" else [poly]):
            if not part.is_empty and part.intersects(area):
                out.append((part, tags))
    return out


def power_lines(index_path: str | os.PathLike, bbox: tuple[float, float, float, float], epsg: int) -> list:
    """Overhead power lines crossing `bbox` (minx, miny, maxx, maxy in EPSG:`epsg`, like `buildings`), as
    `core.power.Line`s in that CRS. Underground and underwater lines and busbars are left out. Every vertex is a
    support. Vertices mapped as power=tower or power=pole carry that design; where a mapper drew a line
    sparsely, `power.densify` adds evenly spaced supports between vertices that aren't both mapped supports."""
    from mapcreator.core import power

    minx, miny, maxx, maxy = _check_bbox(bbox)
    lonlat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform_bounds(minx, miny, maxx, maxy,
                                                                                 densify_pts=21)
    with closing(_connect(index_path)) as con:
        if _schema(con) == "1":
            raise IndexUnavailable(f"{Path(index_path).name} was built before power lines were indexed; rebuild it")
        rows = _candidates(con, "power", _check_bbox(lonlat))
    to_xy = Transformer.from_crs(LONLAT_CRS, epsg, always_xy=True)
    out = []
    for way_id, tags_json, coords_blob, _ in rows:
        tags = json.loads(tags_json)
        if tags.get("location") in ("underground", "underwater", "indoor") or tags.get("line") in ("busbar", "bay"):
            continue
        lon, lat = np.frombuffer(coords_blob, dtype="<f8").reshape(-1, 2).T
        x, y = to_xy.transform(lon, lat)
        kind = power.TRANSMISSION if tags.get("power") == "line" else power.DISTRIBUTION
        try:
            circuits = int(tags.get("circuits") or 0) or max(int(tags.get("cables") or 3) // 3, 1)
        except ValueError:
            circuits = 1
        codes = tags.get(SUPPORTS_TAG, "")
        designs = ([{"T": "tower", "P": "pole"}.get(ch, "") for ch in codes] if len(codes) == len(x)
                   else [""] * len(x))
        out.append(power.densify(power.Line(np.column_stack([x, y]), kind, power.parse_kv(tags.get("voltage")),
                                            circuits, f"OSM way {way_id}", designs=designs)))
    return out


def metadata(index_path: str | os.PathLike) -> dict[str, str]:
    """What the index was built from and when: source file name, OSM data timestamp, counts."""
    with closing(_connect(index_path)) as con:
        return dict(con.execute("SELECT key, value FROM meta").fetchall())


# ----- command line -----

def _mga_epsg(lon: float) -> int:
    """GDA94 / MGA zone for a longitude, for counting buildings in a lon/lat box."""
    return 28300 + int((lon + 180) // 6) + 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mapcreator.providers.osm.index",
                                 description="Build or inspect the local OSM index of roads, railways, paths, "
                                             "service roads and tracks, buildings and power lines.")
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="index an OSM extract (.osm.pbf needs pyosmium; .osm XML works without)")
    b.add_argument("extract", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--reader", choices=("auto", "osmium", "xml"), default="auto")
    b.add_argument("--locations", help="pyosmium node location store (default: in memory, the leanest it has); "
                                       "sparse_file_array,<file> keeps them in a file, slow without room to cache it")
    j = sub.add_parser("join", help="put two places' indexes together in a new file; what both hold is kept once")
    for name in ("first", "second", "out"):
        j.add_argument(name, type=Path)
    q = sub.add_parser("query", help="count the roads, railways, paths, service ways and buildings in a box, "
                                     "for debugging")
    q.add_argument("index", type=Path)
    for name in ("west", "south", "east", "north"):
        q.add_argument(name, type=float)
    q.add_argument("--epsg", type=int, help="metric CRS for the buildings query (default: the box's MGA zone)")
    q.add_argument("--json", action="store_true", help="print the roads as Overpass JSON")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    if args.command == "build":
        def report(c: dict[str, int]) -> None:
            print(f"  {c['roads']:,} roads, {c['railways']:,} railways, {c['paths']:,} paths, "
                  f"{c['service_ways']:,} service ways, {c['buildings']:,} buildings, {c['power_lines']:,} power lines "
                  f"({time.perf_counter() - t0:.0f} s)", file=sys.stderr, flush=True)

        counts = build_index(args.extract, args.out, reader=args.reader, locations=args.locations, progress=report)
        size_mb = args.out.stat().st_size / 1e6
        print(f"indexed {counts['roads']:,} roads, {counts['railways']:,} railways, {counts['paths']:,} paths, "
              f"{counts['service_ways']:,} service roads and tracks, "
              f"{counts['buildings']:,} buildings and {counts['power_lines']:,} power lines, "
              f"and {counts['road_nodes']:,} tagged nodes on the roads, {counts['bus_stops']:,} bus stops and "
              f"{counts['turn_bans']:,} turn bans"
              + "".join(f", {counts[kind]:,} {kind}" for kind in features.KINDS) + " features "
              f"({counts['skipped']:,} other ways skipped) from {args.extract.name} "
              f"in {time.perf_counter() - t0:.1f} s: {args.out.name}, {size_mb:,.1f} MB")
        return 0

    if args.command == "join":
        counts = join_indexes(args.first, args.second, args.out)
        print(f"joined {args.first.name} and {args.second.name}: {counts['roads']:,} roads, "
              f"{counts['buildings']:,} buildings" + "".join(f", {counts[kind]:,} {kind}" for kind in features.KINDS if kind in counts) + " features, "
              f"in {time.perf_counter() - t0:.1f} s: {args.out.name}, {args.out.stat().st_size / 1e6:,.1f} MB")
        return 0

    bbox = (args.west, args.south, args.east, args.north)
    meta = metadata(args.index)
    roads = query(args.index, bbox)
    t_roads = time.perf_counter() - t0
    t1 = time.perf_counter()
    try:
        lines = railways_and_paths(args.index, bbox)
    except IndexUnavailable:
        lines = None  # an index from before railways and paths were kept
    t_lines = time.perf_counter() - t1
    t1 = time.perf_counter()
    try:
        service = service_ways(args.index, bbox)
    except IndexUnavailable:
        service = None  # an index from before service roads and tracks were kept
    t_service = time.perf_counter() - t1
    t1 = time.perf_counter()
    try:
        tagged = road_nodes(args.index, bbox)
    except IndexUnavailable:
        tagged = None  # an index from before the tagged road nodes were kept
    t_nodes = time.perf_counter() - t1
    t1 = time.perf_counter()
    try:
        details = street_details(args.index, bbox)
    except IndexUnavailable:
        details = None  # an index from before bus stops and turn bans were kept
    t_details = time.perf_counter() - t1
    epsg = args.epsg or _mga_epsg((args.west + args.east) / 2)
    projected = Transformer.from_crs(LONLAT_CRS, epsg, always_xy=True).transform_bounds(*bbox, densify_pts=21)
    t1 = time.perf_counter()
    footprints = buildings(args.index, projected, epsg)
    t_buildings = time.perf_counter() - t1
    if args.json:
        print(json.dumps(roads))
        return 0
    n_nodes = sum(e["type"] == "node" for e in roads["elements"])
    print(f"index: {meta.get('source', '?')}, OSM data as of {meta.get('osm_timestamp') or 'unknown'}, "
          f"built {meta.get('built', '?')}")
    print(f"roads: {len(roads['elements']) - n_nodes:,} ways, {n_nodes:,} nodes ({t_roads:.3f} s)")
    if lines is None:
        print("railways and paths: not in this index (built before layout 3); rebuild it")
    else:
        ways = [e for e in lines["elements"] if e["type"] == "way"]
        n_rail = sum(w["tags"].get("highway") not in PATH_CLASSES for w in ways)
        print(f"railways and paths: {n_rail:,} railways, {len(ways) - n_rail:,} paths ({t_lines:.3f} s)")
    if service is None:
        print("service roads and tracks: not in this index (built before layout 4); rebuild it")
    else:
        ways = [e for e in service["elements"] if e["type"] == "way"]
        n_drive = sum(w["tags"].get("service") == "driveway" for w in ways)
        n_track = sum(w["tags"].get("highway") == "track" for w in ways)
        graded = (f", {sum('tracktype' in w['tags'] for w in ways if w['tags'].get('highway') == 'track'):,} "
                  "of them graded" if meta.get("schema") not in ("1", "2", "3", "4") else
                  ", without their grades (built before layout 5: tracks aren't routed)")
        print(f"service roads and tracks: {n_drive:,} driveways, {len(ways) - n_drive - n_track:,} other service "
              f"roads, {n_track:,} tracks{graded} ({t_service:.3f} s)")
    if tagged is None:
        print("tagged road nodes: not in this index (built before they were kept, in layout 4); rebuild it")
    else:
        found = [e["tags"] for e in tagged["elements"]]
        n_signals = sum(t.get("highway") == "traffic_signals" for t in found)
        n_crossings = sum(t.get("highway") == "crossing" or "crossing" in t for t in found)
        n_signs = sum(t.get("highway") in ("stop", "give_way") for t in found)
        print(f"tagged road nodes: {n_signals:,} traffic signals, {n_crossings:,} crossings, {n_signs:,} stop and "
              f"give-way signs, {len(found):,} in all ({t_nodes:.3f} s)")
    if details is None:
        print("bus stops and turn bans: not in this index (built before layout 7); rebuild it")
    else:
        n_stops = sum(e["type"] == "node" for e in details["elements"])
        print(f"bus stops and turn bans: {n_stops:,} bus stops, {len(details['elements']) - n_stops:,} turn bans "
              f"({t_details:.3f} s)")
    for kind in features.KINDS:
        try:
            print(f"{kind} features: {len(features.query(args.index, kind, projected, epsg)):,}")
        except IndexUnavailable:
            print(f"{kind} features: not in this index (built before they were kept); rebuild it")
    print(f"buildings: {len(footprints):,} in EPSG:{epsg} ({t_buildings:.3f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
