"""Drivable OSM roads in a bounding box (and the railways and paths that cross them, the service roads and tracks
that meet them, and the tagged nodes on them): from the local index when one is configured, else Overpass.

Production sets `osm_index` to a file built by `index.py` from a Geofabrik
extract. Without one, development falls back to an Overpass server, whose
answers are cached on disk so a repeated build never asks twice. Index
answers aren't cached: a query takes milliseconds, and a cache would go
stale whenever the index is rebuilt from a newer extract.

Both sources return the same Overpass-style JSON, which `graph.build` reads.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable

from mapcreator.config import Settings
from mapcreator.providers.osm import index, line_fixes, overpass

# Errors that mean the configured index can't be read, as opposed to a problem with the road.
INDEX_ERRORS = (index.IndexUnavailable, sqlite3.Error)


def for_bbox(bbox: tuple[float, float, float, float], settings: Settings, *,
             fetch: Callable[[str, Settings], dict] | None = None) -> dict:
    """Overpass-style JSON for the drivable roads crossing `bbox` (west, south, east, north, WGS84).

    `fetch` replaces `overpass.fetch` when the roads come from Overpass (for tests). A few stretches mapped well off
    the road come redrawn (`line_fixes`).
    """
    if settings.osm_index:
        return line_fixes.apply(index.query(settings.osm_index, bbox))
    west, south, east, north = bbox
    return line_fixes.apply((fetch or overpass.fetch)(overpass.query_for_bbox(south, west, north, east), settings))


def railways_and_paths_for_bbox(bbox: tuple[float, float, float, float], settings: Settings, *,
                                fetch: Callable[[str, Settings], dict] | None = None) -> dict:
    """Overpass-style JSON for the railways and paths crossing `bbox` (west, south, east, north, WGS84), from the
    same source as `for_bbox`. They are never routed on: they're what may cross the route on a bridge or under one.

    Overpass's answer is narrowed to what the index keeps (`index.as_indexed`): the same ways, tags and nodes, so a
    build finds the same crossings from either source. An index built before railways and paths were kept raises
    `index.IndexUnavailable` (one of `INDEX_ERRORS`), and the caller goes on without them.
    """
    if settings.osm_index:
        return line_fixes.follow(index.railways_and_paths(settings.osm_index, bbox))
    west, south, east, north = bbox
    data = (fetch or overpass.fetch)(overpass.railways_and_paths_query_for_bbox(south, west, north, east), settings)
    return line_fixes.follow(index.as_indexed(data, ("railway", "path")))


def service_ways_for_bbox(bbox: tuple[float, float, float, float], settings: Settings, *,
                          fetch: Callable[[str, Settings], dict] | None = None) -> dict:
    """Overpass-style JSON for the service roads and tracks crossing `bbox` (west, south, east, north, WGS84), from
    the same source as `for_bbox`: driveways among them. They are never given a stub or taken for a crossing; here
    they're where roadside objects keep out of a mouth (`core.junctions.find_driveways`). The tracks and public service
    roads a route may be found on come from `tracks_for_bbox`.

    Overpass's answer is narrowed to what the index keeps (`index.as_indexed`), as for the railways and paths. An index
    built before they were kept raises `index.IndexUnavailable` (one of `INDEX_ERRORS`), and the caller goes on
    without them.
    """
    if settings.osm_index:
        return line_fixes.follow(index.service_ways(settings.osm_index, bbox))
    west, south, east, north = bbox
    data = (fetch or overpass.fetch)(overpass.service_query_for_bbox(south, west, north, east), settings)
    return line_fixes.follow(index.as_indexed(data, ("service",)))


def tracks_for_bbox(bbox: tuple[float, float, float, float], settings: Settings, *,
                    fetch: Callable[[str, Settings], dict] | None = None) -> tuple[dict, bool]:
    """Overpass-style JSON for the tracks (`highway=track`), public service roads (`overpass.public_service`) and
    raceways (`highway=raceway`; none from an index built before they were kept) crossing `bbox` (west, south, east,
    north, WGS84), from the same source as `for_bbox`: the ways a route may be found on besides the roads
    (`overpass.route_way`); and whether the tracks carry the tags a route on them needs (`index.TRACK_TAGS`).

    From Overpass, they're the service query's, narrowed to what the index keeps (`index.as_indexed`), so a
    build routes on the same tracks from either source: True. A layout 4 index keeps its tracks without their grades:
    False, and the router refuses them by name. An index from before layout 4 raises `index.IndexUnavailable` (one of
    `INDEX_ERRORS`), and the caller routes without tracks.
    """
    if settings.osm_index:
        found, routable = index.tracks(settings.osm_index, bbox)
        return line_fixes.follow(found), routable
    west, south, east, north = bbox
    data = index.as_indexed((fetch or overpass.fetch)(overpass.service_query_for_bbox(south, west, north, east),
                                                      settings), ("service", "raceway"))
    ways = [e for e in data["elements"] if e["type"] == "way" and overpass.route_way(e["tags"])]
    used = {n for w in ways for n in w["nodes"]}
    nodes = [e for e in data["elements"] if e["type"] == "node" and e["id"] in used]
    return line_fixes.follow({**data, "elements": nodes + ways}), True


def venue_for_bbox(bbox: tuple[float, float, float, float], settings: Settings, *,
                   fetch: Callable[[str, Settings], dict] | None = None) -> list[dict]:
    """What stands beside a raceway in `bbox` (west, south, east, north, WGS84), from the same source as `for_bbox`:
    its barriers, sand and gravel, and its buildings, each `{"id", "tags", "lonlat"}` (`index.venue`). An index built
    before they were kept raises `index.IndexUnavailable` (one of `INDEX_ERRORS`)."""
    if settings.osm_index:
        return index.venue(settings.osm_index, bbox)
    west, south, east, north = bbox
    return index.as_venue((fetch or overpass.fetch)(overpass.venue_query_for_bbox(south, west, north, east), settings))


def road_nodes_for_bbox(bbox: tuple[float, float, float, float], settings: Settings, *,
                        fetch: Callable[[str, Settings], dict] | None = None) -> dict:
    """Overpass-style JSON for the tagged nodes on the drivable roads crossing `bbox` (west, south, east, north,
    WGS84), from the same source as `for_bbox`: traffic signals, crossings, stop and give-way signs and mapped signs
    (`index.is_road_node`), with the tags the index keeps of them (`index.road_node_tags`).

    From Overpass they come out of the roads query itself (its `out body` carries every node's tags), so the same
    query is asked, and answered from the cache when `for_bbox` has asked it, then narrowed to what the index keeps
    (`index.as_indexed_nodes`). An index built before they were kept raises `index.IndexUnavailable` (one of
    `INDEX_ERRORS`), and the caller goes on without them.
    """
    if settings.osm_index:
        return line_fixes.follow(index.road_nodes(settings.osm_index, bbox))
    west, south, east, north = bbox
    found = index.as_indexed_nodes((fetch or overpass.fetch)(overpass.query_for_bbox(south, west, north, east),
                                                             settings))
    return line_fixes.follow(merge_nodes(found, track_nodes_for_bbox(bbox, settings, fetch=fetch)))


def track_nodes_for_bbox(bbox: tuple[float, float, float, float], settings: Settings, *,
                         fetch: Callable[[str, Settings], dict] | None = None) -> dict:
    """From Overpass, the tagged nodes on the tracks and public service roads a route may use (`overpass.route_way`):
    their gates, cattle grids and fords (`index.is_road_node`), out of the service query `tracks_for_bbox` asks (so
    from the cache), as the index's layout 6 keeps them among its road nodes."""
    west, south, east, north = bbox
    return line_fixes.follow(index.as_indexed_nodes(
        (fetch or overpass.fetch)(overpass.service_query_for_bbox(south, west, north, east), settings)))


def street_details_for_bbox(bbox: tuple[float, float, float, float], settings: Settings, *,
                            fetch: Callable[[str, Settings], dict] | None = None) -> dict:
    """Overpass-style JSON for the bus stops in `bbox` (west, south, east, north, WGS84) and the turn bans at its
    roads' nodes, from the same source as `for_bbox`, narrowed to what the index keeps (`index.as_indexed_details`).
    An index built before they were kept raises `index.IndexUnavailable` (one of `INDEX_ERRORS`), and the caller goes
    on without them."""
    if settings.osm_index:
        return index.street_details(settings.osm_index, bbox)
    west, south, east, north = bbox
    return index.as_indexed_details((fetch or overpass.fetch)(
        overpass.street_details_query_for_bbox(south, west, north, east), settings))


def merge_nodes(*answers: dict) -> dict:
    """Overpass-style node answers joined, each node once, in node id order."""
    nodes = {e["id"]: e for a in answers for e in a["elements"]}
    return {**answers[0], "elements": [nodes[i] for i in sorted(nodes)]}


LINES_SELECTION = f"{overpass.RAILWAYS_FILTER} and {overpass.PATHS_FILTER}"
SERVICE_SELECTION = overpass.SERVICE_FILTER
DETAILS_SELECTION = f"{overpass.BUS_STOPS_FILTER} and {overpass.TURN_BANS_FILTER}"


def selection(settings: Settings) -> dict[str, str]:
    """How `for_bbox` picks the roads: the index's extract and its OSM data timestamp, or the Overpass filter.
    The route stage records it, and ATTRIBUTION.txt says it (`selection_note`)."""
    if settings.osm_index:
        meta = index.metadata(settings.osm_index)
        return {"index": meta.get("source", ""), "osm_timestamp": meta.get("osm_timestamp", "")}
    return {"overpass_filter": overpass.ROADS_FILTER}


def selection_note(sel: dict[str, str], *, build: str, source_url: str = "") -> str:
    """Where a track's recipients find how its OpenStreetMap data was selected, which ODbL 4.6 asks for when a
    track is made from a Derivative Database such as the index. `build` is `buildinfo.version()`, and
    `source_url` is where the code is published (`Settings.source_url`), left out when empty."""
    at = f" at {source_url}" if source_url else ""
    if sel.get("followed_m"):
        rest = selection_note({k: v for k, v in sel.items() if k != "followed_m"}, build=build, source_url=source_url)
        return (f"{rest} {sel['followed_m']} m of the route was moved sideways onto the road seen in the height "
                f"model that the track's ground is built on, credited above (src/mapcreator/core/road_bench.py{at}).")
    if sel.get("redrawn_ways"):
        rest = selection_note({k: v for k, v in sel.items() if k != "redrawn_ways"}, build=build, source_url=source_url)
        return (f"{rest} Short stretches of its way {', '.join(sel['redrawn_ways'].split())} were redrawn to follow the "
                f"road seen in the State's 2 m height model, © State of Tasmania, CC BY 4.0 "
                f"(src/mapcreator/providers/osm/line_fixes.py{at}).")
    if "index" in sel:
        extract = sel["index"] or "an OpenStreetMap extract"
        of = f", with data as of {sel['osm_timestamp']}" if sel.get("osm_timestamp") else ""
        return (f"The OpenStreetMap data was selected with mapcreator's index builder "
                f"(src/mapcreator/providers/osm/index.py{at}, build {build}) from {extract}{of}.")
    lines = (f" Railways and paths were selected with the filters {sel['overpass_lines_filter']}, narrowed to what "
             "the index builder keeps (src/mapcreator/providers/osm/index.py)." if sel.get("overpass_lines_filter")
             else "")
    service = (f" Service roads and tracks (any track the route drives, and the mouths kept clear) were selected with "
               f"the filter {sel['overpass_service_filter']}, narrowed the same way."
               if sel.get("overpass_service_filter") else "")
    details = (f" Bus stops and turn bans were selected with the filters {sel['overpass_details_filter']}, narrowed "
               "the same way." if sel.get("overpass_details_filter") else "")
    return (f"The OpenStreetMap data was selected from an Overpass API server with the filter "
            f"{sel['overpass_filter']} around the route (src/mapcreator/providers/osm/overpass.py{at}, "
            f"build {build}).{lines}{service}{details}")
