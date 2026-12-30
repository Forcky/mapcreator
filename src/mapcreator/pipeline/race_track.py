"""Race tracks in the pipeline: which routes are one, what stands round them, and the calls to `core.race`'s items.

A route driven mostly on `highway=raceway` is a race track: no job field says so. So is a circuit round one of the few
tracks on public roads (`as_raceways`). The route stage writes what OSM and the
venue's own facts (`providers.venues`) know of the place to `venue.json`, and the stages after it build a race track
instead of a country road wherever that file is there (`venue`).
"""

from __future__ import annotations

import dataclasses
import logging
import re
from collections.abc import Sequence

import httpx
import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator.config import Settings
from mapcreator.core import (ai_line, centreline, crossings, ground_patches, package, pit_boxes, race, section,
                             stub_closures, tunnels, validate)
from mapcreator.core.centreline import cumulative
from mapcreator.core.circuit import is_closed
from mapcreator.core.layout import GATE_FROM_END_M, Layout, RaceGrid, RoadModel
from mapcreator.core import between_walls as walls_core
from mapcreator.core import on_the_bank as bank_core
from mapcreator.core import rounded as rounded_core
from mapcreator.core.race import pit_lane
from mapcreator.core.scene import Z_SIGN, in_pieces
from mapcreator.pipeline import race_links
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers import venues
from mapcreator.providers.osm import graph as osm_graph
from mapcreator.providers.osm import roads as osm_roads
from mapcreator.providers.osm.overpass import RACEWAY

log = logging.getLogger(__name__)

ROUTE_STAGE = "01_route"
VENUE = "venue.json"
SHARE = 0.5  # of the route on raceways, at least
LAP_SHARE = 0.9  # of a lap's raceways that are a public road circuit's, at least, for it to be that circuit
REACH_M = 300.0  # what's kept of the place: anything this near the route
REACH_DEG = 0.004
MEETS_M = 0.5  # a node this near the route's line is on it
# What a race track's things stand on: the ground of any road, and the patches cut into it, a gravel trap's by its top.
# Not the ripple strips, which are laid on it.
GROUND_PREFIXES = (*stub_closures.GROUND_PREFIXES, *(f"1{k}" for k in package.RACE_SURFACES if k != "KERB"), "PATCH_")
# The roads under and over the route (`core.crossing_roads`), and the kerbs of its own bridges, with parapets already.
BRIDGE_KERB = "1ROAD_BK"
CROSSING_ROADS = ("1ROAD_X", "1GRAVEL_X", "1DIRT_X", BRIDGE_KERB)
TUNNEL_WALL_M = 1.0  # what a tunnel's wall and its portal take beyond the ground inside it
VERGE_RISE = 0.25  # a verge climbs this steeply at most to a bank beside it (the most FIA's Appendix O lets run-off)
ROAD_CIRCUIT_M = 30.0  # a circuit's points are all this near a track on public roads for it to be that track
# What a public road keeps of its tags as a race track: not its speed limit, lanes or kerbs.
OTHER_LAP_M = 15.0  # a place's other lap is the one meant where a point is this near a road only it drives, and on no other
ROAD_CIRCUIT_TAGS = ("name", "surface", "width", "bridge", "tunnel", "layer")
OFF_LANE_M = 3.0  # from the AI's line through the pits to a parked car's middle beside the road, at least: two cars pass
LANE_CARS = 10  # a pit lane with room for this many cars keeps them all in it, where AI cars can stop for fuel.
# One with less room gives up its AI line for a full field: an AI car whose box isn't in the lane drives through it,
# finds no box and never finishes the race (PF International, in game, 30 Dec 2026)
PITS_REACH_M = 150.0  # from the pit lane and the pit buildings to the paddock's far side
OFF_GROUND_M = 0.5  # a layout's line further than this from the ground isn't on it: a bridge is over it, say
WALLS = ("wall", "guard_rail", "jersey_barrier", "retaining_wall", "tyres")  # `barrier` values a car can't drive through
WIDTH_EVERY_M = 50.0  # how often a road between walls may change its width
LINE_REACH_M = 15.0  # a start line whose middle is further from the route than this is another circuit's


def as_raceways(data: dict, points_xy: np.ndarray, to_xy, tracks: dict | None = None) -> dict:
    """`data` (Overpass-style JSON) with the ways of a track on public roads (`venues.ROAD_CIRCUITS`) as raceways, where
    a circuit's points are all on them (ROAD_CIRCUIT_M); as it is for any other. Whoever draws a lap of one gets the
    race track, closed to traffic, with none of the public road's junctions, signs or speed limits. A lap that's partly
    on raceways of its own has them in `tracks`. The pieces no route is found on come with the venue (`venues.joins`), as
    may the roads beside it (`venues.beside`), and what they replace is left out (`venues.gone`).

    So too for a place's other laps (`venues.OTHER_LAPS`), where a point is on the road that only that lap drives: their
    raceways come with the rest, free of the direction another lap drives them in.

    Where two tracks fit, as the two laps planned for one place may, it's the one whose road the points are nearer."""
    where, fits = None, []
    other = {key: ways for key, (ways, _) in venues.OTHER_LAPS.items()}
    for key, ids in (venues.ROAD_CIRCUITS | other).items():
        joins = venues.joins(key)
        if not joins and key not in other and not any(e["type"] == "way" and e["id"] in ids for e in data["elements"]):
            continue
        if where is None:
            everything = [*data["elements"], *(tracks or {}).get("elements", [])]
            where = {e["id"]: (e["lon"], e["lat"]) for e in everything if e["type"] == "node"}
            mapped = {e["id"]: e for e in everything if e["type"] == "way"}
        at = where | {i: (lon, lat) for w in joins for i, lon, lat in w["nodes"]}
        nodes = {i: mapped[i]["nodes"] for i in ids if i in mapped} | {
            w["way"]: [n[0] for n in w["nodes"]] for w in joins}
        lines = {i: _metres([at[n] for n in ns if n in at], to_xy) for i, ns in nodes.items()}
        points = shapely.points(np.asarray(points_xy, dtype=float))
        road = shapely.MultiLineString([x for x in lines.values() if len(x) > 1])
        off = shapely.distance(road, points).max()
        if off > ROAD_CIRCUIT_M:
            continue
        if key in other:
            only = venues.OTHER_LAPS[key][1]
            if not all(len(lines.get(i, ())) > 1 for i in only):
                continue
            own, shared = (shapely.MultiLineString([x for i, x in lines.items() if (i in only) == mine and len(x) > 1])
                           for mine in (True, False))
            away = shapely.distance(own, points)
            if not ((away <= OTHER_LAP_M) & (away + 1.0 < shapely.distance(shared, points))).any():
                continue
        fits.append((off, key, ids))
    if not fits:
        return data
    _, key, ids = min(fits, key=lambda f: f[0])
    if key in other:
        data = _with(data, [mapped[i] for i in ids if i in mapped], where)
    known = {e["id"] for e in data["elements"] if e["type"] == "node"}
    drawn = [*venues.joins(key), *venues.beside(key)]
    new = {i: (lon, lat) for w in drawn for i, lon, lat in w["nodes"] if i not in known}
    without = {w["way"] for w in drawn} | venues.gone(key)
    return {**data, "elements": [
        *({"type": "node", "id": i, "lon": lon, "lat": lat} for i, (lon, lat) in new.items()),
        *({**e, "tags": {k: e["tags"][k] for k in ROAD_CIRCUIT_TAGS if k in e["tags"]} | {"highway": RACEWAY}}
          if e["type"] == "way" and e["id"] in ids else e
          for e in data["elements"] if e["type"] != "way" or e["id"] not in without),
        *({"type": "way", "id": w["way"], "nodes": [n[0] for n in w["nodes"]],
           "tags": {"highway": RACEWAY, "surface": "asphalt"} | w.get("tags", {})} for w in drawn)]}


def _with(data: dict, ways: list[dict], where: dict[int, tuple[float, float]]) -> dict:
    """`data` with these ways and their nodes, where it hasn't got them."""
    have = {(e["type"], e["id"]) for e in data["elements"]}
    new = [w for w in ways if ("way", w["id"]) not in have]
    nodes = {n for w in new for n in w["nodes"] if n in where and ("node", n) not in have}
    return {**data, "elements": [*data["elements"], *({"type": "node", "id": n, "lon": where[n][0], "lat": where[n][1]}
                                                      for n in sorted(nodes)), *new]}


def with_lanes(data: dict, tracks: dict, points_xy: np.ndarray, to_xy) -> dict:
    """`data` with the ways of a hillclimb (`venues.HILLCLIMBS`) as raceways, the lanes that lead to its start and on from
    its finish with it, where the points of a run are all on them (ROAD_CIRCUIT_M); as it is for any other. A piece that
    OpenStreetMap hasn't got comes with the venue (`venues.joins`)."""
    everything = [*data["elements"], *tracks.get("elements", [])]
    for key, ids in venues.HILLCLIMBS.items():
        ways = {e["id"]: e for e in reversed(everything) if e["type"] == "way" and e["id"] in ids}
        if not ways:
            continue
        joins = venues.joins(key)
        ways |= {w["way"]: {"type": "way", "id": w["way"], "nodes": [n[0] for n in w["nodes"]],
                            "tags": {"highway": RACEWAY, "surface": "asphalt"} | w.get("tags", {})} for w in joins}
        at = {i: (lon, lat) for w in joins for i, lon, lat in w["nodes"]} | {
            e["id"]: (e["lon"], e["lat"]) for e in everything if e["type"] == "node"}
        lines = [_metres([at[n] for n in w["nodes"]], to_xy) for w in ways.values()]
        road = shapely.MultiLineString([x for x in lines if len(x) > 1])
        if (shapely.distance(road, shapely.points(np.asarray(points_xy, dtype=float))) > ROAD_CIRCUIT_M).any():
            continue
        known = {e["id"] for e in data["elements"] if e["type"] == "node"}
        used = {n for w in ways.values() for n in w["nodes"]} - known
        return {**data, "elements": [
            *({"type": "node", "id": i, "lon": at[i][0], "lat": at[i][1]} for i in sorted(used)),
            *(e for e in data["elements"] if e["type"] != "way" or e["id"] not in ways),
            *(w if w["tags"].get("highway") == RACEWAY else
              {**w, "tags": {k: w["tags"][k] for k in ROAD_CIRCUIT_TAGS if k in w["tags"]} | {"highway": RACEWAY}}
              for _, w in sorted(ways.items()))]}
    return data


def circuit_way(route: osm_graph.Route) -> int | None:
    """The raceway a route drives most of, or None where it isn't a race track (`SHARE`). For a track on public roads and
    a place's other laps (`venues.OTHER_LAPS`), the way its facts are kept under. A lap that only shares a straight with a
    track on public roads isn't it: Le Mans' Bugatti circuit has the pits of the 24 Hours."""
    seg = np.hypot(*np.diff(route.xy, axis=0).T)
    metres: dict[int, float] = {}
    for m, w in zip(seg.tolist(), route.seg_way):
        way = route.ways[int(w)]
        if way["tags"].get("highway") == RACEWAY:
            metres[way["id"]] = metres.get(way["id"], 0.0) + m
    raced = sum(metres.values())
    if not metres or raced < SHARE * float(seg.sum()):
        return None
    driven = {route.ways[int(w)]["id"] for w in np.unique(route.seg_way)}
    other = next((key for key, (_, only) in venues.OTHER_LAPS.items() if only <= driven), None)
    if other is not None:
        return other
    whole: dict[int, float] = {}
    for w, m in metres.items():
        whole[venues.circuit(w)] = whole.get(venues.circuit(w), 0.0) + m
    key = max(whole, key=whole.get)
    return key if whole[key] >= LAP_SHARE * raced else max(metres, key=metres.get)


def start_line_at(route: osm_graph.Route, to_xy) -> float | None:
    """Where the track's own start line crosses the route, in metres along it; None where no fact says."""
    way = circuit_way(route)
    line = venues.load(way, to_xy).get("start_line") if way is not None else None
    return along(route.xy, line["xy"]) if line else None


def raced_way(route: osm_graph.Route, to_xy) -> osm_graph.Route:
    """The route turned round where the track's own start line says it's raced the other way: OpenStreetMap doesn't say
    on every track, nor on any public road. A layout the other way is still built where it's asked for. A track raced
    either way (`either_way`) goes the way of the person's points."""
    way = circuit_way(route)
    line = venues.load(way, to_xy).get("start_line") if way is not None else None
    if not line or line.get("either_way") or along(route.xy, line["xy"]) is None:
        return route
    left, right = np.asarray(line["xy"], dtype=float)[[0, -1]]  # the driver's
    s = cumulative(route.xy)
    k = int(np.clip(np.searchsorted(s, along(route.xy, line["xy"])) - 1, 0, len(s) - 2))
    way_there, across = route.xy[k + 1] - route.xy[k], right - left
    if way_there[0] * across[1] - way_there[1] * across[0] <= 0:  # the driver's right is to the right already
        return route
    return osm_graph.Route(xy=route.xy[::-1], seg_way=route.seg_way[::-1], ways=route.ways, retraced_m=route.retraced_m)


def pit_straight(route: osm_graph.Route, tracks: dict, to_xy) -> tuple[float, list[float]] | None:
    """Beside the middle of the track's pit lane, in metres along the route, and where the lane leaves and joins: for a
    start line nothing says the place of. None on any other road, or with no pit lane from the track back to it."""
    way = circuit_way(route)
    if way is None:
        return None
    ways = [w for w in _ways_near(route, (tracks,), venues.load(way, to_xy), to_xy) if w["role"] == "pit_lane"]
    lane = pit_lane.through([w for w in ways if w["tags"].get("area") != "yes" and not pit_lane.closed(w["tags"])],
                            route.xy)
    line = shapely.LineString(route.xy)
    if lane is None or max(line.distance(shapely.Point(p)) for p in lane[[0, -1]]) > pit_lane.MEETS_M:
        return None
    a, b = (float(line.project(shapely.Point(p))) for p in lane[[0, -1]])
    return (a + (b - a) % line.length / 2) % line.length, [a, b]


def along(xy: np.ndarray, line_xy) -> float | None:
    """Where the middle of a line across the road falls along the route, or None if it's nowhere near."""
    middle = shapely.Point(np.asarray(line_xy, dtype=float).mean(axis=0))
    route = shapely.LineString(xy)
    return float(route.project(middle)) if route.distance(middle) <= LINE_REACH_M else None


def seam_for(start_m: float, length: float) -> float:
    """Where a circuit's line starts for its start gate, GATE_FROM_END_M on, to stand on its real start line."""
    return (start_m - GATE_FROM_END_M) % length


def tagged(runs: list[dict], facts: dict) -> list[dict]:
    """The route's runs with the venue's own width and name on its raceways, where OSM gives none. A width that says
    `over_osm` counts where OSM has one too: a hollow bank is built as wide as its middle, that a flat road can follow."""
    out = []
    for r in runs:
        tags = dict(r["tags"])
        if tags.get("highway") == RACEWAY:
            if "width" in facts and ("width" not in tags or facts["width"].get("over_osm")):
                tags["width"] = f"{facts['width']['value_m']:g}"
            if "name" in facts:
                tags.setdefault("name", facts["name"]["value"])
        out.append({**r, "tags": tags})
    return out


def beside(route: osm_graph.Route, region, settings: Settings) -> tuple[list[dict], str | None]:
    """OpenStreetMap's barriers, sand and buildings near the route ({"id", "tags", "xy"}), or none and why not."""
    try:
        found = osm_roads.venue_for_bbox(_box(route, region), settings)
    except osm_roads.INDEX_ERRORS:
        return [], "the OSM index was built before they were kept: rebuild it"
    except httpx.HTTPError:
        return [], "the Overpass server didn't answer"
    to_xy = region.to_xy()
    return [{"id": r["id"], "tags": r["tags"], "xy": _metres(r["lonlat"], to_xy)} for r in found], None


def rounded(route: osm_graph.Route, facts: dict) -> osm_graph.Route:
    """The route with no corner tighter than the venue's `least_radius` fact; as it is where there's none."""
    least = (facts.get("least_radius") or {}).get("value_m")
    if not least:
        return route
    xy, seg = rounded_core.corners(route.xy, float(least))
    return osm_graph.Route(xy=xy, seg_way=route.seg_way[seg].copy(), ways=route.ways, retraced_m=route.retraced_m)


def between_walls(route: osm_graph.Route, facts: dict, near: Sequence[dict]) -> osm_graph.Route:
    """The route moved to run between the walls mapped `near` it (`core.between_walls`). Where they leave less than
    the venue's own width, or the usual one, its ways say the width there is."""
    usual = (facts.get("width") or {}).get("value_m")
    tags = [route.ways[int(w)]["tags"] for w in route.seg_way]
    half = np.array([(usual or section.width_from_tags(t)[0]) / 2
                     if t.get("highway") == RACEWAY and "width" not in t else np.nan for t in tags])
    walls = [w["xy"] for w in near if w["tags"].get("barrier") in WALLS and len(w["xy"]) > 1]
    xy, seg, width = walls_core.fit(route.xy, walls, half)
    ways, seg_way, own = list(route.ways), route.seg_way[seg].copy(), {}
    s = cumulative(xy)
    piece = (s[:-1] // WIDTH_EVERY_M).astype(int)
    for k in np.unique(np.column_stack([piece, seg_way]), axis=0):  # a stretch of one way at a time
        on = (piece == k[0]) & (seg_way == k[1])
        room, full = float(np.min(width[on])), 2 * half[seg[on][0]]
        if np.isfinite(room) and room < full - 0.25:
            key = int(k[1]), f"{np.floor(room * 2) / 2:g}"
            if key not in own:
                own[key] = len(ways)
                ways.append({**ways[key[0]], "tags": {**ways[key[0]]["tags"], "width": key[1]}})
            seg_way[on] = own[key]
    return osm_graph.Route(xy=xy, seg_way=seg_way, ways=ways, retraced_m=route.retraced_m)


def on_the_bank(route: osm_graph.Route, facts: dict, region, settings: Settings) -> osm_graph.Route:
    """A speedway's lap (the fact `steep_banks`) moved to the middle of its banking (`core.on_the_bank`), where the heights
    show it; any other as it is."""
    if "steep_banks" not in facts:
        return route
    dem = region.elevation(settings)
    dem.load_corridor(route.xy, bank_core.REACH_M)
    if getattr(dem, "resolution_m", 2.0) > section.RACE_READ_ACROSS_M:
        return route
    own = facts.get("width") or {}
    usual = own.get("value_m")
    widths = [section.width_from_tags(t)[0] if ("width" in t and not own.get("over_osm")) or not usual else usual
              for t in (route.ways[int(w)]["tags"] for w in route.seg_way)]
    xy, seg = bank_core.fit(route.xy, dem.sample, float(np.median(widths)) / 2)
    return osm_graph.Route(xy=xy, seg_way=route.seg_way[seg].copy(), ways=route.ways, retraced_m=route.retraced_m)


def _box(route: osm_graph.Route, region) -> tuple[float, float, float, float]:
    lon, lat = region.to_lonlat().transform(route.xy[:, 0], route.xy[:, 1])
    return (float(min(lon)) - REACH_DEG, float(min(lat)) - REACH_DEG, float(max(lon)) + REACH_DEG,
            float(max(lat)) + REACH_DEG)


def write_venue(way: int, tracks: Sequence[dict], route: osm_graph.Route, region, settings: Settings, work: WorkDir,
                paths: list[dict] = (), near_it: tuple[list[dict], str | None] = ([], None)) -> dict:
    """Write venue.json (`core.race.Venue`): the raceways and service roads near the route, each with its role, the
    barriers, sand, buildings and footbridges beside it, and the venue's facts. Without some of them (an OSM index built
    before they were kept, or Overpass not answering) the file says why, and the track is built with what there is. Of a
    circuit that's only planned (the fact `planned`), today's barriers and sand are left out: they aren't its own, and
    some stand where it will run.
    `tracks`: the Overpass-shaped answers the route was found on; `near_it`: `beside`'s answer."""
    to_xy = region.to_xy()
    facts = venues.load(way, to_xy)
    bbox = _box(route, region)
    found, why = near_it
    unavailable = {}
    if why is not None:
        unavailable["barriers and buildings"] = why
        log.warning("race track without its barriers and buildings: %s", why)

    def asked(what: str, ask, none):
        try:
            return ask(bbox, settings)
        except osm_roads.INDEX_ERRORS:
            unavailable[what] = "the OSM index was built before they were kept: rebuild it"
        except httpx.HTTPError:
            unavailable[what] = "the Overpass server didn't answer"
        log.warning("race track without its %s: %s", what, unavailable[what])
        return none

    service = asked("service roads", osm_roads.service_ways_for_bbox, {"elements": []})
    walked = asked("footpaths", osm_roads.railways_and_paths_for_bbox, {"elements": []})
    line = shapely.LineString(route.xy)
    ways = _ways_near(route, (*tracks, service, _drawn(way)), facts, to_xy)
    near: dict[str, list] = {"barriers": [], "areas": [], "buildings": []}
    for r in found:
        xy = r["xy"]
        if line.distance(shapely.LineString(xy)) <= REACH_M:
            kind = "buildings" if {"building", "building:part"} & r["tags"].keys() else "barriers" if "barrier" in r["tags"] else "areas"
            near[kind].append({"id": r["id"], "tags": r["tags"], "xy": xy.tolist()})
    if (facts.get("planned") or {}).get("value"):
        near |= {"barriers": [], "areas": []}
    near["buildings"] += [{"id": b["way"], "tags": {"building": "yes"}, "xy": [*b["xy"], b["xy"][0]]}
                          for b in facts.get("pit_buildings") or [] if "xy" in b]
    where = {e["id"]: (e["lon"], e["lat"]) for e in walked["elements"] if e["type"] == "node"}
    footpaths = [{"id": e["id"], "tags": e["tags"], "xy": _metres([where[n] for n in e["nodes"]], to_xy).tolist()}
                 for e in walked["elements"] if e["type"] == "way" and "highway" in e["tags"] and len(e["nodes"]) > 1]
    footpaths = sorted((p for p in footpaths if line.distance(shapely.LineString(p["xy"])) <= REACH_M),
                       key=lambda p: p["id"])
    name = (facts.get("name") or {}).get("value") or next(
        (w["tags"].get("name") for w in route.ways if w["id"] == way and w["tags"].get("name")), None)
    work.write_json(ROUTE_STAGE, VENUE, {
        "version": race.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}", "raceway": way, "name": name,
        **({"unavailable": unavailable} if unavailable else {}),
        "ways": sorted(ways, key=lambda w: w["id"]), "paths": footpaths, **near,
        "facts": {**facts, "paths_over": list(paths)}})
    roles = [w["role"] for w in ways]
    return {"race_track": {"way": way, "name": name, **{r: roles.count(r) for r in sorted(set(roles))},
                           **{k: len(v) for k, v in near.items()}, "paths": len(footpaths), "footbridges": len(paths),
                           "facts": sorted(facts), **({"unavailable": unavailable} if unavailable else {})}}


def _drawn(way: int) -> dict:
    """The roads that come with the venue (`venues.beside`), Overpass-shaped: a pit lane OpenStreetMap hasn't got. A
    circuit on public roads has them among its roads already (`as_raceways`)."""
    drawn = venues.beside(way)
    return {"elements": [*({"type": "node", "id": i, "lon": lon, "lat": lat} for w in drawn for i, lon, lat in w["nodes"]),
                         *({"type": "way", "id": w["way"], "nodes": [n[0] for n in w["nodes"]],
                            "tags": {"highway": RACEWAY, "surface": "asphalt"} | w.get("tags", {})} for w in drawn)]}


def _ways_near(route: osm_graph.Route, found: Sequence[dict], facts: dict, to_xy) -> list[dict]:
    """The raceways and service roads of each Overpass-shaped answer in `found` that are near the route, each with its
    role (`core.race.Venue`), and the links made of several of them (`race_links`). A service road that the facts'
    `layouts` name is a link like any other. What the venue leaves out (`venues.gone`) isn't there."""
    line = shapely.LineString(route.xy)
    driven = {route.ways[int(w)]["id"] for w in route.seg_way}
    pits = set((facts.get("pit_lane") or {}).get("ways", ()))
    named = [f["ways"] for f in facts.get("layouts") or [] if "ways" in f]
    links = {f["way"] for f in facts.get("layouts") or [] if "way" in f}.union(*named)
    kart = bool(facts.get("karts")) or any("kart" in str(route.ways[int(w)]["tags"].get("sport") or "") for w in np.unique(route.seg_way))
    ways, nodes, part_driven = [], {}, []  # `part_driven`: ways of the lap whose other end belongs to a link the facts name
    way = circuit_way(route)
    seen = set(venues.gone(way)) if way is not None else set()
    for data in found:
        where = {e["id"]: (e["lon"], e["lat"]) for e in data["elements"] if e["type"] == "node"}
        for e in data["elements"]:
            tags = e.get("tags") or {}
            if e["type"] != "way" or e["id"] in seen or tags.get("highway") not in (RACEWAY, "service"):
                continue
            seen.add(e["id"])
            xy = _metres([where[n] for n in e["nodes"]], to_xy)
            if len(xy) < 2 or line.distance(shapely.LineString(xy)) > REACH_M:
                continue
            on = shapely.distance(line, shapely.points(xy)) <= MEETS_M
            meets = [{"node": n, "at_m": round(float(line.project(shapely.Point(p))), 2)}
                     for n, p, hit in zip(e["nodes"], xy, on) if hit]
            role = ("circuit" if e["id"] in driven else
                    "pit_lane" if e["id"] in pits or osm_graph.is_pit_lane(tags) else
                    "service" if tags["highway"] == "service" and e["id"] not in links else
                    "link" if len({m["node"] for m in meets}) >= 2 and _raced(tags, kart) else "raceway")
            ways.append({"id": e["id"], "role": role, "tags": tags, "xy": xy.tolist(),
                         "meets": [] if role == "circuit" else meets})
            nodes[e["id"]] = e["nodes"]
            if role == "circuit" and any(e["id"] in ids for ids in named):
                part_driven.append(ways[-1] | {"meets": meets})
    return ways + race_links.chained([w for w in ways if w["role"] in ("link", "raceway") and _raced(w["tags"], kart)]
                                     + part_driven, nodes, route.xy, named)


def _raced(tags: dict, kart: bool) -> bool:
    """Whether a raceway may be part of a layout: not a paved area, a closed piece, nor a kart track beside a circuit
    for cars (`kart`: this one is a kart track itself)."""
    return (osm_graph.refusal(tags) is None and not pit_lane.closed(tags)
            and (kart or "kart" not in str(tags.get("sport") or "")))


def _metres(lonlat, to_xy) -> np.ndarray:
    p = np.asarray(lonlat, dtype=float).reshape(-1, 2)
    return np.round(np.column_stack(to_xy.transform(p[:, 0], p[:, 1])), 3)


def venue(work: WorkDir) -> race.Venue | None:
    """The race track the route stage found, or None for any other road."""
    path = work.root / ROUTE_STAGE / VENUE
    return race.Venue.from_json(work.read_json(ROUTE_STAGE, VENUE)) if path.exists() else None


def on_public_roads(place: race.Venue) -> bool:
    """Whether the lap is on public roads (`venues.ROAD_CIRCUITS`), whose ways the route stage has made raceways. A circuit
    that's still to be built is listed with those, but isn't one."""
    return place.raceway in venues.ROAD_CIRCUITS and "planned" not in place.facts


def on_streets(work: WorkDir) -> bool:
    """Whether the route is a street circuit between walls of its own (the `street_walls` fact)."""
    place = venue(work)
    return place is not None and "street_walls" in place.facts


def pits(place: race.Venue) -> shapely.Geometry | None:
    """The ground round a race track's pits, PITS_REACH_M from its pit lane and the pit buildings its facts name: its
    paddock, more or less. None where neither is mapped."""
    named = {f["way"] for f in place.facts.get("pit_buildings") or []}
    lines = [w["xy"] for w in place.role("pit_lane")] + [b["xy"] for b in place.buildings if b["id"] in named]
    found = [shapely.LineString(xy) for xy in lines if len(xy) >= 2]
    return shapely.union_all(found).buffer(PITS_REACH_M) if found else None


def start_m(place: race.Venue, xy: np.ndarray) -> float:
    """The start line's place along the centreline as built: the real one where a fact gives it."""
    line = place.facts.get("start_line")
    at = along(xy, line["xy"]) if line else None
    return GATE_FROM_END_M if at is None else at


def finish_m(place: race.Venue, xy: np.ndarray) -> float | None:
    """A hillclimb's finish line along the centreline as built, where a fact gives it; None for a circuit."""
    line = place.facts.get("finish_line")
    return along(xy, line["xy"]) if line and not is_closed(xy) else None


STRAIGHT_ON = ("raised_since", "straight_over")


def levels(route: osm_graph.Route) -> np.ndarray | None:
    """Each of the route's segments' level among the roads it crosses (`crossings.level`), for a race track whose lap is
    known to pass over itself on a bridge (the venue's `over_itself`). None for any other route, which can't: on coarse
    heights both roads come out at one level."""
    way = circuit_way(route)
    if way is None or "over_itself" not in venues.load(way):
        return None
    return np.array([crossings.level(w["tags"]) for w in route.ways])[np.asarray(route.seg_way, dtype=int)]


def planned(place) -> bool:
    """Whether the track isn't built yet, so its road will be levelled and today's ground isn't it."""
    return place is not None and bool((place.facts.get("planned") or {}).get("value"))


def raised_since(place: race.Venue | None, xy: np.ndarray, keys: Sequence[str] = STRAIGHT_ON) -> np.ndarray:
    """The centreline's stations where the heights aren't the lap's: earth moved since it was last raced (Longford's flood
    levee, and a highway's embankment), from the venue's `raised_since`, or a bridge or a tunnel that the survey didn't
    cut out as it should have (`straight_over`: Dijon's start straight has a hole 4 m deep over its tunnel). Each has a
    `line`, its two ends on the road, and takes the shorter way round between them."""
    xy = np.asarray(xy, dtype=float)
    out = np.zeros(len(xy), dtype=bool)
    parts = [f for key in keys for f in place.facts.get(key, ())] if place else []
    for part in parts:
        gaps = [np.hypot(*(xy - p).T) for p in np.asarray(part["xy"], dtype=float)]
        if max(g.min() for g in gaps) > LINE_REACH_M:  # another lap's
            continue
        a, b = sorted(int(np.argmin(g)) for g in gaps)
        if is_closed(xy) and b - a > len(xy) / 2:
            out[:a + 1] = out[b:] = True
        else:
            out[a:b + 1] = True
    return out


def layouts_on(route: osm_graph.Route, tracks: dict, to_xy) -> dict | None:
    """What the map page says of a race track before it's built: its name, its layouts' names the way it's raced, and
    whether OSM or its start line says which way that is (`one_way`; if not, it's the order of the person's points). None for any other
    road. `route` is closed and starts where the build starts it (`route_stage.started`), so the layouts are the ones
    the build makes (`drives`): a link that would leave out the start line makes none."""
    way = circuit_way(route)
    if way is None:
        return None
    facts = venues.load(way, to_xy)
    raceways = [w for w in (route.ways[i] for i in np.unique(route.seg_way)) if w["tags"].get("highway") == RACEWAY]
    name = (facts.get("name") or {}).get("value") or next(
        (w["tags"].get("name") for w in raceways if w["id"] == way), None)
    place = race.Venue(way, name, ways=sorted(_ways_near(route, (tracks,), facts, to_xy), key=lambda w: w["id"]),
                       facts=facts)
    item = dict(race.items()).get("layouts")
    names = []
    if item is not None and place.role("link"):
        c = centreline.smooth(route.xy, closed=True)
        flat = np.zeros(len(c.s))  # where the layouts run doesn't depend on heights or widths
        ctx = race.Context(c.s, c.xy, flat, c.heading, c.curvature, flat, flat, flat, flat, None, None,
                           start_m(place, c.xy), shapely.Polygon())
        names = [w.name for w in item.walks(place, ctx)]
    return {"name": name, "layouts": names if len(names) > 1 else [],
            "one_way": "start_line" in facts and not facts["start_line"].get("either_way") or all(osm_graph.one_way(w["tags"]) for w in raceways)}


# ----- the items beside the road (`core.race`) -----

RECORDS = "race.json"  # in the mesh stage's folder: every item's records and the ground it took
GROUND_REACH_M = 170.0  # spectator fences stand up to about 160 m from the track
GROUND_EVERY_M = 50.0
LINK_REACH_M = 30.0


def unpainted(place: race.Venue, c, sec, frame) -> dict[str, np.ndarray] | None:
    """The stations whose edge line isn't painted, per side: the venue's own gaps (`edge_gaps`), and where another
    layout's link, or a road no layout drives (`core.race.paddock.mouths`), opens off the road."""
    ctx = context(place, c, sec, frame, [])
    item, walks = _links(place, ctx)
    paddock = dict(race.items()).get("paddock")
    return edge_gaps(place, ctx.s, ctx.xy, ctx.heading, [
        *(m for w in walks for m in item.mouths(w, ctx)), *(paddock.mouths(place, ctx) if paddock is not None else ())])


def edge_gaps(place: race.Venue, s: np.ndarray, xy: np.ndarray, heading: np.ndarray,
              mouths: Sequence[tuple[str, float, float]] = ()) -> dict[str, np.ndarray] | None:
    """The stations whose painted edge line stops, per side ("L", "R"): the venue's `edge_gaps` and `mouths`, (side,
    from, to) along the route. None with none."""
    gaps = place.facts.get("edge_gaps") or []
    if not gaps and not mouths:
        return None
    out = {side: np.zeros(len(s), dtype=bool) for side in "LR"}
    route = shapely.LineString(xy)
    lap = float(s[-1])
    for gap in gaps:
        p = np.asarray(gap["xy"], dtype=float)
        a, b = (float(route.project(shapely.Point(q))) for q in (p[0], p[-1]))
        a, b = (a, b) if (b - a) % lap <= lap / 2 else (b, a)
        i = int(np.argmin(np.hypot(*(xy - p.mean(axis=0)).T)))
        d = p.mean(axis=0) - xy[i]
        side = "L" if -np.sin(heading[i]) * d[0] + np.cos(heading[i]) * d[1] > 0 else "R"
        out[side] |= (np.asarray(s) - a) % lap <= (b - a) % lap
    for side, a, b in mouths:
        out[side] |= (np.asarray(s) - a) % lap <= b - a
    return out


def tarmac(xy: np.ndarray, heading: np.ndarray, half_left: np.ndarray, half_right: np.ndarray) -> shapely.Geometry:
    """The road's outline."""
    left = np.column_stack([-np.sin(heading), np.cos(heading)])
    a, b = xy + left * half_left[:, None], xy - left * half_right[:, None]
    quads = shapely.polygons(np.stack([a[:-1], a[1:], b[1:], b[:-1], a[:-1]], axis=1))
    return shapely.union_all(shapely.make_valid(quads))


def _outline(meshes: list, frame) -> shapely.Geometry:
    tri = [np.column_stack(frame.from_ac(m.positions.astype(float))[:2])[m.triangles] for m in meshes]
    return shapely.union_all(shapely.make_valid(shapely.polygons(np.concatenate(tri))))


def _crossing(meshes: list, frame) -> shapely.Geometry | None:
    """The outline of the roads drawn under or over the route, of its own bridges' kerbs (`CROSSING_ROADS`), and of its
    tunnels with TUNNEL_WALL_M round them: a tunnel's own walls stand where a barrier would."""
    inside = set(tunnels.inside_meshes([m.name for m in meshes]))
    roads = [m for m in meshes if m.name.startswith(CROSSING_ROADS)]
    boxes = [m for m in meshes if m.name in inside]
    found = ([_outline(roads, frame)] if roads else []) + (
        [_outline(boxes, frame).buffer(TUNNEL_WALL_M)] if boxes else [])
    return shapely.union_all(found) if found else None


def context(place: race.Venue, c, sec, frame, meshes: list) -> race.Context:
    """The road and ground as built, for the items (`core.race.Context`)."""
    from mapcreator.core.stub_closures import TopSurface

    s, xy = np.asarray(c["s"], dtype=float), np.asarray(c["xy"], dtype=float)
    start = start_m(place, xy)
    road = tarmac(xy, c["heading"], sec["half_left"], sec["half_right"])
    rows = max(int(GROUND_EVERY_M / (s[1] - s[0])), 1)
    areas = []
    for i in range(0, len(s), rows):
        part = xy[i:i + rows + 1]
        lo, hi = part.min(axis=0) - GROUND_REACH_M, part.max(axis=0) + GROUND_REACH_M
        areas.append((float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])))
    for w in place.role("link"):  # another layout's road may lead further off
        lo, hi = np.min(w["xy"], axis=0) - LINK_REACH_M, np.max(w["xy"], axis=0) + LINK_REACH_M
        areas.append((float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])))
    kerbs = [m for m in meshes if m.name.startswith(BRIDGE_KERB)]
    return race.Context(
        s=s, xy=xy, z=c["z"], heading=c["heading"], curvature=c["curvature"], half_left=sec["half_left"],
        half_right=sec["half_right"], slope_left=sec["slope_left"], slope_right=sec["slope_right"], frame=frame,
        ground=TopSurface(meshes, frame, areas, prefixes=GROUND_PREFIXES), start_m=start,
        tarmac=road, road=road, finish_m=finish_m(place, xy), crossing=_crossing(meshes, frame),
        bridge_kerbs=_outline(kerbs, frame) if kerbs else None,
        corners=race.corners(s, c["curvature"], start, is_closed(xy)))


def cut_patches(place: race.Venue, c, sec, frame, meshes: list, bare=None) -> tuple[race.Context, list]:
    """Cut every item's ground (`patches`) into `meshes`: the context as built then, with the sealed patches among its
    tarmac, and the meshes. `bare`: the elevation data's own heights (`core.race.Context`)."""
    ctx = dataclasses.replace(context(place, c, sec, frame, meshes), bare=bare)
    patches = [p for _, item in race.items() if hasattr(item, "patches") for p in item.patches(place, ctx)]
    if not patches:
        return ctx, meshes
    shapes = ground_patches.shapes(patches, ctx.tarmac)
    kept, made = ground_patches.cut(meshes, patches, frame, ctx.ground, ctx.tarmac, shapes)
    log.info("race track: %d patches cut into the ground, %.0f m2", len(patches), sum(g.area for g in shapes))
    meshes = kept + made
    ctx = context(place, c, sec, frame, meshes)
    ctx.patches = patches
    ctx.tarmac = shapely.union_all([ctx.tarmac, *(g for p, g in zip(patches, shapes) if p.key in package.SEALED_KEYS)])
    return ctx, meshes


def build(place: race.Venue, ctx: race.Context, work: WorkDir, stage: str) -> list[race.Built]:
    """Plan and build every item in turn, and write their records to `stage`'s RECORDS."""
    out = []
    for name, item in race.items():
        records = item.plan(place, ctx) if hasattr(item, "plan") else []
        ctx.records[name] = records
        if hasattr(item, "build"):
            built = item.build(records, ctx)
            out.append(built)
            if built.records:
                ctx.records[name] = built.records
            if built.zones is not None and not built.zones.is_empty:
                ctx.zones[name] = built.zones
        log.info("race track: %s, %d records", name, len(ctx.records[name]))
    work.write_json(stage, RECORDS, {
        "version": race.FORMAT_VERSION, "start_m": round(ctx.start_m, 2),
        "corners": [vars(k) for k in ctx.corners], "records": ctx.records,
        "patches": [{"id": p.id, "key": p.key, "material": p.material, "area": shapely.geometry.mapping(p.outline)}
                    for p in ctx.patches],
        "zones": {k: shapely.geometry.mapping(z) for k, z in ctx.zones.items()}})
    return out


def records(work: WorkDir, stage: str, item: str | None = None) -> list[dict]:
    """What the mesh stage's `build` recorded of one item, or of all of them; nothing on any other road."""
    if venue(work) is None or not (work.root / stage / RECORDS).exists():
        return []
    found = work.read_json(stage, RECORDS)["records"]
    return [r for name, own in found.items() for r in own if item in (None, name)]


def drives(place: race.Venue, ctx: race.Context, choice: str) -> list[tuple[Layout, RoadModel, race.Context]] | None:
    """Each layout of a race track with more than one way round (`core.race.layouts`): its road, start line and grid set,
    and the context along it. None for a track with one. `choice` as `core.layout.layouts_for`: "both" is each layout
    the way it's raced and then the other way."""
    item = dict(race.items()).get("layouts")
    walks = item.walks(place, ctx, both=choice != "forward") if item is not None else []
    if len({w.key for w in walks if not w.reverse}) < 2:
        return None
    out = []
    for walk in walks:
        if choice == "reverse" and not walk.reverse:
            continue
        own = item.road(walk, ctx)
        model = item.model(own, walk.reverse)
        model.start_m = model.length - own.start_m if walk.reverse else own.start_m
        model.race_grid = RaceGrid.from_fact(place.facts.get("car_grid"))
        out.append((walk.layout, model, own))
    return out


def on_ground(line: ai_line.AiLine, ctx: race.Context) -> ai_line.AiLine:
    """A link's layout's AI line at the height of the ground as built. Its own road is read as falling straight from its
    middle to each edge, and where the link leaves the loop there may be a crest between the two: at Cadwell Park the
    Woodland Circuit's line was 13 cm too low there."""
    pos = np.array(line.pos, dtype=float)
    e, n, _ = ctx.frame.from_ac(pos)
    y = np.asarray(ctx.ground(e, n), dtype=float) - ctx.frame.h0 + ai_line.LIFT_M
    near = np.abs(np.nan_to_num(y, nan=np.inf) - pos[:, 1]) <= OFF_GROUND_M
    pos[near, 1] = y[near]
    return dataclasses.replace(line, pos=pos)


def closed_keys(lay: Layout, ctx: race.Context) -> set[str]:
    """The surfaces that aren't track in this layout: the link's, in those that don't drive it, and in those that do,
    the piece of the loop it replaces."""
    used = any(r.get("way") and lay.key in (r["layout"], r["layout"] + "_rev") for r in ctx.records.get("layouts", []))
    return {"BYPASS"} if used else {"LINK"}


def _links(place: race.Venue, ctx: race.Context) -> tuple:
    """`core.race.layouts` and the walks that drive a link; none on a track with one way round."""
    item = dict(race.items()).get("layouts")
    return item, [w for w in item.walks(place, ctx) if w.swap is not None] if item is not None else []


def split_bypass(place: race.Venue, ctx: race.Context, meshes: list) -> list:
    """`meshes` with the piece of the loop the track's link replaces as road of its own KEY, so that a layout with the
    link can say it isn't track: driving straight on is a cut there. Not where there are several links, as one KEY can't
    say which of them a layout leaves out."""
    item, walks = _links(place, ctx)
    parted = item.pieces(walks[0], ctx) if len(walks) == 1 else None
    if parted is None:
        return meshes
    n = len(ctx.s) - 1
    bypassed = np.zeros(n, dtype=bool)
    bypassed[np.round(parted["loop"]["route_m"] / (ctx.length / n)).astype(int) % n] = True
    tree = shapely.STRtree(shapely.points(ctx.xy[:-1]))
    out = []
    for m in meshes:
        if not m.name.startswith("1ROAD"):
            out.append(m)
            continue
        t = np.asarray(m.triangles)
        mid = m.positions.astype(float)[t].mean(axis=1)
        at = np.column_stack([mid[:, 0] + ctx.frame.e0, ctx.frame.n0 + Z_SIGN * mid[:, 2]])
        hit = bypassed[tree.query_nearest(shapely.points(at), all_matches=False)[1]]
        for own, name in ((~hit, m.name), (hit, m.name.replace("1ROAD", "1BYPASS", 1))):
            if own.any():
                used, tri = np.unique(t[own], return_inverse=True)
                out.append(dataclasses.replace(m, name=name, positions=m.positions[used], normals=m.normals[used],
                                               uvs=m.uvs[used], triangles=tri.reshape(-1, 3)))
    return out


def ground_materials(meshes: Sequence) -> set[str]:
    """The materials of a race track's ripple strips and of the ground cut in for it, on any other road none: what no
    grass may grow up through."""
    named = ("1KERB", "PATCH_", *(f"1{k}" for k in package.RACE_SURFACES))
    return {m.material for m in meshes if m.renderable and m.name.startswith(named)}


def built_over(work: WorkDir, stage: str) -> shapely.Geometry | None:
    """Where the race track's items stand and what they cut into the ground, as the mesh stage left it (region metres);
    None on any other road."""
    if venue(work) is None or not (work.root / stage / RECORDS).exists():
        return None
    doc = work.read_json(stage, RECORDS)
    areas = [shapely.geometry.shape(z) for z in (*doc["zones"].values(), *(p["area"] for p in doc["patches"]))]
    return shapely.union_all(shapely.make_valid(areas)) if areas else None


def tarmac_and_barriers(work: WorkDir, stage: str, road: shapely.Geometry) -> tuple[shapely.Geometry, shapely.Geometry]:
    """All the tarmac a race track's layouts drive, `road` and its links, and the lines its barriers stand on, as the
    mesh stage left them (region metres)."""
    doc = work.read_json(stage, RECORDS)
    links = [shapely.geometry.shape(p["area"]) for p in doc["patches"] if p["key"] == "LINK"]
    lines = [shapely.LineString(b["line"]) for b in doc["records"].get("barriers", ()) if len(b["line"]) > 1]
    return shapely.union_all([road, *map(shapely.make_valid, links)]), shapely.union_all(lines)


def restore(ctx: race.Context, work: WorkDir, stage: str) -> race.Context:
    """`ctx` with the records and zones the mesh stage's `build` left, and the sealed ground."""
    doc = work.read_json(stage, RECORDS)
    ctx.sealed = shapely.union_all([ctx.tarmac, *(shapely.make_valid(shapely.geometry.shape(p["area"]))
                                                  for p in doc["patches"] if p["key"] in package.SEALED_KEYS)])
    ctx.records = doc["records"]
    ctx.zones = {k: shapely.geometry.shape(z) for k, z in doc["zones"].items()}
    return ctx


def layout(ctx: race.Context, lay) -> race.Built:
    """What every item gives one layout, together."""
    out = race.Built()
    for name, item in race.items():
        if not hasattr(item, "layout"):
            continue
        b = item.layout(ctx, lay)
        out.meshes += in_pieces(b.meshes)  # the Nordschleife's rubber is too long for one
        out.materials |= b.materials
        out.textures |= b.textures
        out.words |= b.words
        out.dummies += b.dummies
        out.ai_lines |= b.ai_lines
        add_data(out.data, b.data, name)
    return out


# What the track stage writes to a layout's data/ itself.
OWN_DATA = frozenset({"surfaces.ini", "map.ini", "lighting.ini", "groove.ini", "crew.ini", "ai_hints.ini"})


def add_data(files: dict[str, str], own: dict[str, str], item: str) -> None:
    """Put an item's `own` data files with the layout's `files`: plain names only, none written twice."""
    for name, text in own.items():
        if not re.fullmatch(r"[a-z0-9_]+\.ini", name):
            raise ValueError(f"{item}: {name!r} is no name for a data file")
        if name in OWN_DATA or name in files:
            raise ValueError(f"{item}: data/{name} is written already")
        files[name] = text


def standing(whole: Sequence, line: ai_line.AiLine, solid: cKDTree | None) -> list:
    """The grid as far back as every car on it stands as the checks have it: facing the way the AI drives there, and clear
    of what's `solid`. Whilton Mill's reaches back round a bend at its eleventh car, and Cadwell Park's Club Circuit's
    comes by a rail."""
    out = []
    for d in whole:
        x, _, z = d.position
        if (validate.facing(line, d.position, d.forward, True) <= validate.FACING_MIN
                or solid is not None and solid.query([x, z])[0] < validate.TRUNK_SPAWN_CLEARANCE_M + 0.01):
            break
        out.append(d)
    return out


def matched(dummies: list, grid: Sequence) -> list:
    """The dummies with as many of the `grid`'s spots as there are pit boxes, and no more boxes than spots: the game
    offers a car for every box, and one without a spot has nowhere to start."""
    boxes = [d for d in dummies if d.name.startswith("AC_PIT_")]
    n = min(len(boxes), len(grid))
    if not n:
        return dummies
    kept = {f"AC_PIT_{k}" for k in range(n)}
    return [*grid[:n], *(d for d in dummies if not d.name.startswith("AC_START_")
                         and (not d.name.startswith("AC_PIT_") or d.name in kept))]


def with_dummies(dummies: list, own: list, whole: Sequence = (), lane: ai_line.AiLine | None = None) -> list:
    """The layout's dummies with the items' `own` in place of those of the same kind (every AC_PIT_, say). The game takes
    no more cars than there are pit boxes. So where the pit lane has fewer than LANE_CARS, the layout's own
    beside the road (`core.pit_boxes`) make up the number, but for any in the way of its cars or of `lane`, the line
    through it: Whilton Mill's lane has room for three cars. The grid is then as much of `whole` (`standing`) as has
    boxes, however few there are beside the road."""
    if not own:
        return dummies
    kinds = {d.name.rstrip("0123456789") for d in own}
    out = [d for d in dummies if d.name.rstrip("0123456789") not in kinds] + own
    pits = [d for d in own if d.name.startswith("AC_PIT_")]
    if not pits:
        return out
    grid = list(whole) or [d for d in dummies if d.name.startswith("AC_START_")]
    if lane is not None and len(pits) < LANE_CARS:
        def far(d, places: Sequence, m: float) -> bool:
            places = np.asarray(places, dtype=float)
            return np.hypot(places[:, 0] - d.position[0], places[:, 2] - d.position[2]).min() >= m

        for d in dummies:
            if (d.name.startswith("AC_PIT_") and len(pits) < len(grid) and far(d, [g.position for g in grid], 1.0)
                    and far(d, [p.position for p in pits], pit_boxes.APART_M) and far(d, lane.pos, OFF_LANE_M)):
                pits.append(dataclasses.replace(d, name=f"AC_PIT_{len(pits)}"))
                out.append(pits[-1])
    return grid[:len(pits)] + [d for d in out if not d.name.startswith("AC_START_")]


def ai_lines(lines: dict[str, ai_line.AiLine], own: list, dummies: list) -> dict[str, ai_line.AiLine]:
    """The AI lines of the layout's items that it ships. The one through the pit lane goes unless every pit box among
    its `dummies` is one of the lane's `own`: the game sends each AI car that wants fuel or tyres down it to its own
    box."""
    lane = {tuple(d.position) for d in own if d.name.startswith("AC_PIT_")}
    every = all(tuple(d.position) in lane for d in dummies if d.name.startswith("AC_PIT_"))
    return {name: line for name, line in lines.items() if every or name != "pit_lane.ai"}
