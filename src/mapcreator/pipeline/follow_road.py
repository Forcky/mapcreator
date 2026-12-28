"""Within the route stage, for a job that asks for it (`Job.follow_road`): the route's roads moved in the OSM data onto
the road the height model shows, where `core.road_bench` is sure of it."""

from __future__ import annotations

import logging

import numpy as np
import shapely

from mapcreator.config import Settings
from mapcreator.core import crossings, junctions, road_bench
from mapcreator.core.centreline import cumulative
from mapcreator.providers.osm import line_fixes, moved_road

log = logging.getLogger(__name__)

FILE = "road_line.json"
FINE_DEM_M = 2.0  # the strip a road leaves is 6-10 m wide
CORRIDOR_M = road_bench.REACH_M + road_bench.REFINE_M + 24.0
SELF_APART_M = 150.0  # the route's own road this far along it is another road (a hairpin's other leg)
TURN_DEG = 45.0  # where the route turns harder than this at a junction, onto another road, its corner stays
CROSSING_M = 5.0  # either side of a level crossing


def follow(route, data: dict, tracks: dict, tagged: list[dict] | None, region, settings: Settings,
           ) -> tuple[moved_road.MovedRoad | None, dict]:
    """How the route's roads move (None: not at all), and what road_line.json and the build's log say of it.
    `tagged`: the tagged road nodes, for the level crossings."""
    to_xy = region.to_xy()
    both = {"elements": list({(e["type"], e["id"]): e for e in tracks["elements"] + data["elements"]}.values())}
    line = moved_road.node_line(route, both, to_xy)
    if line is None:
        return None, {"left": "the route isn't one run of whole roads"}
    dem = region.elevation(settings)
    dem.load_corridor(line.xy, CORRIDOR_M)  # first: outside Tasmania this is what picks the height model
    if getattr(dem, "resolution_m", 99.0) > FINE_DEM_M or not hasattr(dem, "lidar_mask"):
        return None, {"left": "no height model fine enough here"}
    try:
        dem.lidar_mask(line.xy[:1])
    except Exception as e:  # noqa: BLE001 - without knowing where the model is fine, no line is moved on its word
        log.warning("LiDAR index unavailable (%s: %s); the road stays as mapped", type(e).__name__, e)
        return None, {"left": "the LiDAR index is unavailable"}
    heights = getattr(dem, "sample_own", dem.sample)  # a hole filled in from a coarser model would hide a shore
    found = road_bench.follow(line.xy, heights, fine=dem.lidar_mask, hold=_hold(line, both, tagged or []),
                              others=_others(line, both, to_xy))
    moved = [t for t in found.stretches if t.left is None]
    size = np.hypot(*found.move.T)
    left: dict[str, float] = {}
    for t in found.stretches:
        if t.left is not None:
            left[t.left] = round(left.get(t.left, 0.0) + t.to_m - t.from_m, 1)
    summary = {"moved_m": round(sum(t.to_m - t.from_m for t in moved), 1), "stretches": len(moved),
               "most_m": round(float(size.max()), 1), "left_m": left}
    if not moved:
        return None, summary
    return moved_road.MovedRoad(line, found, to_xy, region.to_lonlat()), summary


def _hold(line: moved_road.NodeLine, data: dict, tagged: list[dict]) -> list[tuple[float, float]]:
    """The stretches that stay: bridges, tunnels, roundabouts, corners at junctions, level crossings, and what was
    already redrawn by hand (`line_fixes`)."""
    s = cumulative(line.xy)
    tags = {e["id"]: e.get("tags") or {} for e in data["elements"] if e["type"] == "way"}
    out = []
    for k, w in enumerate(line.ways):
        t = tags[w]
        if crossings.is_bridge(t) or t.get("tunnel") not in (None, "no") or t.get("junction") in junctions.RING:
            out.append((float(s[k]), float(s[k + 1])))
        elif line_fixes.is_redrawn(line.nodes[k]) or line_fixes.is_redrawn(line.nodes[k + 1]):
            out.append((float(s[k]), float(s[k + 1])))
    met: dict[int, set] = {}
    for e in data["elements"]:
        if e["type"] == "way":
            for n in e["nodes"]:
                met.setdefault(n, set()).add(e["id"])
    d = np.diff(line.xy, axis=0)
    turn = np.degrees(np.abs(np.angle(np.exp(1j * np.diff(np.arctan2(d[:, 1], d[:, 0]))))))
    own = set(line.ways)
    for k in np.flatnonzero(turn > TURN_DEG):
        if met[line.nodes[k + 1]] - own or line.ways[k] != line.ways[k + 1]:
            out.append((float(s[k + 1]), float(s[k + 1])))
    rail = {n["id"] for n in tagged if n["tags"].get("railway")}
    out += [(float(at) - CROSSING_M, float(at) + CROSSING_M) for n, at in zip(line.nodes, s) if n in rail]
    return out


def _others(line: moved_road.NodeLine, data: dict, to_xy):
    """How far points are from the nearest mapped road that isn't the route's road beside them, by station along it."""
    at = moved_road._places(data, to_xy)
    own = {frozenset(p) for p in zip(line.nodes, line.nodes[1:])}
    low, high = line.xy.min(axis=0) - 100, line.xy.max(axis=0) + 100
    segs = []
    for e in data["elements"]:
        if e["type"] == "way":
            ids = [n for n in e["nodes"] if n in at]
            segs += [(at[a], at[b]) for a, b in zip(ids, ids[1:]) if frozenset((a, b)) not in own
                     and np.all(np.maximum(at[a], at[b]) > low) and np.all(np.minimum(at[a], at[b]) < high)]
    tree = shapely.STRtree(shapely.linestrings(np.array(segs).reshape(-1, 2, 2)))
    mine, _, _ = road_bench.cl.resample(line.xy, 4.0)

    def apart(xy: np.ndarray) -> np.ndarray:
        out = np.full(len(xy), np.inf)
        if len(segs):
            (i, _), d = tree.query_nearest(shapely.points(xy), return_distance=True, all_matches=False)
            out[i] = d
        far = int(SELF_APART_M / 4.0)
        for k, p in enumerate(xy):  # the k-th point is beside the k-th station
            rest = np.r_[mine[:max(0, k - far)], mine[k + far:]]
            if len(rest):
                out[k] = min(out[k], float(np.hypot(*(rest - p).T).min()))
        return out
    return apart
