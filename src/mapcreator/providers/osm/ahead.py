"""The places ahead on a numbered road, and how far along it they are: OpenStreetMap's roads with that number (`ref`),
followed from the local index piece by piece, and its cities, towns and villages (`osm.places`), for the signs with their
names (`core.distance_signs`).

Checked against 405 of South Australia's own signs (its published list, 27 Dec 2026): half of 899 distances agree within
700 m, and 9 in 10 within 2.3 km.
"""

from __future__ import annotations

import heapq
import json
import math
from collections import defaultdict
from contextlib import closing

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

from mapcreator.core.distance_signs import NEAR_KM, REACH_KM, Ahead
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import places

TILE_DEG = 0.03  # the index is read in squares this wide, as the road runs through them
AT_KM = 0.05  # the start, on the road
BESIDE_KM = {"city": 5.0, "town": 2.5, "village": 1.5}  # a place's middle, from the road, for it to be on it
ROUNDS_KM = (60.0, 125.0, REACH_KM)
AHEAD_DEG = 75.0
STEP_KM = 0.25

_WAYS = """SELECT w.id, w.tags_json, w.coords, w.node_ids FROM road_rtree r JOIN ways w ON w.id = r.id
WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?
AND (w.tags_json LIKE ? OR w.tags_json LIKE '%"junction":"roundabout"%')"""


class _Road:
    """The ways of one numbered road, read as they're needed: what each node leads to, and how far."""

    def __init__(self, con, number: str):
        self.con, self.number = con, number
        self.seen, self.ways, self.at, self.xy = set(), set(), defaultdict(list), {}

    def load(self, p) -> None:
        tile = (math.floor(p[0] / TILE_DEG), math.floor(p[1] / TILE_DEG))
        if tile in self.seen:
            return
        self.seen.add(tile)
        x, y = tile[0] * TILE_DEG, tile[1] * TILE_DEG
        for i, tags, coords, nodes in self.con.execute(_WAYS, (x, x + TILE_DEG, y, y + TILE_DEG, f"%{self.number}%")):
            if i in self.ways or nodes is None:
                continue
            self.ways.add(i)
            tags = json.loads(tags)
            round_ = tags.get("junction") == "roundabout"
            if not round_ and self.number not in (r.strip().upper() for r in tags.get("ref", "").replace("/", ";").split(";")):
                continue
            c, n = np.frombuffer(coords, "<f8").reshape(-1, 2), np.frombuffer(nodes, "<i8").tolist()
            d = _km(c[:-1], c[1:]).tolist()
            oneway = tags.get("oneway")
            if oneway == "-1":
                n, c, d = n[::-1], c[::-1], d[::-1]
            both = not (round_ or oneway in ("yes", "1", "true", "-1") or tags.get("highway") == "motorway")
            for u, v, far in zip(n[:-1], n[1:], d):
                self.at[u].append((v, far))
                if both:
                    self.at[v].append((u, far))
            self.xy.update(zip(n, map(tuple, c.tolist())))


def _km(a, b) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = np.cos(np.radians((a[..., 1] + b[..., 1]) / 2))
    return 111.195 * np.hypot((b[..., 0] - a[..., 0]) * k, b[..., 1] - a[..., 1])


def along(index_path, start: tuple[float, float], heading: tuple[float, float], number: str, epsg: int) -> list[Ahead]:
    """The cities, towns and villages on road `number` ahead of `start` (in EPSG:`epsg`, on that road) for traffic going
    the way of `heading` (a vector), nearest first, as far as the first city or REACH_KM. An index built without the
    places raises `index.IndexUnavailable`."""
    from mapcreator.providers.osm import index

    lonlat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True)
    p, q = np.array(lonlat.transform([start[0], start[0] + 100 * heading[0]], [start[1], start[1] + 100 * heading[1]])).T
    k = math.cos(math.radians(p[1]))
    way = (q - p) * [k, 1.0]
    way /= np.hypot(*way)
    with closing(index._connect(index_path)) as con:
        road = _Road(con, number)
        for dx in (-0.5, 0.5):  # the start's own square, and those it's near
            for dy in (-0.5, 0.5):
                road.load((p[0] + dx * TILE_DEG, p[1] + dy * TILE_DEG))
        begun, behind = _begin(road, p, way, k)
        if not begun:
            return []
        towns = [t for t in places.everywhere(index_path, tuple(BESIDE_KM)) if _km(t.xy, p) <= REACH_KM]
        if not towns:
            return []
        at = np.array([t.xy for t in towns])
        heap, done, points, got = begun, dict.fromkeys(behind, math.inf), [], []
        heapq.heapify(heap)
        for reach in ROUNDS_KM:
            while heap and heap[0][0] <= reach:
                d, n, before = heapq.heappop(heap)
                if n in done:
                    continue
                done[n] = d
                xy = road.xy[n]
                d0, xy0 = (done[before], road.xy[before]) if before is not None else (0.0, tuple(p))
                for t in np.linspace(1.0, 0.0, int((d - d0) / STEP_KM) + 1, endpoint=False):  # a long straight has few nodes
                    points.append((xy0[0] + t * (xy[0] - xy0[0]), xy0[1] + t * (xy[1] - xy0[1]), d0 + t * (d - d0)))
                road.load(xy)
                for v, step in road.at[n]:
                    if v not in done:
                        heapq.heappush(heap, (d + step, v, n))
            if not points:
                return []
            on = np.array(points)
            got = _beside(towns, at, on[:, :2], on[:, 2], k)
            if not heap or any(a.kind == "city" and a.km >= NEAR_KM for a in got):
                break
    return got


def _begin(road: _Road, p, way, k) -> tuple[list[tuple], set[int]]:
    """Where the road goes on from `p` the way of `way`: the far end of each piece of it there that leads ahead, with how
    far it is; and the nodes just behind, where the way ahead never goes back through."""
    out, behind = [], set()
    for u, leads in list(road.at.items()):
        a = (np.array(road.xy[u]) - p) * [k, 1.0] * 111.195
        for v, far in leads:
            b = (np.array(road.xy[v]) - p) * [k, 1.0] * 111.195
            along_ = b - a
            size = float(np.hypot(*along_))
            if size == 0 or abs(along_ @ way) < math.cos(math.radians(AHEAD_DEG)) * size:
                continue
            t = float(np.clip(-(a @ along_) / size**2, 0.0, 1.0))
            if np.hypot(*(a + t * along_)) > AT_KM:
                continue
            if along_ @ way > 0:
                out.append((far * (1 - t), v, None))
            else:
                behind.add(v)
    return out, behind - {v for _, v, _ in out}


def _beside(towns, at, xy, km, k) -> list[Ahead]:
    """The places beside the road followed so far, by how far along it is the nearest point of it."""
    d, i = cKDTree(xy * [k, 1.0]).query(at * [k, 1.0])
    near = d * 111.195 <= [BESIDE_KM[t.kind] for t in towns]
    return sorted((Ahead(towns[j].name, towns[j].kind, float(km[i[j]])) for j in np.flatnonzero(near)), key=lambda a: a.km)
