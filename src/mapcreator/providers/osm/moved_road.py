"""A route's roads moved sideways in the OSM data itself, so everything read from it afterwards agrees.

`core.road_bench` says how far to move the route's line. Moving only that line would leave its junctions, signs, gates
and driveways behind, on the line as mapped. Here the route's own nodes move, the followed line's points go in between
them, and the ways that meet the route bend across to it over their first stretch. Each answer the route stage gets for
the same place (roads, tracks, service roads, tagged nodes) goes through `MovedRoad.on`, by node id.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mapcreator.core.centreline import cumulative
from mapcreator.core.road_bench import Followed

FIRST_ID = -(10 ** 9)  # ids no OSM node has, and none of `line_fixes`'s
INSERT_EVERY = 2  # one in this many of the followed line's stations becomes a node
CLEAR_M = 3.0  # and none nearer than this to a mapped node
FADE_M, FADE_PER_M = 20.0, 8.0  # a way meeting the route is back on its mapped line after this, or this per metre moved
STILL_M = 0.05


@dataclass
class NodeLine:
    """The route as whole pieces of its OSM ways: the node ids along it, each piece's way, and the nodes' places."""
    nodes: list[int]
    ways: list[int]  # one per piece
    xy: np.ndarray


def _places(data: dict, to_xy) -> dict[int, tuple[float, float]]:
    nodes = [e for e in data["elements"] if e["type"] == "node"]
    if not nodes:
        return {}
    x, y = to_xy.transform([e["lon"] for e in nodes], [e["lat"] for e in nodes])
    return {e["id"]: (float(a), float(b)) for e, a, b in zip(nodes, x, y)}


def node_line(route, data: dict, to_xy) -> NodeLine | None:
    """The nodes the route runs through, with the ones just before its start and after its end; None where the route
    isn't one run of whole pieces (it uses a piece twice)."""
    at = _places(data, to_xy)
    ways = {e["id"]: [n for n in e["nodes"] if n in at] for e in data["elements"] if e["type"] == "way"}
    pairs: list[tuple[int, int, int]] = []
    for k, w in enumerate(route.seg_way):
        p, q = route.xy[k], route.xy[k + 1]
        if np.hypot(*(q - p)) < 1e-6:
            continue
        ids = ways[route.ways[int(w)]["id"]]
        a, b = np.array([at[n] for n in ids[:-1]]), np.array([at[n] for n in ids[1:]])
        off = _off(p, a, b) + _off(q, a, b)
        i = int(np.argmin(off))
        u, v = (ids[i], ids[i + 1]) if np.dot(b[i] - a[i], q - p) > 0 else (ids[i + 1], ids[i])
        pair = (u, v, route.ways[int(w)]["id"])
        if pairs and pairs[-1] == pair:
            continue  # a waypoint in the middle of a piece
        if off[i] > 0.1 or (pairs and pairs[-1][1] != u):
            return None
        pairs.append(pair)
    nodes = [pairs[0][0]] + [v for _, v, _ in pairs] if pairs else []
    if len(set(nodes)) < len(nodes) or len(nodes) < 2:
        return None
    return NodeLine(nodes, [w for _, _, w in pairs], np.array([at[n] for n in nodes]))


def _off(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    t = np.clip(((p - a) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-12), 0, 1)
    return np.hypot(*(a + d * t[:, None] - p).T)


@dataclass
class MovedRoad:
    line: NodeLine
    followed: Followed
    to_xy: object
    to_lonlat: object
    places: dict[int, tuple[float, float]] = field(default_factory=dict)  # node id -> its new lon, lat
    between: dict[tuple[int, int, int], list[int]] = field(default_factory=dict)  # (way, a, b) -> new nodes
    new: dict[int, dict] = field(default_factory=dict)
    moves: dict[int, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        f, s = self.followed, cumulative(self.line.xy)
        moved = np.hypot(*f.move.T) > STILL_M
        to = {}
        for n, xy, at in zip(self.line.nodes, self.line.xy, s):
            move = self._move(at)
            if np.hypot(*move) <= STILL_M:
                self.moves[n] = np.zeros(2)
                continue
            i = int(np.clip(np.searchsorted(f.s, at), 1, len(f.s) - 1))
            # Among moved stations the node goes on the followed line itself, which has no corner at the node.
            to[n] = self._on_line(at) if moved[i - 1] and moved[i] else xy + move
            self.moves[n] = to[n] - xy
        self._place(to)
        fresh = {}
        for k, way in enumerate(self.line.ways):
            a, b = self.line.nodes[k], self.line.nodes[k + 1]
            inside = np.flatnonzero((f.s > s[k] + CLEAR_M) & (f.s < s[k + 1] - CLEAR_M))
            if not moved[inside].any():
                continue
            ids = []
            for i in inside[inside % INSERT_EVERY == 0]:
                ids.append(FIRST_ID - len(fresh))
                fresh[ids[-1]] = f.xy[i]
            self.between[way, a, b] = ids
            self.between[way, b, a] = ids[::-1]
        if fresh:
            lon, lat = self.to_lonlat.transform(*np.array(list(fresh.values())).T)
            self.new = {n: {"type": "node", "id": n, "lon": float(x), "lat": float(y)}
                        for n, x, y in zip(fresh, lon, lat)}

    def _move(self, at) -> np.ndarray:
        return np.array([np.interp(at, self.followed.s, self.followed.move[:, k]) for k in (0, 1)]).T

    def _on_line(self, at) -> np.ndarray:
        return np.array([np.interp(at, self.followed.s, self.followed.xy[:, k]) for k in (0, 1)]).T

    def _place(self, to: dict[int, np.ndarray]) -> None:
        if to:
            lon, lat = self.to_lonlat.transform(*np.array(list(to.values())).T)
            self.places |= {n: (float(x), float(y)) for n, x, y in zip(to, lon, lat)}

    def points(self, xy: np.ndarray) -> np.ndarray:
        """Points given beside the mapped line (waypoints), moved as the road beside them is."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        a, b, s = self.line.xy[:-1], self.line.xy[1:], cumulative(self.line.xy)
        out = xy.copy()
        for i, p in enumerate(xy):
            k = int(np.argmin(_off(p, a, b)))
            d = b[k] - a[k]
            t = np.clip(np.dot(p - a[k], d) / max(float(np.dot(d, d)), 1e-12), 0, 1)
            out[i] += self._move(s[k] + t * (s[k + 1] - s[k]))
        return out

    def on(self, data: dict) -> dict:
        """`data` with the moved nodes, the new ones between them, and the ways meeting the route bent across to it.
        `data` isn't changed."""
        self._bend(data)
        out, used = [], set()
        for e in data["elements"]:
            if e["type"] == "node" and e["id"] in self.places:
                lon, lat = self.places[e["id"]]
                e = {**e, "lon": lon, "lat": lat}
            elif e["type"] == "way":
                ids = list(e["nodes"])
                full = ids[:1]
                for a, b in zip(ids, ids[1:]):
                    full += [*self.between.get((e["id"], a, b), ()), b]
                if len(full) > len(ids):
                    used.update(full)
                    e = {**e, "nodes": full}
            out.append(e)
        return {**data, "elements": [n for i, n in self.new.items() if i in used] + out}

    def _bend(self, data: dict) -> None:
        """Places for the nodes of the ways that meet the route, near where they do. Railways stay (`hold` keeps the
        road still at a level crossing)."""
        at = _places(data, self.to_xy)
        best: dict[int, tuple[float, np.ndarray]] = {}
        for e in data["elements"]:
            if e["type"] != "way" or "railway" in (e.get("tags") or {}):
                continue
            ids = [n for n in e["nodes"] if n in at]
            meets = [i for i, n in enumerate(ids) if n in self.moves and self.moves[n].any()]
            if not meets or len(ids) < 2:
                continue
            s = cumulative(np.array([at[n] for n in ids]))
            for i in meets:
                move = self.moves[ids[i]]
                fade = max(FADE_M, FADE_PER_M * float(np.hypot(*move)))
                for way in (range(i + 1, len(ids)), range(i - 1, -1, -1)):
                    for j in way:
                        share = 1 - abs(s[j] - s[i]) / fade
                        if share <= 0 or ids[j] in self.moves:
                            break
                        if share > best.get(ids[j], (0, None))[0]:
                            best[ids[j]] = (share, move * share)
        self._place({n: np.array(at[n]) + move for n, (_, move) in best.items() if n not in self.places})
