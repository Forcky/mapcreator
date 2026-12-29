"""Links of a race track that OpenStreetMap maps in several pieces, or as part of a longer way.

A way with both ends on the loop is a link as it stands (`race_track`). A short cut is often drawn otherwise: two or
three ways end to end, or a cross road between two links, so that no one way runs from the loop to the loop. `chained`
follows the raceways from node to node and puts each such road together.

A road is followed only the way its pieces' `oneway` allows, turns no more sharply where they meet than a car can, and
touches the loop only at its ends, where it leaves and joins the way the loop runs. Nothing is drawn that isn't mapped: where two ways don't share a node there's a gap,
and no road.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import shapely

from mapcreator.core.centreline import cumulative
from mapcreator.providers.osm import graph as osm_graph

log = logging.getLogger(__name__)

PIECES_MAX = 10  # stretches from one junction to the next
FOUND_MAX = 24  # roads looked at on one track
TURN_MIN_COS = 0.0  # two pieces meeting at more than 90 degrees aren't driven from one to the other
JOIN_MIN_COS = -0.5  # as `core.race.layouts.MEETS_MIN_COS`
HEADING_OVER_M = 10.0  # what a piece's direction at its end is read over
MIN_M = 20.0


def chained(ways: Sequence[dict], nodes: dict[int, Sequence[int]], loop_xy: np.ndarray,
            named: Sequence[Sequence[int]] = ()) -> list[dict]:
    """The links made of several of `ways` (venue.json's: "id", "tags", "xy", "meets"; raceways a layout may use), or of
    part of one. One with the role "circuit" is driven by the loop in part, and only the rest of it can be in a link.
    `nodes`: each way's node ids. `loop_xy`: the loop, closed. `named`: the ways of the links the venue's facts name,
    which are kept first.

    Each is a way like the others with the role "link" and `pieces`, the ids of its ways in the order they're driven.
    Its id is that of the longest of them no other link has."""
    place, users, loop = {}, {}, {}
    for w in ways:
        for n, p in zip(nodes[w["id"]], w["xy"]):
            place[n] = p
            users.setdefault(n, set()).add(w["id"])
        loop |= {m["node"]: m["at_m"] for m in w["meets"]}
    # The stretches between junctions: where ways meet each other or the loop, and their ends.
    out_of: dict[int, list[tuple[int, int, list[int]]]] = {}
    for w in ways:
        own = list(nodes[w["id"]])
        stops = [k for k, n in enumerate(own) if n in loop or len(users[n]) > 1 or k in (0, len(own) - 1)]
        forward, backward = osm_graph._direction(w["tags"])
        for a, b in zip(stops[:-1], stops[1:]):
            part = own[a:b + 1]
            if w["role"] == "circuit" and len(part) == 2 and part[0] in loop and part[1] in loop:
                continue  # the loop itself
            if forward:
                out_of.setdefault(part[0], []).append((part[-1], w["id"], part))
            if backward:
                out_of.setdefault(part[-1], []).append((part[0], w["id"], part[::-1]))

    whole = {frozenset((nodes[w["id"]][0], nodes[w["id"]][-1])) for w in ways
             if nodes[w["id"]][0] in loop and nodes[w["id"]][-1] in loop}
    found: dict[frozenset, tuple[list[int], list[int]]] = {}

    def follow(at: int, path: list[int], used: list[int], pieces: int) -> None:
        for to, way, part in out_of.get(at, ()):
            if to in path or pieces >= PIECES_MAX or not _goes_on(path, part, place):
                continue
            onward, ids = path + part[1:], used if used and used[-1] == way else [*used, way]
            if to not in loop:
                follow(to, onward, ids, pieces + 1)
            elif len(ids) > 1 or frozenset((onward[0], to)) not in whole:
                found.setdefault(frozenset(onward), (onward, ids))

    for n in sorted(loop):
        follow(n, [n], [], 0)

    by_id = {w["id"]: w for w in ways}
    roads = []
    for path, ids in found.values():
        xy = np.array([place[n] for n in path], dtype=float)
        length = float(cumulative(xy)[-1])
        if length >= MIN_M and _joins(xy, loop_xy):
            roads.append((_rank(ids, named), len(ids), -length, ids, path, xy))
    roads.sort(key=lambda r: r[:4])
    if len(roads) > FOUND_MAX:
        log.info("%d roads across the track's infield, the first %d kept", len(roads), FOUND_MAX)
    taken = {w["id"] for w in ways if w["role"] == "link"}
    out = []
    for _, _, _, ids, path, xy in roads[:FOUND_MAX]:
        lengths = {i: _own_length(by_id[i], nodes[i], path) for i in ids}
        free = [i for i in sorted(lengths, key=lambda i: (-lengths[i], i)) if i not in taken]
        if not free:
            log.info("a link along ways %s left out: other links have their ids", ids)
            continue
        taken.add(free[0])
        out.append({"id": free[0], "role": "link", "pieces": ids, "tags": _tags([by_id[i]["tags"] for i in ids]),
                    "xy": xy.tolist(), "meets": [{"node": n, "at_m": loop[n]} for n in (path[0], path[-1])]})
    return out


def _rank(ids: list[int], named: Sequence[Sequence[int]]) -> int:
    """Where a road's ways are in the facts' list, driven either way; after all of them where they aren't."""
    return next((k for k, own in enumerate(named) if ids in (list(own), list(own)[::-1])), len(named))


def _goes_on(path: list[int], part: list[int], place: dict) -> bool:
    """Whether a car goes from the end of `path` on along `part`; from the loop, wherever it leads."""
    if len(path) < 2:
        return True
    into = _heading([place[n] for n in path[::-1]])
    return float(-into @ _heading([place[n] for n in part])) >= TURN_MIN_COS


def _joins(xy: np.ndarray, loop_xy: np.ndarray) -> bool:
    """Whether a road can be driven from the loop to the loop, the way the loop runs or the other way all through."""
    s, lap = cumulative(loop_xy), shapely.LineString(loop_xy)
    ways = []
    for end, sign in ((xy, 1.0), (xy[::-1], -1.0)):
        at = lap.project(shapely.Point(end[0]))
        a, b = (np.array([np.interp((at + d) % s[-1], s, loop_xy[:, k]) for k in (0, 1)]) for d in (-1.0, 1.0))
        ways.append(sign * float(_heading(end) @ (b - a)) / max(float(np.hypot(*(b - a))), 1e-9))
    return min(ways) >= JOIN_MIN_COS or max(ways) <= -JOIN_MIN_COS


def _heading(points: list) -> np.ndarray:
    """The direction a line sets off in, over its first HEADING_OVER_M."""
    xy = np.asarray(points, dtype=float)
    s = cumulative(xy)
    d = min(HEADING_OVER_M, s[-1])
    v = np.array([np.interp(d, s, xy[:, k]) for k in (0, 1)]) - xy[0]
    return v / max(float(np.hypot(*v)), 1e-9)


def _own_length(way: dict, own: Sequence[int], path: list[int]) -> float:
    """The metres of a way that are on a path."""
    on = set(path)
    xy = np.asarray(way["xy"], dtype=float)
    return float(sum(np.hypot(*(xy[k + 1] - xy[k])) for k in range(len(own) - 1) if own[k] in on and own[k + 1] in on))


def _tags(tags: list[dict]) -> dict:
    """What every piece's tags agree on."""
    return {k: v for k, v in tags[0].items() if all(t.get(k) == v for t in tags[1:])}
