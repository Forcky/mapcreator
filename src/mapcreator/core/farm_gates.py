"""Farm gates where driveways and tracks go through the paddock fences (`core.fences`).

A fence that keeps stock in has a gate wherever a track goes through it, and the paddock fences left a bare gap there.
OpenStreetMap has a gate for about 1 in 36 of the driveways and tracks that leave Australia's country roads, half of them
within 19 m of the road's middle, which is about where a road reserve ends.

**Mapped ones** (`mapped`): a gate OpenStreetMap has on a track stands where it's mapped, square to the track, with or
without a fence. It's left out nearer than CLEAR_M to the road's edge, and where the stations are `blocked` (towns,
bridges, tunnels, fords). One on a service road is a factory's or an airport's as often as a farm's, so it only counts in
a paddock fence.

**The rest** (`in_fences`) are an estimate, and stand only in a paddock fence's own gap: where the fence ends either side
of a driveway, a service road, a track or a private road that has no name, and its next stretch begins no further off
than the way's width explains. The fence is run on to the gate's posts. There's none where the map has a gate or a cattle
grid further along the same way, nor where the way is wider than two leaves.

**Shut or open:** a track's is shut, since it's a paddock's, unless the ROAD CLOSED sign that closes the track off the
stage (`stub_closures.place_tracks`) would stand in it. A driveway's or a service road's stands open, swung in off
the road along the way's own edge. Which side it hangs on is drawn by the way's own junction, so every build has it alike.

**The gate:** galvanised pipe, 1.17 m high, in the lengths Australian makers sell (Cyclone's 5 Bar and N-Sure field
gates: https://cycloneproducts.com.au/products/field-gates/5-bar), on two round timber posts. Councils' drawings of rural
accesses ask for gates that open inward (Armidale Regional Council, 030-073: "an inward opening 3.6m gate").

Like the fences, none is solid.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import shapely

from mapcreator.core import fences, gates, power, scenery

OPENINGS_M = (3.0, 3.6, 4.2, 4.8, 6.1)  # the openings gates are made for; a wider way has two leaves, of 4.8 m at most
LEAF_SHORT_M = 0.03  # how much shorter than its opening a gate is
LEAF_TOP_M = 1.17
RAILS = (0.0, 0.22, 0.44, 0.7, 1.0)  # the five bars, as shares of the gate's height
TUBE_R = 0.0168  # 25 mm nominal pipe is 33.7 mm across
UNDER_M = 0.1  # the bottom bar above the ground, at the least
POST_R, POST_TOP_M = 0.09, 1.45
OPEN_AWAY_DEG = 6.0  # an open one, from the way's own direction
MAX_SLOPE = 0.35  # along a gate; steeper, and it has none

SPARE_M = 1.0  # a gap this much wider than the way explains is still its gateway
MIN_SIN = 0.5  # a way nearer along the fence than 30 degrees has none
CLEAR_M = 2.5  # a mapped gate from the road's edge
SIGN_M = 1.2  # a shut one keeps this far from the track's ROAD CLOSED sign
SAME_M = 8.0  # a mapped gate this near the fence is the fence's own
ON_WAY_M = 1.0  # a mapped gate this near a way's line is on it
KINDS = ("gate", "swing_gate")  # OSM's `barrier`; the rest (bollards, booms, chains) aren't farm gates
GRIDS = ("cattle_grid",)

Sampler = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class Gate:
    a: np.ndarray  # its two posts (x, y), region CRS
    b: np.ndarray
    inward: np.ndarray  # the way's direction there, away from the road (unit)
    s: float  # the nearest station
    side: str  # "L" or "R" of the centreline
    kind: str  # the way's kind (`junctions.driveway_kind`)
    open: bool
    left: bool  # an open single leaf hangs on `a`
    node: int | None = None  # the mapped gate's OSM node; None for one that's an estimate

    @property
    def width_m(self) -> float:
        return float(np.hypot(*(self.b - self.a)))


def on_ways(drives: list[dict], nodes: list[dict]) -> list[dict]:
    """The driveways (`junctions.find_driveways`), each with the `gates` mapped on its line: their OSM node, kind and
    distance along it. `nodes` are the tagged nodes on the roads round about."""
    at = [n for n in nodes if (n.get("tags") or {}).get("barrier") in KINDS + GRIDS]
    if not drives or not at:
        return drives
    tree = shapely.STRtree(shapely.points([n["xy"] for n in at]))
    out = []
    for d in drives:
        line = shapely.LineString(d["line"])
        near = tree.query(line, predicate="dwithin", distance=ON_WAY_M)
        found = sorted(({"node": int(at[k]["id"]), "kind": at[k]["tags"]["barrier"],
                         "at_m": round(float(line.project(shapely.Point(at[k]["xy"]))), 2)} for k in near),
                       key=lambda g: (g["at_m"], g["node"]))
        out.append({**d, "gates": found} if found else d)
    return out


def _opening(need: float) -> float | None:
    """The opening for a way `need` metres across along the fence: one leaf, or two of a size."""
    made = OPENINGS_M + tuple(2 * m for m in OPENINGS_M[1:-1])
    return next((m for m in made if m >= need - 0.05), None)


def _direction(line: shapely.LineString, at_m: float) -> np.ndarray:
    a, b = line.interpolate(max(at_m - 1.0, 0.0)), line.interpolate(min(at_m + 1.0, line.length))
    v = np.array([b.x - a.x, b.y - a.y])
    return v / max(float(np.hypot(*v)), 1e-9)


def _hung(d: dict) -> bool:
    return bool(gates._seed(f"farm:{d.get('node')}:{d.get('way_id')}") & 1)


def _shut(d: dict, along: float, signs: dict[int, float] | None) -> bool:
    """Whether the gate `along` metres out on a way stands shut. `signs`: how far out each track's closure sign is."""
    return d["kind"] == "track" and abs((signs or {}).get(d.get("id"), -math.inf) - along) >= SIGN_M


def closure_signs(closures: list[dict]) -> dict[int, float]:
    """How far out along its track each ROAD CLOSED sign stands, by driveway (track_closures.json's records)."""
    return {r["driveway"]: r["edge_m"] + r["elements"]["sign"]["d_m"] for r in closures
            if "sign" in r.get("elements", ())}


def mapped(drives: list[dict], c, sec, blocked: np.ndarray | None = None,
           signs: dict[int, float] | None = None) -> list[Gate]:
    """The gates mapped on the tracks leaving the route (`on_ways`), square to them. Only a track's first: what's behind
    it is out of sight or another paddock's."""
    out = []
    for d in drives:
        first = next((g for g in d.get("gates", ()) if g["kind"] in KINDS), None)
        width = _opening(float(d["width_m"]))
        if d["kind"] != "track" or first is None or width is None:
            continue
        line = shapely.LineString(d["line"])
        if first["at_m"] > line.length - 0.5:
            continue
        p = shapely.get_coordinates(line.interpolate(first["at_m"]))[0]
        u = _direction(line, first["at_m"])
        across = np.array([-u[1], u[0]])
        ends = p + np.array([[0.5], [-0.5]]) * width * across
        edge, at = scenery.edge_distance(ends, c["xy"], c["heading"], sec["half_left"], sec["half_right"])
        if edge.min() < CLEAR_M or (blocked is not None and np.asarray(blocked, bool)[at].any()):
            continue
        out.append(Gate(ends[0], ends[1], u, float(c["s"][at[0]]), "L" if d["side"] == "left" else "R", d["kind"],
                        not _shut(d, first["at_m"], signs), _hung(d), first["node"]))
    return out


def in_fences(plan: fences.Plan, drives: list[dict], c,
              signs: dict[int, float] | None = None) -> tuple[fences.Plan, list[Gate]]:
    """The gates in the paddock fences' own gaps at `drives`, and the plan with its fences run on to their posts."""
    runs = [replace(r) for r in plan.runs]
    ends = [(k, e) for k in range(len(runs)) for e in (0, -1)]
    if not ends:
        return plan, []
    at = np.array([runs[k].xy[e] for k, e in ends])
    taken, out = set(), []
    for d in drives:
        if d.get("name"):
            continue  # a road of its own
        line = shapely.LineString(d["line"])
        side = "L" if d["side"] == "left" else "R"
        near = [i for i in np.flatnonzero(shapely.distance(shapely.points(at), line) < 12.0)
                if runs[ends[i][0]].side == side and i not in taken]
        best = None
        for n, i in enumerate(near):
            for j in near[n + 1:]:
                gap = float(np.hypot(*(at[j] - at[i])))
                if ends[i][0] == ends[j][0] or gap < 1.0 or (best is not None and gap >= best[0]):
                    continue
                cross = shapely.intersection(line, shapely.LineString([at[i], at[j]]))
                if cross.geom_type != "Point" or cross.is_empty:
                    continue
                u = (at[j] - at[i]) / gap
                along = float(line.project(cross))
                way = _direction(line, along)
                sin = abs(float(u[0] * way[1] - u[1] * way[0]))
                if sin < MIN_SIN:
                    continue
                need = float(d["width_m"]) / sin
                if gap > need + 2 * fences.DRIVE_CLEAR_M / sin + 2 * fences.SAMPLE_M + SPARE_M:
                    continue
                best = (gap, i, j, shapely.get_coordinates(cross)[0], u, along, way, need)
        if best is None:
            continue
        gap, i, j, x, u, along, way, need = best
        on = d.get("gates", ())
        width = _opening(need)
        if width is None or any(abs(g["at_m"] - along) > SAME_M or g["kind"] in GRIDS for g in on):
            continue
        # The way needn't cross at the gap's middle: the gate keeps inside it.
        mid = float(np.clip((x - at[i]) @ u, width / 2, max(gap - width / 2, width / 2)))
        if gap < width:
            continue
        posts = at[i] + np.array([[mid - width / 2], [mid + width / 2]]) * u
        near_s = c["s"][int(np.argmin(np.hypot(*(np.asarray(c["xy"], float) - x).T)))]
        out.append(Gate(posts[0], posts[1], way, float(near_s), side, d["kind"], not _shut(d, along, signs), _hung(d),
                        next((g["node"] for g in on), None)))
        for n, post in ((i, posts[0]), (j, posts[1])):
            taken.add(n)
            k, e = ends[n]
            if float(np.hypot(*(post - runs[k].xy[e]))) < 0.05:
                continue
            here = 0 if e == 0 else len(runs[k].xy)
            runs[k].xy, runs[k].s = np.insert(runs[k].xy, here, post, axis=0), np.insert(runs[k].s, here, runs[k].s[e])
    return replace(plan, runs=runs), out


def _leaf(foot: np.ndarray, way: np.ndarray, length: float, ground: Sampler) -> list | None:
    """One leaf hung at `foot` along `way`, lying with the ground under it; None where there's none, or it's too steep."""
    t = np.linspace(0.0, 1.0, 7)
    p = foot + t[:, None] * length * way
    h = ground(p[:, 0], p[:, 1])
    if not np.isfinite(h).all() or abs(h[-1] - h[0]) > MAX_SLOPE * length:
        return None
    base = h[0] + t * (h[-1] - h[0])
    lift = UNDER_M + float(np.max(h - base))
    if lift > 0.45:
        return None

    def at(share: float, up: float) -> np.ndarray:
        return np.r_[foot + share * length * way, h[0] + share * (h[-1] - h[0]) + lift + up]

    top = LEAF_TOP_M - TUBE_R
    bars = [(at(0, r * top), at(1, r * top)) for r in RAILS]
    bars += [(at(x, 0), at(x, top)) for x in (0.0, 0.5, 1.0)] + [(at(0.5, 0), at(0, top)), (at(0.5, 0), at(1, top))]
    lo, hi = np.array([a for a, _ in bars]), np.array([b for _, b in bars])
    return [fences._with_uv(power._prisms(lo, hi, np.full(len(lo), TUBE_R), 4), "wire")]


def _turned(v: np.ndarray, rad: float) -> np.ndarray:
    return np.array([math.cos(rad) * v[0] - math.sin(rad) * v[1], math.sin(rad) * v[0] + math.cos(rad) * v[1]])


def build(planned: list[Gate], ground: Sampler) -> tuple[list[tuple[float, list]], list[dict]]:
    """Each gate's pieces on the ground as built, with its station (`fences.build` puts them in its own meshes), and
    their records. One whose posts have no ground, or that no leaf fits, is left out."""
    pieces, records = [], []
    for g in planned:
        posts = np.array([g.a, g.b])
        h = ground(posts[:, 0], posts[:, 1])
        if not np.isfinite(h).all():
            continue
        u = (g.b - g.a) / g.width_m
        half = g.width_m > OPENINGS_M[-1] + 0.05
        length = (g.width_m / 2 if half else g.width_m) - LEAF_SHORT_M
        turn = math.copysign(math.radians(OPEN_AWAY_DEG), float(u[0] * g.inward[1] - u[1] * g.inward[0]))
        hinges = [(g.a, u, turn), (g.b, -u, -turn)]
        hinges = hinges if half else hinges[:1] if g.left else hinges[1:]
        is_open = g.open
        leaves = [_leaf(p, _turned(g.inward, t), length, ground) for p, _, t in hinges] if is_open else [None]
        if any(x is None for x in leaves):  # a bank in the way of it opened: shut
            is_open, leaves = False, [_leaf(p, v, length, ground) for p, v, _ in hinges]
        if any(x is None for x in leaves):
            continue
        pieces.append((g.s, fences._uprights(posts, h, POST_TOP_M, POST_R, 6, "timber", True)
                       + [q for x in leaves for q in x]))
        records.append({"side": g.side, "at_m": round(g.s, 1), "kind": g.kind, "open": is_open, "leaves": len(hinges),
                        "width_m": round(g.width_m, 2), "posts": np.round(posts, 2).tolist(),
                        **({"node": g.node} if g.node is not None else {"estimate": True})})
    return pieces, records
