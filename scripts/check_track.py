"""Faults in a finished track that the validator passes and nobody would report: steps in the road, grass over it,
things standing in it, things floating or buried, trees off the ground.

For development only: a build never runs it, and most of what it finds isn't worth failing one for. It measures the KN5
files as the game reads them against the road's centreline, so it needs a track's work folder.

    python scripts/check_track.py work/my_road                       # prints the faults as JSON
    python scripts/route_survey.py run survey.jsonl results.jsonl --router ... --check
    python scripts/route_survey.py report results.jsonl              # ranks them by how many tracks have each

In December 2026 it found, on random roads: guard rails standing in the other half of a divided road, wires sagging to
2 m over a bridge, grass across a loop ramp under its own bridge, and signs 2.7 m in the air. A fault that isn't
measured here still needs looking for: trams drawn across a freeway's bridge lay as flat as its paint, and were seen in
a picture (`rails_on_bridge` finds those now).

Every fault is a list of places, worst first: `s` metres along the road, `worst` how bad (metres, or a change of grade),
`n` how many stations or things, `len` metres from the first to the last.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from mapcreator.core import kn5, validate
from mapcreator.core.scene import LocalFrame

STEP_M = 0.5  # between the stations looked at
ENDS_M = 3.0  # the road's ends, with their walls, aren't
LANE_M = 0.9  # the lines looked along besides the middle: this far in from each edge
KINK = 0.06  # the grade changes by more than this within a station
OVER_ROAD_M = 0.03  # ground this far over the road shows
EDGE_STEP_M = 0.22  # from 15 cm inside the road's edge to 35 cm outside it: more than a kerb
INSIDE_M = 0.25  # a thing is in the road this far in from its edge...
HIGH_M = (0.10, 4.3)  # ...and between these heights over it: over the paint, under a bridge or a wire
FLOATS_M = 0.30
BURIED_M = 0.05
NEAR_M = 200.0  # things further than this from the road aren't looked at
TREE_NEAR_M, TREE_OFF_M = 120.0, 0.6
# What belongs on the road, or where a closed road begins.
ON_ROAD_OK = ("1WALL_END", "CLOSURE_", "POLICE_", "1WALL_CLOSURE_", "1WALL_POLICE", "TRACKTAPE", "TRACKMOUTH")
# Built ground that isn't a physics mesh a car drives on: what stands on it isn't floating.
GROUND = re.compile(r"(FARGROUND|PATH|KERB|FOOTPATH|ISLAND|DECK|BRIDGE|TERRAIN|FORD|XING)")
# What hangs, lies flat or is meant to reach underground.
NOT_STANDING = re.compile(r"(LANES|MARK|LINE|PAINT|SKY|1WALL_END|LANDMARK_FAR|SHADOW|WATER|PARKING_LINES|1WALL_TUNNEL|"
                          r"TUNNEL|DAMP|TRACKMOUTH|1WALL_BRIDGE|POWER_WIRES|1WALL_POLICE)")


class Surfaces(validate._Cover):
    """Triangles, and the one nearest in height to a given place."""

    def near(self, xz: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The height of the surface nearest to `y` over or under each x/z point, NaN where there's none."""
        self.want = np.asarray(y, float)
        return self.top(xz)

    def _highest(self, xz, points, at, out) -> None:
        i, k = validate._spread(self.count[at])
        t = self.tri[self.members[self.start[at][i] + k]]
        a, v0, v1 = t[:, 0], (t[:, 2] - t[:, 0]), (t[:, 1] - t[:, 0])
        v2 = xz[points[i]] - a[:, [0, 2]]
        den = v0[:, 0] * v1[:, 2] - v1[:, 0] * v0[:, 2]
        good = np.abs(den) > 1e-9
        den = np.where(good, den, 1.0)
        u = (v2[:, 0] * v1[:, 2] - v1[:, 0] * v2[:, 1]) / den
        v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 2]) / den
        h = a[:, 1] + u * v0[:, 1] + v * v1[:, 1]
        inside = good & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        off = np.where(inside, np.abs(h - self.want[points[i]]), np.inf)
        order = np.lexsort((off, i))  # each point's nearest first
        first = order[np.flatnonzero(k == 0)]
        out[points] = np.where(np.isfinite(off[first]), h[first], np.nan)


class Road:
    """The road's stations, `STEP_M` apart, in the game's axes."""

    def __init__(self, root: Path):
        c, sec = np.load(root / "02_profile" / "centreline.npz"), np.load(root / "03_section" / "section.npz")
        self.frame = LocalFrame(**json.loads((root / "04_mesh" / "scene.json").read_text(encoding="utf-8"))["frame"])
        s = self.s = np.arange(c["s"][0], c["s"][-1], STEP_M)
        self.xy = np.column_stack([np.interp(s, c["s"], c["xy"][:, k]) for k in (0, 1)])
        self.z = np.interp(s, c["s"], c["z"])
        self.half = {side: np.interp(s, sec["s"], sec[f"half_{side}"]) for side in ("left", "right")}
        self.bridge = np.zeros(len(s), bool)
        if "bridge" in c:
            self.bridge = np.interp(s, c["s"], np.asarray(c["bridge"], float)) > 0.5
        d = np.gradient(self.xy, axis=0)
        d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        self.left = np.column_stack([-d[:, 1], d[:, 0]])
        self.core = (s > s[0] + ENDS_M) & (s < s[-1] - ENDS_M)
        self.at = self.ac(np.zeros(len(s)))
        self.to_left = (self.ac(np.ones(len(s))) - self.at)[:, [0, 2]]
        self.tree = cKDTree(self.at[:, [0, 2]])

    def ac(self, off: np.ndarray) -> np.ndarray:
        """The points `off` metres left of the line."""
        p = self.xy + self.left * np.asarray(off, float)[:, None]
        return np.asarray(self.frame.to_ac(p[:, 0], p[:, 1], self.z), float).reshape(-1, 3)

    def place(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each point's nearest station, how far left of the line it is, and how far inside the road's nearer edge."""
        i = self.tree.query(p[:, [0, 2]])[1]
        off = ((p - self.at[i])[:, [0, 2]] * self.to_left[i]).sum(axis=1)
        return i, off, np.minimum(self.half["left"][i] - off, self.half["right"][i] + off)

    def close(self, tri: np.ndarray, within_m: float) -> np.ndarray:
        """The triangles that come within about `within_m` of the line."""
        if not len(tri):
            return tri
        mid = tri.mean(axis=1)
        reach = np.linalg.norm(tri - mid[:, None], axis=2).max(axis=1)
        return tri[self.tree.query(mid[:, [0, 2]])[0] < within_m + reach]


def places(s: np.ndarray, v: np.ndarray, *, gap_m: float = 15.0, most: int = 6, **extra) -> list[dict]:
    """The flagged stations as places, those within `gap_m` together, worst first."""
    order = np.argsort(s, kind="stable")
    s, v = np.asarray(s, float)[order], np.asarray(v, float)[order]
    cut = np.flatnonzero(np.diff(s) > gap_m) + 1
    out = []
    for at, bad in zip(np.split(s, cut), np.split(v, cut)):
        if len(at):
            k = int(np.argmax(np.abs(bad)))
            out.append({"s": round(float(at[k]), 1), "worst": round(float(bad[k]), 3), "n": len(at),
                        "len": round(float(at[-1] - at[0]), 1), **extra})
    return sorted(out, key=lambda r: -abs(r["worst"]))[:most]


def triangles(node: dict) -> np.ndarray:
    return node["vertices"]["pos"].astype(float)[node["indices"].reshape(-1, 3)]


def _all(nodes: list[dict]) -> np.ndarray:
    return np.concatenate([triangles(n) for n in nodes]) if nodes else np.zeros((0, 3, 3))


def family(name: str) -> str:
    """A mesh's name less its numbers: every part of the guard rails is RAIL_L."""
    return re.sub(r"[_\d]*\d+[_\d]*(_MESH)?$", "", name) or name


def road_faults(road: Road, surface: Surfaces, ground: np.ndarray, beside: np.ndarray) -> dict[str, list]:
    """The road's own surface along its middle and near both edges, the ground over it, and the step at its edges.
    `ground` and `beside`: the triangles of the ground, and of the ground and every other road, near it."""
    out: dict[str, list] = defaultdict(list)
    half, core, s = road.half, road.core, road.s
    grass, all_round = Surfaces(ground), Surfaces(beside)
    for line, off in (("mid", 0 * s), ("left", np.maximum(half["left"] - LANE_M, 0.3)),
                      ("right", -np.maximum(half["right"] - LANE_M, 0.3))):
        q = road.ac(off)
        y = surface.near(q[:, [0, 2]], q[:, 1])
        hole = np.isnan(y) & core
        out["road_hole"] += places(s[hole], np.ones(hole.sum()), line=line)
        ds = np.maximum(np.hypot(*np.diff(q[:, [0, 2]], axis=0).T), 0.05)
        jump = np.abs(np.diff(np.diff(y) / ds))
        kink = core[1:-1] & (ds[1:] > 0.15) & (ds[:-1] > 0.15) & (jump > KINK)  # not the inside of a hairpin
        out["road_kink"] += places(s[1:-1][kink], jump[kink], line=line)
        over = grass.near(q[:, [0, 2]], y + 0.15) - y
        bad = core & (over > OVER_ROAD_M) & (over < 2.5)
        out["ground_over_road"] += places(s[bad], over[bad], line=line)
    for side, way in (("left", 1), ("right", -1)):
        q = road.ac(way * (half[side] - 0.15))
        inner = surface.near(q[:, [0, 2]], q[:, 1])
        q = road.ac(way * (half[side] + 0.35))
        step = all_round.near(q[:, [0, 2]], np.where(np.isnan(inner), q[:, 1], inner)) - inner
        bad = core & (np.abs(step) > EDGE_STEP_M)
        out["edge_step"] += places(s[bad], step[bad], side=side)
    return {k: sorted(v, key=lambda r: -abs(r["worst"])) for k, v in out.items() if v}


def _points_on(tri: np.ndarray, every_m: float = 1.0) -> np.ndarray:
    """The triangles' corners and middles, and points along their edges."""
    out = [tri.reshape(-1, 3), tri.mean(axis=1)]
    for i in range(3):
        a, b = tri[:, i], tri[:, (i + 1) % 3]
        parts = np.clip(np.ceil(np.linalg.norm(b - a, axis=1) / every_m).astype(int), 1, 60)
        which, k = validate._spread(parts - 1)
        f = ((k + 1) / parts[which])[:, None]
        out.append(a[which] * (1 - f) + b[which] * f)
    return np.unique(np.round(np.concatenate(out), 2), axis=0)


def things_on_road(road: Road, surface: Surfaces, nodes: list[dict]) -> dict[str, dict]:
    """What stands or hangs in the road, by the kind of thing: `worst` is how far in from the road's edge, `low` how
    high its lowest part is. And the rails that lie on one of the route's own bridges."""
    found, rails = defaultdict(list), []
    for n in nodes:
        name = n["name"]
        if validate.is_ground_mesh(name) or name.startswith(ON_ROAD_OK) or not len(n["indices"]):
            continue
        tri = road.close(triangles(n), 12.0)
        if not len(tri):
            continue
        p = _points_on(tri)
        i, _, inside = road.place(p)
        keep = (inside > INSIDE_M) & road.core[i]
        p, i, inside = p[keep], i[keep], inside[keep]
        up = p[:, 1] - surface.near(p[:, [0, 2]], road.at[i][:, 1])
        bad = (up > HIGH_M[0]) & (up < HIGH_M[1])
        if bad.any():
            found[family(name)].append((road.s[i][bad], inside[bad], up[bad]))
        flat = road.bridge[i] & (np.abs(up) <= HIGH_M[0])
        if name.startswith("RAILWAY_") and flat.any():
            rails.append((road.s[i][flat], inside[flat]))
    out: dict[str, dict] = {}
    for kind, parts in found.items():
        s, inside, up = (np.concatenate(x) for x in zip(*parts))
        rows = places(s, inside)
        for r in rows:
            r["low"] = round(float(up[np.abs(s - r["s"]) < 15].min()), 2)
        out.setdefault("on_road", {})[kind] = rows
    if rails:
        out["rails_on_bridge"] = {"RAILWAY": places(*(np.concatenate(x) for x in zip(*rails)))}
    return out


def _things(nodes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The vertices of some meshes and which thing each belongs to: the pieces whose boxes touch in plan (a post, its
    plate and its cap; a house's walls and roof)."""
    pos, label, before = [], [], 0
    for n in nodes:
        used = np.unique(n["indices"])
        piece = validate._components(n["indices"], len(n["vertices"]))
        pos.append(n["vertices"]["pos"].astype(float)[used])
        label.append(piece[used] + before)
        before += int(piece.max()) + 1
    pos, label = np.concatenate(pos), np.unique(np.concatenate(label), return_inverse=True)[1]
    count = int(label.max()) + 1
    lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(lo, label, pos)
    np.maximum.at(hi, label, pos)
    mid, half = ((lo + hi) / 2)[:, [0, 2]], ((hi - lo) / 2)[:, [0, 2]] + 0.12
    big, pairs = half.max(axis=1), []
    reach = 0.6
    todo = np.ones(count, bool)  # each piece against those no bigger than it, about, or one long wall finds everything
    while todo.any():
        now = np.flatnonzero(todo & (big <= reach))
        if len(now):
            other = np.flatnonzero(big <= reach)
            hits = cKDTree(mid[other]).query_ball_point(mid[now], reach * 2 * 2**0.5)
            i = np.repeat(now, [len(h) for h in hits])
            j = other[np.concatenate([np.asarray(h, int) for h in hits])]
            touch = (np.abs(mid[i] - mid[j]) <= half[i] + half[j]).all(axis=1)
            pairs.append(np.column_stack([i[touch], j[touch]]))
            todo[now] = False
        reach *= 3.0
    a, b = np.concatenate(pairs).T
    joined = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(count, count)), directed=False)[1]
    return pos, joined[label]


def off_the_ground(road: Road, nodes: list[dict]) -> dict[str, dict]:
    """The things that float over the ground or are wholly under it, by the kind of thing. `worst`: by how much at the
    lowest or the highest part of the thing; `of` how many of the kind there are near the road."""
    built = [n for n in nodes if len(n["indices"])]
    under = [n for n in built if validate.is_ground_mesh(n["name"]) or GROUND.match(n["name"])]
    stand = Surfaces(road.close(_all(under), NEAR_M))
    soil = Surfaces(road.close(_all([n for n in under if validate.is_ground_mesh(n["name"])
                                     and not validate.is_road_mesh(n["name"])]), NEAR_M))
    kinds: dict[str, list] = defaultdict(list)
    skip = {id(n) for n in under}
    for n in built:
        if id(n) in skip or NOT_STANDING.match(n["name"]):
            continue
        kind = (re.match(r"(1WALL_[A-Z]+|[A-Z]+)", n["name"]) or [n["name"]])[0]
        kinds["SIGNAL" if kind == "SIGN" else kind].append(n)  # a signal's pole carries signs, and the other way round
    out: dict[str, dict] = {}
    for kind, ns in kinds.items():
        pos, thing = _things(ns)
        count = int(thing.max()) + 1
        for fault, lowest, on, limit in (("floating", True, stand, FLOATS_M), ("buried", False, soil, BURIED_M)):
            y = pos[:, 1] if lowest else -pos[:, 1]
            end = np.full(count, np.inf)
            np.minimum.at(end, thing, y)
            k = np.flatnonzero(y < end[thing] + 0.06)
            ground = on.near(pos[k][:, [0, 2]], pos[k][:, 1] + (0.0 if lowest else 0.05))
            by = pos[k][:, 1] - ground if lowest else ground - pos[k][:, 1]
            off = np.full(count, np.inf)
            np.minimum.at(off, thing[k], np.where(np.isnan(by), np.inf, by))
            one = np.zeros(count, int)
            one[thing[k]] = k
            far, i = road.tree.query(pos[one][:, [0, 2]])
            bad = np.isfinite(off) & (off > limit) & (far < NEAR_M)
            if bad.any():
                out.setdefault(fault, {})[kind] = {"n": int(bad.sum()), "of": int((far < NEAR_M).sum()),
                                                   "worst": places(road.s[i[bad]], off[bad], most=5)}
    return out


def tree_faults(road: Road, folder: Path, ground: Surfaces) -> dict[str, list]:
    """Tree FX's trees that don't stand on the ground, or do stand in the road."""
    out: dict[str, list] = defaultdict(list)
    number = re.compile(r"-?\d+\.?\d*(?:e-?\d+)?")
    for path in sorted((folder / "extension").rglob("*.txt")):
        found = [number.findall(line.partition(";")[2]) for line in path.read_text(encoding="utf-8").splitlines()
                 if line.count(";") >= 3]
        p = np.array([[float(x) for x in f[:3]] for f in found if len(f) >= 3])
        if len(p) < 5:
            continue
        p = p[road.tree.query(p[:, [0, 2]])[0] < TREE_NEAR_M]
        i, _, inside = road.place(p)
        up = p[:, 1] - ground.near(p[:, [0, 2]], p[:, 1])
        bad = np.abs(up) > TREE_OFF_M
        out["tree_off_ground"] += places(road.s[i[bad]], up[bad])
        bad = (inside > -0.3) & road.core[i] & (np.abs(p[:, 1] - road.at[i][:, 1]) < 3)
        out["tree_in_road"] += places(road.s[i[bad]], inside[bad])
    return {k: v for k, v in out.items() if v}


def check(root: Path) -> dict:
    """Every fault found in the track in the work folder `root`: {fault: places, or {kind of thing: places}}."""
    folder = next(p.parent for p in (root / "05_track").glob("*/extension") if p.is_dir())
    models = sorted(folder.glob("models_*.ini"))
    files = [f"{folder.name}.kn5"]
    if models:
        files = re.findall(r"^FILE=(.+?)\s*$", models[0].read_text(encoding="ascii"), re.M)
    data = [kn5.read(folder / f) for f in files]
    nodes = [n for d in data for n in d["nodes"] if n["class"] == 2]
    out: dict = {}
    missing = sorted({f"{f}: {m['name']}: {tex}" for f, d in zip(files, data) for m in d["materials"]
                      for tex in m["textures"].values() if not d["textures"].get(tex)})
    if missing:
        out["texture_missing"] = missing[:10]
    road = Road(root)
    main = _all([n for n in nodes if validate.is_mainline_road(n["name"])])
    ground = _all([n for n in nodes if validate.is_ground_mesh(n["name"]) and not validate.is_road_mesh(n["name"])])
    other = _all([n for n in nodes if validate.is_road_mesh(n["name"]) and not validate.is_mainline_road(n["name"])])
    surface = Surfaces(main)
    near = road.close(ground, 60.0)
    out |= road_faults(road, surface, near, np.concatenate([near, road.close(other, 60.0), main]))
    out |= things_on_road(road, surface, nodes)
    out |= off_the_ground(road, nodes)
    soil = np.concatenate([road.close(ground, NEAR_M), road.close(other, NEAR_M), main])
    out |= tree_faults(road, folder, Surfaces(soil))
    return out


def ranked(checked: dict[str, dict]) -> list[tuple[str, list[tuple[str, float, float]]]]:
    """Each fault with the tracks that have it, the commonest first: (fault, [(track, how bad, where), ...])."""
    rows: dict[str, list] = defaultdict(list)
    for track, faults in checked.items():
        for fault, found in faults.items():
            for kind, at in (found.items() if isinstance(found, dict) else [("", found)]):
                worst = (at["worst"] if isinstance(at, dict) else at)[0]
                where = (worst["worst"], worst["s"]) if isinstance(worst, dict) else (0.0, 0.0)
                rows[f"{fault}: {kind}" if kind else fault].append((track, *where))
    worst_first = [(fault, sorted(tracks, key=lambda r: -abs(r[1]))) for fault, tracks in rows.items()]
    return sorted(worst_first, key=lambda kv: (-len(kv[1]), kv[0]))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(json.dumps(check(Path(sys.argv[1])), indent=1))
