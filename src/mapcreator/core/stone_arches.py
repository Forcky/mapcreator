"""Old masonry arch bridges: which of the route's own bridges are one, where their arches stand, and their shape.

`core.bridges` plans and builds the route's own bridges in one generic style, a concrete beam deck. A bridge known to
be a masonry arch bridge is drawn as one instead: solid stone parapets under a coping, a string course, spandrel walls
over a row of arches, and piers with pointed cutwaters. Its open span, kerbs, colliders and the ground under it are
`core.bridges`' own, so nothing a car touches differs from any other bridge.

**Which bridges** (`styles`). Never a guess from a bridge's age or place:
- one in the published list (`providers.masonry_bridges`), matched by where it stands: its number of arches, their
  spans and shape and its stone are as published;
- else one whose OSM way says it's an arch (`bridge:structure` = `arch` or `humpback`) **and** of masonry
  (`bridge:material`, else `material`: MATERIALS). An arch alone isn't enough, since most are concrete or steel. OSM
  has no tag for the arches' spans, so theirs are an estimate: equal arches of about TYPICAL_SPAN_M.

**What's estimated** on both, as no source gives it: the piers' thickness (PIER_SHARE of the arches beside them, the
common proportion before Perronet's in Transport for NSW's "Bridge types in NSW: historical overviews, masonry", 2006), the arch
ring's and the fill's depth, the parapet's height, the cutwaters' size and, but for arches published as semicircular,
the rise. The road's width stays its mapped one.

**The arches** (`arches`) stand symmetrically about the middle of the gap under the bridge. Published spans keep their
real size where the mapped bridge is long enough to hold them, and shrink together where it isn't. An arch's crown is
its ring's depth and FILL_M below the kerb. A semicircle that reaches the ground before it springs is simply buried
in the bank, as the end arches of a real one are.

**The meshes** (`build`) follow the bridge's own edges, so they bend with it. Three materials for each stone: its
faces (coursed blocks, or brick), its dressed stone (the rings, string course, copings and end posts) and its
undersides, darker because nothing lights them from below. All textures are our own (`textures.masonry`).
"""

from __future__ import annotations

import math

import numpy as np

from mapcreator.core import decks

ARCHES = frozenset({"arch", "humpback"})  # `bridge:structure` values that are arches
MATERIAL_TAGS = ("bridge:material", "material")
# OSM's material values that are masonry, and the stone each is drawn in. Plain `stone` is drawn as sandstone.
MATERIALS = {"sandstone": "sandstone", "stone": "sandstone", "masonry": "sandstone", "limestone": "sandstone",
             "bluestone": "bluestone", "basalt": "bluestone", "granite": "bluestone", "brick": "brick",
             "bricks": "brick"}
STONES = ("sandstone", "bluestone", "brick")

TYPICAL_SPAN_M = 8.0  # an arch of unknown span: near those of Richmond's, Ross's and Campbell Town's (7.6 to 8.8 m)
PIER_SHARE = 0.2  # a pier's thickness, of the mean of the spans beside it
MIN_SCALE = 0.6  # published spans that would shrink to less than this don't belong to the bridge as mapped
END_M = 0.3  # solid masonry from each abutment to the first arch, at least
RING_M = (0.3, 0.02)  # an arch ring's depth: this and this much a metre of span (0.46 m over an 8 m arch)
FILL_M = 0.5  # the string course, fill and road between a ring's crown and the kerb
SPRING_ABOVE_M = 0.3  # an arch of unknown rise springs this far above the ground, up to a semicircle
MIN_RISE = 0.15  # and never flatter than this share of its span
SEGMENTS = 20  # straight pieces round an arch
SHIFTS_M = (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 3.0, -3.0)  # tried to keep a pier off what runs under
PROUD_M = 0.04  # the rings stand this far out from the wall
COURSE = (0.06, -0.16, 0.0)  # the string course: how far out it stands, its bottom and top about the kerb
PARAPET_H = 1.0  # the parapet with its coping, as high as its collider
COPING = (0.12, 0.05)  # the coping's depth, and its overhang on the outside (none on the road's side)
POST = (0.3, 1.25, 12)  # the round post ending each parapet: radius, height, sides
CUTWATER = 1.0  # a cutwater's nose stands out this share of half its pier's thickness times two: a right angle
BURY_M = 0.5  # walls run on this far below the lowest ground at their foot
WALL_STEP_M = 1.0  # the ground is read this often along a wall
TILE_M = 4.0  # the faces' texture repeats every this many metres
DRESSED_M = 1.6  # the dressed stone's: four blocks

FACE, DRESSED, UNDER = "", "_dressed", "_under"
KN5 = {FACE: {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.02, "ksSpecularEXP": 8.0},
       DRESSED: {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.02, "ksSpecularEXP": 8.0},
       UNDER: {"ksAmbient": 0.24, "ksDiffuse": 0.32, "ksSpecular": 0.01, "ksSpecularEXP": 8.0}}
# Material name: (texture, KN5 values).
MATERIAL_TABLE = {f"bridge_{stone}{part}": (f"{stone}_dressed" if part == DRESSED else f"{stone}_wall", KN5[part])
                  for stone in STONES for part in KN5}


# -- which bridges -----------------------------------------------------------------------------------------------------

def from_tags(tags: dict) -> dict | None:
    """The style of a bridge whose OSM tags say it's a masonry arch, else None."""
    if str(tags.get("bridge:structure") or "").strip().lower() not in ARCHES:
        return None
    for key in MATERIAL_TAGS:
        if tags.get(key):
            stone = MATERIALS.get(str(tags[key]).strip().lower())
            return None if stone is None else {"stone": stone, "spans_m": None, "semicircular": False,
                                               "by": "osm", "source": f"OSM bridge:structure and {key}"}
    return None


def styles(c, runs: list[dict], rows: list[tuple[int, int]], listed=()) -> dict[int, dict]:
    """The masonry bridges among the route's own (`rows`: each one's first and last station), by first station.
    `runs` are the route's (`runs.json`), for their tags. `listed` are the published bridges near the route
    (`providers.masonry_bridges.near`): dicts with `xy`, `within_m`, `stone`, `spans_m`, `semicircular`, `source` and
    `heading` (radians) where only one carriageway is the old bridge."""
    xy, run = np.asarray(c["xy"], float), np.asarray(c["run"], int)
    out = {}
    for i0, i1 in rows:
        best = None
        for b in listed:
            d = float(np.hypot(*(xy[i0:i1 + 1] - np.asarray(b["xy"], float)).T).min())
            if d > b["within_m"] or (best is not None and d >= best[0]):
                continue
            if b.get("heading") is not None and math.cos(float(c["heading"][(i0 + i1) // 2]) - b["heading"]) < 0.5:
                continue
            best = d, b
        if best is not None:
            b = best[1]
            out[i0] = {"stone": b["stone"], "spans_m": list(b["spans_m"]), "semicircular": bool(b["semicircular"]),
                       "by": "published", "name": b["name"], "source": b["source"]}
            continue
        # Every way the bridge is mapped in says so, or it isn't one: an old bridge may be widened or carried on.
        found = [from_tags(runs[k].get("tags") or {}) for k in np.unique(run[i0:i1 + 1])]
        if all(found) and len({f["stone"] for f in found}) == 1:
            out[i0] = found[0]
    return out


# -- where the arches stand --------------------------------------------------------------------------------------------

def total(spans) -> float:
    """The length of a row of arches with the piers between them."""
    return float(sum(spans) + sum(_piers(spans)))


def _piers(spans) -> list[float]:
    return [PIER_SHARE * (a + b) / 2 for a, b in zip(spans, spans[1:])]


def equal_spans(length: float) -> list[float]:
    """Equal arches of about TYPICAL_SPAN_M filling `length`, piers included."""
    n = max(int(round((length / TYPICAL_SPAN_M + PIER_SHARE) / (1 + PIER_SHARE))), 1)
    return [length / (n + (n - 1) * PIER_SHARE)] * n


def _crown(span: float) -> float:
    return RING_M[0] + RING_M[1] * span + FILL_M


def _place(spans, start: float) -> list[tuple[float, float]]:
    out, at = [], start
    for span, pier in zip(spans, [*_piers(spans), 0.0]):
        out.append((at, at + span))
        at += span + pier
    return out


def arches(style: dict, s: np.ndarray, gap: np.ndarray, a: int, b: int, keep_out=()) -> list[dict] | None:
    """The arches of a bridge open from station `a` to `b`: `from_m`, `to_m` along the route and `rise_m`. `gap` is
    the depth to the ground at each station. A pier that would stand in a `keep_out` stretch (a road, railway or path
    under the bridge) moves with the whole row, or, with the spans unknown, their number changes; None where nothing
    keeps clear. Published arches stand where they stand."""
    s, gap = np.asarray(s, float), np.asarray(gap, float)
    lo, hi = float(s[a]) + END_M, float(s[b]) - END_M
    if hi - lo < 1.0:
        return None

    def clear(placed):
        feet = [(p[1], q[0]) for p, q in zip(placed, placed[1:])]
        return not any(f0 < k1 and f1 > k0 for f0, f1 in feet for k0, k1 in keep_out)

    options = []
    published = style["spans_m"]
    if published:
        scale = min(1.0, (hi - lo) / total(published))
        if scale < MIN_SCALE:
            published = None
        else:
            spans = [v * scale for v in published]
            start = lo + (hi - lo - total(spans)) / 2
            options = [_place(spans, start + d) for d in SHIFTS_M
                       if start + d >= lo - 1e-6 and start + d + total(spans) <= hi + 1e-6]
    if not published:
        first = len(equal_spans(hi - lo))
        for n in (first, first + 1, first - 1, first + 2, first - 2):
            if n >= 1 and (n == first or 0.5 <= (hi - lo) / n / TYPICAL_SPAN_M <= 2.0):
                options.append(_place([(hi - lo) / (n + (n - 1) * PIER_SHARE)] * n, lo))
    placed = next((p for p in options if clear(p)), options[0] if published else None)
    if placed is None:
        return None
    out = []
    for p, q in placed:
        span = q - p
        rise = span / 2
        if not (published and style["semicircular"]):
            g = gap[(s >= p) & (s <= q)]
            deep = float(np.max(g[np.isfinite(g)], initial=0.0)) if len(g) else 0.0
            if len(g) and np.isfinite(g).all():
                rise = float(np.clip(deep - _crown(span) - SPRING_ABOVE_M, MIN_RISE * span, span / 2))
        out.append({"from_m": round(p, 2), "to_m": round(q, 2), "rise_m": round(rise, 2)})
    return out


# -- the shape ---------------------------------------------------------------------------------------------------------

def _curve(arch: dict) -> tuple[np.ndarray, np.ndarray, float, float]:
    """An arch's underside: (stations, depth below the crown's underside), its circle's radius, and half its angle."""
    half, rise = (arch["to_m"] - arch["from_m"]) / 2, arch["rise_m"]
    radius = (half * half + rise * rise) / (2 * rise)
    most = math.asin(min(half / radius, 1.0))
    t = np.linspace(-most, most, SEGMENTS + 1)
    return (arch["from_m"] + arch["to_m"]) / 2 + radius * np.sin(t), radius * (1 - np.cos(t)), radius, most


def _strip(a: np.ndarray, b: np.ndarray, normal: np.ndarray, u: np.ndarray, va, vb, tile: float) -> decks.Piece:
    """A strip between two lines of points (n, 3), facing `normal` (n, 3), its texture at (u, va) and (u, vb) metres."""
    n = len(a)
    pos = np.empty((2 * n, 3))
    pos[0::2], pos[1::2] = a, b
    nrm = np.repeat(np.asarray(normal, float), 2, axis=0)
    uv = np.column_stack([np.repeat(u, 2), np.column_stack([np.broadcast_to(va, n), np.broadcast_to(vb, n)]).ravel()])
    i = np.arange(n - 1) * 2
    tri = np.concatenate([np.column_stack([i, i + 2, i + 1]), np.column_stack([i + 1, i + 2, i + 3])])
    return _facing(pos, nrm, uv / tile, tri)


def _facing(pos, nrm, uv, tri) -> decks.Piece:
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    keep = np.linalg.norm(cross, axis=1) > 1e-9  # a strip's point where its two lines meet
    tri, cross = tri[keep], cross[keep]
    flip = (cross * nrm[tri].mean(axis=1)).sum(axis=1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return decks.Piece(np.asarray(pos, float), np.asarray(nrm, float), np.asarray(uv, float), tri.astype(np.int64))


class _Edges:
    """The bridge's two outer faces along the open span, between its rows: points, heights and outward normals."""

    def __init__(self, s, left, right, top):
        self.s = np.asarray(s, float)
        self.line = {"L": np.asarray(left, float), "R": np.asarray(right, float)}
        self.h = {"L": np.asarray(top, float)[:, 0], "R": np.asarray(top, float)[:, 1]}
        self.out = {}
        for side, sign in (("L", 1.0), ("R", -1.0)):
            t, _ = decks.frames(self.line[side])
            self.out[side] = np.column_stack([-t[:, 1], t[:, 0]]) * sign

    def _at(self, values, u):
        return np.column_stack([np.interp(u, self.s, values[:, k]) for k in range(2)])

    def xy(self, side, u, proud=0.0):
        return self._at(self.line[side], u) + self.normal(side, u)[:, :2] * proud

    def normal(self, side, u):
        n = self._at(self.out[side], u)
        n /= np.maximum(np.hypot(*n.T), 1e-9)[:, None]
        return np.column_stack([n, np.zeros(len(n))])

    def top(self, side, u):
        return np.interp(u, self.s, self.h[side])

    def low(self, u):
        """The kerb's lower side: the arches are level across the bridge, under a road that may lean."""
        return np.minimum(self.top("L", u), self.top("R", u))


def build(arch_list: list[dict], s, left, right, top, ground) -> dict[str, list[decks.Piece]]:
    """The masonry under a bridge's open span, by part (FACE, DRESSED, UNDER): spandrel walls, arch rings, the arches'
    undersides, and the piers and abutments with their cutwaters. `left` and `right` are the outer faces' points at
    each station `s`, `top` the kerb's height there on each side, `ground` the ground's sampler."""
    e = _Edges(s, left, right, top)
    out: dict[str, list[decks.Piece]] = {FACE: [], DRESSED: [], UNDER: []}
    ends = [float(e.s[0]), *[v for a in arch_list for v in (a["from_m"], a["to_m"])], float(e.s[-1])]
    solids = list(zip(ends[0::2], ends[1::2]))  # the abutments and the piers between the arches

    def foot(u0, u1, beyond=0.0):
        u = np.linspace(u0, u1, max(int(math.ceil((u1 - u0) / WALL_STEP_M)), 1) + 1)
        pts = np.vstack([e.xy("L", u, beyond), e.xy("R", u, beyond), (e.xy("L", u) + e.xy("R", u)) / 2])
        g = np.asarray(ground(pts[:, 0], pts[:, 1]), float)
        return (float(np.nanmin(g)) if np.isfinite(g).any() else float(e.low(u).min()) - 5.0) - BURY_M

    springs = []  # each arch's springing height
    for arch in arch_list:
        u, drop, radius, most = _curve(arch)
        span = arch["to_m"] - arch["from_m"]
        ring = RING_M[0] + RING_M[1] * span
        crown = float(e.low(u).min()) - _crown(span)  # level: a road on a grade has more over one side
        z = crown - drop
        springs.append(float(z[0]))
        t = np.linspace(-most, most, SEGMENTS + 1)
        around = radius * t
        for side in "LR":
            n = e.normal(side, u)
            hi = e.top(side, u)
            p = e.xy(side, u)
            out[FACE].append(_strip(np.column_stack([p, hi]), np.column_stack([p, z]), n, u, hi, z, TILE_M))
            # The ring, a little proud of the wall, its blocks square to the arch.
            mid = (arch["from_m"] + arch["to_m"]) / 2
            u_out = np.clip(mid + (radius + ring) * np.sin(t), e.s[0], e.s[-1])
            z_out = crown - radius + (radius + ring) * np.cos(t)
            inner = np.column_stack([e.xy(side, u, PROUD_M), z])
            outer = np.column_stack([e.xy(side, u_out, PROUD_M), z_out])
            out[DRESSED].append(_strip(outer, inner, n, around, 0.0, ring, DRESSED_M))
        lp = np.column_stack([e.xy("L", u, PROUD_M), z])
        rp = np.column_stack([e.xy("R", u, PROUD_M), z])
        along = e.xy("L", u) + e.xy("R", u)
        along = decks._unit(np.gradient(along, axis=0))
        down = np.column_stack([-along * np.sin(t)[:, None], -np.cos(t)])
        out[UNDER].append(_strip(lp, rp, down, around, 0.0, np.hypot(*(lp - rp)[:, :2].T), TILE_M))
    for k, (u0, u1) in enumerate(solids):
        pier = 0 < k < len(solids) - 1
        half = (u1 - u0) / 2
        nose = 2 * half * CUTWATER / 2 if pier else 0.0
        base = foot(u0, u1, nose)
        sides = ([springs[k - 1]] if k else []) + ([springs[k]] if k < len(springs) else [])
        if u1 - u0 > 1e-6:
            u = np.unique(np.concatenate([[u0, u1], e.s[(e.s > u0) & (e.s < u1)]]))
            for side in "LR":
                p, hi = e.xy(side, u), e.top(side, u)
                out[FACE].append(_strip(np.column_stack([p, hi]), np.column_stack([p, np.full(len(u), base)]),
                                        e.normal(side, u), u, hi, base, TILE_M))
        # The faces the arches spring from, down to the ground.
        for at, spring, sign in (([(u0, springs[k - 1], -1.0)] if k else [])
                                 + ([(u1, springs[k], 1.0)] if k < len(springs) else [])):
            if spring <= base:
                continue
            u = np.array([at])
            q = np.vstack([e.xy("L", u, PROUD_M), e.xy("R", u, PROUD_M)])
            d = q[1] - q[0]
            n = np.array([-d[1], d[0], 0.0]) / max(float(np.hypot(*d)), 1e-9) * sign  # left to right, turned forward
            w = np.array([0.0, float(np.hypot(*d))])
            out[FACE].append(_strip(np.column_stack([q, [spring] * 2]), np.column_stack([q, [base] * 2]),
                                    np.tile(n, (2, 1)), w, spring, base, TILE_M))
        if pier and min(sides) - BURY_M > base:
            for side in "LR":
                out[FACE] += _cutwater(e, side, u0, u1, nose, base, min(sides), 2 * half)
    return out


def _cutwater(e: _Edges, side: str, u0: float, u1: float, nose: float, base: float, spring: float,
              cap: float) -> list[decks.Piece]:
    """A pier's pointed end: two upright faces meeting at its nose, and a sloping cap back to the wall."""
    u = np.array([u0, u1])
    a, b = e.xy(side, u)
    n = e.normal(side, np.array([(u0 + u1) / 2]))[0]
    tip = (a + b) / 2 + n[:2] * nose
    peak = np.array([*((a + b) / 2), spring + cap])
    out = []
    for p, q, back in ((a, tip, b), (tip, b, a)):
        d = q - p
        length = float(np.hypot(*d))
        face = np.array([d[1], -d[0], 0.0]) / max(length, 1e-9)
        if float(face[:2] @ (back - p)) > 0:
            face = -face
        line = np.vstack([p, q])
        out.append(_strip(np.column_stack([line, [spring] * 2]), np.column_stack([line, [base] * 2]),
                          np.tile(face, (2, 1)), np.array([0.0, length]), spring, base, TILE_M))
        pos = np.array([[*p, spring], [*q, spring], peak])
        up = np.cross(pos[1] - pos[0], pos[2] - pos[0])
        up *= (1.0 if up[2] > 0 else -1.0) / max(float(np.linalg.norm(up)), 1e-9)
        uv = np.array([[0.0, spring], [length, spring], [length / 2, spring + cap]]) / TILE_M
        out.append(_facing(pos, np.tile(up, (3, 1)), uv, np.array([[0, 1, 2]])))
    return out


def parapet(base: np.ndarray, hb: np.ndarray, sign: float, width: float) -> dict[str, list[decks.Piece]]:
    """A stone parapet along the kerb's outer edge `base` (n, 2) at heights `hb`, standing `width` thick to the left
    (`sign` 1) or right (-1) of it: the wall, its coping and the string course under it, and a round post at each
    end. Its road face is upright and flush with the collider's, to the top of the coping."""
    coping, over = COPING
    proud, lo, hi = COURSE

    def band(inside, outside, z0, z1):
        return [(sign * inside, z0), (sign * outside, z0), (sign * outside, z1), (sign * inside, z1)]

    face = [decks.sweep(base, hb, band(0.0, width, 0.0, PARAPET_H - coping), uv_m=TILE_M)]
    dressed = [decks.sweep(base, hb, band(0.0, width + over, PARAPET_H - coping, PARAPET_H), uv_m=DRESSED_M),
               decks.sweep(base, hb, band(width - 0.02, width + proud, lo, hi), uv_m=DRESSED_M)]
    radius, height, sides = POST
    _, left = decks.frames(base)
    for i in (0, -1):
        centre = base[i] + decks._unit(left[i]) * sign * radius
        dressed.append(_post(centre, radius, float(hb[i]) - 0.3, float(hb[i]) + height, sides))
    return {FACE: face, DRESSED: dressed}


def _post(centre: np.ndarray, radius: float, z0: float, z1: float, sides: int) -> decks.Piece:
    """A round post of dressed stone, its joints level all round it (one drum on another), shaded round. The dressed
    stone's joints run up its texture, so it lies on its side here."""
    piece = decks.prism(centre, radius, z0, z1, sides)
    wall = slice(0, 4 * sides)  # the prism's sides, four corners each, before its caps
    normals, uvs = piece.nrm.copy(), piece.uv / (DRESSED_M / decks.UV_M)
    out = piece.pos[wall, :2] - centre
    normals[wall, :2] = out / np.linalg.norm(out, axis=1, keepdims=True)
    around = np.repeat(np.arange(sides), 4) + np.tile([0, 1, 1, 0], sides)
    # A joint at the top, so the top drum is a whole one.
    uvs[wall] = np.column_stack([z1 - piece.pos[wall, 2], around * 2 * np.pi * radius / sides]) / DRESSED_M
    return decks.Piece(piece.pos, normals, uvs, piece.tri)
