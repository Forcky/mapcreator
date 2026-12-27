"""Timber bridges: a style for the route's own bridges (`core.bridges`) that a road authority's register says are
timber.

**Which bridges:** those where the record nearest the route's bridge is a timber one, within MATCH_M of it and about as
long (`styles`). The nearest one decides whatever it's built of, so a concrete bridge beside an old timber one stays
concrete.

**What it looks like.** Queensland's Timber Bridge Maintenance Manual (Department of Transport and Main Roads, parts 1
and 2, read 26 Dec 2026) gives the common form: round hardwood logs along the road (girder logs 9 m long and up to 480 mm
through; four under a 3.7 m deck, five under 5.5 m, six under 6.1 m), hardwood planks across them (228 x 127 mm in the
stronger class), a kerb of 200 x 200 mm hardwood painted white on bridges up to 8 m wide, and "double timber rails on
timber posts" bolted to the kerb and girder.

**What's estimated:** where the piers stand (a girder log's length apart), the number, size and rake of their piles, the
headstocks, corbels and bracing, the rails' size, height and white paint, and the abutments' sheeting. No register gives
them. The bare planks show beside the road at each edge; the road itself keeps its own surface, since most such decks
are sealed.

Everything stays inside the generic deck's envelope (`bridges.DECK_DEPTH_M` below the kerb), but for the headstocks and
piles, so the ground, the abutments and the validator's checks are the generic bridge's.
"""

from __future__ import annotations

import math

import numpy as np

from mapcreator.core import decks

MATCH_M = 30.0  # a record this near a bridge of the route is that bridge's
LENGTH_SLACK = (15.0, 0.5)  # and its length is within this many metres, or this share, of the bridge's as mapped

# From the manual (see above).
SPAN_M = 9.0  # a girder log's length: about one pier every this many metres
GIRDER_R = 0.21  # a girder's radius: 420 mm through, between the manual's 254 and 480 mm
GIRDER_EVERY_M = 1.25  # across the deck: the manual's four to six under 3.7 to 6.1 m
PLANK_M = 0.127  # the planks' depth
KERB = (0.2, 0.2)  # the kerb: wide, high

# Estimates.
PIER_GAP_M = 1.5  # piers wherever the deck is open and this far above the ground
CORBEL = (1.1, 0.19)  # a corbel under each girder over a pier: how far each side of it, and its radius
HEADSTOCK = (0.32, 0.36)  # two timbers, one each side of the piles: thick, deep
PILE_R = 0.21
PILE_EVERY_M = 2.2  # piles across a pier, three at least
RAKE = 0.1  # the outer piles lean out this much a metre
BRACE = (0.075, 0.2, 2.6)  # the crossed braces: thick, wide, and on piers at least this tall
BURY_M = 0.5
POST = (0.15, 2.4)  # the rails' posts: square, and this far apart at most
RAILS = ((0.42, 0.57), (0.83, 0.98))  # each rail's bottom and top above the kerb strip: the collider's top is 1.0
RAIL_T = 0.075
RAIL_U = KERB[0] + RAIL_T / 2  # the rails' middle, this far out from the kerb strip's edge, on the posts' road side
POST_U = KERB[0] + RAIL_T + POST[0] / 2
SIDES = 8

DECK, LOG, WHITE, SHADE = "bridge_timber_deck", "bridge_timber_log", "bridge_timber_white", "bridge_timber_under"
_KN5 = {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.02, "ksSpecularEXP": 8.0}
# Material name: (texture, KN5 values). The planks' underside is darker, as a stone arch's is.
MATERIAL_TABLE = {
    DECK: ("timber_planks", _KN5), LOG: ("timber_log", _KN5), WHITE: ("timber_white", _KN5),
    SHADE: ("timber_planks", {"ksAmbient": 0.24, "ksDiffuse": 0.32, "ksSpecular": 0.01, "ksSpecularEXP": 8.0})}
# Its meshes' names, after `BRIDGE_<k>`.
MESH = {DECK: "_DECK", LOG: "", WHITE: "_WHITE", SHADE: "_U"}


def styles(c, rows: list[tuple[int, int]], records) -> dict[int, dict]:
    """The timber bridges among the route's own (`rows`: each one's first and last station), by first station.
    `records` are the register's bridges near the route: dicts with `xy`, `timber` (bool), `length_m` (or None),
    `name` and `source`."""
    if not records:
        return {}
    xy, s = np.asarray(c["xy"], float), np.asarray(c["s"], float)
    at = np.array([r["xy"] for r in records], float)
    out = {}
    for i0, i1 in rows:
        d = np.hypot(*(xy[i0:i1 + 1, None] - at[None]).transpose(2, 0, 1)).min(axis=0)
        k = int(np.argmin(d))
        r, length = records[k], float(s[i1] - s[i0])
        if d[k] > MATCH_M or not r["timber"]:
            continue
        slack = max(LENGTH_SLACK[0], LENGTH_SLACK[1] * length)
        if r.get("length_m") is not None and abs(r["length_m"] - length) > slack:
            continue
        out[i0] = {"name": r.get("name"), "source": r["source"]}
    return out


def _log(a: np.ndarray, b: np.ndarray, radius: float, *, caps: bool = True) -> decks.Piece:
    """A round log between two points (easting, northing, height), its grain along it. The shape has no smooth
    shading: it's seen from the bank."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    along = b - a
    length = float(np.linalg.norm(along))
    along = along / max(length, 1e-9)
    side = np.cross(along, [0.0, 0.0, 1.0] if abs(along[2]) < 0.9 else [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    up = np.cross(side, along)
    th = np.arange(SIDES) * 2 * math.pi / SIDES
    out = np.cos(th)[:, None] * side + np.sin(th)[:, None] * up
    ring = np.vstack([a + radius * out, b + radius * out])
    round_ = 2 * math.pi * radius * np.arange(SIDES + 1) / SIDES
    # The seam's points twice, so the grain doesn't run back round the log.
    j = np.append(np.arange(SIDES), 0)
    pos = np.vstack([ring[j], ring[j + SIDES]])
    nrm = np.vstack([out[j], out[j]])
    uv = np.column_stack([np.repeat([0.0, length], SIDES + 1), np.tile(round_, 2)]) / decks.UV_M
    i, m = np.arange(SIDES), SIDES + 1
    tri = np.concatenate([np.column_stack([i, i + 1, m + i + 1]), np.column_stack([i, m + i + 1, m + i])])
    if caps:
        fan = np.column_stack([np.zeros(SIDES - 2, int), np.arange(1, SIDES - 1), np.arange(2, SIDES)])
        for end, n in ((ring[:SIDES], -along), (ring[SIDES:], along)):
            tri = np.concatenate([tri, fan + len(pos)])
            pos, nrm = np.vstack([pos, end]), np.vstack([nrm, np.tile(n, (SIDES, 1))])
            uv = np.vstack([uv, np.column_stack([np.cos(th), np.sin(th)]) * radius / decks.UV_M])
    return oriented(pos, nrm, uv, tri)


def oriented(pos, nrm, uv, tri) -> decks.Piece:
    """A piece with each triangle wound to face the way its vertices' normals point."""
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    flip = (np.cross(p1 - p0, p2 - p0) * nrm[tri].mean(axis=1)).sum(axis=1) < 0
    tri = np.array(tri, np.int64)
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return decks.Piece(pos, nrm, uv, tri)


def parapet(base: np.ndarray, hb: np.ndarray, sign: float) -> dict[str, list[decks.Piece]]:
    """One run of kerb, posts and rails outside the plan line `base` (k, 2), the kerb strip's outer edge at height
    `hb`; `sign` is 1 on the road's left."""
    def bar(u0, u1, v0, v1):
        return decks.sweep(base, hb, [(sign * u, v) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))])

    white = [bar(0.0, KERB[0], 0.0, KERB[1])]
    white += [bar(RAIL_U - RAIL_T / 2, RAIL_U + RAIL_T / 2, *r) for r in RAILS]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(base, axis=0).T))])
    line, (t, _) = decks.offset(base, sign * POST_U), decks.frames(base)
    inset = min(POST[0], s[-1] / 4)
    for at in np.linspace(inset, s[-1] - inset, max(int(math.ceil(s[-1] / POST[1])), 1) + 1):
        xy, d = (np.array([np.interp(at, s, a[:, 0]), np.interp(at, s, a[:, 1])]) for a in (line, t))
        h = float(np.interp(at, s, hb))
        white.append(decks.box(xy, d, POST[0], POST[0], h - 2 * PLANK_M, h + RAILS[-1][1] + 0.05))
    return {WHITE: white}


def build(s: np.ndarray, left: np.ndarray, right: np.ndarray, top: np.ndarray, piers_m: list[float], ground
          ) -> dict[str, list[decks.Piece]]:
    """The open span under its deck. Per row: `s`, the deck's edges `left` and `right` (k, 2) and their heights `top`
    (k, 2). `piers_m`: the piers' stations. `ground` stands their piles."""
    out = {DECK: [], LOG: [], WHITE: [], SHADE: []}
    # The planks: their ends along each side, and their underside.
    low = top - PLANK_M
    for k, (edge, sign) in enumerate(((left, 1.0), (right, -1.0))):
        _, off = decks.frames(edge)
        n = np.column_stack([decks._unit(off) * sign, np.zeros(len(s))])
        out[DECK].append(_strip(np.column_stack([edge, top[:, k]]), np.column_stack([edge, low[:, k]]), n, s))
    out[SHADE].append(_strip(np.column_stack([left, low[:, 0]]), np.column_stack([right, low[:, 1]]),
                             np.tile([0.0, 0.0, -1.0], (len(s), 1)), s))

    def at(m: float, share: float, below: float) -> np.ndarray:
        """The point `below` the planks at station `m`, `share` of the way across from the left."""
        p = [np.interp(m, s, a) for a in (*left.T, low[:, 0], *right.T, low[:, 1])]
        return np.array([p[i] * (1 - share) + p[i + 3] * share for i in range(3)]) - [0.0, 0.0, below]

    width = float(np.median(np.hypot(*(left - right).T)))
    n = max(int(round((width - 0.8) / GIRDER_EVERY_M)) + 1, 3)
    shares = 0.4 / width + np.arange(n) / (n - 1) * (1 - 0.8 / width)
    ends = [float(s[0]), *piers_m, float(s[-1])]
    for a, b in zip(ends, ends[1:]):
        # A log is straight and the deck may curve: it hangs from the lowest of the planks over it.
        sag = max(float(np.max(np.interp(q, (a, b), (at(a, 0.5, 0)[2], at(b, 0.5, 0)[2])) - at(q, 0.5, 0)[2]))
                  for q in np.linspace(a, b, 5))
        for share in shares:
            out[LOG].append(_log(at(a, share, GIRDER_R + max(sag, 0.0)), at(b, share, GIRDER_R + max(sag, 0.0)),
                                 GIRDER_R, caps=False))
    for m in piers_m:
        out[LOG] += _pier(at, m, shares, width, ground)
    return out


def _strip(a: np.ndarray, b: np.ndarray, nrm: np.ndarray, s: np.ndarray) -> decks.Piece:
    """A strip along the bridge between two lines of points, its texture along by `s`."""
    k = len(s)
    wide = np.linalg.norm(b - a, axis=1)
    uv = np.column_stack([np.concatenate([s, s]), np.concatenate([np.zeros(k), wide])]) / decks.UV_M
    i = np.arange(k - 1)
    tri = np.concatenate([np.column_stack([i, i + 1, k + i + 1]), np.column_stack([i, k + i + 1, k + i])])
    return oriented(np.vstack([a, b]), np.vstack([nrm, nrm]), uv, tri)


def _pier(at, m: float, shares: np.ndarray, width: float, ground) -> list[decks.Piece]:
    """A pier: a corbel under each girder, a pair of headstocks across, round piles, the outer ones raked, and crossed
    braces on a tall one."""
    reach, rc = CORBEL
    under = 2 * GIRDER_R
    out = [_log(at(m - reach, q, under + rc), at(m + reach, q, under + rc), rc) for q in shares]
    drop = under + 2 * rc
    a, b = at(m, 0.0, drop), at(m, 1.0, drop)
    across = decks._unit(b[:2] - a[:2])
    along = np.array([-across[1], across[0]])
    thick, deep = HEADSTOCK
    head = float(min(a[2], b[2]))
    mid = (a[:2] + b[:2]) / 2
    for side in (1.0, -1.0):
        out.append(decks.box(mid + side * along * (PILE_R + thick / 2 - 0.08), across, width - 0.3, thick,
                             head - deep, head))
    n = max(int(round((width - 1.6) / PILE_EVERY_M)) + 1, 3)
    offs = np.linspace(-(width / 2 - 0.8), width / 2 - 0.8, n)
    feet = []
    for k, off in enumerate(offs):
        lean = RAKE * (-1.0 if k == 0 else 1.0 if k == n - 1 else 0.0)
        xy = mid + across * off
        low = _ground(ground, xy, head)
        foot = xy + across * lean * (head - low)
        low = min(low, _ground(ground, foot, head))
        depth = head - low + BURY_M
        out.append(_log([*xy, head], [*(xy + across * lean * depth), head - depth], PILE_R, caps=False))
        feet.append((low, foot))
    clear = head - deep - max(f[0] for f in feet)
    if clear >= BRACE[2]:
        t, w, _ = BRACE
        for side in (1.0, -1.0):
            z = (head - deep - 0.2, head - deep - clear + 0.5)
            p, q = mid + across * offs[0], mid + across * offs[-1]
            if side < 0:
                p, q = q, p
            q = q + side * across * RAKE * (head - z[1])  # the outer pile has leant that far out by there
            shift = side * along * (PILE_R + t / 2)
            out.append(decks.sweep(np.vstack([p + shift, q + shift]), np.array(z),
                                   ((-t / 2, -w / 2), (t / 2, -w / 2), (t / 2, w / 2), (-t / 2, w / 2))))
    return out


def _ground(ground, xy: np.ndarray, head: float) -> float:
    a = np.arange(SIDES) * 2 * math.pi / SIDES
    ring = np.asarray(xy, float) + (PILE_R + 0.2) * np.column_stack([np.cos(a), np.sin(a)])
    g = np.asarray(ground(ring[:, 0], ring[:, 1]), float)
    return min(float(np.nanmin(g)), head - 0.3) if np.isfinite(g).any() else head - 2.0
