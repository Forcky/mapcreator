"""Move a mapped road line onto the road itself, where a fine height model shows the road and the line is off it.

A road cut into a slope leaves a flat strip along the hillside. OSM's line, drawn from old pictures through forest, can
run 5-20 m beside it for kilometres: the road is then built on the hillside, too steep in places and with bends that
aren't there. `follow` looks for the strip on cross-sections either side of the line, takes the path along the road that
stays flattest across and nearest the line, and moves the line there.

It leaves the line where it was unless the ground is clear about it. Wherever the path is over `MOVE_MIN_M` from the
line, the ground within a `WINDOW_M` window is judged (`_reasons`), and the line stays as mapped there when:

- `flat_already`: the line is on flat ground for most of it, so nothing says it's off the road (open paddocks, towns);
- `water`: there are no heights beside the path (a lake's or the sea's edge, where the shore looks like a strip);
- `not_fine`: the height model has no fine detail there;
- `no_strip`: the path isn't on a flat strip for nearly all of it;
- `open_ground`: the strip has no edge on one side (a paddock or a terrace below the road's own bank);
- `too_steep`: the strip climbs as no road does (a stream bed, a spur);
- `rival`: another strip about as flat and about as near runs beside it (a parallel track, a railway, a terrace);
- `on_road`: the line is on or beside a narrow strip of its own, and the path took a wider one (a river flat);
- `other_road`: the path is on another mapped road (a parallel track, the other carriageway);
- `held`: it would move something that has to stay (`hold`: a bridge, a tunnel, a roundabout);
- `too_far`: it runs along the edge of the search, so the road may be further out;
- `tight`: moving it would make a bend much tighter than it's mapped;
- `short`: what's left to move is under `MIN_M` long.

Checked on random Tasmanian roads against the State's own road lines (for comparison only; nothing is built from
them): `docs/road-line.md`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from mapcreator.core import centreline as cl

STEP_M = 4.0  # between cross-sections
REACH_M = 28.0  # how far beside the mapped line the road is looked for
REFINE_M = 8.0  # and beside the first path, on cross-sections square to it
HALF_M = 3  # the strip is judged this far either side of its middle
FREE_FALL = 0.05  # a road's own camber costs nothing
PULL_PER_M = 0.004  # cost of a metre away from the mapped line, against a slope's rise over run
SIDEWAYS_COST = 0.06  # per metre the path moves sideways between cross-sections, at most SIDEWAYS_M
SIDEWAYS_M = 2
MOVE_MIN_M = 2.0  # a path nearer than this to the line leaves it alone
JOIN_GAP_M = 40.0  # stretches nearer than this along the road are one
CARRY_GAP_M = 160.0  # and up to this where the path between them is flatter ground than the line
CARRY = ("", "flat_already", "no_strip", "open_ground")  # with no other reason to stay in it
WRONG = ("on_road", "other_road")  # the path is on something else: a stretch up to CARRY_GAP_M beside it goes with it
FADE_M = 20.0  # past a stretch's ends the move fades out over this, or FADE_PER_M for each metre it moves there
FADE_PER_M = 8.0
WINDOW_M = 60.0  # the ground is judged over this much of the road at a time
MIN_M = 40.0  # a stretch shorter than this is left alone
OFF_COST = 0.10  # across a strip: over this the line may be off the road
FLAT_COST = 0.12
OFF_SHARE = 0.5  # of a stretch's cross-sections, at least this many with the mapped line off
FLAT_SHARE = 0.7  # and this many with the path on a strip
EDGE_M = 10  # a road's strip ends within this of its middle, both sides, in ground falling over EDGE_FALL
EDGE_FALL = 0.15
EDGE_SHARE = 0.7
MAX_GRADE = 0.17  # over GRADE_M, along the path
GRADE_M = 48.0
TIGHT_M = 8.0  # radius: a move that makes a bend tighter than this, and TIGHTER times as tight as mapped, isn't made
TIGHTER = 1.15
TIGHT_HOLD_M = 28.0
RIVAL_APART_M = 7.0  # a second strip is at least this far from the first
RIVAL_CLEAR = 0.08  # a nearer strip has to be this much worse than the path's
OTHER_M = 8.0  # another mapped road this near the path, and nearer than the mapped line, is what the path is on
HOME_M = 4  # the mapped line is on a narrow bench of its own when one runs within this of it,
HOME_APART_M = 8.0  # with the path further off than this,
HOME_SHARE = 0.5  # for this much of the window
HOME_FALL = 0.20  # its middle 3 m falls less than this across,
HOME_EDGE = 0.20  # and the ground within 3-7 m of it, both sides, this much more
WATER_M = 12  # no heights within this of the path: the shore of a lake or a river
RIVAL_FAR = 1.5  # and no further from the line than this many times the path's own distance, plus RIVAL_APART_M


@dataclass
class Stretch:
    from_m: float
    to_m: float
    moved_m: float  # the most the line moves
    left: str | None  # why it stays as mapped, or None when it moves


@dataclass
class Followed:
    s: np.ndarray  # along the mapped line, every STEP_M
    at: np.ndarray  # (n, 2) the mapped line there
    move: np.ndarray  # (n, 2) how far to move it, zero where it stays
    stretches: list[Stretch] = field(default_factory=list)

    @property
    def xy(self) -> np.ndarray:
        return self.at + self.move


def _across(p: np.ndarray, offsets: np.ndarray, sample: Callable) -> tuple[np.ndarray, np.ndarray]:
    """Heights on cross-sections square to the line `p` (n, offsets), and its left normals."""
    t = np.gradient(gaussian_filter1d(p, 1.5, axis=0), axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    left = np.column_stack([-t[:, 1], t[:, 0]])
    pts = p[:, None] + left[:, None] * offsets[None, :, None]
    return np.asarray(sample(pts[..., 0].ravel(), pts[..., 1].ravel()), dtype=float).reshape(pts.shape[:2]), left


def _cost(h: np.ndarray) -> np.ndarray:
    """How little each place on the cross-sections (1 m apart) is like the middle of a road: the fall across a strip
    HALF_M either side of it past a road's camber, and how uneven that fall is."""
    g = np.gradient(h, axis=1)
    n = 2 * HALF_M + 1
    fall, mean = uniform_filter1d(np.abs(g), n, axis=1), uniform_filter1d(g, n, axis=1)
    uneven = np.sqrt(np.maximum(uniform_filter1d(g * g, n, axis=1) - mean ** 2, 0))
    return np.nan_to_num(np.minimum(np.maximum(fall - FREE_FALL, 0) + uneven, 0.5), nan=0.5)


def _path(cost: np.ndarray) -> np.ndarray:
    """Column of the cheapest path down the rows, at most SIDEWAYS_M columns aside a row."""
    n, m = cost.shape
    moves = np.arange(-SIDEWAYS_M, SIDEWAYS_M + 1)
    best, back = cost[0].copy(), np.zeros((n, m), dtype=np.int16)
    cols = np.arange(m)
    for i in range(1, n):
        options = np.full((len(moves), m), np.inf)
        for a, k in enumerate(moves):
            lo, hi = max(0, k), min(m, m + k)
            options[a, lo:hi] = best[lo - k:hi - k] + SIDEWAYS_COST * abs(k)
        a = options.argmin(axis=0)
        back[i] = cols - moves[a]
        best = options[a, cols] + cost[i]
    path = np.empty(n, dtype=int)
    j = int(best.argmin())
    for i in range(n - 1, -1, -1):
        path[i] = j
        j = back[i, j]
    return path


def _search(p: np.ndarray, reach: float, sample: Callable) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The path's points and offsets, with the plain cost of every place within `reach` and the offsets they're at."""
    pad = HALF_M + 2
    wide = np.arange(-reach - pad, reach + pad + 0.5)
    h, left = _across(p, wide, sample)
    plain = _cost(h)[:, pad:-pad]
    offsets = wide[pad:-pad]
    path = _path(uniform_filter1d(plain, 3, axis=0) + PULL_PER_M * np.abs(offsets))
    off = gaussian_filter1d(offsets[path].astype(float), 2.5)
    return gaussian_filter1d(p + left * off[:, None], 1.2, axis=0), off, plain, offsets


def _notch(p: np.ndarray, sample: Callable) -> np.ndarray:
    """Per cross-section, whether a narrow bench with steeper ground on both sides runs within HOME_M of the line."""
    out = HOME_M + 8
    h, _ = _across(p, np.arange(-out, out + 0.5), sample)
    fall = uniform_filter1d(np.abs(np.nan_to_num(np.gradient(h, axis=1))), 3, axis=1)
    found = np.zeros(len(p), dtype=bool)
    for c in range(out - HOME_M, out + HOME_M + 1):
        beside = np.minimum(fall[:, c - 7:c - 2].max(axis=1), fall[:, c + 3:c + 8].max(axis=1))
        found |= (fall[:, c] < HOME_FALL) & (beside > fall[:, c] + HOME_EDGE)
    return found


def follow(xy: np.ndarray, sample: Callable, *, fine: np.ndarray | Callable | None = None,
           hold: list[tuple[float, float]] = (), others: Callable | None = None) -> Followed:
    """`xy`: the mapped line (metres). `sample(x, y)`: heights from a fine model. `fine(xy)`: whether it has fine detail
    at each point. `hold`: spans along the line (m) that mustn't move. `others(xy)`: how far each point is from the
    nearest other mapped road."""
    p, s, _ = cl.resample(np.asarray(xy, dtype=float), STEP_M)
    if len(s) < 12:
        return Followed(s, p, np.zeros_like(p))
    first, off, plain, offsets = _search(p, REACH_M, sample)
    second, _, near, near_at = _search(first, REFINE_M, sample)
    move = second - p
    size = np.hypot(*move.T)
    mid = len(offsets) // 2
    on_line = plain[:, mid]
    # The path's own cost, on cross-sections square to it.
    side = np.arange(-EDGE_M, EDGE_M + 0.5)
    h, _ = _across(second, side, sample)
    dry = np.isfinite(_across(second, np.linspace(-WATER_M, WATER_M, 5), sample)[0]).all(axis=1)
    on_path = _cost(h)[:, len(side) // 2]
    fall = uniform_filter1d(np.abs(np.gradient(h, axis=1)), 3, axis=1)
    edged = np.minimum(fall[:, side < -HALF_M].max(axis=1), fall[:, side > HALF_M].max(axis=1)) > EDGE_FALL
    z = gaussian_filter1d(h[:, len(side) // 2], 2.5)
    span = int(round(GRADE_M / STEP_M))
    grade = np.zeros(len(s))
    grade[span // 2:len(s) - (span - span // 2)] = np.abs(z[span:] - z[:-span]) / GRADE_M
    # The best path that keeps RIVAL_APART_M from the first one.
    other = plain + PULL_PER_M * np.abs(offsets)
    other[np.abs(offsets[None] - off[:, None]) < RIVAL_APART_M] = 0.5
    rival = _path(uniform_filter1d(other, 3, axis=0))
    rival_cost, rival_at = plain[np.arange(len(s)), rival], offsets[rival]
    rival_cost = np.where(np.abs(rival_at - off) < RIVAL_APART_M, 0.5, rival_cost)
    # And a bench too narrow for the path's own measure that the mapped line is already on, or beside.
    at_home = _notch(p, sample) & (np.abs(off) > HOME_APART_M)
    is_fine = np.ones(len(s), bool) if fine is None else np.asarray(fine(p) if callable(fine) else fine, dtype=bool)

    other_road = np.zeros(len(s), bool)
    if others is not None:
        apart = np.asarray(others(second), dtype=float)
        other_road = (apart < OTHER_M) & (apart < size)

    reasons = _reasons(on_line, on_path, grade, rival_cost, rival_at, off, is_fine, edged, dry, at_home)
    reasons.append(("other_road", _share(other_road) > 0.5))
    hold, tight = list(hold), []
    for _ in range(4):
        found = _judge(s, p, move, size, reasons, hold, on_line - on_path, tight)
        more = _tightened(found)
        if not more:
            break
        tight += more
    return found


def _share(on: np.ndarray) -> np.ndarray:
    """The share of the cross-sections within WINDOW_M of each that are `on`."""
    return uniform_filter1d(on.astype(float), 2 * int(round(WINDOW_M / STEP_M / 2)) + 1, mode="nearest")


def _reasons(on_line, on_path, grade, rival_cost, rival_at, off, is_fine, edged, dry,
             at_home) -> list[tuple[str, np.ndarray]]:
    """Per cross-section and in order, each reason to leave the line there, from the ground around it."""
    near_rival = (rival_cost < FLAT_COST) & (np.abs(rival_at) <= RIVAL_FAR * np.abs(off) + RIVAL_APART_M)
    nearer = (np.abs(rival_at) < np.abs(off) - RIVAL_APART_M) & (rival_cost < on_path + RIVAL_CLEAR)
    return [("not_fine", ~is_fine),
            ("water", _share(~dry) > 0),
            ("flat_already", _share(on_line > OFF_COST) < OFF_SHARE),
            ("no_strip", _share(on_path < FLAT_COST) < FLAT_SHARE),
            ("open_ground", _share(edged) < EDGE_SHARE),
            ("too_steep", grade > MAX_GRADE),
            ("too_far", _share(np.abs(off) > REACH_M - 3) > 0.1),
            ("rival", _share(near_rival | nearer) > 0.5),
            ("on_road", _share(at_home) >= HOME_SHARE)]


def _judge(s, p, move, size, reasons, hold, flatter, tight=()) -> Followed:
    """Which cross-sections move. A short gap between two stretches that do moves with them, unless something there says
    the path is not the road: the same path is the road on both sides of it. A short one beside a place where the path is
    on something else stays. `flatter`: how much flatter across the path is than the line."""
    n = len(s)
    why = np.full(n, "", dtype=object)
    for name, on in reasons:
        why[(why == "") & on] = name
    for lo, hi in hold:
        why[(s > lo - FADE_M) & (s < hi + FADE_M)] = "held"
    for at in tight:
        why[np.abs(s - at) < TIGHT_HOLD_M] = "tight"
    off_line = size > MOVE_MIN_M
    good = off_line & (why == "")
    for a, b in _stretches(good, 0):  # too short to say anything
        if (b - a) * STEP_M < MIN_M:
            good[a:b] = False
    near = int(JOIN_GAP_M / STEP_M)
    for a, b in _stretches(good, 0):  # the same path was on something else just before or after
        beside = np.r_[why[max(0, a - near):a], why[b:b + near]].astype(str)
        if (b - a) * STEP_M <= CARRY_GAP_M and np.isin(beside, WRONG).any():
            good[a:b], why[a:b] = False, beside[np.isin(beside, WRONG)][0]
    for a, b in _stretches(~good, 0):
        if a == 0 or b == n:
            continue
        gap = (b - a) * STEP_M
        if gap <= JOIN_GAP_M and np.isin(why[a:b], CARRY[:2]).all():
            good[a:b] = True
        elif gap <= CARRY_GAP_M and np.isin(why[a:b], CARRY).all() and flatter[a:b].mean() > 0:
            good[a:b] = True
    out, keep = [], np.zeros(n)
    for a, b in _stretches(good, 0):
        out.append(Stretch(float(s[a]), float(s[b - 1]), round(float(size[a:b].max()), 1), None))
        for end, outward in ((a, s[a] - s), (b - 1, s - s[b - 1])):
            fade = max(FADE_M, FADE_PER_M * size[end])
            side = s <= s[a] if end == a else s >= s[b - 1]
            keep[side] = np.maximum(keep[side], np.clip(1 - outward[side] / fade, 0, 1))
        keep[a:b] = 1
    still = s[(why == "held") | (why == "tight")]
    if len(still):  # the move fades out on the way to what has to stay, too
        k = np.clip(np.searchsorted(still, s), 1, max(len(still) - 1, 1))
        gap = np.minimum(np.abs(s - still[k - 1]), np.abs(s - still[np.minimum(k, len(still) - 1)]))
        keep = np.minimum(keep, gap / np.maximum(FADE_M, FADE_PER_M * size))
    for a, b in _stretches(off_line & ~good, 0):
        names, counts = np.unique(why[a:b].astype(str), return_counts=True)
        out.append(Stretch(float(s[a]), float(s[b - 1]), round(float(size[a:b].max()), 1),
                           str(names[counts.argmax()]) or "short"))
    out.sort(key=lambda t: t.from_m)
    return Followed(s, p, move * keep[:, None], out)


def _tightened(found: Followed) -> list[float]:
    """Where moving the line made a bend under TIGHT_M in radius, and tighter than it was mapped, as the build draws
    it: the stations, one a bend."""
    if not found.move.any():
        return []
    was, now = cl.smooth(found.at), cl.smooth(found.xy)
    s_was, s_now = (np.interp(np.arange(len(line.s)), *_beside(line, xy, found.s))
                    for line, xy in ((was, found.at), (now, found.xy)))
    bend = np.abs(now.curvature)
    out = []
    for a, b in _stretches(bend > 1 / TIGHT_M, 10):
        k = a + int(bend[a:b].argmax())
        near = np.abs(s_was - s_now[k]) < TIGHT_HOLD_M
        moved = np.hypot(*found.move[np.abs(found.s - s_now[k]) < TIGHT_HOLD_M].T)
        if near.any() and moved.any() and bend[k] > TIGHTER * np.abs(was.curvature[near]).max():
            out.append(float(s_now[k]))
    return out


def _beside(line: cl.Centreline, xy: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For `np.interp`: indices of `line`'s stations, and the stations `s` of the points `xy` it was drawn through."""
    own = cl.cumulative(xy)
    return own / max(float(own[-1]), 1e-9) * (len(line.s) - 1), s


def _stretches(on: np.ndarray, gap: int) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    runs = [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]
    out: list[list[int]] = []
    for r in runs:
        if out and r[0] - out[-1][1] <= gap:
            out[-1][1] = r[1]
        else:
            out.append(r)
    return [(a, b) for a, b in out]
