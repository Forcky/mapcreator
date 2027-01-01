"""Elevation profile and cross-slope along a centreline.

A 2 m DEM carries centimetre noise, and AC's physics feels every centimetre as
a corrugation. So the raw profile goes through a smoothing spline. Its
penalty on curvature acts as a low-pass filter with a set cutoff wavelength:
dips and crests longer than the cutoff survive, and DEM speckle doesn't.

Bridges and tunnels: the DEM is bare earth, so under a bridge it shows the
gully floor. Those stretches are bridged with a straight grade between their
ends before smoothing.

Under another road's bridge the opposite can happen: the ground classification
keeps the embankment beside a narrow underpass, or the DEM predates the cutting,
and the route reads a hump (9 m on the Kingston Bypass under Summerleas Road,
from LiDAR flown while the cutting was dug). `humps_under` finds humps near
where a road crosses over the route, and those are bridged the same way.
Anywhere else, `mend` rebuilds the places no road could follow at its posted
speed: walls of earth from half-built or older ground.

Coarse stretches of a fine grid. Tasmania's statewide 2 m DEM is about 65%
LiDAR; the rest is a coarser model resampled onto the same 2 m grid. There a
road that contours round a steep hillside reads the hillside: 51% over 10 m on
the Lyell Highway in the Franklin-Gordon (Nov 2026). The provider says which
stretches are LiDAR (Tasmania: theLIST's LiDAR index); `fine_stations` is the
fallback, judging by the ground's texture beside the road, which catches most
coarse stretches but takes some steep coarse hillsides for LiDAR. Then
`mixed_profile` treats the coarse stretches as a coarse DEM is treated (harder
smoothing and a grade cap), pinned to the fine profile where they meet it.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.interpolate import CubicSpline, make_smoothing_spline
from scipy.ndimage import distance_transform_edt, grey_closing, uniform_filter1d
from scipy.optimize import linprog


@dataclass
class Profile:
    z_raw: np.ndarray
    z: np.ndarray
    grade: np.ndarray  # dz/ds, fraction (0.10 = 10 %)
    vertical_curvature: np.ndarray  # d2z/ds2, 1/m
    filled: np.ndarray  # bool: raw height replaced (bridge, tunnel, no data)


@dataclass
class ProfileStats:
    length_m: float
    z_min: float
    z_max: float
    ascent_m: float
    descent_m: float
    max_grade_10m: float
    max_grade_50m: float
    mean_abs_grade: float
    rms_residual_m: float
    filled_m: float

    def as_dict(self) -> dict:
        return {k: round(v, 3) for k, v in self.__dict__.items()}



class NoElevation(ValueError):
    """The DEM has (almost) nothing under the route: the sea, or past the edge of its coverage."""


def lam_for_cutoff(cutoff_m: float) -> float:
    """Smoothing-spline penalty whose half-power point is at wavelength `cutoff_m`."""
    return (cutoff_m / (2 * math.pi)) ** 4


def fill_runs(s: np.ndarray, z: np.ndarray, mask: np.ndarray, pad_m: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Replace masked (and NaN) stretches, padded by `pad_m`, with a straight line between their ends."""
    bad = mask.copy() | ~np.isfinite(z)
    if pad_m > 0 and bad.any():
        idx = np.flatnonzero(bad)
        step = s[1] - s[0] if len(s) > 1 else 1.0
        pad = int(round(pad_m / step))
        for i in idx:
            bad[max(i - pad, 0) : i + pad + 1] = True
    good = ~bad
    if good.sum() < 2:
        raise NoElevation("there's no elevation data along this road, so it can't be built")
    out = z.copy()
    out[bad] = np.interp(s[bad], s[good], z[good])
    return out, bad


def _dip_depth(s: np.ndarray, z: np.ndarray, width_m: float) -> np.ndarray:
    """How deep each station sits in a dip narrower than `width_m`: a grey-scale closing over that window, less
    the profile. The ends are padded by linear extrapolation (see `narrow_dips`)."""
    step = s[1] - s[0] if len(s) > 1 else 1.0
    size = max(int(round(width_m / step)) | 1, 3)
    zz = np.where(np.isfinite(z), z, np.nanmedian(z))
    if len(zz) < 2 * size:
        return np.zeros(len(zz))
    k = np.arange(1, size + 1)
    left = zz[0] - (zz[size] - zz[0]) / size * k[::-1]
    right = zz[-1] + (zz[-1] - zz[-1 - size]) / size * k
    padded = np.concatenate([left, zz, right])
    closed = grey_closing(padded, size=size, mode="nearest")[size:-size]
    return closed - zz


def narrow_dips(s: np.ndarray, z: np.ndarray, *, max_width_m: float = 20.0, min_depth_m: float = 0.4) -> np.ndarray:
    """Stations in dips narrower than `max_width_m` and deeper than `min_depth_m`.

    On a bare-earth DEM these are gullies under bridges that OSM didn't tag.
    C324's 5 m creek bridge (unbridged in OSM) shows as a 0.8 m dip.

    A grey-scale closing fills any dip narrower than its window. A smooth sag
    in the road only "fills" by about curvature x (window/2)² / 2, so at 20 m
    even a sharp 80 m wide, 3 m deep sag stays under the depth threshold.

    The ends are padded by linear extrapolation. Otherwise a slope running off
    the end of the route looks like a dip to the closing.
    """
    return _dip_depth(s, z, max_width_m) > min_depth_m


# Humps under a crossing road (`humps_under`). A hump is what a grey-scale opening over HUMP_WINDOW_M removes (the
# mirror of `narrow_dips`' closing): the Kingston Bypass's is about 50 m across at its foot. On a slope a flat opening
# misses the flank facing uphill, so the profile is first tilted by each grade in HUMP_GRADES and the largest rise
# counts: tilted by the ground's own grade, the rise is the hump's own height, and no tilt makes it more (an opening
# never falls below a straight line under the profile). A smooth crest of vertical radius R rises at most
# (window / 2)^2 / (2 R) at any tilt: under HUMP_MIN_M for any R over about 470 m, flatter than the tightest crest a
# sealed road's design speed allows (a guess from typical sight-distance rules; 50 km/h roads run to about 800 m). A
# hump counts if it rises more than HUMP_MIN_M, and it is bridged out to where it rises less than HUMP_EDGE_M, so its
# flanks go with it. Only humps that come within HUMP_REACH_M of where a road crosses over count, and each crossing is
# looked at over HUMP_ZONE_M either side.
HUMP_WINDOW_M = 61.0
HUMP_GRADES = np.round(np.arange(-0.15, 0.1501, 0.005), 3)
HUMP_MIN_M = 1.0
HUMP_EDGE_M = 0.2
HUMP_REACH_M = 40.0
HUMP_ZONE_M = 200.0


def hump_rise(s: np.ndarray, z: np.ndarray, window_m: float = HUMP_WINDOW_M, grades=HUMP_GRADES) -> np.ndarray:
    """How far each station stands above the profile opened across `window_m`, the largest over the profile tilted
    by each of `grades` (see HUMP_GRADES)."""
    z = np.asarray(z, dtype=float)
    rise = np.zeros(len(z))
    for k in grades:
        rise = np.maximum(rise, _dip_depth(s, k * s - z, window_m))  # a dip in -z is a hump in z
    return rise


def humps_under(s: np.ndarray, z: np.ndarray, at_m, *, window_m: float = HUMP_WINDOW_M, min_m: float = HUMP_MIN_M,
                edge_m: float = HUMP_EDGE_M, reach_m: float = HUMP_REACH_M, zone_m: float = HUMP_ZONE_M) -> np.ndarray:
    """Stations of a hump in the profile `z` near where a road crosses over the route (`at_m`, stations along `s`).

    On a bare-earth DEM a road passing under another can read the embankment beside the underpass, or ground from
    before its cutting was dug. Elsewhere the profile keeps the real ground: a hump must rise more than `min_m`
    (`hump_rise`) and come within `reach_m` of a crossing. It reaches out to where the rise falls under `edge_m`.
    """
    out = np.zeros(len(s), dtype=bool)
    if len(s) < 3:
        return out
    z = np.asarray(z, dtype=float)
    for at in np.asarray(list(at_m), dtype=float):
        zone = np.flatnonzero(np.abs(s - at) <= zone_m)
        if len(zone) < 3:
            continue
        lo = zone[0]
        rise = hump_rise(s[zone], z[zone], window_m)
        for a, b in _runs(rise > edge_m):
            if rise[a:b].max() > min_m and s[lo + a] - reach_m <= at <= s[lo + b - 1] + reach_m:
                out[lo + a:lo + b] = True
    return out


DEFAULT_CUTOFF_M = 40.0
# In cells coarser than COARSE_CELL_M a bank's edge is a flight of stairs, and a road along it has every stair in its heights.
# Against the road itself in Queensland's 1 m heights (276 km at ten places, read in GA's 5 m ones, Dec 2026), the jolts that
# aren't there grow with the ground's cross-fall at the line: at 100 km/h 0.024 g RMS under 2%, 0.09 at 10 to 12% and 0.15 at 15
# to 20%, where the road itself has 0.04 to 0.1. So the heights are smoothed over this many times DEFAULT_CUTOFF_M, by the
# cross-fall: of 900 m in 100 km that pull 0.15 g where the road pulls under 0.1, 265 are left.
BANK_FALL = (0.03, 0.07, 0.10, 0.15)
BANK_HARDER = (1.25, 2.0, 2.25, 3.0)
BANK_EASE_M = 20.0  # along the road
BANK_ACROSS = 7  # heights read across


def smooth_profile(s: np.ndarray, z_raw: np.ndarray, fill_mask: np.ndarray, *,
                   cutoff_m: float = DEFAULT_CUTOFF_M, harder: np.ndarray | None = None) -> Profile:
    """`z_raw` smoothed over `cutoff_m`, straight across `fill_mask`. `harder`: how many times that, per station."""
    fill_mask = fill_mask | narrow_dips(s, z_raw)
    z_filled, filled = fill_runs(s, z_raw, fill_mask)
    spline = make_smoothing_spline(s, z_filled, w=None if harder is None else np.asarray(harder, float) ** -4.0,
                                   lam=lam_for_cutoff(cutoff_m))
    z = spline(s)
    grade = spline.derivative(1)(s)
    vc = spline.derivative(2)(s)
    return Profile(z_raw=z_raw, z=z, grade=grade, vertical_curvature=vc, filled=filled)


# The slope below a bridge's end (`abutments`). OSM's bridge often stops short of the ground the deck really lands on,
# so the profile's straight grade across it would start part-way down the batter in front of the abutment: a sag of
# over 2 g at 130 km/h on University Way. Batters stand at 1:2 or steeper; no road falls to its bridge at 1 in 4.
ABUTMENT_REACH_M = 25.0
ABUTMENT_FALL = 0.25
ABUTMENT_SPAN_M = 4.0  # the fall is measured over this, two cells of a 2 m DEM


def abutments(s: np.ndarray, z: np.ndarray, bridge: np.ndarray, fine: np.ndarray | None = None) -> np.ndarray:
    """Stations beyond each end of the route's own bridges (`bridge`) where the ground still falls towards the deck
    more steeply than ABUTMENT_FALL, out to the last such station within ABUTMENT_REACH_M: the batter under the deck's
    end, not road, so it's bridged too. Only on `fine` ground: a coarse DEM shows hillsides that steep."""
    n = len(s)
    out = np.zeros(n, dtype=bool)
    if n < 3 or not np.any(bridge):
        return out
    step = float(s[1] - s[0])
    k = max(int(round(ABUTMENT_SPAN_M / step)), 1)
    reach = int(round(ABUTMENT_REACH_M / step))
    ok = np.ones(n, dtype=bool) if fine is None else np.asarray(fine, dtype=bool)
    for a, b in _runs(np.asarray(bridge, dtype=bool)):
        for end, way in ((b - 1, 1), (a, -1)):
            for d in range(reach, 0, -1):  # from the far end in: the outermost steep fall
                near, far = end + way * (d - k), end + way * d
                if not (0 <= near < n and 0 <= far < n) or not ok[far]:
                    continue
                if z[far] - z[near] > ABUTMENT_FALL * k * step:
                    out[min(end, far):max(end, far) + 1] = True
                    break
    return out & ~np.asarray(bridge, dtype=bool)


# Where a railway, a road or a path is mapped in a tunnel under the route, the route's road is its roof, and often isn't
# mapped as a bridge. A bare-earth DEM has taken that roof off and shows the cutting below: Cleveland Street in Sydney
# dropped 8 m into the railway and climbed out again, over 1 g at the AI's speed.
UNDERPASS_HALF_M = 6.0  # the road is a roof this far either side of the way under it, then as far as the batters go
UNDERPASS_MIN_M = 0.5  # the ground there must dip more than this under the road, or it's left alone


def dips_over(s: np.ndarray, z: np.ndarray, at_m, fine: np.ndarray | None = None) -> np.ndarray:
    """Stations of the dips in the profile `z` where something passes under the route in a tunnel (`at_m`, stations along
    `s`), out to the top of the batters either side (`abutments`): the road goes straight over them."""
    s, z = np.asarray(s, dtype=float), np.asarray(z, dtype=float)
    out = np.zeros(len(s), dtype=bool)
    for at in np.asarray(list(at_m), dtype=float):
        out |= np.abs(s - at) <= UNDERPASS_HALF_M
    out |= abutments(s, z, out, fine)
    for a, b in _runs(out):
        across = np.interp(s[a:b], [s[a - 1], s[b]], [z[a - 1], z[b]]) if a > 0 and b < len(s) else z[a:b]
        if np.max(across - z[a:b]) <= UNDERPASS_MIN_M:
            out[a:b] = False
    return out


# Ground no road could follow (`mend`): earthworks caught half-built, ground older than the road, the end of an
# embankment. What tells them from a real crest or dip is the road's own speed. Austroads designs sags for about
# 0.05 g of vertical acceleration and crests flatter still, for sight distance; old hill roads do worse, but over
# MEND_G at the posted speed is a road that throws cars. Measured on 920 km of Tasmanian roads on LiDAR (Dec 2026):
# 20 places on 420 km of highways and arterials at 100 km/h, all but one or two of them walls of earth 2-16 m high in
# the DEM or a bridge's batter, and one on 498 km of lesser roads at 60 km/h.
MEND_G = 0.5
# A motorway is always built to those design rules, so a much smaller place is a false one there (`mend_limit`): two
# 1.1 m steps in the 5 m LiDAR grid along the Bruce Highway made a crest of 0.32 g at 110 km/h, felt in the game. On
# 136 km of motorway on LiDAR (saved profiles, Dec 2026) 46 places pull more, none that looks real.
MEND_MOTORWAY_G = 0.25
# A race track is allowed more: Ring Djursland drops 3.5 m into a hollow of its old gravel pit and out again in 80 m, 0.54 g
# at MEND_KMH, and the hollow is there on both sides of the road too. On 145 race tracks with fine heights (Dec 2026)
# nothing else real pulls over MEND_G, and what isn't road pulls 1.3 g and more: a bridge kept as ground, two tunnels' holes.
MEND_RACE_G = 1.0
# One that isn't built yet will be levelled for the cars that race on it: it's held to a motorway's limit, at up to this
# speed. FIA Appendix O (2025), 7.4: "Changes in gradient [...] must be made using vertical radii adequate for the
# performance of the cars." It gives no figures: these are our estimate.
MEND_PLANNED_KMH = 200.0
MEND_TO_G = 0.2  # what the mended stretch may pull, at the same speed; less on a motorway, in proportion
MEND_GRADE = 0.10  # and how steep it may be, unless the road either side is steeper
MEND_REACH_M = 200.0  # how far either side of the bad place the road may change
MEND_KEEP_M = 40.0  # further from it than this, a crest or dip may stay as sharp as it was
MEND_STEP_M = 2.0
MEND_ROUNDS = 4  # the fit is repeated, trusting less the ground the last one left behind...
MEND_NEAR_M = 0.3  # ...by more than about this
MEND_FADE_M = 20.0  # a mended stretch eases into the rest over this
MEND_MIN_M = 0.3  # stations moved by more than this no longer follow the ground (`under` in centreline.npz)
GRAVITY = 9.81
# The posted speed is trusted up to these: on lesser roads it's often the state's default limit, not one the road
# suits. Where none is mapped, the second.
MEND_KMH = {"motorway": (110.0, 100.0), "trunk": (110.0, 100.0), "primary": (110.0, 100.0),
            "secondary": (80.0, 60.0), "tertiary": (80.0, 60.0), "raceway": (100.0, 100.0)}
MEND_KMH_OTHER = (60.0, 50.0)
# A highway posted over a town's 60 km/h is built for more than its sign: it's tested at 100 whatever it says, as the
# roads measured above were. (The Kingston Bypass and the Southern Outlet are signed 80 where their false humps are.)
MEND_HIGHWAY_KMH = 100.0
MEND_TOWN_KMH = 60.0


def mend_speed(highway: str | None, posted_kmh: float | None) -> float:
    """The speed (m/s) a road of this class and posted limit is surely fit for (MEND_KMH, MEND_HIGHWAY_KMH)."""
    highway = str(highway or "")
    most, untagged = MEND_KMH.get(highway.removesuffix("_link"), MEND_KMH_OTHER)
    if highway.endswith("_link"):  # a ramp isn't built for its road's speed
        untagged = 60.0
    kmh = min(posted_kmh if posted_kmh else untagged, most)
    if highway in ("motorway", "trunk", "primary") and kmh > MEND_TOWN_KMH:
        kmh = max(kmh, MEND_HIGHWAY_KMH)
    return kmh / 3.6


def mend_limit(highway: str | None) -> float:
    """The most (g) a road of this class may really pull at that speed: MEND_G, or MEND_MOTORWAY_G on a motorway itself
    (its ramps are built for less), or MEND_RACE_G on a race track."""
    return {"motorway": MEND_MOTORWAY_G, "raceway": MEND_RACE_G}.get(str(highway), MEND_G)


def vertical_g(s: np.ndarray, z: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """Vertical acceleration (g; + in a sag, - over a crest) at `speed` (m/s), over 10 m, as the validator does."""
    step = float(s[1] - s[0])
    k = max(int(round(10.0 / step)), 1)
    h = uniform_filter1d(np.asarray(z, dtype=float), k, mode="nearest")
    curve = uniform_filter1d(np.gradient(np.gradient(h, step), step), k, mode="nearest")
    g = np.asarray(speed, dtype=float) ** 2 * curve / GRAVITY
    edge = min(2 * k, len(g))
    g[:edge] = g[len(g) - edge:] = 0.0  # the derivatives aren't reliable at the road's ends
    return g


def mend(s: np.ndarray, prof: Profile, ground: np.ndarray, speed: np.ndarray,
         where: np.ndarray, limit: np.ndarray | float = MEND_G,
         hold: np.ndarray | None = None) -> tuple[Profile, np.ndarray]:
    """The profile with the places no road could follow rebuilt, and how far each station moved. Everywhere else it
    is `prof` exactly.

    A place is one where it pulls more than `limit` (g, per station or one for all; `mend_limit`) at `speed` (m/s, per
    station), within `where`. Round each, the road becomes the profile nearest the ground (`ground`, but not where
    `prof` was bridged) of all those that pull no more than MEND_TO_G (less where `limit` is under MEND_G, in
    proportion) and climb no more than MEND_GRADE. Nearest is least total |height difference|, fitted again a few times
    with less weight on the ground the last fit left behind, so a hump or a hole narrower than the good ground round it
    all but goes (4 m comes down to under 1 m, over 60 m), and a step becomes a ramp between its two levels. It meets
    `prof` at the same height and grade MEND_REACH_M away. More than MEND_KEEP_M from the place the limits give way
    to what `prof` already does, so a real crest nearby needn't change. Stations in `hold` (a bridge over another
    road) aren't lowered: the road either side comes up to them."""
    n = len(s)
    move = np.zeros(n)
    if n < 5:
        return prof, move
    step = float(s[1] - s[0])
    limit = np.broadcast_to(np.asarray(limit, dtype=float), n)
    hold = np.zeros(n, dtype=bool) if hold is None else np.asarray(hold, dtype=bool)
    bad = (np.abs(vertical_g(s, prof.z, speed)) > limit) & where
    if not bad.any():
        return prof, move
    near = distance_transform_edt(~bad) * step
    for a, b in _runs(near <= MEND_REACH_M):
        move[a:b] = _mended(s[a:b], ground[a:b], ~prof.filled[a:b], prof.z[a:b], speed[a:b],
                            near[a:b] <= MEND_KEEP_M, np.minimum(limit[a:b], MEND_G) * (MEND_TO_G / MEND_G), hold[a:b],
                            pin_start=a > 0, pin_end=b < n)
    grade = np.gradient(move, step)
    return Profile(z_raw=prof.z_raw, z=prof.z + move, grade=prof.grade + grade,
                   vertical_curvature=prof.vertical_curvature + np.gradient(grade, step), filled=prof.filled), move


def _mended(s, ground, known, z, speed, close, to_g, hold, *, pin_start: bool, pin_end: bool) -> np.ndarray:
    """How far one stretch of `mend` moves at each station: a linear programme over stations about MEND_STEP_M apart.
    Its limits on curvature and grade are soft, at a price no height difference is worth, so it always has an answer.
    `close`: stations within MEND_KEEP_M of the bad place. `to_g`: what each station may pull. A pinned
    end keeps its height and grade, and stations in `hold` aren't lowered."""
    m = max(int(round((s[-1] - s[0]) / MEND_STEP_M)) + 1, 5)
    x = np.linspace(s[0], s[-1], m)
    h = x[1] - x[0]
    z0 = np.interp(x, s, z)
    good = known & np.isfinite(ground)
    weight = np.interp(x, s, good.astype(float)) > 0.99
    target = np.interp(x, s[good], ground[good]) if good.any() else z0
    v = np.interp(x, s, speed)
    near = np.interp(x, s, close.astype(float)) > 0
    bend0, grade0 = np.abs(np.diff(z0, 2)) / h ** 2, np.abs(np.diff(z0)) / h
    bend = np.interp(x, s, to_g)[1:-1] * GRAVITY / np.maximum(v[1:-1], 1.0) ** 2
    bend = np.where(near[1:-1], bend, np.maximum(bend, bend0 * 1.001))
    k = min(25, m - 1)  # the road's own grade at either end, over 50 m
    ends = [abs(z0[k] - z0[0]) / (k * h), abs(z0[-1] - z0[-1 - k]) / (k * h)]
    steep = np.full(m - 1, max(MEND_GRADE, *ends))
    steep = np.where(near[1:], steep, np.maximum(steep, grade0 * 1.001))
    eye = sparse.identity(m, format="csr")
    d1 = sparse.diags([-1.0, 1.0], [0, 1], shape=(m - 1, m)) / h
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(m - 2, m)) / h ** 2
    # Unknowns: heights less z0's mean, |height - ground| per station, one slack per curvature and per grade.
    base = float(z0.mean())
    nb, ng = m - 2, m - 1
    a = sparse.bmat([
        [eye, -eye, None, None], [-eye, -eye, None, None],
        [d2, None, -sparse.identity(nb), None], [-d2, None, -sparse.identity(nb), None],
        [d1, None, None, -sparse.identity(ng)], [-d1, None, None, -sparse.identity(ng)]], format="csr")
    rhs = np.concatenate([target - base, base - target, bend, bend, steep, steep])
    lo = np.concatenate([np.full(m, -np.inf), np.zeros(m + nb + ng)])
    lo[:m] = np.where(np.interp(x, s, hold.astype(float)) > 0, z0 - base, lo[:m])
    hi = np.full(len(lo), np.inf)
    for pin, at in ((pin_start, (0, 1)), (pin_end, (m - 2, m - 1))):
        for i in at if pin else ():
            lo[i] = hi[i] = z0[i] - base
    trust = np.where(weight, 1.0, 1e-3)
    answer = None
    for _ in range(MEND_ROUNDS):
        cost = np.concatenate([np.zeros(m), trust, np.full(nb, 1e6), np.full(ng, 1e5)])
        found = linprog(cost, A_ub=a, b_ub=rhs, bounds=np.column_stack([lo, hi]), method="highs")
        if found.x is None:
            break
        answer = found.x[:m] + base
        trust = np.where(weight, MEND_NEAR_M / (MEND_NEAR_M + np.abs(answer - target)), 1e-3)
    if answer is None:
        return np.zeros(len(s))
    move = CubicSpline(x, answer - z0)(s)
    # The programme goes from one limit straight to the other: round it as the profile itself is, where it moved.
    rounded = make_smoothing_spline(s, z + move, lam=lam_for_cutoff(DEFAULT_CUTOFF_M))(s) - z
    moved = np.abs(move) > 0.01
    if not moved.any():
        return np.zeros(len(s))
    step = float(s[1] - s[0])
    share = np.clip(1.0 - distance_transform_edt(~moved) * step / MEND_FADE_M, 0.0, 1.0)
    if pin_start:
        share = np.minimum(share, np.minimum((s - s[0]) / MEND_FADE_M, 1.0))
    if pin_end:
        share = np.minimum(share, np.minimum((s[-1] - s) / MEND_FADE_M, 1.0))
    return share * rounded


COARSE_MAX_GRADE = 0.15
ENDS_GRADE = 1.2  # a coarse stretch between two fine ones may be this many times as steep as it is from end to end
# The capped profile holds the cap right up to a crest or a sag and turns there: 15% up to -15% down within a few
# metres. Where the cap changed the profile, its corners are rounded across this wavelength (`round_cap`), tapering
# out over as far again: on the Great Alpine Road no crest or sag then has a vertical radius under 150 m (62 m and
# 114 m at the tightest with the last 40 m pass alone).
CAP_ROUNDING_M = 120.0

# Ground texture: LiDAR ground is rough at 2 m (ditches, banks, a road's own cut and fill); a coarse model
# resampled onto a 2 m grid is smooth between its own cells. Measured as the RMS Laplacian of 40 m patches
# beside the road on a 2 m lattice (Nov 2026): every patch on Grasstree Hill and Brinktop Road (LiDAR) above
# 0.011 /m, medians 0.021-0.046; three quarters of the Lyell Highway through the Franklin-Gordon under 0.009,
# median 0.005.
FINE_TEXTURE = 0.008
TEXTURE_STEP_M = 100.0
TEXTURE_PATCH_M = 40.0
TEXTURE_GRID_M = 2.0
TEXTURE_OFFSET_M = 15.0  # patch centres this far either side of the centreline: beside the road, not on it
COARSE_LIKE_M = 25.0  # how the coarse parts behave: their smoothing cutoff is 8 cells of this

# DEM-S's 30 m cells hold a hillside, not the road cut into it, so its heights along a winding road wander by several
# metres over a few hundred, and a filter of 8 cells (240 m) kept false pitches of 13-15%. On nine roads of 11-23 km
# with 1 m or 5 m heights too (Dec 2026: the Illawarra, Hawkesbury, Otways, Samford and Canberra), its 50 m grades are
# this far off theirs (RMS, in points): 2.8 at 8 cells, 2.4 at 12, 2.2 at 16 and at 21. On Macquarie Pass and the
# Great Ocean Road 16 cells leave nothing over 12% where the finer heights show nothing; 8 left 3.6% and 1.7% of it.
HILLSIDE_CELL_M = 25.0  # from this cell size up
HILLSIDE_CELLS = 16.0
COARSE_CELLS = 8.0  # a 10 m model still sees most of the road's bench


def coarse_cutoff(resolution_m: float) -> float:
    """The smoothing cutoff (m) for a road profiled wholly on a model this coarse."""
    return max(DEFAULT_CUTOFF_M, resolution_m * (HILLSIDE_CELLS if resolution_m >= HILLSIDE_CELL_M else COARSE_CELLS))


def limit_grade(s: np.ndarray, z: np.ndarray, max_grade: float = COARSE_MAX_GRADE, *,
                keep_ends: bool = False) -> np.ndarray:
    """The profile nearest `z` whose grade never exceeds `max_grade`: least total |height difference| from `z`.

    On a coarse DEM a hillside road samples the hillside, not the road, and reads 30%+ grades over a few tens
    of metres. The capped profile runs straight through each such pinch at the cap and is back on the DEM
    within a few hundred metres, so a pinch costs only its own height. (Spreading the height every pinch lost
    over the rest of the road instead put the Great Alpine Road up to 64 m off its DEM: 109 m lost on the
    climb from Harrietville, given back a little at a time over 50 km.)

    With `keep_ends`, the first height is kept exactly and the last as nearly as the cap allows, for a
    stretch joined to other profiles at both ends.

    Solved exactly by dynamic programming over the stations (the "slope trick"): the cost of the best profile
    up to a station, as a function of its height, is convex and piecewise linear; its breakpoints are held in
    two heaps (left of the minimum, right of it). Each step widens the minimum by the grade allowed over the
    step and adds |height - z| for the new station. Walking back, each station takes its own best height
    nearest `z`, within the cap of the next. O(n log n).
    """
    z = np.asarray(z, dtype=float)
    n = len(z)
    if n < 2:
        return z.copy()
    rise = max_grade * np.diff(np.asarray(s, dtype=float))
    best = np.empty(n)  # each station's best height, given those before it, nearest its own z
    # Heaps of breakpoints, stored less a lazy shift: `left` (negated, a max-heap) and `right`.
    if keep_ends:  # a slope steeper than every other station's together holds the first height
        left, right, start = [-z[0]] * (n + 1), [z[0]] * (n + 1), 1
        best[0] = z[0]
    else:
        left, right, start = [], [], 0
    shift_left = shift_right = 0.0
    for i in range(start, n):
        if i:
            shift_left -= rise[i - 1]
            shift_right += rise[i - 1]
        a = z[i]
        # Add max(height - a, 0): a goes left, the left heap's top moves right.
        top = -heapq.heappushpop(left, -(a - shift_left)) + shift_left
        heapq.heappush(right, top - shift_right)
        # Add max(a - height, 0): a goes right, the right heap's top moves left.
        top = heapq.heappushpop(right, a - shift_right) + shift_right
        heapq.heappush(left, -(top - shift_left))
        best[i] = _within(a, -left[0] + shift_left, right[0] + shift_right)
    out = np.empty(n)
    out[-1] = best[-1]
    if keep_ends:
        reach = float(rise.sum())
        out[-1] = min(max(z[-1], z[0] - reach), z[0] + reach)
    for i in range(n - 2, -1, -1):
        out[i] = _within(best[i], out[i + 1] - rise[i], out[i + 1] + rise[i])
    if keep_ends:
        out[0] = z[0]  # exactly, not to the last bit of the heaps' shifts
    return out


def _within(x: float, lo: float, hi: float, tol: float = 1e-9) -> float:
    """x clipped to [lo, hi], but x itself when it is out by no more than rounding in the heaps' shifts, so a
    profile the cap doesn't touch comes back exactly as it was."""
    return x if lo - tol <= x <= hi + tol else min(max(x, lo), hi)


def round_cap(s: np.ndarray, before: np.ndarray, capped: np.ndarray, *, cutoff_m: float = CAP_ROUNDING_M,
              within: np.ndarray | None = None) -> np.ndarray:
    """`capped` (`limit_grade` of `before`) with its corners rounded: smoothed across `cutoff_m` where the cap
    changed it, tapering to `capped` itself over `cutoff_m` beyond. Elsewhere, and outside `within` (stations),
    it is `capped` exactly, so a profile the cap didn't touch is unchanged."""
    changed = np.abs(capped - before) > 1e-6
    if not changed.any() or len(s) < 5:
        return capped
    step = float(s[1] - s[0])
    weight = np.clip(1 - distance_transform_edt(~changed) * step / cutoff_m, 0.0, 1.0)
    if within is not None:
        weight = np.where(within, weight, 0.0)
    smooth = smooth_profile(s, capped, np.zeros(len(s), dtype=bool), cutoff_m=cutoff_m).z
    return capped + weight * (smooth - capped)


def cap_grade(s: np.ndarray, z: np.ndarray, max_grade: float = COARSE_MAX_GRADE, *,
              keep_ends: bool = False) -> np.ndarray:
    """`limit_grade` with its corners rounded (`round_cap`), capped once more: the rounding overshoots the cap by
    a point or two (16.9% over 10 m on the Great Alpine Road), and capping that again leaves the corners round.
    With `keep_ends`, the ends stay where `limit_grade` puts them."""
    capped = limit_grade(s, z, max_grade, keep_ends=keep_ends)
    within = None
    if keep_ends:
        within = np.ones(len(s), dtype=bool)
        within[[0, -1]] = False
    rounded = round_cap(s, z, capped, within=within)
    if rounded is capped:
        return capped
    return limit_grade(s, rounded, max_grade, keep_ends=keep_ends)


def ground_texture(sample, x: np.ndarray, y: np.ndarray, *, grid: float = TEXTURE_GRID_M,
                   size: float = TEXTURE_PATCH_M) -> np.ndarray:
    """RMS Laplacian (1/m) of a `size` square patch of the DEM centred on each (x, y), on a `grid` lattice.
    NaN where the patch has no data."""
    g = np.arange(-size / 2, size / 2 + 1e-9, grid)
    gx, gy = np.meshgrid(g, g)
    px, py = np.asarray(x, float)[:, None, None] + gx, np.asarray(y, float)[:, None, None] + gy
    h = np.asarray(sample(px.ravel(), py.ravel()), dtype=float).reshape(px.shape)
    lap = (h[:, 1:-1, :-2] + h[:, 1:-1, 2:] + h[:, :-2, 1:-1] + h[:, 2:, 1:-1] - 4 * h[:, 1:-1, 1:-1]) / grid ** 2
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(lap).any(axis=(1, 2))
        out = np.full(len(h), np.nan)
        out[ok] = np.sqrt(np.nanmean(lap[ok] ** 2, axis=(1, 2)))
    return out


def fine_stations(s: np.ndarray, xy: np.ndarray, heading: np.ndarray, sample, *,
                  step: float = TEXTURE_STEP_M) -> np.ndarray:
    """For each station: does the DEM have real detail here (LiDAR), or is it a coarse model on a fine grid?

    Judged every `step` metres from patches on both sides of the road (the rougher side counts, so a lake or
    a paddock on one side doesn't decide it), then by the majority of each probe and its neighbours.
    """
    probes = np.arange(step / 2, max(float(s[-1]), step / 2) + 1e-9, step)
    idx = np.clip(np.searchsorted(s, probes), 0, len(s) - 1)
    nrm = np.column_stack([-np.sin(heading[idx]), np.cos(heading[idx])]) * TEXTURE_OFFSET_M
    left = ground_texture(sample, *(xy[idx] + nrm).T)
    right = ground_texture(sample, *(xy[idx] - nrm).T)
    with np.errstate(invalid="ignore"):
        fine = np.fmax(left, right) >= FINE_TEXTURE
    if len(fine) >= 3:
        f = np.r_[fine[0], fine, fine[-1]].astype(int)
        fine = (f[:-2] + f[1:-1] + f[2:]) >= 2
    return fine[np.clip((s // step).astype(int), 0, len(fine) - 1)]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index ranges where `mask` is true."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def along_a_bank(s: np.ndarray, xy: np.ndarray, heading: np.ndarray, sample, width: np.ndarray,
                 offset: np.ndarray) -> np.ndarray:
    """How much harder than usual to smooth the heights of a road on coarse cells, per station, by the cross-fall there
    (BANK_FALL). `sample(x, y)`: the DEM; `offset`: the strip the heights are read on, metres to the left of the line."""
    probe = np.maximum(np.asarray(width, float) / 2 - 0.5, 1.0)
    across = probe[:, None] * np.linspace(-1.0, 1.0, BANK_ACROSS)
    left = np.column_stack([-np.sin(heading), np.cos(heading)])
    p = xy[:, None] + left[:, None] * (across + np.asarray(offset, float)[:, None])[..., None]
    h = np.asarray(sample(p[..., 0].ravel(), p[..., 1].ravel()), float).reshape(across.shape)
    fall = np.abs(((h - h.mean(axis=1, keepdims=True)) * across).sum(axis=1) / (across ** 2).sum(axis=1))
    size = max(int(round(BANK_EASE_M / float(s[1] - s[0]))), 1) if len(s) > 1 else 1
    return np.interp(uniform_filter1d(np.where(np.isfinite(fall), fall, 0.0), size, mode="nearest"), BANK_FALL, BANK_HARDER)


def mixed_profile(s: np.ndarray, z_raw: np.ndarray, fill_mask: np.ndarray, fine: np.ndarray, *,
                  coarse_cutoff_m: float = 8.0 * COARSE_LIKE_M, max_grade: float = COARSE_MAX_GRADE,
                  harder: np.ndarray | None = None) -> Profile:
    """`smooth_profile` where the DEM is fine. Coarse stretches are smoothed harder and grade-capped, with
    their ends pinned to the fine profile (or left where they are at an end of the road), then one light pass
    smooths the joins. One whose ends lie further apart in height than the cap allows is as steep as they ask: held to
    the cap, it kept its far end and got there in one leap (Neill Road in Queensland: 6 m under the ground, then 42%)."""
    base = smooth_profile(s, z_raw, fill_mask, harder=harder)
    if fine.all():
        return base
    heavy = smooth_profile(s, z_raw, fill_mask, cutoff_m=coarse_cutoff_m)
    z = base.z.copy()
    n = len(s)
    for a, b in _runs(~fine):
        lo, hi = max(a - 1, 0), min(b, n - 1)
        if hi - lo < 2:
            continue
        seg = heavy.z[lo:hi + 1].copy()
        t = (s[lo:hi + 1] - s[lo]) / max(s[hi] - s[lo], 1e-9)
        start = base.z[lo] if a > 0 else seg[0]
        end = base.z[hi] if b < n else seg[-1]
        seg += (start - seg[0]) * (1 - t) + (end - seg[-1]) * t
        across = abs(end - start) / (s[hi] - s[lo]) if a > 0 and b < n else 0.0
        z[lo:hi + 1] = cap_grade(s[lo:hi + 1], seg, max(max_grade, ENDS_GRADE * across), keep_ends=True)
    out = smooth_profile(s, z, np.zeros(n, dtype=bool))
    out.z_raw, out.filled = z_raw, base.filled
    return out


def _windowed_grade(s: np.ndarray, z: np.ndarray, window_m: float) -> float:
    step = s[1] - s[0]
    k = max(int(round(window_m / step)), 1)
    if len(z) <= k:
        return float(abs(z[-1] - z[0]) / max(s[-1] - s[0], 1e-9))
    return float(np.max(np.abs(z[k:] - z[:-k]) / (s[k:] - s[:-k])))


def stats(s: np.ndarray, p: Profile) -> ProfileStats:
    dz = np.diff(p.z)
    resid = (p.z_raw - p.z)[~p.filled & np.isfinite(p.z_raw)]
    step = s[1] - s[0] if len(s) > 1 else 1.0
    return ProfileStats(
        length_m=float(s[-1]),
        z_min=float(p.z.min()),
        z_max=float(p.z.max()),
        ascent_m=float(dz[dz > 0].sum()),
        descent_m=float(-dz[dz < 0].sum()),
        max_grade_10m=_windowed_grade(s, p.z, 10.0),
        max_grade_50m=_windowed_grade(s, p.z, 50.0),
        mean_abs_grade=float(np.mean(np.abs(p.grade))),
        rms_residual_m=float(np.sqrt(np.mean(resid**2))) if len(resid) else 0.0,
        filled_m=float(p.filled.sum() * step),
    )


def cross_slope(
    s: np.ndarray,
    z_left: np.ndarray,
    z_right: np.ndarray,
    half_widths: np.ndarray,
    *,
    cutoff_m: float = 60.0,
    clamp: float = 0.08,
) -> np.ndarray:
    """Cross-fall from heights sampled either side of the road. Positive = left edge higher."""
    raw = (z_left - z_right) / (2 * half_widths)
    ok = np.isfinite(raw)
    if ok.sum() < 4:
        return np.zeros_like(s)
    raw = np.where(ok, raw, np.interp(s, s[ok], raw[ok]))
    smooth = make_smoothing_spline(s, raw, lam=lam_for_cutoff(cutoff_m))(s)
    return np.clip(smooth, -clamp, clamp)


# ----- a line drawn beside the road --------------------------------------------------------------------------

OFF_ROAD_STEP_M = 5.0  # cross-sections this far apart
OFF_ROAD_REACH_M = 20.0  # sampled this far either side of the line, every metre
OFF_ROAD_FALL = 0.20  # cross-fall over the road strip's width about the line above which it isn't on a road
OFF_ROAD_MIN_M = 30.0  # shorter stretches may be the road's own ground (a driveway cutting, a culvert headwall)...
OFF_ROAD_CLIP_M = 10.0  # ...but from this long, the line clips a bank if...
OFF_ROAD_CLIP_GAIN_M = 1.0  # ...the way beside it is this much less uneven (`_unevenness`): a false hump of 0.5 m
OFF_ROAD_WORSE_M = 1.0  # a way beside the line this much more uneven than the line isn't the road: a terrace
OFF_ROAD_PAD_M = 15.0
OFF_ROAD_JOIN_M = 35.0  # past the pad, how much further along the road's own heights are looked for, either end
# A road strip is 2 x half + 1 one-metre samples across, where half is the road's width halved, in whole metres
# (`strip_half`): 7 samples on a 6.4 m road (as before widths were known), 5 on a 4.0-5.9 m one. So on any road
# 4 m or wider the strip's outer samples fall on the road, and a narrow road's strip isn't asked to be flat over
# the batter beside it. Never fewer than STRIP_MIN_HALF_M either side. STRIP_HALF_M is used where no width is given.
STRIP_HALF_M = 3.0
STRIP_MIN_HALF_M = 2  # 5 samples, 4 m between the outer two
STRIP_MAX_FALL = 0.15  # a strip falls no more than this across: a bend's superelevation, and the DEM's rounding...
STRIP_MAX_RMS_M = 0.1  # ...and is this flat
# Which strip is the road, if any (`_road_path`): the one that carries on from the road's own heights at either end of
# the stretch with the least climbing and falling on the way. The prices, in metres of climb:
HOLLOW_MAX_RMS_M = 0.5  # a cutting's floor or a bank's top that the DEM has rounded: level across, but not flat...
HOLLOW_COST = 4.0  # ...so each metre of its residual costs this much
FALL_COST = 6.0  # times its cross-fall squared: 0.06 at 10%. The line itself may be the road at any: 1.5 at 50%
STEEP_GRADE, STEEP_COST = 0.20, 2.0  # for each metre it climbs or falls more than this grade would
STRIP_AWAY_COST = 0.01  # for each metre it lies from the line, at each cross-section
STRIP_SHIFT_COST = 0.15  # for each metre it moves across between cross-sections: the line runs beside its road
STRIP_SKIP_COST = 0.5  # for each cross-section it's not found at
STRIP_GAP = 30  # cross-sections it may be missing at in a row...
STRIP_END_GAP = 4  # ...and at either end
STRIP_AIR_M = 3.0  # where it's missing it's no higher over the ground in reach than this, and no deeper under it: not on a
# bridge or in a tunnel. A road in Victoria's hills went on for 130 m from one side of a valley to the other, 8 m in the air


def strip_half(width) -> np.ndarray:
    """Whole metres either side of a road strip's centre, for a road this wide."""
    return np.maximum(np.floor(np.asarray(width, float) / 2), STRIP_MIN_HALF_M).astype(int)


@dataclass
class RoadStrip:
    z: np.ndarray  # heights to profile: the strip's where one was found, else the line's own
    off_road: np.ndarray  # stations whose line runs up a steep slope beside the road
    coarse: np.ndarray  # off-road stations with no strip to use: profile them like a coarse DEM
    strip_offset: np.ndarray  # metres to the strip (+ = left), NaN where none was used

    @classmethod
    def own(cls, z: np.ndarray) -> RoadStrip:
        """The line's own heights all along."""
        n = len(z)
        return cls(np.asarray(z, dtype=float).copy(), np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan))


def road_strip_heights(s: np.ndarray, xy: np.ndarray, heading: np.ndarray, sample, z_raw: np.ndarray,
                       fine: np.ndarray, width: np.ndarray | None = None,
                       roofed: np.ndarray | None = None, bridge: np.ndarray | None = None) -> RoadStrip:
    """Where the mapped line runs up a cutting or embankment beside the road, the road's own height.

    OSM's line can sit 10 m or more off the road. On a LiDAR DEM it then reads the batter above or below
    the road: the Esperance Coast Road's line ran 9-14 m up a 25-59% slope for 360 m, its heights up to
    5.3 m too high, with a 79 m sag and a 22% pinch the road doesn't have. The road is a flat strip
    within a few metres of the line.

    `width` is the road's width as mapped at each station; it sets the strip's width (`strip_half`: +-3 m on a
    6.4 m road, +-2 m on a 4-5.9 m one). Without it every strip is +-STRIP_HALF_M.

    `roofed` marks the stations in a tunnel. The DEM shows the ground over it there, so the road isn't looked for in
    it, nor joined to its heights: a ramp down to a portal in Sydney climbed 17 m to the street above. `bridge` marks
    those on the route's own bridges, whose DEM is the gully's (rule 6).

    On fine (LiDAR) stations only:
    1. Every OFF_ROAD_STEP_M, find where the cross-fall over the strip's width about the line exceeds
       OFF_ROAD_FALL, in stretches of OFF_ROAD_MIN_M or more, padded by OFF_ROAD_PAD_M.
    2. Look for strips within OFF_ROAD_REACH_M: the road's width across, falling under STRIP_MAX_FALL, with
       residuals under STRIP_MAX_RMS_M, or HOLLOW_MAX_RMS_M at a price: a 5 m DEM rounds a cutting's floor.
    3. There are often several: the terrace at the top of a batter lies as flat as the road at its foot, and so does
       the river below. The road is the one that joins the road's own heights either end of the stretch
       (OFF_ROAD_JOIN_M further along) with no more climbing and falling than it must (`_road_path`). Until 27 Dec
       2026 it was the nearest, on the side most of them were on: Brown Street in Kiama climbed 11 m out of its
       cutting and fell back at 40%. Its heights replace the line's, interpolated between cross-sections.
    4. A stretch with too few strips on that way (under a third of its cross-sections) stays as it is but is marked
       `coarse`, to be profiled like a coarse DEM: harder smoothing and the grade cap. So is OFF_ROAD_MIN_M or more
       within a stretch where the way is the line itself: it's on a bank with no road in reach, and its heights as
       they are put 2 m rises along Lady Wakehurst Drive that aren't there. And so is a stretch whose way is
       OFF_ROAD_WORSE_M more uneven than the line's own heights (`_unevenness`). Where a road narrower than mapped lies
       sunk between two banks, its floor is too narrow for a strip: a road that climbs an even 7% between the vineyard
       terraces of the Kaiserstuhl went 4 m up onto one at 24%, and back. Ways that are the road are more even.
    5. Under OFF_ROAD_MIN_M between two such stretches is `coarse` too. The line is on the hillside either side
       of it, and pinning both to a reading or two there bent Macquarie Pass to 36% on a 5 m DEM.
    6. A stretch of OFF_ROAD_CLIP_M or more, but under OFF_ROAD_MIN_M, may be the road's own, or its line may clip a
       bank. It takes the strip beside it only where that way is OFF_ROAD_CLIP_GAIN_M less uneven than the line's own
       heights, and is never `coarse`. Not beside a bridge: its gully's banks are as steep. Nor at the route's own
       end or a tunnel's: with no height there to come back to, any way beside the line is even. One ran on along a
       terrace into a pit 6.6 m deep, under a new street that climbs to the route's end.
    """
    n = len(s)
    out = RoadStrip.own(z_raw)
    roofed = np.zeros(n, bool) if roofed is None else np.asarray(roofed, bool)
    fine = fine & ~roofed
    bridge = np.zeros(n, bool) if bridge is None else np.asarray(bridge, bool)
    if n < 2 or not fine.any():
        return out
    step = float(s[1] - s[0])
    idx = np.arange(0, n, max(int(round(OFF_ROAD_STEP_M / step)), 1))
    offsets = np.arange(-OFF_ROAD_REACH_M, OFF_ROAD_REACH_M + 0.5, 1.0)
    left = np.column_stack([-np.sin(heading[idx]), np.cos(heading[idx])])
    pts = xy[idx, None, :] + left[:, None, :] * offsets[None, :, None]
    h = np.asarray(sample(pts[..., 0].ravel(), pts[..., 1].ravel()), dtype=float).reshape(len(idx), len(offsets))
    ground = np.column_stack([np.fmin.reduce(h, axis=1), np.fmax.reduce(h, axis=1)]) + [-STRIP_AIR_M, STRIP_AIR_M]
    half = np.full(len(idx), int(STRIP_HALF_M)) if width is None else strip_half(np.asarray(width)[idx])
    fall = np.full(len(idx), np.nan)
    for hw in np.unique(half):
        rows, near = half == hw, np.abs(offsets) <= hw
        fall[rows] = np.abs(_slopes(offsets[near], h[rows][:, near]))
    steep = (fall > OFF_ROAD_FALL) & fine[idx]
    flagged, clips = np.zeros((2, n), bool)  # off the road, and perhaps off it (rule 6)
    for a, b in _runs(steep):
        lo, hi = s[idx[a]], s[idx[b - 1]]
        long = hi - lo + OFF_ROAD_STEP_M
        if long >= OFF_ROAD_CLIP_M:
            mask = flagged if long >= OFF_ROAD_MIN_M else clips
            mask |= (s >= lo - OFF_ROAD_PAD_M) & (s <= hi + OFF_ROAD_PAD_M)
    flagged &= fine
    clips &= fine
    out.off_road = flagged
    more = int(round(OFF_ROAD_JOIN_M / step))

    def joined(mask):
        return (np.convolve(mask, np.ones(2 * more + 1), "same") > 0) & fine

    def joined_on(z, ends):  # the step onto a terrace is between the road's own height and the way's first
        return np.r_[ends[0], z, ends[1]][1 - np.isfinite(ends[0]): len(z) + 1 + np.isfinite(ends[1])]

    near = joined(flagged)
    clips = joined(clips) & ~near  # the road is looked for beside those near a longer one with it
    for a, b in [*_runs(near), *_runs(clips)]:
        sel = np.flatnonzero((idx >= a) & (idx < b))
        ends = (z_raw[a - 1] if a and not roofed[a - 1] else np.nan,
                z_raw[b] if b < n and not roofed[b] else np.nan)
        # The line itself comes first among each cross-section's strips.
        own = [[0.0, z_raw[idx[j]], FALL_COST * fall[j] ** 2] for j in sel]
        rows, picked = _road_path([np.vstack([[o] if np.isfinite(o).all() else np.zeros((0, 3)),
                                              _strips(offsets, h[j], int(half[j]))]) for o, j in zip(own, sel)], ends,
                                  np.where(bridge[idx[sel], None] | roofed[idx[sel], None], [-np.inf, np.inf], ground[sel]))
        beside = picked[:, 0] != 0.0
        # The way's heights, from the road's own at one end to those at the other.
        at = way_s = s[idx[sel[rows]]]
        way_z = picked[:, 1]
        if np.isfinite(ends[0]):
            way_s, way_z = np.r_[s[a - 1], way_s], np.r_[ends[0], way_z]
        if np.isfinite(ends[1]):
            way_s, way_z = np.r_[way_s, s[b]], np.r_[way_z, ends[1]]
        line = z_raw[idx[sel]]
        way = np.interp(s[idx[sel]], way_s, way_z) if beside.any() else line
        if clips[a]:  # the line's own ground may be the road here: only for a clearly gentler way
            if (bridge[a:b].any() or not beside.any() or not np.isfinite([*ends, *line]).all()
                    or _unevenness(line) - _unevenness(way) < OFF_ROAD_CLIP_GAIN_M):
                continue
        # Enough of them, and not up on a terrace: use them. Otherwise profile it as coarse.
        elif (beside[flagged[idx[sel[rows]]]].sum() < max(3, flagged[idx[sel]].sum() // 3)
                or _unevenness(joined_on(way, ends)) - _unevenness(joined_on(line, ends)) > OFF_ROAD_WORSE_M):  # not at a gap
            out.coarse[a:b] = flagged[a:b]
            continue
        stations = np.arange(a, b)
        # Between two cross-sections where the road is the line itself, the line's own heights stay.
        k = np.clip(np.searchsorted(at, s[stations], side="right") - 1, 0, len(at) - 1)
        off = beside[k] | beside[np.minimum(k + 1, len(at) - 1)]
        out.z[stations[off]] = np.interp(s[stations[off]], way_s, way_z)
        out.strip_offset[stations[off]] = np.interp(s[stations[off]], at, picked[:, 0])
        # The rest are on the line itself. Where that's steep across for long, it's on a bank with no road in reach.
        for i, j in _runs(flagged[stations] & ~off):
            if (j - i) * step >= OFF_ROAD_MIN_M:
                out.coarse[stations[i:j]] = True
    for a, b in _runs(~out.coarse):
        if a > 0 and b < n and s[b - 1] - s[a] + step < OFF_ROAD_MIN_M:
            out.coarse[a:b] = True
            out.strip_offset[a:b] = np.nan
    return out


def _unevenness(z: np.ndarray) -> float:
    """How far evenly spaced heights climb and fall about the straight grade from the first to the last: twice a hump's
    height, on the level or on a hill."""
    step = np.diff(z)
    return float(np.abs(step - step.mean()).sum()) if len(step) else 0.0


def _strips(offsets: np.ndarray, h: np.ndarray, half: int) -> np.ndarray:
    """The strips along one cross-section that could be a road's: the offset of each one's middle, its height there and
    the price of being on it (`_road_path`)."""
    w = 2 * half + 1
    x = np.arange(w) - half
    windows = np.lib.stride_tricks.sliding_window_view(h, w)
    slope, mean = _slopes(x, windows), windows.mean(axis=1)
    rms = np.sqrt(np.mean((windows - mean[:, None] - slope[:, None] * x) ** 2, axis=1))
    at = offsets[half: len(offsets) - half]
    ok = (np.abs(slope) < STRIP_MAX_FALL) & (rms < HOLLOW_MAX_RMS_M) & (at != 0)  # False at a gap in the DEM (NaN)
    price = FALL_COST * slope ** 2 + STRIP_AWAY_COST * np.abs(at) + np.where(rms > STRIP_MAX_RMS_M, HOLLOW_COST * rms, 0.0)
    return np.column_stack([at, mean, price])[ok]


def _road_path(strips: list[np.ndarray], ends: tuple[float, float], ground: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The way along the stretch from the height at one end to that at the other (NaN: the route's own end, where any
    height will do) through one strip of each cross-section (`strips`: offset, height and price, rows (m, 3)) that
    costs the least: its strips' prices, its climbing and falling, and its moves across. Where it's missing at some, it
    goes straight on past them, between the lowest and the highest that a road can lie there (`ground`, rows (2)).
    Returns the cross-sections it's on and its strips there, (k, 3)."""
    n = len(strips)
    cost = [np.full(len(c), np.inf) for c in strips]
    back: list[list] = [[None] * len(c) for c in strips]
    for j, c in enumerate(strips):
        if not len(c):
            continue
        if j <= STRIP_END_GAP:
            cost[j] = np.nan_to_num(np.abs(c[:, 1] - ends[0])) + STRIP_SKIP_COST * j
        for i in range(max(j - STRIP_GAP - 1, 0), j):
            if not len(strips[i]):
                continue
            climb = np.abs(c[:, None, 1] - strips[i][None, :, 1])
            step = (cost[i] + climb + STEEP_COST * np.maximum(climb - STEEP_GRADE * OFF_ROAD_STEP_M * (j - i), 0.0)
                    + STRIP_SHIFT_COST * np.abs(c[:, None, 0] - strips[i][None, :, 0]) + STRIP_SKIP_COST * (j - i - 1))
            if i < j - 1:  # the heights here that a straight way from each strip there can come to
                part = (np.arange(i + 1, j) - i) / (j - i)
                low, high = ((ground[i + 1:j, side] - strips[i][:, None, 1]) / part + strips[i][:, None, 1] for side in (0, 1))
                step[(c[:, None, 1] < np.fmax.reduce(low, axis=1)) | (c[:, None, 1] > np.fmin.reduce(high, axis=1))] = np.inf
            k = step.argmin(axis=1)
            best = step[np.arange(len(c)), k]
            for m in np.flatnonzero(best < cost[j]):
                cost[j][m], back[j][m] = best[m], (i, int(k[m]))
        cost[j] = cost[j] + c[:, 2]
    last = None
    for j in range(max(n - STRIP_END_GAP - 1, 0), n):
        if len(strips[j]):
            whole = cost[j] + np.nan_to_num(np.abs(strips[j][:, 1] - ends[1])) + STRIP_SKIP_COST * (n - 1 - j)
            m = int(whole.argmin())
            if np.isfinite(whole[m]) and (last is None or whole[m] < last[0]):
                last = float(whole[m]), (j, m)
    way = []
    at = last[1] if last else None
    while at is not None:
        way.append(at)
        at = back[at[0]][at[1]]
    way.reverse()
    return np.array([j for j, _ in way], int), np.array([strips[j][m] for j, m in way]).reshape(-1, 3)


# ----- what the line has and the road doesn't -----------------------------------------------------------------

# A line can keep to its road's edge without running up a bank: too level across for `road_strip_heights`, but it dips
# wherever the edge has slumped. On the Remutaka Hill State Highway 2's line runs 5 m outside the road's middle and
# fell 1.3 m in 30 m where the road falls 0.4 m: 0.2 g at 100 km/h, and three times that at the speed AI cars reach.
JOLT_G = 0.15  # a place pulling more than this at its road's own speed (`mend_speed`) is looked at...
JOLT_SHARE = 0.5  # ...and takes the road's shape beside the line if that pulls no more than this share of it
JOLT_REACH_M = 6  # how far beside: the line is on the road's edge, not on something else
JOLT_PAD_M = 50.0  # how far either side of the place
JOLT_EVEN_G = 0.03  # a strip further from the line must be better than a nearer one by this
ROAD_END_M = 15.0  # `level_ends`: a pit or a bank this near the route's own end...
ROAD_END_BREAK = 0.25  # ...where the grade changes by this within...
ROAD_END_SPAN_M = 4.0
ROAD_END_TREND_M = 20.0  # from the road's grade over this


def even_beside(s: np.ndarray, xy: np.ndarray, heading: np.ndarray, sample, ground: np.ndarray, prof: Profile,
                speed: np.ndarray, where: np.ndarray, width: np.ndarray) -> np.ndarray:
    """`ground` with the jolts only the line has taken out: `ground` itself where there are none.

    Where `prof` pulls more than JOLT_G at `speed` (m/s, per station) within `where`, the road is looked for beside the
    line: a strip as wide as the road (`strip_half`), a fixed distance from the line within JOLT_REACH_M, that lies as
    level and as flat across as a road does at every OFF_ROAD_STEP_M for JOLT_PAD_M either side. If the road's profile
    there pulls JOLT_SHARE of the jolt or less, the stretch takes its shape, let into the line's own profile at both
    ends. A real dip or crest is in every strip, so it stays."""
    n = len(s)
    out = np.asarray(ground, dtype=float).copy()
    step = float(s[1] - s[0]) if n > 1 else 1.0
    pull = np.abs(vertical_g(s, prof.z, speed)) if n > 1 else np.zeros(n)
    bad = (pull > JOLT_G) & where
    if not bad.any():
        return out
    near = distance_transform_edt(~bad) * step <= JOLT_PAD_M
    margin = int(round(DEFAULT_CUTOFF_M / step))
    for a, b in _runs(near):
        if a == 0 or b == n or not where[a:b].all():
            continue
        idx = np.unique(np.r_[np.arange(a, b, max(int(round(OFF_ROAD_STEP_M / step)), 1)), b - 1])
        half = int(strip_half(np.asarray(width)[idx]).max())
        offsets = np.arange(-JOLT_REACH_M - half, JOLT_REACH_M + half + 1, dtype=float)
        left = np.column_stack([-np.sin(heading[idx]), np.cos(heading[idx])])
        pts = xy[idx, None, :] + left[:, None, :] * offsets[None, :, None]
        h = np.asarray(sample(pts[..., 0].ravel(), pts[..., 1].ravel()), dtype=float).reshape(len(idx), len(offsets))
        x = np.arange(2 * half + 1) - half
        windows = np.lib.stride_tricks.sliding_window_view(h, len(x), axis=1)
        slope = np.column_stack([_slopes(x, windows[:, k]) for k in range(windows.shape[1])])
        mean = windows.mean(axis=2)
        rms = np.sqrt(np.mean((windows - mean[..., None] - slope[..., None] * x) ** 2, axis=2))
        road = ((np.abs(slope) < STRIP_MAX_FALL) & (rms < STRIP_MAX_RMS_M)).all(axis=0)  # False at a gap (NaN)
        at = offsets[half: len(offsets) - half]
        lo, hi = max(a - margin, 0), min(b + margin, n)
        best, most = None, JOLT_SHARE * float(pull[a:b].max())
        for k in np.argsort(np.abs(at), kind="stable"):
            if at[k] == 0 or not road[k]:
                continue
            z = prof.z[lo:hi].copy()
            way = np.interp(s[a:b], s[idx], mean[:, k])
            z[a - lo:b - lo] = way + np.interp(s[a:b], [s[a], s[b - 1]], [prof.z[a] - way[0], prof.z[b - 1] - way[-1]])
            smooth = smooth_profile(s[lo:hi], z, np.zeros(hi - lo, dtype=bool)).z
            pulls = float(np.abs(vertical_g(s[lo:hi], smooth, speed[lo:hi])).max())
            if pulls <= most:
                best, most = z[a - lo:b - lo], pulls - JOLT_EVEN_G
        if best is not None:
            out[a:b] = best
    return out


def level_ends(s: np.ndarray, ground: np.ndarray, where: np.ndarray) -> np.ndarray:
    """`ground` with the road's own grade carried on to the route's ends, where the last ROAD_END_M hold a pit or a bank.

    A gully with a culvert in it is a notch in a bare-earth DEM. Along the road `narrow_dips` bridges one, since the
    ground comes back up; a route that ends over it ran down into it, at 15% on the Remutaka Hill. No road's grade
    changes by ROAD_END_BREAK within ROAD_END_SPAN_M. Only for a route with ends, and an end within `where`."""
    out = np.asarray(ground, dtype=float).copy()
    n = len(s)
    if n < 3:
        return out
    step = float(s[1] - s[0])
    span, reach, trend = (max(int(round(m / step)), 1) for m in (ROAD_END_SPAN_M, ROAD_END_M, ROAD_END_TREND_M))
    if n < reach + trend + 1:
        return out
    for way in (slice(None), slice(None, None, -1)):  # the route's end, then its start
        z, ok = out[way], where[way]  # views: writing to z writes to `out`
        for i in range(n - reach, n - span):
            if not ok[i:].all() or not np.isfinite(z[i - trend:]).all():
                continue
            grade = np.polyfit(np.arange(-trend, 1) * step, z[i - trend:i + 1], 1)[0]
            if abs((z[i + span] - z[i]) / (span * step) - grade) > ROAD_END_BREAK:
                z[i + 1:] = z[i] + grade * step * np.arange(1, n - i)
                break
    return out


def _slopes(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Least-squares slope of each row of h against x (NaN rows give NaN)."""
    xc = x - x.mean()
    return ((h - h.mean(axis=1, keepdims=True)) * xc).sum(axis=1) / (xc ** 2).sum()
