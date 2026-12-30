"""The AI driving line, `ai/fast_lane.ai` (version 7): a racing line across the road's full width.

Layout (little-endian), as read by Content Manager's AcTools:

    int32 version=7, int32 pointCount N, int32 lapTime=0, int32 sampleCount=0
    N x { f32 pos[3], f32 cumulativeLength, int32 id }
    int32 extraCount=N
    N x 18 f32 { speed, gas, brake, obsoleteLatG, radius, sideLeft, sideRight, camber,
                 direction, normal[3], length, forward[3], tag, grade }
    int32 hasGrid=0  (the game builds and caches the grid itself)

The line takes the bends out-in-out over the whole road, as on a closed road (`racing_line`), and keeps to
the centreline over the grid and from just before the finish to its end. Its points are about 5 m apart along
the line itself (`AI_POINT_SPACING_M`), each 0.4 m above the road surface where it stands, crown and banking
included. The game casts a ray down from each point to find the surface, and points on the surface crashed
it in an open-source generator's testing. Speeds are m/s from a grip-limited profile on the line's own
curvature, with forward (acceleration) and backward (braking) passes, so the AI brakes before bends instead
of in them, and braking shares the grip with cornering, so it slows before a bend tightens; the profile is
worked out every metre and read at each point. The racing line's margin from the edges is set from the same
profile without the V_MAX cap (`racing_line.edge_margin`), since AC's AI doesn't keep to our speeds, so the
line is solved again once they're known. sideLeft and sideRight are the distances from the line to each road edge: Content Manager draws the road's outline from them
(AcTools.Render's AiLaneObject).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from mapcreator.core import racing_line
from mapcreator.core.furniture import CAM_SIDE_FRICTION
from mapcreator.core.layout import (AI_END_SHORT_M, AI_GRAVEL_PACE, AI_RUNOFF_RAMP, AI_STOP_AFTER_FINISH_M,
                                   AI_STOP_BEFORE_BOARD_M, GATE_FROM_END_M, LAP_BEND_OVER_M, LAP_FREE_M_S, RoadModel,
                                   quick_car)
from mapcreator.core.scene import LocalFrame

LIFT_M = 0.4
END_INSET_M = 1.5
MU = 1.05
G = 9.81
V_MAX = 36.0  # m/s, about 130 km/h
# A road banked into its bend by more than this (rise per metre) is a speedway's: a public road's is 0.1 at the most, and
# a circuit's is held to 0.18.
BANKED_FROM = 0.2
BRAKE = 8.0  # m/s^2: the straight-line braking the speed profiles plan with on a level road
EXTRA_FIELDS = 18
# Between the points written to fast_lane.ai. AC measures its spline from the points in float32, and the
# rounding inflates the length it measures by about 1/spacing^2: on Lyell Highway (63 km, reaching 21.7 km
# from the local origin) 1 m points made it 32.8% long, 2 m 8.8%, 5 m 1.3% and 10 m 0.3% (in game, 4 Nov).
# Every spline fraction (the run-off hints, AC's progress) moved with it. 10 m points cut a chord 0.8 m inside
# a 15 m hairpin; at 5 m the AI drove Lyell's 15.8 m and 13.9 m hairpins within 1.0 m of the line.
AI_POINT_SPACING_M = 5.0
PROFILE_M = 1.0  # speeds, gas, brake, radius and grade are worked out this finely, then read at each point
FINE_M = 0.25  # the line is traced this finely to measure its length and curvature
SMOOTH_M = 2.0  # curvature and grade are smoothed over this many metres


@dataclass
class AiLine:
    pos: np.ndarray  # (n, 3) AC axes
    length: np.ndarray  # cumulative metres
    extra: np.ndarray  # (n, 18)
    # Not in the file: where each point stands on the road, for the track stage and the tests.
    station: np.ndarray | None = None  # metres along the centreline
    offset: np.ndarray | None = None  # metres left of the centreline (+) or right (-)
    centre_radius: np.ndarray | None = None  # the centreline's radius there, as extra field 4 is the line's
    # Each early apex the line keeps room for (`_racing`), as (start, end, least radius, short of room) in metres
    # along the line; short where the road couldn't give EXIT_CLEARANCE_M, which then gets a hint (`exit_hints`).
    exits: list[tuple[float, float, float, bool]] | None = None

    @property
    def lap(self) -> float:
        """A circuit's whole lap along the line: to its last point, and on to its first again."""
        return float(self.length[-1] + self.extra[-1, 12])


def radius_of(curvature: np.ndarray, step: float = PROFILE_M) -> np.ndarray:
    """The radius AC is given (extra field 4) from curvature sampled `step` metres apart: |curvature| smoothed over
    SMOOTH_M, capped at 1,000 m."""
    return np.minimum(1.0 / np.maximum(gaussian_filter1d(np.abs(curvature), SMOOTH_M / step), 1e-6), 1000.0)


def road_radius(road: RoadModel, *, end_short_m: float = END_INSET_M) -> tuple[np.ndarray, np.ndarray]:
    """The centreline's radius every PROFILE_M over the AI line's stretch (END_INSET_M from the layout's start to
    `end_short_m` before its end), as distances along the road and radii. This is the road's bend, which the route
    check judges (`validate.bend_checks`), not the racing line's; it's the radius main's centreline AI line carried
    at the same stations. On a circuit, the whole lap from the layout's start."""
    if road.closed:
        d = np.arange(0.0, road.length, PROFILE_M)
        return d, radius_of(np.interp(d, road.d, road.curvature))
    d = np.arange(END_INSET_M, road.length - end_short_m, PROFILE_M)
    return d, radius_of(np.interp(d, road.d, road.curvature))


def speed_profile(d: np.ndarray, curvature: np.ndarray, grade: np.ndarray, v_max: float = V_MAX, *,
                  mu: float = MU) -> np.ndarray:
    """Speeds (m/s) at distances `d`, PROFILE_M apart, along a line of the given curvature and grade, never over
    `v_max`, for a car with `mu` g of grip.

    Grip-limited in the bends, then a forward pass for acceleration and a backward pass for braking. Braking
    shares the tyres' grip with cornering (a friction ellipse: mu G turning, BRAKE braking): turning at
    lateral acceleration a, a car can brake at only sqrt(1 - (a / (mu G))^2) of its straight-line rate. So
    where a bend tightens, the line slows before it, while there's still grip to spare, instead of arriving at
    the grip limit for the radius it's on and needing to brake for the tighter one ahead with none left (#50).
    Acceleration is limited by traction alone, as before: AC's AI sets its own throttle."""
    radius = radius_of(curvature)
    grip = mu * G
    # Plain lists: these loops index one element at a time, which numpy arrays make several times slower.
    v = np.minimum(np.sqrt(grip * radius), v_max).tolist()
    ds, r, gr = np.diff(d).tolist(), radius.tolist(), np.asarray(grade, dtype=float).tolist()
    for i in range(1, len(v)):  # traction-limited acceleration, harder uphill
        a = max(4.5 - G * gr[i], 0.8)
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a * ds[i - 1]))
    for i in range(len(v) - 2, -1, -1):  # braking, easier uphill, less in a bend
        lateral = min(v[i + 1] ** 2 / r[i], grip)
        b = max(BRAKE + G * gr[i], 3.0) * math.sqrt(1.0 - (lateral / grip) ** 2)
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * b * ds[i]))
    return np.array(v)


def spline_fraction(length: float, *, end_short_m: float = AI_END_SHORT_M, line: AiLine | None = None):
    """Distance along a layout of `length` metres to a fraction of its AI spline (0 at the start of the line, 1 at
    its end): the space every hint is written in. Given the `line`, the fractions are of its own length: a racing
    line is shorter than the road, so a place on the road falls at a later fraction of it."""
    first, last = END_INSET_M, length - end_short_m
    span = max(last - first, 1.0)

    def frac(d: float) -> float:
        if line is None or line.station is None:
            return (d - first) / span
        return float(np.interp(d, line.station, line.length) / max(line.length[-1], 1.0))

    return frac


def gravel_hints(unsealed, length: float, finish: float, *, end_short_m: float = AI_END_SHORT_M,
                 pace: float = AI_GRAVEL_PACE, line: AiLine | None = None) -> list[tuple[float, float, float]]:
    """The AI's pace over unsealed road, as one (start, end, pace) section per run, in the run-off hints'
    fractions (`spline_fraction`). `unsealed` is the runs as (from, to) metres along the layout, apart from each
    other, at `pace`; or (from, to, its own pace), as a dirt run is (`layout.AI_DIRT_PACE`). Each is cut to the AI
    line's start and to the finish: from the finish on, the run-off ramp sets the
    pace (`runoff_hints`), so the two never overlap, and a run that's all after the finish gets none. A run under
    `section.MIN_SURFACE_RUN_M` was already merged into its neighbours (`section.settle`); only the cut at the
    finish can leave one shorter."""
    frac = spline_fraction(length, end_short_m=end_short_m, line=line)
    out = []
    for run in sorted(unsealed):
        a, b = max(run[0], END_INSET_M), min(run[1], finish)
        if b > a:
            out.append((frac(a), frac(b), run[2] if len(run) > 2 else pace))
    return out


def pace_hints(length: float, finish: float, *, unsealed=(), bends=(), end_short_m: float = AI_END_SHORT_M,
               line: AiLine | None = None, stop_board: float | None = None) -> list[tuple[float, float, float]]:
    """Every hint for a layout, in order along its spline: AI_GRAVEL_PACE over its unsealed runs up to the finish
    (`gravel_hints`) and the risky bends' hints (`bend_hints`, which need the `line`), then the ramp over the
    run-off (`runoff_hints`). Where a bend's hint and the gravel's overlap, the lower pace holds there: the two are
    never applied on top of each other. Up to the finish only, as the gravel's. With no unsealed road and no risky
    bend, the run-off ramp alone, exactly as before gravel had hints. `stop_board`: where the layout's STOP board
    stands, metres from its start, for the ramp to stop the AI at (`runoff_hints`)."""
    before = gravel_hints(unsealed, length, finish, end_short_m=end_short_m, line=line)
    if bends and line is not None:
        total = max(float(line.length[-1]), 1.0)
        cut = spline_fraction(length, end_short_m=end_short_m, line=line)(finish)
        steps = [(a / total, min(b / total, cut), p) for bend in bends for a, b, p in bend.sections(total)]
        before = lowest(before + [(a, b, p) for a, b, p in steps if b > a])
    return before + runoff_hints(length, finish, end_short_m=end_short_m, line=line, stop_board=stop_board)


def lowest(sections) -> list[tuple[float, float, float]]:
    """(start, end, pace) sections that may overlap, as sections that don't: the lowest pace wherever two overlap,
    and neighbours of the same pace joined. In order along the line."""
    cuts = sorted({x for a, b, _ in sections for x in (a, b)})
    out: list[tuple[float, float, float]] = []
    for a, b in zip(cuts, cuts[1:]):
        paces = [p for s0, s1, p in sections if s0 <= a and s1 >= b]
        if not paces:
            continue
        p = min(paces)
        if out and out[-1][1] == a and out[-1][2] == p:
            out[-1] = (out[-1][0], b, p)
        else:
            out.append((a, b, p))
    return out


def runoff_hints(length: float, finish: float, *, end_short_m: float = AI_END_SHORT_M,
                 ramp=AI_RUNOFF_RAMP, line: AiLine | None = None,
                 stop_board: float | None = None) -> list[tuple[float, float, float]]:
    """The AI's pace after the finish, as (start, end, pace) sections in fractions of its spline (0 at the start
    of the line, 1 at its end) for a layout of `length` metres with the finish at `finish`. Contiguous, from the
    finish to the end of the line, the pace falling section by section. A run-off too short for a section skips
    it. The stop (pace 0) starts no sooner than AI_STOP_AFTER_FINISH_M past the finish, so the AI crosses the gate.

    With a `stop_board` (where the layout's STOP board stands, metres from its start), the stop starts
    AI_STOP_BEFORE_BOARD_M before it instead, within those same bounds, and the sections before it end there: the AI
    brakes for the stop and halts at its start, so it halts at the board.

    Given the `line`, the fractions are of its own length (`spline_fraction`)."""
    frac = spline_fraction(length, end_short_m=end_short_m, line=line)
    last = length - end_short_m
    # The stop never starts before this, but always leaves it a stretch of line (the shortest run-off, 50 m, leaves 10).
    stop = min(finish + AI_STOP_AFTER_FINISH_M, last - AI_POINT_SPACING_M)
    if stop_board is not None:
        stop = min(max(stop_board - AI_STOP_BEFORE_BOARD_M, stop), last - AI_POINT_SPACING_M)
    out, start = [], finish
    for i, (before_end, pace) in enumerate(ramp):
        end = max(start, last - before_end)
        if stop_board is not None and pace != 0:
            end = max(start, min(end, stop))
        if i + 1 < len(ramp) and ramp[i + 1][1] == 0:
            end = stop if stop_board is not None else max(end, stop)
        if end > start:
            out.append((frac(start), frac(end), pace))
            start = end
    if out:
        out[-1] = (out[-1][0], 1.0, out[-1][2])
    return out


# Risky bends (#63). AC's AI picks its own corner speed from the line's radius and the car's grip, whatever our
# speed field says (#52): about 0.9 g in an Abarth 500, so 110-120 km/h in Lyell Highway's 109-135 m left-hander at
# 0.7 km (in game, 9 Nov). It doesn't allow for a crest, where the car goes light, or for a descent, where it must
# brake as it turns: that bend starts just over a crest and runs down an 8.5% grade with no banking, and on lap 1
# it put most of an 8-car field off the road. A hint is what the AI obeys, and in a bend it works (docs/ac-format.md).
# Nor does it allow for a crest in its braking zone: braking for a bend at the rate it counts on, with the tyres
# carrying only part of the car over the crest, it arrives faster than it planned (Lyell Highway reverse at 14.0 km,
# a 44-66 m bend 40 m past a 220-280 m crest and down 15%: all 8 cars off at 86-99 km/h, in game on 10 Nov).
BEND_GRIP = 0.9  # g: what AC's AI corners at on a level, unbanked bend, so the grip it counts on everywhere
BEND_TOP_KMH = racing_line.MARGIN_TOP_KMH  # the fastest the AI goes on a straight (#52)
# Hints act in bends: on the run-off the same hints slowed the AI to 12-15 km/h in bends of 19-210 m but did
# nothing on a straight of 287-1,000 m (in game, 4 Nov). So wider bends get none.
BEND_MAX_RADIUS_M = 250.0
# A bend gets a hint where the AI should drive slower than this share of its own corner speed for at least
# BEND_MIN_S. At a pace of 0.9 the grip left is 0.81 of what the AI counts on, 1.7 m/s^2 short at 0.9 g, and in a
# second that slides a car 0.84 m wide (a t^2 / 2): inside the 1.3 m the line's margin already keeps for the AI's
# own drift at speed (racing_line.EDGE_MARGIN_FAST_M less EDGE_MARGIN_M). A smaller or shorter shortfall moves it less.
BEND_TRIGGER = 0.9
BEND_MIN_S = 1.0
BEND_RAMP_M = 25.0  # a hint eases in and out in two steps this long either side, a third of the way each
BEND_EDGE_M = 20.0  # metres at each end of the line left out: the crest's derivatives aren't reliable there
# Never slower than the bend's advisory speed, the speed a curve warning sign gives an ordinary driver:
# v = sqrt(127 R (e + f)) km/h, with the side friction f the curve markers use. With no banking that's
# sqrt(0.35 / BEND_GRIP), 0.62 of the AI's own corner speed.
BEND_ADVISORY_FRICTION = CAM_SIDE_FRICTION


@dataclass(frozen=True)
class BendHint:
    """A bend where AC's AI would corner faster than the road allows, and the hint written for it. Distances are
    metres along the AI line itself (`AiLine.length`), where it's furthest over the grip left (`at`) and what it
    is short of there."""

    start: float  # the full pace holds from here...
    end: float  # ...to here, easing in before and out after (`sections`)
    pace: float
    at: float
    radius_m: float
    crest_radius_m: float  # inf where there's no crest
    descent: float  # the grade down, as a fraction (0 uphill)
    banking: float  # the road's banking into the bend, as a fraction; negative is banked away from it
    ai_kmh: float  # the AI's likely speed (`bend_paces`)
    road_kmh: float  # the speed the grip left allows at the car's speed
    car_kmh: float | None = None  # the car's speed there, over ai_kmh where a crest cut its braking (`arrival_speeds`)
    turning: bool = False  # the car has to brake for it while it turns (`entry_hints`): ai_kmh is then the car's
    # speed where it's furthest over, and road_kmh the corner speed there
    wide_m: float = 0.0  # over 0, a crest (at `at`) throws the car this far wide (`crest_hints`): ai_kmh is then the
    # car's speed over it, and road_kmh the speed the hint brings it down to there

    def sections(self, total: float | None = None) -> list[tuple[float, float, float]]:
        """(start, end, pace) in metres along the line: two steps in, the full pace, two steps out, within the
        line's `total` length."""
        p, r = self.pace, BEND_RAMP_M
        ease = [round(p + (1 - p) * k / 3, 2) for k in (2, 1)]
        out = [(self.start - 2 * r, self.start - r, ease[0]), (self.start - r, self.start, ease[1]),
               (self.start, self.end, p), (self.end, self.end + r, ease[1]), (self.end + r, self.end + 2 * r, ease[0])]
        hi = float("inf") if total is None else total
        return [(max(a, 0.0), min(b, hi), q) for a, b, q in out if min(b, hi) > max(a, 0.0) and q < 1]


def vertical_curvature(s: np.ndarray, height: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The line's vertical curvature (1/m; + is a sag, - a crest) every metre of `grid`, from its heights at
    distances `s`: smoothed over 10 m before and after, as the validator's crest check reads it."""
    h = uniform_filter1d(np.interp(grid, s, height), 10, mode="nearest")
    return uniform_filter1d(np.gradient(np.gradient(h, grid), grid), 10, mode="nearest")


def arrival_speeds(d: np.ndarray, planned: np.ndarray, grade: np.ndarray, crest: np.ndarray) -> np.ndarray:
    """The car's speed (m/s) at distances `d` where AC's AI plans the speeds `planned`, braking with the grip it
    actually has. Where the plan slows, the car brakes at the straight-line rate the plan counts on (BRAKE), times
    the share of the car the tyres carry over a crest, 1 - v^2 crest / G at the car's speed (`crest` in 1/m), plus
    g times the grade (uphill helps, downhill hinders), until it's back on the plan. With no crest that's as hard as
    the plan's own braking or harder, so it keeps to the plan exactly; over a crest in a braking zone it arrives
    faster than planned. It doesn't share that braking with cornering, as the plan does, so in a bend's entry it
    can catch the plan up: the overshoot is the least the crest costs."""
    v = np.asarray(planned, dtype=float).tolist()
    out = list(v)
    ds, gr, k = np.diff(d).tolist(), np.asarray(grade, dtype=float).tolist(), np.asarray(crest, dtype=float).tolist()
    for i in range(len(v) - 1):
        if out[i] > v[i + 1]:
            load = max(1.0 - out[i] ** 2 * k[i] / G, 0.0)
            b = max(BRAKE * load + G * gr[i], 0.0)
            out[i + 1] = max(math.sqrt(max(out[i] ** 2 - 2 * b * ds[i], 0.0)), v[i + 1])
    return np.array(out)


def bend_paces(line: AiLine, banking: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The pace a hint should hold the AI to, every PROFILE_M along the line (1 where it needs none), with what it
    comes from, as arrays by name. Read from the line as written to fast_lane.ai, so the validator works it out
    from the file exactly as the track stage did: its own radius, turn, grade and heights. `banking` is the road's
    rise to the left (+) or right beside each point, per metre across it, crown aside (`road_banking`); none is level.

    The AI's likely speed is a speed profile at BEND_GRIP up to BEND_TOP_KMH, with its braking and acceleration
    (`speed_profile`), so a bend it can't reach at its corner speed isn't counted. The car follows it, except that
    over a crest in a braking zone it brakes with less grip than the AI counts on and arrives faster
    (`arrival_speeds`). At the car's speed v the grip left is the AI's own BEND_GRIP g less what goes elsewhere: a
    crest takes load off the tyres, 1 - v^2 / (R_v g) of it (R_v the crest's vertical radius), and a descent takes
    g times its grade to hold the speed on the brakes; banking into the bend adds g times its fall. Against what the
    bend asks, v^2 / R, where the grip left falls short the car should be slower by the square root of the
    shortfall. A hint scales the speed the AI works out from the line's curvature, sqrt(BEND_GRIP g R), so the pace
    is the speed the grip allows over that corner speed; and where the car arrives faster than the AI planned, lower
    by as much again, since the AI's slower target leaves the car overshooting it in the same proportion. Where the
    car keeps to the plan, that's the AI's own speed and the pace exactly as it was. The unloading is reckoned at
    the car's speed before the hint slows it, which leaves a little in hand. Only in bends of up to
    BEND_MAX_RADIUS_M, and never below the curve's advisory speed (BEND_ADVISORY_FRICTION)."""
    s = np.asarray(line.length, dtype=float)
    grid = np.append(np.arange(0.0, s[-1], PROFILE_M), s[-1]) if len(s) > 1 else s.copy()
    radius = np.maximum(np.interp(grid, s, line.extra[:, 4]), 1.0)
    turn = np.sign(np.interp(grid, s, line.extra[:, 8]))
    grade = np.interp(grid, s, line.extra[:, 17])
    crest = np.maximum(-vertical_curvature(s, np.asarray(line.pos, dtype=float)[:, 1], grid), 0.0)
    descent = np.maximum(-grade, 0.0)
    into = np.zeros(len(grid)) if banking is None else -turn * np.interp(grid, s, banking)
    speed = speed_profile(grid, turn / radius, grade, v_max=BEND_TOP_KMH / 3.6, mu=BEND_GRIP)
    car = arrival_speeds(grid, speed, grade, crest)
    left = G * (BEND_GRIP * (1.0 - car ** 2 * crest / G) - descent + into)
    need = car ** 2 / radius
    road = car * np.sqrt(np.clip(left / need, 0.0, 1.0))
    corner = np.sqrt(BEND_GRIP * G * radius)
    floor = np.sqrt((np.maximum(into, 0.0) + BEND_ADVISORY_FRICTION) / BEND_GRIP)
    pace = np.where((radius <= BEND_MAX_RADIUS_M) & (left < need), np.maximum(road / corner * (speed / car), floor),
                    1.0)
    pace = np.minimum(pace, 1.0)
    edge = (grid < BEND_EDGE_M) | (grid > grid[-1] - BEND_EDGE_M)
    pace[edge] = 1.0
    return {"s": grid, "pace": pace, "speed": speed, "car": car, "road": road, "radius": radius, "crest": crest,
            "descent": descent, "banking": into}


def bend_hints(line: AiLine, banking: np.ndarray | None = None) -> list[BendHint]:
    """Every bend that needs a hint, in order along the line: those the AI would take faster than the road allows
    (`grip_hints`), those its cars still can't brake enough for while they turn, with those hints in place
    (`entry_hints`), and the crests that would still throw a turning car wide (`crest_hints`)."""
    found = grip_hints(line, banking)
    found = found + entry_hints(line, found, banking)
    return sorted(found + crest_hints(line, found, banking), key=lambda b: b.at)


def grip_hints(line: AiLine, banking: np.ndarray | None = None) -> list[BendHint]:
    """The bends where AC's AI would corner faster than the road allows (`bend_paces`), each with its hint: the
    pace held from where it first falls under BEND_TRIGGER to where it's back over it, if that lasts BEND_MIN_S at
    the car's speed. Where the car overshoots the AI's plan, that starts where it first comes into the bend faster
    than the grip allows, so the hint covers the bend from its entry. The pace is the lowest in that stretch,
    rounded down to 0.01. Stretches that close on each other stay apart here; `pace_hints` writes the lower pace
    where their ramps overlap."""
    b = bend_paces(line, banking)
    s, pace = b["s"], b["pace"]
    low = np.r_[False, pace < BEND_TRIGGER, False].astype(np.int8)
    out = []
    for i0, i1 in zip(np.flatnonzero(np.diff(low) == 1), np.flatnonzero(np.diff(low) == -1)):
        if np.sum(PROFILE_M / np.maximum(b["car"][i0:i1], 1.0)) < BEND_MIN_S:
            continue
        i = i0 + int(np.argmin(pace[i0:i1]))
        crest = float(b["crest"][i])
        out.append(BendHint(
            start=float(s[i0]), end=float(s[i1 - 1]), pace=math.floor(float(pace[i]) * 100 + 1e-9) / 100,
            at=float(s[i]), radius_m=float(b["radius"][i]), crest_radius_m=1.0 / crest if crest > 0 else math.inf,
            descent=float(b["descent"][i]), banking=float(b["banking"][i]), ai_kmh=float(b["speed"][i] * 3.6),
            road_kmh=float(b["road"][i] * 3.6), car_kmh=float(b["car"][i] * 3.6)))
    return out


# Braking while turning. In 315 logged races (Nov and Dec 2026) the AI kept to 1.0 g on its line, and braked for a
# tighter radius ahead as if turning, a crest and the slope cost no grip. Any one of them it gets away with. But where
# a bend tightens over a crest, the car is already at its corner speed when it should brake, with less weight on the
# tyres, and has almost nothing left to brake with: at McNamara Park the line closes from 257 to 41 m of radius in
# 80 m, just past a crest, and the cars came to the tight part at 1.3 times its corner speed and left the road. Of
# cars with nobody near, 0.2% ran past the edge in bends they took at under 1.15 of the corner speed, 1.6% at 1.15 to
# 1.2, 9% at 1.2 to 1.3 and 44% over that. So the AI's plan and the car behind it are followed along the line, and a
# bend is hinted where the car comes in ENTRY_TRIGGER over its corner speed. The figures below are the ones that came
# nearest the logged speeds (4 to 5 km/h off in the mean); `speed_profile`, which shares the grip as a careful driver
# would, was 10 km/h short of them.
ENTRY_PLAN_G = 1.0  # g: the corner speed the AI plans with
ENTRY_PLAN_BRAKE = 7.0  # m/s^2: the braking it plans with, whatever the slope, the crest or the turning
ENTRY_TYRE_G = 1.4  # g: what the tyres give at most, turning
ENTRY_BRAKE = 9.0  # m/s^2: the car's braking in a straight line with its whole weight on the tyres
# What the car gains on a level road, in m/s^2, by its speed in km/h: the median on the logged straights.
ENTRY_PULL_KMH = (50, 70, 90, 110, 130, 150, 170, 190, 210)
ENTRY_PULL = (3.11, 3.31, 2.06, 2.09, 1.57, 1.17, 0.80, 0.33, 0.0)
# The speed is held against the corner speed of the radius averaged over this length: the AI cuts across a shorter
# tight spot. Without the average the rule found a few more of the bends the cars left, and four times the clean ones.
ENTRY_MEAN_M = 50
# On the logged roads, 1.25 to 1.3 marks 0.5 to 0.7% of the unhinted bends. Cars ran a metre or more past the edge in
# 19 to 28% of the passes there, and in 1% of those in the rest.
ENTRY_TRIGGER = 1.28
ENTRY_AIM = 1.1  # a hint brings the car down to this: what it reaches in bends it holds without trouble
ENTRY_HELD = 1.02  # the hint covers the stretch where the car is this far over the corner speed of the radius there
# Banking counts only over this much, into the bend: the logged roads' bends had up to about as much, so the figures
# above hold it already. The Thunderdome's 24 degrees do count: 8 cars held its bends in game.
ENTRY_BANKING = 0.07
ENTRY_CREST_M = 2000.0  # a crest is named where its vertical radius is under this
ENTRY_REACH_M = 350.0  # the hint is worked out over this much of the line before it, and ENTRY_PAST_M after
ENTRY_PAST_M = 250.0


def entry_speeds(radius: np.ndarray, grade: np.ndarray, crest: np.ndarray, hint: np.ndarray, start: float = 0.0,
                 banked: np.ndarray | None = None) -> np.ndarray:
    """The speeds (m/s) AC's cars reach every PROFILE_M of a line of this `radius`, `grade` and `crest` (1/m), from
    `start`, with the AI's pace at `hint`. The AI plans to be at the corner speed of every radius, braking at
    ENTRY_PLAN_BRAKE for the next one. The car follows, braking with what turning and a crest leave the tyres, with
    `banked` the banking into the bend that helps them turn, as a fraction. A hint of h acts on the corner speed as
    its square root here: McNamara Park's 0.86 brought the cars to 0.92 of theirs. That came nearest for the logged
    hints under 0.75, and leaves the cars 1 to 3 km/h too fast above that."""
    plan = np.sqrt(ENTRY_PLAN_G * G * radius * hint)
    plan = np.minimum(plan, BEND_TOP_KMH / 3.6).tolist()
    r, gr, k = radius.tolist(), np.asarray(grade, dtype=float).tolist(), np.asarray(crest, dtype=float).tolist()
    e = [0.0] * len(r) if banked is None else banked.tolist()
    for i in range(len(plan) - 2, -1, -1):
        plan[i] = min(plan[i], math.sqrt(plan[i + 1] ** 2 + 2 * ENTRY_PLAN_BRAKE * PROFILE_M))
    pull = np.interp(np.arange(0.0, BEND_TOP_KMH + 1.0), ENTRY_PULL_KMH, ENTRY_PULL).tolist()
    v = min(start, plan[0])
    out = [v]
    for i in range(len(plan) - 1):
        aim = plan[i + 1]
        if v > aim:
            load = max(1.0 - v * v * k[i] / G, 0.05)
            side = min(max(v * v / r[i] / G - e[i], 0.0) / (ENTRY_TYRE_G * load), 0.98)
            brake = ENTRY_BRAKE * load * math.sqrt(1.0 - side * side) + G * gr[i]
            v = max(math.sqrt(max(v * v - 2 * brake * PROFILE_M, 1.0)), aim)
        else:
            gain = min(max(pull[int(v * 3.6)] - G * gr[i], -1.0), 4.5)
            v = min(math.sqrt(max(v * v + 2 * gain * PROFILE_M, 1.0)), aim)
        out.append(v)
    return np.array(out)


def _hint_paces(grid: np.ndarray, hints: Sequence[BendHint]) -> np.ndarray:
    """The AI's pace at each metre of `grid` with these hints written: the lowest of those that cover it."""
    pace = np.ones(len(grid))
    for hint in hints:
        for a, b, p in hint.sections():
            on = (grid >= a) & (grid < b)
            pace[on] = np.minimum(pace[on], p)
    return pace


def entry_hints(line: AiLine, others: Sequence[BendHint] = (), banking: np.ndarray | None = None) -> list[BendHint]:
    """The bends AC's cars come into too fast because they have to brake for them while they turn, with the `others`
    already hinted, each with its hint. Read from the line as written to fast_lane.ai, as `bend_paces` is. A bend
    counts where the car (`entry_speeds`) is ENTRY_TRIGGER or more over the corner speed at BEND_GRIP of the line's
    curvature averaged over ENTRY_MEAN_M, and somewhere in the bend as far over that of the radius itself: just before
    a hairpin the average alone sees it while the car still has the room to slow. The hint covers the stretch round
    its worst where the car is over the corner speed, and its pace is the highest that brings the car down to
    ENTRY_AIM there, never under the advisory speed's (`bend_paces`). `banking` as there, over ENTRY_BANKING."""
    s = np.asarray(line.length, dtype=float)
    if len(s) < 3 or s[-1] < ENTRY_MEAN_M:
        return []
    grid = np.arange(0.0, s[-1], PROFILE_M)
    radius = np.maximum(np.interp(grid, s, line.extra[:, 4]), 1.0)
    grade = np.interp(grid, s, line.extra[:, 17])
    crest = np.maximum(-vertical_curvature(s, np.asarray(line.pos, dtype=float)[:, 1], grid), 0.0)
    into = np.zeros(len(s)) if banking is None else -np.sign(line.extra[:, 8]) * banking
    banked = np.maximum(np.interp(grid, s, into) - ENTRY_BANKING, 0.0)
    corner = np.sqrt((BEND_GRIP + banked) * G * radius)
    mean = np.sqrt((BEND_GRIP + banked) * G / uniform_filter1d(1.0 / radius, ENTRY_MEAN_M + 1, mode="nearest"))
    given = _hint_paces(grid, others)
    car = entry_speeds(radius, grade, crest, given, banked=banked)
    over = car / mean
    inside = (radius <= BEND_MAX_RADIUS_M) & (grid >= BEND_EDGE_M) & (grid <= grid[-1] - BEND_EDGE_M)
    here = car / corner
    held = here > ENTRY_HELD
    flagged = np.r_[False, (over >= ENTRY_TRIGGER) & held & inside, False].astype(np.int8)
    least = math.floor(math.sqrt(BEND_ADVISORY_FRICTION / BEND_GRIP) * 100) / 100
    out: list[BendHint] = []
    for i0, i1 in zip(np.flatnonzero(np.diff(flagged) == 1), np.flatnonzero(np.diff(flagged) == -1)):
        if out and grid[i0] <= out[-1].end:
            continue
        i = i0 + int(np.argmax(over[i0:i1]))
        a, b = i, i
        while a > 0 and held[a - 1]:
            a -= 1
        while b < len(grid) - 1 and held[b + 1]:
            b += 1
        if here[a:b + 1].max() < ENTRY_TRIGGER:
            continue
        lo, hi = max(a - int(ENTRY_REACH_M), 0), min(b + int(ENTRY_PAST_M), len(grid))
        crest_there = float(crest[max(a - int(ENTRY_MEAN_M), 0):b + 1].max())
        tight = a + int(np.argmin(radius[a:b + 1]))
        hint = BendHint(start=float(grid[a]), end=float(grid[b]), pace=1.0, at=float(grid[i]),
                        radius_m=float(radius[tight]), descent=max(-float(np.mean(grade[a:b + 1])), 0.0), banking=0.0,
                        crest_radius_m=1.0 / crest_there if crest_there * ENTRY_CREST_M > 1 else math.inf,
                        ai_kmh=float(car[i] * 3.6), road_kmh=float(mean[i] * 3.6), turning=True)
        for hundredths in range(95, round(least * 100) - 1, -1):
            hint = replace(hint, pace=hundredths / 100)
            pace = np.minimum(given[lo:hi], _hint_paces(grid[lo:hi], [hint]))
            slowed = entry_speeds(radius[lo:hi], grade[lo:hi], crest[lo:hi], pace, float(car[lo]), banked[lo:hi])
            if np.max((slowed / mean[lo:hi])[a - lo:b - lo + 1]) <= ENTRY_AIM:
                break
        out.append(hint)
    return out


# Turning over a crest. The two rules above ask whether a bend is too tight for the car's speed, so neither sees a crest
# that takes the weight off the tyres while the road still turns a little: at 150 km/h a crest of 180 m leaves none, and
# the car goes straight on however wide the bend is. On Mount Crosby Road, Queensland (29 Dec 2026), the cars cross a
# 190 m crest at 156 km/h as a 187 m bend opens out: 31 of 36 left the road there, and none of 17 with a hint that had
# them at 140. So the car's speed (`entry_speeds`) is followed along the line, and what its tyres are short of to hold
# the turn moves it out: at CREST_SLIDE_M wide it gets a hint. That's 13 places on the 1,485 km of the logged races'
# lines, and 9 s of their 48,333. Cars had run past the edge at three, all on Lawrence Hargrave Drive, and at three
# more they had held the road without it: the figures rest on those two roads.
CREST_SLIDE_M = 0.5
CREST_LOAD = 0.55  # only where the crest leaves the tyres no more than this share of the car's weight
CREST_AIM_M = 0.02  # a hint brings the car's slide down to this...
CREST_SPARE = 1.05  # ...for a car this much faster than reckoned, about as far as the reckoning is off
CREST_LEAD_M = 100.0  # the hint starts this far before the car starts to slide, for it to be slower by then
CREST_BACK = 0.05  # metres back in for each metre along, once the tyres hold again


def crest_slides(radius: np.ndarray, crest: np.ndarray, turn: np.ndarray, car: np.ndarray,
                 banked: np.ndarray | None = None) -> np.ndarray:
    """How far wide of the line a car at these speeds (m/s) is carried, every PROFILE_M: where v^2 / R is more than its
    tyres hold (ENTRY_TYRE_G on the weight a `crest` leaves them, and the banking into the bend), what's missing pushes
    it out, and once they hold again they stop it, and it comes back in. From nothing again where the line turns the
    other way."""
    e = [0.0] * len(radius) if banked is None else banked.tolist()
    out, wide, speed, was = np.zeros(len(radius)), 0.0, 0.0, 0.0
    for i, (v, r, k, side) in enumerate(zip(car.tolist(), radius.tolist(), crest.tolist(), np.sign(turn).tolist())):
        if side != was:
            wide, speed, was = 0.0, 0.0, side
        v = max(v, 1.0)
        short = v * v / r - G * (ENTRY_TYRE_G * max(1.0 - v * v * k / G, 0.0) + e[i])
        if short > 0 or speed > 0:
            speed = max(speed + short * PROFILE_M / v, 0.0)
            wide += speed * PROFILE_M / v
        else:
            wide = max(wide - CREST_BACK * PROFILE_M, 0.0)
        out[i] = wide
    return out


def crest_hints(line: AiLine, others: Sequence[BendHint] = (), banking: np.ndarray | None = None) -> list[BendHint]:
    """The crests that throw a turning car wide, with the `others` already hinted, each with its hint. Read from the
    line as written to fast_lane.ai, as `bend_paces` is. One counts where the car is carried CREST_SLIDE_M wide
    (`crest_slides`), the crest leaves its tyres CREST_LOAD of its weight or less on the way, and without the crest it
    wouldn't be. The hint runs from CREST_LEAD_M before the slide to where it ends, at the highest pace that stops it,
    never under the advisory speed's (`bend_paces`). A hint only slows the AI in a bend, so where the road before the
    crest is straight, and no pace would halve the slide, there's none. `banking` as there, over ENTRY_BANKING."""
    s = np.asarray(line.length, dtype=float)
    if len(s) < 3 or s[-1] < ENTRY_MEAN_M:
        return []
    grid = np.arange(0.0, s[-1], PROFILE_M)
    radius = np.maximum(np.interp(grid, s, line.extra[:, 4]), 1.0)
    turn = np.sign(np.interp(grid, s, line.extra[:, 8]))
    grade = np.interp(grid, s, line.extra[:, 17])
    crest = np.maximum(-vertical_curvature(s, np.asarray(line.pos, dtype=float)[:, 1], grid), 0.0)
    into = np.zeros(len(s)) if banking is None else -np.sign(line.extra[:, 8]) * banking
    banked = np.maximum(np.interp(grid, s, into) - ENTRY_BANKING, 0.0)
    given = _hint_paces(grid, others)
    car = entry_speeds(radius, grade, crest, given, banked=banked)
    wide = crest_slides(radius, crest, turn, car, banked)
    level = crest_slides(radius, np.zeros(len(grid)), turn, car, banked)
    load = 1.0 - car ** 2 * crest / G
    least = math.floor(math.sqrt(BEND_ADVISORY_FRICTION / BEND_GRIP) * 100) / 100
    out: list[BendHint] = []
    away = np.r_[False, wide > 0, False].astype(np.int8)
    for i0, i1 in zip(np.flatnonzero(np.diff(away) == 1), np.flatnonzero(np.diff(away) == -1)):
        i = i0 + int(np.argmax(wide[i0:i1]))
        top = i0 + int(np.argmin(load[i0:i + 1]))
        if (wide[i] < CREST_SLIDE_M or load[top] > CREST_LOAD or level[i0:i + 1].max() >= CREST_SLIDE_M
                or grid[i0] < BEND_EDGE_M or grid[i] > grid[-1] - BEND_EDGE_M):
            continue
        a, b = max(i0 - int(CREST_LEAD_M), 0), i
        lo, hi = max(a - int(ENTRY_REACH_M), 0), min(b + int(ENTRY_PAST_M), len(grid))
        tight = a + int(np.argmin(radius[a:b + 1]))
        hint = BendHint(start=float(grid[a]), end=float(grid[b]), pace=1.0, at=float(grid[top]),
                        radius_m=float(radius[tight]), crest_radius_m=float(1.0 / crest[top]),
                        descent=max(-float(np.mean(grade[a:b + 1])), 0.0), banking=0.0,
                        ai_kmh=float(car[top] * 3.6), road_kmh=float(car[top] * 3.6), wide_m=float(wide[i]))
        for hundredths in range(95, round(least * 100) - 1, -1):
            pace = np.minimum(given[lo:hi], _hint_paces(grid[lo:hi], [replace(hint, pace=hundredths / 100)]))
            slowed = entry_speeds(radius[lo:hi], grade[lo:hi], crest[lo:hi], pace, float(car[lo]), banked[lo:hi])
            left = crest_slides(radius[lo:hi], crest[lo:hi], turn[lo:hi], slowed * CREST_SPARE, banked[lo:hi])
            left = left[a - lo:b - lo + 1].max()
            hint = replace(hint, pace=hundredths / 100, road_kmh=float(slowed[top - lo] * 3.6))
            if left <= CREST_AIM_M:
                break
        if left <= wide[i] / 2:
            out.append(hint)
    return out


def exit_hints(line: AiLine) -> list[BendHint]:
    """A hint at each early apex where the road was too narrow for the exit clearance (`AiLine.exits`): 1 over
    EXIT_OVERSPEED, rounded down, over the stretch, so the AI comes into the bend at about its corner speed and has
    no overspeed to shed there. Distances are metres along the line, as `bend_hints`'."""
    pace = math.floor(100 / EXIT_OVERSPEED) / 100
    return [BendHint(start=a, end=b, pace=pace, at=a, radius_m=r, crest_radius_m=math.inf, descent=0.0, banking=0.0,
                     ai_kmh=math.sqrt(BEND_GRIP * G * r) * 3.6 * EXIT_OVERSPEED,
                     road_kmh=math.sqrt(BEND_GRIP * G * r) * 3.6)
            for a, b, r, short in (line.exits or []) if short]


def road_banking(road: RoadModel, line: AiLine) -> np.ndarray:
    """The road's banking beside each point of the line, as its rise to the left per metre (- to the right): the
    superelevation, half the difference of its two falls, so the crown doesn't count. The crown falls into a bend
    on its inside half and away from it on its outside half, and the AI and a car beside it use both."""
    at = line.station % road.length if road.closed else line.station
    return (np.interp(at, road.d, road.slope_right) - np.interp(at, road.d, road.slope_left)) / 2


# Circuits. AC's AI goes from the line's last point on to its first, so a hint near the start line may belong to a bend
# across it, and a bend just after the line is met at speed. The bends are found on three laps, and the middle one kept.

def lap_bend_hints(line: AiLine, banking: np.ndarray | None = None) -> list[BendHint]:
    """`bend_hints` round a circuit, each named by where its worst is (`at`) in the lap: its start can fall before
    0 and its end past the lap's length (`AiLine.lap`), for `lap_hints` to carry round."""
    lap, n = line.lap, len(line.pos)
    thrice = AiLine(pos=np.tile(line.pos, (3, 1)), extra=np.tile(line.extra, (3, 1)),
                    length=np.concatenate([line.length + k * lap for k in range(3)]))
    found = bend_hints(thrice, None if banking is None else np.tile(np.asarray(banking)[:n], 3))
    return [replace(b, start=b.start - lap, end=b.end - lap, at=b.at - lap) for b in found if lap <= b.at < 2 * lap]


PLACE_NEAR_M = 20.0  # a place given for the AI's pace belongs to a layout whose road's middle passes this near


def placed_hints(line: AiLine, road: RoadModel, places) -> list[BendHint]:
    """The hints a circuit's own facts ask for: `places` holds (from, to, pace), each end a point in the region's metres.
    A layout gets one where its road passes both ends in that order, so not driven the other way round. Distances are
    metres along the line, as `lap_bend_hints`': an end past the start line is past the lap's length."""
    out = []
    for first, last, pace in places:
        gaps = [np.hypot(road.e - e, road.n - n) for e, n in (first, last)]
        if max(g.min() for g in gaps) > PLACE_NEAR_M:
            continue
        a, b = ((road.d[int(np.argmin(g))] - line.station[0]) % road.length for g in gaps)
        if (b - a) % road.length > road.length / 2:
            continue
        at = np.append(line.station, line.station[0] + road.length) - line.station[0]
        start, end = np.interp([a, b], at, np.append(line.length, line.lap))
        end += line.lap if end < start else 0.0
        on = (line.length >= start) & (line.length <= end)
        least = float(np.min(line.extra[on, 4])) if on.any() else math.inf
        kmh = math.sqrt(BEND_GRIP * G * least) * 3.6
        out.append(BendHint(start=float(start), end=float(end), pace=pace, at=float(start), radius_m=least, crest_radius_m=math.inf,
                            descent=0.0, banking=0.0, ai_kmh=kmh, road_kmh=kmh * pace))
    return out


def lap_islands(line: AiLine, islands, lap: float) -> list:
    """A circuit's roundabout arcs where the line's stations pass them, for `ring_hints`."""
    start = float(line.station[0])
    return [(a + shift, b + shift, side) for a, b, side in islands
            for shift in (0.0, lap) if a + shift >= start and b + shift <= start + lap]


def lap_hints(line: AiLine, road: RoadModel, *, unsealed=(), bends=()) -> list[tuple[float, float, float]]:
    """Every hint for a circuit, as fractions of its lap from the start line: `pace_hints` with no finish to stop
    after. `unsealed`: runs as `gravel_hints` takes them, metres from the layout's start; `bends`: hints in metres along
    the line."""
    lap, start = line.lap, float(line.station[0])
    at = np.append(line.station, start + road.length)
    along = np.append(line.length, lap)
    out = []
    for run in unsealed:
        for shift in (-road.length, 0.0, road.length):
            a, b = max(run[0] + shift, start), min(run[1] + shift, start + road.length)
            if b > a:
                out.append((*np.interp([a, b], at, along).tolist(), run[2] if len(run) > 2 else AI_GRAVEL_PACE))
    for bend in bends:
        # Its steps in may start before 0: carried a lap on, so `sections` doesn't cut them.
        for a, b, pace in replace(bend, start=bend.start + lap, end=bend.end + lap).sections():
            for shift in (-lap, 0.0, -2 * lap):
                lo, hi = max(a + shift, 0.0), min(b + shift, lap)
                if hi > lo:
                    out.append((lo, hi, pace))
    return lowest([(a / lap, b / lap, p) for a, b, p in out])


# Exit clearance. In game (10 Nov) AC's AI came into three of Lyell Highway reverse's bends, at 18.5, 24.4 and
# 27.25 km, 13-17% over the line's corner speed, and slid up to 2.9 m outside the line while it shed that speed.
# Where the line leaves room for that, it's harmless: at 18.5 km the line runs on the inside of the bend, 4.05 m
# from the outside edge, and all 26 passes stayed on. At 27.25 km it apexed early: it crossed to the outside half
# 10 m into the bend's tight part (68-73 m for 90 m, down 4-5%) and kept 2.0-2.5 m from the edge through it, and
# 18 of the 22 cars that got there left the road at its outside. So where the line apexes early like that, it
# keeps room for the slide instead: a later apex. With that, none left the road there in the next races; but at
# 61.9 km, where the line came off the inside half before the bend's tight part even started and ran out across it,
# 9 of 19 did, so an apex that early counts too. At first only descents counted, as uphill the AI was thought to shed
# its overspeed in time. It doesn't always. In 161 logged races (Nov and Dec 2026), 17% of about 320 passes ran past the
# edge at early apexes on level or rising road and 3% left it, against 28% and 15% on descents and 1.4% and 0.2% in
# bends with none: Mount Dandenong Tourist Road at 0.85 km (up 6.6%, 3 of 27) and Lyell Highway forward at 0.97 km.
# There it only counts where the line leaves under EXIT_RISING_ROOM_M: those two left 1.6 and 2.4 m. Where the line
# already left 3.3 m (Lyell forward at 4.95 km), moving it in showed no gain in game (26 Dec): 6 of 28 passes past the
# edge, against 10 of 81 without.
EXIT_TIGHT = 1.1  # a bend's tight part: its radius within this share of its least
EXIT_OPEN = 1.5  # the bend has opened where its radius is past this share of its least
EXIT_HOLD_M = 50.0  # an early apex: the line on the outside half for at least this much of the tight part
EXIT_AFTER_M = 30.0  # the room is kept this far past the tight part, unless the bend opens first
EXIT_DRIFT_M = 3.0  # the most the cars slid outside the line on the road (2.9 m at 18.5 and at 27.25 km)
CAR_HALF_WIDTH_M = 0.85  # half an Abarth 500 (1.7 m, as racing_line.EDGE_MARGIN_M is set for)
EXIT_CLEARANCE_M = EXIT_DRIFT_M + CAR_HALF_WIDTH_M  # from the line to the outside edge
EXIT_RISING_ROOM_M = 2.5  # on level or rising road, an early apex counts where the line leaves less room than this
EXIT_EASE_M = 20.0  # the room is kept from this far before the stretch to this far after, so the line eases over
EXIT_PLAY_M = 0.4  # the line's own width to move in where the room and the inside margin meet
EXIT_SHORT_TOL_M = 0.1  # where the road can't give the room to within this, the bend gets a hint instead
# What the AI came in at, over the line's corner speed; a hint of 1 over this takes the overspeed away.
EXIT_OVERSPEED = 1.15


@dataclass(frozen=True)
class ExitStretch:
    """Where the line apexes early and the AI's slide out of the bend needs EXIT_CLEARANCE_M of room
    from the outside edge (`exit_stretches`). Distances are metres along the line."""

    start: float  # the bend's tight part...
    end: float  # ...to EXIT_AFTER_M past it, or where the bend opens
    left: bool  # a left-hander: the room is kept from the right edge
    room: float  # the least room the line leaves from the outside edge there
    radius_m: float  # the bend's least radius


def exit_stretches(s: np.ndarray, radius: np.ndarray, turn: np.ndarray, grade: np.ndarray, side_left: np.ndarray,
                   side_right: np.ndarray) -> list[ExitStretch]:
    """The bends where the line apexes early, every PROFILE_M of distances `s` along it, from its radius, turn,
    grade and distances to the left and right edges (as fast_lane.ai holds them, so the validator finds them from
    the file). A bend is a stretch of radius up to BEND_MAX_RADIUS_M; its tight part is where the radius is within
    EXIT_TIGHT of its least, and its closing part where the radius has come within EXIT_OPEN of its least before it.
    The line apexes early, with the AI's corner speed at the least radius over racing_line.MARGIN_SLOW_KMH (slower, it
    keeps close to the line), and the road either descending over the tight part on average or the line leaving under
    EXIT_RISING_ROOM_M from the outside edge, in either of two ways:
    - it starts the tight part on the inside half, and from where it first reaches the outside half, the tight part
      runs on for EXIT_HOLD_M or more (Lyell Highway reverse at 27.25 km), or the line holds the outside half
      unbroken for EXIT_HOLD_M or more before the stretch ends (Lyell Highway forward at 38.48 km: a 34 m tight part in a long
      63-76 m bend, outside from 3 m into it, and every car ran wide there in game on 15 Dec);
    - it comes off the inside half in the closing part, before the tight part starts, and holds the outside half
      unbroken for EXIT_HOLD_M or more before the stretch ends (61.9 km: inside at 61.89-61.90 km, out from 61.915
      to 61.966 km, with the tight part from 61.93 km).
    Each stretch runs from the tight part's start, or where the line reached the outside half if that's earlier, to
    EXIT_AFTER_M past the tight part's end, or to where the bend opens past EXIT_OPEN of its least radius, whichever
    comes first; `room` is the least the line leaves from the outside edge over it."""
    out = []
    if len(s) < 3:
        return out
    r = uniform_filter1d(np.asarray(radius, dtype=float), 5, mode="nearest")
    middle = (side_right - side_left) / 2  # the line's offset from the road's middle, + left
    bend = np.r_[False, r <= BEND_MAX_RADIUS_M, False].astype(np.int8)
    for i0, i1 in zip(np.flatnonzero(np.diff(bend) == 1), np.flatnonzero(np.diff(bend) == -1)):
        least = float(r[i0:i1].min())
        if math.sqrt(BEND_GRIP * G * least) * 3.6 <= racing_line.MARGIN_SLOW_KMH:
            continue
        tight = np.flatnonzero(r[i0:i1] <= EXIT_TIGHT * least) + i0
        t0, t1 = int(tight[0]), int(tight[-1])
        left = bool(np.median(turn[t0:t1 + 1]) > 0)
        outward = -middle if left else middle  # + toward the bend's outside
        end = t1
        while end + 1 < len(s) and s[end + 1] - s[t1] <= EXIT_AFTER_M and r[end + 1] <= EXIT_OPEN * least:
            end += 1
        first = t0
        if outward[t0] < 0:  # inside where the tight part starts
            later = np.flatnonzero(outward[t0:t1 + 1] > 0)
            if not len(later):
                continue
            out_at = t0 + int(later[0])
            # Held outside unbroken from there to the stretch's end: a bend whose least radius is a shallow dip
            # has a short tight part, but the slide out of it comes all the same (forward at 38.48 km).
            back = np.flatnonzero(outward[out_at:end + 1] <= 0)
            held = out_at + int(back[0]) - 1 if len(back) else end
            if s[t1] - s[out_at] < EXIT_HOLD_M and s[held] - s[out_at] < EXIT_HOLD_M:
                continue
        else:  # already outside: off the inside half in the closing part, and held outside since
            closing = np.flatnonzero(r[i0:t0] <= EXIT_OPEN * least) + i0
            inside = closing[outward[closing] < 0]
            if not len(inside):
                continue
            off = np.flatnonzero(outward[int(inside[-1]) + 1:t0 + 1] > 0)
            if not len(off):  # never strictly on the outside half before the tight part (e.g. on the middle exactly,
                continue  # as fast_lane.ai's rounded edge distances can put it): not an early apex
            first = int(inside[-1]) + 1 + int(off[0])
            back = np.flatnonzero(outward[first:end + 1] <= 0)
            last = first + int(back[0]) - 1 if len(back) else end
            if s[last] - s[first] < EXIT_HOLD_M:
                continue
        room = float(np.min((side_right if left else side_left)[first:end + 1]))
        if np.mean(grade[t0:t1 + 1]) >= 0 and room >= EXIT_RISING_ROOM_M:
            continue
        out.append(ExitStretch(start=float(s[first]), end=float(s[end]), left=left, room=room, radius_m=least))
    return out


def _exit_clearance(road: RoadModel, traced: "_Traced", margin: np.ndarray):
    """The traced line's early apexes (`exit_stretches`) short of EXIT_CLEARANCE_M, each with the stations along the
    road it spans, and the room to keep from each edge of the road for them, per sample of the road:
    EXIT_CLEARANCE_M from the outside edge over each stretch and EXIT_EASE_M either side of it, 0 elsewhere. Where the
    road is too narrow for that and the inside edge's `margin` both, it's the most that leaves the line EXIT_PLAY_M to
    move in all along the stretch, or none if the line has as much already: pinned between the two, a line follows
    every step of the margin, and one on Lyell Highway kinked to a 7 m radius in a 227 m bend."""
    a = np.interp(traced.arc_p, traced.arc_fine, traced.a_fine)
    side_left = np.interp(traced.d_p, road.d, road.line_left) - a
    side_right = np.interp(traced.d_p, road.d, road.line_right) + a
    found = []
    clear_left, clear_right = np.zeros(len(road.d)), np.zeros(len(road.d))
    for x in exit_stretches(traced.arc_p, radius_of(traced.curv_p), np.sign(traced.curv_p), traced.grade_p,
                            side_left, side_right):
        if x.room >= EXIT_CLEARANCE_M:
            continue
        d0, d1 = (float(v) for v in np.interp([x.start, x.end], traced.arc_p, traced.d_p))
        span = (road.d >= d0 - EXIT_EASE_M) & (road.d <= d1 + EXIT_EASE_M)
        most = float(np.min((road.line_left + road.line_right - margin)[span])) - EXIT_PLAY_M
        if most > x.room:
            (clear_right if x.left else clear_left)[span] = min(EXIT_CLEARANCE_M, most)
        found.append((x, d0, d1))
    return found, (clear_left, clear_right)


class _Traced:
    """A line `off` metres from the road's centreline (or on it, with `off` None), traced every FINE_M from
    `first` to `last` metres along the road, with its planned speed, curvature and grade every PROFILE_M."""

    def __init__(self, road: RoadModel, centre: CubicSpline, off: racing_line.Offsets | None, first: float,
                 last: float):
        self.road, self.centre, self.off = road, centre, off
        self.lateral = None
        if off is not None and len(off.s) > 1 and np.any(off.hi > off.lo):
            self.lateral = CubicSpline(off.s, off.n)
        # Trace the line finely for its length and heading.
        self.d_fine = np.append(np.arange(first, last, FINE_M), last)
        r_fine, self.a_fine = self.at(self.d_fine)
        self.arc_fine = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(r_fine, axis=0).T))])
        tangent = np.gradient(r_fine, self.arc_fine, axis=0)
        self.heading_fine = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        self.total = float(self.arc_fine[-1])
        # Speed, radius and grade every PROFILE_M along the line.
        self.arc_p = np.append(np.arange(0.0, self.total, PROFILE_M), self.total)
        self.d_p = np.interp(self.arc_p, self.arc_fine, self.d_fine)
        self.curv_p = np.interp(self.arc_p, self.arc_fine, np.gradient(self.heading_fine, self.arc_fine))
        a_p = np.interp(self.arc_p, self.arc_fine, self.a_fine)
        n = len(self.arc_p)
        grade_p = np.gradient(self.surface(self.d_p, a_p), self.arc_p) if n > 1 else np.zeros(n)
        self.grade_p = gaussian_filter1d(grade_p, SMOOTH_M / PROFILE_M)
        self.v_p = speed_profile(self.arc_p, self.curv_p, self.grade_p)

    def margin_speeds(self) -> np.ndarray:
        """The speeds the cars may reach, every PROFILE_M, for the edge margins (#52): the same profile, but up to
        MARGIN_TOP_KMH instead of V_MAX. AC's AI works out its own speeds and doesn't stop at V_MAX (in game it ran
        up to 220 km/h against our 130); above MARGIN_TOP_KMH the margin no longer grows. On a speedway's banking a car
        holds a bend far faster than the file's speed, which knows nothing of the bank: Bristol's 25 degrees are driven at
        145 km/h, against 105 in the file, and one car in six ran over the top edge (in game, 30 Dec 2026)."""
        road = self.road
        rise = np.interp(self.d_p, road.d, (road.slope_right - road.slope_left) / 2)  # to the left (`road_banking`)
        into = -np.sign(self.curv_p) * rise
        held = np.where(into > BANKED_FROM, (MU + into) / np.maximum(1.0 - MU * into, 0.1) / MU, 1.0)
        return speed_profile(self.arc_p, self.curv_p / held, self.grade_p, v_max=racing_line.MARGIN_TOP_KMH / 3.6)

    def at(self, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points on the line at stations `d` (east/north about the road's first point), and their offsets from
        the centreline."""
        p = self.centre(d)
        t = self.centre(d, 1)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        a = np.zeros(len(d))
        if self.lateral is not None:
            # Exactly on the centreline wherever it's held there, even between a station with room and the next
            # one without; elsewhere the spline through the stations.
            off = self.off
            free = (d > off.hold_until) & (d < off.hold_from) & (np.interp(d, off.s, off.hi - off.lo) > 0)
            a = np.where(free, self.lateral(d), 0.0)
        return p + np.column_stack([-t[:, 1], t[:, 0]]) * a[:, None], a

    def surface(self, d: np.ndarray, a: np.ndarray) -> np.ndarray:
        """The road's height under the line: it falls from the crown to each edge, by `slope_*` per metre."""
        road = self.road
        return (np.interp(d, road.d, road.z) - np.where(a >= 0, np.interp(d, road.d, road.slope_left) * a,
                                                         -np.interp(d, road.d, road.slope_right) * a))


# Roundabouts. AC's AI cuts inside its line round a ring's island: in game on 16 Dec, on New Town's 11 m ring (Pedder
# Street), every car that came through on its own ran 0.7-0.9 m inside the line, 6 races of 6 cars, with the hint
# that held it to 45 km/h or without. The line kept 1.5-1.6 m from the island's edge, so those wheels came within
# 0.1 m of the island's flush apron or 0.1 m onto it. So round the island the line keeps RING_ISLAND_M from it: the
# car's half width, the most it cut (0.9 m), and 0.3 m to spare. (Two cars side by side were 2-3 m off the line,
# the inner one onto the apron and the outer over the outer kerb: that's the pack, as on Lyell Highway's lap 1.)
RING_ISLAND_M = CAR_HALF_WIDTH_M + 0.9 + 0.3


# Down a ring the AI slides off its exit. With the island's room (16 Dec, New Town), reverse, up a 5% grade over the
# arc, was clean in 16 of 16 single-file passes; forward, down 5%, 6 of 17 came off the island at 65-73 km/h and
# slid 0.2-0.85 m onto the outer kerb. Hints of 0.78-0.80 over the ring didn't slow the AI at all; 0.62 did (reverse,
# on a test line: ring speeds 25-58 km/h where they'd been 55-72). So a ring whose arc runs down RING_DESCENT or more
# on average gets a hint at the bend's advisory speed, the least a bend hint goes to (`bend_paces`): 0.62.
RING_DESCENT = 0.03


def ring_hints(line: AiLine, islands) -> list[BendHint]:
    """A hint over each roundabout's arc that runs downhill, RING_DESCENT or more on average along the line:
    `islands` as for `ring_clearance`, (from, to, side) in metres along the road from the layout's start. The pace
    is the advisory speed's share of the AI's own corner speed on an unbanked bend, rounded down. Distances are
    metres along the line, as `bend_hints`'."""
    s, station = np.asarray(line.length, dtype=float), np.asarray(line.station, dtype=float)
    pace = math.floor(math.sqrt(BEND_ADVISORY_FRICTION / BEND_GRIP) * 100) / 100
    out = []
    for a, b, _ in islands:
        on = (station >= a) & (station <= b)
        if not on.any() or -float(np.mean(line.extra[on, 17])) < RING_DESCENT:
            continue
        i = int(np.flatnonzero(on)[np.argmin(line.extra[on, 4])])
        r = float(line.extra[i, 4])
        corner = math.sqrt(BEND_GRIP * G * r)
        out.append(BendHint(start=float(np.interp(a, station, s)), end=float(np.interp(b, station, s)), pace=pace,
                            at=float(s[i]), radius_m=r, crest_radius_m=math.inf,
                            descent=-float(np.mean(line.extra[on, 17])), banking=0.0, ai_kmh=corner * 3.6,
                            road_kmh=corner * pace * 3.6))
    return out


def ring_clearance(road: RoadModel, islands) -> tuple[np.ndarray, np.ndarray]:
    """The room to keep from the road's left and right edge at each of its stations (0 for none), for
    `racing_line.bounds`' `clearance`: RING_ISLAND_M on the island's side over each roundabout's arc, `islands` as
    (from, to, side) in metres from the layout's start along the road, side "left" or "right" in its driving
    direction."""
    clear_left, clear_right = np.zeros(len(road.d)), np.zeros(len(road.d))
    for a, b, side in islands:
        span = (road.d >= a) & (road.d <= b)
        (clear_left if side == "left" else clear_right)[span] = RING_ISLAND_M
    return clear_left, clear_right


# The racing line keeps a margin from the edges for its speed (racing_line.edge_margin), and the speed depends
# on the line. So the margins are first set from the centreline's speeds, the line solved, its own speeds
# worked out and the margins set again from them, and the line solved again from where it was: up to MARGIN_ROUNDS
# times, until no margin needs to grow by more than MARGIN_TOL_M. The last round only widens margins. On Grasstree
# Hill, Brinktop Road and Lower Swamp Road that takes both rounds, and the line written then comes within 2 cm of
# the margin its own speed asks for wherever that margin holds it.
MARGIN_ROUNDS = 2
MARGIN_TOL_M = 0.05


def _racing(road: RoadModel, centre: CubicSpline, first: float, last: float, islands=(),
            hold_from: float | None = None) -> _Traced:
    """The racing line, traced, with each edge margin suited to the line's own planned speed, and room from the
    outside edge where it would apex early (`exit_stretches`): solved once more with that room kept. Each such
    stretch is kept on the traced line (`exits`), marked short where the road was too narrow to give the room, for
    a hint there (`exit_hints`). Round each roundabout's island (`islands`) the line keeps RING_ISLAND_M from it
    throughout (`ring_clearance`). `hold_from`: from here on the line stays on the centreline (by default from
    HOLD_BEFORE_FINISH_M before the finish gate)."""
    if hold_from is None:
        hold_from = road.finish - racing_line.HOLD_BEFORE_FINISH_M
    # Over a longer grid too, as far past its start gate as past the usual one (`layout.start_place`).
    hold_until = max(racing_line.HOLD_START_M, road.start_m + racing_line.HOLD_START_M - GATE_FROM_END_M)
    rings = ring_clearance(road, islands) if islands else None

    def solve(margin, start=None, clearance=None):
        if rings is not None:
            clearance = rings if clearance is None else (np.maximum(clearance[0], rings[0]),
                                                         np.maximum(clearance[1], rings[1]))
        return racing_line.offsets(road.d, road.e, road.n, road.heading, road.curvature, road.line_left,
                                   road.line_right, hold_until=hold_until,
                                   hold_from=hold_from,
                                   margin=margin, start=start, clearance=clearance)

    def margins(traced: _Traced) -> np.ndarray:
        return np.interp(road.d, traced.d_p, racing_line.edge_margin(traced.margin_speeds()))

    # The racing line is a little faster than the centreline, so this is a first guess, a little narrow.
    margin = margins(_Traced(road, centre, None, first, last))
    traced = _Traced(road, centre, solve(margin), first, last)
    for i in range(MARGIN_ROUNDS):
        if traced.lateral is None:  # held on the centreline everywhere: nothing to set
            break
        want = margins(traced)
        if np.all(want <= margin + MARGIN_TOL_M):
            break
        margin = want if i < MARGIN_ROUNDS - 1 else np.maximum(margin, want)
        traced = _Traced(road, centre, solve(margin, traced.off), first, last)
    traced.exits = []
    if traced.lateral is None:
        return traced
    found, clearance = _exit_clearance(road, traced, margin)
    if found:
        # The stretches are kept as found on the line before the room: on the line with it, there's no early apex.
        traced = _Traced(road, centre, solve(margin, traced.off, clearance), first, last)
        a = np.interp(traced.arc_p, traced.arc_fine, traced.a_fine)
        room_left = np.interp(traced.d_p, road.d, road.line_left) - a
        room_right = np.interp(traced.d_p, road.d, road.line_right) + a
        traced.exits = []
        for x, d0, d1 in found:
            span = np.flatnonzero((traced.d_p >= d0) & (traced.d_p <= d1))
            room = (room_right if x.left else room_left)[span]
            short = bool(room.min() < EXIT_CLEARANCE_M - EXIT_SHORT_TOL_M)
            traced.exits.append((float(traced.arc_p[span[0]]), float(traced.arc_p[span[-1]]), x.radius_m, short))
    return traced


# A circuit's line is solved on a line of road that starts this far before the start line and runs on as far past it
# after a lap (`RoadModel.unrolled`), and the lap in the middle is kept. So the line and its speeds come round to the
# start line as they left it: 600 m is several bends, and further than any car takes to brake.
LAP_LEAD_M = 600.0


def build(road: RoadModel, frame: LocalFrame, step: float = AI_POINT_SPACING_M, *,
          end_short_m: float = END_INSET_M, racing: bool = True, islands=(), start: float | None = None) -> AiLine:
    """The AI line, from END_INSET_M after the layout's start to `end_short_m` before its end, with points about
    `step` metres apart: the racing line, or with `racing=False` the centreline. `islands`: each roundabout's arc
    as (from, to, side of its island), for `ring_clearance`.

    On a circuit, one lap from the start/finish line `start` metres along the layout: the last point is about `step`
    short of the first, where the line goes on (`AiLine.lap`), and `station` runs on past the layout's end."""
    lead = None
    if road.closed:
        lap_m = road.length
        road, lead = road.unrolled(float(start or 0.0), LAP_LEAD_M, LAP_LEAD_M)
        islands = [(a + shift, b + shift, side) for a, b, side in islands
                   for shift in _laps(a, b, lap_m, lead - float(start or 0.0), road.length)]
        first, last, hold_from = 0.0, road.length, road.length - racing_line.HOLD_START_M
    else:
        first, last, hold_from = END_INSET_M, road.length - end_short_m, None
    e0, n0 = float(road.e[0]), float(road.n[0])
    centre = CubicSpline(road.d, np.column_stack([road.e - e0, road.n - n0]))
    line = _racing(road, centre, first, last, islands, hold_from) if racing else _Traced(road, centre, None, first, last)
    arc_fine, d_fine, heading_fine, total = line.arc_fine, line.d_fine, line.heading_fine, line.total

    # Gas, brake and radius every PROFILE_M along the line, from its speeds...
    arc_p, curv_p, grade_p, v_p = line.arc_p, line.curv_p, line.grade_p, line.v_p
    dv = np.gradient(v_p, arc_p) if len(arc_p) > 1 else np.zeros(len(arc_p))  # per metre
    gas_p = np.where(dv >= -0.01, np.clip(0.4 + 6 * dv, 0, 1), 0.0)
    brake_p = np.where(dv < -0.01, np.clip(-4 * dv, 0, 1), 0.0)
    radius_p = radius_of(curv_p)

    # ...and read at the points written, evenly spaced from the line's first station to its last.
    arc0, arc1 = (0.0, total) if lead is None else np.interp([lead, lead + lap_m], d_fine, arc_fine)
    count = max(int(np.ceil((arc1 - arc0) / step - 1e-9)), 1)
    arc = np.linspace(arc0, arc1, count + 1)
    if lead is not None:
        arc = arc[:-1]  # the lap's end is its start
    d = np.interp(arc, arc_fine, d_fine)
    r, a = line.at(d)
    heading = np.interp(arc, arc_fine, heading_fine)
    grade = np.interp(arc, arc_p, grade_p)
    pos = frame.to_ac(e0 + r[:, 0], n0 + r[:, 1], line.surface(d, a) + LIFT_M)

    fwd = np.column_stack([np.cos(heading), grade, -np.sin(heading)])
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    side = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    normal = np.cross(fwd, side)
    normal *= np.sign(normal[:, 1:2])

    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    length_to_next = np.append(seg, seg[-1] if len(seg) else step)
    if lead is not None:
        length_to_next[-1] = np.linalg.norm(pos[0] - pos[-1])
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])

    extra = np.zeros((len(d), EXTRA_FIELDS))
    extra[:, 0] = np.interp(arc, arc_p, v_p)
    extra[:, 1] = np.interp(arc, arc_p, gas_p)
    extra[:, 2] = np.interp(arc, arc_p, brake_p)
    extra[:, 4] = np.interp(arc, arc_p, radius_p)
    # From the line to the left edge and the right: to the kerb face on a kerbed town stretch (`core.kerbs`).
    extra[:, 5] = np.interp(d, road.d, road.face_left) - a
    extra[:, 6] = np.interp(d, road.d, road.face_right) + a
    extra[:, 8] = np.sign(np.interp(arc, arc_p, curv_p))
    extra[:, 9:12] = normal
    extra[:, 12] = length_to_next
    extra[:, 13:16] = fwd
    extra[:, 17] = grade
    road_step = float(np.median(np.diff(road.d))) if len(road.d) > 1 else 1.0
    # The early apexes kept room for, from metres along the traced line to metres along the points written.
    exits = [(float(np.interp(a0, arc, cumulative)), float(np.interp(a1, arc, cumulative)), r, short)
             for a0, a1, r, short in getattr(line, "exits", []) if lead is None or arc0 <= a0 < arc1]
    return AiLine(pos=pos, length=cumulative, extra=extra, station=d if lead is None else d - lead + float(start or 0.0),
                  offset=a, centre_radius=tightest_near(d, road.d, radius_of(road.curvature, road_step)), exits=exits)


# AC's AI doesn't look past the end of its line, where a circuit's next lap begins. In game, 30 Dec 2026, on a loop whose line
# ended 10 m before an 18 m corner, six cars came to that end on full throttle, at 181 km/h where the line's own speed was
# 66, and all ran off. With the same line cut 600 m further back, all six braked for the corner and got round. So where a
# quick car (`layout.quick_car`) would come to the start line at LAP_BLIND_OVER times the speed the road ahead allows, a
# circuit's line begins before it, at the nearest place where such a car needn't brake. Only there: from when the leader
# passes the line's beginning until the last car is over the start line, the game shows the places wrong.
LAP_BLIND_OVER = 1.5  # Cadwell Park's Woodland (1.9) and Nuriootpa (1.8); the next is Timaru (1.3), seen in time from its line
LAP_LEAD_MAX_M = 600.0  # and no further before it than was tried


def lap_lead(line: AiLine, at: float = 0.0, over: float = LAP_BLIND_OVER) -> float:
    """How far before a start line `at` metres along this lap of a circuit its AI line has to begin: 0 where it may begin on
    it, by `over`, or there's no better place."""
    n = max(int(line.lap), 1)
    step = line.lap / n
    radius = np.interp((np.arange(n) + 0.5) * step, np.append(line.length, line.lap),
                       np.append(line.extra[:, 4], line.extra[0, 4]))
    width = 2 * math.ceil(LAP_BEND_OVER_M / 2 / step) + 1
    comes, may = quick_car(uniform_filter1d(1.0 / np.maximum(radius, 1.0), width, mode="wrap"), step)
    back = (round(at / step) - np.arange(n)) % n  # the places from the start line back
    if comes[back[0]] <= over * may[back[0]]:
        return 0.0
    free = np.flatnonzero((comes - may)[back][:int(LAP_LEAD_MAX_M / step)] <= LAP_FREE_M_S)
    return float(free[0] * step) if len(free) else 0.0


def build_lap(road: RoadModel, frame: LocalFrame, start: float, **how) -> AiLine:
    """A circuit's AI line (`build`), from its start line `start` metres along the layout, or from before it (`lap_lead`)."""
    line = build(road, frame, start=start, **how)
    lead = lap_lead(line)
    if not lead:
        return line
    begins = np.interp(line.lap - lead, line.length, line.station)
    return build(road, frame, start=float(begins % road.length), **how)


# AC's AI never sees a speed hump (`core.speed_humps`). It ignores the radius and the speed written beside the line's points,
# and a small bend in the line at each one hardly slows it: in game, 27 Dec 2026, five cars over 13 devices, each with a
# bend, a pace or both. A pace alone slowed them most: at this one they crossed at 80 to 111 km/h, where they'd held 80 to
# 200. The faster ones still leave the ground, so humps are only built where the job asks for them.
HUMP_PACE = 0.3
HUMP_BEFORE_M, HUMP_AFTER_M = 60.0, 10.0  # how far it holds either side of one


def hump_paces(line: AiLine, humps, *, closed: bool = False) -> list[tuple[float, float, float]]:
    """The pace sections at the speed humps (`package.ai_hints_ini`'s fractions of the line, or of the whole lap of a
    `closed` one). `humps` holds each one's place in AC's x and z; one further than PLACE_NEAR_M from the line isn't on
    this layout."""
    total = line.lap if closed else float(line.length[-1])
    out = []
    for x, z in humps:
        gap = np.hypot(line.pos[:, 0] - x, line.pos[:, 2] - z)
        i = int(np.argmin(gap))
        if gap[i] <= PLACE_NEAR_M:
            at = float(line.length[i])
            out.append((max(at - HUMP_BEFORE_M, 0.0) / total, min(at + HUMP_AFTER_M, total) / total, HUMP_PACE))
    return lowest(sorted(out))


def _laps(a: float, b: float, lap: float, offset: float, length: float) -> list[float]:
    """How far to move a circuit's stretch (`a` to `b`, metres from its layout's start) to each place it comes on a
    line of `length` metres going round it, the layout's start `offset` metres along that."""
    n = int(math.ceil(max(length, abs(offset)) / lap)) + 1
    return [offset + k * lap for k in range(-n, n + 1) if b + offset + k * lap >= 0 and a + offset + k * lap <= length]


def tightest_near(points: np.ndarray, grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    """At each of `points` (ascending), the smallest of `values` (sampled at ascending `grid`) within half the
    spacing either side of it: 5 m apart, the points would otherwise step over the tightest metre of a bend."""
    out = np.interp(points, grid, values)
    if len(points) < 2:
        return out
    half = np.diff(points) / 2
    sel = (grid >= points[0] - half[0]) & (grid <= points[-1] + half[-1])
    owner = np.searchsorted(points[:-1] + half, grid[sel])
    np.minimum.at(out, owner, values[sel])
    return out


def write(path: Path, line: AiLine) -> None:
    n = len(line.pos)
    out = [struct.pack("<4i", 7, n, 0, 0)]
    pts = np.zeros(n, dtype=[("pos", "<f4", 3), ("len", "<f4"), ("id", "<i4")])
    pts["pos"], pts["len"], pts["id"] = line.pos, line.length, np.arange(n)
    out.append(pts.tobytes())
    out.append(struct.pack("<i", n))
    out.append(line.extra.astype("<f4").tobytes())
    out.append(struct.pack("<i", 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(out))


def read(path: Path) -> AiLine:
    data = path.read_bytes()
    version, n, _lap, _samples = struct.unpack_from("<4i", data, 0)
    if version != 7:
        raise ValueError(f"fast_lane.ai version {version}, expected 7")
    o = 16
    pts = np.frombuffer(data, dtype=[("pos", "<f4", 3), ("len", "<f4"), ("id", "<i4")], count=n, offset=o)
    o += 20 * n
    (extra_n,) = struct.unpack_from("<i", data, o)
    o += 4
    extra = np.frombuffer(data, dtype="<f4", count=extra_n * EXTRA_FIELDS, offset=o).reshape(extra_n, EXTRA_FIELDS)
    o += 72 * extra_n
    (has_grid,) = struct.unpack_from("<i", data, o)
    o += 4
    if has_grid != 0 or o != len(data):
        raise ValueError("unexpected grid or trailing bytes in fast_lane.ai")
    return AiLine(pos=pts["pos"].astype(float), length=pts["len"].astype(float), extra=extra.astype(float))
