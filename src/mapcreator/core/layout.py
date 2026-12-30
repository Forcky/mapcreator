"""Layouts (driving directions) and the AC_* logic dummies for each.

A point-to-point track needs:
- AC_AB_START_L/R and AC_AB_FINISH_L/R: timing gates just outside each road edge
  (L = left of the driving direction).
- AC_PIT_k and AC_START_k: where cars spawn, one pair of dummies per grid spot
  (`grid`). The track won't load without AC_PIT_0. Content Manager offers as many
  AI opponents as there are pit boxes less one, so a single spot meant none, and an
  online server takes no more cars than there are pit boxes. A road long enough for
  it has its start gate further in, with up to CARS_MAX cars behind it (`start_place`).
- AC_HOTLAP_START_0: the hot-lap spawn, further back so the car is moving at the gate.

A circuit (`core.circuit`, `RoadModel.closed`) has laps: AC_TIME_0_L/R is the start/finish line, where a point-to-point
track has its start gate, and AC_TIME_1 and AC_TIME_2 split the lap into three sectors. It has no AC_AB_* gates, no
run-off and no end walls.

Spawn dummies point +Z along the driving direction with +Y up, and sit 0.3 m
above the road. That's inside the 0.15-0.35 m window one open-source generator
validated in game; others use 0.5 m. Confirmed at M3: the car lands on all four
wheels, facing along the road.

The finish gate leaves a run-off of real road after it (`finish_distance`).
With 50 m, AC's AI crossed the finish, reached the end of its line, turned
round and left the road (M3). The AI line stops `AI_END_SHORT_M` before the
road's end, the track stage ramps the AI down over the run-off
(`ai_line.runoff_hints`), and the mesh stage closes both ends of the road with
invisible walls (`roadside.end_walls`). With one flat hint of half pace and the
line running to the end, the AI still reached the end wall at about 45 km/h,
and AC put it back at the start (in game, 3 Nov). With the pace ramping to 0.05
it crawled past the end of its line and off the road, and on a straight run-off
it barely slowed at all: a hint scales AC's corner speed, so only 0 stops a car
on a straight. With the last pace 0, the AI stops on the road 60 m before the
end of its line, in both layouts (in game, 4 Nov).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mapcreator.core import circuit, kerbs
from mapcreator.core.scene import Dummy, LocalFrame

GATE_FROM_END_M = 50.0  # the start gate, from the layout's start; also the shortest run-off
# A circuit's start line stands there too, but not within LAP_START_CLEAR_M of a bend this tight: a visitor's loop had it in
# the middle of an 18 m corner, one way round (30 Dec 2026). Nor where a car has to brake for a bend after it: AC's AI
# doesn't look past the end of its line, which is the start line, and on that loop all six cars came to it at 181 km/h and
# ran off 25 m on. So a quick car needn't brake there, nor for LAP_START_FREE_M more: one that gains LAP_CAR_GAINS as far as
# LAP_CAR_KMH (those six gained about 3), brakes at LAP_CAR_BRAKES and turns at LAP_CAR_TURNS (a little under what AI cars do).
LAP_START_BEND_M = 30.0
LAP_START_CLEAR_M = 10.0
LAP_START_GRID_M = 40.0  # and the first eight of the grid behind it are clear of one too, where there's such a place
LAP_START_FULL_GRID_M, LAP_START_MOVES_M = 110.0, 300.0  # and all CARS_MAX of it, if that place isn't further off than this
LAP_START_FREE_M = 20.0
LAP_CAR_KMH, LAP_CAR_GAINS, LAP_CAR_BRAKES, LAP_CAR_TURNS = 200.0, 3.5, 7.0, 9.81  # m/s^2 but for the first
LAP_FREE_M_S = 0.05  # over the speed it may have by no more than this, a car needn't brake
LAP_BEND_OVER_M = 20.0  # a bend's radius is averaged over this: the AI's line cuts across a shorter one
MIN_LENGTH_M = 2 * GATE_FROM_END_M + 20  # the shortest layout with room for its start and finish gates
RUNOFF_M = 250.0  # road left after the finish gate, to brake and stop on
RUNOFF_SHARE = 0.15  # at most this share of a short route
# Where the road past the finish is too narrow for two abreast, the cars that have finished wait one behind the other from
# the STOP board back, this far apart: with 24, fifteen filled the 124 m between Blackfish Road's finish and its board and
# the last six never crossed the line (in game, 27 Dec 2026). So the board stands far enough past the finish for all of them
# (`queue_m`), with this much road after it, as after any other's, the run-off at most this share of the road.
QUEUE_CAR_M = 8.5
RUNOFF_AFTER_BOARD_M = 125.0
QUEUE_RUNOFF_SHARE = 0.2
AI_END_SHORT_M = 40.0  # the AI line stops this far before the road's end, short of the end wall
# The AI's pace from the finish on, as (metres before the end of its line, pace): it eases off after the finish
# and stops for good 60 m before the end of its line. A hint scales the speed AC allows for the line's curvature,
# not the car's speed, so on a straight run-off 0.5 and 0.2 change little and only 0 stops the car: with a last
# pace of 0.05 the AI held about 100 km/h down Grasstree Hill's straight reverse run-off and left the road past
# the end of its line; with 0 it stopped on the road in both layouts (in game, 4 Nov).
AI_RUNOFF_RAMP = ((150.0, 0.5), (60.0, 0.2), (0.0, 0.0))
# The stop (pace 0) starts at least this far past the finish gate. The AI brakes for it and stops at its start, so on
# a short run-off with the finish gate moved out of a side road's mouth it stopped short of the gate: New Town
# reverse (Pedder Street, 672 m, in game on 16 Dec), gate 5.3 m on to 576.5 m, the stop from 572 m, no car finished.
AI_STOP_AFTER_FINISH_M = 10.0
# With a STOP board in the run-off (`core.stage_boards`), the stop starts this far before it, so the AI halts at the
# board, as a rally car does at the Stop Control, rather than where the ramp would stop it. Blackfish Road (in game on
# 15 Dec): the board at 125 m past the finish, the stop from 150 m, every car stopped about 20 m past the board.
AI_STOP_BEFORE_BOARD_M = 5.0
# The AI's pace over unsealed road up to the finish, one hint per unsealed run (`ai_line.gravel_hints`), by the
# maintainer's decision. With no hint and GRAVEL at friction 0.88, the AI drove the gravel at near-tarmac pace (in
# game, 5 Nov): about 106 km/h on average on Hartz Road's two-lane gravel, up to 156 km/h on Lower Swamp Road's
# one lane, and in reverse there every car jumped the crest about 1.8 km in and was damaged. Like the run-off's,
# this hint scales the speed AC allows for the line's curvature, so it should slow the AI into bends but may do
# little on a straight, or over a straight crest: the GRAVEL surface's lower friction (`package.GRAVEL_SURFACE`)
# is the other lever.
AI_GRAVEL_PACE = 0.8
# And over dirt (`package.DIRT_SURFACE`, the forestry tracks research's phase 2): a little slower than over gravel, as
# its grip is lower. Untested in game; like the gravel's it scales corner speed only, so the DIRT surface's own
# friction is the lever on a straight.
AI_DIRT_PACE = 0.7
SPAWN_BEFORE_GATE_M = 8.0
HOTLAP_BEFORE_GATE_M = 30.0
SPAWN_HEIGHT_M = 0.3
# A spawn is level, whatever the road under it does. On a steep bank or hill that puts the wheels on the high side nearer
# the road, and past 18 degrees of bank under it: at Bristol Motor Speedway, on 25 degrees, cars started 15 cm under the
# road and were thrown onto their roofs (in the game, 30 Dec 2026). So a spawn there stands higher, for each wheel to be
# this far over the road.
SPAWN_WHEEL_CLEAR_M = 0.05
SPAWN_WHEEL_ALONG_M, SPAWN_WHEEL_ACROSS_M = 1.35, 0.85  # from the middle of a car to its wheels
GATE_OUTSIDE_EDGE_M = 0.5
GRID_MAX = 8  # grid spots (pit boxes) with the start gate at its usual place: the player and up to seven AI opponents
# And on a road with room for more: the start gate goes further in, so that up to this many cars stand behind it, for
# an online server as much as for AI opponents (`start_place`, and `docs/online.md`).
CARS_MAX = 24
GRID_LONG_ROAD_M = 500.0  # a road shorter than this keeps the usual place
GRID_LONG_SHARE = 0.05  # and the gate moves in by at most this share of the road
# A long grid stops short of a bend tighter than this: a street corner, a hairpin or a small roundabout's ring, where cars
# two abreast would stand across each other's way out.
GRID_BEND_RADIUS_M = 15.0
# A long grid's cars stand as far to the sides as the road leaves room for, up to this far from the centreline: one at the
# back drives out down the middle, or on a narrow road down the right, past those still parked, as players on a server come
# and go.
GRID_WIDE_SIDE_M = 2.6
GRID_LAP_SHARE = 1 / 3  # a circuit's grid takes at most this share of its lap
GRID_ROW_M = 8.0  # between rows, along the road
GRID_SIDE_M = 2.0  # a pair stands this far either side of the centreline
GRID_CAR_LONG_M = 5.0
GRID_CAR_HALF_M = 1.0  # half a car's width, with a margin: a pair needs GRID_SIDE_M + this on both sides
GRID_CLEAR_OF_START_M = 8.0  # the last row stays this far from the road's start (its end wall is 1 m in)
# Every spawn stands this far off the road mesh's vertices, along and across: the mesh has a row every metre along
# and a vertex on the crown, so a spot on the centreline at a whole metre sat exactly on one. On Lyell Highway
# forward the pole, so placed on the bridge at 40 m, fell through the deck in 4 starts of 4 (15 Dec 2026), with the
# collider whole under it; moved 12 cm off the vertex, it held in 2 of 2.
SPAWN_NUDGE_ALONG_M = 0.13
SPAWN_NUDGE_ACROSS_M = 0.07
# A timing gate that would stand in a side road's mouth moves along the road to the nearest place clear of it, this
# much past the mouth's end (the mouth already has its margin), by at most GATE_SHIFT_MAX_M. A start gate moved back
# stays this far ahead of the grid's front spot, so the front car starts behind the line.
GATE_CLEAR_M = 0.5
START_LEAST_M = 12.0  # a start line given its place has room for a car behind it, clear of the end wall
GATE_SHIFT_MAX_M = 40.0
# With nowhere clear that near, as beside a wide junction or another carriageway, a gate that must fit moves this far:
# a stage timed from a little further along beats a build that fails.
GATE_SHIFT_FAR_M = 150.0
GATE_AHEAD_OF_GRID_M = 4.0
# A gate with an end on the road as built (`gate_distances`' `fits`: a driveway's crossover, a car park's mouth, any
# drivable surface past the kerb the mouths don't cover) moves too, to the nearest place, looked for this often along
# the road, where both ends stand off it. Two Canberra builds failed validation that way on 21 Dec 2026.
GATE_STEP_M = 0.5
# A circuit's lap is split into three sectors, as AC's own circuits are: apps that show split times expect three. A
# sector gate that would stand in a side road's mouth may move further than a start gate, as nothing stands on it: up
# to this share of a sector.
SECTORS = 3
SECTOR_REACH = 0.4


@dataclass(frozen=True)
class Layout:
    key: str  # folder id; "" for a single-layout track
    reverse: bool
    label: str


def layouts_for(choice: str) -> list[Layout]:
    if choice == "forward":
        return [Layout("", False, "")]
    if choice == "reverse":
        return [Layout("", True, "")]
    return [Layout("forward", False, "forward"), Layout("reverse", True, "reverse")]


@dataclass(frozen=True)
class RaceGrid:
    """A race track's grid: two abreast, the front row's boxes `front_m` behind the start line. The defaults are
    Baskerville's, as painted, for a track whose own grid isn't known."""

    rows: int = 13
    row_m: float = 15.93
    column_m: float = 5.1
    front_m: float = 0.7
    pole: str = "right"  # of the direction of travel

    @classmethod
    def from_fact(cls, fact: dict | None) -> RaceGrid:
        f = fact or {}
        d = cls()
        return cls(int(f.get("rows", d.rows)), float(f.get("row_pitch_m", d.row_m)),
                   float(f.get("column_gap_m", d.column_m)), float(f.get("front_behind_line_m", d.front_m)),
                   str(f.get("pole", d.pole)))


RACE_CAR_BACK_M = 3.3  # from a race grid box's front to the middle of the car in it


@dataclass
class RoadModel:
    """What the logic needs about the road, in driving order for one layout."""

    d: np.ndarray  # distance from this layout's start
    e: np.ndarray
    n: np.ndarray
    z: np.ndarray  # centreline surface height
    heading: np.ndarray  # direction of travel, radians (east = 0, CCW)
    half_left: np.ndarray  # relative to the direction of travel
    half_right: np.ndarray
    slope_left: np.ndarray
    slope_right: np.ndarray
    curvature: np.ndarray  # + = turning left in the direction of travel
    grade: np.ndarray  # dz/dd in the direction of travel
    # A kerb's weight (0..1) each side, on a kerbed town stretch (`core.kerbs`); None for none.
    kerb_left: np.ndarray | None = None
    kerb_right: np.ndarray | None = None
    closed: bool = False  # a circuit: the last station is the first again (`core.circuit`)
    # How much of each half is a passing place's (`core.passing_places`), where the AI cars' line doesn't go; None for none.
    aside_left: np.ndarray | None = None
    aside_right: np.ndarray | None = None
    start_m: float = GATE_FROM_END_M  # the start gate's place, before anything in its way moves it
    race_grid: RaceGrid | None = None  # a race track's painted grid
    taken: frozenset[int] = frozenset()  # grid spots left out, as something solid stands too near (`leave_out_taken`)
    finish_m: float | None = None  # the finish gate's place where it isn't `finish_distance`'s
    own_start: bool = False  # a hillclimb from its own start line (`run_between`): the usual grid, however far in that is

    def run_between(self, start: float | None, finish: float | None) -> None:
        """Put a point-to-point layout's start and finish gates at these places, as near as its road leaves room for:
        a car behind the start, and the shortest run-off after the finish."""
        if start is not None:
            self.start_m, self.own_start = max(start, START_LEAST_M), True
        if finish is not None:
            self.finish_m = min(finish, self.length - GATE_FROM_END_M)

    @property
    def finish(self) -> float:
        """The finish gate's place, before anything in its way moves it."""
        return finish_distance(self.length) if self.finish_m is None else self.finish_m

    @classmethod
    def from_arrays(cls, s, xy, z, heading, curvature, grade, half_l, half_r, slope_l, slope_r,
                    reverse: bool, kerb_l=None, kerb_r=None, aside_l=None, aside_r=None) -> "RoadModel":
        closed = circuit.is_closed(xy)
        if not reverse:
            road = cls(s - s[0], xy[:, 0], xy[:, 1], z, heading, half_l, half_r, slope_l, slope_r, curvature, grade,
                       kerb_l, kerb_r, closed, aside_l, aside_r)
        else:
            r = slice(None, None, -1)
            road = cls(s[-1] - s[r], xy[r, 0], xy[r, 1], z[r], heading[r] + np.pi, half_r[r], half_l[r],
                       slope_r[r], slope_l[r], -curvature[r], -grade[r],
                       kerb_r[r] if kerb_r is not None else None, kerb_l[r] if kerb_l is not None else None, closed,
                       aside_r[r] if aside_r is not None else None, aside_l[r] if aside_l is not None else None)
        if not closed:
            road.start_m = start_place(road)
            queue = queue_m(road)
            runoff = min(queue + RUNOFF_AFTER_BOARD_M, QUEUE_RUNOFF_SHARE * road.length)
            if queue and runoff > road.length - road.finish:
                road.finish_m = road.length - runoff
        else:
            road.start_m = lap_start(road)
        return road

    def unrolled(self, start: float, before_m: float, after_m: float) -> tuple["RoadModel", float]:
        """A circuit's road as a line with two ends: from `before_m` or more before `start` to `after_m` or more past a
        whole lap on from it, going round again as often as that takes; and how far along it `start` is."""
        step = float(self.d[1] - self.d[0])
        lap = len(self.d) - 1  # stations; the last is the first
        first = int(np.floor((start - before_m) / step))
        last = int(np.ceil((start + self.length + after_m) / step))
        k = np.arange(first, last + 1) % lap

        def of(a):
            return None if a is None else np.asarray(a)[k]

        road = RoadModel(np.arange(len(k)) * step, of(self.e), of(self.n), of(self.z), np.unwrap(of(self.heading)),
                         of(self.half_left), of(self.half_right), of(self.slope_left), of(self.slope_right),
                         of(self.curvature), of(self.grade), of(self.kerb_left), of(self.kerb_right),
                         aside_left=of(self.aside_left), aside_right=of(self.aside_right))
        return road, start - first * step

    def _kerb(self, side: str) -> np.ndarray:
        k = self.kerb_left if side == "L" else self.kerb_right
        return np.zeros(len(self.d)) if k is None else np.asarray(k, float)

    def _lane(self, side: str) -> np.ndarray:
        """That side's half without a passing place's room."""
        half, aside = (self.half_left, self.aside_left) if side == "L" else (self.half_right, self.aside_right)
        return half if aside is None else half - aside

    @property
    def face_left(self) -> np.ndarray:
        """From the centreline to the left edge the AI is told of: the kerb face where kerbed, else the road's edge."""
        return self._lane("L") + kerbs.CHANNEL_M * self._kerb("L")

    @property
    def face_right(self) -> np.ndarray:
        return self._lane("R") + kerbs.CHANNEL_M * self._kerb("R")

    @property
    def line_left(self) -> np.ndarray:
        """The left edge the racing line keeps its margin from: the kerb face, less AI_EXTRA_M, where kerbed (Q11)."""
        return self._lane("L") + (kerbs.CHANNEL_M - kerbs.AI_EXTRA_M) * self._kerb("L")

    @property
    def line_right(self) -> np.ndarray:
        return self._lane("R") + (kerbs.CHANNEL_M - kerbs.AI_EXTRA_M) * self._kerb("R")

    @property
    def length(self) -> float:
        return float(self.d[-1])

    def at(self, d: float) -> dict:
        if self.closed:
            d = d % self.length

        def f(a):
            return float(np.interp(d, self.d, a))

        h = float(np.interp(d, self.d, np.unwrap(self.heading)))
        return {"e": f(self.e), "n": f(self.n), "z": f(self.z), "heading": h, "half_left": f(self.half_left),
                "half_right": f(self.half_right), "slope_left": f(self.slope_left),
                "slope_right": f(self.slope_right)}


def finish_distance(length: float) -> float:
    """Where the finish gate goes on a layout of `length` metres: before a run-off of real road."""
    return length - max(GATE_FROM_END_M, min(RUNOFF_M, RUNOFF_SHARE * length))


def lap_start(road: RoadModel) -> float:
    """Where a circuit with no start line of its own has it: GATE_FROM_END_M on from the seam, or the nearest place to
    that, either way, that is clear of a tight bend, with the front of its grid, and where no car has to brake
    (LAP_START_FREE_M). The seam itself is on a straight (`circuit.seam`)."""
    n = max(int(road.length), 1)  # a place a metre, near enough
    step = road.length / n
    bend = np.interp((np.arange(n) + 0.5) * step, road.d, road.curvature)

    def around(a: np.ndarray, back_m: float, on_m: float, how) -> np.ndarray:
        """`how` (np.maximum or np.add) over each place's stretch from `back_m` before it to `on_m` after it."""
        out = a
        for k in range(1, math.ceil(back_m / step) + 1):
            out = how(out, np.roll(a, k))
        for k in range(1, math.ceil(on_m / step) + 1):
            out = how(out, np.roll(a, -k))
        return out

    half = LAP_BEND_OVER_M / 2
    mean = np.abs(around(bend, half, half, np.add)) / (2 * math.ceil(half / step) + 1)
    comes, may = quick_car(mean, step)
    free = around(comes - may, 0.0, LAP_START_FREE_M, np.maximum) <= LAP_FREE_M_S
    full, eight, clear = (around(np.abs(bend), back, LAP_START_CLEAR_M, np.maximum) <= 1.0 / LAP_START_BEND_M
                          for back in (LAP_START_FULL_GRID_M, LAP_START_GRID_M, LAP_START_CLEAR_M))
    at = np.arange(n) * step
    away = np.abs((at - GATE_FROM_END_M + road.length / 2) % road.length - road.length / 2)
    for good in (free & full & (away <= LAP_START_MOVES_M), free & eight, free & clear, clear):
        if good.any():
            best = np.argmin(np.where(good, away, np.inf))
            return GATE_FROM_END_M if away[best] < step else float(at[best])
    return GATE_FROM_END_M


def quick_car(bend: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Every `step` metres round a lap of these bends (1/m, averaged over LAP_BEND_OVER_M), how fast a quick car can be by what
    it has come through, and how fast it may be for what lies ahead (m/s, by LAP_CAR_KMH and on). Over the second, it has to
    brake."""
    top = np.minimum(LAP_CAR_TURNS / np.maximum(bend, 1e-6), (LAP_CAR_KMH / 3.6) ** 2)  # squared
    return (np.sqrt(_carried(top, 2 * LAP_CAR_GAINS * step)),
            np.sqrt(_carried(top[::-1], 2 * LAP_CAR_BRAKES * step)[::-1]))


def _carried(top: np.ndarray, gain: float) -> np.ndarray:
    """Round a lap, the most each place can have where no place has more than its `top`, nor `gain` more than the last."""
    n = len(top)
    k = np.arange(2 * n)
    return (np.minimum.accumulate(np.tile(top, 2) - gain * k) + gain * k)[n:]


def start_place(road: RoadModel) -> float:
    """Where a road with two ends has its start gate: GATE_FROM_END_M in, or further where that gives more cars a place
    behind it (`_long_grid`), only as far as the most cars need, on a road of GRID_LONG_ROAD_M or more. It moves in by at
    most GRID_LONG_SHARE of the road, so a short or narrow road has as many cars as fit in that, and one where no more fit
    than before keeps the usual place."""
    best, cars = GATE_FROM_END_M, len(_usual_grid(road, GATE_FROM_END_M, GRID_MAX))
    if road.length < GRID_LONG_ROAD_M:
        return best
    most = GATE_FROM_END_M + GRID_LONG_SHARE * road.length
    for start in np.arange(GATE_FROM_END_M, most, GRID_ROW_M)[1:]:
        n = len(_long_grid(road, float(start)))
        if n > cars:
            best, cars = float(start), n
        if cars >= CARS_MAX:
            break
    return best


def queue_m(road: RoadModel) -> float:
    """The road a long grid's cars need between the finish gate and the STOP board, to wait at it one behind the other; 0
    where the run-off is wide enough for two abreast all along, as they queue closer there (24 cars took 53 m on Grasstree
    Hill), and for the usual grid."""
    if not _start_moved_in(road):
        return 0.0
    past = np.arange(finish_distance(road.length), road.length - AI_END_SHORT_M, GRID_ROW_M)
    if min(_room(road, float(d)) for d in past) >= GRID_SIDE_M:
        return 0.0
    return QUEUE_CAR_M * len(grid(road))


def grid(road: RoadModel) -> list[tuple[float, float]]:
    """Grid spots as (distance along the layout, offset from the centreline, + = left), front first, without those
    `leave_out_taken` found something solid too near to.

    With the start gate in its usual place, or on a circuit, `_usual_grid`: up to GRID_MAX, and CARS_MAX on a circuit,
    which has the lap's own road behind its line. With the gate further in (`start_place`), `_long_grid`.

    A race track's cars stand in its painted boxes (`RaceGrid`), pole first.
    """
    if road.race_grid is not None:
        spots = _painted_grid(road, road.race_grid)
    elif _start_moved_in(road):
        spots = _long_grid(road, road.start_m)
    else:
        spots = _usual_grid(road, road.start_m, CARS_MAX if road.closed else GRID_MAX)
    return [spot for k, spot in enumerate(spots) if k not in road.taken]


def _start_moved_in(road: RoadModel) -> bool:
    """Whether `start_place` put the start gate further in than usual, for a long grid. A hillclimb's own start line isn't
    that: its cars leave one at a time, so the first stands on the centreline as on any usual grid."""
    return not road.closed and not road.own_start and road.start_m > GATE_FROM_END_M


def _painted_grid(road: RoadModel, g: RaceGrid) -> list[tuple[float, float]]:
    spots = []
    for k in range(2 * g.rows):
        d = road.start_m - g.front_m - RACE_CAR_BACK_M - (k // 2) * g.row_m
        left = (k % 2 == 0) == (g.pole == "left")
        p = road.at(d)
        room = p["half_left" if left else "half_right"] - GRID_CAR_HALF_M
        off = min(g.column_m / 2, max(room, 0.0))
        spots.append((d, off if left else -off))
    return spots


def _room(road: RoadModel, d: float) -> float:
    """How far to either side of the centreline a car can stand at `d` with all of it on the road; a pair needs
    GRID_SIDE_M."""
    p = road.at(d)
    return min(p["half_left"], p["half_right"]) - GRID_CAR_HALF_M


def _long_grid(road: RoadModel, start_m: float) -> list[tuple[float, float]]:
    """Rows two abreast from SPAWN_BEFORE_GATE_M before a start gate at `start_m`, GRID_ROW_M apart, back to the road's
    start or a bend tighter than GRID_BEND_RADIUS_M, up to CARS_MAX. A pair stands as wide apart as the road has room for,
    with a car's way out between them. Where it's too narrow for two, one stands as far to the left, with the way out on its
    right."""
    spots: list[tuple[float, float]] = []
    d = start_m - SPAWN_BEFORE_GATE_M
    while d >= GRID_CLEAR_OF_START_M and len(spots) < CARS_MAX and not _bends(road, d - GRID_CAR_LONG_M / 2, d + GRID_ROW_M):
        off = min(_room(road, d), GRID_WIDE_SIDE_M)
        spots += [(d, off), (d, -off)] if off >= GRID_SIDE_M else [(d, max(off, 0.0))]
        d -= GRID_ROW_M
    return spots[:CARS_MAX]


def _usual_grid(road: RoadModel, start_m: float, most: int) -> list[tuple[float, float]]:
    """Spot 0 is on the centreline, SPAWN_BEFORE_GATE_M before the start gate at `start_m`, where M3 checked the spawn.
    Behind it come pairs, GRID_ROW_M apart, or single file where the road is too narrow for two cars side by side, as
    many as fit before the road's start, up to `most`. A circuit has the lap's own road behind it, so always GRID_MAX, the
    last of them at distances below 0 where it's single file; past GRID_MAX, those before the first bend tighter than
    GRID_BEND_RADIUS_M and within GRID_LAP_SHARE of the lap."""
    front = start_m - SPAWN_BEFORE_GATE_M
    spots = [(front, 0.0)]
    d = front
    while len(spots) < most:
        d -= GRID_ROW_M
        if d < GRID_CLEAR_OF_START_M and not road.closed:  # a circuit's road runs on behind its start
            break
        if len(spots) >= GRID_MAX and (front - d > GRID_LAP_SHARE * road.length or _bends(road, d, d + GRID_ROW_M)):
            break
        spots += ([(d, GRID_SIDE_M), (d, -GRID_SIDE_M)] if _room(road, d) >= GRID_SIDE_M else [(d, 0.0)])[:most - len(spots)]
    return spots


def _bends(road: RoadModel, a: float, b: float) -> bool:
    """Whether the road has a bend tighter than GRID_BEND_RADIUS_M between `a` and `b`, as distances along the layout."""
    at = np.arange(a, b, 1.0)
    if road.closed:
        at = at % road.length
    return bool((np.abs(np.interp(at, road.d, road.curvature)) > 1.0 / GRID_BEND_RADIUS_M).any())


def leave_out_taken(road: RoadModel, frame: LocalFrame, clear: Callable[[np.ndarray], bool]) -> int:
    """Leaves out of a longer grid the spots that aren't `clear`, asked with where the spawn stands (AC x, y and z), as a
    post, pole or trunk beside the road is there first. How many it left out. The first GRID_MAX of a circuit and every spot
    of a usual grid stay, as they did before there were more; and never fewer than one."""
    first = GRID_MAX if road.closed else 0
    if road.race_grid is not None or not (road.closed or _start_moved_in(road)):
        return 0
    road.taken = frozenset()
    spots = [np.array(spawn_at(road, frame, d, offset)) for name, d, offset in spawn_spots(road)
             if name.startswith("AC_START_")]
    taken = {k for k, at in enumerate(spots) if k >= first and not clear(at)}
    road.taken = frozenset(taken if len(taken) < len(spots) else taken - {0})
    return len(road.taken)


def _forward_ac(heading: float) -> list[float]:
    # Direction of travel (cos h, sin h) in E/N -> AC (x = east, z = -north).
    return [float(np.cos(heading)), 0.0, float(-np.sin(heading))]


def clear_gate(d: float, avoid: list[tuple[float, float]], lo: float, hi: float,
               max_shift_m: float = GATE_SHIFT_MAX_M, fits: Callable[[float], bool] | None = None) -> float:
    """Where a timing gate due at `d` goes: `d` itself, or, where that falls in one of the `avoid` stretches (side
    roads' mouths, as metres from the layout's start) or `fits` says a gate there wouldn't stand clear, the nearest
    place within `max_shift_m` that's clear of all of them, fits, and lies between `lo` and `hi`. With `fits` and
    nowhere clear that near, the nearest within GATE_SHIFT_FAR_M, then the nearest that at least fits, in a mouth or not: `fits` is
    what validation checks. With nowhere at all, it stays at `d`."""
    if fits is not None:
        for stretches, shift in ((avoid, max_shift_m), (avoid, GATE_SHIFT_FAR_M), ([], GATE_SHIFT_FAR_M)):
            x = _nearest_clear(d, stretches, lo, hi, shift, fits)
            if x is not None:
                return x
        return d
    x = _nearest_clear(d, avoid, lo, hi, max_shift_m, None)
    return d if x is None else x


def _nearest_clear(d: float, avoid: list[tuple[float, float]], lo: float, hi: float, max_shift_m: float,
                   fits: Callable[[float], bool] | None) -> float | None:
    def blocked(x: float) -> bool:
        return any(a <= x <= b for a, b in avoid) or (fits is not None and not fits(x))

    if not blocked(d):
        return d
    # Every stretch's ends are where the gate could stand, and with `fits` every GATE_STEP_M along the road too; the
    # nearest one that's clear of all of them wins.
    options = {x for a, b in avoid for x in (a - GATE_CLEAR_M, b + GATE_CLEAR_M)}
    if fits is not None:
        steps = int(max_shift_m / GATE_STEP_M)
        options |= {d + k * GATE_STEP_M for k in range(-steps, steps + 1) if k}
    for x in sorted(options, key=lambda x: (abs(x - d), x)):
        if abs(x - d) <= max_shift_m and lo <= x <= hi and not blocked(x):
            return float(x)
    return None


def gate_distances(road: RoadModel, avoid: list[tuple[float, float]] = (),
                   fits: Callable[[float], bool] | None = None) -> tuple[float, ...]:
    """The start and finish gates, as metres from the layout's start: `road.start_m` and `road.finish`, each
    moved a few metres where it would stand in a side road's mouth (`avoid`), or where `fits` (a gate's distance) says
    an end would stand on the road as built. The start gate stays ahead of the grid's front spot and the finish leaves
    at least GATE_FROM_END_M of run-off. A circuit's: its start/finish line, placed as a start gate is, and its two
    sector gates, a third and two thirds of a lap on from it (`SECTOR_REACH`)."""
    start = clear_gate(road.start_m, list(avoid), road.start_m - SPAWN_BEFORE_GATE_M + GATE_AHEAD_OF_GRID_M,
                       road.start_m + road.length / 2 - GATE_FROM_END_M, fits=fits)
    if road.closed:
        third = road.length / SECTORS
        sectors = [(start + k * third) % road.length for k in range(1, SECTORS)]
        return start, *(clear_gate(d, list(avoid), d - SECTOR_REACH * third, min(d + SECTOR_REACH * third, road.length),
                                   third * SECTOR_REACH, fits) for d in sectors)
    finish = clear_gate(road.finish, list(avoid), road.length / 2, road.length - GATE_FROM_END_M,
                        fits=fits)
    return start, finish


def gate_names(road: RoadModel) -> tuple[str, ...]:
    """The timing gates' dummies, less their _L and _R, in `gate_distances`' order."""
    return tuple(f"AC_TIME_{k}" for k in range(SECTORS)) if road.closed else ("AC_AB_START", "AC_AB_FINISH")


def gate_ends(road: RoadModel, frame: LocalFrame, d: float,
              wider: list[tuple[float, float, float]] = ()) -> list[tuple[str, np.ndarray]]:
    """A timing gate's two ends at `d` metres along, ("L" or "R", AC position), as `logic_dummies` places them:
    GATE_OUTSIDE_EDGE_M past the road's edge at the edge's height, and `wider`'s metres further where it applies."""
    p = road.at(d)
    left = np.array([-np.sin(p["heading"]), np.cos(p["heading"])])
    extra = max([m for a, b, m in wider if a <= d <= b], default=0.0)
    out = []
    for side, half, slope, sign in (("L", p["half_left"], p["slope_left"], 1.0),
                                    ("R", p["half_right"], p["slope_right"], -1.0)):
        off = half + GATE_OUTSIDE_EDGE_M + extra
        e, n = np.array([p["e"], p["n"]]) + sign * left * off
        h = p["z"] - slope * half
        out.append((side, frame.to_ac(e, n, h)))
    return out


def logic_dummies(road: RoadModel, frame: LocalFrame, avoid: list[tuple[float, float]] = (),
                  wider: list[tuple[float, float, float]] = (),
                  gates: tuple[float, ...] | None = None) -> list[Dummy]:
    """The layout's AC_* dummies. `avoid`: side roads' mouths, as (from, to) metres from the layout's start, which
    the timing gates move clear of (`gate_distances`). The grid, the hot-lap spawn, the AI line and its hints keep to
    the gates' usual places. `wider`: stretches where drivable ground runs on past the road's edge on both sides (a
    bridge's kerb strip, `core.bridges`), as (from, to, metres): a gate there reaches that much further out. `gates`:
    the start and finish gates' distances, where the caller has placed them already (`gate_distances` with `fits`);
    else `gate_distances` places them clear of `avoid`."""
    if road.length < MIN_LENGTH_M:  # the route stage refuses a route this short first (`route_stage.RouteTooShort`)
        raise ValueError(f"route of {road.length:.0f} m is too short for start and finish gates")
    out: list[Dummy] = []

    def gate(prefix: str, d: float) -> None:
        forward = _forward_ac(road.at(d)["heading"])
        for side, pos in gate_ends(road, frame, d, wider):
            out.append(Dummy(f"{prefix}_{side}", pos.tolist(), forward))

    names = gate_names(road)
    for prefix, d in zip(names, gates if gates is not None else gate_distances(road, avoid), strict=True):
        gate(prefix, d)
    for name, d, offset in spawn_spots(road):
        out.append(Dummy(name, spawn_at(road, frame, d, offset), _forward_ac(road.at(d)["heading"])))
    return out


def spawn_at(road: RoadModel, frame: LocalFrame, d: float, offset: float) -> list[float]:
    """Where a spawn stands (AC x, y and z): SPAWN_HEIGHT_M above the road `offset` metres left of its centreline, or
    higher on a steep one (SPAWN_WHEEL_CLEAR_M)."""
    p = road.at(d)
    left = np.array([-np.sin(p["heading"]), np.cos(p["heading"])])
    e, n = np.array([p["e"], p["n"]]) + left * offset

    def surface(d: float, offset: float) -> float:
        # The road falls from its crown to each edge: follow it, so an offset spot sits as high above the road.
        p = road.at(d if road.closed else min(max(d, 0.0), road.length))
        return p["z"] - (p["slope_left"] if offset > 0 else p["slope_right"]) * abs(offset)

    highest = max(surface(d + along * SPAWN_WHEEL_ALONG_M, offset + across * SPAWN_WHEEL_ACROSS_M)
                  for along in (-1, 1) for across in (-1, 1))
    here = surface(d, offset)
    return frame.to_ac(e, n, max(here + SPAWN_HEIGHT_M, highest + SPAWN_WHEEL_CLEAR_M)).tolist()


def spawn_spots(road: RoadModel) -> list[tuple[str, float, float]]:
    """Every spawn's (dummy name, distance along the layout, offset from the centreline, + = left): the grid's pit
    and start spots, then the hot-lap spawn, each nudged off the road mesh's vertices (SPAWN_NUDGE_ALONG_M). They keep
    their usual places whatever the gates do."""
    hotlap = road.start_m - HOTLAP_BEFORE_GATE_M
    if not road.closed and hotlap < GRID_CLEAR_OF_START_M:  # no road to run up on: a standing start
        hotlap = road.start_m - SPAWN_BEFORE_GATE_M
    spots = [*grid(road), (hotlap, 0.0)]
    # Off the road mesh's vertices (SPAWN_NUDGE_ALONG_M): a centreline spot moves to the left, a pair's spot outward.
    spots = [(d + SPAWN_NUDGE_ALONG_M, offset + (SPAWN_NUDGE_ACROSS_M if offset >= 0 else -SPAWN_NUDGE_ACROSS_M))
             for d, offset in spots]
    out = []
    for k, (d, offset) in enumerate(spots[:-1]):
        out += [(f"AC_PIT_{k}", d, offset), (f"AC_START_{k}", d, offset)]
    return out + [("AC_HOTLAP_START_0", *spots[-1])]


def spawn_xy(road: RoadModel) -> np.ndarray:
    """Where the spawns stand, as (east, north) in the road's CRS (`spawn_spots`)."""
    out = []
    for _, d, offset in spawn_spots(road):
        p = road.at(d)
        out.append((p["e"] - np.sin(p["heading"]) * offset, p["n"] + np.cos(p["heading"]) * offset))
    return np.array(out, float).reshape(-1, 2)
