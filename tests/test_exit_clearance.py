"""Exit clearance: where the racing line apexes early, it keeps room from the outside edge for the slide
AC's AI makes out of the bend (Lyell Highway reverse at 27.25 km, in game on 10 Nov), or the bend gets a hint where
the road is too narrow for it; the validator warns where a line doesn't."""

import numpy as np
import pytest

from mapcreator.core import ai_line, layout, package, racing_line, validate
from mapcreator.core import section as sec
from mapcreator.core.layout import RoadModel
from mapcreator.core.scene import LocalFrame

FRAME = LocalFrame(500_000.0, 5_200_000.0, 10.0)
NEED = ai_line.EXIT_CLEARANCE_M


def profile(*, offsets, radius=70.0, grade=-0.045, half=3.5, n=400):
    """Arrays every metre as fast_lane.ai holds them, for a left-hander: a straight, a bend tightening to `radius`
    over 100-140 m and held there to 240 m, opening to a straight by 300 m; the line's offset from the road's middle
    (+ left, the inside) interpolated from `offsets` as (metres, offset)."""
    s = np.arange(float(n))
    r = np.interp(s, [0, 100, 140, 240, 300, n], [1000, 300, radius, radius, 1000, 1000])
    a = np.interp(s, *zip(*offsets))
    return s, r, np.ones(n), np.full(n, grade), half - a, half + a


# Like 27.25 km: on the inside (+1.2 m) as the bend tightens, across to the outside half 10 m into its tight part,
# and 1.5 m out (2.0 m from the edge) through the rest of it.
EARLY = [(0, 0.0), (120, 1.2), (150, 0.0), (180, -1.5), (300, -1.0), (400, 0.0)]
# Like 18.5 km: on the inside all through the tight part, out to the edge only once the bend has opened.
LATE = [(0, 0.0), (120, 1.2), (240, 1.0), (330, -1.2), (400, 0.0)]


def test_an_early_apex_is_found():
    found = ai_line.exit_stretches(*profile(offsets=EARLY))
    assert len(found) == 1
    x = found[0]
    # The tight part (within 10% of 70 m), and on until the bend opens past 1.5 x its radius, 2-3 m after it.
    assert 135 <= x.start <= 145 and 240 <= x.end <= 250 and x.left
    assert x.room == pytest.approx(2.0, abs=0.01) and x.room < NEED and x.radius_m == pytest.approx(70.0, abs=0.5)


def test_on_level_or_rising_road_only_a_line_near_the_edge_counts():
    # Mount Dandenong Tourist Road at 0.85 km (1.6 m left, most ran past the edge) against Lyell Highway forward at 4.95 km (3.3 m).
    for grade in (0.0, 0.066):
        assert len(ai_line.exit_stretches(*profile(offsets=EARLY, grade=grade))) == 1  # 2.0 m from the edge
        wide = profile(offsets=EARLY, grade=grade, half=4.3)  # 2.8 m
        assert ai_line.exit_stretches(*wide) == []
    assert len(ai_line.exit_stretches(*profile(offsets=EARLY, half=4.3))) == 1  # down 4.5%, it still counts


def test_no_stretch_for_a_late_apex_slowly_or_for_a_moment():
    assert ai_line.exit_stretches(*profile(offsets=LATE)) == []  # the line stays inside through the tight part
    # At or below MARGIN_SLOW_KMH the AI keeps close to its line: a 30 m bend's corner speed is 58 km/h.
    assert ai_line.exit_stretches(*profile(offsets=EARLY, radius=30.0)) == []
    # Across to the outside only for the last 30 m of the tight part: under EXIT_HOLD_M.
    brief = [(0, 0.0), (120, 1.2), (200, 0.5), (215, -1.5), (300, -1.0), (400, 0.0)]
    assert ai_line.exit_stretches(*profile(offsets=brief)) == []


def test_an_early_apex_in_a_bend_with_a_shallow_least_radius_is_found():
    # Like Lyell Highway forward at 38.48 km: a long bend of 72 m dipping to 64 m for a short way, so its tight part (within 10% of
    # 64 m) is under EXIT_HOLD_M long. The line crosses to the outside half 3 m into it and holds there through the
    # rest of the bend: early all the same.
    n = 400
    s = np.arange(float(n))
    r = np.interp(s, [0, 100, 160, 180, 200, 300, 360, n], [1000, 150, 64, 64, 72, 72, 1000, 1000])
    tight = s[r <= ai_line.EXIT_TIGHT * 64.0]
    assert tight[-1] - tight[0] < ai_line.EXIT_HOLD_M
    a = np.interp(s, [0, 120, tight[0], tight[0] + 6, 300, 400], [0.0, 1.2, 0.6, -1.4, -1.4, 0.0])
    assert a[int(tight[0])] > 0 and a[int(tight[0]) + 3] < 0  # inside where the tight part starts, out 3 m on
    found = ai_line.exit_stretches(s, r, np.ones(n), np.full(n, -0.069), 3.5 - a, 3.5 + a)
    assert len(found) == 1
    x = found[0]
    assert x.left and x.start == tight[0] and x.radius_m == pytest.approx(64.0, abs=0.5)
    assert x.room == pytest.approx(2.1, abs=0.01) and x.room < NEED
    # Back inside 20 m after crossing: neither the tight part nor the unbroken hold reaches EXIT_HOLD_M.
    back = np.interp(s, [0, 120, tight[0], tight[0] + 6, tight[0] + 20, tight[0] + 30, 400],
                     [0.0, 1.2, 0.6, -1.4, -1.4, 0.8, 0.0])
    assert ai_line.exit_stretches(s, r, np.ones(n), np.full(n, -0.069), 3.5 - back, 3.5 + back) == []


def closing_profile(offsets, n=420):
    """As `profile`, but the bend closes more slowly, from 200 m at 100 m to 70 m at 180 m (its closing part, within
    1.5 x its least radius, from 158 m; its tight part from 176 m), held to 280 m and open by 340 m."""
    s = np.arange(float(n))
    r = np.interp(s, [0, 100, 180, 280, 340, n], [1000, 200, 70, 70, 1000, 1000])
    a = np.interp(s, *zip(*offsets))
    return s, r, np.ones(n), np.full(n, -0.097), 3.5 - a, 3.5 + a


def test_an_apex_before_the_tight_part_counts_if_the_line_then_holds_the_outside():
    # Like 61.9 km: inside in the closing part, out from 166 m, before the tight part starts, and held there 56 m.
    earlier = [(0, 0.0), (150, 1.0), (160, 1.0), (166, 0.0), (175, -1.2), (212, -1.2), (222, 0.0), (240, 1.0), (420, 0.0)]
    found = ai_line.exit_stretches(*closing_profile(earlier))
    assert len(found) == 1
    x = found[0]
    assert 165 <= x.start <= 168 and x.room == pytest.approx(2.3, abs=0.01) and x.room < NEED
    # Back inside after 39 m: under EXIT_HOLD_M, as is a line that never comes off the inside half there.
    brief = [(0, 0.0), (150, 1.0), (160, 1.0), (166, 0.0), (175, -1.2), (195, -1.2), (205, 0.0), (240, 1.0), (420, 0.0)]
    assert ai_line.exit_stretches(*closing_profile(brief)) == []
    outside_in = [(0, 0.0), (150, -1.0), (175, -1.2), (212, -1.2), (222, 0.0), (240, 1.0), (420, 0.0)]
    assert ai_line.exit_stretches(*closing_profile(outside_in)) == []


def test_the_clearance_holds_the_line_past_the_centreline():
    s = np.linspace(0.0, 100.0, 51)
    half = np.full(len(s), 3.5)
    flat = np.zeros(len(s))
    lo, hi = racing_line.bounds(s, half, half, flat, -100.0, 1e9, 2.0, 1.2)
    assert np.allclose(lo, -2.3) and np.allclose(hi, 2.3)
    right = np.where((s >= 40) & (s <= 60), NEED, 0.0)
    lo2, hi2 = racing_line.bounds(s, half, half, flat, -100.0, 1e9, 2.0, 1.2, (flat, right))
    assert np.allclose(hi2, hi)  # the left edge's margin as before
    assert lo2[s == 50][0] == pytest.approx(NEED - 3.5)  # 0.35 m left of the centreline
    assert np.all(lo2[(s < 25) | (s > 75)] == lo[(s < 25) | (s > 75)])
    # Too narrow for it and the left margin both: the left margin holds, and the line stops at it.
    narrow = np.full(len(s), 2.0)
    lo3, hi3 = racing_line.bounds(s, narrow, narrow, flat, -100.0, 1e9, 2.0, 1.2, (flat, right))
    mid = (s >= 45) & (s <= 55)
    assert np.allclose(lo3[mid], hi3[mid]) and np.allclose(hi3[mid], 0.8)


def _road(parts, grade, half=3.5):
    """A road with bends of (metres, radius) pieces, eased over about 30 m, on a steady grade."""
    k = np.concatenate([np.full(int(m), 0.0 if r == 0 else 1.0 / r) for m, r in parts])
    k = np.convolve(k, np.ones(31) / 31, mode="same")
    s = np.arange(len(k), dtype=float)
    heading = np.concatenate([[0.0], np.cumsum((k[1:] + k[:-1]) / 2)])
    mid = (heading[1:] + heading[:-1]) / 2
    xy = np.vstack([[0.0, 0.0], np.column_stack([np.cumsum(np.cos(mid)), np.cumsum(np.sin(mid))])])
    left, right = sec.half_slopes(np.zeros(len(s)))
    return RoadModel.from_arrays(s, xy + [500_000.0, 5_200_000.0], 300.0 + grade * s, heading, k,
                                 np.full(len(s), grade), np.full(len(s), half), np.full(len(s), half), left, right,
                                 False)


# A 70 m left-hander after a 110 m entry, opening through 120 m: the line comes off the inside 50 m into the tight
# part and runs out over the rest. With EXIT_HOLD_M lowered to 10 m that counts as an early apex.
LEFT_HANDER = [(600, 0), (40, 110), (100, 70), (200, 120), (500, 0)]


def _on_file(line):
    s = np.append(np.arange(0.0, line.length[-1], 1.0), line.length[-1])

    def at(k):
        return np.interp(s, line.length, line.extra[:, k])

    return s, at(4), np.sign(at(8)), at(17), at(5), at(6)


@pytest.mark.parametrize("grade", [-0.045, 0.0, 0.066])  # down, level, and up as at Mount Dandenong's 0.85 km
def test_the_built_line_keeps_the_room_and_nothing_else_moves(monkeypatch, grade):
    road = _road(LEFT_HANDER, grade)
    monkeypatch.setattr(ai_line, "EXIT_RISING_ROOM_M", NEED)  # so this line, about 2.5 m from the edge, counts on every slope
    monkeypatch.setattr(ai_line, "EXIT_HOLD_M", float("inf"))
    free = ai_line.build(road, FRAME, end_short_m=layout.AI_END_SHORT_M)
    assert free.exits == []
    monkeypatch.setattr(ai_line, "EXIT_HOLD_M", 10.0)
    found = ai_line.exit_stretches(*_on_file(free))
    assert len(found) == 1 and found[0].room < NEED - 0.5
    line = ai_line.build(road, FRAME, end_short_m=layout.AI_END_SHORT_M)
    assert len(line.exits) == 1
    a, b, r, short = line.exits[0]
    assert not short and abs(a - found[0].start) < 5 and abs(b - found[0].end) < 5 and r == pytest.approx(70, abs=2)
    s, *_, side_right = _on_file(line)
    held = (s >= a) & (s <= b)
    assert side_right[held].min() >= NEED - ai_line.EXIT_SHORT_TOL_M  # the room from the outside (right) edge
    assert ai_line.exit_hints(line) == []
    # Up to 100 m before the stretch's ease the line is where it was.
    before = free.station < np.interp(a, line.length, line.station) - ai_line.EXIT_EASE_M - 100
    assert np.allclose(free.offset[before], np.interp(free.station[before], line.station, line.offset), atol=0.02)
    # The margin for the line's planned speed still holds from both edges, as the validator checks it.
    margin = racing_line.edge_margin(line.extra[:, 0]) - 0.2
    assert np.all(line.extra[:, 5] >= margin) and np.all(line.extra[:, 6] >= margin)


def test_a_road_too_narrow_for_the_room_gets_a_hint(monkeypatch):
    # 5.6 m wide: the line comes off the inside later, just before the tight part ends, so the hold is lowered to
    # 1 m to count it. The room would put the line 1.05 m inside, past the 0.8 m its inside margin allows.
    monkeypatch.setattr(ai_line, "EXIT_HOLD_M", 1.0)
    road = _road(LEFT_HANDER, -0.045, half=2.8)
    line = ai_line.build(road, FRAME, end_short_m=layout.AI_END_SHORT_M)
    assert len(line.exits) == 1 and line.exits[0][3]  # short of the room
    hints = ai_line.exit_hints(line)
    assert len(hints) == 1
    assert hints[0].pace == pytest.approx(0.86) and hints[0].pace * ai_line.EXIT_OVERSPEED < 1.0
    assert (hints[0].start, hints[0].end) == pytest.approx(line.exits[0][:2])
    length = float(line.station[-1] + layout.AI_END_SHORT_M)
    written = ai_line.pace_hints(length, layout.finish_distance(length), line=line, bends=hints)
    assert [q for _, _, q in written][:5] == [0.95, 0.91, 0.86, 0.91, 0.95]


@pytest.mark.parametrize("half", [2.8, 3.0, 3.2])
def test_a_narrow_road_never_pins_the_line_into_a_kink(monkeypatch, half):
    # Room from the outside edge and the inside margin met in the middle here, and the line followed every step of the
    # margin: it kinked to a radius of 4-7 m in this 70 m bend.
    monkeypatch.setattr(ai_line, "EXIT_HOLD_M", 1.0)
    line = ai_line.build(_road(LEFT_HANDER, -0.045, half=half), FRAME, end_short_m=layout.AI_END_SHORT_M)
    assert len(line.exits) == 1 and line.exits[0][3] and len(ai_line.exit_hints(line)) == 1
    assert line.extra[:, 4].min() > 65.0


def test_the_validator_warns_where_a_line_apexes_early_without_the_room(tmp_path):
    s, r, turn, grade, side_left, side_right = profile(offsets=EARLY)
    extra = np.zeros((len(s), ai_line.EXTRA_FIELDS))
    extra[:, 4], extra[:, 5], extra[:, 6], extra[:, 8], extra[:, 13], extra[:, 17] = r, side_left, side_right, 1, 1, grade
    line = ai_line.AiLine(pos=np.column_stack([s, np.full(len(s), 100.0), np.zeros(len(s))]), length=s, extra=extra)
    ini = tmp_path / "ai_hints.ini"
    ini.write_text(package.ai_hints_ini([]), encoding="ascii", newline="")
    rep = validate.Report()
    validate.exit_clearance_checks(rep, "reverse", line, ini)
    assert rep.ok and len(rep.warnings) == 1
    assert rep.warnings[0].startswith("reverse: the line apexes early in the 70 m bend at ")
    assert rep.warnings[0].endswith(f"leaves 2.0 m from the outside edge, where the AI's slide out of it needs {NEED:g} m; "
                                    "no hint is written there")
    # A line that keeps the room: no warning.
    late = profile(offsets=LATE)
    extra[:, 5], extra[:, 6] = late[4], late[5]
    rep = validate.Report()
    validate.exit_clearance_checks(rep, "reverse", line, ini)
    assert rep.warnings == [] and rep.passed == [f"reverse: no early apex short of {NEED:g} m from the outside edge"]


def test_a_line_that_only_reaches_the_middle_after_the_inside_half_is_not_an_early_apex():
    """A public build (Perth, 28 Nov 2026) failed validation with an IndexError: fast_lane.ai's rounded edge distances
    put the line exactly on the road's middle from the end of the closing part through the tight part's start, so
    it was never strictly on the outside half there. That bend is not an early apex, and nothing raises."""
    import numpy as np
    from mapcreator.core import ai_line
    n = 300
    s = np.arange(n, dtype=float)
    radius = np.full(n, 1000.0)
    radius[100:130] = 140.0  # closing part (within EXIT_OPEN of the least)
    radius[130:171] = 100.0  # tight part
    radius[171:200] = 140.0
    turn = np.ones(n)  # a left-hand bend
    grade = np.full(n, -0.05)  # descending
    side_left = np.full(n, 3.0)
    side_right = np.full(n, 3.0)  # on the middle
    side_left[100:129] = 2.0  # nearer the left edge: the inside half of a left-hander
    side_right[100:129] = 4.0
    found = ai_line.exit_stretches(s, radius, turn, grade, side_left, side_right)
    assert found == []
