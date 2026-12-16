"""Room round a roundabout's island: AC's AI cuts 0.7-0.9 m inside its line round the island (New Town, in game on
16 Dec 2026), so over a ring's arc the line keeps RING_ISLAND_M from the island's edge (`ai_line.ring_clearance`)."""

import numpy as np
import pytest

from mapcreator.core import ai_line, layout
from mapcreator.core import roundabouts as rb

from test_exit_clearance import FRAME, _road

# An S like a ring's arc, clockwise as in Australia: a left deflection in, right round a 20 m island, left out.
RING = [(300, 0), (20, 40), (40, -20), (20, 40), (300, 0)]
ARC = (310.0, 380.0)  # the mouth to the far mouth, metres along the road


def _build(islands=()):
    return ai_line.build(_road(RING, 0.0), FRAME, end_short_m=layout.AI_END_SHORT_M, islands=islands)


def test_the_room_is_kept_from_the_island_side_only():
    road = _road(RING, 0.0)
    left, right = ai_line.ring_clearance(road, [(*ARC, "right")])
    on = (road.d >= ARC[0]) & (road.d <= ARC[1])
    assert np.all(right[on] == ai_line.RING_ISLAND_M) and np.all(right[~on] == 0) and np.all(left == 0)
    left, right = ai_line.ring_clearance(road, [(*ARC, "left")])
    assert np.all(left[on] == ai_line.RING_ISLAND_M) and np.all(right == 0)


def test_the_line_keeps_the_room_round_the_island():
    free = _build()
    line = _build([(*ARC, "right")])
    on = (line.station >= ARC[0]) & (line.station <= ARC[1])
    free_on = (free.station >= ARC[0]) & (free.station <= ARC[1])
    assert free.extra[free_on, 6].min() < ai_line.RING_ISLAND_M - 0.5  # the racing line hugged the island
    assert line.extra[on, 6].min() >= ai_line.RING_ISLAND_M - 0.05
    assert line.extra[on, 5].min() >= 1.0  # and still keeps its margin from the outside
    # Well before the ring the line is where it was.
    before = free.station < ARC[0] - 100
    assert np.allclose(free.offset[before], np.interp(free.station[before], line.station, line.offset), atol=0.02)


def test_no_ring_no_change():
    assert np.array_equal(_build().pos, _build(()).pos)


def test_layout_islands_follow_the_driving_direction():
    rings = [{"mouth": {"from_m": 340.0, "to_m": 384.0}, "island_side": "right"}]
    s = np.arange(10.0, 683.0)  # a road from 10 m to 682 m: 672 m long
    assert rb.layout_islands(rings, s, False) == [(330.0, 374.0, "right")]
    [(a, b, side)] = rb.layout_islands(rings, s, True)
    assert (a, b, side) == (pytest.approx(298.0), pytest.approx(342.0), "left")


# --- A hint down a ring (`ai_line.ring_hints`) ------------------------------------------------------------------

def test_a_ring_down_a_grade_gets_the_advisory_hint():
    from test_exit_clearance import _road as road_on

    down = ai_line.build(road_on(RING, -0.05), FRAME, end_short_m=layout.AI_END_SHORT_M, islands=[(*ARC, "right")])
    [h] = ai_line.ring_hints(down, [(*ARC, "right")])
    assert h.pace == 0.62 and h.descent == pytest.approx(0.05, abs=0.005)
    assert h.start == pytest.approx(np.interp(ARC[0], down.station, down.length))
    assert h.end == pytest.approx(np.interp(ARC[1], down.station, down.length))
    # Written over the ring, eased in before it.
    total = float(down.length[-1])
    hints = ai_line.pace_hints(total + 41.5, total - 100.0, line=down, bends=[h])
    assert any(p == 0.62 for *_, p in hints)


@pytest.mark.parametrize("grade", [0.05, 0.0, -0.02])
def test_a_ring_level_uphill_or_gently_down_gets_none(grade):
    line = ai_line.build(_road(RING, grade), FRAME, end_short_m=layout.AI_END_SHORT_M, islands=[(*ARC, "right")])
    assert ai_line.ring_hints(line, [(*ARC, "right")]) == []
    assert ai_line.ring_hints(line, []) == []
