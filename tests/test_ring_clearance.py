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


def test_the_room_is_kept_from_the_island_and_the_outer_edge():
    road = _road(RING, 0.0)
    left, right = ai_line.ring_clearance(road, [(*ARC, "right")])
    on = (road.d >= ARC[0]) & (road.d <= ARC[1])
    assert np.all(right[on] == ai_line.RING_ISLAND_M) and np.all(left[on] == ai_line.RING_OUTER_M)
    assert np.all(right[~on] == 0) and np.all(left[~on] == 0)
    left, right = ai_line.ring_clearance(road, [(*ARC, "left")])
    assert np.all(left[on] == ai_line.RING_ISLAND_M) and np.all(right[on] == ai_line.RING_OUTER_M)


def test_the_line_keeps_the_room_round_the_island():
    free = _build()
    line = _build([(*ARC, "right")])
    on = (line.station >= ARC[0]) & (line.station <= ARC[1])
    free_on = (free.station >= ARC[0]) & (free.station <= ARC[1])
    assert free.extra[free_on, 6].min() < ai_line.RING_ISLAND_M - 0.5  # the racing line hugged the island
    assert line.extra[on, 6].min() >= ai_line.RING_ISLAND_M - 0.05
    # And from the outer edge: the 7 m road has room for both.
    assert line.extra[on, 5].min() >= ai_line.RING_OUTER_M - 0.05
    # Well before the ring the line is where it was.
    before = free.station < ARC[0] - 100
    assert np.allclose(free.offset[before], np.interp(free.station[before], line.station, line.offset), atol=0.02)


def test_too_narrow_for_both_the_island_room_holds():
    road = _road(RING, 0.0, half=2.4)  # 4.8 m: short of 2.05 + 2.95 m
    line = ai_line.build(road, FRAME, end_short_m=layout.AI_END_SHORT_M, islands=[(*ARC, "right")])
    on = (line.station >= ARC[0] + 25) & (line.station <= ARC[1] - 25)  # clear of the bounds' 20 m smoothing
    assert line.extra[on, 6].min() >= ai_line.RING_ISLAND_M - 0.05
    assert line.extra[on, 5].min() >= 4.8 - ai_line.RING_ISLAND_M - 0.3


def test_no_ring_no_change():
    assert np.array_equal(_build().pos, _build(()).pos)


def test_layout_islands_follow_the_driving_direction():
    rings = [{"mouth": {"from_m": 340.0, "to_m": 384.0}, "island_side": "right"}]
    s = np.arange(10.0, 683.0)  # a road from 10 m to 682 m: 672 m long
    assert rb.layout_islands(rings, s, False) == [(330.0, 374.0, "right")]
    [(a, b, side)] = rb.layout_islands(rings, s, True)
    assert (a, b, side) == (pytest.approx(298.0), pytest.approx(342.0), "left")
