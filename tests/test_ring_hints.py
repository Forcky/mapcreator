"""Pace hints through roundabouts (`ai_line.ring_hints`): AC's AI came into New Town's ring up to 17% over its corner
speed and ran onto the island's apron and the outer kerb (in game, 14 Dec 2026), so over a ring's arc the AI is held
to a corner speed that brings it in no faster than RING_KMH."""

import math

import pytest

from mapcreator.core import ai_line

from test_bend_hints import bend_line


def ring_line(radius: float):
    """A line with a bend of `radius` from 600 m for 40 m, as the route's arc round a ring; its stations are 1.5 m
    ahead of its metres (`bend_line`)."""
    line, _ = bend_line(radius=radius, bend_from=600.0, bend_len=40.0)
    return line


def test_new_town_ring_is_held_to_ring_kmh():
    # New Town forward: the line's tightest is 21.6 m, where the AI plans about 50 km/h.
    [h] = ai_line.ring_hints(ring_line(21.6), [(590.0, 650.0)])
    corner = math.sqrt(ai_line.BEND_GRIP * ai_line.G * 21.6) * 3.6
    assert h.pace == 0.78
    assert h.pace * corner * ai_line.EXIT_OVERSPEED <= ai_line.RING_KMH
    assert (h.pace + 0.01) * corner * ai_line.EXIT_OVERSPEED > ai_line.RING_KMH
    assert h.radius_m == pytest.approx(21.6)
    # The span is the ring's, from road stations to metres along the line.
    assert h.start == pytest.approx(590.0 - ai_line.END_INSET_M)
    assert h.end == pytest.approx(650.0 - ai_line.END_INSET_M)
    assert h.start <= h.at <= h.end


def test_a_ring_the_ai_already_takes_slowly_gets_none():
    # 12 m: the AI's own corner speed, 37 km/h, with its overspeed is under RING_KMH.
    assert ai_line.ring_hints(ring_line(12.0), [(590.0, 650.0)]) == []


def test_never_below_the_advisory_speed():
    [h] = ai_line.ring_hints(ring_line(60.0), [(590.0, 650.0)])
    assert h.pace == math.ceil(math.sqrt(ai_line.BEND_ADVISORY_FRICTION / ai_line.BEND_GRIP) * 100) / 100


def test_no_ring_no_hint():
    line = ring_line(21.6)
    assert ai_line.ring_hints(line, []) == []
    assert ai_line.ring_hints(line, [(5000.0, 5050.0)]) == []  # past the line's end


def test_the_hint_is_written_over_the_ring():
    line = ring_line(21.6)
    rings = ai_line.ring_hints(line, [(590.0, 650.0)])
    total = float(line.length[-1])
    hints = ai_line.pace_hints(total + ai_line.END_INSET_M + 40.0, total - 100.0, line=line, bends=rings)
    full = [(a, b, p) for a, b, p in hints if p == 0.78]
    assert len(full) == 1
    a, b, _ = full[0]
    assert a * total == pytest.approx(588.5, abs=0.5) and b * total == pytest.approx(648.5, abs=0.5)
    # Eased in before the ring, as a bend's hint is.
    assert any(p < 1 and bb * total <= 588.6 and bb * total > 530 for aa, bb, p in hints if p != 0.78)
    assert sorted(p for *_, p in hints if 0.78 < p < 1) == [0.85, 0.85, 0.93, 0.93]
