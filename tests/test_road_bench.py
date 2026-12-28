import numpy as np
import pytest

from mapcreator.core import road_bench
from mapcreator.core.centreline import distance_to_polyline

SLOPE = 0.4


def _bench(y, middle, half=4.0):
    """How far the ground is off a hillside falling to -y, for a road cut and filled `half` either side of `middle`."""
    d = y - middle
    return np.where(np.abs(d) < half, -d * SLOPE, -np.sign(d) * np.clip(2 * half - np.abs(d), 0, half) * SLOPE)


def _hill(*middles, grade=0.03):
    def sample(x, y):
        return 100 + SLOPE * y + grade * x + sum(_bench(y, m) for m in middles)
    return sample


def _line(y=0.0, length=600.0):
    return np.column_stack([np.linspace(0, length, 31), np.full(31, float(y))])


def _why(found):
    return {t.left for t in found.stretches if t.left}


def test_a_line_on_the_hillside_moves_onto_the_road():
    f = road_bench.follow(_line(), _hill(9.0))
    inner = (f.s > 60) & (f.s < 540)
    assert np.abs(f.xy[inner, 1] - 9.0).max() < 1.0
    assert not _why(f)


def test_a_line_on_the_road_stays_exactly():
    f = road_bench.follow(_line(9.0), _hill(9.0))
    assert not f.move.any()


def test_open_ground_says_nothing():
    f = road_bench.follow(_line(), lambda x, y: 100 + 0.02 * x + 0.03 * y)
    assert not f.move.any()


def test_a_second_strip_as_near_leaves_it():
    f = road_bench.follow(_line(), _hill(11.0, -11.0))
    assert not f.move.any()
    assert _why(f) & {"rival", "flat_already"}


def test_another_mapped_road_on_the_strip_leaves_it():
    f = road_bench.follow(_line(), _hill(9.0), others=lambda xy: np.abs(xy[:, 1] - 9.0))
    assert not f.move.any()
    assert _why(f) == {"other_road"}


def test_a_stream_bed_is_too_steep():
    f = road_bench.follow(_line(), _hill(9.0, grade=0.25))
    assert not f.move.any()
    assert "too_steep" in _why(f)


def test_only_where_the_model_is_fine():
    f = road_bench.follow(_line(), _hill(9.0), fine=lambda xy: xy[:, 0] > 300)
    assert not f.move[f.s < 200].any()
    assert np.abs(f.xy[(f.s > 360) & (f.s < 540), 1] - 9.0).max() < 1.0


def test_a_short_stretch_beside_a_strip_that_is_not_the_road_stays_too():
    s = np.arange(0, 600, 4.0)
    p, move = np.column_stack([s, 0 * s]), np.column_stack([0 * s, 0 * s + 9.0])

    def moved(clear_m):
        on = [("on_road", (s > 200) & ~((s > 300) & (s < 300 + clear_m)))]
        return road_bench._judge(s, p, move, np.full(len(s), 9.0), on, [], np.ones(len(s))).move.any(axis=1)
    assert moved(100)[s < 180].all() and not moved(100)[s > 280].any()
    assert moved(250)[(s > 310) & (s < 540)].all()


def test_beside_missing_heights_it_stays():
    hill = _hill(9.0)
    f = road_bench.follow(_line(), lambda x, y: np.where(y > 18, np.nan, hill(x, y)))
    assert not f.move.any()


def test_a_held_stretch_stays_and_the_move_fades_out_to_it():
    f = road_bench.follow(_line(), _hill(9.0), hold=[(280.0, 320.0)])
    assert not f.move[(f.s >= 280) & (f.s <= 320)].any()
    assert f.xy[(f.s > 100) & (f.s < 170), 1].min() > 8.0
    assert np.abs(np.diff(f.move[:, 1])).max() < 2.0  # no jump sideways


def test_a_short_gap_between_two_sure_stretches_moves_with_them():
    hill = _hill(9.0)

    def sample(x, y):  # for 60 m the road's outer edge is a flat paddock
        return np.where((np.abs(x - 300) < 30) & (y < 5), hill(x, np.full_like(y, 5.0)), hill(x, y))
    f = road_bench.follow(_line(), sample)
    assert np.abs(f.xy[(f.s > 60) & (f.s < 540), 1] - 9.0).max() < 2.5


@pytest.mark.parametrize("radius", [40.0])
def test_a_bend_mapped_inside_the_road_follows_it(radius):
    a = np.radians(np.linspace(0, 180, 40))
    line = (radius - 6) * np.column_stack([np.cos(a), np.sin(a)])

    def sample(x, y):
        r = np.hypot(x, y)
        return 100 + SLOPE * r + _bench(r, radius)
    f = road_bench.follow(line, sample)
    road = radius * np.column_stack([np.cos(a), np.sin(a)])
    inner = (f.s > 30) & (f.s < f.s[-1] - 30)
    assert distance_to_polyline(f.xy[inner], road).max() < 1.5
