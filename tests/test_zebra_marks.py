"""What stands and is painted at a zebra crossing in Britain and New Zealand (`core.zebra_marks`), and that Australia's stay."""

import numpy as np
import pytest

from mapcreator.core import junctions, road_rules, signals, signs, zebra_marks
from mapcreator.core.scene import LocalFrame

FLAT = lambda e, n: np.zeros(np.shape(e))  # noqa: E731


def _road(half=3.5):
    s = np.arange(0.0, 400.5, 1.0)
    z = np.zeros_like(s)
    return signals._Road(s, np.column_stack([s, z]), z, z, np.full_like(s, half), np.full_like(s, half), z, z)


def _mouth(side, s0, s1):
    at, y = (s0 + s1) / 2, 60.0 if side == "L" else -60.0
    return junctions.Mouth({"id": 0, "node": 2}, side, at, s0, s1, np.array([[at, 0.0], [at, y]]), 3.0)


def _built(rule, half=3.5, mouths=(), ways="both", zebra=True, look="british"):
    at = {"on": "route", "node": 3, "at_m": 200.0, "xy": [200.0, 0.0], "heading": 0.0, "ways": ways}
    found = {"signs": [{"kind": "pedestrian_crossing", **at, "from": "crossing"}], "zebras": [at] if zebra else []}
    return signs.build(found, _road(half), LocalFrame(0.0, 0.0, 0.0), height=FLAT, road_height=FLAT, look=look,
                       all_mouths=list(mouths), crossing=rule)


def _points(built, material):
    """In region axes: along the road, left of it, up."""
    return np.vstack([np.column_stack([m.positions[:, 0], -m.positions[:, 2], m.positions[:, 1]])
                      for m in built.meshes if m.material == material and m.renderable])


def test_a_british_zebra_has_two_globes_and_no_sign():
    built = _built(zebra_marks.BRITAIN)
    assert built.stats["by_kind"] == {"beacon": 2}
    lamps = _points(built, signs.RETRO_MATERIAL)
    assert 2.1 <= lamps[:, 2].min() <= 3.1  # the Regulations' for a globe's lowest part
    left, right = lamps[lamps[:, 1] > 0], lamps[lamps[:, 1] < 0]
    assert left[:, 0].max() < 198.5 and right[:, 0].min() > 201.5  # each on its driver's own side, before the stripes
    assert np.ptp(left[:, 0]) == pytest.approx(0.3, abs=0.02)
    assert np.abs(lamps[:, 1]).min() > 3.5


def test_it_has_zigzags_both_ways_and_down_the_middle_of_a_wide_road():
    built = _built(zebra_marks.BRITAIN)
    crossing = next(r for r in built.records if r["kind"] == "zebra")
    assert (crossing["zigzags"], crossing["lines"], crossing["diamonds"]) == (6, 2, 0)
    paint = _points(built, signs.PAINT_MATERIAL)
    assert np.abs(paint[:, 1]).max() < 3.5 and paint[:, 0].min() > 175.0
    assert _built(zebra_marks.BRITAIN, half=2.9).records[-1]["zigzags"] == 4
    faces = [m for m in built.meshes if m.material == signs.PAINT_MATERIAL]
    for m in faces:  # every stroke faces up
        a, b, c = (m.positions[m.triangles[:, k]] for k in range(3))
        assert (np.cross(b - a, c - a)[:, 1] > 0).all()


def test_a_zigzag_ends_before_a_side_road_s_mouth():
    mouth = _mouth("L", 206.0, 216.0)
    built = _built(zebra_marks.BRITAIN, mouths=[mouth])
    assert built.records[-1]["zigzags"] == 4  # none on that side or down the middle, with room for one mark
    paint = _points(built, signs.PAINT_MATERIAL)
    assert not ((paint[:, 0] > 203.0) & (paint[:, 1] > 0.5)).any()


def test_a_one_way_street_s_line_goes_right_across_and_there_is_only_one():
    built = _built(zebra_marks.BRITAIN, ways="ahead")
    assert built.records[-1]["lines"] == 1


def test_new_zealand_has_discs_a_line_and_a_diamond_and_keeps_its_centre_line():
    built = _built(zebra_marks.NEW_ZEALAND, look="")
    record = built.records[-1]
    assert (record["zigzags"], record["lines"], record["diamonds"]) == (0, 2, 2)
    paint = _points(built, signs.PAINT_MATERIAL)
    diamond = paint[paint[:, 0] < 190.0]
    assert diamond[:, 0].min() == pytest.approx(200.0 - 1.5 - 56.0, abs=0.1) and diamond[:, 1].min() > 0  # in the left lane
    s = np.arange(0.0, 400.5, 1.0)
    assert not zebra_marks.unlined(zebra_marks.NEW_ZEALAND, [200.0], s, np.full_like(s, 7.0), 1.5).any()


def test_the_centre_line_stops_where_the_zigzag_starts():
    s = np.arange(0.0, 400.5, 1.0)
    rows = zebra_marks.unlined(zebra_marks.BRITAIN, [200.0], s, np.full_like(s, 7.0), 1.5)
    assert s[rows].min() == 180.0 and s[rows].max() == 220.0
    assert not zebra_marks.unlined(zebra_marks.BRITAIN, [200.0], s, np.full_like(s, 5.8), 1.5).any()


def test_a_marked_crossing_with_no_stripes_mapped_gets_nothing_there():
    built = _built(zebra_marks.BRITAIN, zebra=False)
    assert built.stats["signs"] == 0 and built.stats["left_out_by_reason"] == {"no_stripes_mapped": 1}


def test_australia_keeps_its_sign_and_the_same_picture():
    assert road_rules.AUSTRALIA.crossing == road_rules.CYPRUS.crossing == zebra_marks.Crossing()
    built = _built(road_rules.AUSTRALIA.crossing, look="")
    assert built.stats["by_kind"] == {"pedestrian_crossing": 2}
    assert "beacon" not in built.atlas.cells
