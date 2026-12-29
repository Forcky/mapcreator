"""Passing places on roads with one lane: how wide and long they are, which side they're on, and what they leave alone."""

import dataclasses

import numpy as np
import pytest

from mapcreator import config, regions
from mapcreator.core import passing_places as core
from mapcreator.core import section as sec
from mapcreator.core.layout import RoadModel
from mapcreator.core.passing_places import Place
from mapcreator.providers.osm import features, index
from mapcreator.providers.osm import passing_places as osm
from mapcreator.regions.britain import BRITAIN

S = np.arange(0.0, 601.0)
XY = np.column_stack([S, np.zeros(len(S))])  # east, so left is north
HALF = np.full(len(S), 1.6)


def _plan(*places, half=HALF, **more):
    return core.plan(places, S, XY, np.zeros(len(S)), half, half, **more)


def _bay(x, y):
    """A bank rising 1 in 3 on both sides, with level ground on the left at 300 m, 15 m long and 3 m deep."""
    level = np.where((y > 0) & (np.abs(x - 300) < 10), 5.0, 1.6)
    return np.maximum(np.abs(y) - level, 0.0) / 3


def test_the_road_is_5_5_m_wide_at_one_and_as_it_was_past_its_ends():
    left, right, found = _plan(Place((300.0, 1.0), "L"))
    assert not right.any() and found == [{"at_m": 300.0, "side": "L", "by": "mapped", "wider_m": 2.3}]
    assert (left[295:306] + 3.2).tolist() == pytest.approx([core.WIDTH_M] * 11)
    assert left[S <= 300 - core.LONG_M / 2 - core.TAPER_M].max() == 0 == left[S >= 300 + core.LONG_M / 2 + core.TAPER_M].max()
    assert np.abs(np.diff(left)).max() < 0.6  # no step a car would drop off
    both = _plan(Place((300.0, 0.0), "LR"))
    assert both[0].tolist() == both[1].tolist() and both[0].max() == pytest.approx(1.15)


def test_a_mapped_side_is_the_road_s_own_whichever_way_it_s_driven():
    left, right, found = _plan(Place((300.0, 0.0), "L"), backwards=np.ones(len(S), bool))
    assert not left.any() and right.max() == pytest.approx(2.3) and found[0]["side"] == "R"


def test_the_level_ground_beside_the_road_says_which_side():
    here = Place((300.0, 0.0))
    assert _plan(here, sample=_bay)[2] == [{"at_m": 300.0, "side": "L", "by": "heights", "wider_m": 2.3}]
    assert _plan(here, sample=lambda x, y: _bay(x, -y))[2][0]["side"] == "R"
    for flat in (lambda x, y: np.zeros(len(x)), lambda x, y: np.abs(y) / 3):  # level on both sides, and on neither
        assert _plan(here, sample=flat)[2][0]["by"] == "made up"
    rough = _plan(here, sample=_bay, fine=np.zeros(len(S), bool))[2]  # 30 m heights don't know
    assert rough[0]["by"] == "made up" and rough == _plan(here)[2]


def test_where_there_isn_t_one():
    here = Place((300.0, 0.0), "L")
    assert not _plan()[0].any()
    for name, got in {
        "another road's": _plan(Place((300.0, 9.0), "L")),
        "room for two already": _plan(here, half=np.full(len(S), 2.6)),
        "on a bridge": _plan(here, blocked=S == 305),
        "at a side road": _plan(here, junctions_m=[312.0]),
        "at the road's end": _plan(Place((5.0, 0.0), "L")),
    }.items():
        assert not got[0].any() and got[2] == [], name


@pytest.mark.parametrize("reverse", [False, True])
def test_the_ai_cars_keep_to_the_lane(reverse):
    left, right, _ = _plan(Place((300.0, 0.0), "L"))
    flat = np.zeros(len(S))
    slopes = sec.half_slopes(flat)
    road = RoadModel.from_arrays(S, XY, flat, flat, flat, flat, HALF + left, HALF + right, *slopes, reverse,
                                 aside_l=left, aside_r=right)
    wide = road.half_right if reverse else road.half_left
    assert wide.max() == pytest.approx(3.9)
    for side in (road.line_left, road.line_right, road.face_left, road.face_right):
        assert np.asarray(side).tolist() == pytest.approx([1.6] * len(S))


def _map(tmp_path):
    """Three passing places near Applecross, one with its side, and an index of them."""
    nodes = "".join(f'<node id="{i}" lon="{-5.75 + i / 1000}" lat="57.42"><tag k="highway" v="passing_place"/>{more}</node>'
                    for i, more in enumerate(('<tag k="side" v="left"/>', '<tag k="passing_place" v="both"/>', ""), 1))
    (tmp_path / "x.osm").write_text(f'<osm version="0.6">{nodes}</osm>', encoding="utf-8")
    counts = index.build_index(tmp_path / "x.osm", tmp_path / "i.sqlite", reader="xml")
    assert counts["passing_place"] == 3
    return str(tmp_path / "i.sqlite")


BOX = (320_000.0, 6_340_000.0, 350_000.0, 6_390_000.0)


def test_they_come_from_the_map(tmp_path, monkeypatch):
    settings = dataclasses.replace(config.load(), osm_index=_map(tmp_path))
    assert [p.side for p in sorted(BRITAIN.passing_places(BOX, settings), key=lambda p: p.xy)] == ["L", "LR", ""]
    assert BRITAIN.passing_places((0.0, 0.0, 1.0, 1.0), settings) == []
    assert osm.side({"side": "north"}) == "" and osm.side({"passing_place": "yes", "side": "right"}) == "R"
    assert regions.TASMANIA.passing_places is None  # its kind is kept for Europe only


def test_without_an_index_or_with_an_older_one_there_are_none(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(features, "KINDS", {k: v for k, v in features.KINDS.items() if k != "passing_place"})
        (tmp_path / "old.osm").write_text('<osm version="0.6"/>', encoding="utf-8")
        index.build_index(tmp_path / "old.osm", tmp_path / "old.sqlite", reader="xml")
    for where in ("", str(tmp_path / "old.sqlite"), str(tmp_path / "none.sqlite")):
        assert BRITAIN.passing_places(BOX, dataclasses.replace(config.load(), osm_index=where)) == []
