"""A speedway's road kept in the middle of its banking (`core.on_the_bank`), and read as steep as it is."""

import types

import numpy as np
import pytest

from mapcreator import config
from mapcreator.core import on_the_bank
from mapcreator.core.profile import RoadStrip, vertical_g
from mapcreator.job import Job
from mapcreator.pipeline import profile_stage, race_track, route_stage, section_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers import venues
from mapcreator.providers.osm.graph import Route
from test_crossings import HOBART, _Dem, _Region, _route

RADIUS, HALF, LEAN = 200.0, 6.0, 0.6  # a ring whose bank, 12 m wide, leans 31 degrees


def bank(e, n):
    """An apron, a bank from 194 to 206 m out, and level ground behind the wall at the top of it."""
    return 10.0 + LEAN * np.clip(np.hypot(e, n) - (RADIUS - HALF), 0.0, 2 * HALF)


def ring(off):
    """A closed line round the ring, `off(angle)` metres outside the middle of the bank, a point every 25 m."""
    a = np.linspace(0.0, 2 * np.pi, 51)
    r = RADIUS + off(a)
    xy = np.column_stack([r * np.cos(a), r * np.sin(a)])
    xy[-1] = xy[0]
    return xy


def test_a_line_that_wanders_up_and_down_its_bank_comes_back_to_the_middle():
    xy = ring(lambda a: 2.0 * np.sin(2 * a))
    moved, seg = on_the_bank.fit(xy, bank, HALF)
    assert (moved[0] == moved[-1]).all() and len(seg) == len(moved) - 1
    out = np.hypot(*moved.T) - RADIUS
    assert np.abs(np.hypot(*xy.T) - RADIUS).max() > 1.9 and np.abs(out).max() < 0.7
    assert np.ptp(bank(*moved.T)) < 0.35 * np.ptp(bank(*xy.T))  # so it no longer climbs and falls with it
    assert (np.diff(seg) >= 0).all() and seg.max() == len(xy) - 2  # each piece is still its own way's


def test_a_line_on_level_ground_or_on_the_middle_already_stays():
    for ground in (bank, lambda e, n: np.full(np.shape(e), 5.0)):
        xy = ring(np.zeros_like)
        moved, seg = on_the_bank.fit(xy, ground, HALF)
        assert np.abs(np.hypot(*moved.T) - np.hypot(*xy.T)[seg[np.r_[0:len(seg), 0]]]).max() < 0.5


def test_only_a_speedway_is_moved_and_only_on_heights_that_show_its_bank():
    xy = ring(lambda a: 2.0 * np.sin(2 * a))
    ways = [{"id": 1, "tags": {"highway": "raceway"}}, {"id": 2, "tags": {"highway": "raceway", "width": "12"}}]
    route = Route(xy=xy, seg_way=np.r_[np.zeros(30, int), np.ones(20, int)], ways=ways, retraced_m=0.0)

    def region(cell_m):
        dem = types.SimpleNamespace(resolution_m=cell_m, load_corridor=lambda line, reach: 0, sample=bank)
        return types.SimpleNamespace(elevation=lambda settings: dem)

    facts = {"steep_banks": {"most_deg": 31}, "width": {"value_m": 12}}
    assert race_track.on_the_bank(route, {"width": {"value_m": 12}}, region(1.0), None) is route
    assert race_track.on_the_bank(route, facts, region(2.0), None) is route
    moved = race_track.on_the_bank(route, facts, region(1.0), None)
    assert len(moved.seg_way) == len(moved.xy) - 1 and set(moved.seg_way.tolist()) == {0, 1}
    assert np.abs(np.hypot(*moved.xy.T) - RADIUS).max() < 0.7


@pytest.mark.parametrize("facts, leans", [({}, 0.18), ({"steep_banks": {"most_deg": 31.0}}, 0.6)])
def test_a_speedway_leans_as_the_heights_have_it_and_stands_at_their_height(tmp_path, monkeypatch, facts, leans):
    class Bank(_Dem):
        resolution_m = 1.0

        def sample(self, x, y):  # level, then a bank of 31 degrees from 400 to 800 m, 200 m coming and going
            x, y = np.asarray(x, float), np.asarray(y, float)
            return 30.0 - np.interp(x, [200, 400, 800, 1000], [0.0, 0.6, 0.6, 0.0]) * (np.clip(y, -8.0, 8.0) - 8.0)

    monkeypatch.setattr(_Region, "elevation", lambda self, settings: Bank())
    monkeypatch.setattr(profile_stage, "job_region", lambda waypoints: _Region())
    monkeypatch.setattr(section_stage, "job_region", lambda waypoints: _Region())
    monkeypatch.setattr(section_stage.race_track, "venue", lambda work: types.SimpleNamespace(facts=facts))
    monkeypatch.setattr(profile_stage.race_track, "raised_since", lambda place, xy: np.zeros(len(xy), bool))
    job = Job(track_id="t", waypoints=HOBART)
    work = WorkDir(tmp_path / "work")
    _route(work)
    profile_stage.run(job, config.load(), work)
    section_stage.run(job, config.load(), work)
    s = np.load(work.root / section_stage.STAGE / "section.npz")
    p = np.load(work.root / profile_stage.STAGE / "centreline.npz")
    on = (p["s"] > 450) & (p["s"] < 750)
    assert np.allclose(np.abs(s["superelevation"][on]), leans, atol=0.02)
    if facts:
        assert np.allclose(p["z"][on], 30.0 + 0.6 * 8.0, atol=0.05)  # the bank's own height, not its foot's


@pytest.mark.parametrize("facts, leans", [({}, 0.04), ({"planned": {"value": True}}, 0.03)])
def test_a_track_that_is_not_built_yet_leans_no_more_on_a_straight_than_it_may(tmp_path, monkeypatch, facts, leans):
    for stage in (profile_stage, section_stage):
        monkeypatch.setattr(stage, "job_region", lambda waypoints: _Region())
    monkeypatch.setattr(section_stage.race_track, "venue", lambda work: types.SimpleNamespace(facts=facts))
    monkeypatch.setattr(profile_stage.race_track, "raised_since", lambda place, xy: np.zeros(len(xy), bool))
    job, work = Job(track_id="t", waypoints=HOBART), WorkDir(tmp_path / "work")
    _route(work)
    profile_stage.run(job, config.load(), work)
    section_stage.run(job, config.load(), work)
    s = np.load(work.root / section_stage.STAGE / "section.npz")
    assert np.allclose(np.abs(s["superelevation"][600:950]), leans, atol=0.002)


def test_a_track_that_is_not_built_yet_has_no_ramp_that_throws_a_car(tmp_path, monkeypatch):
    class Park(_Dem):
        def sample(self, x, y):  # up a bank, 2 m in 30 m, as Adelaide's from 2027 goes
            return 30.0 + 2.0 * np.clip((np.asarray(x, float) - 485.0) / 30.0, 0.0, 1.0) + 0.0 * np.asarray(y, float)

    monkeypatch.setattr(_Region, "elevation", lambda self, settings: Park())
    monkeypatch.setattr(profile_stage, "job_region", lambda waypoints: _Region())
    monkeypatch.setattr(profile_stage.race_track, "raised_since", lambda place, xy: np.zeros(len(xy), bool))
    pulls = {}
    for planned in (False, True):
        monkeypatch.setattr(profile_stage.race_track, "venue",
                            lambda work, facts={"planned": {"value": planned}}: types.SimpleNamespace(facts=facts))
        work = WorkDir(tmp_path / str(planned))
        _route(work)
        work.write_json(route_stage.STAGE, "runs.json", [{"from_m": 0.0, "to_m": 1000.0, "way_id": 1, "tags": {"highway": "raceway"}}])
        profile_stage.run(Job(track_id="t", waypoints=HOBART), config.load(), work)
        c = np.load(work.root / profile_stage.STAGE / "centreline.npz")
        pulls[planned] = np.abs(vertical_g(c["s"], c["z"], np.full(len(c["s"]), 150 / 3.6))).max()
        assert np.abs(c["z"] - Park().sample(c["s"], 0.0))[(c["s"] < 300) | (c["s"] > 700)].max() < 0.05  # and no change elsewhere
    assert pulls[False] > 0.5 and pulls[True] < 0.2


def test_a_line_s_own_strip_is_its_own_heights():
    z = np.arange(5.0)
    strip = RoadStrip.own(z)
    assert (strip.z == z).all() and strip.z is not z
    assert not strip.off_road.any() and not strip.coarse.any() and np.isnan(strip.strip_offset).all()


def test_the_speedways_say_how_steep_they_are_and_have_a_wall_all_the_way_round():
    steep = {k: venues.load(k) for k in (11371365, 532106116, 116606212)}  # Daytona, Talladega and Bristol
    assert [f["steep_banks"]["most_deg"] for f in steep.values()] == [31, 33, 28]
    for f in steep.values():
        assert f["barriers"][0]["line"][0] == f["barriers"][0]["line"][-1]
        assert f["barriers_complete"]["value"] and "banking" not in f
