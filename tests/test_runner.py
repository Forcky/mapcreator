"""The stage runner: in order, with the mesh and scenery stages side by side."""

import gc
import threading
import time
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from mapcreator import memory, regions
from mapcreator.pipeline import race_track, route_stage
from mapcreator.pipeline.runner import run_stages
from mapcreator.pipeline.workdir import WorkDir


def test_stages_run_in_order_and_mesh_and_scenery_overlap(monkeypatch):
    monkeypatch.setattr(memory, "give_back", lambda: None)  # it takes a while amid all that the other tests hold
    events, lock = [], threading.Lock()

    def stage(name, wait=0.0):
        def run(job, settings, work):
            with lock:
                events.append(("start", name))
            time.sleep(wait)
            with lock:
                events.append(("end", name))
            return {"name": name}
        return run

    stages = {"route": stage("route"), "mesh": stage("mesh", 0.3), "scenery": stage("scenery", 0.3),
              "track": stage("track")}
    told, results = [], []
    t0 = time.perf_counter()
    out = run_stages(stages, list(stages), None, None, None, on_stage=told.append,
                     on_result=lambda n, r, s: results.append(n))
    assert time.perf_counter() - t0 < 0.55  # 0.3 s each, side by side
    assert out == {n: {"name": n} for n in stages}
    assert told == ["route", "mesh", "scenery", "track"] and results == told
    assert events.index(("start", "scenery")) < events.index(("end", "mesh"))
    assert events.index(("start", "track")) > max(events.index(("end", "mesh")), events.index(("end", "scenery")))


def test_a_failure_in_either_stops_the_build():
    def ok(job, settings, work):
        return {}

    def broken(job, settings, work):
        raise RuntimeError("scenery broke")

    with pytest.raises(RuntimeError, match="scenery broke"):
        run_stages({"mesh": ok, "scenery": broken, "track": ok}, ["mesh", "scenery", "track"], None, None, None)


@pytest.mark.parametrize(("name", "holds", "in_turn"), [
    (race_track.VENUE, {"raceway": 1}, True),  # its scenery keeps off what the mesh stage builds (`race_track.built_over`)
    (route_stage.ROADS_NEAR, {"within_m": 300.0, "km": 384.2, "in_turn": True}, True),  # the two together run out of memory
    (route_stage.ROADS_NEAR, {"within_m": 300.0, "km": 120.0, "in_turn": False}, False)])
def test_the_scenery_of_a_race_track_and_of_a_road_that_takes_much_memory_waits_for_the_mesh(tmp_path, name, holds, in_turn):
    work = WorkDir(tmp_path)
    work.write_json(route_stage.STAGE, name, holds)
    events = []

    def stage(name):
        def run(job, settings, work):
            events.append(name)
            time.sleep(0.4)
            events.append(name)
            return {}
        return run

    run_stages({n: stage(n) for n in ("mesh", "scenery")}, ["mesh", "scenery"], None, None, work)
    assert (events == ["mesh", "mesh", "scenery", "scenery"]) == in_turn


def test_what_a_stage_frees_is_handed_back_as_it_ends(monkeypatch):
    events = []
    monkeypatch.setattr(memory, "give_back", lambda: events.append("back"))
    stages = {n: lambda job, settings, work, n=n: events.append(n) or {} for n in ("route", "mesh", "scenery", "track")}
    run_stages(stages, list(stages), None, None, None)
    assert events[:2] == ["route", "back"] and events[-3:] == ["back", "track", "back"]
    assert sorted(events[2:-3]) == ["back", "back", "mesh", "scenery"]


def test_what_still_points_at_itself_is_handed_back_too():
    class Heights:
        pass

    held = Heights()
    held.itself = held
    gone = weakref.ref(held)
    gc.disable()  # or Python may happen to look first
    try:
        del held
        assert gone() is not None
        memory.give_back()
    finally:
        gc.enable()
    assert gone() is None


def test_handing_memory_back_never_fails_a_build(monkeypatch):
    memory.give_back()  # whatever this system's C library has
    monkeypatch.setattr(memory, "_malloc_trim", lambda: None)  # one without it
    memory.give_back()


def test_the_roads_within_300_m_are_added_up_the_route_s_own_among_them():
    """What decides whether a build's two largest stages run side by side."""
    route, beside, too_far = (np.column_stack([np.linspace(0.0, 1000.0, 11), np.full(11, y)]) for y in (0.0, 250.0, 400.0))
    a = np.concatenate([np.arange(10) + 11 * k for k in range(3)])
    g = SimpleNamespace(xy=np.concatenate([route, beside, too_far]), seg_a=a, seg_b=a + 1)
    assert route_stage.roads_near_km(g, route) == pytest.approx(2.0, abs=0.01)
    assert route_stage.roads_near_km(SimpleNamespace(xy=g.xy, seg_a=a[:0], seg_b=a[:0]), route) == 0.0


def test_a_long_road_in_new_zealand_takes_its_stages_in_turn():
    nz, tas = (next(r for r in regions.REGIONS if r.key == key) for key in ("nz", "tas"))
    assert route_stage.takes_turns(67.4, 58335.3, nz) is True  # 4.9 GB with the two side by side
    assert not route_stage.takes_turns(40.0, 25814.1, nz)
    assert not route_stage.takes_turns(67.4, 58335.3, tas)
    assert route_stage.takes_turns(384.2, 51000.0, tas) is True
