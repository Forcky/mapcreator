"""The stage runner: in order, with the mesh and scenery stages side by side."""

import threading
import time

import pytest

from mapcreator.pipeline import runner
from mapcreator.pipeline.runner import run_stages


def test_stages_run_in_order_and_mesh_and_scenery_overlap():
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


def test_a_race_track_s_scenery_waits_for_its_mesh(tmp_path):
    """Its scenery keeps off what the mesh stage builds (`race_track.built_over`)."""
    from mapcreator.pipeline import race_track
    from mapcreator.pipeline.workdir import WorkDir

    work = WorkDir(tmp_path)
    work.write_json(race_track.ROUTE_STAGE, race_track.VENUE, {"raceway": 1})
    events = []

    def stage(name):
        def run(job, settings, work):
            events.append(name)
            time.sleep(0.05)
            events.append(name)
            return {}
        return run

    run_stages({n: stage(n) for n in ("mesh", "scenery")}, ["mesh", "scenery"], None, None, work)
    assert events == ["mesh", "mesh", "scenery", "scenery"]


def test_each_stage_s_memory_is_handed_back_when_it_ends(monkeypatch):
    events = []
    monkeypatch.setattr(runner, "give_memory_back", lambda: events.append("back"))
    stages = {n: lambda job, settings, work, n=n: events.append(n) or {} for n in ("route", "mesh", "scenery", "track")}
    run_stages(stages, list(stages), None, None, None)
    assert events[:2] == ["route", "back"] and set(events[2:4]) == {"mesh", "scenery"}
    assert events[4:] == ["back", "track", "back"]


def test_handing_memory_back_never_fails_a_build(monkeypatch):
    runner.give_memory_back()  # whatever this system's C library has
    monkeypatch.setattr(runner, "_malloc_trim", lambda: None)  # one without it
    runner.give_memory_back()
