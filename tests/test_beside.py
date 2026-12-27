"""A stage in a process of its own (`pipeline.beside`), and the two of a build that run so (`pipeline.runner`)."""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path

import httpx
import pytest

from mapcreator.pipeline import beside, race_track, runner
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers import corridor_memo, patience
from mapcreator.providers.osm.graph import RouteError

LOG = logging.getLogger("mapcreator.test_beside")


# -- stages another process can import ---------------------------------------------------------------------------------

def where(job, settings, work) -> dict:
    LOG.info("on it: %s", job)
    LOG.debug("not asked for")
    return {"pid": os.getpid(), "job": job}


def quick(job, settings, work) -> dict:
    return {"pid": os.getpid()}


def refuses(job, settings, work) -> dict:
    raise RouteError("no road there", kind="nowhere", point=3)


class Odd(Exception):
    def __init__(self, a, b):
        super().__init__(f"{a} and {b}")


def odd(job, settings, work) -> dict:
    raise Odd("salt", "pepper")


def disk_full(job, settings, work) -> dict:
    raise OSError(28, "No space left on device")


def killed(job, settings, work) -> dict:
    os.kill(os.getpid(), signal.SIGKILL)


def slow(job, settings, work) -> dict:
    (work.root / "pid").write_text(str(os.getpid()))
    time.sleep(60)
    return {}


def breaks_once_the_other_runs(job, settings, work) -> dict:
    _until(lambda: (work.root / "pid").exists() and (work.root / "pid").read_text())
    raise RuntimeError("mesh broke")


def downloads(job, settings, work) -> dict:
    """What a stage does for a map it needs: finds it on disk, or downloads it."""
    kept = work.root / "map"

    def load() -> str:
        if not kept.exists():
            with (work.root / "asked").open("a") as f:
                f.write("x")
            time.sleep(0.5)
            kept.write_text("the map")
        return kept.read_text()

    return {"map": corridor_memo.shared(("map",), load, downloads_to=work.root), "pid": os.getpid()}


def asks(job, settings, work) -> dict:
    """Which of the sites in `job` a stage does ask, the others being given up on."""
    asked = []

    def send(site: str) -> httpx.Response:
        asked.append(site)
        return httpx.Response(200, request=httpx.Request("GET", site))

    for site in job:
        with contextlib.suppress(patience.NotAnswering):
            patience.ask(site, lambda timeout, site=site: send(site), lambda r: r)
    return {"asked": asked, "pid": os.getpid()}


def _until(true, seconds: float = 30.0) -> None:
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.02)


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # one that has ended but whose parent hasn't asked (a container's first process may never) has ended
        return "State:\tZ" not in Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return True


# -- one stage ---------------------------------------------------------------------------------------------------------

def test_a_stage_runs_in_its_own_process_and_its_log_comes_back(caplog):
    caplog.set_level(logging.INFO, logger="mapcreator")
    b = beside.Beside("test", where, ("a job", None, None))
    result, seconds = b.run()
    assert result["job"] == "a job" and result["pid"] != os.getpid() and 0 <= seconds < 5
    said = [r for r in caplog.records if r.name == LOG.name]
    assert [(r.getMessage(), r.levelname, r.funcName) for r in said] == [("on it: a job", "INFO", "where")]
    b.stop()


def test_a_site_the_build_has_given_up_on_isn_t_waited_for_again():
    b = beside.Beside("test", asks, (["https://down.example.org/lots", "https://up.example.org/lots"], None, None))
    patience.give_up_on({"down.example.org": 5.0, "up.example.org": patience.ASK_AGAIN_S + 1.0})  # after it's started
    assert patience.given_up()["down.example.org"] == pytest.approx(5.0, abs=5.0)
    result, _ = b.run()
    assert result["asked"] == ["https://up.example.org/lots"] and result["pid"] != os.getpid()


def test_a_failure_is_raised_as_it_was():
    with pytest.raises(RouteError, match="no road there") as e:
        beside.Beside("test", refuses, (None, None, None)).run()
    assert (e.value.kind, e.value.point) == ("nowhere", 3)
    assert "in refuses" in e.value.__notes__[0]  # where it came from
    with pytest.raises(OSError, match="No space left"):  # not taken for the pipe's own
        beside.Beside("test", disk_full, (None, None, None)).run()
    with pytest.raises(RuntimeError, match="Odd: salt and pepper"):  # one that can't be sent
        beside.Beside("test", odd, (None, None, None)).run()


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL")
def test_a_killed_process_is_a_failure():
    with pytest.raises(beside.Died, match=r"exit code -9"):
        beside.Beside("test", killed, (None, None, None)).run()


def test_without_a_process_the_stage_runs_here(monkeypatch, caplog):
    here = {"pid": os.getpid()}
    assert beside.Beside("test", lambda *a: quick(*a), (None, None, None)).run()[0] == here  # can't be sent

    lost = types.ModuleType("a_module_only_this_process_has")
    exec("import os\ndef stage(*a): return {'pid': os.getpid()}", lost.__dict__)
    monkeypatch.setitem(sys.modules, lost.__name__, lost)
    assert beside.Beside("test", lost.stage, (None, None, None)).run()[0] == here  # it ends before it begins
    assert "running the stage here" in caplog.text

    def no_more(self):
        raise BlockingIOError(11, "Resource temporarily unavailable")

    monkeypatch.setattr(beside._SPAWN.Process, "start", no_more)
    b = beside.Beside("test", quick, (None, None, None))
    assert b.run()[0] == here
    b.stop()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="asks for a process by its id as Linux does")
def test_the_process_ends_when_the_build_does(tmp_path):
    script = tmp_path / "build.py"
    script.write_text(textwrap.dedent(f"""
        import os, sys, threading, time
        sys.path.insert(0, {str(Path(__file__).parent)!r})
        from pathlib import Path
        from mapcreator.pipeline import beside
        from mapcreator.pipeline.workdir import WorkDir
        import test_beside
        if __name__ == "__main__":
            work = WorkDir(Path({str(tmp_path)!r}))
            b = beside.Beside("test", test_beside.slow, (None, None, work))
            threading.Thread(target=b.run, daemon=True).start()
            test_beside._until(lambda: (work.root / "pid").exists() and (work.root / "pid").read_text())
            os._exit(0)
    """))
    subprocess.run([sys.executable, str(script)], check=True, timeout=60)
    _until(lambda: not _running(int((tmp_path / "pid").read_text())))


# -- a build's two -----------------------------------------------------------------------------------------------------

def test_a_build_s_scenery_has_its_own_process():
    stages = {n: quick for n in ("route", "profile", "section", "mesh", "scenery", "track")}
    got = runner.run_stages(stages, list(stages), None, None, None)
    assert {n for n in stages if got[n]["pid"] != os.getpid()} == {"scenery"}


def test_a_failure_in_the_mesh_doesn_t_wait_for_the_scenery(tmp_path):
    work = WorkDir(tmp_path)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="mesh broke"):
        runner.run_stages({"mesh": breaks_once_the_other_runs, "scenery": slow}, ["mesh", "scenery"], None, None, work)
    assert time.monotonic() - t0 < 30
    assert not _running(int((tmp_path / "pid").read_text()))


def test_only_a_build_with_both_starts_a_process(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(runner, "Beside", lambda *a: started.append(a))
    for names in (["scenery"], ["mesh"], ["validate"], ["route", "profile", "section"], []):
        runner.run_stages({n: quick for n in names}, names, None, None, None)
    work = WorkDir(tmp_path)
    names = ["route", "profile", "section", "mesh", "scenery", "track"]

    def route(job, settings, work):  # a race track is known once its route is
        work.write_json(race_track.ROUTE_STAGE, race_track.VENUE, {"raceway": 1})
        return {}

    runner.run_stages({n: quick for n in names} | {"route": route}, names, None, None, work)
    assert not started


def test_the_two_download_a_map_once(tmp_path):
    stages = {"mesh": downloads, "scenery": downloads}
    got = runner.run_stages(stages, list(stages), None, None, WorkDir(tmp_path))
    assert got["mesh"]["map"] == got["scenery"]["map"] == "the map" and got["mesh"]["pid"] != got["scenery"]["pid"]
    if corridor_memo.fcntl is not None:
        assert (tmp_path / "asked").read_text() == "x"
        assert not list((tmp_path / "locks").iterdir())
