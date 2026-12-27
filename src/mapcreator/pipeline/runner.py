"""Run a build's stages: in order, except the mesh and scenery stages, which run side by side.

A build is mostly single-threaded Python, so a worker with more CPUs builds no faster on its own (a 63 km
road kept about one core busy, Nov 2026). The mesh and scenery stages need nothing from each other: both read
the centreline and the cross-section, and scenery works out the same local frame as the mesh stage does. So
they run in two threads, and much of their numpy, shapely and scipy work runs in parallel outside the GIL
(63 km: 70 s together instead of 85 s one after the other).

A race track is the exception: its scenery keeps off the pit lane, traps and buildings the mesh stage builds
(`race_track.built_over`), so there they run one after the other.

They share one thing in memory: the vegetation maps both read along the same corridor (NVIS, NSW's SVTM and
TASVEG) are read once, by whichever stage asks first, and the other takes its part of that read
(`providers.corridor_memo`, which loads under a lock per map). It's cleared when the two finish, and again when
the build's stages do, so a worker keeps nothing from one job to the next. Both write their own stage folder,
and the on-disk caches they share write atomically.

What a stage frees is handed back to the system as it ends (`mapcreator.memory`), so the next doesn't work on top of it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from mapcreator import memory
from mapcreator.config import Settings
from mapcreator.job import Job
from mapcreator.pipeline import race_track
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers import corridor_memo

Stage = Callable[[Job, Settings, WorkDir], dict]
TOGETHER = ("mesh", "scenery")


def run_stages(stages: dict[str, Stage], names: list[str], job: Job, settings: Settings, work: WorkDir, *,
               on_stage: Callable[[str], None] = lambda name: None,
               on_result: Callable[[str, dict, float], None] = lambda name, result, seconds: None) -> dict[str, dict]:
    """Run `names` (stage names, in order) and return each stage's result. `on_stage` is told when a stage
    starts (for the mesh/scenery pair: mesh, then scenery once mesh is done); `on_result` gets each result and
    its time in seconds."""
    corridor_memo.clear()  # nothing from an earlier build in this process
    try:
        results: dict[str, dict] = {}
        i = 0
        while i < len(names):
            name = names[i]
            # A race track's scenery keeps off what its mesh stage builds, so there the two run in turn.
            if names[i:i + 2] == list(TOGETHER) and not (work is not None and race_track.venue(work)):
                with ThreadPoolExecutor(len(TOGETHER), thread_name_prefix="stage") as ex:
                    started = {n: ex.submit(_timed, stages[n], job, settings, work) for n in TOGETHER}
                    for n in TOGETHER:
                        on_stage(n)
                        result, seconds = started[n].result()  # the first failure is raised here
                        results[n] = result
                        on_result(n, result, seconds)
                corridor_memo.clear()  # only these two share reads; the later stages needn't hold them
                memory.give_back()
                i += len(TOGETHER)
                continue
            on_stage(name)
            result, seconds = _timed(stages[name], job, settings, work)
            results[name] = result
            on_result(name, result, seconds)
            i += 1
        return results
    finally:
        corridor_memo.clear()  # the shared reads are this build's alone


def _timed(stage: Stage, job: Job, settings: Settings, work: WorkDir) -> tuple[dict, float]:
    t0 = time.perf_counter()
    result = stage(job, settings, work)
    memory.give_back()
    return result, time.perf_counter() - t0
