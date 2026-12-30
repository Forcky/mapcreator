"""Run a build's stages: in order, except the mesh and scenery stages, which run side by side.

A build is mostly single-threaded Python (a 63 km road kept about one core busy, Nov 2026). The mesh and scenery
stages need nothing from each other: both read the centreline and the cross-section, and scenery works out the same
local frame as the mesh stage does. So the scenery stage runs in a process of its own (`pipeline.beside`), and each has
a processor to itself. In two threads of one process they mostly took turns where both had much to do: 55 s for 8 km of
inner Melbourne, not 30 (Dec 2026).

A race track is the exception: its scenery keeps off the pit lane, traps and buildings the mesh stage builds
(`race_track.built_over`), so there they run one after the other, in this process. So do those of a long road through a
city or in New Zealand (`route_stage.in_turn`): with the two side by side, 51 km of Manchester's M60 took 6.7 GB and 58 km
of New Zealand's State Highway 5 4.9 GB (Dec 2026).

Both write their own stage folder, and the on-disk caches they share write atomically. What both read of the same
corridor (the vegetation maps, buildings) each reads for itself, from those caches where it was downloaded
(`providers.corridor_memo`, which keeps such reads in memory for one process). The memo is cleared when the two
finish, and again when the build's stages do, so a worker keeps nothing from one job to the next.

What a stage frees is handed back to the system as it ends (`mapcreator.memory`), so the next doesn't work on top of it.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from mapcreator import memory
from mapcreator.config import Settings
from mapcreator.job import Job
from mapcreator.pipeline import race_track, route_stage
from mapcreator.pipeline.beside import Beside, timed
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers import corridor_memo

Stage = Callable[[Job, Settings, WorkDir], dict]
TOGETHER = ("mesh", "scenery")
EARLY = 2  # stages before the pair at which the second one's process is started, so it's ready in time


def run_stages(stages: dict[str, Stage], names: list[str], job: Job, settings: Settings, work: WorkDir, *,
               on_stage: Callable[[str], None] = lambda name: None,
               on_result: Callable[[str, dict, float], None] = lambda name, result, seconds: None) -> dict[str, dict]:
    """Run `names` (stage names, in order) and return each stage's result. `on_stage` is told when a stage
    starts (for the mesh/scenery pair: mesh, then scenery once mesh is done); `on_result` gets each result and
    its time in seconds."""
    corridor_memo.clear()  # nothing from an earlier build in this process
    here, apart = TOGETHER
    pair = next((i for i in range(len(names)) if tuple(names[i:i + 2]) == TOGETHER), None)
    known = names.index("route") + 1 if "route" in names else 0  # from here on it's known if this is a race track
    beside = None
    try:
        results: dict[str, dict] = {}
        i = 0
        while i < len(names):
            name = names[i]
            # A race track's scenery keeps off what its mesh stage builds, and a long road through a city or in New
            # Zealand takes most of the memory for either: there the two run in turn.
            if beside is None and pair is not None and max(pair - EARLY, known) <= i <= pair and not (
                    work is not None and (race_track.venue(work) or route_stage.in_turn(work))):
                beside = Beside(apart, stages[apart], (job, settings, work))
            if i == pair and beside is not None:
                with ThreadPoolExecutor(len(TOGETHER), thread_name_prefix="stage") as ex:
                    started = {here: ex.submit(timed, stages[here], job, settings, work), apart: ex.submit(beside.run)}
                    try:
                        for n in TOGETHER:
                            on_stage(n)
                            result, seconds = started[n].result()  # the first failure is raised here
                            results[n] = result
                            on_result(n, result, seconds)
                    except BaseException:
                        beside.stop()  # or this would wait for it to finish
                        raise
                corridor_memo.clear()  # only these two share reads; the later stages needn't hold them
                memory.give_back()
                i += len(TOGETHER)
                continue
            on_stage(name)
            result, seconds = timed(stages[name], job, settings, work)
            results[name] = result
            on_result(name, result, seconds)
            if name == apart:  # as above
                corridor_memo.clear()
                memory.give_back()
            i += 1
        return results
    finally:
        if beside is not None:
            beside.stop()
        corridor_memo.clear()  # the shared reads are this build's alone
