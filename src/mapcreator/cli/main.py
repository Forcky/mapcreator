"""`mapcreator <stage> job.json`: run one stage, or `build` to run them all in order. `mapcreator network net.json`
builds several joined roads as one track (`pipeline.network`)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mapcreator import config
from mapcreator.job import Job, load_job
from mapcreator.pipeline import (beamng_level, mesh_stage, network, profile_stage, route_stage, scenery_stage, section_stage,
                                 track_stage, validate_stage)
from mapcreator.pipeline.runner import Stage, run_stages
from mapcreator.pipeline.workdir import WorkDir

STAGES = {
    "route": route_stage.run,
    "profile": profile_stage.run,
    "section": section_stage.run,
    "mesh": mesh_stage.run,
    "scenery": scenery_stage.run,
    "track": track_stage.run,
    "validate": validate_stage.run,
}
BEAMNG = "beamng"  # a BeamNG.drive level of the finished track, after them all


def stages_for(job: Job) -> dict[str, Stage]:
    """What builds `job`, in order."""
    return STAGES | ({BEAMNG: beamng_level.run} if job.beamng else {})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mapcreator")
    ap.add_argument("stage", choices=[*STAGES, BEAMNG, "build", "network"])
    ap.add_argument("job", type=Path)
    args = ap.parse_args(argv)

    settings = config.load()
    job = load_job(args.job) if args.stage != "network" else None
    if job is None or job.joined:  # a job's joined roads are only built all together
        joined = network.load_network(args.job) if job is None else network.of_job(job)
        t0 = time.perf_counter()
        result = network.run(joined, settings, lambda text: print(f"[network] {time.perf_counter() - t0:.0f}s {text}",
                                                                  flush=True))
        print(json.dumps(result, indent=2))
        print(f"output: {settings.work_dir / joined.track_id}")
        return 0
    work = WorkDir.for_job(settings.work_dir, job)
    stages = stages_for(job) if args.stage == "build" else STAGES | {BEAMNG: beamng_level.run}
    names = list(stages) if args.stage == "build" else [args.stage]
    t0 = time.perf_counter()
    run_stages(stages, names, job, settings, work,
               on_result=lambda name, result, seconds: print(f"[{name}] {seconds:.1f}s {json.dumps(result)}"))
    if len(names) > 1:
        print(f"[build] {time.perf_counter() - t0:.1f}s")
    print(f"output: {work.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
