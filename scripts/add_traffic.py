"""Add a layout with two-way traffic to a track that is already built (a trial: docs/traffic.md).

    mapcreator build job.json              # with "layouts": "both", the default
    python scripts/add_traffic.py job.json

Writes a copy of the track with the new layout, its zip, and a zip of the cars that drive on it, to `05b_traffic` in the
job's work folder. The ordinary track isn't touched. For development only: no build runs it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mapcreator import config  # noqa: E402
from mapcreator.core.traffic import NoTraffic  # noqa: E402
from mapcreator.job import load_job  # noqa: E402
from mapcreator.pipeline import traffic_stage  # noqa: E402
from mapcreator.pipeline.workdir import WorkDir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("job", type=Path, help="the job file the track was built from")
    args = ap.parse_args()
    job = load_job(args.job)
    settings = config.load()
    try:
        made = traffic_stage.run(job, settings, WorkDir.for_job(settings.work_dir, job))
    except NoTraffic as e:
        print(f"no traffic: {e}", file=sys.stderr)
        return 1
    print(json.dumps(made, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
