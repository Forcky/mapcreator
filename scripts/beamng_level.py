"""Make a BeamNG.drive level from a finished track's work folder (`docs/beamng.md`).

    mapcreator build examples/grasstree_hill_south.json
    python scripts/beamng_level.py WORK_FOLDER OUT_FOLDER [--name LEVEL_NAME] [--preview PICTURE] [--season winter]

OUT_FOLDER gets `<name>.zip`, to put in the game's `mods` folder, and the same files unpacked under `levels/<name>`.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mapcreator import config  # noqa: E402
from mapcreator.core.beamng import check, seasons  # noqa: E402
from mapcreator.pipeline import beamng_level  # noqa: E402
from mapcreator.pipeline.workdir import WorkDir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default="", help="the level's folder name: small letters, digits and underscores")
    ap.add_argument("--preview", type=Path, help="the picture the game's menu shows; without one, the track's own")
    ap.add_argument("--season", type=seasons.Season, choices=list(seasons.Season), default=seasons.Season.SUMMER)
    ap.add_argument("--lighter-trees", action="store_true", help="fewer trees away from the road, as the job option of that name has them")
    args = ap.parse_args()
    name = args.name or args.work.resolve().name
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", name):
        ap.error("a level's name has only small letters, digits and underscores")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(json.dumps(beamng_level.build(WorkDir(args.work.resolve()), config.load(), args.out, name, args.preview, args.season,
                                        lighter=args.lighter_trees), indent=1))
    wrong = check.problems(args.out / "levels" / name)
    print("\n".join(wrong) or "no problems found")
    return bool(wrong)


if __name__ == "__main__":
    raise SystemExit(main())
