"""Lay out ELVIS's zips of Queensland's and the ACT's 1 m LiDAR tiles as builds read them (`providers/lidar_surveys.py`).

    python scripts/mirror_lidar_surveys.py <folder> <zip> [<zip> ...]

Order the tiles on elevation.fsdf.org.au (docs/data-sources.md, "Queensland's and the ACT's 1 m LiDAR"): a link to each
zip comes by email. This takes the DEM tiles of the surveys `SURVEYS` lists, unchanged, and leaves the rest. Then point
`lidar_surveys` (`MAPCREATOR_LIDAR_SURVEYS`) at the folder.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

from mapcreator.providers.lidar_surveys import SURVEYS


def lay_out(root: Path, archives: list[Path]) -> dict[str, int]:
    """Unpack the known surveys' tiles into `root`; how many each one got."""
    got: dict[str, int] = {}
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                name = PurePosixPath(info.filename).name  # never a path from the zip
                survey = next((s for s in SURVEYS if name.startswith(s.folder + "_")), None)
                if survey is None or not name.endswith(".tif"):
                    continue
                folder = root / survey.folder
                folder.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(folder / name, "wb") as out:
                    shutil.copyfileobj(src, out)
                got[survey.folder] = got.get(survey.folder, 0) + 1
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("zips", type=Path, nargs="+")
    args = ap.parse_args()
    got = lay_out(args.folder, args.zips)
    for survey, n in got.items():
        print(f"{survey}: {n} tiles")
    if not got:
        print("no tiles of a survey builds may use", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
