"""Lay out ELVIS's zips of NSW 1 m LiDAR tiles as builds read them (`providers/nsw/lidar_1m.py`).

    python scripts/mirror_nsw_lidar.py <folder> <zip> [<zip> ...]

Order the tiles on elevation.fsdf.org.au (docs/data-sources.md, "NSW's 1 m LiDAR"): a link to each zip comes by email.
This takes the DEM tiles of the surveys `SURVEYS` lists, unchanged, and NSW's metadata page, and writes the day ELVIS
packed them, which the licence wants in the credit. Then point `nsw_lidar` (`MAPCREATOR_NSW_LIDAR`) at the folder.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import date
from pathlib import Path, PurePosixPath

from mapcreator.providers.nsw.lidar_1m import SIDECAR, SURVEYS


def lay_out(root: Path, archives: list[Path]) -> dict[str, int]:
    """Unpack the known surveys' tiles into `root`; how many each one got."""
    got: dict[str, int] = {}
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                name = PurePosixPath(info.filename).name  # never a path from the zip
                survey = next((s for s in SURVEYS if name.startswith(s.folder)), None)
                tile = name.endswith(".tif") and "_1m_" in name
                if survey is None or not (tile or name.endswith("_Metadata.html")):
                    continue
                folder = root / survey.folder
                folder.mkdir(parents=True, exist_ok=True)
                (folder / name).write_bytes(z.read(info))
                if not tile:
                    continue
                got[survey.folder] = got.get(survey.folder, 0) + 1
                # Orders made on different days: the earliest is the date the credit carries.
                packed = date(*info.date_time[:3]).isoformat()
                side = folder / SIDECAR
                if side.exists():
                    packed = min(packed, json.loads(side.read_text(encoding="utf-8"))["extracted"])
                side.write_text(json.dumps({"extracted": packed}) + "\n", encoding="utf-8")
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
