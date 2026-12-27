"""Mirror Victoria's speed limit signs into one local file for the build worker (`providers/vic/speed_signs.py`).

    python scripts/mirror_speed_signs.py D:/mirror/vic_speed_signs.sqlite

Then point the worker at it (`vic_speed_signs` in config.local.toml, or `MAPCREATOR_VIC_SPEED_SIGNS`). Run it from a
host that may reach opendata.transport.vic.gov.au, not from the worker: the worker reads the file and needs no egress
for it. The Department of Transport and Planning adds a file a month (about 180 MB, read as it comes and never held
whole), so monthly is plenty. © State of Victoria, licensed CC BY 4.0 per the portal's record.

The file is written beside the target as `.part` and moved into place when complete, so a build never reads half of
one. A fetch that fails leaves the old file as it was.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path, help="the mirror file to write (SQLite)")
    args = ap.parse_args(argv)
    from mapcreator.providers.vic import speed_signs

    n, name = speed_signs.fetch_to(args.out, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    if not n:
        print("no signs read; the old file is left as it was", file=sys.stderr)
        return 1
    print(f"{name}: wrote {n} signs to {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
