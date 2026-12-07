"""Mirror Tasmania's speed limits on State roads into one local file for the build worker
(`providers/tas_list/speed_limits.py`).

    python scripts/mirror_speed_limits.py D:/mirror/speed_limits.sqlite

Then point the worker at it (`speed_limits` in config.local.toml, or `MAPCREATOR_SPEED_LIMITS`). Run it from a host
that may reach data.stategrowth.tas.gov.au, not from the worker: the worker reads the file and needs no egress for it.
Monthly is plenty (the layer's latest LAST_UPDATED was 7 Jul 2026 when this was written).

It reads layer 1 of https://data.stategrowth.tas.gov.au/ags/rest/services/PUBLIC/SPEEDLIMITS/FeatureServer, every
zone (about 1,800 polylines, 4,000 km of carriageway), 2,000 a page, in EPSG:28355: "Speed Limits (on State Highways
and Subsidiary Roads)", © State of Tasmania (Building Tasmania, formerly the Department of State Growth), licensed
CC BY 3.0 AU per theLIST's metadata record for it. The file is about 3 MB.

The file is written beside the target as `.part` and moved into place when complete, so a build never reads half of
one. A fetch that fails leaves the old file as it was.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from mapcreator.providers.tas_list import speed_limits as sl


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path, help="the mirror file to write (SQLite)")
    args = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    zones, modified = sl.fetch()
    if not zones:
        print("no zones returned; the old file is left as it was", file=sys.stderr)
        return 1
    km = sum(z.line.length for z in zones) / 1000
    print(f"State roads' speed limits: {len(zones)} zones, {km:.0f} km (last updated {modified})", flush=True)
    sl.write_mirror(args.out, zones, {"url": sl.LAYER, "licence": sl.LICENCE, "fetched": now, "modified": modified})
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
