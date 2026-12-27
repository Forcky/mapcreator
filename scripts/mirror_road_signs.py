"""Mirror a state's road signs into one local file for the build worker: Western Australia's
(`providers/wa/road_signs.py`), or with `--state sa` South Australia's (`providers/sa/road_signs.py`).

    python scripts/mirror_road_signs.py D:/mirror/wa_road_signs.sqlite
    python scripts/mirror_road_signs.py --state sa D:/mirror/sa_road_signs.sqlite

Then point the worker at it (`wa_road_signs` in config.local.toml, or `MAPCREATOR_WA_ROAD_SIGNS`). Run it from a host
that may reach catalogue.data.wa.gov.au and hub.arcgis.com, not from the worker: the worker reads the file and needs no
egress for it. It downloads about 230 MB (the signs, and the speed limits, whose lines say which way each sign faces) and
takes a few minutes. Main Roads refreshes the signs weekly; monthly is plenty. © Commissioner of
Main Roads, licensed CC BY 4.0 per the catalogue's record.

South Australia's (`sa_road_signs`, `MAPCREATOR_SA_ROAD_SIGNS`) needs only www.dptiapps.com.au: one 11 MB zip, under a
minute. © Government of South Australia (Department for Infrastructure and Transport), licensed CC BY 4.0 per Data.SA's
record.

The file is written beside the target as `.part` and moved into place when complete, so a build never reads half of
one. A fetch that fails leaves the old file as it was.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from importlib import import_module
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path, help="the mirror file to write (SQLite)")
    ap.add_argument("--state", choices=("wa", "sa"), default="wa", help="whose signs (default: wa)")
    args = ap.parse_args(argv)
    road_signs = import_module(f"mapcreator.providers.{args.state}.road_signs")

    n, modified = road_signs.fetch_to(args.out, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    if not n:
        print("no signs read; the old file is left as it was", file=sys.stderr)
        return 1
    print(f"dated {modified}: wrote {n} signs to {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
