"""Mirror New Zealand's building outlines, land parcels and speed limits, and Otago's land cover, into one local file for
the build worker (`providers/nz_records.py`).

    python scripts/mirror_new_zealand.py D:/mirror/nz_records.sqlite
    python scripts/mirror_new_zealand.py --only speed_limits D:/mirror/nz_records.sqlite

Then point the worker at it (`nz_records` in config.local.toml, or `MAPCREATOR_NZ_RECORDS`). Run it from a host that may
reach services.arcgis.com and services6.arcgis.com, not from the worker: the worker reads the file and needs no egress
for it. It asks for about 3,100 pages, four at once, in 12 minutes. The speed limits change most often: `--only` gets those
alone in under a minute and keeps the rest of the old file. Every month or two is plenty for them, and once or twice a
year for the buildings and parcels.

The records are LINZ's (Toitū Te Whenua Land Information New Zealand), NZTA's and Manaaki Whenua Landcare Research's, all
CC BY 4.0 (each provider's module says where its licence was read).

The file is written beside the target as `.part` and moved into place when complete, so a build never reads half of
one. A layer that fails, or answers with fewer features than it counts, leaves the old file as it was. So do the speed
limits while they're being published (every evening, for about three hours from 6 PM in New Zealand) and on a day when
they came out short (`providers/nzta/speed_limits.py`): try again later or the day after, or make the file without them
(`--only` the other three) and add them another day.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

from mapcreator.providers import nz_records
from mapcreator.providers.landcare import lcdb
from mapcreator.providers.linz import buildings, cadastre
from mapcreator.providers.nzta import speed_limits

LAYERS = (speed_limits.LAYER, lcdb.LAYER, buildings.LAYER, cadastre.LAYER)
SAY_S = 30.0


def main(argv=None, get=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path, help="the file to write (SQLite)")
    ap.add_argument("--only", action="append", choices=[x.name for x in LAYERS], metavar="LAYER",
                    help="get this one and keep the rest of the old file; may be given again "
                         f"({', '.join(x.name for x in LAYERS)})")
    args = ap.parse_args(argv)
    get = get or nz_records.getter()
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    file = nz_records.Writer(args.out)
    counts = []
    try:
        for layer in LAYERS:
            if args.only and layer.name not in args.only:
                counts.append(file.keep(args.out, layer) if args.out.exists() else 0)
                print(f"{layer.name}: {counts[-1]:,} features kept from the old file", flush=True)
                continue
            changed, said = nz_records.modified(layer, get), time.monotonic()
            for come, total, packed in nz_records.fetch(layer, get):
                file.add(packed)
                if time.monotonic() - said > SAY_S:
                    said = time.monotonic()
                    print(f"{layer.name}: {come:,} of {total:,}", flush=True)
            counts.append(file.finish(layer, now, changed))
            print(f"{layer.name}: {counts[-1]:,} features (last edited {changed})", flush=True)
            if not counts[-1]:
                raise RuntimeError(f"nothing usable in {layer.name}")
    except Exception as e:  # noqa: BLE001 - whatever went wrong, the old file stays
        file.drop()
        print(f"{type(e).__name__}: {e}; the old file is left as it was", file=sys.stderr)
        return 1
    file.close()
    print(f"wrote {args.out}: {sum(counts):,} features ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
