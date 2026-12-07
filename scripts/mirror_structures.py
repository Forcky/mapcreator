"""Mirror the Department of State Growth's bridge records into one local file for the build worker
(`providers/tas_list/structures.py`).

    python scripts/mirror_structures.py D:/mirror/structures.sqlite

**Their licences are unconfirmed** (`structures.LICENCE_WORDING`): don't set the worker's `structures` setting
(`MAPCREATOR_STRUCTURES`) to the file, or publish a build that read it, until they are. Run it from a host that may
reach data.stategrowth.tas.gov.au, not from the worker: the worker reads the file and needs no egress for it.

It reads, 2,000 a page, in EPSG:28355:
- Structures (Bridges) Tasmania: layers 0 (about 3,100 points) and 1 (about 3,100 lines) of
  https://data.stategrowth.tas.gov.au/ags/rest/services/PUBLIC/STRUCTURES_TAS/MapServer;
- Tasmanian Low Bridge Clearances: layer 1 (about 155 points) of
  https://data.stategrowth.tas.gov.au/ags/rest/services/HVN/STRUCTURES_CLEARANCE/MapServer.

That's five requests in all. The file is written beside the target as `.part` and moved into place when complete, so a
build never reads half of one. A source that fails leaves the old file as it was.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from mapcreator.providers.tas_list import structures as st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path, help="the mirror file to write (SQLite)")
    args = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    layers = {}
    for layer in st.LAYERS:
        layers[layer] = st.fetch(layer)
        print(f"{layer}: {len(layers[layer])}", flush=True)
    st.write_mirror(args.out, layers, {
        st.STRUCTURES: {"url": st.STRUCTURES_SERVICE, "licence": st.UNCONFIRMED, "fetched": now},
        st.CLEARANCES: {"url": st.CLEARANCES_SERVICE, "licence": st.UNCONFIRMED, "fetched": now},
    })
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
