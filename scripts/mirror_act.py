"""Mirror the ACT Government's speed zones, kerbs, street trees, street lights, safety barriers, road signs and land
parcels into one local file for the build worker (`providers/act/assets.py`).

    python scripts/mirror_act.py D:/mirror/act.sqlite

Then point the worker at it (`act_assets` in config.local.toml, or `MAPCREATOR_ACT_ASSETS`). Run it from a host that may
reach services1.arcgis.com, not from the worker: the worker reads the file and needs no egress for it. It asks for
about 500 pages, a few at once, and takes a few minutes. Monthly is plenty.

The layers (`assets.LAYERS`) are © Australian Capital Territory, licensed CC BY 4.0 by each item's own statement.

The file is written beside the target as `.part` and moved into place when complete, so a build never reads half of
one. A layer that fails, or answers with nothing, leaves the old file as it was.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from mapcreator.providers.act import assets, road_signs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path, help="the mirror file to write (SQLite)")
    args = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    got, meta = {}, {}
    for name in assets.LAYERS:
        got[name], modified = assets.fetch(name)
        meta[name] = {"fetched": now, "modified": modified}
        print(f"{name}: {len(got[name])} features (last edited {modified})", flush=True)
    rows = {"zones": assets.zones_from(got["zones"]), "kerbs": assets.kerbs_from(got["kerbs"], got["islands"]),
            "trees": assets.trees_from(got["trees"]), "lights": assets.lights_from(got["lights"]),
            "barriers": assets.barriers_from(got["barriers"]),
            "signs": road_signs.signs_from(got["signs"], road_signs.Roads(assets.road_lines(got["zones"]))),
            "parcels": assets.parcels_from(got["parcels"])}
    empty = [name for name, r in rows.items() if not r]
    if empty:
        print(f"nothing usable in {', '.join(empty)}; the old file is left as it was", file=sys.stderr)
        return 1
    assets.write_mirror(args.out, **rows, meta=meta)
    print(f"wrote {args.out}: " + ", ".join(f"{len(r)} {name}" for name, r in rows.items())
          + f" ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
