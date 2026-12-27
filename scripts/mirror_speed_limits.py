"""Mirror a state's speed zones into one local file for the build worker: Tasmania's on State roads
(`providers/tas_list/speed_limits.py`), Victoria's on every road (`providers/vic/speed_zones.py`), New South Wales'
where the limit is posted (`providers/nsw/speed_zones.py`) or Western Australia's (`providers/wa/speed_zones.py`).

    python scripts/mirror_speed_limits.py D:/mirror/speed_limits.sqlite
    python scripts/mirror_speed_limits.py --state vic D:/mirror/vic_speed_zones.sqlite
    python scripts/mirror_speed_limits.py --state nsw D:/mirror/nsw_speed_zones.sqlite
    python scripts/mirror_speed_limits.py --state wa D:/mirror/wa_speed_zones.sqlite

Then point the worker at it (`speed_limits`, `vic_speed_limits`, `nsw_speed_limits` or `wa_speed_limits` in
config.local.toml, or `MAPCREATOR_SPEED_LIMITS` / `MAPCREATOR_VIC_SPEED_LIMITS` / `MAPCREATOR_NSW_SPEED_LIMITS` /
`MAPCREATOR_WA_SPEED_LIMITS`). Run it from a host that may reach the source, not from
the worker: the worker reads the file and needs no egress for it. Monthly is plenty.

- **tas** (the default) reads layer 1 of https://data.stategrowth.tas.gov.au/ags/rest/services/PUBLIC/SPEEDLIMITS/
  FeatureServer, every zone (about 1,800 polylines, 4,000 km of carriageway), 2,000 a page, in EPSG:28355: "Speed
  Limits (on State Highways and Subsidiary Roads)", © State of Tasmania (Building Tasmania, formerly the Department
  of State Growth), licensed CC BY 3.0 AU per theLIST's metadata record for it. The file is about 3 MB.
- **vic** reads the Department of Transport and Planning's `speed_zones_v2` FeatureServer on services-ap1.arcgis.com
  (the same zones as its monthly "Speed Zones" GeoJSON on opendata.transport.vic.gov.au), every feature (about
  472,000), 2,000 a page, in longitude and latitude, keeping the normal-operation zones and joining each road's two
  directions: © State of Victoria, licensed CC BY 4.0 per the portal's record. About 240 requests.
- **nsw** streams Transport for NSW's daily "Speed Zones" GeoJSON from opendata.transport.nsw.gov.au (380 MB, one
  request, never held whole), keeping the posted zones (about 16,000 of 449,000 features): Transport for NSW, licensed
  CC BY 4.0 per the portal's data licence page.
- **wa** downloads Main Roads WA's "Legal Speed Limits" GeoJSON (77 MB) from its open data portal: the record on
  catalogue.data.wa.gov.au names it and hub.arcgis.com serves it. It keeps the limits given as a number (about 16,000 of
  70,000 lines): © Commissioner of Main Roads, Western Australia, licensed CC BY 4.0 per the catalogue's record.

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
    ap.add_argument("--state", choices=("tas", "vic", "nsw", "wa"), default="tas", help="whose speed zones (default tas)")
    args = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    length = ""
    if args.state == "vic":
        from mapcreator.providers.vic import speed_zones as vsz

        zones = vsz.fetch(progress=lambda n: print(f"  {n} features read", flush=True) if n % 50000 < vsz.PAGE
                          else None)
        modified = vsz.modified()
        write = vsz.write_mirror
        what = "Victoria's speed zones"
    elif args.state == "nsw":
        from mapcreator.providers.nsw import speed_zones as nsz

        zones, modified = nsz.fetch(progress=lambda n: print(f"  {n} features read", flush=True) if n % 50000 == 0
                                    else None)
        write = nsz.write_mirror
        what = "New South Wales' speed zones"
    elif args.state == "wa":
        from mapcreator.providers.wa import speed_zones as wsz

        zones, modified = wsz.fetch(progress=lambda n: print(f"  {n} features read", flush=True) if n % 50000 == 0
                                    else None)
        write = wsz.write_mirror
        what = "Western Australia's speed limits"
    else:
        from mapcreator.providers.tas_list import speed_limits as sl

        zones, modified = sl.fetch()
        write = sl.write_mirror
        what = "State roads' speed limits"
        length = f", {sum(z.line.length for z in zones) / 1000:.0f} km"  # its lines are in metres; the others' aren't
    if not zones:
        print("no zones returned; the old file is left as it was", file=sys.stderr)
        return 1
    # a scheduled refresh reads its counts from this line, so its wording is fixed (`tests/test_speed_zones.py`)
    print(f"{what}: {len(zones)} zones{length}" + (f" (last updated {modified})" if modified else ""), flush=True)
    write(args.out, zones, {"fetched": now, "modified": modified})
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
