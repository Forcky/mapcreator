"""Turn a road authority's survey into one local file for the build worker (`core/road_survey.py`): Victoria's AusRAP
survey of its arterial roads (`providers/vic/road_survey.py`), Main Roads WA's record of its State roads' widths
(`providers/wa/road_survey.py`), or the lane widths of Sydney's State roads (`providers/nsw/road_widths.py`).

    python scripts/mirror_road_survey.py D:/mirror/vic_road_survey.sqlite
    python scripts/mirror_road_survey.py --from ausrap.csv D:/mirror/vic_road_survey.sqlite
    python scripts/mirror_road_survey.py --state wa D:/mirror/wa_road_survey.sqlite
    python scripts/mirror_road_survey.py --state nsw D:/mirror/nsw_road_widths.sqlite

Then point the worker at it (`vic_road_survey`, `wa_road_survey` or `nsw_road_widths` in config.local.toml, or
`MAPCREATOR_VIC_ROAD_SURVEY`, `MAPCREATOR_WA_ROAD_SURVEY` or `MAPCREATOR_NSW_ROAD_WIDTHS`). Run it from a host that may
reach the source, not from the worker: the worker reads the file and needs no egress for it. Victoria's and NSW's are
published once in several years, so once is enough until there's a new one; WA's changes as roads are resurfaced, and
monthly is plenty.

- **vic** (the default) downloads the Department of Transport and Planning's CSV from
  opendata.transport.vic.gov.au (77 MB), found by its record on discover.data.vic.gov.au, or reads a copy of it
  (`--from`): about 245,000 stretches of 100 m, © State of Victoria, licensed CC BY 4.0 per the portal's record.
- **wa** downloads Main Roads' "Pavement and Surfacing State" (53 MB, about 46,000 lengths of road) from hub.arcgis.com,
  found by its record on catalogue.data.wa.gov.au, © Commissioner of Main Roads, licensed CC BY 4.0 per that record.
- **nsw** downloads Transport for NSW's zipped file geodatabase from opendata.transport.nsw.gov.au (2.4 MB), or reads a
  copy of it: about 11,000 lengths of road, © State of New South Wales, CC BY 4.0. It needs `pip install pyogrio`.

The file is written beside the target as `.part` and moved into place when complete, so a build never reads half of
one. A download that fails, or a file with other columns, leaves the old file as it was.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import tempfile
from pathlib import Path


def find(record_url: str, pick) -> str:
    import httpx

    r = httpx.get(record_url, timeout=60.0, follow_redirects=True, headers={"User-Agent": "mapcreator mirror"})
    r.raise_for_status()
    return pick(r.json())


def download(url: str, to: Path) -> None:
    import httpx

    with httpx.stream("GET", url, timeout=120.0, follow_redirects=True,
                      headers={"User-Agent": "mapcreator mirror"}) as r:
        r.raise_for_status()
        with to.open("wb") as f:
            for part in r.iter_bytes():
                f.write(part)


def main(argv=None) -> int:
    from mapcreator.providers.nsw import road_widths as nsw
    from mapcreator.providers.vic import road_survey as vic
    from mapcreator.providers.wa import road_survey as wa

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path, help="the mirror file to write (SQLite)")
    ap.add_argument("--state", choices=("vic", "wa", "nsw"), default="vic", help="whose survey (default vic)")
    ap.add_argument("--from", dest="source", type=Path, help="a copy of Victoria's CSV or NSW's zip already downloaded")
    args = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    provider, meta = {"vic": vic, "wa": wa, "nsw": nsw}[args.state], {"fetched": now}
    if args.state == "wa":
        if args.source is not None:
            ap.error("--from is for Victoria's and NSW's surveys only")
        stretches, meta["modified"] = wa.fetch()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            source = args.source
            if source is None:
                source = Path(tmp) / "source"
                download(find(provider.RECORD, vic.csv_url if args.state == "vic" else nsw.zip_url), source)
            stretches = provider.parse(source)
    if not stretches:
        print("no stretches found; the old file is left as it was", file=sys.stderr)
        return 1
    n = provider.write_mirror(args.out, stretches, meta)
    print(f"wrote {args.out}: {n} stretches ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
