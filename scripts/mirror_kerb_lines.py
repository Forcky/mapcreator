"""Mirror the councils' kerb lines, Hobart's and Melbourne's street trees, Hobart's kerb use, Brisbane's parking lines
and Melbourne's parking bays into one local file for the build worker (`providers/councils/kerb_lines.py`,
`street_trees.py`, `kerb_use.py`, `parking_lines.py`, `melbourne_bays.py`).

    python scripts/mirror_kerb_lines.py D:/mirror/kerb_lines.sqlite

Then point the worker at it (`kerb_lines` in config.local.toml, or `MAPCREATOR_KERB_LINES`). Run it from a host
that may reach the councils' servers, not from the worker: the worker reads the file and needs no egress for it.
Monthly is plenty (Hobart's layer was last edited 17 Nov 2026; Glenorchy's file 8 Nov 2026; Hobart's trees October
2018).

It reads:
- the City of Hobart's Road Formation, layer 0 of
  https://services1.arcgis.com/NHqdsnvwfSTg42I8/arcgis/rest/services/Road_Formation/FeatureServer, its Top of Kerb
  (`roatkb`) and Edge of Formation (`roaeof`) lines (about 50,000), 1,000 a page, in EPSG:28355 (CC BY 4.0);
- the City of Hobart's street trees, layer 0 of
  https://services1.arcgis.com/NHqdsnvwfSTg42I8/arcgis/rest/services/TreesWithAssetID/FeatureServer, its road trees
  (`roatree`, about 11,500 points), 1,000 a page, in EPSG:28355 (CC BY 4.0): the same host and ArcGIS organisation;
- the City of Hobart's Road Kerb Use, layer 0 of
  https://services1.arcgis.com/NHqdsnvwfSTg42I8/arcgis/rest/services/Road_Kerb_Use/FeatureServer, its typed lines that
  aren't marked removed (about 11,300), 1,000 a page, in EPSG:28355 (CC BY 4.0): the same host and organisation, for
  the parking restrictions along the kerb (`core.parking`);
- Brisbane City Council's "Parking — Line locations", the portal's GeoJSON export of its in-service lines
  (https://data.brisbane.qld.gov.au/api/explore/v2.1/catalog/datasets/parking-line-locations/exports/geojson, about
  50,000 lines in one request, WGS84, projected to EPSG:28356; CC BY 4.0), the kerb markings only
  (`providers/councils/parking_lines.py`). Another host: the mirror job needs it allowed;
- the City of Melbourne's street trees, "Trees, with species and dimensions (Urban Forest)", the portal's GeoJSON
  export of its `located_in = 'Street'` points
  (https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/trees-with-species-and-dimensions-urban-forest/exports/geojson,
  about 34,000 points in one request, WGS84, projected to EPSG:28355; CC BY 4.0) (`providers/councils/street_trees.py`).
  Another host: the mirror job needs it allowed;
- the City of Melbourne's "On-street Parking Bays", "On-street Parking Bay Sensors" and "Sign plates located in each
  Parking zone", the portal's JSON exports (https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/...,
  about 29,000 bays, 6,300 sensors and 1,800 plates, three requests, WGS84, projected to EPSG:28355; CC BY 4.0), the
  bays chained into kerb runs and joined to their zones' plates (`providers/councils/melbourne_bays.py`). Another
  host: the mirror job needs it allowed;
- Glenorchy City Council's kerbs, https://maps.gcc.tas.gov.au/OpenData/gpkg/kerbs.zip (about 2.7 MB; 3,456 lines,
  EPSG:28355, CC BY 3.0 AU).

The file is written beside the target as `.part` and moved into place when complete, so a build never reads half of
one. A source that fails leaves the old file as it was.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import kerb_use as ku
from mapcreator.providers.councils import melbourne_bays as mb
from mapcreator.providers.councils import parking_lines as pl
from mapcreator.providers.councils import street_trees as st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path, help="the mirror file to write (SQLite)")
    args = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    hobart = kl.hobart_lines()
    print(f"Hobart: {len(hobart)} lines", flush=True)
    trees, trees_modified = st.hobart_trees()
    print(f"Hobart: {len(trees)} street trees (last edited {trees_modified})", flush=True)
    melbourne_trees, melbourne_trees_modified = st.melbourne_trees()
    print(f"Melbourne: {len(melbourne_trees)} street trees (last changed {melbourne_trees_modified})", flush=True)
    kerb_use, kerb_use_modified = ku.hobart_kerb_use()
    print(f"Hobart: {len(kerb_use)} kerb use lines (last edited {kerb_use_modified})", flush=True)
    brisbane, brisbane_modified = pl.brisbane_lines()
    print(f"Brisbane: {len(brisbane)} parking lines (last changed {brisbane_modified})", flush=True)
    melbourne, melbourne_modified = mb.melbourne()
    print(f"Melbourne: {sum(n for _, n, _, _ in melbourne[0])} parking bays in {len(melbourne[0])} runs, "
          f"{len(melbourne[1])} sign plates (last changed {melbourne_modified})", flush=True)
    glenorchy = kl.glenorchy_lines()
    print(f"Glenorchy: {len(glenorchy)} lines", flush=True)
    kl.write_mirror(args.out, {kl.HOBART: hobart, kl.GLENORCHY: glenorchy}, {
        kl.HOBART: {"url": kl.HOBART_LAYER, "licence": "CC BY 4.0", "fetched": now},
        kl.GLENORCHY: {"url": kl.GLENORCHY_ZIP, "licence": "CC BY 3.0 AU", "fetched": now},
        st.HOBART_TREES: {"url": st.HOBART_TREES_LAYER, "licence": "CC BY 4.0", "fetched": now,
                          "modified": trees_modified},
        st.MELBOURNE_TREES: {"url": st.MELBOURNE_EXPORT, "licence": "CC BY 4.0", "fetched": now,
                             "modified": melbourne_trees_modified},
        ku.HOBART_KERB_USE: {"url": ku.HOBART_KERB_USE_LAYER, "licence": "CC BY 4.0", "fetched": now,
                             "modified": kerb_use_modified},
        pl.BRISBANE_PARKING_LINES: {"url": pl.EXPORT, "licence": "CC BY 4.0", "fetched": now,
                                    "modified": brisbane_modified},
        mb.MELBOURNE_BAYS: {"url": mb.BAYS, "licence": "CC BY 4.0", "fetched": now, "modified": melbourne_modified},
    }, trees={st.HOBART_TREES: trees, st.MELBOURNE_TREES: melbourne_trees}, kerb_use={ku.HOBART_KERB_USE: kerb_use},
        parking_lines={pl.BRISBANE_PARKING_LINES: brisbane}, melbourne_bays={mb.MELBOURNE_BAYS: melbourne})
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
