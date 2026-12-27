"""Mirror the councils' kerb lines, street trees, retaining walls, street lights, parking bays and kerb restrictions
into one local file for the build worker (`providers/councils/kerb_lines.py`, `street_trees.py`, `retaining_walls.py`,
`street_lights.py`, `footpaths.py`, `kerb_use.py`, `parking_lines.py`, `melbourne_bays.py`, `sydney_bays.py`,
`launceston_bays.py`, `perth_bays.py`, `waverley.py`, `victoria_trees.py`, `south_australia.py`), and four councils' road
widths (`road_widths.py`).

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
- the City of Sydney's street trees, layer 0 of
  https://services1.arcgis.com/cNVyNtjGVZybOQWZ/arcgis/rest/services/Trees/FeatureServer, its `Street Tree` points (about
  35,000), 2,000 a page, in EPSG:7856, moved to EPSG:28356 (CC BY 4.0) (`providers/councils/street_trees.py`), and its
  accessible parking bays, `Mobility_parking` and `Road_names` in the same organisation (365 points and 1,841 streets),
  as lengths of kerb (CC BY 4.0) (`providers/councils/sydney_bays.py`): the same host as Hobart's;
- the City of Gold Coast's Kerb and Channel, layer 0 of
  https://services.arcgis.com/3vStCH7NDoBOZ5zn/arcgis/rest/services/Kerb_and_Channel/FeatureServer (about 45,000 lines),
  and its Urban Forest's trees outside parks, layer 0 of
  https://services.arcgis.com/3vStCH7NDoBOZ5zn/arcgis/rest/services/Urban_Forest/FeatureServer (about 470,000 points),
  and its retaining walls on land, layer 0 of
  https://services.arcgis.com/3vStCH7NDoBOZ5zn/arcgis/rest/services/Retaining_Wall/FeatureServer (about 3,200 lines),
  1,000 a page, in EPSG:28356 (CC BY 3.0). Another host (`services.arcgis.com`): the mirror job needs it allowed;
- Hobart's footpaths, layer 3 of its `Base_Road_Assets` service on the same host (4,122 polygons), in EPSG:28355 (CC BY
  4.0) (`providers/councils/footpaths.py`);
- the City of Launceston's kerbs, light poles and retaining walls, layers 4, 2 and 3 of
  https://services.arcgis.com/yeXpdyjk3azbqItW/arcgis/rest/services/RoadAssets/FeatureServer (5,271 lines, 1,642
  points and 690 lines), and its parking bays and yellow lines, layers 2 and 4 of its `Parking` service (4,721 outlines and
  1,603 lines),
  in EPSG:28355 (CC BY 4.0) (`providers/councils/launceston_bays.py`, `street_lights.py`): the Gold Coast's host;
- the City of Perth's kerb lines, road seal, parking bays, trees and street lights, the services `INF_RD_KERBLINES_PV`,
  `INF_RD_ROADSEAL_PV`, `PS_AST_PARKINGBAYSEXPLODED_PV`, `PKS_AST_TREESMASTER_PV` and `INF_PWR_LIGHTING_TVW_PV` of
  https://services7.arcgis.com/v8XBa2naYNQGOjlG/arcgis/rest/services (about 33,000 features), in EPSG:28350 (CC BY 4.0)
  (`providers/councils/perth_bays.py`). Another host (`services7.arcgis.com`): the mirror job needs it allowed;
- the City of Moreton Bay's street lights, layer 1 of
  https://services-ap1.arcgis.com/152ojN3Ts9H3cdtl/arcgis/rest/services/CMB_Council_Assets/FeatureServer (about 47,000
  points), 2,000 a page, in EPSG:7856, moved to EPSG:28356 (CC BY 4.0) (`providers/councils/street_lights.py`): the host
  of Latrobe's trees and three councils' road widths. And its footpaths, layer 3 of the same service (about 16,500
  lines), moved as its lights are, with the council's boundary, one feature of layer 1 of
  https://spatial-gis.information.qld.gov.au/arcgis/rest/services/Boundaries/AdministrativeBoundaries/MapServer (CC BY
  4.0) (`providers/councils/footpath_lines.py`). One more host (`spatial-gis.information.qld.gov.au`): the mirror job
  needs it allowed;
- Waverley Council's kerbs and on-street parking, the zipped shapefile "On street car parking bays v2" on
  https://opendata.transport.nsw.gov.au/data/dataset/waverley-council-data (0.7 MB, 9,996 lines, EPSG:28356; CC BY 4.0;
  released May 2021) (`providers/councils/waverley.py`). The host of NSW's speed zones: the mirror job needs it allowed;
- two Adelaide councils' kerbs and three's street trees (CC BY 4.0) (`providers/councils/south_australia.py`): the City of
  Adelaide's kerbs (2,993 lines, a zipped shapefile) and trees (6,031, a CSV) from
  https://s3.ap-southeast-2.amazonaws.com/dmzweb.adelaidecitycouncil.com/OpenData/, Burnside's trees (38,599, GeoJSON) and
  Prospect's (about 11,000, a CSV) from https://data.sa.gov.au/data/dataset/, and Port Adelaide Enfield's kerbs (about
  14,800 lines), layer 0 of https://services1.arcgis.com/o2uOINLfbzW2zEYE/arcgis/rest/services/Kerbs/FeatureServer, all
  in or projected to EPSG:28354. Two more hosts (`s3.ap-southeast-2.amazonaws.com` and `data.sa.gov.au`): the mirror job
  needs them allowed;
- three Victorian councils' trees (`providers/councils/victoria_trees.py`), in EPSG:28355. The City of Greater Geelong's
  "Trees", the portal's GeoJSON export of its `unittype = 'STREET'` points
  (https://www.geelongdataexchange.com.au/api/explore/v2.1/catalog/datasets/plaprodplacestreepoints_prod/exports/geojson,
  about 126,000 points in one request; CC BY 3.0). Latrobe City's "Tree Inventory", its trees outside parks, layer 0 of
  https://services-ap1.arcgis.com/AtixmNNZDz8cwc9l/arcgis/rest/services/Tree_Inventory_Trees%20View/FeatureServer (about
  36,000), and the City of Wodonga's "Street and reserve trees", layer 0 of
  https://services-ap1.arcgis.com/w6r4LlwgJu8O0neQ/arcgis/rest/services/Street_and_reserve_trees/FeatureServer (about
  95,000), 1,000 a page (CC BY 4.0). Two more hosts (`www.geelongdataexchange.com.au`, `services-ap1.arcgis.com`): the
  mirror job needs them allowed;
- four councils' road widths (`providers/councils/road_widths.py`), 1,000 a page: Sunshine Coast Council's sealed roads,
  layer 4 of https://services-ap1.arcgis.com/YQyt7djuXN7rQyg4/arcgis/rest/services/Transportation_ISO/FeatureServer (about
  16,000; CC BY 3.0 AU), Logan City Council's, layer 9 of
  https://services5.arcgis.com/ZUCWDRj8F77Xo351/arcgis/rest/services/SmartCitiesOD/FeatureServer (about 11,900; CC BY 3.0
  AU), Rockhampton Regional Council's, layer 0 of
  https://services-ap1.arcgis.com/hx2J5p82likyGt5G/arcgis/rest/services/Road_Segments/FeatureServer (CC BY 4.0), in
  EPSG:28356, and the City of Palmerston's, layer 0 of
  https://services-ap1.arcgis.com/PjwIgmNDvkMlgeWY/arcgis/rest/services/Roads/FeatureServer (about 2,000; CC BY 4.0), in
  EPSG:28352. One more host (`services5.arcgis.com`): the mirror job needs it allowed;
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

from mapcreator.providers.councils import footpath_lines as fl
from mapcreator.providers.councils import footpaths as fp
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import kerb_use as ku
from mapcreator.providers.councils import launceston_bays as lb
from mapcreator.providers.councils import melbourne_bays as mb
from mapcreator.providers.councils import parking_lines as pl
from mapcreator.providers.councils import perth_bays as pb
from mapcreator.providers.councils import retaining_walls as rw
from mapcreator.providers.councils import road_widths as rd
from mapcreator.providers.councils import south_australia as sa
from mapcreator.providers.councils import street_lights as sl
from mapcreator.providers.councils import street_trees as st
from mapcreator.providers.councils import sydney_bays as sb
from mapcreator.providers.councils import victoria_trees as vt
from mapcreator.providers.councils import waverley as wv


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
    sydney_trees, sydney_trees_modified = st.sydney_trees()
    print(f"Sydney: {len(sydney_trees)} street trees (last changed {sydney_trees_modified})", flush=True)
    gold_coast = kl.gold_coast_lines()
    print(f"Gold Coast: {len(gold_coast)} lines", flush=True)
    gold_coast_trees, gold_coast_trees_modified = st.gold_coast_trees()
    print(f"Gold Coast: {len(gold_coast_trees)} trees (last edited {gold_coast_trees_modified})", flush=True)
    adelaide = sa.adelaide_lines()
    print(f"Adelaide: {len(adelaide)} lines", flush=True)
    port_adelaide = sa.port_adelaide_lines()
    print(f"Port Adelaide Enfield: {len(port_adelaide)} lines", flush=True)
    adelaide_trees, adelaide_trees_modified = sa.adelaide_trees()
    print(f"Adelaide: {len(adelaide_trees)} street trees (last changed {adelaide_trees_modified})", flush=True)
    burnside_trees, burnside_trees_modified = sa.burnside_trees()
    print(f"Burnside: {len(burnside_trees)} street trees (last changed {burnside_trees_modified})", flush=True)
    prospect_trees, prospect_trees_modified = sa.prospect_trees()
    print(f"Prospect: {len(prospect_trees)} street trees (last changed {prospect_trees_modified})", flush=True)
    gold_coast_walls = rw.gold_coast_walls()
    print(f"Gold Coast: {len(gold_coast_walls)} retaining walls", flush=True)
    geelong_trees, geelong_trees_modified = vt.geelong_trees()
    print(f"Geelong: {len(geelong_trees)} street trees (last taken in {geelong_trees_modified})", flush=True)
    latrobe_trees, latrobe_trees_modified = vt.latrobe_trees()
    print(f"Latrobe: {len(latrobe_trees)} trees outside parks (last edited {latrobe_trees_modified})", flush=True)
    wodonga_trees, wodonga_trees_modified = vt.wodonga_trees()
    print(f"Wodonga: {len(wodonga_trees)} trees (last edited {wodonga_trees_modified})", flush=True)
    sydney, sydney_modified = sb.sydney()
    print(f"Sydney: {len(sydney)} places with accessible bays (last changed {sydney_modified})", flush=True)
    kerb_use, kerb_use_modified = ku.hobart_kerb_use()
    print(f"Hobart: {len(kerb_use)} kerb use lines (last edited {kerb_use_modified})", flush=True)
    brisbane, brisbane_modified = pl.brisbane_lines()
    print(f"Brisbane: {len(brisbane)} parking lines (last changed {brisbane_modified})", flush=True)
    melbourne, melbourne_modified = mb.melbourne()
    print(f"Melbourne: {sum(n for _, n, _, _ in melbourne[0])} parking bays in {len(melbourne[0])} runs, "
          f"{len(melbourne[1])} sign plates (last changed {melbourne_modified})", flush=True)
    hobart_footpaths = fp.hobart_footpaths()
    print(f"Hobart: {len(hobart_footpaths)} footpath areas", flush=True)
    launceston = kl.launceston_lines()
    launceston_bays = lb.launceston(kerbs=launceston)
    launceston_lights = sl.launceston_lights()
    launceston_walls = rw.launceston_walls()
    print(f"Launceston: {len(launceston)} kerbs, {len(launceston_bays)} parking bays and yellow lines, "
          f"{len(launceston_lights)} light poles, {len(launceston_walls)} retaining walls", flush=True)
    perth = kl.perth_lines()
    perth_bays = pb.perth(kerbs=perth)
    perth_trees, _ = st.perth_trees()
    perth_lights = sl.perth_lights()
    print(f"Perth: {len(perth)} kerb lines, {len(perth_bays)} parking bays, {len(perth_trees)} trees, "
          f"{len(perth_lights)} street lights", flush=True)
    moreton_bay_lights = sl.moreton_bay_lights()
    print(f"Moreton Bay: {len(moreton_bay_lights)} street lights", flush=True)
    moreton_bay_paths, moreton_bay_area, moreton_bay_modified = fl.moreton_bay_paths()
    print(f"Moreton Bay: {len(moreton_bay_paths)} footpaths (last edited {moreton_bay_modified})", flush=True)
    waverley, waverley_parking = wv.waverley()
    print(f"Waverley: {len(waverley)} kerb lines, {len(waverley_parking)} lengths of parking (released {wv.RELEASED})",
          flush=True)
    road_widths = {name: rd.fetch(name) for name in rd.SOURCES}
    print("Road widths: " + ", ".join(f"{name} {len(rows)}" for name, rows in road_widths.items()), flush=True)
    glenorchy = kl.glenorchy_lines()
    print(f"Glenorchy: {len(glenorchy)} lines", flush=True)
    kl.write_mirror(args.out, {kl.HOBART: hobart, kl.GLENORCHY: glenorchy, kl.GOLD_COAST: gold_coast,
                               kl.LAUNCESTON: launceston, kl.PERTH: perth, kl.WAVERLEY: waverley,
                               kl.ADELAIDE: adelaide, kl.PORT_ADELAIDE: port_adelaide}, {
        kl.HOBART: {"url": kl.HOBART_LAYER, "licence": "CC BY 4.0", "fetched": now},
        kl.GLENORCHY: {"url": kl.GLENORCHY_ZIP, "licence": "CC BY 3.0 AU", "fetched": now},
        kl.GOLD_COAST: {"url": kl.GOLD_COAST_LAYER, "licence": "CC BY 3.0", "fetched": now},
        kl.LAUNCESTON: {"url": kl.LAUNCESTON_LAYER, "licence": "CC BY 4.0", "fetched": now},
        kl.PERTH: {"url": kl.PERTH_LAYER, "licence": "CC BY 4.0", "fetched": now},
        fp.HOBART_FOOTPATHS: {"url": fp.HOBART_LAYER, "licence": "CC BY 4.0", "fetched": now},
        rw.LAUNCESTON_WALLS: {"url": rw.LAUNCESTON_LAYER, "licence": "CC BY 4.0", "fetched": now},
        kl.WAVERLEY: {"url": wv.PAGE, "licence": "CC BY 4.0", "fetched": now, "modified": wv.RELEASED},
        kl.ADELAIDE: {"url": sa.ADELAIDE_KERBS_ZIP, "licence": "CC BY 4.0", "fetched": now},
        kl.PORT_ADELAIDE: {"url": sa.PORT_ADELAIDE_LAYER, "licence": "CC BY 4.0", "fetched": now},
        st.ADELAIDE_TREES: {"url": sa.ADELAIDE_TREES_CSV, "licence": "CC BY 4.0", "fetched": now,
                            "modified": adelaide_trees_modified},
        st.BURNSIDE_TREES: {"url": f"{sa.DATA_SA}/dataset/{sa.BURNSIDE_DATASET}", "licence": "CC BY 4.0", "fetched": now,
                            "modified": burnside_trees_modified},
        st.PROSPECT_TREES: {"url": f"{sa.DATA_SA}/dataset/{sa.PROSPECT_DATASET}", "licence": "CC BY 4.0", "fetched": now,
                            "modified": prospect_trees_modified},
        lb.LAUNCESTON_BAYS: {"url": lb.BAYS, "licence": "CC BY 4.0", "fetched": now},
        pb.PERTH_BAYS: {"url": pb.BAYS, "licence": "CC BY 4.0", "fetched": now},
        sl.LAUNCESTON_LIGHTS: {"url": sl.LAUNCESTON_LAYER, "licence": "CC BY 4.0", "fetched": now},
        sl.PERTH_LIGHTS: {"url": sl.PERTH_LAYER, "licence": "CC BY 4.0", "fetched": now},
        sl.MORETON_BAY_LIGHTS: {"url": sl.MORETON_BAY_LAYER, "licence": "CC BY 4.0", "fetched": now},
        fl.MORETON_BAY_PATHS: {"url": fl.MORETON_BAY_LAYER, "licence": "CC BY 4.0", "fetched": now,
                               "modified": moreton_bay_modified},
        st.PERTH_TREES: {"url": st.PERTH_LAYER, "licence": "CC BY 4.0", "fetched": now},
        st.HOBART_TREES: {"url": st.HOBART_TREES_LAYER, "licence": "CC BY 4.0", "fetched": now,
                          "modified": trees_modified},
        st.MELBOURNE_TREES: {"url": st.MELBOURNE_EXPORT, "licence": "CC BY 4.0", "fetched": now,
                             "modified": melbourne_trees_modified},
        st.SYDNEY_TREES: {"url": st.SYDNEY_LAYER, "licence": "CC BY 4.0", "fetched": now,
                          "modified": sydney_trees_modified},
        st.GOLD_COAST_TREES: {"url": st.GOLD_COAST_LAYER, "licence": "CC BY 3.0", "fetched": now,
                              "modified": gold_coast_trees_modified},
        st.GEELONG_TREES: {"url": vt.GEELONG_EXPORT, "licence": "CC BY 3.0", "fetched": now,
                           "modified": geelong_trees_modified},
        st.LATROBE_TREES: {"url": vt.LATROBE_LAYER, "licence": "CC BY 4.0", "fetched": now,
                           "modified": latrobe_trees_modified},
        st.WODONGA_TREES: {"url": vt.WODONGA_LAYER, "licence": "CC BY 4.0", "fetched": now,
                           "modified": wodonga_trees_modified},
        rw.GOLD_COAST_WALLS: {"url": rw.GOLD_COAST_LAYER, "licence": "CC BY 3.0", "fetched": now},
        sb.SYDNEY_BAYS: {"url": sb.BAYS, "licence": "CC BY 4.0", "fetched": now, "modified": sydney_modified},
        ku.HOBART_KERB_USE: {"url": ku.HOBART_KERB_USE_LAYER, "licence": "CC BY 4.0", "fetched": now,
                             "modified": kerb_use_modified},
        pl.BRISBANE_PARKING_LINES: {"url": pl.EXPORT, "licence": "CC BY 4.0", "fetched": now,
                                    "modified": brisbane_modified},
        mb.MELBOURNE_BAYS: {"url": mb.BAYS, "licence": "CC BY 4.0", "fetched": now, "modified": melbourne_modified},
        **{name: {"url": src.layer, "licence": rd.ATTRIBUTIONS[name].licence, "fetched": now}
           for name, src in rd.SOURCES.items()},
    }, trees={st.HOBART_TREES: trees, st.MELBOURNE_TREES: melbourne_trees, st.SYDNEY_TREES: sydney_trees,
              st.GOLD_COAST_TREES: gold_coast_trees, st.GEELONG_TREES: geelong_trees, st.LATROBE_TREES: latrobe_trees,
              st.WODONGA_TREES: wodonga_trees, st.PERTH_TREES: perth_trees, st.ADELAIDE_TREES: adelaide_trees,
              st.BURNSIDE_TREES: burnside_trees, st.PROSPECT_TREES: prospect_trees},
        kerb_use={ku.HOBART_KERB_USE: kerb_use}, sydney_bays={sb.SYDNEY_BAYS: sydney},
        parking_lines={pl.BRISBANE_PARKING_LINES: brisbane}, melbourne_bays={mb.MELBOURNE_BAYS: melbourne},
        walls={rw.GOLD_COAST_WALLS: gold_coast_walls, rw.LAUNCESTON_WALLS: launceston_walls},
        waverley_bays=waverley_parking,
        kerb_bays={lb.LAUNCESTON_BAYS: launceston_bays, pb.PERTH_BAYS: perth_bays},
        lights={sl.LAUNCESTON_LIGHTS: launceston_lights, sl.PERTH_LIGHTS: perth_lights,
                sl.MORETON_BAY_LIGHTS: moreton_bay_lights},
        footpaths={fp.HOBART_FOOTPATHS: hobart_footpaths}, road_widths=road_widths,
        footpath_lines={fl.MORETON_BAY_PATHS: (moreton_bay_paths, moreton_bay_area)})
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
