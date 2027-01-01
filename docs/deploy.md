# Deploying mapcreator

The hosted service has four parts. Each can run on a different machine.

| Part | What | Needs |
|---|---|---|
| **Web app** (`mapcreator-web`) | Map page, job API, queue (SQLite), worker API | Small. Reachable from the internet, normally behind a reverse proxy or tunnel |
| **Build worker** (`mapcreator-worker`) | Pulls jobs, runs the pipeline, uploads zips | CPU and disk: about 2–6 CPU-minutes and 1–2 GB of RAM per 10 km of track. A build uses two processors for part of its time. Makes outbound connections only |
| **Object storage** | Finished zips, served to players | Any S3-compatible bucket (e.g. Cloudflare R2) with a public download domain |
| **Router** (GraphHopper, car profile) | Route previews on the map page | About 0.5 GB of RAM to serve Australia. The import needs about 3 GB for about 1.5 h |

The worker never accepts connections. In the example setup it sits on an internal Docker network whose only way out is an allowlisting proxy that refuses private address ranges. See `deploy/examples/`.

None of this needs a GPU, Windows or Assetto Corsa. The game is only for the developer's own testing (`harness/`).

## 1. Prepare data on the worker host

Mirrors make builds fast. Without them the worker reads elevation over HTTPS at about 1.6 s per MB. The canopy model is only usable from a mirror.

| Data | Size | Get it |
|---|---|---|
| Tasmania 2 m DEM | ~95 GB | The 2021 release: `python scripts/mirror.py tas-dem <dir>`, or `curl -L -C - -o <dir>/Tasmania_Statewide_2m_DEM_14-08-2021.tif https://data.source.coop/alexgleith/tasmania-dem-2m/Tasmania_Statewide_2m_DEM_14-08-2021.tif`. A newer release (`Tas_DEM_2m_2026-08-07.tif`, from ELVIS) is mirrored the same way: keep the date in its file name, or put `{"release": "YYYY-MM-DD"}` in a `<file>.json` beside it, and point `MAPCREATOR_TAS_DEM` at it (`docs/data-sources.md`, "A newer release of the State DEM") |
| Tasmania canopy height (2 m) | 26 GB zip → ~10 GB TIFF | `python scripts/mirror.py tas-chm <dir>` (downloads, then extracts `CHM_2m/TAS_CHM_2m.tif`) |
| NSW's 1 m LiDAR at Mount Panorama | about 50 MB, 12 tiles | Ordered by hand from ELVIS, once (`docs/data-sources.md`, "NSW's 1 m LiDAR"), then `python scripts/mirror_nsw_lidar.py <dir>/nsw-lidar <zip> ...`; set `MAPCREATOR_NSW_LIDAR` on the worker and mount the folder read-only. Optional: without it, or if the folder can't be read (a warning in the log), the circuit is built on NSW's 5 m DEM |
| Queensland's and the ACT's 1 m LiDAR, twelve places | about 13 GB | Ordered by hand from ELVIS (`docs/data-sources.md`, "Queensland's and the ACT's 1 m LiDAR"), then `python scripts/mirror_lidar_surveys.py <dir>/lidar-surveys <zip> ...` (while the order's links last, `python3 scripts/fetch_lidar.py surveys <dir>/lidar-surveys` fetches and checks them instead); set `MAPCREATOR_LIDAR_SURVEYS` on the worker and mount the folder read-only. Builds keep what they read of the tiles in the cache, up to 3 GB. Optional: without it, or if the folder can't be read (a warning in the log), their roads are built on the 5 m DEMs |
| OpenStreetMap, Australia | ~0.9 GB `.osm.pbf` | `https://download.geofabrik.de/australia-oceania/australia-latest.osm.pbf` |
| OSM index | SQLite, built from the extract | `python -m mapcreator.providers.osm.index build australia-latest.osm.pbf australia.sqlite` (needs the `osm` extra: pyosmium) |
| Councils' kerb lines (Hobart, Glenorchy, Launceston, Gold Coast, Perth, City of Adelaide, Port Adelaide Enfield), Hobart's footpaths, Brisbane's parking lines, Melbourne's street trees and parking bays, the Gold Coast's trees, its and Launceston's retaining walls, Launceston's and Perth's parking bays and street lights, Moreton Bay's street lights and footpaths, Perth's, Geelong's, Latrobe's, Wodonga's, Adelaide's, Burnside's and Prospect's street trees, Sydney's street trees and accessible bays, Waverley's kerbs and parking, and the Sunshine Coast's, Logan's, Rockhampton's and Palmerston's road widths | about 145 MB SQLite | `python scripts/mirror_kerb_lines.py <dir>/kerb_lines.sqlite`, from a host that may reach `services1.arcgis.com`, `services.arcgis.com` (the Gold Coast's and Launceston's), `services7.arcgis.com` (Perth's), `maps.gcc.tas.gov.au`, `s3.ap-southeast-2.amazonaws.com` (Adelaide's), `data.sa.gov.au` (Burnside's and Prospect's), `data.brisbane.qld.gov.au`, `data.melbourne.vic.gov.au`, `opendata.transport.nsw.gov.au`, `www.geelongdataexchange.com.au`, `services-ap1.arcgis.com` (Latrobe's, Wodonga's, Moreton Bay's, the Sunshine Coast's, Rockhampton's and Palmerston's) `services5.arcgis.com` (Logan's) and `spatial-gis.information.qld.gov.au` (Moreton Bay's boundary) (not the worker), monthly; then set `MAPCREATOR_KERB_LINES` on the worker and mount the file read-only. Optional: without it, town roads' kerbs come from the rules |
| Tasmania's speed limits on State roads (Building Tasmania) | about 3 MB SQLite | `python scripts/mirror_speed_limits.py <dir>/speed_limits.sqlite`, from a host that may reach `data.stategrowth.tas.gov.au` (not the worker), monthly; then set `MAPCREATOR_SPEED_LIMITS` on the worker and mount the file read-only. Optional: without it, speed signs and the CAMs' limit come from OSM's `maxspeed` alone |
| Victoria's speed zones on every road (Department of Transport and Planning) | SQLite, about 472,000 zones | `python scripts/mirror_speed_limits.py --state vic <dir>/vic_speed_zones.sqlite`, from a host that may reach `services-ap1.arcgis.com` (not the worker), monthly; then set `MAPCREATOR_VIC_SPEED_LIMITS` on the worker and mount the file read-only. Optional: without it, Victoria's speed signs and CAMs' limit come from OSM's `maxspeed` alone |
| Victoria's safety barriers and lane widths (the Department of Transport and Planning's AusRAP survey) | SQLite, 76 MB, 243,673 stretches of road | `python scripts/mirror_road_survey.py <dir>/vic_road_survey.sqlite`, from a host that may reach `discover.data.vic.gov.au` and `opendata.transport.vic.gov.au` (not the worker; one 77 MB download), once, and again when a new survey is published; then set `MAPCREATOR_VIC_ROAD_SURVEY` on the worker and mount the file read-only. Optional: without it, guard rails come from the ground's slope and lane widths from the road's class |
| Lane widths of Sydney's State roads (Transport for NSW's Sydney Region Carriageway) | SQLite, 5 MB, 11,441 lengths of road | `pip install pyogrio`, then `python scripts/mirror_road_survey.py --state nsw <dir>/nsw_road_widths.sqlite`, from a host that may reach `opendata.transport.nsw.gov.au` (not the worker; one 2.4 MB download), once, and again when a new one is published; then set `MAPCREATOR_NSW_ROAD_WIDTHS` on the worker and mount the file read-only. Optional: without it, lane widths come from the road's class |
| Western Australia's lane widths, sealed shoulders and kerbs on State roads (Main Roads) | SQLite, 16 MB, 46,316 lengths of road | `python scripts/mirror_road_survey.py --state wa <dir>/wa_road_survey.sqlite`, from a host that may reach `catalogue.data.wa.gov.au` and `hub.arcgis.com` (not the worker; one 53 MB download), monthly; then set `MAPCREATOR_WA_ROAD_SURVEY` on the worker and mount the file read-only. Optional: without it, lane widths come from the road's class and kerbs from the town-road rule |
| Victoria's speed limit signs (Department of Transport and Planning) | about 11 MB SQLite, 88,000 signs | `python scripts/mirror_speed_signs.py <dir>/vic_speed_signs.sqlite`, from a host that may reach `opendata.transport.vic.gov.au` (not the worker; one 180 MB download, read as it comes), monthly; then set `MAPCREATOR_VIC_SPEED_SIGNS` on the worker and mount the file read-only. Optional: without it, Victoria's speed signs are made up where the limit changes |
| WA's road signs (Main Roads WA) | about 35 MB SQLite, 200,000 boards | `python scripts/mirror_road_signs.py <dir>/wa_road_signs.sqlite`, from a host that may reach `catalogue.data.wa.gov.au` and `hub.arcgis.com` (not the worker; about 230 MB down), monthly; then set `MAPCREATOR_WA_ROAD_SIGNS` on the worker and mount the file read-only. Optional: without it, WA's speed signs are made up where the limit changes, and its stop, give way and no-turn signs are OpenStreetMap's |
| South Australia's signs on State maintained roads (Department for Infrastructure and Transport) | about 9 MB SQLite, 64,000 signs | `python scripts/mirror_road_signs.py --state sa <dir>/sa_road_signs.sqlite`, from a host that may reach `www.dptiapps.com.au` (not the worker; one 11 MB download), monthly; then set `MAPCREATOR_SA_ROAD_SIGNS` on the worker and mount the file read-only. Optional: without it, signs are made up or OpenStreetMap's, as elsewhere |
| Building outlines where OpenStreetMap has none (Microsoft, via Overture Maps) | about 240 MB SQLite, 8.6 million outlines | `python scripts/mirror_building_outlines.py <dir>/building_outlines.sqlite` (needs `pyarrow`), from a host that may reach `overturemaps-us-west-2.s3.us-west-2.amazonaws.com` (not the worker; it reads about 2 GB, 7 minutes), once or twice a year; then set `MAPCREATOR_BUILDING_OUTLINES` on the worker and mount the file read-only. Optional: without it, suburbs nobody has mapped are open ground |
| New South Wales' posted speed zones (Transport for NSW) | about 40 MB SQLite | `python scripts/mirror_speed_limits.py --state nsw <dir>/nsw_speed_zones.sqlite`, from a host that may reach `opendata.transport.nsw.gov.au` (not the worker; one 380 MB download), monthly; then set `MAPCREATOR_NSW_SPEED_LIMITS` on the worker and mount the file read-only. Optional: without it, NSW's speed signs and CAMs' limit come from OSM's `maxspeed` alone |
| Western Australia's legal speed limits (Main Roads WA) | about 8 MB SQLite | `python scripts/mirror_speed_limits.py --state wa <dir>/wa_speed_zones.sqlite`, from a host that may reach `catalogue.data.wa.gov.au` and `hub.arcgis.com` (not the worker; one 77 MB download), monthly; then set `MAPCREATOR_WA_SPEED_LIMITS` on the worker and mount the file read-only. Optional: without it, WA's speed signs and CAMs' limit come from OSM's `maxspeed` alone |
| The ACT's speed zones, kerbs, street trees, street lights, safety barriers, road signs and land parcels (ACT Government) | about 140 MB SQLite | `python scripts/mirror_act.py <dir>/act.sqlite`, from a host that may reach `services1.arcgis.com` (not the worker; about 500 requests, 3 minutes), monthly; then set `MAPCREATOR_ACT_ASSETS` on the worker and mount the file read-only. Optional: without it, roads in the ACT are built from the national data alone |
| New Zealand's building outlines and land parcels (LINZ), speed limits (NZTA) and Otago's land cover (Landcare Research) | about 410 MB SQLite, 3.2 million buildings and 2.5 million parcels | `python scripts/mirror_new_zealand.py <dir>/nz_records.sqlite`, from a host that may reach `services.arcgis.com` and `services6.arcgis.com` (not the worker; about 3,100 requests, 12 minutes, 0.5 GB of memory and 1 GB of disk while it runs), once or twice a year, and with `--only speed_limits` every month or two (under a minute; it stops, and says so, while NZTA is publishing them, about 6 to 9 PM in New Zealand, and on a day when they came out short); then set `MAPCREATOR_NZ_RECORDS` on the worker and mount the file read-only. Optional: without it no build asks those hosts for anything, and New Zealand's buildings, speed limits and land cover are OpenStreetMap's, footpaths have their standard widths, and country roads have no fences but the mapped ones |

To build the index without installing Python on the host, use the one-shot index image:

```sh
docker build -f deploy/examples/Dockerfile.index -t mapcreator-index:local .
docker run --rm -v <osm dir>:/data mapcreator-index:local \
  /data/australia-latest.osm.pbf /data/australia.sqlite
```

Don't use a bare `python:3.12-slim` container for this. pyosmium's wheel links the system's libexpat, which the slim image doesn't ship, so `import osmium` fails there. The example Dockerfiles install it.

To serve two countries, index each one's extract and put the indexes together, which takes less memory than one index of both extracts:

```sh
docker run --rm -v <osm dir>:/data --entrypoint python mapcreator-index:local \
  -m mapcreator.providers.osm.index join /data/australia.sqlite /data/new-zealand.sqlite /data/both.sqlite
```

Both must come from the same release's code, or differ only in what one country alone keeps (it says so otherwise). Neighbours' extracts both hold the roads that cross their border, and the new index keeps each once. Use extracts of the same day for those. To add a third country, join it with the file you got. A large country can be made from its regions' extracts the same way: an index takes about 2.4 GB of memory for each GB of its extract. The router then needs both countries' roads as well, from the two extracts joined with `osmium merge`.

Refresh the extract and rebuild the index now and then (e.g. monthly), and whenever the code's index layout changes (`SCHEMA_VERSION` in `providers/osm/index.py`; layout 3 added railways and paths, layout 4 service roads and tracks and the tagged nodes on the roads (traffic signals, crossings, stop and give-way signs): a fifth to a third larger on the Victorian and Tasmanian extracts, almost all of it the service ways; the 6,154 nodes on Tasmania's roads add 0.6 MB; layout 5 the tags a route on a track needs, its grade and access above all: 0.2% larger on Tasmania's; layout 6 the gates, cattle grids and fords mapped on a node, on the roads and the tracks a route may use; layout 7 the bus stops and the turn bans, for the stops, shelters and no-turn signs; layout 8 the rivers, lakes and dams, and the other kinds in `providers/osm/features.py`, in a pass of their own). A kind added to layout 8 later (petrol stations, "fuel"; car parks, "car_park"; fences, walls and hedges, "barrier"; single trees, "tree"; sports grounds, "pitch"; street lights, "street_lamp"; and the ten added together at the end of December 2026 so that one rebuild covers them, towns, railway platforms and guard rails among them) needs a rebuild too: the index lists the kinds it holds, and a build goes on without one it lacks. So does the speed humps' tag (`traffic_calming`), kept on the roads' nodes since December 2026: until the rebuild, a track that asks for speed humps gets only those mapped as ways. An index of an older layout keeps serving what it holds, so builds go on, but what the newer layout adds is missing until it's rebuilt. A worker reads only the layouts its code knows, so swap in an index of a new layout only once the worker runs code that reads it, never before. The index records the extract's timestamp (`metadata()` in `providers/osm/index.py`). The whole of Australia takes 3.9 GB of memory and about 15 minutes. If the build host has less than 5 GB free, build the index on another machine and copy the file over. `--locations sparse_file_array,/data/nodes.bin` keeps the nodes' places in a 2.3 GB file instead, but every way looks its nodes up all over it: without memory to cache the whole file it reads the disk for each, and doesn't finish. A container's memory limit counts that cache too.

## 2. Build the worker image and smoke-test it

```sh
docker build -f deploy/examples/Dockerfile.worker -t mapcreator-worker:local .
```

Run the CLI pipeline in that image against the mirrors. This needs no web app, no token and no object storage. The image runs as uid 10001, so on a Linux host make the output folder writable first (`sudo install -d -o 10001 -g 10001 <output dir>`):

```sh
docker run --rm --entrypoint mapcreator \
  -e MAPCREATOR_WORK_DIR=/out \
  -e MAPCREATOR_TAS_DEM=/mirror/Tasmania_Statewide_2m_DEM_14-08-2021.tif \
  -e MAPCREATOR_TAS_CHM=/mirror/CHM_2m/TAS_CHM_2m.tif \
  -e MAPCREATOR_OSM_INDEX=/osm/australia.sqlite \
  -v <mirror dir>:/mirror:ro -v <osm dir>:/osm:ro -v <repo>/examples:/jobs:ro \
  -v <output dir>:/out -v mapcreator-cache:/cache \
  mapcreator-worker:local build /jobs/grasstree_hill.json
```

It should finish with `[validate] ... "ok": true`. The installable zip is `<output dir>/grasstree_hill/05_track/grasstree_hill.zip`. The scenery stage should report `"tree_source": "canopy model"` when the canopy mirror is mounted.

Bind mounts on Docker Desktop for Windows are much slower than a Docker volume. If the profile or scenery stage is slow, copy the mirrors into a named volume and mount that instead.

## 3. Production

Each step below is a decision or an account for the operator to set up. They aren't automated:

1. **Object storage.**
   - A bucket with a public custom domain for downloads, and a lifecycle rule that deletes objects a few days after `MAPCREATOR_KEEP_DAYS`.
   - One key, for the worker, scoped to that bucket. Worker settings: `MAPCREATOR_STORAGE=s3`, `MAPCREATOR_S3_*`, `MAPCREATOR_DOWNLOAD_BASE`.
   - The web app holds no key: `MAPCREATOR_STORAGE=public` and `MAPCREATOR_DOWNLOAD_BASE`. Most stores can't issue a delete-only key, and a key that can delete can also overwrite downloads, which matters on the internet-facing host. (`s3` on the web side works too, if you'd rather it deleted expired tracks itself.)
2. **Secrets.**
   - Worker token: `MAPCREATOR_WORKER_TOKEN`, the same on both sides, at least 32 characters.
   - IP salt: `MAPCREATOR_IP_SALT`.
   - Turnstile keys: `MAPCREATOR_TURNSTILE_SECRET` and `MAPCREATOR_TURNSTILE_SITE_KEY`.
   - Keep these in a secrets manager and inject them at deploy time. Never commit them.
3. **Router.**
   - Make the routing copy of the same extract (osmium-tool), import a GraphHopper car graph from it and serve it to the web app only (`deploy/graphhopper/README.md`).
   - **Re-import after any change to `deploy/graphhopper/`.** GraphHopper refuses a graph imported with another model or other encoded values. The forestry tracks' phase 2 changed all three: the custom model (tracks of every grade, public service roads), the encoded values (`surface`, for the soft track note) and the extract it imports (driveways, car park aisles and `4wd_only=yes` ways left out). Until the router is re-imported, its previews refuse grade 4 and 5 tracks and public service roads that the build takes (`docs/known-issues.md`).
   - Set `MAPCREATOR_ROUTER=graphhopper` and `MAPCREATOR_GRAPHHOPPER_URL`.
   - **Racing circuits.** GraphHopper can't preview one: its car knows no `highway=raceway`, and its import drops the small islands of road that circuits are. The web app answers for them itself from an index of Australia's raceways, with the build's own router. Make it from the same extract, with osmium-tool and pyosmium, then mount it read-only and set `MAPCREATOR_RACEWAY_INDEX` to its path:

     ```sh
     osmium tags-filter australia-latest.osm.pbf w/highway=raceway -o raceways.osm.pbf
     python -m mapcreator.providers.osm.index build raceways.osm.pbf raceways.sqlite
     ```

     Without it, points on a circuit are refused or moved to a road nearby, as before. The race tracks the page offers by name don't need it.
   - Once every worker runs a build that knows a job's guide, set `MAPCREATOR_ROUTE_GUIDE=true` on the web app: each job then carries the preview's path and the build follows it, so a road the preview passed isn't refused because the build's own routing found another way (`docs/data-flows.md`).
4. **Web app.**
   - Deploy `deploy/examples/compose.web.yaml`, behind TLS on a public hostname (`MAPCREATOR_PUBLIC_URL`). The app serves `/robots.txt` and `/sitemap.xml`, and gives its pages a canonical link, at that address; without it the sitemap uses the address each request came in on and the pages carry no canonical link.
   - If a proxy sets the client address, configure `MAPCREATOR_TRUSTED_PROXIES` and `MAPCREATOR_CLIENT_IP_HEADER`.
   - The search box's names for Australia, New Zealand and Britain come with the code. A country whose lists are too big for that has them in a folder on the web app's machine: make them with `python scripts/make_place_names.py <extract> --out <names dir>/osm-names-de` (Germany's; `SETS` in `service/static/names.js` has each folder's name), mount `<names dir>` read-only and set `MAPCREATOR_NAMES_DIR` to its path. The app serves them under `/names/` and looks for new folders when it starts. To refresh a list, put the new folder in place of the old one whole. Without one, roads there can still be picked on the map, and the search box says that it has no names there.
   - To offer the ready-made tracks at `/tracks.html`, set `MAPCREATOR_EXAMPLE_TRACKS=true`. The worker then builds each one when the queue is empty and rebuilds it weekly; nothing else needs scheduling. Keep `MAPCREATOR_KEEP_DAYS`, and the bucket's lifecycle rule, well above a week, or the downloads expire between rebuilds. The same setting puts a road of the week at the top of the page, one more build a week. Look for `the ready-made track <name> didn't build` in the web app's log: the page keeps the last good build meanwhile, until it expires.
   - To let people report faults on finished tracks, set `MAPCREATOR_REPORTS_TOKEN` to a random value of its own (`python -c "import secrets; print(secrets.token_urlsafe(32))"`) and open `/reports.html` with it to read them. Once a week a line starting `fault reports:` in the web app's log says how many came and of what kind, for a scheduled job to pass on. To stop, take the setting away: the button and the list go, and what's stored stays until it's 90 days old. Going back to a release from before reports needs no change to the database, but that code doesn't delete old reports either.
5. **Worker.**
   - Deploy `deploy/examples/compose.worker.yaml` with `MAPCREATOR_API_BASE` set to the web app's public URL.
   - Mount the mirrors and index read-only.
   - Add the API and storage hosts to `egress-allowlist.txt`.
   - Check isolation: from inside the worker container, a private address must be unreachable, and an allowed host must answer through the proxy.
6. **Retention.** Defaults: jobs and downloads 30 days (`MAPCREATOR_KEEP_DAYS`), IP hashes 2 days (`MAPCREATOR_IP_HASH_DAYS`). Add a bucket lifecycle rule as a backstop.

Every setting is a `MAPCREATOR_*` environment variable:
- the service's in `src/mapcreator/service/settings.py`
- the pipeline's in `src/mapcreator/config.py` and `config.local.toml.example`

## 4. Operating the queue

`mapcreator-admin` works on the web app's job database directly. Run it inside the web container, where the database and settings are:

```sh
docker exec <web container> mapcreator-admin stats                    # jobs per status, worker last heard from
docker exec <web container> mapcreator-admin list --status failed     # newest first
docker exec <web container> mapcreator-admin show <job id>            # one job in full, no client data
docker exec <web container> mapcreator-admin requeue <job id>         # failed or running back to queued, attempts reset
docker exec <web container> mapcreator-admin fail <job id> --reason "..."   # shown on the job page
docker exec <web container> mapcreator-admin delete <job id>          # the download goes with the bucket's lifecycle rule
```

`GET /api/status` says whether a worker has been heard from in the last two minutes; the map page warns visitors when it hasn't.

`GET /api/metrics` gives the same in Prometheus text format, plus the builds under way: `mapcreator_jobs_queued`, `mapcreator_jobs_running` and `mapcreator_builder_online`. Point a scrape job at it to graph how many builds are waiting. It's public like `/api/status` and carries no job ids, roads or client data. Finished and failed totals aren't there, because retention deletes old jobs; count those from the worker's log.
