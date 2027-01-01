# Architecture

## Pipeline

Every stage reads files and writes files, so each one can be tested and rerun on its own. The CLI and the hosted service use the same `job.json`.

```
job.json (waypoints, width option, layouts, junctions)
   │
route     01_route     snapped OSM centreline and its ways' tags (roads from the local OSM index); the side-road
                       junctions and roundabouts along it (junctions.json); the ramps meeting it at a slip angle
                       (ramps.json); the roads crossing over or under it (crossings.json), and the railways and
                       paths crossing it (crossing_lines.json); the railway lines near it and its level crossings
                       (railways.json)
                       a race track's surroundings and facts (venue.json); where asked, the road first moved onto
                       the one the height model shows (road_line.json, docs/road-line.md)
profile   02_profile   DEM sampling, smoothing with a grade-change limit and grade cap, bridge dips filled, humps
                       under a road crossing over bridged; bridges the DEM doesn't hold (older than them, or too
                       coarse) found and warned about (dem_age.json)
section   03_section   sealed or unsealed (OSM surface, short runs merged), setts, blocks or bricks, width (OSM width → lanes × lane width →
                       narrow → class default, narrower on gravel; the lane width from a road authority's survey where there is one; +15% / +30%), camber from the DEM (limited by
                       width, less so on race tracks; crown only on bridges and tunnels), crown; kerbs and footpaths on town stretches,
                       the road kerb to kerb there (kerbs.json; building footprints and cadastral parcels); the roundabouts the route drives (roundabouts.json), then the side roads'
                       stubs (stubs.json), the slip ramps and the shallow forks' gore stubs (ramps.json) and the
                       roads crossing it (crossing_roads.json), the pram ramps on the kerbs (pram_ramps.json) and the parking restrictions along them (kerb_use.json), the houses' made-up driveways (house_drives.json), fences (yard_fences.json) and letterboxes (letterboxes.json), and the lanes to paint (lanes.json), planned
mesh      04_mesh      road chunks (≤ 65,535 vertices each), the wear drawn on the sealed ones (road_wear.json), verges, the side roads' 100 m stubs joined to the road by
                       their flares, each roundabout's ring, island and closed exits, each slip ramp's
                       taper, painted gore, nose island and 60 m stub (and each shallow fork's, its stub to 100 m
                       in from the road's edge), adaptive terrain corridor (in
                       ground classes from TASVEG in Tasmania, NSW's SVTM, Victoria's EVCs and Queensland's REs in their states, and NVIS, CLUM and WorldCover elsewhere, for Grass FX), the route's own bridges (a kerb strip and
                       parapets; an open deck over the ground, with abutments and piers, where the gap allows;
                       bridges.json), 1:2 batters on fills, guard rails (a road authority's survey's or OSM's, else by the ground's slope; up to a bridge over a gap) and furniture (none in
                       side roads' mouths, on a roundabout's island side or on a bridge), traffic signals at OSM's
                       signal sites (flashing amber) and street-name blades at named junctions (signals.json), ONE WAY,
                       NO ENTRY and OSM's tagged GIVE WAY, STOP and zebra crossings and turn bans (signs.json), its bus stops and shelters (bus_stops.json), a council's retaining walls, each
                       stub's closure and police
                       cars at some major ones (closures.json), the roads crossing it and the bridges over it, with their
                       piers and abutments (crossing_roads.json), footbridges and rail bridges over the route and paths
                       and railways under its bridges (rail_and_paths.json), railway lines and level crossings
                       (railways.json) with their platforms, the overhead wires over trams (planned by the section stage,
                       tram_wires.json) and over electric railways, the fences, walls and hedges OSM has
                       (mapped_fences.json) and paddock fences along the parcels' boundary with
                       their gates (fences.json), AC dummies
scenery   04b_scenery  trees (canopy model, else ESA WorldCover masked by Meta/WRI canopy, with Victoria's mapped town trees in its place, and the trees and rows of trees OSM maps), typed by TASVEG in Tasmania, trunk colliders, orchards' trees and the rows of vines and crops planned (farm_rows.npz, built by the track stage), buildings from footprints (none on a side road's first 100 m or its stub, on a roundabout's ring or small island, on a road crossing the route or under a bridge over it)
                       and silos, tanks, towers and wind turbines where they're mapped, with the country out to those past the
                       terrain's edge that the road sees (landmarks.json)
track     05_track     numpy KN5 writer (timing gates clear of side roads' mouths, past a bridge's kerb strip; each layout's rally
                       stage boards at its own gates, in its KN5 alone: stage_boards.json; replay cameras: cameras.json), DDS textures, fast_lane.ai per layout, ini files, ui, ATTRIBUTION.txt,
                       centreline.geojson, combined_data.geojson and road_guide.json (ODbL), the zip
validate  06_validate  static checks (report.json); the in-game harness is for development only
```

The stage names are `mapcreator.pipeline.STAGE_NAMES`; `mapcreator <stage> job.json` reruns one, `mapcreator build job.json` runs them all. No stage needs a GPU, Blender, the AC SDK or the game. `data-flows.md` lists each stage's inputs and outputs. `mapcreator network net.json` runs them for each of several roads that meet, and puts the results together as one track (`joined-roads.md`).

The mesh and scenery stages run side by side (`pipeline/runner.py`; on a race track one after the other, so the scenery keeps off the pit lane and buildings built, and on a long road through a city too, where both at once take more memory than a build may have: over 300 km of roads within 300 m of the route; and on a road of more than 30 km in New Zealand, where both hold its 1 m heights), so anything both need comes from an earlier stage. The side roads' stubs are one such thing: the section stage plans them (`core/stubs.py`, `03_section/stubs.json`), the mesh stage builds them from the plan, and the scenery, track and validate stages read the same plan to keep trees off them, keep timing gates out of their mouths and check them. Roundabouts the route drives are another (`core/roundabouts.py`, `03_section/roundabouts.json`): planned first, so the stubs keep off them, and built, cleared and checked from the same plan. So are the roads crossing the route (`core/crossing_roads.py`, `03_section/crossing_roads.json`). Slip ramps (`core/ramps.py`, `03_section/ramps.json`) are planned after the stubs and rings, keeping off both, so no stub or ring changes for them; the mesh stage writes those it built to `04_mesh/ramps.json`. The shallow forks' gore stubs (`core/forks.py`) are planned next, with the ramps' code, keeping off the stubs, rings and ramps, and go in the same files as ramps marked `fork`. The roads crossing the route are planned last, so their bridges' piers and abutments keep off all of these. The mesh stage writes what it actually built (`04_mesh/stubs.json`, `04_mesh/roundabouts.json`), less any stub, exit or ring that failed its checks on the built meshes, and the track and validate stages read those. The route's own bridges (`core/bridges.py`) are planned and built in the mesh stage alone, from the profile's bridge stations, since the scenery stage doesn't need them (trees already keep off the deck); the mesh stage writes them as built (`04_mesh/bridges.json`), and the track and validate stages read that. The route's own tunnels (`core/tunnels.py`) are planned and built in the mesh stage too, written as built to `04_mesh/tunnels.json`; the scenery stage plans them again from the same stations and mouths (`mesh_stage.mouths_as_planned`), so its trees stand on the same raised ground over the box as the terrain does. The scenery stage runs in a process of its own (`pipeline/beside.py`), because Python runs one thread of a process at a time: in two threads the stages mostly took turns, and a town's build took about half as long again. Its log, its result and its failure come back to the build's process, and it ends when that does. So the two share nothing in memory. NVIS, NSW's SVTM, TASVEG and the buildings, which both read along the corridor, are read once in each process, the vegetation out to the ground classes' reach (`core.reach.GROUND_M`), of which the trees take their part (`providers/corridor_memo.py`); what has to be downloaded for it is downloaded once, with the second process waiting for the first.

A server that's down costs a build about two minutes, once (`providers/patience.py`): when nothing asked of it has been answered for 90 s, the sources that ask it are left out, with a line in the log, and it isn't asked again in that build, by either of its two processes. Before, each source waited for itself: on 27 Dec 2026 a 6 km road in Melbourne took ten minutes, nine of them waiting for one server. A server that's slow but answers gets two minutes in all from each of the build's two processes, and is then left out in the same way; what it did send is kept for the next build. Heights are the exception, since there's no track without them. A raster read from a web server (`providers/raster.py`, `reading`) is asked for three times, with one, two and four minutes to be answered. Where the land seen from kilometres off still can't be read the track is built without it, and the report says so.

## OSM data

Production reads OpenStreetMap from a local index, not from Overpass (public Overpass is for light development use only):

```
Geofabrik extract (.osm.pbf) ──build once (pyosmium)──▶ index (SQLite) ──query by box──▶ route stage, scenery stage, DevRouter
```

- **`providers/osm/index.py`** makes one pass over the extract and keeps eight kinds of way, with node coordinates resolved: drivable roads (the classes in `overpass.DRIVABLE`, with their node ids, because routing needs shared nodes to connect ways), railways and paths (`overpass.RAILWAYS` and `overpass.PATHS`, with their node ids, because a level crossing or a path crossing at grade shares a node with the road and a bridge doesn't), service roads and tracks (`overpass.SERVICE`, with their node ids, because a driveway meets its road at a shared node), closed `building=*` ways, overhead power lines, raceways, and the barriers and sand beside raceways. It also keeps mapped features such as rivers, landmarks, vineyards and orchards, each kind an entry in `providers/osm/features.py` (`KINDS`). Each kind has an R*Tree on its lon/lat boxes.
- **Roads:** `index.query(path, bbox)` returns the same JSON as Overpass (`{"elements": [nodes..., ways...]}`), so `graph.build` doesn't know which source it was given. `providers/osm/roads.py` picks the source: the index when `osm_index` is set, Overpass otherwise. Overpass answers are cached on disk; index answers aren't.
- **Railways and paths:** `index.railways_and_paths(path, bbox)` returns them in the same JSON, apart from the roads, so the router never routes along a footpath. `roads.railways_and_paths_for_bbox` picks the source as for roads, and narrows an Overpass answer to what the index keeps (`index.as_indexed`), so both sources give the same ways and tags. They are what can cross a road on a bridge or under one (footbridges, rail bridges, and the paths and lines under the route's bridges).
- **Service roads and tracks:** `index.service_ways(path, bbox)` returns them in the same JSON, apart from the roads (`roads.service_ways_for_bbox` picks the source and narrows an Overpass answer, as for railways and paths). Only the route stage reads them, to find the driveways, service roads and tracks leaving the route, whose mouths are kept clear (`core.junctions.find_driveways`). They're never a junction and never a crossing. The tracks and the public service roads among them (no `service=*` subtype) also come to the router, through `index.tracks` (`roads.tracks_for_bbox`), costed so a route takes one only where a point is on it; the route keeps only those it drives, and the rest stay mouths.
- **Raceways** (`highway=raceway`) come to the router with the tracks, costed the same way. `index.venue(path, bbox)` returns what stands beside them (`roads.venue_for_bbox` picks the source); only the route stage of a race track asks for it (`docs/race-tracks.md`).
- **Buildings:** `index.buildings(path, bbox, epsg)` returns footprints in the region's CRS, and `index.building_records` each with its tags. The national fallback regions use them when `osm_index` is set, together with the measured outlines of the states that publish them (`providers.building_outlines`, `core.measured_buildings`; Queensland so far), and with Microsoft's where neither has a building and `building_outlines` is set (`providers.overture.buildings`); Tasmania uses theLIST's footprints, and takes OSM's levels, heights and roof shapes onto them (`core.buildings.join_osm`).
- The index is opened read-only and immutable, so it can sit on a read-only mount. A rebuild writes a new file and moves it into place when complete; nothing updates the index in place.
- Building the index needs pyosmium (the `osm` extra); querying needs only Python's `sqlite3` with the R*Tree module.

## Code layout

```
src/mapcreator/
  core/        centreline, circuit, start_line, profile, section, mesh, scene, scenery, sprites, textures, roadside, kn5, ai_line,
               layout, package, validate, grass, grassfx, junctions, stubs, roundabouts, closures, police_car,
               stub_closures, stage_boards and network; keep_right and turn_over: countries that drive on the right
               (`docs/britain.md`); race/: what stands beside a race track, a module per item
               (data-agnostic: arrays and geometry in, meshes and files out)
  providers/   one package per source; each declares its licence and attribution
               base, raster (windowed reads and tile cache)
               tas_list/: 2 m DEM, canopy height model, TASVEG, land use, buildings, water, parcels, speed limits (Tasmania)
               nsw/, vic/, qld/: each state's elevation, vegetation, parcels and speed zones, as far as it has them
               wa/: Main Roads WA's open road data: speed limits
               dcceew/: NVIS vegetation; abares/: land use; silo/: climate (national)
               councils/: kerbs, parking and street trees from five city councils
               linz/, nzta/, landcare/: New Zealand's heights, trees, buildings and parcels, speed limits, and land cover
               britain/: Scotland's newer heights and trees, where the National Grid lies, and what has been surveyed
               mapterhorn, pmtiles: many countries' own 1 m heights, from one set of map tiles
               nrcan/: Canada's 1 m, 2 m and 30 m heights
               ahn/: the Netherlands' heights, with the gaps over its water filled in
               ga/: DEM-S and 5 m LiDAR elevation, rivers (national); esa/: WorldCover (national tree cover); meta/: canopy extent mask
               copernicus/: how high snow lies, by place and month (national); 30 m heights of the world
               osm/: graph (routing), index (local SQLite index), roads (index or Overpass), overpass (development),
               features (rivers, landmarks, vineyards and the like)
               venues/: facts about particular race tracks, a module each
               parcels, speed_zones, road_survey: what the states' parcel, speed zone and road survey readers share
  regions/     bounding box → providers and CRS; Tasmania, then the national fallback by MGA zone
               new_zealand: `docs/new-zealand.md`
               mapped: a country on open data that covers more than one; britain, cyprus, switzerland, austria, slovenia,
               norway, belgium, luxembourg, slovakia, germany, france, portugal, denmark,
               sweden, estonia, poland, usa, canada and netherlands fill it in (`docs/britain.md`,
               `docs/cyprus.md`, `docs/alps.md`, `docs/europe.md`, `docs/usa.md`, `docs/canada.md`, `docs/netherlands.md`);
               borders: which country a road is in
  pipeline/    one module per stage, wiring providers to core; STAGE_NAMES
               joins, network, network_track: several roads in one track (`docs/joined-roads.md`)
  cli/         `mapcreator build job.json` and per-stage commands
  service/     the hosted service: web API + job queue (api, db), route previews (routing), settings,
               Turnstile (turnstile), build worker (worker), download storage (storage), map page (static/)
harness/       Windows-only in-game test harness for development
deploy/examples/  generic container definitions with placeholder settings
deploy/graphhopper/  the car router image and its routing profile
scripts/       mirror.py: resumable downloads of the large Tasmanian rasters; mirror_*.py: the other local copies
               route_survey.py: builds random routes across Australia as the site does; check_track.py: looks a
               finished track over for faults the validator passes; add_traffic.py: a trial layout with other cars on
               the road (docs/traffic.md)
```

## Hosted service

```
browser (map, pick start/via/finish) ─▶ web + API + job queue + car router
                                          ▲ worker pulls jobs (outbound HTTPS only)
build worker ── runs the pipeline against local data mirrors (OSM index, DEM) ──▶ object storage ─▶ user download
```

`src/mapcreator/service/`, two entry points:

- **`mapcreator-web`** (`api.py`) serves the map page, the public job API and the worker API from one FastAPI app. The public submits a `Job` and nothing else. In order: a Turnstile check (when configured), a region check, de-duplication (the same road with the same options returns the existing job), then a global queue cap and a per-IP daily limit (a job that failed, whether the build refused the route as drawn or failed on our side, doesn't count towards it). Client addresses are stored only as a keyed hash.
- **The queue** (`db.py`) is one SQLite table in WAL mode. A claim is atomic and hands out a fresh `worker_id` that heartbeat, complete and fail must present. A job whose worker stops heartbeating is requeued, then failed after two attempts.
- **Route previews** (`routing.py`) come from a self-hosted GraphHopper, or for local development from the build's own OSM graph, over the local OSM index when `osm_index` is set and Overpass otherwise. The worker routes again during the build. To keep it on the same road, the page sends points sampled about every kilometre along the current preview as extra waypoints. GraphHopper's car crosses on ferries, which no build does, so a preview over one is asked for again by road, and refused where no road goes round. A preview that drives road twice says where; one through a small roundabout says that its path may bend tighter than a build accepts (`core/roundabouts.py`, `preview_notes`; GraphHopper marks the stretches on a roundabout with its `roundabout` path detail).
- **Joined roads** (`joined.py`): the preview of a road that joins others drawn before it, cut to the junction. The job's own road and those in `Job.joined` are built as one track by `pipeline/network.py` (`docs/joined-roads.md`).
- **Track ids** are `mc_<slug>_<first 8 of the route hash>`. Two people's tracks with the same name can't overwrite each other in a player's AC install, and rebuilding the same road keeps its id, so Content Manager treats the new zip as an update.
- **Retention:** every hour, piggy-backed on traffic, the web app deletes finished jobs and their downloads after `MAPCREATOR_KEEP_DAYS` (30) and blanks client-IP hashes after `MAPCREATOR_IP_HASH_DAYS` (2).
- **Ready-made tracks** (`example_tracks.py`, off unless `MAPCREATOR_EXAMPLE_TRACKS` is true): `tracks.html` offers a few well-known tracks to download. The site builds them through its own queue. When a worker asks for a job and nobody is waiting, it's given the track whose last good build is a week old, one at a time. The page links each track's newest build that succeeded, so a failed one changes nothing there; it's logged as an error and tried again a day later. The list is in the module and each job also in `examples/`, which a test compares.
- **Road of the week** (`road_of_the_week.py`, with the ready-made tracks): a new road at the top of `tracks.html` every Monday, eastern Australia's time, with nobody picking it. Each week takes the next of the roads in `weekly_roads.py`, a list of twisty sealed roads, each checked before it went on. The road is built through the same queue from three days ahead. If the build fails it's tried again a day later, and on the last day two spares from the list are tried too. The page shows the newest week whose road was built, so at worst last week's stays up. The list came from `scripts/find_twisty_roads.py`, which ranks every named public road by how far it turns in its bends (`core/twistiness.py`).
- **The map of twisty roads** (`static/twisty.js`) needs nothing from the server: it reads a file made ahead of time by `scripts/make_twisty_roads.py`, with the same score as the road of the week and a wider net. A road there is sealed, open to the public and joined to the public network, turns 120 degrees or more a kilometre in its bends, and is cut into stretches of up to 20 km. Every one was routed with the build's own router and with GraphHopper before the file went in.
- **Fault reports** (`reports.py`, off unless `MAPCREATOR_REPORTS_TOKEN` is set): on a finished track's page people click a spot on the map and choose what's wrong there from a list. Each is a row in a second table of the job database, which code from before it leaves alone. `/reports.html` lists them for whoever holds the key. They're kept 90 days, longer than the job, so a fault can be found again by building the road at that spot.
- **`mapcreator-worker`** (`worker.py`) polls the API, validates the job again, runs every stage from `cli.main.STAGES` in a fresh temporary folder, uploads the zip through `storage.py` and reports back. Only errors about the road reach the public; anything else is a generic line.
- **Each job is built in a process of its own**, started fresh (`spawn`) for that job. The worker process claims the job, heartbeats and reports, as it always has; the build process runs the stages and the upload, and ends with the job, taking all of the build's memory with it. A long-lived Python process doesn't hand freed memory back to the system, so while builds ran in the worker's own process it grew with every long track. Within a build the runner asks for it back at the end of each stage (`mapcreator.memory`), so the later stages don't work on top of the earlier ones' leavings. Over a pipe, the build process sends the stage it's on (for the heartbeats), its log records (which the worker logs as its own, at their own levels) and a small result: the summary and the uploaded key, or the failure already sorted into road problem or internal error. Before uploading it asks whether the job is still this worker's. A build process that dies without a result (a crash, or the kernel's out-of-memory killer) fails the job as an internal error, and the worker carries on. One that runs past the hour's limit is killed, with anything it started, and nothing is reported, so the job goes stale and is requeued; only if it won't die does the worker exit for the container to restart it. A build process whose worker dies ends itself.
- **Downloads** are zip attachments with a quoted `<track_id>.zip` filename and support Range requests, so Content Manager can install them from an `acmanager://install?url=…` link on the job page. In production they live in an S3-compatible bucket (Cloudflare R2) behind a public custom domain. The worker uploads with a bucket-scoped key (`MAPCREATOR_STORAGE=s3`); the web app holds no key (`public`) and only builds links, and the bucket's lifecycle rule expires old tracks. They're uploaded with the same headers, so the bucket serves exactly what Content Manager needs; locally the web app serves a folder.

Security:

- The worker pulls jobs and pushes results. Nothing calls into the worker.
- The worker API needs a bearer token, checked before routing; without a token configured it doesn't exist (404).
- The map page runs under a content security policy with no inline script or style, loads MapLibre and the names its search box looks through from the app itself, and names the map tile hosts it may fetch from.
- The worker runs in a hardened container: read-only root, no capabilities, non-root user, resource limits.
- The worker's only network path is an egress allowlist proxy that refuses private address ranges. A source whose site isn't on the list is asked once, not again and again (`providers/refused.py`), and the build goes on without it. See `deploy/examples/`.
