# Data flows

What moves between the parts of mapcreator, who holds which credential, what is stored and for how long, and where the trust boundaries are. `architecture.md` describes the parts; `deploy.md` says how to set them up.

## The parts

```
                      ┌──────────────── public internet ─────────────────┐
 browser ─────────────┤ map tiles (OpenFreeMap, theLIST topographic)      │
   │  │               │ Turnstile widget (Cloudflare)                     │
   │  └── download ──▶│ object storage, public custom domain (zip files)  │◀── PUT zip ──┐
   │                  └───────────────────────────────────────────────────┘              │
   ▼ HTTPS (reverse proxy / CDN)                                                         │
 web app (mapcreator-web) ── internal network ──▶ car router (GraphHopper)               │
   │  ▲  └─ HTTPS ──▶ Turnstile siteverify                                               │
   │  │                                                                                  │
   │  └──── /api/worker/* (bearer token, outbound from the worker) ────┐                 │
   ▼                                                                   │                 │
 job database (SQLite)                                build worker (mapcreator-worker) ──┘
                                                         │ via egress allowlist proxy only
                                                         ├─▶ elevation and land-cover hosts (when not mirrored)
                                                         └─ reads local mirrors: OSM index, DEM, canopy (read-only)
```

Two machines, in production:

- **The web host** runs the web app and the router. It is the only part the public reaches.
- **The worker host** runs the build worker and holds the data mirrors. Nothing connects to it: the worker only makes outbound HTTPS requests, through an egress proxy that allows a short list of hosts and refuses private address ranges.

## Network flows

| # | From → to | What | Credential | Started by |
|---|---|---|---|---|
| 1 | browser → web app | the map page, `/api/config`, `/api/status`, route previews, job submission, job status polls | none; a Turnstile token on submission | browser |
| 2 | browser → OpenFreeMap | basemap style, vector tiles, glyphs, sprites | none | browser |
| 3 | browser → theLIST | topographic raster tiles, only when the user ticks the layer | none | browser |
| 4 | browser → Cloudflare | the Turnstile widget | the public site key | browser |
| 5 | web app → Cloudflare siteverify | checks the Turnstile token of each submission | Turnstile secret | web app |
| 6 | web app → router | route previews (`POST /route`) on a private network with no other route out | none (network isolation) | web app |
| 7 | worker → web app `/api/worker/*` | claim a job, heartbeat with the current stage, report done or failed | worker bearer token, plus the per-claim `worker_id` | worker |
| 8 | worker → object storage | upload the finished zip | storage key scoped to one bucket | worker |
| 9 | worker → data hosts | DEM tiles outside Tasmania (GA DEM-S on DEA), ESA WorldCover tiles and Meta/WRI canopy tiles where there's no canopy model, theLIST building footprints and, along kerbed town stretches only, its cadastral parcels (the same host), TasNetworks transmission lines and towers and TASVEG communities, the Tasmanian DEM if it isn't mirrored | none | worker |
| 10 | browser or Content Manager → object storage | download the zip (`acmanager://install?url=…` or a plain link) | none; the URL is public | user |

The web app never connects to the worker, and holds no storage key. Its own outbound traffic is flow 5 only (and flow 6 inside its private network). The worker's job never contains a URL or a path, so flows 8 and 9 go only where the worker's own configuration says.

Operator flows, outside any job: downloading the OSM extract and building the index (`Dockerfile.index`), mirroring the DEM and canopy (`scripts/mirror.py`), ABARES' land use (`scripts/mirror_clum.py`: one 158 MB zip from `www.agriculture.gov.au`, once, into a COG; NVIS 7.0 and NSW's SVTM are one-off conversions the same way), Victoria's EVCs (`scripts/mirror_evc.py`: the open WFS at `opendata.maps.vic.gov.au`, paged 5,000 polygons a request, once, burnt into a 10 m COG) and the councils' kerb lines and the City of Hobart's street trees (`scripts/mirror_kerb_lines.py`: the City of Hobart's Road Formation and TreesWithAssetID from ArcGIS Online, `services1.arcgis.com`, and Glenorchy's kerbs from `maps.gcc.tas.gov.au`, into one SQLite file, monthly), importing the router graph from the same extract. The worker reads the kerb lines' mirror (street trees included) and never asks either council's server: ArcGIS Online's host serves every one of its customers, so it stays off the worker's allowlist.

## A job, end to end

1. **Pick a road.** The page sends the points to `POST /api/route-preview` (limit: `MAPCREATOR_PREVIEWS_PER_IP_PER_MINUTE`, default 30). The router returns the route and its length; the page refuses to submit routes over the job's length limit (64 km: Targa Tasmania's longest stage, Mt Arrowsmith at 53 km, plus a fifth), and routes that go back the way they came (`turns_back`: road driven twice, a single node turning more than 150 degrees, or a U-turn: corners within 12 m of each other that add up to more than 150 degrees, leaving the road and coming back onto it, as where a point on the far side of a divided road sends the route through a gap in the median. Road names come from OSM, or GraphHopper's `street_name` detail. A hairpin on one road and the stretches on a roundabout are left to validation, which can build them on request; or a run back alongside itself: another part of the route within 5 m, at least 30 m further along, for 10 m or more, as when it goes round a roundabout and back up the other carriageway). It notes any tunnel the route goes through (OSM's `tunnel` tag, or GraphHopper's `road_environment` detail): tunnels aren't covered yet, so the note says it's built as an open cutting, without stopping the build. It notes each stretch on a track or a forestry, permit or farm road (OSM's tags, or GraphHopper's `road_class` and `road_access` details), and that gates and fords aren't drawn (`tracks`). GraphHopper's answer must have put each point within 150 m of where it was placed, as a build does, or the preview is refused with that distance. It marks where the route turns back, moves the map there, and gives the build's own message, which the route stage raises as a user-facing `RouteTurnsBack` for any job that reaches it. Where the route turns back at one of the person's points (within 20 m of where the router put it), the message names the point and its road, and says when it's a side road or track: the route leaves a road for it and comes straight back onto the same one ("Point 5 is in a side road or track (Example Street), so the route drives 65 m in and back out"). A preview that fails (a router error, a timeout, an answer it can't read) is logged as a WARNING with the reason, the time taken, the number of points and their point-to-point distance, never the points themselves; one that works isn't logged.
2. **Submit.** `POST /api/jobs` with the job (waypoints, width option, layouts, track name) and a Turnstile token. The web app, in order:
   - verifies the Turnstile token (when configured);
   - checks every point is in one supported region;
   - looks for the same road with the same options (the route hash): a job in progress, or one finished by the same version of the track-making code (`buildinfo.version()`, recorded in each build's summary), is handed back instead of building it again. A track built by older code is built again as a new job, so fixes reach the next person who asks;
   - refuses when the queue holds `MAPCREATOR_MAX_QUEUED_JOBS` (50) or this client has submitted `MAPCREATOR_JOBS_PER_IP_PER_DAY` (10) today;
   - names the track `mc_<slug>_<first 8 of the route hash>` and stores the job as `queued`. The hash covers the road and its options, not the length limit, so raising the limit kept every track's id.
   The page then polls `GET /api/jobs/<id>` every 5 seconds. The id is in the page's address (`#job=<id>`), so the link can be bookmarked.
3. **Claim.** The worker asks `POST /api/worker/claim` every 15 seconds when idle. The oldest queued job becomes `running`, with a fresh random `worker_id` that every later call must present. Any worker request also records when a worker was last heard from; the page says the builder is offline after 2 minutes of silence.
4. **Build.** The worker validates the job again, then runs the stages in a new temporary folder. It heartbeats every 30 seconds and at the start of each stage, so the page can say "step 4 of 7". A job whose heartbeats stop for `MAPCREATOR_STALE_MINUTES` goes back in the queue, and is failed after two attempts.
5. **Upload and report.** The zip goes to object storage under `<job id>/<track id>.zip`, with the `Content-Type` and quoted `Content-Disposition` Content Manager expects. Then `complete` records the key and a small summary. On failure, only messages about the road itself (no road near a point, no connection, a bend too tight to drive) reach the page; anything else is a generic line, and the traceback stays in the worker's log.
   - A too-tight bend also goes back as `code: tight_bend` with its radius, its distance along the road and its place. The job page marks it on the map.
   - Down to a 2.5 m radius, the job status also carries `can_override` and a `retry_job`: the same road with `allow_tight_bends`. **Generate anyway** submits it as a new job, with its own track id, a fresh Turnstile token and the usual limits.
   - A track built that way says so in its description and on the job page.
6. **Download.** The job page shows a Content Manager install link and a plain download link, both to the public storage URL with the build time as `?v=` (storage ignores it). A track rebuilt in place gets a new link, so a CDN's cached copy of the old zip is never handed out for it.
7. **Expire.** Hourly, on the next request, the web app deletes jobs finished more than `MAPCREATOR_KEEP_DAYS` (30) ago and blanks client-address hashes older than `MAPCREATOR_IP_HASH_DAYS` (2). The bucket's lifecycle rule deletes the zips a few days later. (With `MAPCREATOR_STORAGE=s3` on the web side, the web app deletes them itself.)

## Inside a build

Each stage reads the folders before it and writes its own, so any stage can be rerun alone (`mapcreator <stage> job.json`).

| Stage | Folder | Reads | Writes |
|---|---|---|---|
| route | `01_route` | job waypoints; OSM roads from the local index (Overpass in development), and the tracks graded 1 to 3 or not graded, which a route takes only where a point is on one (`index.tracks`: layout 5, whose tracks keep their grade; a layout 4 index's tracks are refused by name) | `route.npz` (centreline in the region's metric CRS, and which run of OSM ways each segment is on), `runs.json` (each run's ways and tags, a track's grade and the access keys among them, and whether it's one carriageway of a divided road, `divided`), `route.geojson`, `osm_selection.json` (how the roads were selected: the index's extract and OSM timestamp, or the Overpass filter), `junctions.json` (the side roads that meet the route, each followed out 100 m, and one under 25° out 150 m as well, and the roundabouts it passes, each ring in the order it's driven with its exits; not written for a job with `"junctions": "none"`), `ramps.json` (the ramps meeting it under 15°, each followed out 300 m; nor this), `crossings.json` (the roads crossing over or under the route without meeting it, which is on top, and each one's line followed past its way's ends; written for every job), `crossing_lines.json` (the railways and paths crossing it, each bridge over it whole with its approaches and the roads it passes over; from the index's layout 3 or Overpass), `driveways.json` (the driveways, other service roads, tracks and private roads leaving it, each followed out 30 m, only so their mouths are kept clear; from the index's layout 4 or Overpass, found on a network of their own, with only the tags layout 4 kept (`index.DRIVEWAY_TAGS`); a track the route drives is part of the route instead; not written for a job with `"junctions": "none"`), `signals.json` (the traffic signal sites along it, from the tagged nodes on the roads: OSM's `highway=traffic_signals` and the crossings at them, which the index keeps since layout 4 (`index.road_nodes`), or the roads query's own nodes from Overpass; each site's legs, which may be driven in along and how many lanes; nor this), `signs.json` (the regulatory signs and zebra crossings along it: GIVE WAY and STOP where OSM tags them, ONE WAY and NO ENTRY from `oneway`, pedestrian crossings tagged zebra or marked, each with which traffic it's for; nor this) |
| profile | `02_profile` | the route and its tags (the road's mapped width sets the road strip's); the roads crossing over or under it (`crossings.json`); the region's DEM, 800 m either side of the road; in Tasmania, theLIST's LiDAR index (where the DEM is LiDAR, and which surveys lie over each crossing), and with `tas_lidar_projects` set, the newer LiDAR project DEMs in that folder where they're more accurate (`providers/tas_list/elevation.py`; off in production) | `centreline.npz` (smoothed 3D centreline, grades, and which stations have fine elevation; corners at junctions rounded to 8 m first; where the mapped line runs up a cutting beside the road on LiDAR ground, the road strip's heights; which stations are on the route's own bridges and tunnels, and the humps bridged under a road crossing over), `dem_age.json` (the bridges over or under the route that the DEM doesn't hold, and their warnings; `docs/ac-format.md`), `dem_sources.json` and `attributions.json` where the DEM picks its source per place (the ranking, which source each stretch took, the seams, and the projects to credit), profile plot when matplotlib is installed |
| section | `03_section` | the centreline (crown only on its bridges, tunnels and bridged humps); OSM surface, width, lanes, `narrow`, `lane_markings`, `maxspeed` and `sidewalk*`; the DEM across the road; the side-road junctions (`junctions.json`) and the DEM along them; for the town-road rule, the region's building footprints (theLIST's in Tasmania, the scenery stage's own box, so its read is a cache hit), and along the kerbed stretches theLIST's cadastral parcels; round the town-speed stretches, the councils' kerb lines from their mirror where one is configured (`core.kerbs`, `providers/councils/kerb_lines.py`) | `section.npz` (half-widths, camber, crown, and each station's surface and look: sealed or unsealed, one lane or two; on kerbed town stretches the kerbs and footpaths, and the road kerb to kerb); `kerbs.json` and `attributions.json` (the kerbed stretches and the sources they used, `core.kerbs`); `stubs.json` (each side road's stub: its centreline every metre with heights and width, its flares, its mouth on the road); `roundabouts.json` (each roundabout the route drives: the rest of its ring every metre with heights and width, its two ends where it meets the road, its island, and its exits' stubs); `crossing_roads.json` (from `crossings.json` and the profile stage's `dem_age.json`: each road crossing the route to draw, its line every 2 m with heights and width, each bridge over the route with its abutments and piers, and why any isn't drawn); `ramps.json` (each ramp meeting the route under 15° (`01_route/ramps.json`): its taper, gore and its paint, nose island and 60 m stub; and the same for each shallow fork, a side road under 15° or too skewed for a stub's flare, marked `fork`, its stub to 100 m in from the road's edge) |
| mesh | `04_mesh` | centreline (its bridges get a kerb strip and parapets, and an open deck with abutments and piers over a gap; guard rails run up to them; its untagged fills get 1:2 batters), section, DEM; the side roads' stubs (`stubs.json`), drawn as road and joined to it, and their mouths (`junctions.json`), where no guard rail or furniture stands, and the same in the driveways' mouths (`driveways.json`); the roundabouts (`roundabouts.json`), each ring, island and exit drawn, and nothing standing on the island side between its ends; WorldCover's permanent water; in Tasmania, TASVEG communities within 710 m (the terrain's edge); elsewhere, with the NVIS mirror, the ground classes from NVIS's subgroups (the corridor, and within 25 km for the look), CLUM's land use from its mirror, WorldCover's classes and the DEM's heights (`core/landcover.py`); the railways and paths crossing the route (`crossing_lines.json`) | road, verge, terrain (700 m either side, split into ground classes where there's a vegetation map) and wall meshes, water surfaces (`water.json`: bodies, levels, LAKE or SEA), AC dummies; roadside furniture (guide posts, CAMs, speed signs) and its texture atlas; the traffic signals (corner posts, mast arms, vehicle faces whose amber flashes, pedestrian lanterns and buttons) at the sites in `01_route/signals.json`, and street-name blades at every junction of two named roads, with their atlas (`signals.json`: each site's and named junction's posts as drawn); the regulatory signs in `01_route/signs.json` on the verge or beside the side roads with stubs, on the signal and blade posts where they'd stand beside one, and the zebras' stripes on the road's surface, with their atlas (`signs.json`: each sign's post and each zebra as drawn, or why not); each stub's closure (tape, boards or bales, signs), a roundabout's exits' among them, and police cars at some major closures, in the track's jurisdiction's livery, with their atlases (`closures.json`: one record per closure); the stubs and roundabouts as built (`stubs.json`, `roundabouts.json`: the plan less any that failed the checks on the built meshes); the route's own bridges as built (`bridges.json`: each one's look, open span, piers, parapets' faces and deck); the roads crossing the route and the bridges over it, the ground under each bridge held below it (`crossing_roads.json`: the plan, with each road's pieces as drawn); footbridges and rail bridges over the route and paths and railways under its bridges, each drawn or left out and why (`rail_and_paths.json`); each ground class's share (`grass.json`; on the mainland also the look, the arid share, the cut batters' area, and any source that was missing) and the map's credit (`attributions.json`: TASVEG, or NVIS, CLUM and WorldCover's land cover) |
| scenery | `04b_scenery` | centreline, section; the side roads (`junctions.json`) and their stubs (`stubs.json`), kept clear of trees, buildings and power-line supports for their first 100 m, and the driveways (`driveways.json`), kept clear of trees only for their first 30 m, as the roundabouts' rings, exits and small islands are (`roundabouts.json`), and the roads crossing the route and the ground under the bridges over it (`crossing_roads.json`); within 600 m of the road: canopy model, or WorldCover masked by Meta/WRI canopy, vegetation communities (TASVEG in Tasmania) and building footprints; beside the City of Hobart's own kerbs, its street trees and kerb lines from the kerb lines' mirror where one is configured (`core.street_trees`); within 695 m: power lines (TasNetworks in Tasmania, the OSM index elsewhere) | extruded buildings; towers or poles and wires (`power.geojson` for OSM lines); 3D tree models and every tree's placement for Tree FX (`treefx/`), by vegetation family where there's a map (`vegetation.json`: trees by family and by community code); the council's street trees in the nature strips and footpaths in place of the generic trees there (the summary's `street_trees`); invisible colliders for the trunks near the road |
| track | `05_track` | everything above (the timing gates move clear of side roads' mouths, their stubs' flares included) | the KN5 model, `fast_lane.ai` per layout, ini files, `ui_track.json`, preview images, `ATTRIBUTION.txt`, `centreline.geojson` (ODbL; with the side roads' stubs as features of their own), `power.geojson` (ODbL, when OSM power lines were used), `extension/` (CSP config, `trees/` with the Tree FX list and models, `grass_fx/mapcreator.dds` with ground classes: the atlas of the track's look, Tasmanian, temperate or arid), the zip |
| validate | `06_validate` | the track folder; the side roads, to check nothing stands on them, and their stubs, to check they're drawn and joined with no gap and no ground over them; the roads crossing the route, checked as stubs are, and the bridges over it, for their clearance | `report.json`: static checks. A build failure fails the job with the generic message. A bend under 5 m radius is a route failure: the page is told where it is and may offer to build it anyway |

The distances beside the road are one set (`core.reach`): scenery (trees and buildings) 600 m, terrain 100 m further, power lines to the terrain's edge less 5 m, the DEM read 100 m beyond the terrain. TASVEG is read twice, each cached: by the scenery stage to 610 m for the trees, and by the mesh stage to 710 m for the ground's classes. The two stages run side by side, so a road's first build fetches both. The data a job fetches grows with the scenery reach: since it went from 250 m to 600 m, building footprints and land-cover or canopy tiles come from a corridor 2.4 times as wide (Grasstree Hill places 718 buildings instead of 253). The power lines and the DEM read are unchanged.

The region (`regions/`) decides the CRS and the providers. Tasmania uses theLIST's 2 m DEM, canopy model, building footprints and TasNetworks' transmission lines in MGA zone 55. Elsewhere in Australia the national fallback uses GA's DEM-S, WorldCover trees, and OSM buildings and power lines, in the MGA zone of the route's mean longitude. The work CRSs are GDA94 MGA zones, to match the elevation and building data; longitudes and latitudes from OSM and the map page (WGS84, within decimetres of GDA2020) go through the GDA2020-to-GDA94 transformation (`providers.base.LONLAT_CRS`), not a null shift, which would leave the road about 1.5 m off the DEM.

## What is stored, where, for how long

| Where | What | How long |
|---|---|---|
| web app, job database | each job: its JSON (coordinates, options, track name), status, timestamps, attempts, current stage, result key and summary or error, and a keyed hash of the client's address (never the address) | 30 days after the job finishes; the address hash is blanked after 2 days |
| web app, memory | per-address preview counts | one minute |
| web app, logs | job ids and state changes. No access log by default (`--access-log` turns one on) | the container's log rotation |
| object storage | `<job id>/<track id>.zip` | until the bucket's lifecycle rule (or the web app's retention) deletes it |
| worker, temporary folder | the work folders of the job being built | deleted when the job ends, success or not |
| worker, cache (`MAPCREATOR_CACHE_DIR`) | downloaded DEM and land-cover tiles, compressed textures, Overpass answers in development | until cleared; holds open data only |
| worker, logs | stage timings and tracebacks | the container's log rotation |
| worker host, mirrors | OSM index, DEM, canopy model, NVIS, SVTM, CLUM, Victoria's EVCs, the councils' kerb lines | replaced by the operator (refresh monthly) |

No account, email address or name is collected. The track name the user types becomes part of the track id and the AC folder name.

## Trust boundaries

- **Browser → web app.** Everything from the browser is validated with pydantic: coordinates, enums, booleans and a short track name, with body size limits. No URL, path or free text reaches a shell or a file parser. Client addresses come from the socket, or from one configured header when the socket is a configured trusted proxy.
- **Web app → worker.** A job handed to the worker is validated again as a `Job`, so a compromised web app can only ask for a stretch of road. The worker can't be reached at all; it reaches the web app.
- **Worker → web app.** The worker API needs the bearer token, and each call about a job needs that claim's `worker_id`, so a worker that lost its job can't overwrite the new attempt's result. Results are size-limited and storage keys are checked against a strict pattern.
- **If the web host is compromised,** the attacker gets the worker token, the IP salt and the Turnstile secret. They can feed workers jobs (only roads, as above) and read or fake job results. They can't write to object storage, because the web app holds no storage key, so they can't replace a download.
- **If the worker is compromised,** the attacker gets the worker token and the bucket key: they can replace downloads. The container runs read-only, without capabilities, as a non-root user, and its only way out is the egress allowlist, which refuses private ranges, so it can't reach the rest of the worker host's network.

## Configuration

Service settings (`service/settings.py`), all from the environment:

| Variable | Web | Worker | Notes |
|---|---|---|---|
| `MAPCREATOR_WORKER_TOKEN` | yes | yes | the same on both sides, 32+ characters; without it the worker API doesn't exist |
| `MAPCREATOR_IP_SALT` | yes | | keys the client-address hash |
| `MAPCREATOR_TURNSTILE_SITE_KEY`, `MAPCREATOR_TURNSTILE_SECRET` | yes | | both or neither |
| `MAPCREATOR_DB` | yes | | SQLite job database |
| `MAPCREATOR_PUBLIC_URL` | yes | | makes download links absolute when downloads are served by the web app |
| `MAPCREATOR_ROUTER`, `MAPCREATOR_GRAPHHOPPER_URL` | yes | | `graphhopper` in production; the dev router reads the OSM index or Overpass |
| `MAPCREATOR_TRUSTED_PROXIES`, `MAPCREATOR_CLIENT_IP_HEADER` | yes | | the proxy's address as the app sees it, and the header it overwrites |
| `MAPCREATOR_JOBS_PER_IP_PER_DAY`, `MAPCREATOR_MAX_QUEUED_JOBS`, `MAPCREATOR_PREVIEWS_PER_IP_PER_MINUTE` | yes | | 10, 50, 30 |
| `MAPCREATOR_STALE_MINUTES`, `MAPCREATOR_KEEP_DAYS`, `MAPCREATOR_IP_HASH_DAYS` | yes | | requeue silent jobs; retention |
| `MAPCREATOR_STORAGE` | `public` (or `local`, `s3`) | `s3` (or `local`) | where zips go, and whether this side holds a key |
| `MAPCREATOR_DOWNLOAD_BASE` | yes | yes | the public URL (or, for `local`, path) downloads are served from |
| `MAPCREATOR_S3_ENDPOINT`, `MAPCREATOR_S3_BUCKET`, `MAPCREATOR_S3_REGION`, `MAPCREATOR_S3_ACCESS_KEY_ID`, `MAPCREATOR_S3_SECRET_ACCESS_KEY` | only with `s3` | yes | the key scoped to the one bucket |
| `MAPCREATOR_STORAGE_DIR` | only with `local` | only with `local` | |
| `MAPCREATOR_API_BASE` | | yes | the web app's base URL (or `--api`) |

Pipeline settings (`config.py`), from the environment or `config.local.toml`:

| Variable | Notes |
|---|---|
| `MAPCREATOR_OSM_INDEX` | the local OSM index; without it, roads come from Overpass (development only) and the national fallback has no buildings |
| `MAPCREATOR_TAS_DEM` | the Tasmanian 2 m DEM: a local mirror path, or the cloud-optimised GeoTIFF's URL |
| `MAPCREATOR_TAS_CHM` | the Tasmanian canopy height model; without it, trees come from WorldCover |
| `MAPCREATOR_NVIS`, `MAPCREATOR_SVTM` | NVIS 7.0's and NSW's vegetation mirrors: outside Tasmania they type the made-up trees and give the ground classes for the grass (the SVTM in NSW, NVIS elsewhere); without NVIS the terrain is one material |
| `MAPCREATOR_EVC` | Victoria's EVC mirror (`scripts/mirror_evc.py`): with NVIS, the ground classes in Victoria, alpine and heath among them; without it NVIS gives them there, with a warning |
| `MAPCREATOR_CLUM` | ABARES' land use mirror (`scripts/mirror_clum.py`): with NVIS, cropping, pasture and towns in the mainland's ground classes; without it they come from NVIS and WorldCover alone, with a warning |
| `MAPCREATOR_META_CANOPY` | `0` turns off the Meta/WRI canopy mask on WorldCover trees (on by default) |
| `MAPCREATOR_CACHE_DIR`, `MAPCREATOR_WORK_DIR` | tile cache, and where the CLI writes work folders (the worker uses a temporary folder per job) |
| `MAPCREATOR_OVERPASS_URL`, `MAPCREATOR_USER_AGENT` | development only |
| `MAPCREATOR_SOURCE_URL` | where the code that builds the tracks is published; `ATTRIBUTION.txt` names it for how the OSM data was selected (ODbL 4.6). Empty (the default) leaves the address out |
