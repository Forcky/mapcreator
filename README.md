# mapcreator

[![tests](https://github.com/Forcky/mapcreator/actions/workflows/tests.yml/badge.svg)](https://github.com/Forcky/mapcreator/actions/workflows/tests.yml)

Generate drivable [Assetto Corsa](https://www.assettocorsa.it/) tracks from real roads, using only open data that may legally be redistributed.

**Status:** an early-stage personal project, maintained in spare time. The pipeline builds installable tracks, and they've been driven in game end to end, with AI opponents. Expect rough edges, and changes without notice; [docs/known-issues.md](docs/known-issues.md) lists the ones we know. On some roads an AI car or two still leaves the road in a race, mostly when following another closely.

**Requirements:** the tracks need Assetto Corsa on PC with [Custom Shaders Patch](https://acstuff.club/patch/) (CSP), which draws their trees, grass, water and night lighting. They aren't built to work without it (see "Without CSP" in `docs/known-issues.md`). Tested with CSP 0.2.11.

**Hosted service:** running at [mapcreator.com.au](https://mapcreator.com.au). It can also offer a few ready-made tracks, rebuilt weekly (`src/mapcreator/service/example_tracks.py`). The map page, job queue and build worker are in `src/mapcreator/service/`; [docs/deploy.md](docs/deploy.md) says how to run your own. New to track mods? Start with the [help pages](https://mapcreator.com.au/help/).

Want to help? See [CONTRIBUTING.md](CONTRIBUTING.md). Developing on a machine with Assetto Corsa: start with [docs/dev-handover.md](docs/dev-handover.md).

## What it builds

Three kinds of track, from points on a map. A search box finds a road, suburb or town by name, and a link sends the points to someone else:

- **A road with two ends**, sealed or gravel, from 130 m to 64 km on the hosted service, in either direction or both. It takes up to 24 cars where there's room for them behind the start, against the computer or [online](docs/online.md). Rally stage boards stand at the start and finish, and side roads are closed off with barriers, tape and the odd police car. Replays have trackside cameras. Made-up spectators are optional.
- **A circuit on public roads**, with a start/finish line and counted laps.
- **A real race track.** Choose one by name on the map page, or put a circuit's points on any raceway in OpenStreetMap. It gets a pit lane and pit boxes, a painted grid for up to 26 cars, start lights, ripple strips, gravel traps, barriers, flag marshals, a paddock and its other layouts, each where the data or a published rule supports it. Facts have been gathered for Baskerville and Symmons Plains (Tas), Mount Panorama, Sydney Motorsport Park and the old Wakefield Park (NSW), Phillip Island, Sandown and Winton (Vic), Queensland Raceway and Morgan Park (Qld), The Bend, Mallala, Adelaide International and McNamara Park (SA), Wanneroo and Collie (WA), Lakeside (Qld), Hidden Valley (NT), Calder Park and Broadford (Vic), and the street circuits at Albert Park, Adelaide and Townsville. So have those for Circuit Italia, Luddenham and Pheasant Wood (NSW), Norwell (Qld), Bryant Park and the Thunderdome's banked oval (Vic), Raleigh (NSW), the street circuits of Surfers Paradise and Canberra, the old laps of Longford (Tas), Lobethal, Nuriootpa, Port Wakefield, Victor Harbor and Woodside (SA), Gnoo Blas (NSW), Middle Ridge and Southport (Qld) and Applecross (WA), The Bend's other circuits and its drift stadium, the two circuits planned for Adelaide from 2027, eight hillclimbs, Rob Roy, Collingrove and Mount Tarrengower among them, and 32 kart tracks in every state; these haven't been driven in the game yet. Mallala, Collie and McNamara Park have no pit lane yet. See [docs/race-tracks.md](docs/race-tracks.md).

What stands on and beside the road:

- **The road:** width, lanes and surface from OpenStreetMap, on real elevation, with camber. Unsealed roads have less grip. In the shade of wet forest the road is damp and a little slippery. Such a track also comes with a dry version of each layout, for a hot day.
- **Junctions:** side roads, roundabouts with splitter islands, slip lanes and forks; traffic lights, street names, lane arrows, school zones, and the signs that are mapped.
- **Bridges and tunnels:** open decks with piers, stone arches on old masonry bridges, footbridges, fords, and the roads and railways that cross over or under.
- **Town streets:** kerbs, footpaths, driveways, letterboxes, parking bays, bus stops, benches, post boxes, street lights, and, if you ask for them, the speed humps and raised crossings on the map. A street tree is drawn as its species where a council or the map names it: palms, Norfolk Island pines, planes, jacarandas.
- **Country roads:** guard rails, guide posts, speed signs, town names, distance signs, paddock fences, gates, cattle grids and floodway signs; vineyards, orchards and crops in rows.
- **Trees and ground:** trees typed from vegetation maps, street trees, windbreaks and avenues where the map has them, tree ferns, heath and gorse, and grass to match. Deciduous trees turn in autumn, and snow lies on the high country in winter, by the date set in the game. Dry inland farmland and the tropical savanna have looks of their own.
- **Further off:** side streets and driveways, footpaths and bike paths, fences, hedges and noise walls, buildings with roofs and solar panels, petrol stations, car parks with parked cars, sports ovals and courts, beaches, rivers, lakes and the sea, power lines, railway lines and level crossings, the overhead wires over trams and electric trains, silos, towers, lighthouses and wind turbines.

An optional app for the game, [MapCreator Roads](app/MapCreatorRoads), shows the road's name, speed limit and distance left as you drive, and warns of fixed speed cameras.

Where no data says exactly where something stands (farm fences, the fences, driveways and letterboxes of houses, street lights, solar panels, bushes, crop rows, the patches and cracks on a sealed road and the like), it's placed by a rule, and the track's `ATTRIBUTION.txt` says it's an estimate.

## Coverage

Any road in Australia can be built. How close it comes to the real thing depends on the open data there.

| | Tasmania | Rest of Australia |
|---|---|---|
| Elevation | The State's 2 m model, LiDAR where it's been flown | Geoscience Australia's 5 m LiDAR where it covers the road; else New South Wales' 5 m or Victoria's 10 m model, or 30 m |
| Trees | Each crown at its measured height, typed by TASVEG | In Melbourne, the Dandenongs and four Victorian towns, the state's own map of each tree and its height. Elsewhere ESA WorldCover, checked against Meta and WRI's canopy map. Typed by the NSW and Queensland vegetation maps, or NVIS |
| Ground | TASVEG and the State's land use map | Victoria's, NSW's and Queensland's vegetation maps, or NVIS, with ABARES land use |
| Buildings and power lines | theLIST and TasNetworks, with OpenStreetMap's building heights | OpenStreetMap; in Queensland, the State's measured building outlines and roof heights as well; elsewhere, Microsoft's building outlines where OpenStreetMap has none, if mirrored |
| Water | theLIST's rivers and lakes | OpenStreetMap, with Geoscience Australia's year-round rivers |
| Guard rails, lane widths and sealed shoulders | The ground's slope; OpenStreetMap and the road's class; no shoulders | On Victoria's arterial roads, the State's road survey; on Western Australia's State roads, Main Roads' lane widths, shoulders and kerbs; in the ACT, guard rails where the ACT Government maps them; elsewhere the ground's slope, OpenStreetMap and the road's class, and no shoulders |
| Footpath widths and fences | Land parcels | Land parcels in Victoria, Queensland and New South Wales; standard widths and no fences elsewhere |
| Gates, cattle grids and fords | OpenStreetMap | NSW's own records and, but for fords, Victoria's where they hold more, else OpenStreetMap |
| Speed signs | The State's speed limits on State roads, else OpenStreetMap | Victoria's and NSW's posted zones, else OpenStreetMap |
| Council street detail | Hobart (kerbs, footpaths, parking, street trees), Launceston (kerbs, parking, street lights, retaining walls) and Glenorchy (kerbs) | Brisbane (parking lines), Melbourne (parking bays, street trees), Sydney (accessible bays, street trees), Waverley, which has Bondi (kerbs, parking), Gold Coast (kerbs, street trees, retaining walls), Moreton Bay (street lights, footpaths), the City of Perth (kerbs, parking, street trees, street lights), Geelong, the Latrobe Valley and Wodonga (street trees), Adelaide (kerbs, street trees), Port Adelaide Enfield (kerbs), Burnside and Prospect (street trees), Sunshine Coast, Logan, Rockhampton and Palmerston (street widths) |

Several of these are read from local copies that you make once with the scripts in `scripts/`. Without one, the build uses the next best source and says so in its log. [docs/deploy.md](docs/deploy.md) and [docs/data-sources.md](docs/data-sources.md) have the details.

## Quick start: build a track on the command line

You need Python 3.12. No GPU, game or account is needed to build.

```sh
python -m venv .venv
. .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install -e .
mapcreator build examples/grasstree_hill.json
```

This builds Grasstree Hill Road in Tasmania (12.8 km, both directions). The first build downloads the road from the public Overpass server and the elevation and scenery data around it; later builds reuse the downloads in `cache/`. The track is written to `out/grasstree_hill/05_track/`: a `grasstree_hill/` folder and `grasstree_hill.zip`. Install it by unzipping it into `assettocorsa/content/tracks`, or by dragging the zip onto Content Manager.

To build another road, copy a job from `examples/` and change its `track_id` and `waypoints` (longitude and latitude, in driving order). For a circuit with counted laps, put the waypoints round a loop, end with the first one again and add `"circuit": true`. For made-up spectators beside a road with two ends, or a crowd at a race track, add `"spectators": true`. For fewer trees away from the road, for a lower end PC or VR, add `"lighter_trees": true`. `mapcreator <stage> job.json` reruns one stage (`route`, `profile`, `section`, `mesh`, `scenery`, `track`, `validate`). For more than light use, read OSM from a local index rather than public Overpass (below).

## How it works

1. Pick a stretch of road.
2. The pipeline snaps it to OpenStreetMap and drapes it over a LiDAR-derived terrain model.
3. It generates the road, verges, terrain, scenery, timing gates and an AI line, then checks the finished track.
4. It writes a ready-to-install track: a KN5 model plus the `data/`, `ai/` and `ui/` folders.

Each stage writes its output to disk and can be rerun on its own. See [docs/architecture.md](docs/architecture.md) for the parts, [docs/data-flows.md](docs/data-flows.md) for what moves between them and what is kept, [docs/deploy.md](docs/deploy.md) for running the hosted service, and [docs/known-issues.md](docs/known-issues.md) for what's known not to work yet.

## Data principles

- Only sources whose licences allow building and redistributing derived tracks: OpenStreetMap (ODbL), Creative Commons BY government data, CC0 textures. See [docs/data-sources.md](docs/data-sources.md).
- No Google, Esri, Bing or Mapbox content. Their terms forbid this use whether or not anyone pays. The one exception is Microsoft's building outlines, which Microsoft itself gives away under the ODbL (`providers/overture/buildings.py`).
- Every track carries an `ATTRIBUTION.txt` and a `centreline.geojson` (ODbL) for the road data it was built from, and a `combined_data.geojson` (ODbL) where it mixes OpenStreetMap's data with other sources'.

## Running the hosted service locally

The service is a web app (map page, job API and queue) and a build worker that pulls jobs from it. To try both on one machine:

```sh
python -m venv .venv
. .venv/bin/activate                               # Windows: .venv\Scripts\activate
pip install -e ".[service,dev]"
export MAPCREATOR_WORKER_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"

mapcreator-web                                      # http://127.0.0.1:8000
mapcreator-worker --api http://127.0.0.1:8000       # in a second terminal, with the same token
```

On PowerShell, set the token with `$env:MAPCREATOR_WORKER_TOKEN = "..."`. Locally, route previews use the public Overpass server (fine for light use, not for the public), finished tracks are served from `out/service/downloads`, and the worker reads its data settings from `config.local.toml` like the CLI. Every service setting is a `MAPCREATOR_*` environment variable; see `src/mapcreator/service/settings.py`. Container examples are in `deploy/examples/`.

**OSM data for anything beyond light local use:** build workers (and dev route previews) should read OpenStreetMap from a local index rather than public Overpass. Build it once from Geofabrik's Australia extract with `python -m mapcreator.providers.osm.index build australia-latest.osm.pbf australia.sqlite` (needs the `osm` extra), then set `MAPCREATOR_OSM_INDEX` (or `osm_index` in `config.local.toml`) to its path. It also holds what the public server isn't asked for: buildings and power lines outside Tasmania, building heights, rivers, landmarks, and vineyards and orchards. See `docs/dev-handover.md`.

## Not affiliated

This project is not affiliated with or endorsed by Kunos Simulazioni. Assetto Corsa is a trademark of its owner. Custom tracks work in the original Assetto Corsa on PC only.

## Licence

Copyright 2026 Forcky and the mapcreator contributors.

Apache License 2.0: see `LICENSE`. Third-party material keeps its own licence and notice (see `THIRD_PARTY_NOTICES.md`). Built tracks carry the data licences of their sources (see `docs/data-sources.md`).
