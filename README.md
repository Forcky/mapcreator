# MapCreator

[![tests](https://github.com/Forcky/mapcreator/actions/workflows/tests.yml/badge.svg)](https://github.com/Forcky/mapcreator/actions/workflows/tests.yml)

**Pick a real road in Australia, New Zealand, Britain or Germany and drive it in [Assetto Corsa](https://www.assettocorsa.it/) or [BeamNG.drive](https://www.beamng.com/).**

Click a start and a finish on the map, and MapCreator builds that stretch of road as a track for Assetto Corsa or a map for BeamNG.drive: its bends, hills and camber, with the signs, fences, trees and buildings beside it. Most builds take a few minutes, and then you install it and drive. It builds real race tracks and hillclimbs too, and circuits on public roads with counted laps.

It's free, there's no account to make, and it's built only from open data, so you can share what you make. It covers Australia, New Zealand, Britain and Germany today, and [more countries are coming soon](#countries).

**[Build a track](https://app.mapcreator.com.au/)** · [Download a ready-made one](https://app.mapcreator.com.au/tracks.html) · [Help pages](https://mapcreator.com.au/help/) · [Report a problem](https://github.com/Forcky/mapcreator/issues)

| ![A two-lane road along a hillside, with gum trees above it and a reservoir below](src/mapcreator/service/static/examples/gorge_road.jpg) | ![A race track between concrete walls, with ripple strips and a view over the plain](src/mapcreator/service/static/examples/mount_panorama.jpg) |
|---|---|
| Gorge Road, South Australia | Mount Panorama, New South Wales |

<sub>Drawn from the tracks' own files. The game adds grass, shadows and reflections. Road data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL; the rest is credited in [docs/data-sources.md](docs/data-sources.md).</sub>

## Where it's at

The site is open to everyone, and new features go out often. Tracks from every state and territory have been driven in Assetto Corsa, with AI cars. Maps for BeamNG.drive are new since the end of December 2026.

Tracks are made by rules, not by hand, and most roads haven't been driven in the game before you build them. So expect some rough edges:

- **Maps for BeamNG.drive** have had far less testing: only a few roads have been driven in that game so far.
- **AI cars** sometimes leave the road, mostly when one is following another closely.
- **The detail depends on the data.** Where the only height data is on a 30 m grid, the road comes out smoother than the real one.
- **What isn't mapped is estimated,** such as farm fences and houses' driveways. Each track's `ATTRIBUTION.txt` says what's an estimate.

[docs/known-issues.md](docs/known-issues.md) lists what we know about. If you find something wrong on a track you've built, use the "Something's wrong on this track" button on its page, or [open an issue](https://github.com/Forcky/mapcreator/issues) and say which road it is.

## Countries

The aim is to cover the whole world, one country at a time. More are coming soon, and we'll tick them off here as they open.

- **✅ Included:** you can pick a road there today.
- **🛠️ In progress:** we're building and testing it. You can't pick a road there on the site yet.
- **⬜ Not started:** one we're looking at for later.

| Country | Status | What it covers |
|---|---|---|
| Australia | ✅ Included | The whole country. The detail [depends on the state](#how-close-it-is-to-the-real-road). |
| [New Zealand](docs/new-zealand.md) | ✅ Included | The North Island, the South Island and Stewart Island. |
| [Britain](docs/britain.md) | ✅ Included | England, Wales and Scotland, not Northern Ireland. About half of the Highlands has heights on a 30 m grid only, so roads come out smoother there. |
| [Germany](docs/europe.md) | ✅ Included | All but a few small gaps: Hamburg's harbour and strips along the border. |
| [Cyprus](docs/cyprus.md) | 🛠️ In progress | The south of the island, as far as its laser survey goes. |
| [Switzerland and Liechtenstein](docs/alps.md) | 🛠️ In progress | All of both. |
| [Austria](docs/alps.md) | 🛠️ In progress | The whole country. |
| [Slovenia](docs/alps.md) | 🛠️ In progress | The whole country. |
| [Norway](docs/europe.md) | 🛠️ In progress | The mainland. |
| [Luxembourg](docs/europe.md) | 🛠️ In progress | The whole country. |
| [Belgium](docs/europe.md) | 🛠️ In progress | The whole country. |
| [France](docs/europe.md) | 🛠️ In progress | The mainland and Corsica, and Monaco. |
| [Slovakia](docs/europe.md) | 🛠️ In progress | The whole country. |
| [Portugal](docs/europe.md) | 🛠️ In progress | The 82% of the mainland that has been surveyed. The north-east hasn't been yet. |
| [Denmark](docs/europe.md) | 🛠️ In progress | All but a strip along the German border. |
| [Sweden](docs/europe.md) | 🛠️ In progress | The whole country. |
| [Estonia](docs/europe.md) | 🛠️ In progress | The whole country. |
| [Poland](docs/europe.md) | 🛠️ In progress | Nearly all of it: heights every metre over 83% of it, and every 5 m over most of the rest. |
| [United States](docs/usa.md) | 🛠️ In progress | The lower 48 states: heights every metre over 88% of the land, and every 10 m over the rest, which takes in most of Oregon. |
| [Canada](docs/canada.md) | 🛠️ In progress | The whole country. Heights every metre over a fifth of the land, which has most of the roads, and on a 30 m grid elsewhere, so roads come out smoother there. |
| [Netherlands](docs/netherlands.md) | 🛠️ In progress | The whole country, from heights every half metre. |
| Finland | ⬜ Not started | Has open heights every 2 m. |
| Spain | ⬜ Not started | Has open heights every 2 m. |
| Japan | ⬜ Not started | Not settled: its mapping agency would have to approve the use of its heights first. |

What decides whether a country can go on the list is its height data: it has to be open, and fine enough to build a road from. The linked pages say what each country is built from and what's still missing.

## What you need to drive one

**For Assetto Corsa:** the original game on PC, with [Custom Shaders Patch](https://acstuff.club/patch/) (CSP). CSP draws the trees, grass, water and night lighting, and the tracks aren't built to work without it. They're tested with CSP 0.2.11. [Content Manager](https://acstuff.club/app/) makes installing easier, but you can also unzip a track into `assettocorsa/content/tracks`. The [install guide](https://mapcreator.com.au/help/install) covers each step.

**For BeamNG.drive:** the game on PC, and nothing else. The maps are tested with version 0.41. Put the zip in the `mods` folder of the game's user folder as it is, without unpacking it. The [BeamNG.drive guide](https://mapcreator.com.au/help/beamng) covers each step.

## What it builds

For Assetto Corsa:

- **A road with two ends,** sealed or gravel, from 130 m to 64 km on the hosted site, in either direction or both. It takes up to 24 cars where there's room for them behind the start, against the computer or [online](docs/online.md). It's set up like a rally stage: boards stand at the start and finish, side roads are closed off with barriers, tape and the odd police car, and CSP's Rally Stage mode can run it. Replays have trackside cameras.
- **A circuit on public roads,** with a start/finish line and counted laps.
- **Several joined roads,** up to 6 of them and 40 km in one track, to explore: turn from one onto another at their real junctions. Each road is a layout to pick, and the timing and the computer's cars keep to it. [docs/joined-roads.md](docs/joined-roads.md) has the details.
- **A real race track or hillclimb.** The map page offers more than 160 in Australia, New Zealand, Britain and Germany by name: permanent circuits, street circuits, old laps on today's roads, the two planned for Adelaide from 2027, hillclimbs and kart tracks. For one that isn't there, put your points on any raceway in OpenStreetMap. A race track gets a pit lane, a painted grid for up to 26 cars, start lights, ripple strips, gravel traps, barriers, flag marshals and its other layouts, each where the data or a published rule supports it. About a third of the named ones have been driven in the game so far, and the map page says which haven't. [docs/race-tracks.md](docs/race-tracks.md) has the details.

For BeamNG.drive you get the same road, or the same race track, as a map to explore. Its side roads are open to turn into, and the game's own traffic uses them and stops at the traffic lights. Each way along the road has a timed run, a race against the computer's cars and, on a longer road, a rally stage with a co-driver. You pick the season it's drawn in. Joined roads come as one map, where the traffic turns from one onto another. [docs/beamng.md](docs/beamng.md) has the details.

On the map page you can search for a road, suburb or town, pick from [a map of the twistiest roads](https://app.mapcreator.com.au/#twisty-roads), and copy a link that opens your route for someone else. You can also add spectators, the road's real speed humps, or lighter trees for a lower end PC or VR.

The site keeps some [ready-made tracks](https://app.mapcreator.com.au/tracks.html) as well, rebuilt every week, and puts up a road of the week every Monday.

## What's on a track

- **The road:** width, lanes and surface from OpenStreetMap, on real elevation, with camber. Sealed roads show their wear, such as wheel tracks, patches and sealed cracks. Unsealed roads have less grip. In the shade of wet forest the road is damp and a little slippery. Such a track also comes with a dry version of each layout, for a hot day.
- **Junctions:** side roads, roundabouts with splitter islands, slip lanes and forks; traffic lights, street names, lane arrows, school zones, and the signs that are mapped.
- **Bridges and tunnels:** open decks with piers, stone arches on old masonry bridges, footbridges, fords, and the roads and railways that cross over or under.
- **Town streets:** kerbs, footpaths, driveways, letterboxes, parking bays, bus stops, benches, post boxes, street lights, and, if you ask for them, the speed humps and raised crossings on the map. A street tree is drawn as its species where a council or the map names it: palms, Norfolk Island pines, planes, jacarandas.
- **Country roads:** guard rails, guide posts, speed signs, town names, distance signs, paddock fences, gates, cattle grids and floodway signs; vineyards, orchards and crops in rows.
- **Trees and ground:** trees typed from vegetation maps, street trees, windbreaks and avenues where the map has them, tree ferns, heath and gorse, and grass to match. Deciduous trees turn in autumn, and snow lies on the high country in winter, by the date set in the game. Dry inland farmland and the tropical savanna have looks of their own.
- **Further off:** side streets and driveways, footpaths and bike paths, fences, hedges and noise walls, buildings with roofs and solar panels, petrol stations, car parks with parked cars, sports ovals and courts, playgrounds, beaches, rivers, lakes and the sea, power lines, railway lines, stations' platforms and level crossings, the overhead wires over trams and electric trains, silos, towers, lighthouses and wind turbines.

An optional app for Assetto Corsa, [MapCreator Roads](app/MapCreatorRoads), shows the road's name, speed limit and distance left as you drive, and warns of fixed speed cameras. On a road with a separate start and finish it also shows your time at places along the way, against your best run in the same car.

Where no data says exactly where something stands (farm fences, the fences, driveways and letterboxes of houses, street lights, solar panels, bushes, crop rows, the patches and cracks on a sealed road and the like), it's placed by a rule, and the track's `ATTRIBUTION.txt` says it's an estimate.

## How close it is to the real road

You can build a road anywhere in Australia, on New Zealand's three main islands, and in England, Wales and Scotland. How close it comes to the real thing depends on the open data there.

These are used across Australia:

- **The road** and its surface, junctions and bridges come from OpenStreetMap.
- **Heights** come from Geoscience Australia: its 5 m LiDAR model where that covers the whole road, or its 30 m model where nothing finer does.
- **Trees and grass** come from ESA WorldCover's tree cover, checked against Meta and WRI's canopy map, and from vegetation and land use maps: NVIS and ABARES, or the state's own.
- **Guard rails** stand where OpenStreetMap has them, or where the state's own record does in Victoria and the ACT, and where the ground drops away beside the road.
- **Buildings, rivers and power lines** come from OpenStreetMap, with Geoscience Australia's year-round rivers and, outside Tasmania, Microsoft's building outlines where neither OpenStreetMap nor the state has a building.

Each state and territory adds to that, or has something better:

| | Other heights | From the state or territory | From councils |
|---|---|---|---|
| **ACT** | NSW's 5 m model; 1 m LiDAR for Canberra and the Cotter | Speed limits, road signs, guard rails, kerbs, street trees, street lights, land parcels | |
| **New South Wales** | The State's 5 m model; 1 m LiDAR at Mount Panorama | Vegetation, speed limits, lane widths on Sydney's State roads, level crossings, land parcels, gates, cattle grids, fords and floodways | Sydney (street trees, accessible parking), Waverley, which has Bondi (kerbs, parking) |
| **Northern Territory** | | | Palmerston (street widths) |
| **Queensland** | 1 m LiDAR in ten places, such as Mount Glorious, Springbrook and Townsville | Vegetation, land parcels, buildings and their heights, timber bridges on State roads | Brisbane (parking lines), Gold Coast (kerbs, street trees, retaining walls), Moreton Bay (street lights, footpaths), Sunshine Coast, Logan and Rockhampton (street widths) |
| **South Australia** | | Signs on State roads | Adelaide (kerbs, street trees), Port Adelaide Enfield (kerbs), Burnside and Prospect (street trees) |
| **Tasmania** | The State's 2 m model, LiDAR where it's been flown | Each tree's place and height, vegetation, land use, buildings, water, land parcels, speed limits on State roads, level crossings, TasNetworks' power lines | Hobart (kerbs, footpaths, parking, street trees), Launceston (kerbs, parking, street lights, retaining walls), Glenorchy (kerbs) |
| **Victoria** | The State's 10 m model | Vegetation, land parcels, speed limits and signs, gates, cattle grids and fords; guard rails, lane widths and sealed shoulders on arterial roads; each tree in Melbourne, the Dandenongs and four towns | Melbourne (parking bays, street trees), Geelong, the Latrobe Valley and Wodonga (street trees) |
| **Western Australia** | | Speed limits, road signs, timber bridges, level crossings; lane widths, sealed shoulders and kerbs on State roads | City of Perth (kerbs, parking, street trees, street lights) |

Where the table has nothing for a road, the build goes by OpenStreetMap or by a rule. Guard rails follow the ground's slope, lane widths the kind of road, and footpaths get a standard width. Paddock fences are made up only where there are land parcels to follow.

**In New Zealand**, heights come from the national 1 m LiDAR model, or an 8 m model from contours where no survey has been flown. Each tree stands where the LiDAR has it. The road and most of what's mapped beside it come from OpenStreetMap. Buildings, farm fences, footpath widths and speed limits come from New Zealand's own records where a site keeps a copy of them, and otherwise OpenStreetMap stands in. Signs and paint follow New Zealand's rules. [docs/new-zealand.md](docs/new-zealand.md) has what's still missing.

**In Britain**, heights come from the 1 m laser surveys of England, Wales and about half of Scotland. Where nobody has flown one, as in much of the Highlands, they come from a 30 m model of the whole world, and the road is smoother than the real one. The road and what's mapped beside it come from OpenStreetMap. Most hedges, stone walls and fences along fields are estimates. Signs and paint follow British rules. [docs/britain.md](docs/britain.md) has what's still missing.

**In Germany**, heights come from the 1 m laser surveys of its sixteen states. The road and what's mapped beside it come from OpenStreetMap, trees stand where there's 10 m tree cover, and signs, paint and marker posts follow German rules. An Autobahn has its hard shoulder, its blue signs at exits and service areas, and the service areas themselves. The yellow signs with a town's name aren't drawn yet. [docs/europe.md](docs/europe.md) has the details.

The help page [Data in each state](https://mapcreator.com.au/help/state-data) says what the site uses today. A copy you run yourself reads several of these from local files that you make once with the scripts in `scripts/`. Without one, the build uses the next best source and says so in its log. [docs/deploy.md](docs/deploy.md) and [docs/data-sources.md](docs/data-sources.md) have the details.

## Build a track on your own computer

You need Python 3.12. No GPU, game or account is needed to build.

```sh
python -m venv .venv
. .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install -e .
mapcreator build examples/grasstree_hill.json
```

This builds Grasstree Hill Road in Tasmania (12.8 km, both directions). The first build downloads the road from the public Overpass server and the elevation and scenery data around it; later builds reuse the downloads in `cache/`. The track is written to `out/grasstree_hill/05_track/`: a `grasstree_hill/` folder and `grasstree_hill.zip`. Install it by unzipping it into `assettocorsa/content/tracks`, or by dragging the zip onto Content Manager.

To build another road, copy a job from `examples/` and change its `track_id` and `waypoints` (longitude and latitude, in driving order). For a circuit with counted laps, put the waypoints round a loop, end with the first one again and add `"circuit": true`. For made-up spectators beside a road with two ends, or a crowd at a race track, add `"spectators": true`. For fewer trees away from the road, for a lower end PC or VR, add `"lighter_trees": true`. For a map for BeamNG.drive in place of the track, add `"beamng": true`; the zip is then in `07_beamng/`. `mapcreator <stage> job.json` reruns one stage (`route`, `profile`, `section`, `mesh`, `scenery`, `track`, `validate`). For more than light use, read OSM from a local index rather than public Overpass (below).

## How it works

1. Pick a stretch of road.
2. The pipeline snaps it to OpenStreetMap and drapes it over a LiDAR-derived terrain model.
3. It generates the road, verges, terrain, scenery, timing gates and an AI line, then checks the finished track.
4. It writes a ready-to-install track: a KN5 model plus the `data/`, `ai/` and `ui/` folders. For BeamNG.drive it then makes that track into a map.

Each stage writes its output to disk and can be rerun on its own. See [docs/architecture.md](docs/architecture.md) for the parts, and [docs/data-flows.md](docs/data-flows.md) for what moves between them and what is kept.

## Data principles

- Only sources whose licences allow building and redistributing derived tracks: OpenStreetMap and Microsoft's building outlines (both ODbL), Creative Commons BY data, most of it governments', and CC0 textures. See [docs/data-sources.md](docs/data-sources.md).
- No Google, Esri, Bing or Mapbox content. Their terms forbid this use whether or not anyone pays. The one exception is Microsoft's building outlines, used for buildings nobody else has mapped. Microsoft traced them from satellite pictures, its Bing Maps' among them, and gives the outlines away under the ODbL (`providers/overture/buildings.py`). The pictures themselves aren't used.
- Every track carries an `ATTRIBUTION.txt` and a `centreline.geojson` (ODbL) for the road data it was built from, and a `combined_data.geojson` (ODbL) where it mixes OpenStreetMap's data with other sources'. If you share a track, keep those files with it.

## Run your own copy of the site

The service is a web app (map page, job API and queue) and a build worker that pulls jobs from it. [docs/deploy.md](docs/deploy.md) says how to run it for other people. To try both parts on one machine:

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

## Contributing

Fixes, ideas and fault reports are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) says how to get set up and what to check before a pull request. If you have Assetto Corsa on the machine you develop on, start with [docs/dev-handover.md](docs/dev-handover.md).

## Not affiliated

This project is not affiliated with or endorsed by Kunos Simulazioni or BeamNG GmbH. Assetto Corsa and BeamNG.drive are trademarks of their owners. Tracks for Assetto Corsa work in the original game on PC only.

## Licence

Copyright 2026 Forcky and the mapcreator contributors.

Apache License 2.0: see `LICENSE`. Third-party material keeps its own licence and notice (see `THIRD_PARTY_NOTICES.md`). Built tracks carry the data licences of their sources (see `docs/data-sources.md`).
