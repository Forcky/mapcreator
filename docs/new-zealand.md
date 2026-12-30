# New Zealand

A road in New Zealand is built as any other is, from the map page or from a job file (`mapcreator build job.json`). A service without New Zealand's maps can leave the country out ("Hosting it", below). A build needs an OpenStreetMap index of New Zealand (Geofabrik's extract, `python -m mapcreator.providers.osm.index build`, as `docs/data-sources.md` has it for Australia's).

Two roads have been driven in the game (28 and 29 Dec 2026): 11.7 km of Crown Range Road, up from Queenstown's side, and State Highway 2 over the Remutaka Hill. AI cars finish both, through hairpins of 6 to 8 m radius on the first, and nothing jolts.

Seven race circuits are offered by name, as Australia's are: Hampton Downs, Taupō, Manfeild, Ruapuna, Teretonga, Timaru and Pukekohe as it was until 2023. Ruapuna and Hampton Downs have been driven in the game (29 Dec 2026): races of eight cars finish on both. The others are built and looked at (`docs/race-tracks.md`).

Ten kart tracks are offered too: Sir Colin Giltrap Raceway in Auckland, KartSport Whangārei, Hamilton, Wellington (Kaitoke) and Canterbury (Carrs Road), Karting Hawke's Bay and Marlborough, Manawatu Toyota Raceway, Invercargill's at Sandy Point and Hampton Downs' own. Auckland's, Manawatu's and Marlborough's have been driven in the game (30 Dec 2026): races of six cars or more finish. The others are built and looked at.

## What it's built from

`regions/new_zealand.py` wires these up. Licences and addresses are in `docs/data-sources.md`, "New Zealand".

| | From |
|---|---|
| Road, streets, paths, water, power lines, car parks, landmarks and the like | OpenStreetMap |
| Heights | LINZ's national 1 m LiDAR model, about nine tenths of the mainland; its 8 m model from contours in the holes |
| Land seen from kilometres off | the same 8 m model |
| Trees | LINZ's 1 m surface model less its ground model: each crown from 2 m up where it stands, at its height. ESA WorldCover where the surveys have a gap |
| What kind of tree, and the ground's look | the Land Cover Database (LCDB) in Otago, OpenStreetMap's forest, scrub, swamps and towns elsewhere (below) |
| Buildings | LINZ's outlines, with OpenStreetMap's heights and levels, where a local file has them ("Hosting it", item 3). OpenStreetMap's alone otherwise, about three in four of them |
| Farm fences, footpaths' widths | LINZ's land parcels, from the same file |
| Speed limits | the National Speed Limit Register, from the same file, else OpenStreetMap |

Coordinates are in NZTM2000 (EPSG:2193), and heights above NZVD2016.

**The Land Cover Database.** Its owner's site, LRIS, has the whole country as a download, not as a service a build could ask. Otago Regional Council's public copy, in the same file, stops at the region's edge.

**OpenStreetMap's land cover.** Outside Otago, and for a road that runs out of it, the whole road's trees and ground come from OpenStreetMap instead, never from both. New Zealand's national map (LINZ's Topo50) was brought into OpenStreetMap, so it has 67,000 km² of native forest, 16,600 km² of pine and 17,200 km² of scrub there, close to all there is. It has no farmland or tussock as such: land in none of its areas is pasture, or tussock from 700 m up, a height measured against the LCDB in Otago (`core/lcdb.py`). A tree in a paddock is a pine, a cypress, a poplar or a willow by a draw. The local index keeps these areas for New Zealand alone (`features.KINDS`, "land_cover"), so an index built before 28 December 2026 has none: a tree's kind then comes from its height, and the ground is all pasture. Where either map has forest but what grows is under 4 m, as on much of the Remutaka Hill, the ground is scrub with bushes, not a forest's bare floor. The trees ship by kind in `combined_data.geojson`, since LINZ's heights place them and OpenStreetMap names them.

**Low bush.** Hills cleared for farming have grown back as mānuka, kānuka and gorse: within 250 m of the Remutaka Hill's road, 57% of the ground is under growth of 0.5 to 4 m, too low for a tree and too thick for bare ground. LINZ's surface less its ground says how high it stands, so:

- a crown counts as a tree from 2 m (Australia's from 4 m), those under 4 m only within 250 m of the road.
- land that three quarters of is under growth of 0.8 m or more is bush, whatever the map has there, but for towns: more than half of the "pasture" beside that road is. Mapped scrub with less than that on it is rough grass.
- bushes of its own (`treefx.MANUKA_SHRUB`), as tall as the bush stands, grow on it out to 250 m (`shrubs.HILLS`): about 4,000 a kilometre on the Remutaka Hill, thickest near the road and on slopes, and few on ground below the road, out of a driver's sight. Where each one stands is made up. With 7,000 a kilometre, out to 600 m, the road ran at 108 frames a second where Crown Range Road has 137.
- they hang over a cutting's bare rock too, thicker still, wherever LINZ's heights have growth on it. A painted edge between rock and green showed as a cut-out.
- beside the road they stand on rough grass, and from about 14 m out the ground between them is a picture of the bush from above (`textures.ground_bush`), with darker hollows and lighter crowns 1 to 6 m across: that's what shows from across a valley. On a slope over 25° the picture stands upright, or it runs in streaks.
- the picture's brightness was set from colours measured in the game: there, ground is lit about twice as much as a bush's leaves are.

## What Australia's rules were, and what New Zealand has

`core/road_rules.py` holds what a country's own rules change, with where each figure was read.

| | Australia | New Zealand | Built |
|---|---|---|---|
| Edge marker posts | 1 m, 150 m apart at most, red reflectors on the left, white on the right | 0.9 m, 100 m apart; white on the left, yellow on the right | yes |
| Speed limit signs | a red ring on a white board, on the left | a round sign 0.75 m across, on both sides where the limit changes | yes |
| Curve chevrons | black on yellow | the same | yes |
| Zebra crossings | a sign | an orange disc on a banded post at each end, a line 5 m before the stripes and a diamond in the lane 50 m before (`core/zebra_marks.py`) | yes |
| Railways' gauge | by state | 1,067 mm | yes |
| Centre line's dashes | 3 m, with gaps of 9 m | 3 m, with gaps of 7 m | no: drawn as Australia's |
| No-passing lines | double white lines (not drawn) | yellow (not drawn) | no |
| Give way signs | black letters | red letters | no: drawn as Australia's |
| Posts' spacing round a bend | a table | another table, not read yet | no: Australia's |
| Town entrance signs | the town's name on a green board | the speed limit and the name on one board | no: left out |

Left out in New Zealand, because each was measured in Australian streets or follows an Australian standard: driveways and letterboxes made up for houses, fences between houses, solar panels, tree ferns, damp road in the shade of forest, signs with towns' names and distances, school zones' signs, and police cars at closed side roads.

Still Australian where a road has them: the reflectors on bridges' parapets, bus stops' signs, street names' blades, floodway and speed hump signs, and the colours of parked cars (from South Australia's registrations).

Trees are drawn with the models there are. None of the gums is used: a tall native tree is drawn as a conifer or a round-headed tree, and a tree fern isn't drawn. Bright green verges beside dry tussock are the temperate look's; a dry verge like the one Australia's dry farmland has would suit Central Otago better.

## Hosting it

What a service needs before it can offer New Zealand. Without items 1 to 3, turn item 5's switch off.

1. **The router** needs New Zealand's roads. One GraphHopper graph can hold both countries' extracts, joined with osmium-tool.
2. **The worker's OpenStreetMap index** needs them too. New Zealand's extract takes 7 minutes and 1.8 GB of memory to index and comes to 1.7 GB. `python -m mapcreator.providers.osm.index join australia.sqlite new-zealand.sqlite both.sqlite` puts the two countries' indexes together in a minute and 0.4 GB; the file comes to 5.6 GB. One index built from a joined extract holds the same, but takes 31 minutes and 5.0 GB (all measured on 28 Dec 2026).
3. **The worker's allowlist** needs one more host, `nz-elevation.s3-ap-southeast-2.amazonaws.com`: LINZ's heights and trees, and nothing else is kept there. LINZ's buildings and parcels, the speed limit register and Otago's land cover come from `services.arcgis.com` and `services6.arcgis.com`, which serve every customer of ArcGIS Online, so they stay off the list, and no build asks them (but for `nz_records = "live"`, for development). Without them the buildings, limits and land cover are OpenStreetMap's, footpaths have their standard widths, and country roads have no fences but the mapped ones. Remutaka Hill, George Street and Tāmaki Drive build that way and pass their checks. A local copy of the four brings them back: `python scripts/mirror_new_zealand.py nz_records.sqlite`, run anywhere that may reach those two hosts, writes one file of 410 MB in 12 minutes (December 2026), and `MAPCREATOR_NZ_RECORDS` points the worker at it. A road comes out the same from the file as from the services. The speed limit register is published every night and some nights it's short (28 December 2026's had lost the open road's 100 km/h in most districts), so the script refuses a short one, and `--only speed_limits` adds it another day.
4. **The Land Cover Database for the whole country** would be better than OpenStreetMap's land cover: it tells tussock from pasture, and gorse from kānuka. Nothing waits for it. It would be downloaded once and kept beside the worker, with a setting for its place.
5. **The switch** is one word, in `COUNTRIES` in `regions/__init__.py`. On, the service's route check takes the country, the page is told of it by `/api/config` and opens links to its roads, and a refusal names both countries. Off, a route there is refused when it's previewed (`regions.region_for`), and a job file still builds one (`regions.job_region`).
6. **The map page's names and words** (`service/static/`). The search box's files are made from both countries' extracts, `python scripts/make_place_names.py australia-latest.osm.pbf new-zealand-latest.osm.pbf`: New Zealand adds 74,000 roads and 5,600 places, 4 MB. The map of twisty roads is made from both, too (`scripts/make_twisty_roads.py`): nearly half of its roads are New Zealand's. The pages name both countries and credit what a worker with item 3's one host reads.
7. **More roads driven.** Crown Range Road and the Remutaka Hill have been driven in the game. Five more build, pass their checks and look right in drawn views (28 Dec 2026): Dyers Pass in Christchurch, Signal Hill Road and George Street in Dunedin, Tāmaki Drive in Auckland and the gravel Tapu-Coroglen Road. So do 17 of 18 roads picked at random over the whole country; the last was refused for points that turned back on themselves. The signs in the table above are still to do.
