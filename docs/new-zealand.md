# New Zealand (a trial)

A job file can build a road in New Zealand: `mapcreator build job.json`, as for any other. The hosted service refuses one, and says so when the route is previewed: `regions.job_region`, which the pipeline reads, knows the country, and `regions.region_for`, which the service asks first, doesn't until it's switched on. A build needs an OpenStreetMap index of New Zealand (Geofabrik's extract, `python -m mapcreator.providers.osm.index build`, as `docs/data-sources.md` has it for Australia's).

The first road built was 11.7 km of Crown Range Road, up from Queenstown's side. It's the only one looked at so far.

## What it's built from

`regions/new_zealand.py` wires these up. Licences and addresses are in `docs/data-sources.md`, "New Zealand".

| | From |
|---|---|
| Road, streets, paths, water, power lines, car parks, landmarks and the like | OpenStreetMap |
| Heights | LINZ's national 1 m LiDAR model, about nine tenths of the mainland; its 8 m model from contours in the holes |
| Land seen from kilometres off | the same 8 m model |
| Trees | LINZ's 1 m surface model less its ground model: each crown where it stands, at its height. ESA WorldCover where the surveys have a gap |
| What kind of tree, and the ground's look | the Land Cover Database (LCDB), **in Otago only** (below) |
| Buildings | LINZ's outlines, with OpenStreetMap's heights and levels |
| Farm fences, footpaths' widths | LINZ's land parcels |
| Speed limits | the National Speed Limit Register, else OpenStreetMap |

Coordinates are in NZTM2000 (EPSG:2193), and heights above NZVD2016.

**The Land Cover Database.** Its owner's site, LRIS, has the whole country as a download, not as a service a build could ask. The build asks Otago Regional Council's public copy, which stops at the region's edge. Elsewhere a tree's kind comes from its height alone and the ground is pasture.

## What Australia's rules were, and what New Zealand has

`core/road_rules.py` holds what a country's own rules change, with where each figure was read.

| | Australia | New Zealand | Built |
|---|---|---|---|
| Edge marker posts | 1 m, 150 m apart at most, red reflectors on the left, white on the right | 0.9 m, 100 m apart; white on the left, yellow on the right | yes |
| Speed limit signs | a red ring on a white board, on the left | a round sign 0.75 m across, on both sides where the limit changes | yes |
| Curve chevrons | black on yellow | the same | yes |
| Railways' gauge | by state | 1,067 mm | yes |
| Centre line's dashes | 3 m, with gaps of 9 m | 3 m, with gaps of 7 m | no: drawn as Australia's |
| No-passing lines | double white lines (not drawn) | yellow (not drawn) | no |
| Give way signs | black letters | red letters | no: drawn as Australia's |
| Posts' spacing round a bend | a table | another table, not read yet | no: Australia's |
| Town entrance signs | the town's name on a green board | the speed limit and the name on one board | no: left out |

Left out in New Zealand, because each was measured in Australian streets or follows an Australian standard: driveways and letterboxes made up for houses, fences between houses, solar panels, tree ferns, damp road in the shade of forest, signs with towns' names and distances, school zones' signs, and police cars at closed side roads.

Still Australian where a road has them: bus stops' signs, street names' blades, floodway and speed hump signs, and the colours of parked cars (from South Australia's registrations).

Trees are drawn with the models there are. None of the gums is used: a tall native tree is drawn as a conifer or a round-headed tree, and a tree fern isn't drawn. Bright green verges beside dry tussock are the temperate look's; a dry verge like the one Australia's dry farmland has would suit Central Otago better.

## Before a hosted service offers it

1. **The router** needs New Zealand's roads. One GraphHopper graph can hold both countries' extracts, joined with osmium-tool.
2. **The worker's OpenStreetMap index** needs them too: one index built from the joined extract. New Zealand's extract is about half the size of Australia's.
3. **The worker's allowlist** needs `nz-elevation.s3-ap-southeast-2.amazonaws.com`, `services.arcgis.com` and `services6.arcgis.com`. The last two serve every customer of ArcGIS Online, so buildings, parcels, speed limits and land cover are better mirrored, as the councils' kerbs are (`docs/data-flows.md`).
4. **The Land Cover Database for the whole country**, downloaded once and kept beside the worker, with a setting for its place.
5. **The switch** is one line, `NEW_ZEALAND_OPEN` in `regions/__init__.py`. With it the service's route check takes the country, the page is told of it by `/api/config` and opens links to its roads, and a refusal names both countries.
6. **The map page's names and words** (`service/static/`). The search box's files have to be made again from both countries' extracts, `python scripts/make_place_names.py australia-latest.osm.pbf new-zealand-latest.osm.pbf`: New Zealand adds 74,000 roads and 5,600 places, 4 MB. The pages say Australia in words and in their credits, and those change with the switch.
7. **More roads looked at**, outside Otago and in a town, and the signs in the table above.
