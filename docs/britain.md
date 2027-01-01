# Britain

England, Wales and Scotland. A service offers it once what "Hosting it" (below) lists is in place; until then set `COUNTRIES` in `regions/__init__.py` to leave it out, and a job file (`mapcreator build job.json`) still builds a road there. A build needs an OpenStreetMap index of Britain (Geofabrik's extract, `python -m mapcreator.providers.osm.index build`, as `docs/data-sources.md` has it for Australia's).

Twelve roads were built on 29 Dec 2026 and pass their checks: Snake Pass, the Cat and Fiddle, Hardknott Pass, one across Dartmoor, a Cotswold road, a street in Bath, the A4069 over the Black Mountain, Pen-y-Pass, Glencoe, the Cairnwell, Galloway's A712 and the Bealach na Bà. Each took 1 to 3 minutes and 0.9 to 1.9 GB of memory. They've been looked at in drawn views. **Four have been driven in the game and pass:** Snake Pass, where a car at the limit felt nothing over 0.21 g and all six computer-driven cars finished, the one across Dartmoor, the street in Bath and the Bealach na Bà. The others haven't been.

**Race tracks.** 24 circuits, 18 kart tracks and six hillclimbs are in the catalogue by name (`providers/venues/catalogue.py`, `docs/race-tracks.md`). Their job files are in `examples/`.

- Circuits: Silverstone (Grand Prix, International and National), Brands Hatch, Donington Park, Oulton Park, Snetterton, Thruxton, Cadwell Park, Croft, Castle Combe, Goodwood, Knockhill, Lydden Hill, Mallory Park, Anglesey, Pembrey, Rockingham as it was until 2018, Llandow, Three Sisters, Aintree, Darley Moor, Blyton Park, East Fortune and Oliver's Mount, the motorcycles' road circuit above Scarborough.
- Kart tracks: Whilton Mill, Buckmore Park, Rowrah, Larkhall, Shenington, Clay Pigeon, Glan y Gors, Warden Law, Hooton Park, Bayford Meadows, Mansell Raceway at Dunkeswell, Kimbolton, Rye House, Littleferry, Crail, Teesside, Ellough Park and PF International.
- Hillclimbs: Shelsley Walsh, Prescott, Harewood, Gurston Down, Loton Park and the Goodwood Festival of Speed's.

Cadwell Park, Shelsley Walsh and the kart tracks at PF International and Whilton Mill have been driven in the game (29 and 30 Dec 2026), and races of six cars finish on both of Cadwell's laps and at PF International. At Whilton Mill nine cars pull out of their pit boxes and join the lap. The others are built and looked at in drawn views. Laps come from OpenStreetMap and are checked against the lengths in Motorsport UK's yearbook of 2023; most agree within 2%. Few widths are published, so most are an estimate or the gap between the grass OpenStreetMap maps either side.

Northern Ireland isn't in it. Its heights are open, but in no set of tiles the builder can read, and its roads join another country's.

## What it's built from

`regions/mapped.py` builds a country from open data that covers more than one, and `regions/britain.py` fills in what's Britain's own. Licences and addresses are in `docs/data-sources.md`, "Britain".

| | From |
|---|---|
| Road, streets, paths, buildings, walls, hedges, water, power lines, land cover and the like | OpenStreetMap |
| Heights | the laser surveys of England (99% of it), Wales (all) and Scotland (about half), 1 m apart |
| Heights where nothing has been flown, and the land seen from kilometres off | Copernicus GLO-30, 30 m apart |
| Trees in Scotland | each crown where it stands, from the surveys' surface less their ground |
| Trees elsewhere | ESA WorldCover's tree cover, with made-up positions, and OpenStreetMap's mapped trees and rows |
| Whether a field is ploughed or grazed | ESA WorldCover: OpenStreetMap calls both farmland |

Coordinates are in ETRS89 / UTM zone 30N (EPSG:25830) for the whole country, and heights above Ordnance Datum Newlyn.

**Half of the Highlands has 30 m heights only**, the Bealach na Bà among it. A road there comes out about a metre off, with the tops of woods in it, and its steepest pitches are gentler than the real ones. The Scottish Government is still flying its national survey, and its new squares are taken as they're published.

**The National Grid.** Every British height model is on it, and putting one on another map with PROJ's single shift lands it 1 to 5 m from where it is: 1.7 m in the middle of England, 3.6 m on Lewis. That's enough to put a road on the bank beside it. `providers/britain/grid.py` has the Ordnance Survey's own correction (OSTN15) as a small table, within 0.1 m over 99% of the land. Mapterhorn's tiles, where England's, Wales' and most of Scotland's heights are read from, were made with the single shift, so they're read where that shift put them.

**A tile can hide a gap.** Mapterhorn fills a hole in a survey from a 30 m model with nothing to say so. `providers/britain/heights.py` has a table of which half kilometres have been surveyed, and anywhere else a height counts as missing.

## What Australia's rules were, and what Britain has

`core/road_rules.py` holds what a country's own rules change, with where each figure was read. Lines follow the Traffic Signs Manual, chapter 5.

| | Australia | Britain | Built |
|---|---|---|---|
| Width of a road with none mapped | by class: 5 m for a lane nobody has counted | by class, from 45,000 mapped widths: 3.5 m for such a lane, 6.7 m for an A road (`core/usual_roads.py`) | yes |
| Centre line | 3 m dashes, 9 m gaps, everywhere | short dashes; long ones where a driver sees less far; one or two unbroken lines on main roads where they can't see to pass; none on a road under 5.5 m (`core/centre_lines.py`) | yes |
| Edge lines | everywhere but local streets | A roads and wider B roads out of town | yes |
| Give way line | one row of dashes, where a sign is mapped | two rows, at every public side road | yes |
| Marker posts | 1 m posts with reflectors | none | yes |
| Speed limit signs | a ring on a board, km/h | a round sign 0.6 m across, mph, both sides; a black stripe on white for the country's own limit | yes |
| Curve chevrons | black on yellow | white on black, and none on a lane with no centre line | yes |
| Kerbs | a concrete channel along the foot | none: asphalt to the kerb | yes |
| Passing places | none | 5.5 m of road for 12 m, wherever one is mapped (`core/passing_places.py`) | yes |
| Zebra crossings | a sign | a yellow globe on a banded post at each end, a give way line and zigzags (`core/zebra_marks.py`) | yes, where OpenStreetMap says a crossing is a zebra; the globes don't flash |
| Cat's eyes, SLOW on the road | | | no |
| Stop, give way, no entry, one way and no turn signs | with boards and words | the Vienna Convention's: a red disc with a white bar, a white arrow on blue (`core/european_signs.py`) | yes |
| Level crossings | RAILWAY CROSSING on a cross | a cross with red edges and no words, and a red triangle before it | yes; their lamps are Australia's |
| Bus stop and street name signs | | another look | no: drawn as Australia's |

A street is as wide between its kerbs as the road is out of town, with a channel's room each side: the wider streets and grass strips of Australian suburbs aren't added. Its footpaths are asphalt, against the kerb.

**Passing places.** OpenStreetMap has 16,811, 11,700 of them in Scotland. Few say which side of the road they're on. Where the heights are 1 m apart, the side is the one where the ground lies level with the road furthest out: that tells one for 6 in 10, and is right for 3 in 4 of those, against 238 whose side is mapped. The rest are made up. AI cars keep to the lane. The white signs aren't drawn.

Where the lines are long or unbroken comes from the manual's sight distances and the road's own bends and crests. It isn't mapped, so it differs from the real road's in places.

Left out, because each was measured in Australian streets or follows an Australian standard: driveways, letterboxes, solar panels and fences made up for houses, signs with towns' names and distances, school zones' signs, and police cars.

## What grows and stands there

- **Woods** (`core/woods.py`): oak stands for every broadleaved tree and spruce for every fir, with pine and willow. A wood is broadleaved or a plantation as OpenStreetMap says, and mostly oak where it doesn't. None of the gums is used.
- **Ground:** green fields, two kinds of crop, hill grass from 300 m up, brown heather with a little gorse, and grey rock in cuttings.
- **Seasons:** autumn comes in October and trees are bare of green until April (`treefx.AUTUMN_LUT_NORTH`). Snow isn't drawn: the snow line is Australia's own map.
- **Walls:** a wall of stone, or one nobody has said more of, is a dry stone wall out of town, and in town too where more houses are of stone than of brick (`core/mapped_fences.py`). It's grey, and honey-coloured where the houses are: Bath, the Cotswolds and the limestone north-east of them.
- **Hedges, walls and fences along fields** (`core/field_edges.py`): OpenStreetMap has one for about one field roadside in eleven. Where nearly all of them are mapped, 85 to 95 in 100 have one, so the rest are made up: 87 in 100 beside fields, 55 in the wide arable land of the east and 20 in the Fens. Whether it's a hedge, a dry stone wall or post and wire goes by what's mapped within the same 20 km square of the National Grid (`regions/british_edges.py`), and stays the same for about a field. There's none in front of a house, and none beside one that's mapped. They're estimates, and a real gate or gap isn't known.
- **Houses** (`core/houses.py`): brick, buff or grey stone, white render or pebbledash, by where the road is; slate, stone or tile roofs of 35 to 45°, two floors and chimneys. Houses that share walls become one terrace under one roof. The shares of each are estimates.

## Another country

Fill in `regions.mapped.Country`: its box, its CRS, its heights (`providers/mapterhorn.py` reads about 35 countries' own surveys from one set of tiles), its `RoadRules`, what grows there and how its houses look, and `edges` where its fields have hedges, walls or fences along the road. Read the surveys' own licences first. Names in Greek are put in the Latin letters the signs there have as well (`core/latin.py`).

### Driving on the right

Set `right=True` in the country's `RoadRules` and give it a UTM zone; the rest follows.

The builder only knows how to make a road that's driven on the left. A road driven on the right is one of those in a mirror, so it's built as one, and the finished files are turned over at the end:

- `core/keep_right.plan` is the UTM zone with its eastings running west. Every stage works in it as in any other plan. `Country.fine` and `Country.canopy` are given it, and a source must use the one it's given, not the country's own.
- What the map says of left and right (`sidewalk:left`, `turn:lanes`, `direction`) is changed over as it's read: `Region.read` for roads, `keep_right.tags` for anything else.
- Words on signs are drawn back to front (`keep_right.drawn`), so they read the right way at the end. **A new sign with words on it has to be added to `keep_right.WORDED`.**
- `core/turn_over.py` turns over the models, the AI lines, the map, the trees, the cameras, the guide and the lists beside the track. **A new file with places in it has to be added there.**
- The checks turn a copy back and hold that against what was planned.

Two Cypriot roads were built both ways on 29 Dec 2026 to try it, from the same heights. The ground, the rails and the houses stand in the same places, the lanes and signs are on the other side, and both pass their checks. Neither has been driven in the game. BeamNG levels aren't turned over yet, so `pipeline/beamng_level.py` refuses such a road.

## Hosting it

What a service needs before it can offer Britain.

1. **The router** needs Britain's roads.
2. **The worker's OpenStreetMap index** needs them too: build one from Britain's extract, then `python -m mapcreator.providers.osm.index join` it with the one in use. Britain's took 58 minutes and 6.4 GB of memory, and is 10.7 GB. A country's neighbours join the same way (`docs/deploy.md`).
3. **The worker's allowlist** needs three more hosts, each of which serves the one thing: `download.mapterhorn.com` (heights), `srsp-open-data.s3.eu-west-2.amazonaws.com` (Scotland's newer heights, and its trees) and `copernicus-dem-30m.s3.eu-central-1.amazonaws.com` (30 m heights).
4. **The switch** is `COUNTRIES` in `regions/__init__.py`, which has Britain on. On, the service's route check takes the country, the page is told of it by `/api/config`, and a refusal names all the countries there are.
5. **The map page's names and twisty roads.** Each is in a folder of Britain's own under `service/static/vendor/`, which the page reads only where the service offers Britain, so nobody else's search gets slower. With osmium's Python package (`pip install -e ".[osm]"`), from Britain's extract:

   ```
   python scripts/make_place_names.py great-britain-latest.osm.pbf --out src/mapcreator/service/static/vendor/osm-names-gb
   python scripts/make_twisty_roads.py --country britain great-britain-latest.osm.pbf --out src/mapcreator/service/static/vendor/osm-twisty-gb
   ```

   The ones here have 849,000 roads, 76,000 places and 979 twisty roads, from the planet file of 21 December 2026.

   Two places of one name are told apart by county, as people there do. Main roads are listed under their numbers as well as their names, because many have no other name: the twisty roads list calls one "Snake Road (A57)".
6. **Roads driven in the game.**
