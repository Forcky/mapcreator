# Cyprus

The south of the island: the areas the Government controls, and the British bases. For now a road there is built from a job file only, as in Britain (`docs/britain.md`, which says how a country is filled in and what offering one takes). `regions/cyprus.py` holds what's Cyprus's own.

Twelve roads were built on 29 Dec 2026 and pass their checks: the B8 and B9 up into the Troodos, four broad roads, three lanes, and streets in Limassol, Nicosia and Paphos. Each took 1 to 4 minutes and 0.6 to 1.4 GB of memory. **None has been driven in the game yet.**

The north isn't in it. The laser survey went no further than the buffer zone, and what the heights' tiles show beyond it is the 30 m model.

| | From |
|---|---|
| Heights | the Department of Lands and Surveys' laser survey of 2019, 1 m apart, over all of the south but one square north of Athienou, read from Mapterhorn's tiles. Their zero is the sea's: in six places tried they're within 0.7 m of the 30 m model's |
| Everything else | as in Britain: OpenStreetMap, ESA WorldCover and Copernicus GLO-30 |

Licences are in `docs/data-sources.md`, "Cyprus". Coordinates are in WGS 84 / UTM zone 36N (EPSG:32636). The tiles have the ground at its true place, so nothing is put right as Britain's is.

## Its rules of the road

Cypriots drive on the left. Roads are marked and signed much as Britain's (`core/road_rules.CYPRUS`), but in kilometres an hour: 50 in towns, 80 outside them and 100 on motorways ([europa.eu](https://europa.eu/youreurope/citizens/travel/driving-abroad/road-rules-and-safety/cyprus/index_en.htm)). Its own manual of lines isn't published in a form that can be read, so their lengths are Britain's.

## What grows and stands there

- **Woods** (`woods.MEDITERRANEAN`): pine on the hills, with evergreen oak, olive and carob, each drawn as the nearest tree the game has. Pines and planes in towns, and palms too in those by the coast.
- **Ground:** straw all year (`grass.MEDITERRANEAN`), with low bushes through it and grey rock in cuttings. It's green for a few weeks in spring, which isn't drawn.
- **Vineyards and orchards** in rows where OpenStreetMap maps them, as in every country built this way.
- **Houses:** rendered walls, some of buff stone, with flat roofs behind a parapet or red tiles, and rendered blocks of flats. The shares are estimates.

Street signs have a name's Latin letters, from OpenStreetMap or spelt out by ELOT 743 (`core/latin.py`). The real ones are in both alphabets, but the sign font has no Greek.

## Race tracks

Two are in the catalogue by name (`providers/venues/catalogue.py`, `docs/race-tracks.md`): Achna's speedway (1.98 km, no pit lane) and the Daytona kart track by Nicosia (1.07 km). Both are raced clockwise. They're built and looked over, and not driven yet.
