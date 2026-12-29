# The United States

For now a road there is built from a job file only, as in Britain (`docs/britain.md`, which says how a country is filled in and what offering one takes). It's the lower 48 states: Alaska, Hawaii and the territories aren't in it. `regions/usa.py` is most of it. They drive on the right, which `core/keep_right.py` explains.

Thirty-five roads were built, in all ten zones below, and pass every check, none driven in the game yet. Fifteen are well known, among them the Tail of the Dragon, Going-to-the-Sun Road, the Beartooth, Independence and Million Dollar highways, Big Sur, Mulholland Highway, Angeles Crest, Utah's 12, the Kancamagus, Skyline Drive and Texas's Twisted Sisters. Two are by the race tracks at Watkins Glen and Lime Rock, and eighteen are lanes, streets and main roads picked at random. They took 28 seconds to 2 minutes 40 each and 0.6 to 2.6 GB of memory.

It's too wide for one plan, so it's ten, UTM zones 10 to 19, and a road takes the one its middle is nearest the middle of. Each reaches a degree into its neighbours, so only a road over 90 km long might fit none.

## Heights

The U.S. Geological Survey's, both read from Mapterhorn's tiles (`providers/usgs.py`):

- **1 m**, from laser surveys, over 88% of the land.
- **10 m**, a model of the ground, everywhere else: most of Oregon, north-east California, central Idaho, south-east Montana, the Mojave, north-east Arizona, central North Carolina and some of Colorado's mountains. It stands in for the 30 m model other countries fall back on, which is of the treetops.

The tiles fill the first with the second and don't say so. `scripts/make_usa_cover.py` wrote where the surveys end into a table of 2.5 km squares.

The heights are in the American datum, which the tiles take for GPS's. That puts them 1.1 to 1.6 m off, but OpenStreetMap's roads aren't quite where GPS has them either: measured along the roads of ten areas, the two lay 0.75 m apart in the middle, and moving the tiles by the datum's shift left 0.84. So nothing is moved.

## Rules of the road

From the Manual on Uniform Traffic Control Devices. `core/road_rules.py` has the figures and says which parts are guesses.

- **Yellow down the middle, white at the edges.** Where drivers can't see far enough to pass, the line on their side is unbroken, and on a winding road both are. A road of four lanes has two unbroken ones all along, and a lane both ways turn from has dashes on its inside.
- **Side roads stop.** Each has a STOP sign and a white line, unless the map has another sign there, traffic lights, or a one-way street that only leaves the route. The manual leaves which ones to an engineer, so that's a guess.
- **SPEED LIMIT boards** in miles an hour, where OpenStreetMap has the limit.
- **No marker posts.** Only motorways must have them.
- **Yellow bend boards** with black arrows, green street names, and RAILROAD CROSSING on a white cross.

Hardly a road there has its width mapped. `core/usual_roads.py` has them as wide as the design guides say, 5.2 to 7.3 m.

## Woods, ground and houses

They go by where the middle of a road is, by rough lines of ours round seventeen parts of the country, and the east for the rest. Shares and shapes are estimates.

- **The east:** oak and maple with some pine, spruce among them from the Adirondacks to Maine, and pine from east Texas to Virginia. Boarded and brick houses under low roofs of shingles.
- **The Rockies:** spruce, pine and aspen, sagebrush in the valleys, and short grass and rock above the last trees, which stand at 3,450 m in Colorado and 2,050 m in Glacier.
- **The Pacific north-west:** fir and spruce.
- **California and Texas:** straw all summer under evergreen oaks, thick scrub on California's hills, and redwoods by its coast.
- **Utah and Arizona:** juniper and sagebrush over red earth, with ponderosa pine on Arizona's rim.

**Much of the country's woods and scrub are on no map.** OpenStreetMap has them round some towns and not in whole national forests. Where it has nothing, ESA's satellite map says what's forest, scrub, crops, town or bare rock (`regions.mapped.Country.unmapped_woods`).

## What isn't drawn

- Each State's own signs, and the shields with a road's number.
- Rumble strips, and the grooves down the middle of a winding road.
- Ranch fences and gates that aren't mapped.
- Boxes for letters at the roadside.
- Saguaro and other tall cactus.
- Yellow lines at the left edge of a one-way road, which are white here.
