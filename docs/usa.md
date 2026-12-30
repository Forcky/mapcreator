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

## Race tracks

Sixty-four are in the catalogue by name (`providers/venues/catalogue.py`, `docs/race-tracks.md`), and the page offers each once the country is on. Until then their job files are in `examples/`. Daytona's oval, Bristol and Laguna Seca have been driven in the game (29 and 30 Dec 2026): cars stand still on the banked grids of the two ovals, and races of six finish on all three. The others are built and looked over. Laps are as built.

| | |
|---|---|
| California | Laguna Seca (3.60 km), Sonoma (4.05 km), Thunderhill East (4.61 km, and by the hill's bypass), Willow Springs (3.95 km) and Chuckwalla (4.31 km) |
| Pacific north-west | Portland (3.16 km, and without its chicane), Pacific Raceways (3.63 km) and The Ridge (3.91 km, and with its chicane) |
| Mountains | Utah Motorsports Campus (7.21 km, and its outer and east courses) and High Plains (4.10 km, and its north course) |
| Middle | Road America (6.44 km by the Kink, and by the bend), Mid-Ohio (3.65 km), Indianapolis' road course (3.91 km), Brainerd (4.81 km), GingerMan (3.44 km, and as it was before 2010), Putnam Park (2.84 km) and Hallett (2.83 km) |
| South | Circuit of the Americas (5.50 km, and its short course), Road Atlanta (4.09 km, with the motorcycles' and the short course), Barber (3.72 km), Sebring (5.86 km), Daytona's road course (5.72 km), NOLA (4.44 km), Carolina Motorsports Park (3.67 km) and NCM Motorsports Park (5.00 km) |
| East | Watkins Glen (5.47 km, and the short course), Virginia International Raceway (5.26 km), Lime Rock (2.37 km, and by either chicane), Summit Point's main circuit (3.22 km) and Shenandoah (3.38 km), New Jersey's Thunderbolt (3.50 km) and Lightning (3.00 km), and New Hampshire's road course (2.58 km) |
| Old laps | Watkins Glen's first circuit of 1948 to 1952, on public roads through the village and up round the gorge (10.45 km) |
| Street circuits | Las Vegas' Strip (6.19 km), Long Beach (3.23 km), St Petersburg (2.89 km) and Detroit (2.65 km) |
| Ovals | Daytona (4.01 km), Talladega (4.30 km), Indianapolis (4.07 km), Pocono (4.06 km), Michigan (3.24 km), Charlotte, Texas, Las Vegas, Kansas and Homestead-Miami (2.36 to 2.48 km), Nashville Superspeedway (2.11 km), Darlington (2.10 km), Gateway (2.04 km), New Hampshire, Phoenix, Dover and Milwaukee (1.66 km), Iowa (1.43 km), Richmond (1.18 km), Raceway Park at Indianapolis (1.07 km), Nashville's Fairgrounds (0.92 km), Bristol (0.85 km), North Wilkesboro (0.84 km) and Martinsville (0.83 km) |
| Hillclimbs | Mount Washington's Auto Road (12.0 km, up 1,430 m) and Giants Despair (a mile, up 198 m) |

**The ovals' banking is read from the ground.** The 1 m heights show it as it's published: 31 degrees at Daytona with 18 on the front straight, 33 at Talladega, 26 to 28 at Bristol. Milwaukee's is the exception: 9 degrees as published, about 4 in the heights, and the road goes by the heights. `docs/race-tracks.md` ("Banking") says how the road is kept to the middle of it. How wide each is was read from them too. The concrete wall and fence round the outside are ours, a metre from the road's edge.

Left out so far: Atlanta's oval (rebuilt steeper in 2022, and the heights are from before), Thompson's road course (its one-way arrows in OpenStreetMap disagree), Palmer (a gap in its lap there), Pittsburgh (closed), Blackhawk Farms (its pieces don't close into the published lap), Buttonwillow (not looked at closely yet), and the Pikes Peak hillclimb (no 1 m heights over part of its road).

Also left out, as nothing measures the ground there every metre: Chicagoland, Rockingham and Miami's street circuit round the stadium.

**Street circuits are built as they stand for the race:** concrete walls and a debris fence line the whole lap, about 2 m from the road on the straights and further back at the bends (our estimate, as the distances aren't published). The road under them is the street as it's mapped. Seaside Way at Long Beach runs under the convention centre; it's built open to the sky. North Wilkesboro comes out shorter than NASCAR's 0.625 miles, and even its outer wall is only about 910 m round.

Where OpenStreetMap doesn't say which way a lap goes: Willow Springs' is matched to the operator's description of its bends, Chuckwalla is driven both ways, and nothing found settles NOLA's and Lightning's. Hallett goes anticlockwise, the way its bends are numbered.

## What isn't drawn

- Each State's own signs, and the shields with a road's number.
- Rumble strips, and the grooves down the middle of a winding road.
- Ranch fences and gates that aren't mapped.
- Boxes for letters at the roadside.
- Saguaro and other tall cactus.
- Yellow lines at the left edge of a one-way road, which are white here.
