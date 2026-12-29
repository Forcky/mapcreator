# Canada

For now a road there is built from a job file only, as in Britain (`docs/britain.md`, which says how a country is filled in and what offering one takes). `regions/canada.py` is most of it, and it shares much with the United States (`docs/usa.md`). They drive on the right, which `core/keep_right.py` explains.

Thirty-eight roads were built, and pass every check, none driven in the game yet. Twenty are chosen ones, among them the Cabot Trail, the Sea to Sky and Duffey Lake roads, Malahat Drive, the Kootenay and Kaslo roads, Gaspé's coast and the Chic-Chocs, Charlevoix, the Laurentians, Muskoka, Peggy's Cove and Mont Royal. Eighteen are lanes, streets and main roads picked at random, in British Columbia, Ontario, Québec and the Maritimes. They took 26 seconds to 3 minutes 26 each and 0.7 to 1.8 GB of memory.

It's too wide for one plan, so it's UTM zones 7 to 22, and a road takes the one its middle is nearest the middle of. **Québec has zones of its own**, because its signs and lines differ. A road wholly in Québec takes one of those, and a road over its border takes one of the country's.

## Heights

Natural Resources Canada's, read in part from its open data bucket (`providers/nrcan/heights.py`):

- **1 m**, from laser surveys, over about a fifth of the land and most of its roads. Southern Ontario, southern Québec, New Brunswick and Nova Scotia have nearly all of theirs. British Columbia's surveys follow the valleys.
- **2 m**, the same surveys and some more, in the gaps of the first. The river road through Charlevoix has a fifth of its length at 1 m and all of it at 2.
- **30 m**, a model of the ground with the woods and houses taken off, everywhere else. Its makers give an error of 5 m in woods and 1.6 m in the open.

A road over a mountain pass is often part one and part the other: the Duffey Lake road has a survey along a quarter of its length. Any road with a tenth or more surveyed is built from both. The 30 m parts are moved to meet the survey at its ends, and smoothed as a road on 30 m heights is.

The heights are in the Canadian datum, 1.2 to 1.6 m from GPS's. Nothing is moved, as in the United States, where moving them fitted the roads no better.

## Rules of the road

From Ontario's, Alberta's and Québec's manuals. `core/road_rules.py` has the figures and says which parts are guesses.

- **Yellow down the middle, white at the edges**, as in the United States, but with dashes of 3 m and gaps of 6. A line is unbroken for drivers who can't see far enough to pass.
- **Which roads have a centre line** goes by traffic in most provinces. Here it's those 5.9 m wide or more.
- **Side roads stop.** Each has a STOP sign and a white line, unless the map has another sign there, traffic lights, or a one-way street that only leaves the route. That's a guess.
- **MAXIMUM boards** in kilometres an hour, where OpenStreetMap has the limit.
- **Few words on signs.** A give way sign, a no entry sign and a railway's cross have none.
- **No marker posts.** Yellow bend boards with black arrows, and green street names.
- **In Québec**, the stop sign says ARRÊT, bend boards are white on red, lines are 12 cm wide instead of 10, and lanes are a little narrower.

Hardly a road there has its width mapped. `core/usual_roads.py` has them a little under what the provinces' design guides ask of new ones.

## Woods, ground and houses

They go by where the middle of a road is, by rough lines of ours round eight parts of the country, and the northern forest for the rest. Shares and shapes are estimates, after the Canadian Encyclopedia's forest regions.

- **The Pacific coast:** hemlock, fir and cedar.
- **British Columbia's mountains:** spruce, pine and aspen, with rock above the last trees, at 2,250 m in the south and 1,200 m in Yukon. Its dry valleys have ponderosa pine and sagebrush.
- **The prairies:** aspen and grass.
- **Ontario to Gaspé:** maple and birch with some pine and spruce, brick houses in Ontario and boarded ones in Québec.
- **The Maritimes and Newfoundland:** spruce and fir with birch.

Where OpenStreetMap has no woods, ESA's satellite map says where they are, as in the United States.

## Race tracks

Fourteen are in the catalogue by name (`providers/venues/catalogue.py`, `docs/race-tracks.md`), and the page offers each once the country is on. Until then their job files are in `examples/`. All are built and looked over on 1 m heights, and **none has been driven yet.** Laps are as built.

| | |
|---|---|
| Ontario | Canadian Tire Motorsport Park, which is Mosport (3.95 km), Calabogie (4.99 km, and its east course) and Shannonville (3.84 km) |
| Quebec | Circuit Gilles Villeneuve (4.36 km), Mont-Tremblant (4.24 km, with its chicane as another layout, and its north course), ICAR (3.32 km), Sanair's tri-oval (1.30 km) and the streets of Trois-Rivières (2.42 km) |
| West | Area 27 (4.82 km), Mission (2.21 km), Vancouver Island (2.32 km), RAD Torque Raceway, which was Castrol Raceway (2.68 km), and Gimli (2.15 km) |
| Nova Scotia | Atlantic Motorsport Park (2.40 km) |

- **Two laps are shorter than published.** OpenStreetMap's Shannonville is 0.19 km short of the long course's 4.03, and its Atlantic Motorsport Park 0.17 km short of 2.58. They're built as mapped.
- **Widths are estimates**, 12 m for most: hardly one is mapped.
- **Sanair leans about 5 degrees** in its bends in the 1 m heights, and the road follows them. No published figure was found.
- **Circuit Gilles Villeneuve's grandstands** are put up for the race, so there are none.
- **Trois-Rivières** is a street circuit inside concrete walls and debris fence, all the way round. Where they stand and the road's 10 m of width are estimates.

Left out: Rocky Mountain Motorsports in Alberta (no 1 m heights there yet), Toronto Motorsports Park at Cayuga (its lap in OpenStreetMap is 2.36 km and the published one 3.0), and Toronto's street circuit (not looked at closely yet).

## What isn't drawn

- Each province's own signs, and the shields with a road's number.
- Rumble strips.
- Houses the map doesn't have, which is many in the country.
- Boxes for letters at the roadside.
- Snow in winter.
