# BeamNG.drive, the second game

A build makes a level for BeamNG.drive where the job asks for one (`"beamng": true`): it builds and checks the Assetto Corsa
track first, then makes the level from it as its last stage (`pipeline/beamng_level.py`). The website offers it once the worker
can build it. An Assetto Corsa track is the same to the byte with or without all this.

`scripts/beamng_level.py` makes one by hand from a track that's already built:

```
mapcreator build examples/grasstree_hill_south.json
python scripts/beamng_level.py WORK_FOLDER OUT_FOLDER
```

`OUT_FOLDER/<name>.zip` goes in the `mods` folder of the game's user folder, as it is. The script then checks the level's
files against each other (`core/beamng/check.py`) and says what it found.

**It opens in the game** (version 0.41, 28 December 2026). The files follow the game's public documentation. What that leaves
open was settled by reading how the levels that come with the game are written, and by trying it.

## What it's made from

The writer reads what the mesh, scenery and track stages left in the work folder (`core/scene.py`), so the road, the houses
and the trees are the ones the Assetto Corsa track has. What the track stage adds last, such as the start line and the
spectators, is read back from the KN5s it wrote (`pipeline/beamng_track.py`).

| Part | In the level |
|---|---|
| Ground | One terrain with a height every metre, or further apart for a long road (below). Within 40 m of the road it's the track's own ground, with its cuttings and banks; past 90 m it's the height data, from the source that the road's own heights come from, even where a coast or a survey's edge crosses the map; between, one gives way to the other. |
| Road, verges, kerbs, footpaths, houses | The track's own meshes, as Collada shapes in 500 m squares. A car feels them. |
| Guide posts, signs, letterboxes, bins, benches | They fall over when a car reaches them. A bin or a bench takes a little of its speed (below). |
| Wire fences along paddocks | They go down with their wires where a car drives into them, and take some of its speed (below). |
| Power lines, flagpoles | The track's own meshes too, but a car drives through them. |
| Start and finish | The boards of a rally stage, or a circuit's painted line, grid and start lights. A player starts in the lane where the ordinary track's car waits, from either end, on a race track's grid, in its pits, or at the road's highest point. If that's less than 5 m over the ends, or within 300 m of one, the place is halfway instead. A road of over 4.5 km has more places to start, every 3 km or so, each just before a named road that joins it. |
| Spectators and marshals | Where the track has them. A car drives through them. |
| Street lights | The poles are solid. Each lamp glows and lights the road at night: the game turns them on at dusk and off at dawn. |
| Signs, guide posts' reflectors | They send headlights back, as the real ones do. |
| Grip | Each surface is one of the game's own ground models: asphalt, concrete, gravel, dirt, grass, sand, a race track's ripple strips. Where the track has damp road under wet forest, it's the game's wet asphalt or wet gravel. |
| Timed runs | A lap, or the road from one end to the other, each way it's driven, with split times and three times to beat (below). Each layout of a race track has its own, and its own place to start. |
| Rally stages | On a road of 1.5 km or more with two ends, each way it's driven: the game's own co-driver calls every bend, with the times to beat (below). |
| Races | Against up to 9 computer cars, each way the road is driven, from the ordinary track's own grid (below). Each layout of a race track has its own (below). |
| Number plates | The cars' plates are in the style of the state the road is in, or of New Zealand or Britain (below). |
| Police chases | On a road of 2 km or more with two ends, each way it's driven: three police cars behind you, and the other end to reach (below). |
| Runaways | The same the other way round, on a road of 3 km or more: you're the police, and stop a car that makes for the other end (below). |
| Sky | A few clouds, drawn with the game's own picture. Rain falls when a player turns it on. |
| Trees | Our own tree models with their three levels of detail, as the game's forest. The trunk is solid. A job's lighter trees leave out the same ones here. They're made to move in a light breeze, though on the PC they were tried on no tree does, the game's own neither. |
| Grass | Our own grass pieces, coloured from the ground they grow on, as the game's ground cover. |
| Guard rails, wire ropes | Drawn as the ordinary track's, and felt as one smooth face from the ground to a little over the beam (`core/beamng/guard_rails.py`), so that a car slides along it. As it's drawn, a bumper went under the beam and caught on the posts, and three cars out of three stopped dead there (Snake Pass) †. A concrete barrier is felt as it's drawn. |
| Traffic lights' poles, shelters, parked cars | They stop a car, by the ordinary track's own invisible shapes, and so do gates, goal posts and signs too wide or too tall to fall. |
| Lane arrows, patches, wear | Drawn a hair over the road, and never felt. |
| Side roads | OpenStreetMap's roads in the terrain's square, drawn on the ground. A car can turn off and drive on: nothing is closed. The ground under one has the grip of asphalt or gravel, and no grass grows there. |
| Bridges | The route's own and the ones over it, as on the ordinary track. A side road's bridge is there too, over a creek, a railway or another road: its deck and barriers are solid, and the game's traffic drives over it. |
| Traffic | The route and the side roads carry their lanes and speed limits, and are as wide as they're mapped, for the game's own traffic. Cars keep left, or right where they do, and go one way along a one-way street. |
| Traffic lights | On a track built with cycling lights (`"signals": "cycling"`), they run in the game too, with the same times, and its traffic obeys them. The pedestrians' change with them. |
| Speed cameras | The real ones, where OpenStreetMap maps them, on a pole at the left. Past the limit they flash, and the game says how fast you went. |
| Petrol stations | A car that stops beside a pump can fill its tank, and the game's map shows where they are. |
| Parked cars | The car parks' empty bays are places for the game's own parked cars, beside the ones the track has. |
| Street names | The game's small map says which street you're on. |
| Water | The game's own, for the track's ponds, lakes, rivers and the sea: a car floats, stalls and gets wet in it. A lake is whole, also past where the ordinary track's water ends, and falls away to 2 m from its shore. The lakes further out, which the track has in its far ground, are water too. A side road through any water stays dry: it lies 0.3 m over it at least, and so does its bridge. Only a ford is wet, and an old road that a lake drowned more than 3 m deep. No grass grows on its bed. |
| Far hills | The track's far ground outside the terrain, out to 40 km. |

Left out: the closures and tape across side roads, the police cars, and the invisible walls along the road's edges and at its ends.

## Size

A road of any length and shape fits, up to about 65 km from one side of its map to the other. The game's terrain is a square
with a power of two posts a side, and its largest with everything working has 4096. So the longer the road, the further
apart the posts (`ground.fitting`):

| The road spans up to | Metres between posts | The track's own ground lies over the terrain |
|---|---|---|
| 4 km | 1 | nowhere: the terrain has its shape |
| 8 km | 2 | within 30 m of the road |
| 16 km | 4 | within 70 m |
| 32 km | 8 | within 160 m |
| 65 km | 16 | everywhere it reaches, some 300 m |

Posts more than a metre apart are too coarse for the cuttings, banks and ditches beside a road. There the ground meshes of the
Assetto Corsa track are laid over the terrain, as shapes a car feels, as far out as they're the finer of the two
(`ground.OWN_GROUND_M`). The terrain goes down by just as much as it takes for them to lie 5 cm over it everywhere
(`ground.sunk`), so the grass that grows on it stands through them. Where they end, their edge goes down under the terrain.
Past them its heights come from the track's far ground, so a long road needs no height data that the track didn't read already.

| Made on 4 processors | Road | Time | Memory | Download |
|---|---|---|---|---|
| Central Hobart | 2.3 km | 37 s | 1.1 GB | 45 MB |
| Grasstree Hill Road, whole | 12.8 km | 89 s | 2.1 GB | 102 MB |
| Lyell Highway | 63 km | 113 s | 3.2 GB | 154 MB |
| Old Windsor Road, Sydney, with 2,700 km of side roads | 17.9 km | 343 s | 3.3 GB | 127 MB |
| Right through Sydney, with 20,000 side roads | 45.3 km | 642 s | 3.9 GB | 198 MB |

The biggest steps (the terrain, the side roads' houses, the trees) take up to a gigabyte more than they keep, so what each frees
goes back to the system as it ends (`memory.give_back`). Without that the last one took 4.1 GB, and held it to the end, when the
level's own files are there twice, as they are and in the zip: a build server may keep those in memory too. Right through Sydney the most is
4.1 GB with them.

With a post every metre, the road and its verges lie over the terrain, which is sunk under them (`ground.heights`): 3 cm at the first post in from
their edge, then 15 cm, then 30 cm. Past the edge it's the track's own ground, lowered by
just what it takes to stay under the verge (`ground.sunk`). Where only the height data has any, the first post outside is never higher than
the verge would be there, carried on that far; otherwise a bank that rises straight from the verge comes up through it in a jagged line.
Beside the track's own ground that left hollows: 40 cm inside a corner of Queen Street in Auckland, and a wheel fell in †. Measured on Grasstree Hill Road at
480,000 points, the ground comes through the road nowhere, and through the verges at one point in 10,000. In the game, the first
thing a wheel meets is within 7 mm of the road's height.

The verges are a mesh, where the game grows no grass, so their picture is tinted towards the ground beside them.

## Timed runs

`core/beamng/timed_runs.py` makes one of the game's own "time trial" missions for each way the road is driven, so it's on the
game's map like any other, and keeps the player's times. A road has a split time about every 2.5 km (9 at most), a circuit its
line and two sectors. A car that needs rescuing goes back to the last gate it passed.

The three times to beat are set against the ordinary track's fastest driver, whose speed at every point is already worked out
(`core/ai_line.py`): 1.15 times that for gold, 1.35 for silver and 1.7 for bronze. That's our choice. Nobody has driven against
them yet.

## Rally stages

`core/beamng/rally.py` makes one of the game's own "rally stage" missions for each way a road is driven. The car starts from the
line, crosses the finish and stops at a stop control 200 m past it. Where the road ends sooner than that, the finish comes earlier.
The times to beat are worked out as a timed run's are.

The game's co-driver has recorded words for its notes, and measures a bend itself: the way it goes, a number for how tight it is
(1 the tightest, 6 the fastest), how long it is, and how far to the next. It measures along a line down the middle of the road,
between two points that each note gives. So what the track adds is where every bend starts and ends, and what that line doesn't
say:

- a hairpin (a turn of 125° or more), a square bend, one that tightens or opens on the way, one over a crest;
- a warning before a 1 or a 2 that comes after 200 m or more without a bend;
- a crest, a bridge, a tunnel, and where the asphalt ends or starts again;
- the finish, and "to stop", which ends before the stop control: the game's road ends there.

A bend starts and ends where it's 0.4 times as sharp as at its sharpest, and leaves no more than 15% of its turn out at either end:
a long bend that slowly tightens is called from its start. One that eases a good deal on the way, or at all between two parts of
which one is twice as tight, is called as two: the game has one number for a bend, and it would fit neither. One that turns less
than 11° isn't called. That makes a note for every 113 m on Dyers Pass Road, 134 m on Macquarie Pass and 200 m on the south
side of Grasstree Hill Road; the game's own stages have one for every 67 to 122 m.

## Races against the computer

`core/beamng/races.py` makes one of the game's own "AI race" missions for each way the road is driven: laps on a circuit, once from
end to end on a road. The computer's cars are copies of the player's own, 3 of them unless the player picks another number. They start
from the ordinary track's grid, with the player last, and there are stars for third, second and first.

The game's cars have no racing line of ours. They follow the level's roads from gate to gate by the shortest way, so there's a
gate about every 180 m (60 at most): between two gates that near, no side street is shorter than the road itself.

A car's speed in a bend, and how near the road's edge it goes, are set by two numbers. With those in the middle of the game's own
races (0.9 and 1), every car ran wide on Grasstree Hill Road, whose half is 3.2 m: the second number says how much of the last
1.5 m before the edge a car uses, so at 1 its line is the edge. At 0.7 and 0.6 all three finished 12.5 km without leaving the road,
at 113 km/h on average. On a road that narrow the grid's cars stand nearer the middle than the ordinary track's do, as their outer
wheels would be over the edge line.

A race track's other layouts have races too. Where a layout leaves the main lap (the bus stop at Symmons Plains, a short circuit's
link), its own stretch is in the level as one more unseen road that starts and ends in the lap's middle, and the race has a gate on
each such stretch, or the computer's cars would stay on the main lap. A stretch that two layouts drive in opposite directions, as at
Queensland Raceway, is open both ways. A layout that takes part of the main lap the other way has no race, as the lap is a one-way
road to them.

## Police chases

`core/beamng/escape.py` makes one of the game's own "evade" missions for each way a road of 2 km or more is driven, but for a race
track's laps. The player starts 50 m down the road with three police cars behind, the first 14 m back, and gets away by stopping in
a circle at the other end. The police win by holding the player's car still. They're the game's own cars, driven by it: they follow
the level's roads, side roads too, and may close the road ahead. So a chase needs no more of us than the places, the words and the
times to beat, which are longer than a timed run's. There are stars for getting away, for a silver or a gold time, for little
damage, and for what the game calls a perfect escape.

### A runaway to stop

`core/beamng/runaway.py` makes the game's other kind, "chase", for each way a road of 3 km or more is driven. The player is the police,
in one of the game's police cars or their own (with the wheel on the right where cars keep left), and a car 120 m ahead makes for the other end of the road as soon as they move †. They win
once both have all but stood within 20 m of each other for five seconds. So it has to be blocked, spun round or run off the road. One
firm push mostly does it: the limit for its damage is the one nearly all of the game's own have, and a push at 30 km/h or a graze
along a guard rail goes past it †. It gets away at the other end, or 400 m ahead of the player, and slows a little when they fall
behind. On Great Ocean Road it ran 3.9 km at 58 to 129 km/h without a scrape †. The times to beat are shares of what a fast driver takes to the
other end, or of 400 s on a long road.

## Deliveries

`core/beamng/deliveries.py` makes one of the game's own "delivery" missions for each way a road of 2 km or more is driven, but for a
race track's laps. A truck and its trailer stand coupled near one end, on the first stretch that's straight and even for their whole
length, and the load has to reach the other end. Where there's a petrol station by the road, 2 km or more along it, it's a tanker of
fuel for the furthest one instead.

- The vehicles are the game's own, by name alone. The heaviest that gets along is picked, by the road's tightest bend, its steepest
  climb over 100 m and its width: a lorry of 34 t (bends of 25 m, 7 %, 6.5 m wide), one with two containers (16 m, 10 %, 5.5 m), or
  a car with a small trailer. A lorry swings out round a tighter corner where the road is wide enough. These limits, and the times to
  beat, are estimates.
- It's there once every piece of the load has been near its place for a second †: within 8 m, or more where it's fast enough to go past
  in less, up to 20 m. There's no need to stop. A one-way stretch may be 2.6 m narrower.
- How long a driver takes is worked out from the rig's power and weight, the climbs and the bends (`seconds`). Gold is 1.15 times that,
  silver 1.4 and bronze 1.8, and there's no limit.
- `vehicles.prefab.json` beside the mission's `info.json` lists the two, one JSON object a line. A vehicle's own axes run to its left,
  back and up. A trailer stands where the game has it once it's coupled, read for each pair, or the two wouldn't meet †.

## Drift zones

`core/beamng/drift_zones.py` picks up to four stretches of a road, each at most 350 m, that turn 200 degrees or more in bends tighter
than 150 m: a hairpin and a bend, say. The game scores a slide through one, from either end. Each is a folder in the level's
`driftSpots`, which the game finds by itself. A town's straight streets have none.

- It lies between two boxes across the road, and starts when a car goes in through one sideways. So they're 10 m inside its first tight
  bend and its last, where a slide is under way, and not on the straight before †. Orange paint across the road shows where.
- Leaving the road by more than 8 m, stopping or turning round ends it.
- Gold is 25 points a metre, about the middle of the game's own zones, silver half of that and bronze a quarter †.

## Bus routes

`core/beamng/bus_routes.py` makes a route each way along a road with three real bus stops or more on that side, for the game's own
bus. The stops are the ones the track has, from OpenStreetMap, by their names: Canterbury Road's route calls at "Canterbury Rd at
Park St" and goes to Canterbury Station. A stop within 150 m of the last is passed by, a route has twelve at most, and there's none
against a one-way street. The game's bus has its doors on the right, so where cars keep left they open to the road.

## Road names and limits on the screen

The game shows a street's name on its map alone, and a speed limit nowhere in free roam. So each level brings a small app of its own
(`core/beamng/road_app.py`): the name, the number and the speed limit of the road the car is on, side roads too, with an amber edge
when the car is over the limit. A player adds "MapCreator Roads" once from the game's list of UI apps. It reads the level's
`road_names.json` and where the car is, and changes nothing. A side road's limit is the mapped one, or a town street's usual 50.

## Posts and signs that fall over

A guide post or a sign's post is made to give way when a car hits it. The game has nothing for that among its scenery: what breaks
is a vehicle of its own, and a road has a thousand posts. So each of them stands in the level by itself, as an object that nothing
collides with, and the level has a script (`core/beamng/loose.py`). At each frame it looks for posts that a car has reached, the game's
traffic too, and lays them down ahead of it with the game's own sound of plastic or metal. They come to lie on the slope of the
ground there, and stand up again when the player's car is reset. The car itself isn't slowed or bent by a post.

Bins, benches, post boxes, phone boxes and picnic tables tip over too, over an edge, so that they lie on the ground and not half in
it. It's the nearest of their own four sides: a phone box hit at its corner came to rest on one, up to 1.5 m high. They take some of the car's speed: a bin 5%, a bench 8%, a phone box 16%. That's what's left when one of 150 kg for each cubic metre
of its box goes on with a car of 1.5 t. Both weights are our own guesses.

What hangs together is one thing, with what stands within 3 cm of it: a post, its reflector, its board. Anything wider than 2.6 m,
taller than 4.2 m or not on the ground, such as a sign on a traffic light's pole, stays as it was. Things made alike share a shape: Macquarie
Pass has 1,531 of them, of 22 kinds.

### Wire fences

The fences along paddocks (`core/fences.py`) go down the same way (`core/beamng/wire_fences.py`): the posts on both sides of the car are
laid over, square to the fence, with the four wires between them, and the wires beside slant down to them from the posts still up.
Each bay takes 12 kJ off a car of 1.5 t, which is our own guess: 0.5 m/s at 60 km/h, and half of what it has below 17 km/h. A
post at a fence's end that a stay leans on stays up, and so do the bays an opening for a side road was cut through.

Grasstree Hill has 1,900 posts with four wires between each two, too many to be objects of their own. So a fence stands in pieces of 8
bays, about 40 m, a shape each. Once a car reaches one, the script puts that piece away under the ground and makes its posts and wires
out of three small shapes, which it can move. When the player's car is reset they're taken away again and the piece comes back.

## Number plates

A car that has no plate of its own takes the design that goes by the level's name, and the game's traffic has none of its own. So each
level brings one, beside it in the zip: `vehicles/common/licenseplates/<level>/licensePlate-default.sktemplate.json`
(`core/beamng/plates.py`). It's a file of words and numbers, and the game draws the plate from it. The letters, digits and colours follow
the ordinary plate of each Australian state and territory, of New Zealand and of Britain today, with the state's name and without its
slogan or badge. The numbers are made up, and after the first letter have no vowels, so that none spells a word. Another country's
cars have a plain white plate.

The game's cars have two sizes of plate, 305 x 152 mm and 520 x 110 mm. An Australian one is 372 x 134 mm, so it's laid out again for each.
A design is the same at both ends of a car: a British one is white at the back too.

With the game's option to skip making plates on (`SkipGenerateLicencePlate`), every car has a white plate that says BEAMNG, whatever
the level brings †. On the test PC it was on, probably from the lowest picture settings.

## Joined roads

Roads joined in one track ([joined-roads.md](joined-roads.md)) make one level, where they gain most: the game's traffic turns from one
onto another, and nothing ties a player to one of them. `pipeline/beamng_network.py` leaves each road with the country that's
nearest to it, by the joined track's own rules, and the level is then made of all of them as it is of one road:

- one terrain, with no seam to hide where two roads' grounds meet;
- the mapped roads round them all, and an unseen way from the middle of each road to where the next begins, so that the game's small
  map and its traffic have them as one network;
- a place to start at each end of each road, and each way along it a run against the clock, a rally stage and a race. The joined
  Assetto Corsa track has a layout a road, one way. So once that's made, each road's own track is made again with both ways
  (`network.run`), from the same meshes.

## Where cars drive on the right

Such a road is built in a mirror, as one that's driven on the left ([alps.md](alps.md)). `core/beamng/turn_over.py` turns each file
of its level over as it's written: x of every place, the way each thing faces, each triangle's corners, the terrain's rows, and the
lanes to the left and right of a road. A tree's shape stays as it is, turned the other way about its trunk. A new list of numbers
in a level's files has to be told there whether it's a place, or the build stops.

## Seasons

The game has none: all a player can pick is a date, which moves the sun. So a level is drawn in one season (`core/beamng/seasons.py`),
the one the job asks for (`"season": "winter"`) or `--season` says, and has a day in it as its date. Everything comes from the rules
the ordinary track follows by the game's date:

| | Date | What changes |
|---|---|---|
| Summer | 15 January | Nothing: it's how every track is built. |
| Autumn | 1 May | Planes, elms, poplars and willows have turned. Grass that's green again after the summer is. |
| Winter | 15 July | The same trees stand bare. Snow lies on ground, roofs and hills as high as it does there in July (`core/snow.py`), in patches at first and whole further up, and on the leaves of the trees above it. |
| Spring | 15 October | Leaves are back, grass is green, and the highest ground still has snow. |

The road is drawn cleared, and grips as it does in summer. Ground that's mostly or wholly under snow is the game's `SNOW`, which
has about half the grip of grass. Among snow the game's rain slider brings snow instead of rain. How the snow lies and how the leaves turn are
estimates, as they are on the ordinary track.

## Pictures

A material names a picture `x.color.png`, and the file is `x.color.dds`. The game would make that from a PNG itself the first time
it loads the level, with a stand-in on everything until it has, so the documentation asks for the DDS to be shipped.
`core/beamng/dds.py` writes it as the game does: BC7 for colour, BC4 for one number a pixel, BC5 for normals, each with every
smaller size. The ground's pictures stay PNGs: the game puts all of a level's together itself.

### From above

The game's menus show a picture of a level, of each place to start and of each mission, and its navigation screen lays one under its
roads, in free roam and in the cars that have such a screen. We draw them all from above, from the level itself
(`core/beamng/from_above.py`): the ground in the mean colours of its materials, shaded by its heights, then water, roads, roofs and
trees. The road is in amber, with a green dot where a run starts and a red one where it ends; a place to start has an arrow the way
the car faces. The navigation's, `art/navigation.png`, is the whole terrain at 2,048 pixels a side, dull and at under half the brightness,
as the game draws white and sand-coloured roads over it. North is up. A level can be given another picture for its menus (`picture`).

## Licences

- **The game's terms** let players make levels and share them free of charge. They don't allow the game's own files to be
  passed on. A level from here has none: every shape and texture is ours. It only names things the game has, such as its
  ground models (`ASPHALT`, `GRASS`) and the pictures its clouds and its water are drawn with.
- **The name** is used to say which game a level is for. We don't use its logo, and `ATTRIBUTION.txt` says we have nothing to
  do with its maker.
- **OpenStreetMap:** `centreline.geojson` and `side_roads.geojson` go with every level under the ODbL, and with those that have them the
  track's `combined_data.geojson` and `power.geojson`. `check.problems` looks that each file `ATTRIBUTION.txt` tells of is there.

## The formats, and where they're from

From [documentation.beamng.com](https://documentation.beamng.com/), read in December 2026. What's marked † isn't there: it's
how the game's own levels do it.

- **Axes:** z is up and y is north, in metres. `core.beamng.from_ac` turns our axes; it's a rotation, so triangles keep their
  winding.
- **`theTerrain.ter`, version 9:** a byte of version, four of size, the heights (two bytes a post), the layers (one byte a
  post), then the materials' names, each after its length in one byte †. The first row is the south edge. A height in metres
  is the stored one times `maxHeight` over 65,536.
- **`main/.../items.level.json`:** one JSON object a line. A `SimGroup` loads the folder of its name.
- **Materials:** version 1.5. A terrain material needs all fifteen of its pictures, and each must have exactly the size the
  level's texture set gives.
- **Collada:** `base00/start01`, then meshes whose names end in the height in pixels they're drawn from. `Colmesh-1` is felt
  and not seen. An empty `bb_autobillboard<pixels>` in `base00`, before `start01`, asks for the far picture of a tree †.
- **Far pictures of a tree** (`core/beamng/billboards.py`), all measured in the game †. They're beside `<shape>.dae`, and no older than
  it, or the game draws its own: on a map's first load, with the empty part of some of them solid, which showed as dark squares on
  the far hills. `<shape>.dae.asset.json` says how many there are: ours has 16 round the tree, of 128 dots a side.
  - They go left to right, four in a row, then down. The first is seen from the shape's +x, and the next from further round towards +y.
  - Each is a square as wide as the box round all of the shape's details is from corner to corner, with that box's middle in its own,
    seen without perspective.
  - `<shape>.dae.imposter.dds` is DXT3: the material's own colours, unlit, solid or empty. The colour runs on into the empty part.
  - `<shape>.dae.imposter_normals.dds` is DXT5: a normal's part to the right in the alpha and its part upwards in the green, both
    from 0 for -1 to 255 for 1, and 128 where it's empty.
    A leaf that's seen from behind keeps its normal as it is.
  - Our smaller sizes keep as much of a tree solid as the first has, or a pine would be a bare trunk from afar.
- **`rotationMatrix`** goes column by column: where the object's own x, y and z axes point, one after the other †. A car's front
  is its start's own -y †.
- **`GroundCover`:** a list of `Types`, one object a kind of plant †.
- **`collisionType`:** `Visible Mesh Final` for a shape a car feels as it's drawn †, and none at all for one that's felt by its `Colmesh-1` †. `groundType` in a mesh's material says how it
  feels under a tyre †.
- **`defaultDate`** in `info.json` is the day the game's menu starts a level with, and it counts for more than the sky's own. A level
  without one gets a day in June, with a low sun †.
- **`minimapImage`** on the `TerrainBlock` is the picture under the navigation's roads, as wide as the terrain †.
- **`bigMapTimeOfDay`** in `LevelInfo` is the hour the game's big map is seen at, from 0 at noon to 1. Without it it's the present
  hour, and dark at night †.
- **`TimeOfDay`** needs `"enableStartTimeFallBack": false`; without it the game takes a quarter of a day off the start time †.
- **`region`** in `info.json` is one of the game's own (`asiaPacific`, `europe`, `northAmerica`): a car made for one
  region only is left out of the others' traffic †. **`country`** picks the police: it has its own for
  `levels.common.country.usa`, `germany`, `italy`, `france` and `japan` †. In the United States `turnOnRed` is true.
- **Street lights** are `SpotLight`s with `nightLight` on and `isEnabled` off, as the documentation's page on night lighting has
  them, and shine along their own +y †. A lamp's lens is an object of its own that names its light as its `child`. The game puts the
  light's colour in that object's `instanceColor` at night, and a material with `instanceEmissive` glows in it †.
- **Timed runs** are folders beside the level, `gameplay/missions/<level>/timeTrial/<name>/`, with `info.json`, `race.race.json` and two
  pictures. The documentation gives only the place †. `date`, in seconds since 1970, is what the menu shows and sorts by †.
- **Rally stages** are folders of the same kind, under `rallyStage`, with the line down the road in `rally/drivelineSpline.json` and the
  notes in `rally/notebooks/structured.notebook.json` †. The race has exactly two places to stand, `SS_start_line` and
  `SS_stop_control`, and its last gate is the finish †. A note's six `items` are what's said, in order: a warning, two things before
  the bend, the bend, two things after it †.
- **Speed cameras** (`core/beamng/freeroam.py`) are a `BeamNGTrigger` across the road 27 m before the camera, with a
  `speedTrapType` of "speed", its limit in metres a second as text and the name of a `SpotLight` that flashes †. It counts only cars that
  drive along its own +y †, so a camera has one for each way. It goes off over 1.1 times the limit †.
- **Petrol stations** are listed in `facilities/facilities.facilities.json`, each pump by the names of a `BeamNGGameplayArea`, whose
  `scale` is half its size, and a `BeamNGPointOfInterest` †. A station without `energyTypes` serves any car †. The area is as long as
  it's wide: one that was 0.6 m along the island missed a car 1.6 m beside the pump, on an island 29 degrees off the map's axes.
- **A level's own script** is `mainLevel.lua` beside `info.json`. The game loads it with the level and tells it of the level's start and
  end, of each frame, and of each car that comes, goes or is reset †. A shape is moved with `setPosRot`, then
  `updateInstanceRenderData` where it has `useInstanceRenderData` †. The game's quaternions turn clockwise seen from the tip of their
  axis, and of two multiplied the left one turns first †.
- **Names:** each object of a level has one of its own. Where two of ours would share one all the same, the second gets a number and
  the log says so, as a map is worth more than a tidy name.
- **Metal** has a `metallicFactor` of 0. A guard rail with 0.8 mirrored the sky and was a dark navy in the shade.
- **Snow:** the ground models are `SNOW`, `SNOW_PACKED`, `SNOWBANK`, `SLUSH` and `ICE` †. `Precipitation` with the data block `Snow_menu`
  is snow falling †. The game's rain slider moves the first `Precipitation` it finds, so a level has one or the other †.
- **Bus routes** are listed in `buslines/routes.buslines.json`. The stops, by the names of `BeamNGTrigger`s of the `type` `busstop`, are
  6 by 22 m, in a group that has to be called `busstops` †. The game shows no route without a template in `scenarios/bus/` †.
- **Drift zones** are folders in `driftSpots/`, each with `spot.driftSpot.json` (the two lines, and where the game's map puts a car),
  `race.race.json` (the way through), `bounds.sites.json` (what a car mustn't leave), `info.json` and a picture. A line's `scl` is half
  the size of its box. The game divides by it before it turns the box, so ours lie square with the map and are as long as they're
  wide †. `startDir` is the way in, and `markerObjects` names what in the level shows the line. Ours
  is painted as the lanes' lines are, on a thin shape a little over the road (`_two_lines`): a `DecalRoad` shows on a shape only where
  the shape's `decalType` lets it, even with `overObjects`, and ours let none, or the side roads would be drawn over the route's own †.
- **Objects made while a level runs** †, as the race markers' own script does it: `createObject("TSStatic")`, `shapeName` by `setField`,
  `useInstanceRenderData`, then `registerObject` and only then `scenetree.MissionGroup:addObject`. `setScale` takes a scale for each axis.
- **A push** †: `applyClusterVelocityScaleAdd(node, scale, x, y, z)` on a car, with its `getRefNodeId()`. The game's own scripts pass the scale 0 to
  stand it still, or 1 with a push in m/s, so ours is a push against the way it goes.
- **Bays** are `parkingSpots` in `city.sites.json`, beside the streets' zones. One over 3 m wide or 8 m long isn't used †.
- **Races** are under `aiRace`. The game fills the grid by the numbers in its places' names (`Racer Start 1`...), and with
  `smartStartPlace` puts the player last, so there's a place more than the most cars. A gate over 40 m from any road leaves the
  computer's cars without a way †. `raceFile`, `lapCount`, the three `racerCount`s and the five goals have to be there †.
- **Police chases** are under `evade`, with `start.race.json` for the race †. The police stand at the places named `Police Start 1`...
  and are turned as a race's cars are, but the player's own car is put down by its front, its -y: `playerTransformRot` is the other way
  round †. The end screen compares every goal there is, so each has to be in `missionTypeData`, with a star for it or not †. Without
  a list of vehicles the game takes its own police car †.
- **Runaways** are under `chase`, with no race: `info.json` has all of it. `suspectTransformRot` is by the car's front, as the player's
  is. Its goal is the road's point nearest to `hideoutPos`, and with `hideoutFailActive` it has won there. The end screen reads the
  times, the distances and `minTimeWindow` and `maxTimeWindow` whether there's a star for them or not. The cars on offer are a list in
  `setupModules.vehicles`, each with its `model`, `config` and `configPath`, and without `prioritizePlayerVehicle` the first is chosen.
- **Traffic lights** are `signals.json` and, for the pedestrians', whom the game has no lights for, `signalControllerDefinitions.json`
  (`core/beamng/traffic_lights.py`). A place where cars stop is a point on the road and the way they drive there. Of the lights on
  one piece of road a car obeys the first listed †. A car that rolls over the line as it stops goes on through the red once it's
  further from that point than it's long, sideways too †. So on a one-way street the point is in the middle of the road, and the
  game's cars are given no more than its middle three lanes. A lamp is an object whose `signalInstance` is a light's name. The game sets
  its `instanceColor`, `instanceColor1` and `instanceColor2` to black or white, for red, amber and green, and the material's
  `colorPaletteMap` says by its red, green and blue which lens is which †. Words for colours in a state's `lights` count for nothing but `black` †.
- **A `DecalRoad`** is a picture on the ground, with no grip or shape of its own: a car feels the terrain's material under it, and the
  game's ground cover grows by that material too. So the makers of the game's levels paint asphalt under their sealed roads and
  gravel or dirt under the others †. We do the same (`_under_side_roads`). The terrain's squares are up to 4 m across, so those that
  a road only touches have a twin of their ground without its grass, whose tufts would stand in the road.
- **Trees on side roads.** An ordinary track has only the first few metres of a side road, so its trees keep off no more than that.
  Here the whole road is open: every tree within 1.5 m of its edge is left out. A road up Macquarie Pass had one in its middle.
- **Houses over side roads.** A city has streets that go through a building, and ramps that come out of one. Where the map has the
  street go right through, so does the building (`core/over_streets.py`). A street that a wall still stands across is left out of the
  traffic's map (`_walled`). Others have a house's corner in them, as the map's houses and widths don't always agree. The
  game's cars don't go round it: one was wrecked against such a house in Brisbane. A wide one-way street has fewer lanes for them then,
  as the game spreads its lanes evenly over the width (2 streets there), and one without room for a car in its lane is left out as
  well (8).
- **Streets under bridges.** A bridge's height and a street's come from the same height data, which can have the bridge in it or the
  cutting left out, so a few streets run into a deck's side, one of its columns or an underside lower than a car. They're left out of the
  traffic's map, or have fewer lanes there, in the same way (`_under_bridges`): 11 pieces in the middle of Brisbane, 0.8 km of 822, and
  3 in London.
- **Streets that lead only to a closed one.** The game's cars don't look ahead: they drove down Coronation Drive to a piece that's shut
  and stood there in a heap, eight out of eight. So a one-way street with no other way on is off the traffic's map too, and so is a
  piece of a two-way one under 40 m, with no room to turn round in, back to the last junction with another way (`_ahead_of`): 2.3 km
  in Brisbane, 1.3 in London. That's also so where the two meet only in plan: a ramp in Sydney ended
  3.7 m up in the air, over the closed piece it goes on in.
- **Streets with a step in them.** A bank or a wall that the height data has in a street's way is a step in it, and so was the end of
  a freeway in Brisbane that was drawn on the ground under its own deck: three cars drove on under the deck there and were wrecked on the
  river's bank. The game's cars drive on over the edge. So a side road is left out of the traffic's map where it rises over 36 % and more
  than 1 m between two of its points (`_stepped`): the steepest street there is, Baldwin Street in Dunedin, comes to 35 %. It's 6 of
  Brisbane's.
- **Roads that lead nowhere.** What all that cuts off from the other roads goes with it, as does a piece that the map's edge cuts off, if
  it's under 200 m in all (`_cut_off`): the game puts cars there too, and four stood still on 17 m of Brisbane's Parkland Crescent. It's 50
  roads there. A road that led only to one of those goes too, so both are looked for twice.
- **Short pieces of street.** A piece of a side road under 5 m is left out, but not where it joins two others or the route: a big city's
  streets are mapped in pieces as short as that. Without them a road through London had about 1,000 gaps in the streets round it, and
  383 roads there led the traffic nowhere. It's 155 with them, most of them yards and courts.
- **The foot of a house** (`_feet_down`). Its walls go down to the lowest of the height data round it. What's drawn there can lie lower:
  ground with 16 or 32 m from point to point, or a river's bed. In Brisbane and in London about 55 houses hung over it by more than a
  metre, up to 13, and two on the Great Ocean Road had the sky under them †. Their walls go down into the level's ground now, and
  the bricks on them go on down as big as they were (`_down_the_wall`): stretched, they stood out as blocks †. A chimney and the gable
  of an open roof on posts are walls too, and stay up where they are.
- **Streets between houses** (`core/beamng/narrows.py`). Most streets have no width on the map and get the usual one of their kind. In an
  old village that's often more than there is between the houses: in one in Cornwall the asphalt of 38 of 357 side roads ran into a
  wall, 818 m in all. In a suburb of Hobart it's none, and in the middle of Melbourne 46 of 4,730. So a street without a width of its
  own gives way to a wall inside its edge, and has 0.3 m to it. It moves aside first, neither edge by more than 1 m outwards, as the ground is
  level that far, and then it narrows, down to 2.6 m. In Cornwall 124 m are left, most of them where the street goes through the house, and 20 more
  of the village's streets have traffic. Two lanes between two houses need 3.4 m for the game's cars. The side roads' own file
  (`side_roads.geojson`) keeps the usual widths, as it's OpenStreetMap's. A street gives way to a power pylon's leg, a pole or a
  platform in the same way (`_standing`): three side roads of 6,100 in four cities had a leg or a pole in a lane, and ten of 4,300 in Melbourne
  a tram stop's or a station's platform.
- **Streets beside a step in the ground.** Where a ramp leaves a street at a flat angle and climbs beside it, the map's middle lines are nearer
  to each other than both are wide. The side of the higher one stood up to 2.4 m high in a lane of the other, and the game's cars drove
  into it †. Such a street makes room in the same way (`narrows.steps`), and has fewer lanes where they'd be under 2.3 m. That was 1.8 of
  817 km of the side roads in the middle of Brisbane, and 0.4 of 1,000 km in London.
  A bank that only the track's own ground has, between two posts of the terrain, counts as well (`_seen_ground`): its corner stood
  in the left lane at the end of North Quay, and four cars of ten hit it †. The game makes one point of two that are nearer to each other
  than half the road's width, with the mean of their widths, so a narrow place has its points further apart than that.
  Where a road of more lanes goes on as a narrower one, what stands just past the joint counts too (`narrows.before`): in Hoddle Street in
  Melbourne four lanes became two 3 m before a tram stop, and cars in the outer lane hit the platform's end at 47 km/h †.
- **A road over another.** That goes for the points of two roads as well, one 5 m over the other among them, by the wider one's width and with
  the heights counted. Auckland's Southern Motorway had a junction with a street below it, and a car left it there over the side of the
  bridge †. So the upper one does without that point, or has it a little further along where it bends (`core/beamng/road_map.py`): seven
  roads in a map of Auckland, one in Sydney and four in Brisbane.
- **A railway across a side road.** An ordinary track's cars drive on the ground under its bed. Here the bed is felt, and is up to a
  metre high, so it's left out where a side road crosses it (`ground.parted`), and only the rails lie in the road. A line that goes under a
  side road's bridge is as high as its road where the height data has the bridge in it: it stood up to 0.9 m through both carriageways
  of a trunk road in London. It's left out under the deck there (`_through_decks`).
- **Side roads' bridges** (`core/beamng/side_bridges.py`). The height data has the ground under a bridge, so a road drawn on the ground
  would go down one bank and up the other. The deck runs from the top of one bank to the top of the other, pulled tight over the
  ground between them. Where that's under 0.7 m above it, the data has the bridge's own top in it, and none is drawn. Bridges that
  meet in the air, such as a motorway's ramps, meet at one height. The shape is the ordinary track's generic one, not the real
  bridge's. The road on it is a `DecalRoad` that isn't drawn, with `overObjects`, for the game's traffic and its small map.
  - The asphalt is its top alone, level with the ground at both ends. A tyre is pressed a few centimetres into what it rolls on, and a
    face there that looks down pushes it further: a slab of asphalt 3 cm thick burst all four at 35 km/h †.
  - It ends past the lip of its bank, or a car hits the ground's edge as a step.
  - The route's own bridges are the track's, and get no second deck.
  - Over water it's drawn however low it is, and lies at least 0.3 m above it: ramps along Brisbane's river dipped into it.
  - The heights are the ground's, with neither a viaduct nor a motorway's ramps in them: of a hundred places in Brisbane where such a
    bridge crosses another road, 61 had no room for a car. So a deck is lifted 4.6 m clear of the roads that the map has under it, or 3.8
    or 3 m where there's no more room, with a ramp no steeper than 1 in 6 (`over_roads`).
  - Where there's no length for a ramp, or a lift would leave less than 2.5 m over the next road, the bridge is level with the road it
    crosses, with no barrier there: cars go over it, where they wedged under a deck 1.7 m up (Turbot Street) †. So is it with a road that
    shares a node with it. There it's a road on the ground like any other, which is made level across under both (`on_the_ground`): as a
    deck, flat across where the ground wasn't, it had a step of up to 0.9 m at its side, where nine cars of twelve stopped †. Not where a
    deck needs that stretch to climb over the route: 500 m of Sydney's elevated freeway had no deck at all, and a building across it. A road whose
    bridge isn't found lies on the ground whatever its `layer`, so another's bridge goes over it. Of Brisbane's 107 crossings 88 have room, 15 are level and 4 have less than 2.5 m, over a road in a dip.
  - Where a road leaves it at a flat angle at its end, as motorway ramps fork, it stays on the ground until its lanes are clear of that
    road's (`_beside`). A deck that rose from the fork on had its side in the other road's lane, and two cars of four ran into it †.
  - **Beside one another** (`core/beamng/headroom.py`). Where one bridge leaves another, or the route's own, it's as high as that
    one until it's clear of its lanes, and the route's barrier is open there. Two that end at one point each go on a little past it, so up
    to 1 m counts as one place: a ramp in Auckland lay 32 cm higher in the lane that it merges into. Two side by side whose lanes are
    wider than the map has them apart are as narrow as there's room for, down to 2.6 m a lane: each of the Story Bridge's carriageways
    had the other's barrier in its outer lane for a kilometre. In a map of Brisbane something solid was in a lane on 2.2 km of the side roads'
    bridges, and now is on 9 m. Each of the two gives as much, and where one's lanes can't get narrower the other gives the rest: on 700 m of
    Auckland's Southern Motorway one still had the other's barrier 0.8 m inside its edge. A ramp with no length to get clear is off the
    traffic's map.
    That goes for the whole of the route, not its bridges alone: a ramp can leave where the route's bridge starts, and lie along the last
    of the ground before it. In Sydney two such ends lay across a lane of the route, up to 59 cm high, and a car at 41 km/h was wrecked †.
    A ramp may climb by up to 25 in 100 there, which is steeper than a street, if it can't get up otherwise. One that can't even so is off
    the traffic's map, and lies under the route's lanes all the same, with its step at their edge.
  - A short link between the two halves of a road goes straight through the barrier of the route's bridge, or the guard rail at the
    route's start, and cars hit those †. Both are open there now (`_across`). So is one that comes half a metre or more into such a road's
    lanes from the side, where four cars scraped along it, and the route's kerb is cut away on a link's deck. A side road's bridge that
    runs into the edge of the next one, half a metre higher, is off the traffic's map (`_into_a_bridge`).
  - One that goes on over the map's edge is a deck as far as the map goes, level from what's known of it (`cut_off`). Its deck goes on 5 m
    past the road's end there, with a barrier across it, as there's a drop under it. It lay on the ground there: Auckland's motorway fell
    3 m off the bank before the Newmarket Viaduct, 90 m from the edge, and all that lead to it was off the traffic's map.
  - A motorway's bridge begins at the top of its bank, up to 50 m before the map has it. The height data takes the bridge off and draws
    the bank out: there it was no steeper than a street can be, and the deck began 5 m too low.
  - Where the map ends one on the level by the road below, short of its bank, it goes on up to the top of that. And the road that it goes on over
    has no bed of its own there: that was made an even slope of up to 20 % down the bank, the bank was gone, and the deck ended where the map has it,
    up to 5 m further down. Dominion Road and Remuera Road in Auckland dipped like that before their bridges.
  - The ground is level across at a bridge's end, as the road there, for 3 m before it (`_filled_at_ends`). A bank's edge isn't square to
    the road, and beside one end in Auckland was a hole 0.6 m deep.
  - Two that go on over the same road, towards each other, meet where no more than 15 m of it is left. The ground between was off both
    decks, and cars took a step of 16 cm up on to the second (after North Quay in Brisbane †).
  - Where only bridges meet, each ends at that point, as high as the others. One used to go on over the next as far as the bank under
    both, and was up to a metre too low where they meet (Auckland). The two halves of a road that part on the route's bridge aren't taken
    for a ramp and its road, which had left one of them without traffic.
  - A footbridge that clears the route by the usual height can hang a metre over a higher deck beside it, where three cars were
    wrecked †. It's lifted 4.6 m clear of that. A building under a deck that stands up through it, as its height is a guess, is as high
    as the room there, or left out under 2.2 m. One with more than half of its ground under decks is under them however high it's drawn,
    and one with a fifth of it if it stands no more than 10 m above them: four beside Sydney's elevated freeway came up through it
    and closed 1.4 km to traffic.
  - No column stands on a road or a lower bridge, and a barrier ends 0.75 m from the lanes of a road that comes onto the bridge. Wherever
    else a car would fall off the edge there is one (`falls`). Two roads that part at a flat angle are both that near to the other for a
    while, and a ramp's outer edge had none for up to 13 m. A deck beside another at a different height had none at all. In that map 700 m
    of the decks' edges had a drop of over 1.5 m and no barrier, and 20 m have now. One stands over a steep bank as well, 2 m down 3 m
    further out: a car had only 0.8 m to fall at first, and then all of it (Newton Road). A barrier ends at the footway of the route's own bridge: a
    metre further on, the game's driver hit its end each time it turned there †. One shorter than 2 m with nothing at either end is left out.
  - Two decks that meet at an angle go on under each other as far as there's a gap at their outer edge (`side_bridges.laps`): 25 cm at one place on
    Newton Road, with 13 m under it. A ramp's end on the route's lanes lies under them as the rest of it does. It's in the middle of the
    route, which is up to 10 cm higher than what a ramp's width reaches to each side, and lay across the lane as a ridge.
  - A deck comes up to its 8 cm over the ground within 6 m of its end, and the terrain under it goes down over as much. Both were done within
    2 m, and a wheel went down 7 cm or more and up again within 3 m at half of the bridges in Auckland, and 9 cm in Sydney.
  - A deck that a wider road goes on to starts as wide as that road, and narrows over 12 m for each metre (`side_bridges.tapers`). Where
    three lanes part into a deck of two and a ramp of one, all three meet at one point on the map, so the barrier of the two stood in the third's
    way: 2 cars of 8 were wrecked on it †. No barrier stands in another road's lanes at its own height.
  - One that crosses the route is lifted over it in the same way, by 3.8 m at least. One with no room over it or under it is left out.
  - One that leaves the route at a flat angle has no barrier on the route's lanes (`Route.lanes`).
- **Where the track's own ground ends**, some hundreds of metres from the road, the far ground's heights take over within 250 m. On a
  ridge the two are tens of metres apart, and by how much changes along the edge, so that's evened out (`ground.spread`). Dyers Pass
  had a striped cliff on a far hill until it was.
- **Towns past the track's own ground** are lawn between the houses, with no tufts in it, and their streets are the side roads. The
  far ground knows only that a place is built up, and that was asphalt here from house to house †.
- **Bends between side roads.** A `DecalRoad`'s picture ends square, so two that go on from each other at a bend leave a wedge of
  grass at its outside. A short third one goes round it (`_corners_filled`), with a `drivability` under 0, which keeps it off the
  traffic's map †.
- **Level ground under side roads** (`core/beamng/beds.py`). Drawn on a hillside, a road leans as the hill does: of 156 km round Fern
  Tree 60 km leaned more than 12 %, and 4 km more than 45 %. So the ground is levelled across under each one, to 6 % at most, with
  banks at 45 degrees to either side that end within 10 m. Ground that's level enough isn't touched. Round Dyers Pass that took
  51 km over 12 % down to 1, and round Fern Tree 0.8 km are left. The foot of a fence, a wall or a power pole beside such a road goes down with
  the ground it stood on.
  - Along it the road's middle keeps its height but for humps and dips shorter than 40 m, which 1 m heights are full of: a car at the
    limit left the ground on some †. They're smoothed over the whole net of roads at once, so that one has no step where it goes on as
    another, and not beside the route or a bridge, which keep their heights.
  - One that meets the route is level as far as the route's own edge there. The route's widest place was taken all the way along it, and in Sydney,
    where that's 24 m, a bank 1 m high was left across a ramp onto a freeway: nothing got to its northbound side †.
  - A side road that runs down a wall or a bank, as its line or the height data is a few metres out, is a ramp there: no steeper than 20 %, or
    than its ground is over 60 m, with as much cut off the top of the step as is filled in at its foot (`no_steeper`). Streets went down by up to
    86 % in the middle of Brisbane, and a car hit the barrier at the foot of one †. A street up a hill keeps its slope: Baldwin Street in
    Dunedin climbs 35 %. What the road comes to at either end stays where it is.
  - Two that run side by side with one's lanes in the other's are as high as each other there, as where a ramp leaves a street: their middle
    lines are nearer to each other on the map than both are wide, on 23 of 826 km in the middle of Brisbane. The ground's own slope left one
    over 0.3 m above the other on 990 m of it, and 30 m are left. One that's 2 m higher has a wall between, and stays (`_in_the_way`).
  - A road or a path that crosses a wider one, or comes to it, is as high as that one as far as its edge, and climbs or falls from there.
    It did so from the wider one's middle, so the start of its bank stood in a lane: of a footway beside a bridge's ramp in Brisbane it
    stopped nine cars †. There 760 places of a side road in a wider one's lanes were over 0.3 m off its height, and 17 are left.
  - A road that goes on as a wider one has a bed as wide as that one's where they meet, and 1 m narrower to each side every 6 m on
    (`TAPER`). Before, the narrower one's bank began right across the wider one's outer lane, a step of 0.3 m.
  - In a level with a height every 2 m, the track's own finer ground lies over the terrain as far as 30 m from what's laid on it.
    Beside a side road that's 5 m, or its road would go on leaning where it leaves the route.
  - It's worked out at a place every metre along each road, or every 2 m or 4 m where the terrain's posts are 4 m or further apart.
    Round a long road through a city there are thousands of kilometres of them: with a place every metre, 2,700 km took 3 GB. Only
    the 3,000 km nearest to the route are in a level (`MOST_KM`).
  - What's laid stays as it is, and so does the ground's own edge there. The road's ground comes to its level within a metre of it.
    That was 6 m, and a car fell into a hole 0.9 m deep on the low side of an opening's end (Turnip Fields Road, Tasmania) †. A road
    that leaves a street at a narrow angle lies about as high as the street does while the two are side by side, and comes to the
    ground's own height from there: one leaned 38 % along the street's bank.
- **Openings for side roads** (`core/beamng/openings.py`). The ordinary track leaves the kerb and the footpath across about one side
  road in four, where two arms of a street meet the road close together, one comes in at a flat angle, or a larger junction has no room.
  Here a car drives there. So what's laid across a side road is cut away, and asphalt or gravel is stretched over the place, as high
  at its rim as whatever is drawn round it. The track's own ground goes down on to the terrain at its edge, and with its height before
  that, cars took a step of up to 17 cm at the end of an opening (past North Quay in Brisbane) †.
  Where the road leaves at a flat angle that goes on for as long as the footpath is under its
  edge: a footpath doesn't show a `DecalRoad`, and its corners looked like dark wedges in the asphalt (McRobies Road, Tasmania) †.
  A hem 12 cm wide goes on from its rim just under what's round it. Without one there was a slit a few centimetres wide at the
  road's edge, up to 0.3 m deep, at about one opening in two.
  - Where there's a bank at its side, it doesn't lean up that: it follows the bank's heights only close by its rim (`SOFT`). On a ramp
    to a freeway in Sydney it did lean, with a crease up to 0.3 m high under the left wheels, and that knocked each of eight cars †.
  - The road runs on to it without a kink (`core/beamng/fair.py`). At that ramp it was 14 % down and then level within half a metre. Its
    surface from 12 m before the opening to 12 m past it is bent like a thin plate now: humps and dips shorter than 25 m go, by 0.4 m at
    most, and the ground does the same up to 2 m to each side, with what stands on it. What's laid stays as it is. On a road through Sydney
    a wheel's way on to an opening bends by over 5 % within 1.5 m on 88 of 390 tracks, from 233, and in Auckland on 71 of 315, from 240.
    Only on a map whose terrain has a post every metre: on a longer road's the track's own ground lies over the terrain there.
  - The terrain goes down 8 cm under an opening and under the decks that side roads' bridges have (`_dug_out`). It stood up to 0.8 m
    through the start of one in Sydney.
- **What a side road is drawn on.** A `DecalRoad` shows on the terrain, and on a shape only where the shape's `decalType` is
  `Visible Mesh Final` †. The track's own ground has that, in shapes of its own, as it lies between the terrain and the few metres of
  asphalt that the track gives a side road. The rest has `None`, or side roads would be drawn over the route's own paint.
- **A long side road is in pieces** (`_in_pieces`). The game draws so much of a `DecalRoad` and then no more of it, without a word in
  its log: a road was bare ground from there on, with its white lines and its place on the traffic's map. In the game that was after
  11,100 m2 or more where the terrain's posts are 2 m apart (1.6 km of a road 6.8 m wide), and after 5,250 to 6,600 m2 where they're
  1 m apart (905 m of one 5.8 m wide, 310 m of one 21 m wide). So no piece is over 6,000 m2, or 4,000 where the posts are 1 m apart.
  They meet at a point they share, where the road is straightest.
- **A city's side roads share out their asphalt** (`_shared_out`). The game also draws only so much of one material on the roads of a
  level. In Brisbane, with 5.3 million m2 of side roads and posts 2 m apart, the roads were asphalt up to 2.0 million m2 in the
  file's order, but for one, and past 2.2 million most were bare grass between white lines. Of 24 roads picked at random 9 were
  whole, and all 24 with the same asphalt under five names. So it goes under several names, each for a million m2 at the most, or
  half that where the posts are 1 m apart, as a road there is drawn half as far.
- **Lines on side roads** (`core/beamng/side_lines.py`). The bigger ones have the lines the road itself would have had, had it been the
  one built: a line down the middle and between lanes, the country's own marks and gaps, and edge lines out of town. They stop where
  roads meet, by how the map says they do. On the ground each is a `DecalRoad` 0.2 m wide whose picture is painted down its middle
  half, unknown to the traffic. It has the smaller `renderPriority`: the documentation says that roads are drawn in descending order
  of it, and in the game's own levels most lines have 1 or 2 over asphalt with 5 to 15. In the game a line with 2 lies on asphalt
  with 10, and one with 20 is gone. Gravel has 11, so that it ends under the asphalt it comes to. On a side road's own bridge they're thin shapes just over it.
- **A `DecalRoad`'s picture and material.** Its picture goes along the road from its top to its bottom, not from side to side, as the
  game showed: turned the other way, edge lines were half metre dashes. Its material (`formats.LAID`) is blended, with its depth
  written, as the game's own roads' are †. Solid asphalt tore the lines on it wherever the ground is bumpy.
- **Houses and trees further out** (`core/beamng/roadside.py`, `pipeline/beamng_roadside.py`). An ordinary track has them as far as 600 m
  from the road, and most side roads go on past that: 130 of 158 km round Fern Tree. So along the side roads as far as 1.5 km from the
  road there are houses within 60 m of them, from the maps the track has its own from and drawn as those are, and trees within 45 m.
  No map is asked for those trees. Each is a copy of one of the track's own on ground of the same name, and they stand as close together
  as those do, so their places are an estimate. The nearest 8,000 houses and 30,000 trees at most, for the size of a
  level. A city has more, and past the nearest 3,000, as it was at first, its streets went on through green fields: London's outer
  streets have 12,670 in reach. The 5,000 more are about 600,000 triangles there and take its zip from 136 to 147 MB.
- **Sound** (`core/beamng/sounds.py`). The game has its sounds in banks that are loaded for every level, and a level only names them, so
  none is in ours. One file names the wind, which the game plays from the level's own trees within 150 m of a listener, and a
  background that's heard everywhere, for one of its kinds of country. We take that by the ground's look and the kinds of trees. A second
  file has the banks of each river, a pair of points every 11 m at most. The sea's shore is in it too, as a river 15 m wide with the
  game's sound of waves: where the road is within the 400 m that the game can be heard from, and no more than 100 m from water over 500 m
  wide, so not far up a dock or a creek. The game plays only the two such lines that are nearest, so a shore is a few long lines,
  going on past a creek's mouth, and rocks out in the water have none. The waves are a quiet sound: 2 to 3 dB over the rest at the shore, and
  nothing to measure on a road 35 m off, where a river's is 15 dB over the rest †. Over the built-up part of a town stand boxes (`SFXSpace`) that
  name its distant traffic, the only one of the game's old names for a place that still has a sound to it.
- **`useSubdivisions` is off on every side road.** With it, or without a word on it, the game takes a road's width for its map from where
  the drawn road's edges meet the ground, looked for from just above the road's middle where `overObjects` is on. Where the ground is
  about a metre higher on both sides it found neither edge, took the road to be endless, and lost every other road of the level in it:
  one side road in a gully of 838 round Fern Tree left the map with 1 place where it should have had 8,800, and no traffic, no
  computer drivers and no way to anywhere †. Without it the game goes by the points and the width we give. The route keeps it: its
  own road is flat under it, and the curve through its points is the way the computer's cars take. `overObjects` is on only where a
  side road runs over a bridge or the track's own ground (`_over_a_mesh`), or where a bridge's deck goes on over its end
  (`_over_a_deck`): without it the game takes the road to be as high as the terrain there, and set its cars down inside the deck, up to
  4.7 m under its road †.
- **Beside the route.** A side road's last 6 m go straight on to the route's middle, the way it was heading, and no more than 30 m along it.
  Square across, a ramp that came in alongside turned by 80 degrees there: 43 of 107 in Brisbane, by over 30.
- **Over or under the route.** A side road joins the route only where the map says that they share a point. One that goes over it or
  under it carries on. The ordinary track leaves out a bridge over the route when its heights leave no room; the level draws its own
  if there's 4.6 m under it, and otherwise the side road stops on both sides.
  - The heights under a bridge of the route's are those of what's laid under it, or of the ground there (`ground.under_spans`), not
    the deck's. With the deck's, a motorway under a bridge in Sydney stopped at both sides of it, its last few metres climbing to the
    deck, and the game's traffic had no way through.
- **The way the game's drivers take** goes by length, and by how good the ground is under a road, out of sight or not †. So the
  terrain has asphalt or gravel under the route too: with grass there, they counted it as 1.6 times its length and took side roads.
- **Lanes**: with `autoLanes` off, the game goes by a `DecalRoad`'s `lanesLeft` and `lanesRight` alone, as seen along its points.
  Where cars keep left (`roadRules.rightHandDrive` in `info.json`), the left ones go along the points and the right ones against
  them. So a one-way street has lanes on its left only: on its right they'd make it one way backwards †.
- **`speedLimit`** on a `DecalRoad` is in metres a second, as text: the game passes over a number. 0 lets it make one up from the
  road †.
- **Street names** are zones in `city.sites.json` (`core/beamng/street_names.py`). A zone's priority has to be named in all of its
  `customFields`' `names`, `types` and `values` †.
- **Letters** such as ß and ō are written themselves, in UTF-8 (`formats.as_json`). Python would write `\u00df`, and the game drops the
  stroke and shows "Strau00dfe".
- **Wind** moves a tree by its points' colours: red for how far a branch lifts and drops, green for when, blue for how much a leaf
  trembles. Wood is black †. One `ForestWindEmitter` makes the wind. On the one PC
  tried so far no tree moves whatever the numbers, those of the game's own levels neither.
- **Shade** on a road is a cold blue in the game's own levels too, more so than in ours: blue is 1.7 to 1.85 times red here, and 2 to
  2.5 times in its Italy. Naming the game's own pictures of the light (a `ScatterSky`'s `...GradientFile`s) changes nothing.
- **Water** (`core/beamng/water.py`) is a `WaterBlock` (a box whose `position` is the middle of its top †), a `River` (a ribbon
  through `nodes` of eight numbers: a place on its surface, a width, a depth and a way up) or a `WaterPlane` (the sea, without an
  end). The first two are hidden where the ground is higher, so a pond needs its edge in its banks. Where one box would also stand
  over lower land, as below a dam's wall, the pond is a level river with its own outline. The sea is a plane only where the road
  is well over it, as everything lower comes under water. The three lists of ripples, waves and foam have to be there †. Its
  pictures are the game's own, by name, from folders any level may use †. A river is at most 1 km wide, the documentation says, so a
  wider lake is several side by side, in pieces up to 50 m long. No ribbon goes over a road that's lower than its water, in a
  cutting behind the shore, say. A lake that no ribbon fits is up to 48 boxes, which go on under its shore wherever the land is
  higher than the water: ending at the shore they left strips of dry bed behind a straight edge of water, up to 200 m wide.
- **Low land by the water:** the rest of a lake is found in the height data, as flat ground at the water's height. Within the track's own
  ground that goes no more than 15 m from its water (`ground.whole_lakes`), or a wood at Inskip Point that's as low as the sea beside
  it has the sea's bed for its ground, and its tracks aren't drawn. Further out the sea is where the land cover has it: a survey sees
  no water, and the bed that's filled in there stood out of the sea as sandbanks round Bunbury (WA).
- **A lake's height** differs between the track's own water and the far heights, which come from another survey: 3.4 m at Lake
  Burbury, a reservoir. Where the near one is lower, its bays are filled up to the lake (`ground._filled`), over all the lower land
  round them: the near survey found Great Lake 8 m down, and its bays were ponds in pits. Not where a road would come under water,
  nor for more than 500 m. `ground.far_lakes` then takes the near one for all of it, and raises any shore that would lie under it.
  A broad river's far part is level as well, up to a fall of 4 m: round a bend it would be grass otherwise, as in Brisbane.
- **`translucentBlendOp`** is `LerpAlpha` for what's laid on a road, as the documentation advises for road markings. With
  `PreMulAlpha`, which it advises for glass, a surface shines in full however clear it is: wear on the asphalt had bright edges in a
  low sun. Water keeps that.
- **What's see-through takes no shadow:** a ford's water in a wood was as white as snow. Its picture sends back a quarter of the light
  now (`FORD_LIGHT`), which is a guess that isn't looked at in the game yet.
- **`invertBackFaceNormals`** goes with `doubleSided`: without it the back of a fence or a leaf is lit as its front is, so it's dark in
  the sun. `subSurface` needs both, by the documentation.
- **`subSurface`** on a material (not in its `Stages`) lets light through grass and leaves. Without it they're nearly black
  against the sun †.

## What the game showed

Grasstree Hill Road, 12.8 km, in December 2026, with a graphics card at the least the game asks for (6 GB):

- The game's own driver took its rally stage from end to end at 77 km/h on average, and a race at 116. No jolt was over 0.75 g, no
  car left the road, and none was damaged.
- The co-driver called all 51 notes 3.5 to 6 seconds before their bends, each to the right side.
- Split times, the finish, the stop control, the race's grid, countdown and places all work, and the six runs show in the game's
  menu with their words and pictures.
- The game's traffic keeps left.
- 74 to 81 frames a second from the driver's seat without a limit. The forest takes about twice the card's power that open
  country does.

Hobart's Davey Street, 2.3 km of one-way street with traffic lights:

- Driven from end to end among the game's cars in three and a half minutes, with nothing damaged. Posts, shelters and parked cars stop
  a car. 47 to 101 frames a second without a limit.
- The game's cars go the right way, at the real limits, and wait at the lights: of eight that met a red, one went through.
- Street lights light the road at night, and the small map has the streets' names.

With the frames held to 30 a second, as a gaming PC runs coolest:

- **Macquarie Pass**, 15.4 km of escarpment forest in New South Wales: loads in 27 seconds, and driven down from end to end and up as a
  rally stage, with nothing damaged. It's the heaviest on the card.
- **Baskerville**, a race circuit: five cars ran five laps, and none left the track.
- **Dyers Pass** near Christchurch, 8.5 km: loads in 31 seconds, driven both ways at the limits, with nothing damaged. The harbour
  below it is at the right height.
- **The Great Alpine Road at Mount Hotham**, 12 km, in winter: loads in 30 seconds, and driven from end to end with nothing damaged.
  From 47 km/h a car stops in 11 m on the cleared road and in 34 m in the snow beside it. The warmest of them on a long drive.
- **Canterbury Road** in Sydney, 1.4 km: driven both ways, with nothing damaged. Both side roads' bridges were crossed at up to 70 and
  79 km/h with four whole tyres, and the route's own two can't be felt. The speed camera flashes from 67 km/h.

- **Huon Road and three roads that join it** at Fern Tree near Hobart, 17.5 km in all: the road map is whole, and the game's traffic
  turns from one road into the next. Two of its bus routes, the rally stage up Pinnacle Road with its 29 notes, and the drift zones
  work.
- **Snake Pass** in England, 11.8 km: loads in 32 seconds. Cars thrown at its guard rails at 38 to 133 km/h slide along them and never
  stop dead, and a race of four cars ended with nothing damaged.
- **Mascoma Street** in Sydney, 3.3 km, with speed humps: 1.2 to 1.4 g on a hump at 20 to 40 km/h, as a real one gives. Races both ways
  against three cars, with nothing damaged.
- **Grasstree Hill Road** again: signs fall over when a car hits them, side roads have their lines, and their asphalt goes on past
  2.2 km in its pieces, with no gap between them. Three police cars start behind the player, follow the road at up to 163 km/h, ram
  and close the road ahead; stopping at the other end gets away from them, and standing among them is an arrest.
- **Great Lake** in Tasmania, 8.9 km: the lake is whole out to its far shore, and takes nothing off the card's speed that shows.

- **The Murchison Highway through Hellyer Gorge** in Tasmania, 21.2 km, 13.4 of them damp under wet forest: loads in 33 seconds. From
  61 km/h a car stops in 23.5 m on the damp road and in 17.9 m on the dry. The road darkens gradually, with no line where it's damp.
  It has more trees beside it than any other here and is the hardest on the card, even with the lighter trees.
- **Grasstree Hill Road** in autumn: spectators stand on the ground behind their tape and face the road, and a car goes through them
  without a scratch. The lighter trees take a fifth to a quarter off the card's power, and look the same from the driver's seat.
- **Lapoinya Road** in Tasmania: cars go through both its fords, both ways, at up to 30 km/h with nothing damaged. The water there is only
  a picture, so it doesn't slow them. The pond and the creek beside the road are the game's own.

Not seen in the game yet: the start's boards and crowd, clouds and rain, spring.

Still to do: a tuft here and there grows at a paved edge.
