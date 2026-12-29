# Norway, Belgium, Luxembourg and Slovakia

For now a road there is built from a job file only, as in Britain (`docs/britain.md`, which says how a country is filled in and what offering one takes). Each country has a file of its own under `regions/`. They drive on the right, which `core/keep_right.py` explains, and `regions/borders.py` says which country a road is in.

Thirty-one roads were built on 29 Dec 2026 and pass their checks: nine in Norway, ten in Belgium, five in Luxembourg and seven in Slovakia. Trollstigen, the Atlantic Road, Lysevegen, La Roche-en-Ardenne, the Muur of Geraardsbergen and the Čertovica pass are among them; the rest were mostly picked at random. Each took 28 s to 3 min 42 s and 0.5 to 1.8 GB of memory. **None has been driven in the game yet.**

| | Heights from |
|---|---|
| Norway | the mapping authority's laser survey, 1 m apart, over the whole mainland. Not Svalbard |
| Belgium | the laser surveys of Flanders with Brussels, and of Wallonia, 1 m apart, over all of it |
| Luxembourg | the land registry's laser survey of 2019, half a metre apart, over all of it |
| Slovakia | the mapping authority's laser survey, 1 m apart, over all of it |

They're all read from Mapterhorn's tiles, which have the ground within 0.15 m of its true place. Everything else is as in Britain: OpenStreetMap, ESA WorldCover and Copernicus GLO-30. Licences are in `docs/data-sources.md`, "Norway, Belgium, Luxembourg and Slovakia".

Norway is built in UTM zone 33, as its own maps are. A road on the west coast comes out up to 0.4% too long in it.

## Race tracks

Ten are in the catalogue by name (`providers/venues/catalogue.py`, `docs/race-tracks.md`), and the page offers each once its country is on. Until then their job files are in `examples/`. All are built and looked over, and **none has been driven yet.** Laps are as built.

| | |
|---|---|
| Belgium | Spa-Francorchamps (7.01 km, and the motorcycles' lap), Zolder (4.01 km), Mettet's Circuit Jules Tacheny (2.27 km, two last corners) and Genk's kart track (1.31 km) |
| Luxembourg | Goodyear's test track at Colmar-Berg (4.03 km) and Mondercange's kart track (0.87 km) |
| Norway | Rudskogen (3.25 km), Arctic Circle Raceway (3.75 km) and Vålerbanen (2.26 km) |
| Slovakia | Slovakia Ring (5.93 km) |

The satellite land cover takes the dark asphalt of a paddock for water, and Arctic Circle's was a pond. So within 150 m of a race track's pit lane and pit buildings there's only the water that OpenStreetMap maps.

## Their rules of the road

`core/road_rules.py` has each country's, with the document each came from, and says which parts are guesses. What differs most:

- **Norway:** the line down the middle is yellow. A road under 6 m wide has none, only broken white lines at its edges. Bends have yellow chevrons on black. Marker posts stand along main roads only.
- **Belgium:** long gaps in the line down the middle, 2.5 m of paint to 10 m without.
- **Luxembourg:** nothing its road office has published says how long its lines are or what its posts look like. The lines are Germany's, as a guess, and there are no posts.
- **Slovakia:** a road 5 to 6 m wide has broken lines at its edges and none in the middle.

`core/usual_roads.py` has how wide roads are, from the widths OpenStreetMap maps, and what lines a road of that width has.

## What grows and stands there

Shares and shapes are estimates, and so are the lines round the Ardennes and Slovakia's mountains.

- **Norway:** spruce, pine and birch, timber houses painted white, red and ochre, and open fell from 500 m up.
- **Belgium:** brick houses under tiled roofs. In the Ardennes, grey stone, render and slate, with spruce in the woods.
- **Luxembourg:** rendered houses under slate, with oak, beech and spruce.
- **Slovakia:** rendered houses under tiled roofs, with spruce and beech in the mountains, and oak and beech round them.

## What isn't drawn

- Norway's snow poles, its blue signs at passing places, and the open side of an avalanche gallery, which is a closed tunnel here.
- Norway's yellow line at the left edge of a one-way road, which is white here. So are the lines at the mouth of a side street.
- Slovakia's blue posts beside bridges.
- A road that winds over itself inside a hill, as Lysevegen does at its foot. The track has to start above it.
