# The Netherlands

For now a road there is built from a job file only, as in Britain (`docs/britain.md`, which says how a country is filled in and what offering one takes). `regions/netherlands.py` is most of it. They drive on the right, which `core/keep_right.py` explains.

Twenty roads were built, and pass every check, none driven in the game yet. Eleven are chosen ones: the hills of South Limburg (the Cauberg, Keutenberg, Camerig and Eyserbosweg), the Posbank and Schelmseweg by Arnhem, dikes along the Lek and the Waal, the Houtribdijk between two lakes, the storm barrier of the Oosterschelde, and the Zeeweg to Bloemendaal's beach. Nine are lanes, streets and main roads picked at random. With nothing else running, the quickest took half a minute and a town with roundabouts a little over two. They took up to 1.6 GB of memory. The Houtribdijk, with water on both sides to the horizon, took 3.1.

## Heights

From the State's own laser survey, AHN4, flown from 2020 to 2022 over the whole country (`providers/ahn/ground.py`). It has a height every half metre, and is read here at one metre, in part, from the 1,373 sheets the mapping agency serves. Mapterhorn has it too, but only every 5 m, and with gaps in the east.

The survey keeps only what hit the ground, so it has holes under houses, over water and under parked cars. They're filled at 5 m from the nearest heights around them, and water wider than 400 m each way is flat, at the sea's or the lake's own height. A canal's surface so comes out at about its banks' height, and the map's own water is then drawn below them.

## Rules of the road

From the guidelines its road owners follow. `core/road_rules.py` has the figures and says which parts are guesses. **The lines tell drivers the limit**, so here they go by the limit OpenStreetMap has, which is on nearly every road:

| Limit | Middle | Edges |
| --- | --- | --- |
| 80 km/h and over | two lines side by side: unbroken where a road's bends or hills hide what's coming, otherwise 9 m dashes | 3 m dashes, 3 m apart |
| 60 km/h, 4.5 m wide or more | none | 1 m dashes, 3 m apart |
| 60 km/h, narrower | none | none |
| 50 km/h, main streets | one line of 1 m dashes | none |
| 30 km/h | none | none |

- **Whether passing is allowed** is settled for a whole road there, not bend by bend, so a road keeps one kind of line for as long as it can.
- **Marker posts** stand on roads signed 80, red on the driver's own side and white on the other.
- **Bend boards** are white on red, and street names white on blue.
- **Give way** is a row of triangles.
- **Streets of brick.** What its mappers call paving stones is nearly always brick, so it's drawn as brick.

Hardly a road has its width mapped. `core/usual_roads.py` has them from its designers' tables, narrower on roads signed 60.

## Woods, ground and houses

- **On the sand,** the Veluwe, Utrecht's ridge, the east and Brabant: Scots pine with oak and birch. Which land is sand is a rough line of ours.
- **On the clay and peat:** alder, willow, poplar and oak.
- **Houses** are of brown or orange brick under steep roofs of red or brown tiles. Shares are estimates.

## Race tracks

Two are in the catalogue by name (`providers/venues/catalogue.py`, `docs/race-tracks.md`), and the page offers each once the country is on. Until then their job files are in `examples/`. Both are built and looked over, and **neither has been driven yet.**

- **Zandvoort** (4.25 km), with the banking of its third corner and its last. The road leans as the 1 m heights have it: up to 17 degrees in the last corner, which is published as 18.
- **Assen** (4.55 km), the motorcycles' Grand Prix circuit.

Widths are estimates. So is where a wall or a tyre barrier stands, unless OpenStreetMap maps it.

## What isn't drawn

- The green between the two lines of a road signed 100.
- Suggested bicycle lanes in red.
- Ditches the map has only as a line.
- Bulb fields in flower.
