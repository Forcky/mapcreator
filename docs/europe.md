# From Norway to Poland

Germany is offered to visitors ("Hosting Germany", below). For now a road in the others is built from a job file only (`docs/britain.md` says how a country is filled in and what offering one takes). Each country has a file of its own under `regions/`. They drive on the right, which `core/keep_right.py` explains, and `regions/borders.py` says which country a road is in.

Ninety-five roads were built on 29 Dec 2026 and pass their checks: nine in Norway, ten in Belgium, five in Luxembourg, seven in Slovakia, sixteen in Germany, sixteen in France, seven in Portugal, six in Denmark, six in Sweden, five in Estonia and eight in Poland. Trollstigen, the Atlantic Road, Lysevegen, La Roche-en-Ardenne, the Muur of Geraardsbergen, the Čertovica pass, Schauinsland, the Kesselberg, the Col du Galibier, the Calanques de Piana, the N222 along the Douro, Stekenjokk and the road of a hundred bends at Kudowa are among them; the rest were mostly picked at random. Each took 28 s to 4 min 44 s and 0.5 to 1.8 GB of memory. **Driven in the game and passed:** Schauinsland and Trollstigen (30 Dec 2026) and five more German roads, each with four computer-driven cars, by day and at night (31 Dec 2026): the L126 to Notschrei, the B244 to Wernigerode, Quedlinburg's old town, one by Breisach and the B31 by Hinterzarten.

| | Heights from |
|---|---|
| Norway | the mapping authority's laser survey, 1 m apart, over the whole mainland. Not Svalbard |
| Belgium | the laser surveys of Flanders with Brussels, and of Wallonia, 1 m apart, over all of it |
| Luxembourg | the land registry's laser survey of 2019, half a metre apart, over all of it |
| Slovakia | the mapping authority's laser survey, 1 m apart, over all of it |
| France, with Corsica and Monaco | IGN's laser survey, half a metre apart, over 86% of it, and its older 1 m model over the rest. Not its lands overseas |
| Portugal's mainland | the State's laser survey, half a metre apart, over 82% of it. Not offered where it hasn't been: the north-east, strips along the border by Elvas and Barrancos, and pieces round Porto and Braga |
| Denmark, with Bornholm | the State's laser survey, 0.4 m apart, over all but a strip along the German border with Tønder in it, which isn't offered |
| Sweden, with Gotland | the mapping authority's laser survey, 1 m apart, over all of it |
| Estonia | the State's laser survey, 1 m apart, over all of it |
| Poland | the State's laser survey, 1 m apart over 83% of it and 5 m over 16%: a band from Płock past Warsaw to Siedlce, and single map sheets in the middle west. The little with neither isn't offered |
| Germany | the laser surveys of its sixteen states, 1 m apart, over all but 0.3% of it: Lake Constance, Hamburg's harbour and strips along the border |

They're all read from Mapterhorn's tiles, which have the ground within 0.15 m of its true place (not checked in Sweden and Estonia). The tiles fill what a survey left out from a coarser one and don't say so, so where Portugal's, Denmark's and Poland's stop is kept in `regions/survey_gaps.py`, made from the surveys' own outlines by `scripts/make_survey_gaps.py`. Everything else is as in Britain: OpenStreetMap, ESA WorldCover and Copernicus GLO-30. Licences are in `docs/data-sources.md`, "Norway, Belgium, Luxembourg and Slovakia", "Germany and France" and "Portugal, Denmark, Sweden, Estonia and Poland". A German track names the states its road runs through or within a kilometre of, each in the words it asks for (`providers/mapterhorn.py`, `parts`).

Norway is built in UTM zone 33, as its own maps are, and France in zone 31. A road on Norway's west coast, in Brittany or in Corsica comes out up to 0.4% too long.

## Race tracks

Sixty are in the catalogue by name (`providers/venues/catalogue.py`, `docs/race-tracks.md`), and the page offers each once its country is on. Until then their job files are in `examples/`. Germany's are offered, and all fourteen have been raced in the game with six computer-driven cars (30 and 31 Dec 2026); 77 of 78 finished. Le Mans' 24 hours' lap, Dijon, Ring Djursland, Spa, Portimão and the Nürburgring's 24 hours lap have been driven in the game (29 and 30 Dec 2026), and races of six cars finish on all of them, at Spa with pit stops. The others are built and looked over. Laps are as built.

| | |
|---|---|
| Belgium | Spa-Francorchamps (7.01 km, and the motorcycles' lap) and its old lap by Masta and Stavelot (14.06 km), Chimay (4.54 km, on public roads), Zolder (4.01 km), Mettet's Circuit Jules Tacheny (2.27 km, two last corners) and Genk's kart track (1.31 km) |
| Luxembourg | Goodyear's test track at Colmar-Berg (4.03 km) and Mondercange's kart track (0.87 km) |
| Norway | Rudskogen (3.25 km), Arctic Circle Raceway (3.75 km) and Vålerbanen (2.26 km) |
| Slovakia | Slovakia Ring (5.93 km) |
| Germany | The Nürburgring's Grand Prix circuit (5.12 km, and its sprint circuit), the Nordschleife (20.78 km) and the 24 hours' lap over both (25.35 km), the Hockenheimring (4.57 km, with its short and national circuits), the Sachsenring (3.66 km), the Lausitzring (4.60 km) and its oval (3.25 km), Oschersleben (3.67 km), Bilster Berg (4.19 km), the Norisring (2.25 km), Schleiz's Dreieck (3.82 km), Solitude's old lap (11.38 km) and Wackersdorf's kart track (1.20 km) |
| France | Le Mans' 24 hours' circuit (13.63 km) and the Bugatti circuit (4.17 km), Paul Ricard (5.77 km, its short circuit, and the lap with the chicane on the Mistral straight, 5.86 km), Magny-Cours (4.46 km), Dijon-Prenois (3.73 km, and its short circuit), Pau's streets (2.80 km), Nogaro (3.52 km), Lédenon (3.15 km), the Val de Vienne (3.79 km), Albi (3.57 km), Charade (3.95 km) and its old lap round the Puy de Gravenoire (7.96 km), Croix-en-Ternois (1.81 km), Carole (2.07 km), the Anneau du Rhin (3.49 km), Pau-Arnos (2.97 km), Folembray (2.03 km), Montlhéry's banked bowl of 1924 (2.55 km), Reims' lap of 1952 (7.03 km) and Rouen-Les-Essarts' first lap on public roads, of 1950 to 1954 (5.10 km) |
| Monaco | The Grand Prix's circuit (3.33 km, where 3.337 is published), with its tunnel, between steel rails |
| Portugal | Portimão (4.64 km, and the lap with the chicane), Estoril (4.19 km, and the lap round the Tanque corner) and Vila Real's streets (4.76 km) |
| Denmark | Jyllandsringen (2.27 km, and the short lap) and Ring Djursland (1.74 km) |
| Sweden | Anderstorp (4.03 km), Mantorp Park (3.11 km), Karlskoga's Gelleråsen (2.35 km), Ring Knutstorp (2.07 km), Kinnekulle Ring (2.06 km) and Falkenberg (1.84 km) |
| Estonia | Audru's Porsche Ring (3.17 km) and Tallinn's Pirita-Kose-Kloostrimetsa (5.95 km), raced until 2006 |
| Poland | Tor Poznań (4.09 km) and Silesia Ring (3.65 km) |

**The old laps run on today's public roads, with the corners that are gone put back.** Those are drawn from what's left:

- Solitude's crossroads at Frauenkreuz has moved 600 m south. The old road's bed still shows in the 1 m heights, and with it the lap comes to 11.38 km, where 11.41 is published.
- Reims' corners at La Garenne and Thillois are drawn where the roads' lines meet, and at the level the fields have. Today's road dips under the N 31 there.
- Spa's has three pieces that have gone, and the old bend at Stavelot.
- Charade's two ends of the old circuit's own road are still there, and the bend between the first and the D 5f is drawn beside today's roundabout.

How wide the old laps were and where their rails stood isn't known, so those are estimates, and the page says so.

The satellite land cover takes the dark asphalt of a paddock for water, and Arctic Circle's was a pond. So within 150 m of a race track's pit lane and pit buildings there's only the water that OpenStreetMap maps.

Five hillclimbs are in the catalogue too. Each is on a public road and built as that road, both ways, with its timed run between the climb's start and finish, which are placed by its published length and heights and may be a little off the event's own.

| Climb | Its road |
|---|---|
| Mont Ventoux, France | 21.6 km from Bédoin to the summit, raced from 1902 to 1976 |
| Turckheim to Trois-Épis, France | 5.95 km of the D11 |
| Schauinsland, Germany | 12 km from Horben to the top of the pass |
| Falperra, Portugal | 5.2 km of the EN 309 above Braga |
| Limanowa, Poland | 5.49 km to the pass called Przełęcz pod Ostrą |

Left out so far: Haute Saintonge (nothing found says where its start line is), the Nürburgring's 24.36 km lap, Bilster Berg's two loops and Magny-Cours' club circuit. The hillclimbs at Rossfeld, in Germany, and Dobšiná, in Slovakia: nothing found says where they start and finish. Denmark's Padborg Park stands where the survey has no heights. Sturup's lap is 7% short of the published one, nothing found says where the Gotland Ring starts or which way it goes, and Kielce, Modlin, Jastrząb, Słomczyn and Toruń are practice grounds, or partly on a main road.

Where OpenStreetMap doesn't say which way a lap goes, a race's regulations do (Audru, Tor Poznań), or the bends are matched to a description of the lap (Kinnekulle, Knutstorp).

## Hosting Germany

Beside what `docs/britain.md` lists under "Hosting it", most of it done the same way:

1. **The map index** is too big to build in one go. Cut the country into pieces of whole states, build each, and join them (`docs/deploy.md`). A piece needs 2.4 to 4 GB of memory for each GB of its extract, and the index comes to about four times the extract's size.
2. **The worker's allowlist** needs nothing new: heights come from `download.mapterhorn.com`, as Britain's do.
3. **The search box's names** are too big for the repository, so the service keeps them itself (`MAPCREATOR_NAMES_DIR`, `docs/deploy.md`). Without them the page says it has no list for that part of the map, and everything else works.
4. **The twisty roads** come with the code (`osm-twisty-de/`).

## Their rules of the road

`core/road_rules.py` has each country's, with the document each came from, and says which parts are guesses. What differs most:

- **Norway:** the line down the middle is yellow. A road under 6 m wide has none, only broken white lines at its edges. Bends have yellow chevrons on black. Marker posts stand along main roads only.
- **Belgium:** long gaps in the line down the middle, 2.5 m of paint to 10 m without.
- **Luxembourg:** nothing its road office has published says how long its lines are or what its posts look like. The lines are Germany's, as a guess, and there are no posts.
- **Slovakia:** a road 5 to 6 m wide has broken lines at its edges and none in the middle.
- **Germany:** marker posts every 50 m on both sides of every classified road out of town, with one tall reflector on the right and two round ones on the left. Bend boards are red on white. Its rule books are sold and not published, so the figures are from reports that quote them.
- **France:** no marker posts along straights. Bends have thick white ones on the outside, or white arrows on blue boards where they're tight. The lines at a main road's edges are broken, and a wider gap parts the dashes down its middle.

- **Portugal:** dashes of 4 m and gaps of 10. Nothing we read says how wide a road must be to have them, or what colour bend boards are: 5.5 m, and white on black, are guesses.
- **Denmark:** a road under 5.6 m wide has broken lines at its edges and none in the middle. Marker posts have a red band and a yellow reflector on the driver's own side, 100 m apart on straights.
- **Sweden:** broken lines at the edges of every road that has any, 1 m of paint to 2 m without. Marker posts stand on the fastest roads only. Bend boards are yellow on blue.
- **Estonia:** a line down the middle from 7 m up, and edge lines alone on narrower main roads. The standard with the dashes' lengths is sold, so they're Sweden's, as a guess.
- **Poland:** no line down the middle under 5.8 m. Marker posts have a red reflector on the driver's own side.

`core/usual_roads.py` has how wide roads are, from the widths OpenStreetMap maps, and what lines a road of that width has.

### The Autobahn

A German motorway is built as its own guidelines have it (`core/motorways.py`, which names each source):

- **Across:** lanes of 3.5 to 3.75 m, a hard shoulder of 2.5 or 3 m on the right, and strips of seal at both edges. A lane that leaves or joins lies outside the others, and there's no shoulder where OpenStreetMap says so (`shoulder=no`). The computer's cars stay off the shoulder.
- **Lines:** dashes of 6 m and gaps of 12 between lanes, short broad blocks beside a lane that leaves or joins, and broad lines at the edges.
- **The median** has a guard rail where no barrier is mapped, and trees keep 9 m off both carriageways.
- **Blue signs** (`core/motorway_signs.py`): an exit is announced at 1,000 m, with its number and name, and has a direction sign at 500 m, the boards with three, two and one stripes at 300, 200 and 100 m, its own sign where its lane begins, and "Ausfahrt" between the two roads. One that would stand on a slip road or in a noise wall moves along, or is left out. Service areas have theirs, with what they offer, and car parks a P. The names, numbers and places are OpenStreetMap's. What the boards look like is drawn from descriptions, and their sizes are estimates, because the guideline with them is sold.
- **Limits:** a sign ends them all where a road with a limit goes on without one.

**Service areas** have their real car parks, buildings, fuel roofs and service roads where OpenStreetMap maps them. A route can be drawn through one, slip roads and all. Lorries aren't drawn: cars stand in their bays too.

## What grows and stands there

Shares and shapes are estimates, and so are the lines round the Ardennes and Slovakia's mountains.

- **Norway:** spruce, pine and birch, timber houses painted white, red and ochre, and open fell from 500 m up.
- **Belgium:** brick houses under tiled roofs. In the Ardennes, grey stone, render and slate, with spruce in the woods.
- **Luxembourg:** rendered houses under slate, with oak, beech and spruce.
- **Slovakia:** rendered houses under tiled roofs, with spruce and beech in the mountains, and oak and beech round them.
- **Germany:** red brick in the north, half-timbered houses among rendered ones in the middle, and farmhouses under wide low roofs in the Alps. Spruce grows on the hills, pine on the sand round Berlin, and beech and oak elsewhere.
- **France:** cream walls under low roofs of round tiles in the south, granite and slate in Brittany, brick in the north, half-timbered houses in Alsace and chalets in the Alps. By the Mediterranean and in Corsica the grass is straw all summer, among pines and holm oaks.
- **Portugal:** pine and eucalyptus in the hills of the middle and north, cork and holm oaks in the south, and white or stone houses under low roofs of round tiles. The grass is straw all summer, but for the north-west.
- **Denmark:** brick houses, and beech woods with spruce among them.
- **Sweden:** timber houses painted red, ochre and white, spruce, pine and birch, and open fell from 650 m up. The far south has brick houses, oak and beech.
- **Estonia:** painted timber and rendered houses under grey roofs, with pine, spruce and birch.
- **Poland:** rendered houses under tiled roofs, and steep-roofed timber ones round Zakopane. Pine grows on the plains, spruce, fir and beech in the mountains.

## What isn't drawn

- Norway's snow poles, its blue signs at passing places, and the open side of an avalanche gallery, which is a closed tunnel here.
- Norway's yellow line at the left edge of a one-way road, which is white here. So are the lines at the mouth of a side street.
- Slovakia's blue posts beside bridges.
- The red top a French bend post has in snow country, and the red band of those at junctions.
- The yellow signs with a town's name at its edges, in Germany and elsewhere.
- On the Autobahn: parked lorries, the sign after an exit with how far the next cities are, signs on gantries over the road, and lines on the other carriageway.
- The slanting black band on a German marker post, and a German bus stop's yellow and green H.
- Sweden's snow poles, and the plain sticks of Estonia's winter roads.
- A road that winds over itself inside a hill, as Lysevegen does at its foot. The track has to start above it.
